"""Intent detection, page rebuilding and citation clean-up for the RAG pipeline."""
import re
from types import SimpleNamespace

from config.settings import settings

EXTRACT = re.compile(r"\b(extract|list|show|give|display|write out)\b[^.?!]*\bquestions?\b", re.I)
GENERATE = re.compile(
    r"\b(generate|create|make|frame|set|prepare)\b[^.?!]*\b(questions?|quiz|mcqs?)\b"
    r"|\bpractice (questions?|quiz|mcqs?)\b|\bquiz me\b", re.I)

PROMPTS = {
    "extract": """Copy the questions found in the context, in document order.
- Copy wording exactly. Never invent, complete, correct, or omit an option.
- Keep each question with every option that appears for it, including options on a later page when that page is present in the context.
- Format each question as a bold line "**Q<number>.** <text> [S1]", then one "- A) ..." bullet per option.
- If the source text ends before all options are present, write "_Options incomplete in the source text: <labels not present>._ [S1]".
- Do not add a separate completeness statement when all visible options were copied.
- Do not answer the questions.""",
    "generate": """Write new practice questions based only on the context.
- Start with the line "Practice questions (generated, not copied from the document)".
- Unless asked otherwise, write 5 multiple-choice questions, one "- A) ..." bullet per option.
- Make each question answerable from the supplied context. Plausible distractors may be newly written, but do not rely on outside facts.
- Give a correct answer only when the source supports it. Otherwise say the document does not contain enough evidence to determine the answer.
- After each, give "**Answer:**" and "**Why:**" with a citation such as [S1]. Cite the evidence for the answer and explanation.
- Skip questions whose correct answer cannot be grounded in the context.""",
}

ANSWER_RULES = """
MULTIPLE-CHOICE QUESTIONS:
- Put each option on its own "- A) ..." bullet and never invent a missing option.
- Name a correct answer only if the context itself contains the evidence for it.
  A question and its options alone are not evidence.
- Otherwise say: "The document does not contain enough evidence to determine the answer."
- When you do answer, explain why and cite the source.
QUESTION EXTRACTION:
- Copy question and option wording only from the supplied context.
- If a question or its options are cut off or absent from the context, say that explicitly.
"""


def detect_intent(query):
    if GENERATE.search(query):
        return "generate"
    if EXTRACT.search(query):
        return "extract"
    return "answer"


def normalize_citations(answer):
    """Canonicalize model citations and remove duplicated adjacent markers."""
    answer = re.sub(
        r"【\s*(S\d+)[^】]*】",
        lambda match: f"[{match.group(1).upper()}]",
        answer or "",
        flags=re.IGNORECASE,
    )
    answer = re.sub(r"\[\s*(S\d+(?:\s*,\s*S\d+)+)\s*\]",
                    lambda m: "".join(f"[{c.strip().upper()}]" for c in m.group(1).split(",")), answer,
                    flags=re.IGNORECASE)
    return re.sub(r"(\[S\d+\])(?:[ \t]*,?[ \t]*\1)+", r"\1", answer, flags=re.IGNORECASE)


def merge_chunks(texts, max_overlap=settings.chunk_overlap):
    """Join ordered chunks while preserving page whitespace and removing overlap."""
    merged = ""
    for text in texts:
        if not merged:
            merged = text
            continue
        overlap_limit = min(len(merged), len(text), max_overlap + 256)
        for size in range(overlap_limit, 0, -1):
            if merged.endswith(text[:size]):
                text = text[size:]
                break
        merged += text
    return merged


def build_pages(chunks):
    """Group indexed chunks into one record per (document, page)."""
    groups = {}
    for chunk in chunks:
        p = chunk.payload
        groups.setdefault((p.get("document_id"), p.get("page")), []).append(p)
    pages = {}
    for key, payloads in groups.items():
        payloads.sort(key=lambda p: p.get("chunk_id", 0))
        pages[key] = SimpleNamespace(payload={
            **payloads[0], "text": merge_chunks([p.get("text", "") for p in payloads])})
    return pages


def expand_to_pages(results, load_chunks):
    """Replace retrieved chunks with their full pages, best match first, then neighbours."""
    cache, hits, neighbours, seen = {}, [], [], set()
    for point, score in results:
        doc, page = point.payload.get("document_id"), point.payload.get("page")
        if doc is None:
            hits.append((point, score))
            continue
        if doc not in cache:
            cache[doc] = build_pages(load_chunks(doc))
        if (doc, page) not in seen and (doc, page) in cache[doc]:
            seen.add((doc, page))
            hits.append((cache[doc][(doc, page)], score))
    for point, score in list(hits[:2]):
        doc, page = point.payload.get("document_id"), point.payload.get("page")
        if doc in cache and page is not None:
            # A question can run over onto the following page.
            key = (doc, page + 1)
            if key not in seen and key in cache[doc]:
                seen.add(key)
                neighbours.append((cache[doc][key], score))
    return hits + neighbours


def select_pages(chunks, query, budget):
    """Select whole pages for extraction so options are never cut at a budget edge."""
    pages = sorted(build_pages(chunks).values(), key=lambda p: p.payload.get("page") or 0)
    if not pages:
        return [], ""
    total = pages[-1].payload.get("page")
    wanted = re.search(r"\bpages?\s+(\d+)(?:\s*(?:-|to)\s*(\d+))?", query, re.I)
    requested_range = None
    if wanted and not total:
        return [], "This file has no page numbers in its indexed text, so a page-specific extraction could not be verified."
    if wanted and total:
        first, last = int(wanted.group(1)), int(wanted.group(2) or wanted.group(1))
        requested_range = (first, last)
        pages = [p for p in pages if first <= p.payload["page"] <= last]
    chosen, used, oversized_first_page = [], 0, False
    for page in pages:
        size = len(page.payload["text"])
        if chosen and used + size > budget:
            break
        if size > budget:
            # Keeping the page intact is safer than silently chopping off an
            # option. RAGPipeline gives extraction a matching dynamic context cap.
            if chosen:
                break
            oversized_first_page = True
        chosen.append(page)
        used += size
    if not chosen:
        return [], f"No text was found on the requested page(s). The document has {total} pages."
    if requested_range:
        requested_first, requested_last = requested_range
        page_numbers = [p.payload["page"] for p in chosen if p.payload.get("page") is not None]
        note = "Processed requested page(s) " + ", ".join(str(number) for number in page_numbers) + " in full."
        missing_pages = sorted(set(range(requested_first, requested_last + 1)) - set(page_numbers))
        if missing_pages:
            note += " No indexed text was included for page(s): " + ", ".join(map(str, missing_pages)) + "."
            if page_numbers and page_numbers[-1] < requested_last:
                note += f' Ask "extract questions from page {page_numbers[-1] + 1}" to continue.'
    elif total is None:
        note = "Only the first part of the document was processed." if len(chosen) == 1 and used >= budget else ""
    else:
        first, last = chosen[0].payload["page"], chosen[-1].payload["page"]
        note = f"Processed pages {first} to {last} of {total} in full."
        if oversized_first_page:
            note += " The first page exceeded the target size and was included whole to preserve question options."
        if last < total:
            note += f' Remaining pages were not sent in this request; ask "extract questions from page {last + 1}" to continue.'
    return [(p, 1.0) for p in chosen], note


def unverified_options(answer, context):
    """Extracted option lines whose wording does not appear in the source text."""
    squash = lambda s: re.sub(r"\W+", "", s).lower()
    source = squash(context)
    options = re.findall(r"(?mi)^\s*(?:[-*]\s*)?\(?[A-E][).]\s*(.+?)\s*$", answer)
    return [o for o in options if squash(re.sub(r"\[S\d+\]", "", o)) not in source]
