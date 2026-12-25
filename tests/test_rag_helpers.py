from types import SimpleNamespace

from generation import rag_helpers as h
from generation.citation_validator import CitationValidator
from generation.semantic_verifier import SemanticCitationVerifier
from generation.context_builder import ContextBuilder
from ingestion.chunker import RecursiveChunker
from ingestion import loader as loader_module


def chunks_for(*pages):
    docs = [{"text": t, "source": "p.pdf", "page": i} for i, t in enumerate(pages, 1)]
    return [SimpleNamespace(payload={**c, "document_id": "d"})
            for c in RecursiveChunker(60, 20).split_documents(docs)]


def test_citations_appear_once():
    assert h.normalize_citations("Source: [S1]【S1】") == "Source: [S1]"
    assert h.normalize_citations("Source: [S1] 【S1】") == "Source: [S1]"
    assert h.normalize_citations("A 【S2†L1-L3】") == "A [S2]"
    assert h.normalize_citations("B [S1, S2]") == "B [S1][S2]"


def test_intents():
    assert h.detect_intent("Extract the questions from this paper") == "extract"
    assert h.detect_intent("Generate 5 practice questions") == "generate"
    assert h.detect_intent("What is the answer to question 3?") == "answer"


def test_split_question_is_rebuilt_with_all_options():
    page = "1. Which planet is known as the red planet in our solar system? (a) Venus (b) Mars (c) Jupiter (d) Saturn"
    chunks = chunks_for(page)
    assert len(chunks) > 1
    assert h.merge_chunks([c.payload["text"] for c in chunks], 20) == page
    result = h.expand_to_pages([(chunks[0], 1.0)], lambda _doc: chunks)
    assert result[0][0].payload["text"] == page


def test_chunk_boundaries_preserve_pdf_line_breaks_and_all_options():
    page = "1. Which planet is known as the red planet?\nA) Venus\nB) Mars\nC) Jupiter\nD) Saturn"
    chunks = RecursiveChunker(chunk_size=34, chunk_overlap=12).split_text(page)
    assert len(chunks) > 1
    assert h.merge_chunks(chunks, 12) == page
    assert "\nB) Mars\n" in h.merge_chunks(chunks, 12)


def test_page_rebuild_remains_compatible_with_existing_word_chunks():
    assert h.merge_chunks(["one two three", "two three four"], 9) == "one two three four"


def test_extraction_reports_coverage():
    results, note = h.select_pages(chunks_for(" ".join(f"a{i}" for i in range(40)), " ".join(f"b{i}" for i in range(40))), "extract questions", 200)
    assert len(results) == 1 and "pages 1 to 1 of 2" in note
    results, note = h.select_pages(chunks_for("alpha", "beta"), "extract questions from page 2", 200)
    assert results[0][0].payload["text"] == "beta"


def test_extraction_keeps_an_oversized_page_whole_instead_of_cutting_options():
    page = "Question text\nA) Alpha\nB) Beta\nC) Gamma\nD) Delta"
    results, note = h.select_pages(chunks_for(page), "extract questions", 20)
    assert results[0][0].payload["text"] == page
    assert "included whole" in note


def test_page_specific_extraction_is_not_claimed_without_page_numbers():
    chunks = [SimpleNamespace(payload={"document_id": "d", "page": None, "text": "Question"})]
    results, note = h.select_pages(chunks, "extract questions from page 2", 200)
    assert results == []
    assert "no page numbers" in note


def test_invented_option_is_flagged():
    assert h.unverified_options("- A) Venus\n- B) Pluto", "(a) Venus (b) Mars") == ["Pluto"]
    assert h.unverified_options("A. Venus\nB. Pluto", "(a) Venus (b) Mars") == ["Pluto"]


def test_answer_without_citations_is_not_valid():
    sources = [{"citation_id": "S1"}]
    assert not CitationValidator().validate("", sources)["citation_valid"]


def test_duplicate_or_noncanonical_citations_are_not_valid_until_normalized():
    sources = [{"citation_id": "S1", "source": "paper.pdf", "page": 1}]
    result = CitationValidator().validate("Source: [S1]【S1】", sources)
    assert result["citation_format_valid"] is False
    assert result["citation_valid"] is False


def test_supported_verdict_needs_evidence_in_source():
    verifier = object.__new__(SemanticCitationVerifier)
    verifier.llm = SimpleNamespace(generate=lambda _p: '{"results":[{"claim":"c","citations":["S1"],"verdict":"SUPPORTED","evidence":"made up"}]}')
    result = verifier.verify("c [S1]", "[S1]\nContent:\nreal text")
    assert result["results"][0]["verdict"] == "PARTIALLY_SUPPORTED"


def test_semantic_validation_does_not_mark_empty_context_successful():
    verifier = object.__new__(SemanticCitationVerifier)
    verifier.llm = SimpleNamespace(generate=lambda _p: '{"results": []}')
    assert verifier.verify("A claim [S1]", "") == {
        "verification_status": "EMPTY_CONTEXT", "total_claims": 0, "results": []
    }


def test_semantic_verifier_uses_only_document_content_not_source_headers():
    verifier = object.__new__(SemanticCitationVerifier)
    verifier.llm = SimpleNamespace(generate=lambda _p: '{"results":[{"claim":"The file is named report.pdf","citations":["S1"],"verdict":"SUPPORTED","evidence":"Source: report.pdf"}]}')
    result = verifier.verify("The file is named report.pdf [S1]", "[S1]\nSource: report.pdf\nPage: 1\nContent:\nThe answer is 42.")
    assert result["results"][0]["verdict"] == "PARTIALLY_SUPPORTED"


def test_practice_prompt_requires_document_evidence_for_answers():
    prompt = ContextBuilder().build_prompt("Generate practice questions", "[S1]\nContent:\nFacts.", "generate")
    assert "A question and its options alone are not evidence" in prompt
    assert "does not contain enough evidence" in prompt


def test_pdf_loader_uses_layout_mode_and_keeps_option_lines(monkeypatch):
    calls = []

    class Page:
        def extract_text(self, **kwargs):
            calls.append(kwargs)
            return "Question text\nA) one\nB) two\nC) three\nD) four"

    monkeypatch.setattr(loader_module, "PdfReader", lambda _path: SimpleNamespace(pages=[Page()]))
    loaded = loader_module.DocumentLoader().load_pdf("paper.pdf")
    assert calls == [{"extraction_mode": "layout"}]
    assert "\nB) two\n" in loaded[0]["text"]
