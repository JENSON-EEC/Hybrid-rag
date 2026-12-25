import json
import re

from generation.llm import LLMGenerator
from generation.rag_helpers import normalize_citations


class SemanticCitationVerifier:

    def __init__(self):

        self.llm = LLMGenerator()


    # --------------------------------------------------
    # EXTRACT SOURCE CONTENT FROM CONTEXT
    # --------------------------------------------------

    def extract_sources(self, context):

        sources = {}

        # Find each citation block
        pattern = r"(?m)^\[(S\d+)\]\s*$"

        matches = list(re.finditer(pattern, context))

        for index, match in enumerate(matches):

            citation_id = match.group(1)

            start = match.end()

            if index + 1 < len(matches):
                end = matches[index + 1].start()
            else:
                end = len(context)

            source_content = context[start:end].strip()
            # Headers carry metadata, not evidence. Keep verification confined
            # to text extracted from the cited document page.
            content_marker = "Content:\n"
            if content_marker in source_content:
                source_content = source_content.split(content_marker, 1)[1].strip()

            # Multiple chunks may share the same citation ID
            if citation_id not in sources:
                sources[citation_id] = []

            sources[citation_id].append(source_content)

        return sources

    # --------------------------------------------------
    # BUILD VERIFICATION PROMPT
    # --------------------------------------------------

    def build_verification_prompt(self, answer, sources):

        source_text = ""

        for citation_id, contents in sources.items():

            source_text += f"\n\nCITATION: [{citation_id}]\n"

            for content in contents:

                source_text += content + "\n"

        prompt = f"""
You are a strict evidence-based citation verification system.

Your task is to evaluate whether the cited source content
actually supports each factual claim in the answer.

ANSWER:
{answer}

AVAILABLE SOURCE CONTENT:
{source_text}

INSTRUCTIONS:

1. Identify each factual claim in the answer.
2. Identify the citation IDs attached to each claim.
3. Compare each claim against the corresponding cited source.
4. Do not use external knowledge.
5. Do not assume that a citation supports a claim merely
   because the citation ID exists.
6. A source must provide direct or clearly equivalent
   evidence for the claim.
7. If the source supports only part of the claim,
   classify it as PARTIALLY_SUPPORTED.
8. If the source does not support the claim,
   classify it as NOT_SUPPORTED.
9. If a claim has no citation, classify it as UNCITED.
10. Do not invent evidence or quotations.
11. Keep evidence quotations short and copy them exactly
    from the supplied source content.

VERDICT DEFINITIONS:

SUPPORTED:
The cited source provides sufficient evidence for the claim.

PARTIALLY_SUPPORTED:
The source supports some, but not all, parts of the claim.

NOT_SUPPORTED:
The source does not provide evidence for the claim.

UNCITED:
The claim has no citation.

Return ONLY valid JSON using this exact structure:

{{
    "results": [
        {{
            "claim": "Factual claim from the answer",
            "citations": ["S1"],
            "verdict": "SUPPORTED",
            "evidence": "Exact supporting text from the source",
            "explanation": "Brief explanation"
        }}
    ]
}}

Do not include Markdown code fences.
"""

        return prompt

    # --------------------------------------------------
    # VERIFY CLAIMS
    # --------------------------------------------------

    def verify(self, answer, context):
        if not answer or not answer.strip():

            return {
                "verification_status": "NO_ANSWER",
                "results": []
            }

        if not context or not context.strip():
            return {"verification_status": "EMPTY_CONTEXT", "total_claims": 0, "results": []}

        sources = self.extract_sources(context)
        sources = {key: [content for content in contents if content.strip()]
                   for key, contents in sources.items()}
        sources = {key: contents for key, contents in sources.items() if contents}

        if not sources:

            return {
                "verification_status": "NO_SOURCES",
                "results": []
            }


        # Build prompt
        answer = normalize_citations(answer)
        prompt = self.build_verification_prompt(
            answer,
            sources
        )

        # Generate verification using Groq
        try:
            response = self.llm.generate(prompt)
        except Exception:
            return {
                "verification_status": "UNAVAILABLE",
                "total_claims": 0,
                "summary": {},
                "results": [],
            }

        # ----------------------------------------------
        # PARSE JSON RESPONSE
        # ----------------------------------------------

        try:

            # Remove accidental Markdown code fences
            cleaned_response = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                response.strip(),
                flags=re.IGNORECASE
            )

            verification_data = json.loads(cleaned_response)

        except (json.JSONDecodeError, TypeError):


            return {
                "verification_status": "PARSING_FAILED",
                "results": []
            }

        results = verification_data.get("results", [])
        if not isinstance(results, list):
            return {"verification_status": "PARSING_FAILED", "results": []}
        if any(not isinstance(result, dict) for result in results):
            return {"verification_status": "PARSING_FAILED", "results": []}

        # ----------------------------------------------
        # VALIDATE VERIFIER OUTPUT
        # ----------------------------------------------

        allowed_verdicts = {
            "SUPPORTED",
            "PARTIALLY_SUPPORTED",
            "NOT_SUPPORTED",
            "UNCITED"
        }

        answer_citations = set(re.findall(r"\[(S\d+)\]", answer))
        for result in results:

            verdict = result.get("verdict", "").upper()

            if verdict not in allowed_verdicts:
                result["verdict"] = "NOT_SUPPORTED"

            else:
                result["verdict"] = verdict

            citations = result.get("citations", [])
            if not isinstance(citations, list):
                citations = []
            result["citations"] = [
                citation.upper()
                for citation in citations
                if isinstance(citation, str)
                if citation.upper() in sources and citation.upper() in answer_citations
            ]

        # A "supported" claim needs a real citation and a quote found in that source.
        squash = lambda s: re.sub(r"\W+", "", str(s)).lower()
        for result in results:
            if result["verdict"] != "SUPPORTED":
                continue
            if not result["citations"]:
                result["verdict"] = "PARTIALLY_SUPPORTED"
                result["explanation"] = "No valid citation in the answer supports this claim."
                continue
            cited = squash(" ".join(t for c in result["citations"] for t in sources[c]))
            parts = [squash(p) for p in re.split(r"\.\.\.|…", str(result.get("evidence", "")))]
            parts = [p for p in parts if p]
            if not parts or not all(p in cited for p in parts):
                result["verdict"] = "PARTIALLY_SUPPORTED"
                result["explanation"] = "The quoted evidence was not found in the cited source."

        # ----------------------------------------------
        # DISPLAY RESULTS
        # ----------------------------------------------









        # ----------------------------------------------
        # CALCULATE SUMMARY
        # ----------------------------------------------

        summary = {
            verdict: sum(
                1 for result in results
                if result.get("verdict") == verdict
            )
            for verdict in allowed_verdicts
        }





        return {
            "verification_status": (
                "NO_CLAIMS" if not results else
                "COMPLETED" if all(item.get("verdict") == "SUPPORTED" for item in results)
                else "COMPLETED_WITH_UNSUPPORTED"
            ),
            "total_claims": len(results),
            "summary": summary,
            "results": results
        }
