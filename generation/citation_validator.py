import re
from generation.rag_helpers import normalize_citations


class CitationValidator:

    def __init__(self):

        self.citation_pattern = re.compile(r"\[(S\d+)\]")

    # ---------------------------------------------
    # EXTRACT CITATION IDS
    # ---------------------------------------------

    def extract_citations(self, answer):

        citations = self.citation_pattern.findall(answer)

        return set(citations)

    # ---------------------------------------------
    # VALIDATE CITATION REFERENCES
    # ---------------------------------------------

    def validate_citations(self, answer, sources):
        source_ids = [source.get("citation_id") for source in sources if isinstance(source, dict)]
        valid_source_ids = {citation_id for citation_id in source_ids
                            if isinstance(citation_id, str) and re.fullmatch(r"S\d+", citation_id)}
        invalid_source_ids = [citation_id for citation_id in source_ids
                              if not isinstance(citation_id, str) or not re.fullmatch(r"S\d+", citation_id)]
        duplicate_source_ids = sorted({citation_id for citation_id in source_ids
                                       if source_ids.count(citation_id) > 1})

        used_citations = self.extract_citations(answer)

        invalid_citations = used_citations - valid_source_ids

        unused_citations = valid_source_ids - used_citations

        return {
            "valid": bool(valid_source_ids) and not invalid_citations
                     and not invalid_source_ids and not duplicate_source_ids,
            "used_citations": sorted(used_citations),
            "valid_source_ids": sorted(valid_source_ids),
            "invalid_citations": sorted(invalid_citations),
            "unused_citations": sorted(unused_citations),
            "invalid_source_ids": invalid_source_ids,
            "duplicate_source_ids": duplicate_source_ids,
        }

    # ---------------------------------------------
    # DETECT UNCITED PARAGRAPHS
    # ---------------------------------------------

    def find_uncited_paragraphs(self, answer):

        # Split answer into logical paragraphs
        paragraphs = re.split(r"\n\s*\n", answer)

        uncited_paragraphs = []

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            # Remove Markdown heading markers
            paragraph = re.sub(
                r"(?m)^#{1,6}\s*",
                "",
                paragraph
            )

            lines = paragraph.splitlines()

            for line in lines:

                line = line.strip()

                if not line:
                    continue

                # Ignore standalone headings
                if line.endswith(":") and not self.citation_pattern.search(line):
                    continue

                # Ignore standalone numbered headings
                if re.match(r"^\d+\.\s*\*\*.*\*\*$", line):
                    continue

                # Ignore bullet-only markers
                if re.match(r"^[-*•]\s*$", line):
                    continue

                # Option bullets, questions and notes are not factual claims
                if re.match(r"^[-*]\s*\(?[A-Ea-e][).]\s", line) or line.endswith("?") \
                        or re.match(r"^_.*_$", line) or line.startswith("Practice questions"):
                    continue

                # Check whether the line contains a citation
                if not self.citation_pattern.search(line):

                    uncited_paragraphs.append(line)

        return uncited_paragraphs

    # ---------------------------------------------
    # COMPLETE VALIDATION
    # ---------------------------------------------

    def validate(self, answer, sources):

        canonical_answer = normalize_citations(answer)
        citation_format_valid = canonical_answer == answer

        citation_results = self.validate_citations(
            canonical_answer,
            sources
        )

        uncited_paragraphs = self.find_uncited_paragraphs(
            canonical_answer
        )

        result = {
            "citation_valid": bool(
                citation_results["valid"] and citation_results["used_citations"]
                and citation_format_valid and not uncited_paragraphs),
            "citation_format_valid": citation_format_valid,
            "used_citations": citation_results["used_citations"],
            "invalid_citations": citation_results["invalid_citations"],
            "invalid_source_ids": citation_results["invalid_source_ids"],
            "duplicate_source_ids": citation_results["duplicate_source_ids"],
            "unused_citations": citation_results["unused_citations"],
            "uncited_paragraphs": uncited_paragraphs,
            "uncited_paragraph_count": len(uncited_paragraphs)
        }










        return result
