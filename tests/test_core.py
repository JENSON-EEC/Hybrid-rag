from types import SimpleNamespace

import pytest

from generation.citation_validator import CitationValidator
from generation.context_builder import ContextBuilder
from ingestion.chunker import RecursiveChunker
from retrieval.hybrid_search import HybridRetriever
from retrieval.dense_search import DenseRetriever
from retrieval.bm25_search import BM25Retriever
from evaluation.evaluate import evaluate_ranking
from test_rag import RAGPipeline
from reranking.reranker import DocumentReranker
from generation.document_summarizer import MapReduceSummarizer
from ingestion.loader import DocumentLoader
from docx import Document


def test_chunker_preserves_overlap_and_metadata():
    chunker = RecursiveChunker(chunk_size=16, chunk_overlap=5)
    result = chunker.split_documents([{
        "text": "one two three four five six seven eight nine",
        "source": "x.txt", "page": None,
    }])
    assert len(result) > 1
    assert result[0]["source"] == "x.txt"
    assert result[0]["chunk_id"] == 0
    assert set(result[0]["text"].split()) & set(result[1]["text"].split())


def test_chunk_ids_are_unique_across_pdf_pages():
    chunks = RecursiveChunker(chunk_size=20, chunk_overlap=2).split_documents([
        {"text": "first page text", "source": "x.pdf", "page": 1},
        {"text": "second page text", "source": "x.pdf", "page": 2},
    ])
    ids = [chunk["chunk_id"] for chunk in chunks]
    assert ids == list(range(len(ids)))


def test_loader_supports_txt_and_docx_and_rejects_unknown_types(tmp_path):
    loader = DocumentLoader()
    txt = tmp_path / "brief.txt"
    txt.write_text("A small text file.", encoding="utf-8")
    assert loader.load(txt)[0]["text"] == "A small text file."
    docx_path = tmp_path / "brief.docx"
    doc = Document()
    doc.add_paragraph("A paragraph from DOCX.")
    doc.save(docx_path)
    assert loader.load(docx_path)[0]["text"] == "A paragraph from DOCX."
    with pytest.raises(ValueError, match="Unsupported"):
        loader.load(tmp_path / "brief.exe")


def test_loader_supports_csv_html_rtf_and_json(tmp_path):
    loader = DocumentLoader()
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("name,score\nAda,42\n", encoding="utf-8")
    assert "Ada | 42" in loader.load(csv_path)[0]["text"]

    html_path = tmp_path / "page.html"
    html_path.write_text("<h1>Title</h1><script>secret()</script><p>Useful text</p>", encoding="utf-8")
    html_text = loader.load(html_path)[0]["text"]
    assert "Title" in html_text and "Useful text" in html_text and "secret" not in html_text

    rtf_path = tmp_path / "note.rtf"
    rtf_path.write_text(r"{\rtf1\ansi First line\par Second line}", encoding="utf-8")
    assert "First line" in loader.load(rtf_path)[0]["text"]
    assert "Second line" in loader.load(rtf_path)[0]["text"]

    json_path = tmp_path / "data.json"
    json_path.write_text('{"answer": 42}', encoding="utf-8")
    assert '"answer"' in loader.load(json_path)[0]["text"]


def test_loader_preserves_docx_tables_and_reads_xlsx_pptx(tmp_path):
    loader = DocumentLoader()
    docx_path = tmp_path / "brief.docx"
    doc = Document()
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Option A"
    table.cell(0, 1).text = "Correct statement"
    doc.save(docx_path)
    assert "Option A | Correct statement" in loader.load(docx_path)[0]["text"]

    from openpyxl import Workbook
    xlsx_path = tmp_path / "brief.xlsx"
    workbook = Workbook()
    workbook.active.title = "Evidence"
    workbook.active.append(["Question", "Answer"])
    workbook.active.append(["What is the value?", 42])
    workbook.save(xlsx_path)
    assert "What is the value? | 42" in loader.load(xlsx_path)[0]["text"]

    from pptx import Presentation
    from pptx.util import Inches
    pptx_path = tmp_path / "brief.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(1))
    box.text_frame.text = "Slide evidence"
    presentation.save(pptx_path)
    slide_documents = loader.load(pptx_path)
    assert slide_documents[0]["text"] == "Slide evidence"
    assert slide_documents[0]["page"] == 1


def test_map_and_reduce_summary_checkpoints_resume(tmp_path):
    summarizer = object.__new__(MapReduceSummarizer)
    summarizer.batch_size = 2
    calls = []
    summarizer.llm = SimpleNamespace(generate=lambda _prompt: calls.append("call") or "summary")
    chunks = [SimpleNamespace(payload={"page": i, "text": f"text {i}"}) for i in range(5)]
    map_checkpoint = tmp_path / "map.json"
    progress = []
    mapped = summarizer.map_document(chunks, map_checkpoint,
                                     lambda *event: progress.append(event))
    assert len(mapped) == 3 and len(calls) == 3
    assert progress[-1] == ("map", 3, 3)
    summarizer.map_document(chunks, map_checkpoint)
    assert len(calls) == 3
    reduce_checkpoint = tmp_path / "reduce.json"
    reduced = summarizer.reduce_summaries(mapped, reduce_batch_size=2,
                                          checkpoint_path=reduce_checkpoint,
                                          progress_callback=lambda *event: progress.append(event))
    assert reduced == "summary" and reduce_checkpoint.exists()
    assert progress[-1][0].startswith("reduce level")
    before = len(calls)
    summarizer.reduce_summaries(mapped, reduce_batch_size=2, checkpoint_path=reduce_checkpoint)
    assert len(calls) == before


def test_citation_validation_rejects_missing_invalid_unused_and_uncited():
    validator = CitationValidator()
    result = validator.validate("Claim [S9].\n\nAnother claim.", [
        {"citation_id": "S1", "source": "a", "page": 1},
    ])
    assert result["citation_valid"] is False
    assert result["invalid_citations"] == ["S9"]
    assert result["unused_citations"] == ["S1"]
    assert result["uncited_paragraph_count"] == 1


def test_empty_sources_never_validate():
    result = CitationValidator().validate("Claim [S1].", [])
    assert result["citation_valid"] is False
    assert result["invalid_citations"] == ["S1"]


def test_context_builder_preserves_document_and_chunk_identity():
    point = SimpleNamespace(payload={
        "text": "The evidence.", "source": "report.pdf", "page": 3,
        "document_id": "doc-a", "chunk_id": 7,
    })
    context, sources = ContextBuilder().build_context_with_sources([(point, 1.2)])
    assert "The evidence." in context
    assert sources == [{"citation_id": "S1", "source": "report.pdf", "page": 3,
                       "document_id": "doc-a", "chunk_ids": [7]}]


def test_rag_response_sources_include_retrieved_evidence():
    rag = object.__new__(RAGPipeline)
    point = SimpleNamespace(payload={"text": "The document says 42.", "source": "report.pdf",
                                     "page": 3, "document_id": "doc-a", "chunk_id": 7})
    rag.retriever = SimpleNamespace(search=lambda **_kwargs: [(point, 1.0)], last_metadata={})
    rag.context_builder = ContextBuilder()
    rag.llm = SimpleNamespace(generate=lambda _prompt: "It says 42 [S1].")
    rag.citation_validator = CitationValidator()
    rag.semantic_verifier = SimpleNamespace(verify=lambda **_: {"verification_status": "NOT_CHECKED"})
    rag.chunk_loader = None

    result = rag.ask("What does the document say?", document_id="doc-a")

    assert result["sources"][0]["evidence"] == "The document says 42."


def test_rrf_does_not_merge_identical_chunks_from_different_documents():
    retriever = object.__new__(HybridRetriever)
    a = SimpleNamespace(id="point-a", payload={"document_id": "doc-a", "chunk_id": 0,
                                                "source": "same.pdf", "text": "same"})
    b = SimpleNamespace(id="point-b", payload={"document_id": "doc-b", "chunk_id": 0,
                                                "source": "same.pdf", "text": "same"})
    fused = retriever.reciprocal_rank_fusion([[a], [b]])
    assert len(fused) == 2


def test_rrf_uses_independent_rank_lists_and_standard_formula():
    retriever = object.__new__(HybridRetriever)
    a = SimpleNamespace(id="a", payload={"document_id": "doc", "chunk_id": 1})
    b = SimpleNamespace(id="b", payload={"document_id": "doc", "chunk_id": 2})
    fused = retriever.reciprocal_rank_fusion([[a, b], [b, a]], k=60)
    assert fused[0] in (a, b)
    assert retriever.last_rrf_scores[retriever.get_chunk_key(a)] == pytest.approx(1 / 61 + 1 / 62)
    assert retriever.last_rrf_scores[retriever.get_chunk_key(b)] == pytest.approx(1 / 61 + 1 / 62)


def test_cross_encoder_aggregates_max_raw_score_across_queries():
    reranker = object.__new__(DocumentReranker)
    reranker.model = SimpleNamespace(predict=lambda *_args, **_kwargs: [1.2, -0.1, 0.2, 0.8])
    docs = [SimpleNamespace(payload={"text": "a"}), SimpleNamespace(payload={"text": "b"})]
    ranked = reranker.rerank(["q1", "q2"], docs)
    assert ranked == [(docs[0], 1.2), (docs[1], 0.8)]


def test_mmr_rewards_relevance_and_diversity():
    import numpy as np
    retriever = object.__new__(HybridRetriever)
    vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [1.0, 0.0]}
    retriever.dense_retriever = SimpleNamespace(
        embedder=SimpleNamespace(generate_embeddings=lambda texts: [vectors[text] for text in texts])
    )
    docs = [SimpleNamespace(payload={"text": label, "document_id": "doc", "chunk_id": i})
            for i, label in enumerate(("a", "b", "c"))]
    ranked = [(docs[0], 3.0), (docs[1], 2.0), (docs[2], 1.0)]
    selected = retriever.select_mmr(ranked, top_k=2, lambda_mult=0.5)
    assert [item[0] for item in selected] == [docs[0], docs[1]]
    assert retriever.last_mmr_details[0]["mmr_score"] == pytest.approx(0.5)


def test_document_filter_is_forwarded_to_each_search_list():
    retriever = object.__new__(HybridRetriever)

    class Searcher:
        def __init__(self): self.ids = []
        def search(self, query, limit, document_id):
            self.ids.append(document_id)
            return []

    retriever.dense_retriever = Searcher()
    retriever.bm25_retriever = Searcher()
    lists = retriever.multi_query_retrieval(["q1", "q2"], 4, "doc-id")
    assert lists == [[], [], [], []]
    assert retriever.dense_retriever.ids == ["doc-id", "doc-id"]
    assert retriever.bm25_retriever.ids == ["doc-id", "doc-id"]


@pytest.mark.parametrize("retriever_type", [DenseRetriever, BM25Retriever])
def test_each_retriever_applies_the_document_filter(retriever_type):
    class Client:
        def query_points(self, **kwargs):
            self.kwargs = kwargs
            return SimpleNamespace(points=[])

    retriever = object.__new__(retriever_type)
    retriever.client = Client()
    retriever.collection_name = "test"
    if retriever_type is DenseRetriever:
        retriever.embedder = SimpleNamespace(generate_embedding=lambda _q: [0.1, 0.2])
    retriever.search("question", document_id="doc-id")
    condition = retriever.client.kwargs["query_filter"].must[0]
    assert condition.key == "document_id"
    assert condition.match.value == "doc-id"


def test_interactive_rag_pipeline_passes_selected_document_and_returns_full_contract():
    rag = object.__new__(RAGPipeline)
    calls = []
    def retrieve(**kwargs):
        calls.append(kwargs)
        return [(SimpleNamespace(payload={"text": "text"}), 1.2)]
    rag.retriever = SimpleNamespace(
        search=retrieve,
        last_metadata={"candidate_count": 1},
    )
    rag.context_builder = SimpleNamespace(
        build_context_with_sources=lambda _results: (
            "[S1] evidence", [{"citation_id": "S1", "source": "x.txt", "page": None}]
        ),
        build_prompt=lambda query, context: f"{query}\n{context}",
    )
    rag.llm = SimpleNamespace(generate=lambda _prompt: "Answer [S1].")
    rag.citation_validator = SimpleNamespace(validate=lambda *_: {"citation_valid": True})
    rag.semantic_verifier = SimpleNamespace(verify=lambda **_: {"verification_status": "COMPLETED"})
    result = rag.ask("question", document_id="selected-doc")
    assert result["answer"] == "Answer [S1]."
    assert result["sources"][0]["citation_id"] == "S1"
    assert result["retrieval_metadata"]["candidate_count"] == 1
    assert calls[0]["document_id"] == "selected-doc"


def test_extraction_prompt_receives_whole_page_when_page_exceeds_target_budget():
    rag = object.__new__(RAGPipeline)
    page_text = "Question text\n" + ("context line\n" * 800) + "A) first\nB) second\nC) third\nD) final option"
    point = SimpleNamespace(payload={
        "text": page_text, "source": "paper.pdf", "page": 11,
        "document_id": "selected-doc", "chunk_id": 0,
    })
    prompts = []
    rag.retriever = SimpleNamespace(search=lambda **_kwargs: [], last_metadata={})
    rag.context_builder = ContextBuilder()
    rag.llm = SimpleNamespace(generate=lambda prompt: prompts.append(prompt) or "Question [S1]")
    rag.citation_validator = SimpleNamespace(validate=lambda *_: {"citation_valid": True})
    rag.semantic_verifier = SimpleNamespace(verify=lambda **_: {"verification_status": "NOT_CHECKED"})
    rag.chunk_loader = lambda _document_id: [point]

    rag.ask("Extract the question and all options", document_id="selected-doc")

    assert "D) final option" in prompts[0]


def test_invalid_document_id_is_rejected_before_search():
    retriever = object.__new__(HybridRetriever)
    with pytest.raises(ValueError, match="valid UUID"):
        retriever.search("question", document_id="not-a-uuid")


def test_ranking_metrics_use_supplied_relevance_judgments():
    result = evaluate_ranking(["a", "b", "c"], {"b"}, {"b": 2}, k=3)
    assert result["precision@3"] == pytest.approx(1 / 3)
    assert result["recall@3"] == 1.0
    assert result["mrr"] == pytest.approx(1 / 2)
    assert result["ndcg@3"] == pytest.approx(1 / 1.5849625007)
