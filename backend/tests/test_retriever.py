from __future__ import annotations

from rag import retriever
from rag.embeddings import EmbeddingError


def _embedding_failure(*args, **kwargs):
    raise EmbeddingError("embedding provider unavailable")


def test_retrieve_uses_lexical_search_when_embeddings_fail(monkeypatch, caplog):
    metadata = [
        {
            "text": "Number patterns grow by adding the same amount each time.",
            "chapter_title": "Patterns in Mathematics",
            "chapter_num": "1",
            "page_start": 3,
        },
        {
            "text": "Shapes have sides, corners, and different geometrical properties.",
            "chapter_title": "Shape patterns",
            "chapter_num": "2",
            "page_start": 12,
        },
    ]
    monkeypatch.setattr(retriever, "RETRIEVAL_MODE", "vector")
    monkeypatch.setattr(retriever, "_load_index", lambda *args: (None, metadata))
    monkeypatch.setattr(retriever, "embed_texts", _embedding_failure)

    results = retriever.retrieve(
        "number patterns",
        "math",
        6,
        chapter="Patterns in Mathematics",
        top_k=2,
    )

    assert len(results) == 1
    assert results[0]["chapter_title"] == "Patterns in Mathematics"
    assert "Number patterns" in results[0]["text"]
    assert "lexical NCERT retrieval" in caplog.text


def test_retrieve_defaults_to_lexical_without_calling_embeddings(monkeypatch):
    metadata = [
        {
            "text": "Number patterns grow by adding the same amount each time.",
            "chapter_title": "Patterns in Mathematics",
            "chapter_num": "1",
            "page_start": 3,
        }
    ]

    def embeddings_must_not_be_called(*args, **kwargs):
        raise AssertionError("Default lexical retrieval must not call embeddings.")

    monkeypatch.setattr(retriever, "RETRIEVAL_MODE", "lexical")
    monkeypatch.setattr(retriever, "_load_index", lambda *args: (None, metadata))
    monkeypatch.setattr(retriever, "embed_texts", embeddings_must_not_be_called)

    results = retriever.retrieve("number patterns", "math", 6, top_k=1)

    assert len(results) == 1
    assert "Number patterns" in results[0]["text"]


def test_retrieve_document_uses_lexical_search_when_embeddings_fail(monkeypatch):
    metadata = [
        {
            "text": "Fractions represent equal parts of a whole.",
            "chapter_title": "Study notes",
            "chapter_num": None,
            "page_start": 1,
        },
        {
            "text": "Plants use sunlight to make food.",
            "chapter_title": "Study notes",
            "chapter_num": None,
            "page_start": 2,
        },
    ]
    monkeypatch.setattr(retriever, "RETRIEVAL_MODE", "vector")
    monkeypatch.setattr(retriever, "_load_custom_index", lambda _: (None, metadata))
    monkeypatch.setattr(retriever, "embed_texts", _embedding_failure)

    results = retriever.retrieve_document("fractions whole", "document-id", top_k=1)

    assert len(results) == 1
    assert "Fractions" in results[0]["text"]
