from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from math import log
from pathlib import Path

# Restrict threading at the OS level before importing faiss.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import faiss

from rag.embeddings import EmbeddingError, embed_texts

INDEX_DIR = Path(__file__).resolve().parent / "index"
_INDEX_CACHE: dict[tuple[str, int], faiss.Index] = {}
_META_CACHE: dict[tuple[str, int], list[dict]] = {}
RETRIEVAL_MODE = os.getenv("RAG_RETRIEVAL_MODE", "lexical").strip().lower()
logger = logging.getLogger(__name__)

if RETRIEVAL_MODE not in {"lexical", "vector"}:
    raise ValueError("RAG_RETRIEVAL_MODE must be 'lexical' or 'vector'.")


class NCERTIndexNotFound(FileNotFoundError):
    """Raised when the FAISS index for a subject/grade pair is missing."""


def _normalize_subject(subject: str) -> str:
    return subject.strip().lower()


def _cache_key(subject: str, grade: int) -> tuple[str, int]:
    return (_normalize_subject(subject), int(grade))


def _paths_for(subject: str, grade: int) -> tuple[Path, Path]:
    base_name = f"{_normalize_subject(subject)}_class{grade}"
    return (
        INDEX_DIR / f"{base_name}.faiss",
        INDEX_DIR / f"{base_name}_meta.json",
    )


def _load_index(subject: str, grade: int) -> tuple[faiss.Index, list[dict]]:
    key = _cache_key(subject, grade)
    if key in _INDEX_CACHE and key in _META_CACHE:
        return _INDEX_CACHE[key], _META_CACHE[key]

    index_path, meta_path = _paths_for(subject, grade)
    if not index_path.exists() or not meta_path.exists():
        raise NCERTIndexNotFound(
            f"Missing NCERT index for subject='{_normalize_subject(subject)}', grade={grade}. "
            f"Run `python rag/ingest.py --subject {_normalize_subject(subject)} --grade {grade} "
            f"--pdf_dir data/ncert/class{grade}/{_normalize_subject(subject)}/` first."
        )

    index = faiss.read_index(str(index_path))
    with meta_path.open("r", encoding="utf-8-sig") as meta_file:
        metadata = json.load(meta_file)

    _INDEX_CACHE[key] = index
    _META_CACHE[key] = metadata
    return index, metadata


def _chapter_matches(metadata: dict, chapter: str) -> bool:
    chapter_query = chapter.strip().lower()
    chapter_num = str(metadata.get("chapter_num") or "").strip().lower()
    chapter_title = str(metadata.get("chapter_title") or "").strip().lower()
    return (
        chapter_query == chapter_num
        or chapter_query == chapter_title
        or chapter_query in chapter_title
        or chapter_query == f"chapter {chapter_num}".strip()
    )


def _lexical_retrieve(
    query: str,
    metadata: list[dict],
    chapter: str | None,
    top_k: int,
) -> list[dict]:
    query_terms = Counter(re.findall(r"\w+", query.casefold()))
    if not query_terms or top_k <= 0:
        return []

    documents = []
    document_frequencies: Counter[str] = Counter()
    total_length = 0
    for item in metadata:
        tokens = re.findall(r"\w+", str(item.get("text", "")).casefold())
        if not tokens:
            continue
        frequencies = Counter(tokens)
        documents.append((item, frequencies, len(tokens)))
        document_frequencies.update(frequencies.keys())
        total_length += len(tokens)

    if not documents:
        return []

    document_count = len(documents)
    average_length = total_length / document_count
    results: list[dict] = []
    for item, frequencies, document_length in documents:
        if chapter and not _chapter_matches(item, chapter):
            continue

        bm25_score = 0.0
        for term, query_frequency in query_terms.items():
            term_frequency = frequencies.get(term, 0)
            if not term_frequency:
                continue
            inverse_document_frequency = log(
                1
                + (document_count - document_frequencies[term] + 0.5)
                / (document_frequencies[term] + 0.5)
            )
            length_normalizer = 1.5 * (
                1 - 0.75 + 0.75 * document_length / average_length
            )
            bm25_score += (
                query_frequency
                * inverse_document_frequency
                * term_frequency
                * 2.5
                / (term_frequency + length_normalizer)
            )

        if bm25_score <= 0:
            continue
        results.append(
            {
                "text": item["text"],
                "chapter_title": item.get("chapter_title"),
                "chapter_num": item.get("chapter_num"),
                "page_start": item.get("page_start"),
                "score": 1 / (1 + bm25_score),
            }
        )

    return sorted(results, key=lambda item: item["score"])[:top_k]


def retrieve(
    query: str,
    subject: str,
    grade: int,
    chapter: str = None,
    top_k: int = 5,
) -> list[dict]:
    index, metadata = _load_index(subject, grade)
    if RETRIEVAL_MODE == "lexical":
        return _lexical_retrieve(query, metadata, chapter, top_k)

    try:
        query_embedding = embed_texts([query], task="query")
    except EmbeddingError as exc:
        logger.warning(
            "Embedding search failed; using lexical NCERT retrieval instead: %s",
            exc,
        )
        return _lexical_retrieve(query, metadata, chapter, top_k)

    search_k = index.ntotal if chapter else min(max(top_k, 5), index.ntotal)
    distances, indices = index.search(query_embedding, search_k)

    results: list[dict] = []
    for score, idx in zip(distances[0], indices[0]):
        if idx < 0:
            continue
        item = metadata[idx]
        if chapter and not _chapter_matches(item, chapter):
            continue
        results.append(
            {
                "text": item["text"],
                "chapter_title": item.get("chapter_title"),
                "chapter_num": item.get("chapter_num"),
                "page_start": item.get("page_start"),
                "score": float(score),
            }
        )
        if len(results) >= top_k:
            break

    return sorted(results, key=lambda item: item["score"])


# ---------------------------------------------------------------------------
# Custom document retrieval (student-uploaded material)
#
# Uploaded documents are indexed one-per-document under index/custom/, keyed
# by document_id instead of (subject, grade). No chapter filtering applies —
# the whole document is the retrieval corpus.
# ---------------------------------------------------------------------------

_CUSTOM_INDEX_DIR = INDEX_DIR / "custom"
_CUSTOM_INDEX_CACHE: dict[str, faiss.Index] = {}
_CUSTOM_META_CACHE: dict[str, list[dict]] = {}


class DocumentIndexNotFound(FileNotFoundError):
    """Raised when the FAISS index for an uploaded document is missing."""


def custom_index_paths(document_id: str) -> tuple[Path, Path]:
    return (
        _CUSTOM_INDEX_DIR / f"{document_id}.faiss",
        _CUSTOM_INDEX_DIR / f"{document_id}_meta.json",
    )


def _load_custom_index(document_id: str) -> tuple[faiss.Index, list[dict]]:
    if document_id in _CUSTOM_INDEX_CACHE and document_id in _CUSTOM_META_CACHE:
        return _CUSTOM_INDEX_CACHE[document_id], _CUSTOM_META_CACHE[document_id]

    index_path, meta_path = custom_index_paths(document_id)
    if not index_path.exists() or not meta_path.exists():
        raise DocumentIndexNotFound(f"Missing index for uploaded document '{document_id}'.")

    index = faiss.read_index(str(index_path))
    with meta_path.open("r", encoding="utf-8-sig") as meta_file:
        metadata = json.load(meta_file)

    _CUSTOM_INDEX_CACHE[document_id] = index
    _CUSTOM_META_CACHE[document_id] = metadata
    return index, metadata


def evict_document_index(document_id: str) -> None:
    """Drop a cached index/metadata pair, e.g. after a document is deleted."""
    _CUSTOM_INDEX_CACHE.pop(document_id, None)
    _CUSTOM_META_CACHE.pop(document_id, None)


def retrieve_document(query: str, document_id: str, top_k: int = 5) -> list[dict]:
    index, metadata = _load_custom_index(document_id)
    if RETRIEVAL_MODE == "lexical":
        return _lexical_retrieve(query, metadata, chapter=None, top_k=top_k)

    try:
        query_embedding = embed_texts([query], task="query")
    except EmbeddingError as exc:
        logger.warning(
            "Embedding search failed; using lexical document retrieval instead: %s",
            exc,
        )
        return _lexical_retrieve(query, metadata, chapter=None, top_k=top_k)

    search_k = min(max(top_k, 5), index.ntotal)
    distances, indices = index.search(query_embedding, search_k)

    results: list[dict] = []
    for score, idx in zip(distances[0], indices[0]):
        if idx < 0:
            continue
        item = metadata[idx]
        results.append(
            {
                "text": item["text"],
                "chapter_title": item.get("chapter_title"),
                "chapter_num": item.get("chapter_num"),
                "page_start": item.get("page_start"),
                "score": float(score),
            }
        )
        if len(results) >= top_k:
            break

    return sorted(results, key=lambda item: item["score"])
