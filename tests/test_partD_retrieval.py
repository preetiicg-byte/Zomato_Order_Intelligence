"""Tests for Part D Tasks 2 and 3."""

import json
from pathlib import Path

import numpy as np

from src.retrieval import (
    BM25Retriever,
    TfidfDenseRetriever,
    letter_digit_tokens,
    load_golden_set,
    load_help_center,
    reciprocal_rank_fusion,
)
from scripts.partD_build_index import build_index, recursive_split


def test_indexed_strings_and_lengths():
    documents, indexed = load_help_center()
    assert len(documents) == 18
    assert all(
        indexed_value.startswith(row["doc_id"] + ": ")
        for row, indexed_value in zip(documents, indexed)
    )
    longest_policy = max(len(row["text"]) for row in documents)
    longest_indexed = max(len(value) for value in indexed)
    assert longest_policy > 0
    assert longest_indexed > longest_policy


def test_tfidf_embeddings_are_normalized():
    _documents, indexed = load_help_center()
    retriever = TfidfDenseRetriever(indexed)
    norms = np.linalg.norm(retriever.document_vectors, axis=1)
    assert retriever.document_vectors.shape[1] > 0
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_recursive_split_keeps_all_policies_single_chunk():
    _documents, indexed = load_help_center()
    assert all(len(recursive_split(value, 300)) == 1 for value in indexed)


def test_bm25_letter_digit_tokenizer_and_positive_scores():
    assert letter_digit_tokens("ZPOL-GC-04") == ["zpol", "gc", "04"]
    _documents, indexed = load_help_center()
    retriever = BM25Retriever(indexed)
    ranked = retriever.query("ZPOL-GC-04 gift card")
    assert len(ranked) > 0
    assert all(score > 0 for _position, score in ranked)


def test_rrf_uses_k60_and_golden_set_is_not_fabricated():
    golden = load_golden_set()
    assert len(golden) == 14
    assert all(
        row["expected_doc_id"] not in ("ZPOL-PY-02", "ZPOL-AC-01")
        for row in golden
    )
    dense = [(0, 0.9), (1, 0.8)]
    bm25 = [(1, 1.2), (0, 0.7)]
    fused = reciprocal_rank_fusion(dense, bm25, k=60)
    assert fused[0][1] > 0


def test_chroma_index_build_and_metadata_filter():
    result = build_index()
    collection = result["collection"]
    assert collection.count() == 18
    assert result["retriever"].document_vectors.shape[1] > 0
    assert result["filtered"]["ids"]
