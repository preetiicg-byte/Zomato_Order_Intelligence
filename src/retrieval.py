"""Retrieval helpers for the Part D support assistant."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_help_center(path="data/help_center.json"):
    with open(path, "r", encoding="utf-8") as handle:
        documents = json.load(handle)
    indexed = [f"{row['doc_id']}: {row['text']}" for row in documents]
    return documents, indexed


def load_golden_set(path="data/golden_set.json"):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_embeddings(vector_matrix):
    matrix = np.asarray(vector_matrix, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Dense embeddings contain a zero vector")
    normalized = matrix / norms
    if not np.allclose(np.linalg.norm(normalized, axis=1), 1.0, atol=1e-6):
        raise AssertionError("Dense embeddings are not unit length")
    return normalized


class TfidfDenseRetriever:
    """Low-memory dense retriever using TF-IDF cosine similarity."""

    def __init__(self, indexed_documents):
        self.documents = indexed_documents
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            norm="l2",
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.document_vectors = normalize_embeddings(
            self.vectorizer.fit_transform(indexed_documents).toarray()
        )

    def query(self, text, top_k=10):
        query_vector = normalize_embeddings(
            self.vectorizer.transform([text]).toarray()
        )[0]
        scores = self.document_vectors @ query_vector
        order = np.argsort(-scores, kind="stable")
        return [
            (int(position), float(scores[position]))
            for position in order[:top_k]
        ]


def letter_digit_tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Small BM25 implementation with the required letter/digit tokenizer."""

    def __init__(self, indexed_documents, k1=1.5, b=0.75):
        self.documents = indexed_documents
        self.k1 = k1
        self.b = b
        self.tokenized = [letter_digit_tokens(document) for document in indexed_documents]
        self.document_lengths = [len(tokens) for tokens in self.tokenized]
        self.average_length = (
            sum(self.document_lengths) / len(self.document_lengths)
            if self.document_lengths
            else 0.0
        )
        self.document_frequency = Counter()
        for tokens in self.tokenized:
            self.document_frequency.update(set(tokens))
        self.document_count = len(indexed_documents)

    def idf(self, term):
        frequency = self.document_frequency.get(term, 0)
        if frequency == 0:
            return 0.0
        return math.log(
            1 + (self.document_count - frequency + 0.5) / (frequency + 0.5)
        )

    def query(self, text, top_k=10):
        query_terms = letter_digit_tokens(text)
        scores = np.zeros(self.document_count, dtype=float)
        for position, tokens in enumerate(self.tokenized):
            term_counts = Counter(tokens)
            length_normalization = 1 - self.b
            length_normalization += self.b * (
                self.document_lengths[position] / self.average_length
            )
            score = 0.0
            for term in set(query_terms):
                frequency = term_counts.get(term, 0)
                if frequency == 0:
                    continue
                score += self.idf(term) * (
                    frequency * (self.k1 + 1)
                    / (frequency + self.k1 * length_normalization)
                )
            if score > 0:
                scores[position] = score
        order = np.argsort(-scores, kind="stable")
        return [
            (int(position), float(scores[position]))
            for position in order[:top_k]
            if scores[position] > 0
        ]


def reciprocal_rank_fusion(dense_ranked, bm25_ranked, k=60):
    fused = {}
    for rank, (position, _score) in enumerate(dense_ranked, start=1):
        fused[position] = fused.get(position, 0.0) + 1 / (k + rank)
    for rank, (position, _score) in enumerate(bm25_ranked, start=1):
        fused[position] = fused.get(position, 0.0) + 1 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def rerank_hybrid(hybrid_ranked, documents, top_k=10):
    """Cross-encoder fallback: no model downloaded, so preserve hybrid order."""
    del documents
    return list(hybrid_ranked[:top_k])


def rank_for_expected(ranked, expected_position):
    for rank, (position, _score) in enumerate(ranked, start=1):
        if position == expected_position:
            return rank
    return None
