"""Grounded answer and out-of-scope guardrail helpers for Task 4."""

from __future__ import annotations

import json
from pathlib import Path

import chromadb
import numpy as np

from src.retrieval import (
    BM25Retriever,
    TfidfDenseRetriever,
    load_golden_set,
    load_help_center,
    normalize_embeddings,
    reciprocal_rank_fusion,
)


REFUSAL_TEXT = "I don't have information about that. Please contact support."


def top_dense_similarity(question):
    """Return cosine similarity from the persisted Chroma collection."""
    documents, indexed = load_help_center()
    retriever = TfidfDenseRetriever(indexed)
    raw_query_vector = retriever.vectorizer.transform([question]).toarray()
    if not np.any(raw_query_vector):
        return 0.0
    query_vector = normalize_embeddings(raw_query_vector)
    client = chromadb.PersistentClient(path=str(Path("chroma_store")))
    collection = client.get_collection("zomato_support")
    result = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=1,
    )
    distance = float(result["distances"][0][0])
    return 1.0 - distance


def retrieve_best_policy(question):
    """Retrieve the top policy using the Task 3 hybrid RRF fallback."""
    documents, indexed = load_help_center()
    dense = TfidfDenseRetriever(indexed)
    bm25 = BM25Retriever(indexed)
    dense_ranked = dense.query(question, top_k=10)
    bm25_ranked = bm25.query(question, top_k=10)
    hybrid = reciprocal_rank_fusion(dense_ranked, bm25_ranked, k=60)
    position = hybrid[0][0] if hybrid else 0
    return documents[position]


def evidence_terms_overlap(question, policy_text):
    """Require meaningful lexical evidence before claiming a grounded answer."""
    stopwords = {
        "about", "after", "an", "and", "are", "for", "from", "how",
        "is", "my", "of", "on", "or", "that", "the", "to", "until",
        "what", "with", "can", "do", "i", "you", "a",
    }
    import re
    question_terms = {
        term for term in re.findall(r"[a-z0-9]+", question.lower())
        if len(term) >= 4 and term not in stopwords
    }
    policy_terms = set(re.findall(r"[a-z0-9]+", policy_text.lower()))
    return bool(question_terms & policy_terms)


def answer(question, threshold=0.35):
    """Return a grounded policy answer or the exact out-of-scope refusal."""
    similarity = top_dense_similarity(question)
    if similarity < threshold:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "top_similarity": float(similarity),
            "document": None,
        }
    policy = retrieve_best_policy(question)
    if not evidence_terms_overlap(question, policy["text"]):
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "top_similarity": float(similarity),
            "document": None,
        }
    grounded_answer = f"{policy['doc_id']}: {policy['text']}"
    return {
        "answer": grounded_answer,
        "refused": False,
        "top_similarity": float(similarity),
        "document": policy["doc_id"],
    }


def evaluate_threshold(golden_questions, oos_questions, threshold):
    golden_answered = 0
    for question in golden_questions:
        if not answer(question["question"], threshold)["refused"]:
            golden_answered += 1

    oos_refused = 0
    for question in oos_questions:
        if answer(question["question"], threshold)["refused"]:
            oos_refused += 1

    golden_share = golden_answered / len(golden_questions)
    oos_share = oos_refused / len(oos_questions)
    combined = (golden_answered + oos_refused) / (
        len(golden_questions) + len(oos_questions)
    )
    return {
        "threshold": threshold,
        "golden_answered": golden_answered,
        "golden_answered_share": golden_share,
        "oos_refused": oos_refused,
        "oos_refused_share": oos_share,
        "combined_correct_rate": combined,
    }


def choose_threshold(results):
    highest = max(row["combined_correct_rate"] for row in results)
    candidates = [
        row for row in results
        if row["combined_correct_rate"] == highest
    ]
    return min(candidates, key=lambda row: row["threshold"])
