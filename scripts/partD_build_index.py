"""Build the persisted Chroma cosine retrieval index for Part D."""

import json
from pathlib import Path

import chromadb
import numpy as np

from src.retrieval import TfidfDenseRetriever, load_help_center, normalize_embeddings


def recursive_split(text, chunk_size=300):
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start = end
    return chunks


def build_index():
    root = Path(".")
    documents, indexed_strings = load_help_center(root / "data" / "help_center.json")
    retriever = TfidfDenseRetriever(indexed_strings)
    embeddings = retriever.document_vectors
    assert embeddings.shape[1] > 0
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-6)

    longest_policy = max(len(row["text"]) for row in documents)
    longest_indexed = max(len(value) for value in indexed_strings)
    chunk_counts = [
        len(recursive_split(indexed_string, 300))
        for indexed_string in indexed_strings
    ]
    assert all(count == 1 for count in chunk_counts)

    store = root / "chroma_store"
    store.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(store))
    try:
        client.delete_collection("zomato_support")
    except Exception:
        pass
    collection = client.create_collection(
        name="zomato_support",
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[row["doc_id"] for row in documents],
        documents=indexed_strings,
        embeddings=embeddings.tolist(),
        metadatas=[
            {"category": row["doc_id"].split("-")[1]}
            for row in documents
        ],
    )

    query = "How much refund for an order cancelled after cooking?"
    query_vector = normalize_embeddings(
        retriever.vectorizer.transform([query]).toarray()
    )
    filtered = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=3,
        where={"category": "RF"},
    )

    print("Collection count:", collection.count())
    print("Embedding dimension:", embeddings.shape[1])
    print("Longest policy text:", longest_policy)
    print("Longest indexed string:", longest_indexed)
    print("300-character chunks:", chunk_counts)
    print("Metadata-filtered query:", json.dumps(filtered, ensure_ascii=False))

    return {
        "collection": collection,
        "retriever": retriever,
        "longest_policy": longest_policy,
        "longest_indexed": longest_indexed,
        "chunk_counts": chunk_counts,
        "filtered": filtered,
    }


if __name__ == "__main__":
    build_index()
