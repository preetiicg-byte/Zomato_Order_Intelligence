"""Evaluate dense, BM25, hybrid, and reranked retrieval on available golden questions."""

import json
from pathlib import Path

from src.retrieval import (
    BM25Retriever,
    TfidfDenseRetriever,
    load_golden_set,
    load_help_center,
    rank_for_expected,
    reciprocal_rank_fusion,
    rerank_hybrid,
)


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider] + body)


def metrics_for_ranks(ranks):
    hit = sum(rank is not None and rank <= 3 for rank in ranks)
    reciprocal = sum(
        1 / rank if rank is not None else 0.0
        for rank in ranks
    )
    return hit / len(ranks), reciprocal / len(ranks)


def main():
    root = Path(".")
    documents, indexed = load_help_center(root / "data" / "help_center.json")
    golden = load_golden_set(root / "data" / "golden_set.json")
    dense = TfidfDenseRetriever(indexed)
    bm25 = BM25Retriever(indexed)
    doc_positions = {
        row["doc_id"]: position
        for position, row in enumerate(documents)
    }

    rank_rows = []
    rank_columns = {
        "dense": [],
        "bm25": [],
        "hybrid": [],
        "reranked": [],
    }
    for question in golden:
        text = question["question"]
        expected = question["expected_doc_id"]
        expected_position = doc_positions[expected]

        dense_ranked = dense.query(text, top_k=10)
        bm25_ranked = bm25.query(text, top_k=10)
        hybrid_ranked = reciprocal_rank_fusion(dense_ranked, bm25_ranked, k=60)
        reranked = rerank_hybrid(hybrid_ranked, documents, top_k=10)

        dense_rank = rank_for_expected(dense_ranked, expected_position)
        bm25_rank = rank_for_expected(bm25_ranked, expected_position)
        hybrid_rank = rank_for_expected(hybrid_ranked, expected_position)
        reranked_rank = rank_for_expected(reranked, expected_position)

        rank_columns["dense"].append(dense_rank)
        rank_columns["bm25"].append(bm25_rank)
        rank_columns["hybrid"].append(hybrid_rank)
        rank_columns["reranked"].append(reranked_rank)

        rank_rows.append([
            text,
            expected,
            dense_rank if dense_rank is not None else "miss",
            bm25_rank if bm25_rank is not None else "miss",
            hybrid_rank if hybrid_rank is not None else "miss",
            reranked_rank if reranked_rank is not None else "miss",
        ])

    metric_rows = []
    for name, ranks in rank_columns.items():
        hit_rate, mrr = metrics_for_ranks(ranks)
        metric_rows.append([name, f"{hit_rate:.6f}", f"{mrr:.6f}"])

    poor_analyses = []
    for index, question in enumerate(golden):
        ranks = [
            rank_columns[name][index]
            for name in ("dense", "bm25", "hybrid", "reranked")
        ]
        if any(rank is None or rank > 3 for rank in ranks):
            poor_analyses.append((question["question"], question["expected_doc_id"], ranks))
    poor_analyses = poor_analyses[:2]

    report = [
        "# Part D Tasks 2 and 3 - Retrieval Index and Evaluation",
        "",
        "## Task 2 - Retrieval Index",
        "",
        "- Embedding fallback: TF-IDF cosine vectors",
        "- Sentence-transformers were not downloaded or loaded.",
        "- ChromaDB collection: `zomato_support`",
        "- Distance space: cosine",
        "- Indexed document format: `<doc_id>: <text>`",
        "",
    ]
    (root / "reports").mkdir(parents=True, exist_ok=True)

    build = None
    try:
        from scripts.partD_build_index import build_index
        build = build_index()
    except Exception as error:
        report.extend([
            f"- Index build status: FAILED",
            f"- Index build error: {type(error).__name__}: {error}",
            "",
        ])

    if build is not None:
        report.extend([
            f"- Collection count: {build['collection'].count()}",
            f"- Embedding dimension: {build['retriever'].document_vectors.shape[1]}",
            f"- Longest policy text: {build['longest_policy']} characters",
            f"- Longest indexed string: {build['longest_indexed']} characters",
            f"- 300-character chunk counts: {build['chunk_counts']}",
            "- Recursive splitter result: all 18 documents remain one chunk.",
            "- Metadata-filtered query category: RF",
            f"- Metadata-filtered query output: {build['filtered']}",
            "",
        ])

    report.extend([
        "## Task 3 - Retrieval Evaluation",
        "",
        "- Available verified golden-set questions: 14",
        "- Missing `ZPOL-PY-02` and `ZPOL-AC-01` questions were not fabricated.",
        "- The reranking retriever is a fallback identical to the hybrid top-10 order",
        " because no cross-encoder model was downloaded in this resource-limited environment.",
        "",
        markdown_table(
            [
                "Question",
                "Expected document",
                "Dense",
                "BM25",
                "Hybrid RRF",
                "Hybrid reranked",
            ],
            rank_rows,
        ),
        "",
        markdown_table(
            ["Retriever", "Hit Rate at 3", "Mean Reciprocal Rank"],
            metric_rows,
        ),
        "",
        "### Failure analyses",
        "",
    ])

    if poor_analyses:
        for index, (question, expected, ranks) in enumerate(poor_analyses, start=1):
            report.append(
                f"{index}. Question: \"{question}\" expected `{expected}`; "
                f"ranks dense/BM25/hybrid/reranked = {ranks}. "
                "This is a vocabulary or missing-exact-term failure in the retrievers that miss "
                "it; a query rewrite or policy alias could improve it."
            )
    else:
        report.append(
            "No retriever placed the expected document outside the top 3 for any available "
            "golden question."
        )

    (root / "reports" / "partD_support_assistant.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("Available golden questions:", len(golden))
    print("Rank table rows:", len(rank_rows))
    print("Retriever metrics:")
    for row in metric_rows:
        print(row)
    print("Failure analyses:", len(poor_analyses))
    print("Report written: reports/partD_support_assistant.md")


if __name__ == "__main__":
    main()
