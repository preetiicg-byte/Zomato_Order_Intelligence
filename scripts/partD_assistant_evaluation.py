"""Part D Task 6 deterministic assistant evaluation."""

import json
from pathlib import Path

from src.grounded_answers import answer
from src.retrieval import (
    BM25Retriever,
    TfidfDenseRetriever,
    load_help_center,
    reciprocal_rank_fusion,
)
from src.support_judge import DIMS, deterministic_judge


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider] + body)


def retrieve_policy_text(document_id):
    with open("data/help_center.json", "r", encoding="utf-8") as handle:
        documents = json.load(handle)
    for document in documents:
        if document["doc_id"] == document_id:
            return document["text"]
    return None


def hybrid_hit_at_3(question, expected_doc_id):
    """Return actual hybrid RRF rank and Hit@3 for one available golden question."""
    documents, indexed = load_help_center()
    dense = TfidfDenseRetriever(indexed)
    bm25 = BM25Retriever(indexed)
    dense_ranked = dense.query(question, top_k=10)
    bm25_ranked = bm25.query(question, top_k=10)
    hybrid = reciprocal_rank_fusion(dense_ranked, bm25_ranked, k=60)
    document_positions = {
        document["doc_id"]: position
        for position, document in enumerate(documents)
    }
    expected_position = document_positions[expected_doc_id]
    rank = None
    for current_rank, (position, _score) in enumerate(hybrid, start=1):
        if position == expected_position:
            rank = current_rank
            break
    return rank, rank is not None and rank <= 3


def main():
    root = Path(".")
    with open(root / "data" / "golden_set.json", "r", encoding="utf-8") as handle:
        golden = json.load(handle)

    unavailable_ids = (
        "ZPOL-PY-02",
        "ZPOL-AC-01",
    )
    unavailable_rows = []
    evaluated_rows = []
    score_totals = {dimension: 0 for dimension in DIMS}
    evaluated_count = 0
    missing_human_scores = []

    for position, row in enumerate(golden, start=1):
        result = answer(row["question"], threshold=0.30)
        hybrid_rank, hybrid_hit = hybrid_hit_at_3(
            row["question"],
            row["expected_doc_id"],
        )
        policy_text = retrieve_policy_text(result["document"]) if result["document"] else None
        judge = deterministic_judge(
            row["question"],
            result["answer"],
            policy_text,
        )
        evaluated_count += 1
        for dimension in DIMS:
            score_totals[dimension] += judge[dimension]["score"]
        reasons = "; ".join(
            f"{dimension}: {judge[dimension]['score']} "
            f"({judge[dimension]['reason']})"
            for dimension in DIMS
        )
        evaluated_rows.append([
            position,
            row["expected_doc_id"],
            row["question"],
            "yes" if hybrid_hit else "no",
            "answered" if not result["refused"] else "refused",
            judge["accuracy"]["score"],
            reasons,
        ])
        missing_human_scores.append({
            "question": row["question"],
            "judge_accuracy": judge["accuracy"]["score"],
            "human_accuracy": "PENDING HUMAN EVALUATION",
        })

    for unavailable_id in unavailable_ids:
        unavailable_rows.append([
            15 if unavailable_id == "ZPOL-PY-02" else 16,
            unavailable_id,
            "NOT AVAILABLE",
            "NOT AVAILABLE",
            "NOT EVALUATED",
            "NOT EVALUATED",
            "NOT EVALUATED",
        ])

    component_rows = evaluated_rows + unavailable_rows
    component_rows.sort(key=lambda row: row[0])
    assert len(component_rows) == 16
    assert len(evaluated_rows) == 14
    assert len(unavailable_rows) == 2

    means = {
        dimension: score_totals[dimension] / evaluated_count
        for dimension in DIMS
    }

    human_rows = [
        [
            index,
            row["question"],
            row["judge_accuracy"],
            "PENDING HUMAN EVALUATION",
            "NOT CALCULATED",
        ]
        for index, row in enumerate(missing_human_scores[:8], start=1)
    ]

    report = [
        "# Part D Task 6 - Assistant Evaluation",
        "",
        "## Five-Dimension Judge",
        "",
        "The rubric is defined in `prompts/judge_rubric.txt`. The implementation uses",
        " a deterministic overlap-based scorer, as allowed by the brief.",
        "",
        f"- Evaluated questions: {evaluated_count}",
        "- Unavailable questions: 2",
        "- Missing/unavailable IDs: ZPOL-PY-02 and ZPOL-AC-01",
        "- Human scores: none exist in project files",
        "",
        "## Mean Judge Scores",
        "",
        markdown_table(
            ["Dimension", "Mean score"],
            [[dimension, f"{means[dimension]:.6f}"] for dimension in DIMS],
        ),
        "",
        "Means exclude all unavailable questions and are calculated as:",
        "",
        "`sum(valid dimension scores) / number of evaluated questions`.",
        "",
        "## Component-wise Evaluation",
        "",
        markdown_table(
            [
                "Row",
                "Expected document",
                "Question",
                "Retrieval hit at 3",
                "Threshold guardrail",
                "Judge accuracy",
                "Scores and reasons",
            ],
            component_rows,
        ),
        "",
        "## Human-versus-Judge Accuracy Comparison",
        "",
        markdown_table(
            ["Answer", "Question", "Judge accuracy", "Human accuracy", "Absolute difference"],
            human_rows,
        ),
        "",
        "- Mean absolute difference: NOT CALCULATED",
        "- Share within one point: NOT CALCULATED",
        "- Human scoring status: PENDING HUMAN EVALUATION",
        "",
        "Human completion steps:",
        "",
        "1. Open the eight questions in this table.",
        "2. Grade each answer accuracy from 1 to 5.",
        "3. Replace only `PENDING HUMAN EVALUATION` entries.",
        "4. Rerun this script to calculate mean absolute difference and share within one point.",
        "",
    ]

    report_path = root / "reports" / "partD_support_assistant.md"
    existing = report_path.read_text(encoding="utf-8")
    marker = "## Task 6 -"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip()
    report_path.write_text(existing + "\n\n" + "\n".join(report), encoding="utf-8")

    print("Golden rows: 16")
    print("Evaluated questions:", evaluated_count)
    print("Unavailable questions: 2")
    for dimension in DIMS:
        print(f"{dimension} mean: {means[dimension]:.6f}")
    print("Human comparison: pending")
    print("Report updated: reports/partD_support_assistant.md")


if __name__ == "__main__":
    main()
