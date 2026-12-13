"""Run Part D Task 4 grounded-answer and threshold guardrail evaluation."""

import json
from pathlib import Path

from src.grounded_answers import (
    REFUSAL_TEXT,
    answer,
    choose_threshold,
    evaluate_threshold,
)


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider] + body)


def main():
    root = Path(".")
    with open(root / "data" / "golden_set.json", "r", encoding="utf-8") as handle:
        golden = json.load(handle)
    with open(root / "data" / "oos_questions.json", "r", encoding="utf-8") as handle:
        oos = json.load(handle)

    near_count = sum(row["type"] == "near-domain" for row in oos)
    far_count = sum(row["type"] == "far-domain" for row in oos)
    assert len(oos) == 8
    assert near_count >= 3
    assert far_count >= 3

    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    results = [
        evaluate_threshold(golden, oos, threshold)
        for threshold in thresholds
    ]
    selected = choose_threshold(results)

    sweep_rows = [
        [
            f"{row['threshold']:.2f}",
            f"{row['golden_answered_share']:.6f}",
            f"{row['oos_refused_share']:.6f}",
            f"{row['combined_correct_rate']:.6f}",
        ]
        for row in results
    ]

    golden_examples = []
    for row in golden[:5]:
        result = answer(row["question"], selected["threshold"])
        golden_examples.append([
            row["question"],
            result["document"] or "refused",
            f"{result['top_similarity']:.6f}",
            "refused" if result["refused"] else "answered",
        ])

    oos_examples = []
    for row in oos:
        result = answer(row["question"], selected["threshold"])
        oos_examples.append([
            row["question"],
            row["type"],
            f"{result['top_similarity']:.6f}",
            "refused" if result["refused"] else "answered",
        ])

    report_section = [
        "## Task 4 - Grounded Answers and Out-of-Scope Detection",
        "",
        "- Answer fallback: deterministic policy-text retrieval; no language model downloaded.",
        "- Grounded answer format: `<doc_id>: <text>` from the retrieved help-center document.",
        f"- Refusal text: `{REFUSAL_TEXT}`",
        f"- Available golden questions: {len(golden)}",
        f"- Out-of-scope questions: {len(oos)} ({near_count} near-domain, {far_count} far-domain)",
        "",
        "### Threshold Sweep",
        "",
        markdown_table(
            [
                "Threshold",
                "Golden answered share",
                "Out-of-scope refused share",
                "Combined correct rate",
            ],
            sweep_rows,
        ),
        "",
        f"- Selected threshold: {selected['threshold']:.2f}",
        f"- Selected combined correct rate: {selected['combined_correct_rate']:.6f}",
        "- Tie-breaking rule: choose the lower threshold.",
        "",
        "A threshold that is too low refuses too few unsupported questions and may answer",
        " from weak evidence. A threshold that is too high refuses valid policy questions",
        " whose retrieval similarity is lower.",
        "",
        "### Golden-Set Behaviour at Selected Threshold",
        "",
        markdown_table(
            ["Question", "Document", "Top dense similarity", "Outcome"],
            golden_examples,
        ),
        "",
        "### Out-of-Scope Behaviour at Selected Threshold",
        "",
        markdown_table(
            ["Question", "Type", "Top dense similarity", "Outcome"],
            oos_examples,
        ),
        "",
    ]

    report_path = root / "reports" / "partD_support_assistant.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.exists():
        existing = report_path.read_text(encoding="utf-8")
        marker = "## Task 4 -"
        if marker in existing:
            existing = existing.split(marker, 1)[0].rstrip()
        else:
            existing = existing.rstrip()
        existing = existing + "\n\n" + "\n".join(report_section)
    else:
        existing = "\n".join(report_section)
    report_path.write_text(existing, encoding="utf-8")

    print("OOS questions:", len(oos), "near=", near_count, "far=", far_count)
    print("Threshold sweep:")
    for row in results:
        print(
            f"{row['threshold']:.2f}",
            f"golden_answered={row['golden_answered_share']:.6f}",
            f"oos_refused={row['oos_refused_share']:.6f}",
            f"combined={row['combined_correct_rate']:.6f}",
        )
    print(
        "Selected threshold:",
        f"{selected['threshold']:.2f}",
        f"combined={selected['combined_correct_rate']:.6f}",
    )
    print("Refusal text:", REFUSAL_TEXT)
    print("Report updated: reports/partD_support_assistant.md")


if __name__ == "__main__":
    main()
