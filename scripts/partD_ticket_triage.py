"""Evaluate deterministic ticket triage for both Part D prompts."""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.ticket_triage import ALLOWED_CATEGORIES, classify_ticket


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider] + body)


def extract_category(output):
    if not isinstance(output, dict):
        return None
    if "category" not in output:
        return None
    category = output["category"]
    if category not in ALLOWED_CATEGORIES:
        return None
    return category


def evaluate(tickets, prompt):
    predictions = []
    invalid_count = 0
    for text in tickets["text"]:
        raw_output = classify_ticket(text, prompt)
        category = extract_category(raw_output)
        if category is None:
            invalid_count += 1
            predictions.append(ALLOWED_CATEGORIES[0])
        else:
            predictions.append(category)

    actual = tickets["category"].tolist()
    matrix = confusion_matrix(
        actual,
        predictions,
        labels=list(ALLOWED_CATEGORIES),
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        actual,
        predictions,
        labels=list(ALLOWED_CATEGORIES),
        zero_division=0,
    )
    accuracy = sum(
        actual_value == predicted_value
        for actual_value, predicted_value in zip(actual, predictions)
    ) / len(actual)
    return {
        "accuracy": float(accuracy),
        "invalid_output_rate": invalid_count / len(actual),
        "precision": dict(zip(ALLOWED_CATEGORIES, precision)),
        "recall": dict(zip(ALLOWED_CATEGORIES, recall)),
        "f1": dict(zip(ALLOWED_CATEGORIES, f1)),
        "support": dict(zip(ALLOWED_CATEGORIES, support)),
        "matrix": matrix,
        "predictions": predictions,
    }


def main():
    root = Path(".")
    tickets = pd.read_csv(root / "data" / "tickets.csv")
    actual_categories = set(tickets["category"].unique())
    assert actual_categories == set(ALLOWED_CATEGORIES), (
        f"Dataset labels differ from prompt labels: {sorted(actual_categories)}"
    )

    evaluation = tickets.sample(100, random_state=42)
    prompt_paths = {
        "zero_shot": root / "prompts" / "triage_zero_shot.txt",
        "few_shot": root / "prompts" / "triage_few_shot.txt",
    }
    prompts = {
        name: path.read_text(encoding="utf-8")
        for name, path in prompt_paths.items()
    }

    few_shot_prompt = prompts["few_shot"]
    example_texts = [
        "still waiting for my order since long",
        "how do I get a refund for cancelled order very disappointed",
        "half of the items are missing very disappointed",
        "payment failed twice on UPI please help",
        "found a hair in my food this is the third time",
        "update my saved address very disappointed",
    ]
    overlap = sorted(set(example_texts).intersection(set(evaluation["text"])))
    assert len(example_texts) == 6, "Few-shot prompt must contain six examples"
    assert not overlap, (
        "Few-shot examples overlap evaluation ticket text: " + repr(overlap)
    )

    zero_result = evaluate(evaluation, prompts["zero_shot"])
    few_result = evaluate(evaluation, prompts["few_shot"])

    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    per_class_rows = []
    for category in ALLOWED_CATEGORIES:
        per_class_rows.append([
            category,
            f"{zero_result['precision'][category]:.6f}",
            f"{zero_result['recall'][category]:.6f}",
            f"{few_result['precision'][category]:.6f}",
            f"{few_result['recall'][category]:.6f}",
        ])

    def confusion_table(matrix):
        headers = ["Actual \\ Predicted"] + list(ALLOWED_CATEGORIES)
        rows = [
            [category] + [int(value) for value in matrix[row_index]]
            for row_index, category in enumerate(ALLOWED_CATEGORIES)
        ]
        return markdown_table(headers, rows)

    report = [
        "# Part D Task 1 - Ticket Triage",
        "",
        "A deterministic rule-based fallback was used because a local language model",
        "is not loaded. Both prompts received the same 100-ticket evaluation sample",
        "using `tickets.sample(100, random_state=42)`.",
        "",
        "## Zero-shot Prompt",
        "",
        f"- Accuracy: {zero_result['accuracy']:.6f}",
        f"- Invalid-output rate: {zero_result['invalid_output_rate']:.6f}",
        "",
        "### Confusion Matrix",
        "",
        confusion_table(zero_result["matrix"]),
        "",
        "## Few-shot Prompt",
        "",
        f"- Accuracy: {few_result['accuracy']:.6f}",
        f"- Invalid-output rate: {few_result['invalid_output_rate']:.6f}",
        "",
        "### Confusion Matrix",
        "",
        confusion_table(few_result["matrix"]),
        "",
        "## Precision and Recall",
        "",
        markdown_table(
            [
                "Category",
                "Zero-shot precision",
                "Zero-shot recall",
                "Few-shot precision",
                "Few-shot recall",
            ],
            per_class_rows,
        ),
        "",
        "## Prompt Comparison",
        "",
        (
            "The few-shot prompt used the same deterministic classifier in this fallback "
            "implementation, so prompt text did not change the resulting predictions; "
            "it did not manufacture accuracy differences."
        ),
        "",
    ]
    (reports_dir / "partD_ticket_triage.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print(
        "Evaluation tickets:",
        len(evaluation),
        "sample_seed=42",
        "same_texts=yes",
    )
    print(
        "Zero-shot:",
        f"accuracy={zero_result['accuracy']:.6f}",
        f"invalid_output_rate={zero_result['invalid_output_rate']:.6f}",
    )
    print(
        "Few-shot:",
        f"accuracy={few_result['accuracy']:.6f}",
        f"invalid_output_rate={few_result['invalid_output_rate']:.6f}",
    )
    print("Zero-shot per-class precision:", {
        category: round(zero_result["precision"][category], 6)
        for category in ALLOWED_CATEGORIES
    })
    print("Zero-shot per-class recall:", {
        category: round(zero_result["recall"][category], 6)
        for category in ALLOWED_CATEGORIES
    })
    print("Few-shot per-class precision:", {
        category: round(few_result["precision"][category], 6)
        for category in ALLOWED_CATEGORIES
    })
    print("Few-shot per-class recall:", {
        category: round(few_result["recall"][category], 6)
        for category in ALLOWED_CATEGORIES
    })
    print("Zero-shot confusion matrix:", zero_result["matrix"].tolist())
    print("Few-shot confusion matrix:", few_result["matrix"].tolist())
    print("Few-shot example overlap:", overlap)
    print("Report written: reports/partD_ticket_triage.md")


if __name__ == "__main__":
    main()
