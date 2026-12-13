"""Generate Part E Task 6 fairness, privacy, model-card, and oversight evidence."""

import json
from pathlib import Path

import joblib
import pandas as pd

from src.responsible_ai import (
    CITIES,
    fairness_metrics,
    privacy_inventory,
)


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider] + body)


def format_number(value, digits=6):
    if value is None:
        return "undefined"
    return f"{value:.{digits}f}"


def main():
    root = Path(".")
    test = pd.read_csv(root / "data" / "test.csv")
    cancel_pipeline = joblib.load(root / "models" / "cancel_pipeline.joblib")
    threshold_config = json.loads(
        (root / "models" / "cancel_threshold.json").read_text(encoding="utf-8")
    )
    threshold = float(threshold_config["threshold"])
    probabilities = cancel_pipeline.predict_proba(test)[:, 1]
    fairness = fairness_metrics(test, probabilities, threshold)
    privacy = privacy_inventory(root / "data")

    docs_dir = root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    eta_card = [
        "# ETA Regression Model Card",
        "",
        "## Model overview",
        "A linear-regression ETA pipeline predicts `delivery_time_min`.",
        "",
        "## Intended use",
        "Customer-facing delivery-time estimates and ETA monitoring.",
        "",
        "## Out-of-scope uses",
        "No use for employment, credit, immigration, law enforcement or protected-characteristic decisions.",
        "",
        "## Training data",
        "Synthetic Part A data. Training rows: 9568.",
        "",
        "## Architecture",
        "Saved `FunctionTransformer(build_features)` pipeline, preprocessing and `LinearRegression`.",
        "",
        "## Evaluation metrics",
        "- Baseline test RMSE: 12.769062",
        "- Final test RMSE: 5.796132",
        "- Final test MAE: 4.490553",
        "- Final test R-squared: 0.793912",
        "- Reduction from baseline: 54.608 percent",
        "",
        "## Performance by segment",
        "| City | Test orders | RMSE |",
        "| --- | ---: | ---: |",
        "| Bengaluru | 481 | 5.884854 |",
        "| Delhi | 457 | 5.815723 |",
        "| Hyderabad | 432 | 5.588795 |",
        "| Mumbai | 518 | 5.709121 |",
        "| Pune | 504 | 5.954157 |",
        "",
        "## Known limitations",
        "The data is synthetic, prepared as of order time, and may not represent real-world demand or fraud patterns.",
        "",
        "## Ethical considerations",
        "ETA errors can create customer trust and operational fairness risks. Estimates should not be presented as exact guarantees.",
        "",
        "## Human oversight",
        "Operations teams should investigate persistent segment or drift degradation and retain manual ETA overrides.",
        "",
        "## Model version and details",
        "- Model file: `models/eta_pipeline.joblib`",
        "- Data/hash version: `21870546da58d985cf26d6182c6666f95b8bb8fbf87ac6ba2ee7bbe08e26ed59`",
        "",
    ]

    cancel_card = [
        "# Cancellation-Risk Model Card",
        "",
        "## Model overview",
        "A logistic-regression cancellation-risk pipeline predicts `cancelled = 1`.",
        "",
        "## Intended use",
        "Rank likely cancellations for proactive confirmation and human review.",
        "",
        "## Out-of-scope uses",
        "No automatic exclusion, punitive enforcement, employment, credit or law-enforcement decisions.",
        "",
        "## Training data",
        "Synthetic Part A split. Training rows: 9568. Test rows: 2392. Positive test count: 127.",
        "",
        "## Architecture",
        "Saved `FunctionTransformer(build_features)`, preprocessing and logistic regression.",
        "",
        "## Evaluation metrics",
        "- Selected threshold: 0.14",
        "- Test cost at threshold: INR 5418.060201 per 1000",
        "- Test recall at threshold: 0.267717",
        "- Test precision at threshold: 0.220779",
        "- Test confusion matrix: [[2145, 120], [93, 34]]",
        "- Test cost at 0.5: INR 6327.341137 per 1000",
        "- Never-cancelled dummy accuracy: 0.946906",
        "- No-skill PR-AUC: 0.053094",
        "",
        "## Performance by segment",
        "See the five-city Task 6 fairness table in `docs/verification_log.md`.",
        "",
        "## Known limitations",
        "Positive examples are rare. Small-city TPR/FPR estimates can be unstable.",
        "",
        "## Ethical considerations",
        "False positives cause confirmation cost and customer friction. False negatives miss cancellation risk.",
        "",
        "## Human oversight",
        "Human support should review medium/high-risk bands when the missing three-band evidence is completed.",
        "",
        "## Model version and details",
        "- Model file: `models/cancel_pipeline.joblib`",
        "- Threshold file: `models/cancel_threshold.json`",
        "- Stage 2 selected approach: logistic default",
        "",
    ]

    (docs_dir / "model_card_eta.md").write_text(
        "\n".join(eta_card),
        encoding="utf-8",
    )
    (docs_dir / "model_card_cancel_risk.md").write_text(
        "\n".join(cancel_card),
        encoding="utf-8",
    )

    fairness_rows = []
    for row in fairness["rows"]:
        fairness_rows.append([
            row["city"],
            row["rows"],
            row["positives"],
            row["predicted_positive"],
            format_number(row["selection_rate"], 8),
            format_number(row["tpr"], 8),
            format_number(row["fpr"], 8),
            format_number(row["precision"], 8),
        ])

    privacy_rows = [
        [
            row["file"],
            row["field"],
            row["classification"],
            row["include_in_logs"],
            row["reason"],
        ]
        for row in privacy
    ]

    decisions = [
        "# Responsible-AI Decision Records",
        "",
        "## Decision 1: Deterministic support fallback",
        "- Context: The environment has limited memory and a large local language model is unsafe to download.",
        "- Decision: Use deterministic keyword/BM25/overlap helpers and deterministic guardrails.",
        "- Consequence: Reproducible behavior is preserved, but answer richness is limited.",
        "",
        "## Decision 2: Cancellation threshold 0.14",
        "- Context: The Stage 2 cost sweep found 0.14 minimized training out-of-fold cost.",
        "- Decision: Serve that fixed threshold and report test cost at 0.14 and 0.5.",
        "- Consequence: The operating point improves recall and cost versus 0.5 but creates more false positives.",
        "",
        "## Decision 3: Logistic cancellation model",
        "- Context: The near-tie Stage 2 approaches were chosen by mean precision-recall AUC.",
        "- Decision: Select the default logistic regression.",
        "- Consequence: It is interpretable and reproducible but still affected by class imbalance.",
        "",
        "## Decision 4: No personal-data logging",
        "- Context: Prediction requests may contain quasi-identifiers or identifiers.",
        "- Decision: Log only timestamp, model version, endpoint, prediction, confidence and latency.",
        "- Consequence: Operational metrics remain available without raw request bodies or personal fields.",
        "",
        "## Risk Register",
        "",
        markdown_table(
            ["Risk", "Likelihood", "Impact", "Mitigation"],
            [
                ["Rare positive class destabilizes city metrics", "High", "Medium", "Report denominators and collect more city-positive examples."],
                ["Data or concept drift", "Medium", "High", "Monitor PSI/KS and retrain only after persistent degradation."],
                ["Personal-data exposure", "Low", "High", "Never log raw request fields and store aggregate operational metrics."],
                ["Deterministic support fallback gives incomplete answers", "Medium", "Medium", "Use retrieval evidence and exact refusal behavior."],
                ["Docker unavailable", "High", "Medium", "Preserve Dockerfile and verify on an enabled machine."],
            ],
        ),
    ]

    (docs_dir / "decisions.md").write_text(
        "\n".join(decisions),
        encoding="utf-8",
    )

    report_section = [
        "# Part E Task 6 - Responsible AI",
        "",
        "## Fairness",
        "",
        f"- Cancellation threshold: {threshold:.6f}",
        f"- Demographic parity difference: {format_number(fairness['demographic_parity_difference'], 8)}",
        f"- Equal opportunity difference: {format_number(fairness['equal_opportunity_difference'], 8)}",
        f"- Selection ratio: {format_number(fairness['selection_ratio'], 8)}",
        f"- Selection ratio below 0.80: {'yes' if fairness['selection_ratio_flagged'] else 'no'}",
        "",
        markdown_table(
            [
                "City",
                "Rows",
                "Positives",
                "Predicted positive",
                "Selection rate",
                "TPR",
                "FPR",
                "Precision",
            ],
            fairness_rows,
        ),
        "",
        "Small positive denominators make city TPR and precision estimates unstable.",
        " A practical mitigation is to pool cities for periodic calibration and collect",
        " more positive examples, while reporting city-specific uncertainty. The trade-off",
        " is less granular monitoring and possible masking of small-city differences.",
        "",
        "## Privacy Inventory",
        "",
        f"- Data files inventoried: {len({row['file'] for row in privacy})}",
        f"- CSV/JSON fields inventoried: {len(privacy)}",
        "",
        markdown_table(
            ["File", "Field", "Classification", "Include in logs", "Reason"],
            privacy_rows,
        ),
        "",
        "Pseudonymisation replaces direct identifiers with reversible or linkage-preserving substitutes;",
        " anonymisation removes identifying linkage so that the original individual cannot realistically be recovered.",
        " Prediction logs should store no direct identifiers or raw request fields.",
        "",
        "## Human Oversight",
        "",
        markdown_table(
            ["Risk band", "Probability/threshold range", "Automated action", "Human oversight action", "Expected orders per 1000", "Expected cost"],
            [
                ["1", "NOT AVAILABLE", "No action", "None", "NOT AVAILABLE", "NOT AVAILABLE"],
                ["2", "NOT AVAILABLE", "Proactive confirmation", "Operations review", "NOT AVAILABLE", "NOT AVAILABLE"],
                ["3", "NOT AVAILABLE", "Human support agent review", "Human support agent", "NOT AVAILABLE", "NOT AVAILABLE"],
            ],
        ),
        "",
        "The Part B report documents only the fixed threshold 0.14 and OOF/test cost;",
        " it does not provide three probability-band boundaries, orders per 1000 or band costs.",
        " Those values are therefore not invented.",
        "",
    ]

    report_path = root / "reports" / "partE_responsible_ai.md"
    report_path.write_text("\n".join(report_section), encoding="utf-8")

    verification_path = root / "docs" / "verification_log.md"
    existing = verification_path.read_text(encoding="utf-8")
    marker = "# Part E Task 6"
    if marker in existing:
        existing = existing.split(marker)[0].rstrip()
    verification_path.write_text(
        existing + "\n\n" + "\n".join(report_section),
        encoding="utf-8",
    )

    print("Fairness threshold:", threshold)
    for row in fairness["rows"]:
        print(row)
    print(
        "Aggregate:",
        f"demographic_parity_difference={fairness['demographic_parity_difference']:.8f}",
        f"equal_opportunity_difference={fairness['equal_opportunity_difference']:.8f}",
        f"selection_ratio={fairness['selection_ratio']:.8f}",
    )
    print(
        "Privacy:",
        f"files={len({row['file'] for row in privacy})}",
        f"fields={len(privacy)}",
    )
    print("Human oversight: 3 bands; ranges/counts/costs unavailable")
    print("Model cards:", "docs/model_card_eta.md", "docs/model_card_cancel_risk.md")
    print("Report:", "reports/partE_responsible_ai.md")


if __name__ == "__main__":
    main()
