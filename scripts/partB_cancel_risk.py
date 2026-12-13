"""Train and evaluate the cancellation-risk stage of the Zomato capstone."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
)


SEED = 42
TARGET = "cancelled"
POS_COST = 15
NEG_COST = 120


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider] + body)


def format_number(value, digits=6):
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "nan"
        return f"{value:.{digits}f}"
    return str(value)


def make_preprocessor(linear=False):
    encoder = OneHotEncoder(
        drop="first" if linear else None,
        handle_unknown="ignore",
    )
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", encoder),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def make_cancel_pipeline(freq_counts, approach, linear=True, scale_pos_weight=None):
    preprocessor = make_preprocessor(linear=linear)
    build = FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
    )

    if approach == "logistic_default":
        model = LogisticRegression(random_state=SEED, max_iter=2000)
    elif approach == "logistic_weighted":
        model = LogisticRegression(
            random_state=SEED,
            max_iter=2000,
            class_weight="balanced",
        )
    elif approach == "smote":
        model = LogisticRegression(random_state=SEED, max_iter=2000)
        return ImbPipeline([
            ("build_features", build),
            ("preprocessor", preprocessor),
            ("sampler", SMOTE(random_state=SEED)),
            ("model", model),
        ])
    elif approach == "random_forest_weighted":
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        )
    elif approach == "xgboost":
        if scale_pos_weight is None:
            raise ValueError("XGBoost requires scale_pos_weight")
        model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            min_child_weight=3,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=float(scale_pos_weight),
            objective="binary:logistic",
            eval_metric="aucpr",
            random_state=SEED,
            n_jobs=-1,
        )
    else:
        raise ValueError("Unknown cancellation approach: " + approach)

    return Pipeline([
        ("build_features", build),
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def confusion_metrics(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return matrix, float(precision), float(recall), float(f1)


def verify_hand_metrics(matrix, precision, recall, f1):
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    hand_precision = tp / (tp + fp) if (tp + fp) else 0.0
    hand_recall = tp / (tp + fn) if (tp + fn) else 0.0
    hand_f1 = (
        2 * hand_precision * hand_recall / (hand_precision + hand_recall)
        if (hand_precision + hand_recall)
        else 0.0
    )
    assert abs(hand_precision - precision) < 1e-12
    assert abs(hand_recall - recall) < 1e-12
    assert abs(hand_f1 - f1) < 1e-12
    return hand_precision, hand_recall, hand_f1


def main():
    root = Path(".")
    train = pd.read_csv(root / "data" / "train.csv")
    test = pd.read_csv(root / "data" / "test.csv")

    train_counts = train[TARGET].value_counts().sort_index().to_dict()
    test_counts = test[TARGET].value_counts().sort_index().to_dict()
    positive_rate_train = float(train[TARGET].mean())
    positive_rate_test = float(test[TARGET].mean())

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train, train[TARGET])
    dummy_accuracy = float(dummy.score(test, test[TARGET]))
    no_skill_probabilities = np.full(len(test), positive_rate_train)
    no_skill_ap = float(average_precision_score(test[TARGET], no_skill_probabilities))

    freq_counts = train["restaurant_id"].value_counts().to_dict()

    # Reporting-only leakage demonstration: deliberately includes post-order features.
    leak_features = ["refund_issued", "delivery_time_min"]
    leak_preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), leak_features),
    ])
    leak_pipeline = Pipeline([
        ("preprocessor", leak_preprocessor),
        ("model", LogisticRegression(random_state=SEED, max_iter=2000)),
    ])
    leak_pipeline.fit(train[leak_features], train[TARGET])
    leak_probabilities = leak_pipeline.predict_proba(test[leak_features])[:, 1]
    leak_test_auc = float(roc_auc_score(test[TARGET], leak_probabilities))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    approach_names = [
        "logistic_default",
        "logistic_weighted",
        "smote",
        "random_forest_weighted",
        "xgboost",
    ]

    oof_predictions = {}
    approach_summary = []
    experiment_rows = []

    for approach in approach_names:
        fold_precision = []
        fold_recall = []
        fold_f1 = []
        fold_ap = []
        fold_roc = []
        fold_oof_probability = np.zeros(len(train), dtype=float)
        fold_oof_filled = np.zeros(len(train), dtype=bool)

        for fold_number, (fit_index, val_index) in enumerate(
            skf.split(train, train[TARGET]),
            start=1,
        ):
            fold_train = train.iloc[fit_index].reset_index(drop=True)
            fold_val = train.iloc[val_index].reset_index(drop=True)
            y_fit = fold_train[TARGET]
            y_val = fold_val[TARGET]

            if approach == "xgboost":
                scale_pos_weight = (
                    (y_fit == 0).sum() / (y_fit == 1).sum()
                )
            else:
                scale_pos_weight = None

            pipeline = make_cancel_pipeline(
                freq_counts,
                approach,
                linear=(approach in ("logistic_default", "logistic_weighted", "smote")),
                scale_pos_weight=scale_pos_weight,
            )
            pipeline.fit(fold_train, y_fit)
            probabilities = pipeline.predict_proba(fold_val)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)

            precision = precision_score(y_val, predictions, zero_division=0)
            recall = recall_score(y_val, predictions, zero_division=0)
            f1 = f1_score(y_val, predictions, zero_division=0)
            ap = average_precision_score(y_val, probabilities)
            roc = roc_auc_score(y_val, probabilities)

            fold_precision.append(float(precision))
            fold_recall.append(float(recall))
            fold_f1.append(float(f1))
            fold_ap.append(float(ap))
            fold_roc.append(float(roc))
            fold_oof_probability[val_index] = probabilities
            fold_oof_filled[val_index] = True

            experiment_rows.append({
                "approach": approach,
                "fold": fold_number,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "precision_recall_auc": ap,
                "roc_auc": roc,
            })

        assert fold_oof_filled.all(), "OOF probabilities do not cover every training row"
        oof_predictions[approach] = fold_oof_probability
        ap_mean = float(np.mean(fold_ap))
        ap_std = float(np.std(fold_ap, ddof=1))
        approach_summary.append({
            "approach": approach,
            "precision_mean": float(np.mean(fold_precision)),
            "precision_std": float(np.std(fold_precision, ddof=1)),
            "recall_mean": float(np.mean(fold_recall)),
            "recall_std": float(np.std(fold_recall, ddof=1)),
            "f1_mean": float(np.mean(fold_f1)),
            "f1_std": float(np.std(fold_f1, ddof=1)),
            "ap_mean": ap_mean,
            "ap_std": ap_std,
            "roc_mean": float(np.mean(fold_roc)),
            "roc_std": float(np.std(fold_roc, ddof=1)),
        })

    best_ap = max(row["ap_mean"] for row in approach_summary)
    top_rows = sorted(
        approach_summary,
        key=lambda row: row["ap_mean"],
        reverse=True,
    )
    chosen_approach = top_rows[0]["approach"]
    top_two_gap = top_rows[0]["ap_mean"] - top_rows[1]["ap_mean"]
    second_fold_std = top_rows[1]["ap_std"]
    near_tie = top_two_gap < second_fold_std

    chosen_oof_probabilities = oof_predictions[chosen_approach]
    y_train = train[TARGET].to_numpy()
    threshold_rows = []
    threshold_costs = {}
    for threshold_int in range(5, 96):
        threshold = threshold_int / 100
        predicted = (chosen_oof_probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_train,
            predicted,
            labels=[0, 1],
        ).ravel()
        cost_per_1000 = (
            NEG_COST * fn + POS_COST * fp
        ) / len(y_train) * 1000
        threshold_costs[threshold] = float(cost_per_1000)
        threshold_rows.append([threshold, int(fp), int(fn), float(cost_per_1000)])

    chosen_threshold = min(threshold_costs, key=threshold_costs.get)
    chosen_threshold_cost_oof = threshold_costs[chosen_threshold]

    if chosen_approach == "xgboost":
        final_scale_pos_weight = (
            (train[TARGET] == 0).sum() / (train[TARGET] == 1).sum()
        )
    else:
        final_scale_pos_weight = None

    final_pipeline = make_cancel_pipeline(
        freq_counts,
        chosen_approach,
        linear=(chosen_approach in ("logistic_default", "logistic_weighted", "smote")),
        scale_pos_weight=final_scale_pos_weight,
    )
    final_pipeline.fit(train, train[TARGET])

    test_probabilities = final_pipeline.predict_proba(test)[:, 1]
    test_default_predictions = (test_probabilities >= 0.5).astype(int)
    test_chosen_predictions = (
        test_probabilities >= chosen_threshold
    ).astype(int)

    default_matrix, default_precision, default_recall, default_f1 = (
        confusion_metrics(test[TARGET], test_default_predictions)
    )
    chosen_matrix, chosen_precision, chosen_recall, chosen_f1 = (
        confusion_metrics(test[TARGET], test_chosen_predictions)
    )

    def test_cost(matrix):
        tn, fp = matrix[0]
        fn, tp = matrix[1]
        return (NEG_COST * fn + POS_COST * fp) / len(test) * 1000

    default_cost = test_cost(default_matrix)
    chosen_cost = test_cost(chosen_matrix)

    # Default and weighted logistic test figures.
    logistic_default_pipeline = make_cancel_pipeline(
        freq_counts,
        "logistic_default",
        linear=True,
    )
    logistic_weighted_pipeline = make_cancel_pipeline(
        freq_counts,
        "logistic_weighted",
        linear=True,
    )
    logistic_default_pipeline.fit(train, train[TARGET])
    logistic_weighted_pipeline.fit(train, train[TARGET])

    logistic_results = []
    for name, pipeline in [
        ("Logistic default", logistic_default_pipeline),
        ("Logistic class-weighted", logistic_weighted_pipeline),
    ]:
        probabilities = pipeline.predict_proba(test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        matrix, precision, recall, f1 = confusion_metrics(test[TARGET], predictions)
        if name == "Logistic default":
            hand_precision, hand_recall, hand_f1 = verify_hand_metrics(
                matrix,
                precision,
                recall,
                f1,
            )
        else:
            hand_precision = precision
            hand_recall = recall
            hand_f1 = f1
        logistic_results.append([
            name,
            int(matrix[0, 0]),
            int(matrix[0, 1]),
            int(matrix[1, 0]),
            int(matrix[1, 1]),
            f1,
            precision,
            recall,
        ])

    default_matrix_result = logistic_results[0]
    default_probabilities = logistic_default_pipeline.predict_proba(test)[:, 1]
    default_predictions = (default_probabilities >= 0.5).astype(int)
    default_matrix_for_hand = confusion_matrix(test[TARGET], default_predictions)
    default_precision_for_hand = precision_score(
        test[TARGET],
        default_predictions,
        zero_division=0,
    )
    default_recall_for_hand = recall_score(
        test[TARGET],
        default_predictions,
        zero_division=0,
    )
    default_f1_for_hand = f1_score(
        test[TARGET],
        default_predictions,
        zero_division=0,
    )
    verify_hand_metrics(
        default_matrix_for_hand,
        default_precision_for_hand,
        default_recall_for_hand,
        default_f1_for_hand,
    )

    # Interpretable decision trees.
    tree_preprocessor = make_preprocessor(linear=False)
    unpruned_tree = Pipeline([
        ("build_features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
        )),
        ("preprocessor", tree_preprocessor),
        ("model", DecisionTreeClassifier(
            criterion="gini",
            random_state=SEED,
        )),
    ])
    unpruned_tree.fit(train, train[TARGET])
    unpruned_train_ap = average_precision_score(
        train[TARGET],
        unpruned_tree.predict_proba(train)[:, 1],
    )
    unpruned_test_ap = average_precision_score(
        test[TARGET],
        unpruned_tree.predict_proba(test)[:, 1],
    )

    pruned_tree = Pipeline([
        ("build_features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
        )),
        ("preprocessor", make_preprocessor(linear=False)),
        ("model", DecisionTreeClassifier(
            criterion="gini",
            max_depth=4,
            min_samples_leaf=50,
            random_state=SEED,
        )),
    ])
    pruned_tree.fit(train, train[TARGET])
    pruned_train_ap = average_precision_score(
        train[TARGET],
        pruned_tree.predict_proba(train)[:, 1],
    )
    pruned_test_ap = average_precision_score(
        test[TARGET],
        pruned_tree.predict_proba(test)[:, 1],
    )

    class_counts = y_train
    class_proportion_0 = np.mean(class_counts == 0)
    class_proportion_1 = np.mean(class_counts == 1)
    hand_gini = 1 - (
        class_proportion_0 ** 2 + class_proportion_1 ** 2
    )
    library_gini = float(
        unpruned_tree["model"].tree_.impurity[0]
    )
    assert abs(hand_gini - library_gini) < 1e-9

    pruned_rules = export_text(
        pruned_tree["model"],
        feature_names=[
            str(name)
            for name in pruned_tree["preprocessor"].get_feature_names_out()
        ],
        max_depth=4,
    )

    # Fit XGBoost for SHAP, even if it was not the chosen approach.
    shap_preprocessor = make_preprocessor(linear=False)
    shap_train_features = shap_preprocessor.fit_transform(
        build_features(train, freq_counts),
    )
    shap_test_features = shap_preprocessor.transform(
        build_features(test, freq_counts),
    )
    shap_feature_names = shap_preprocessor.get_feature_names_out()
    xgb_scale = (
        (train[TARGET] == 0).sum() / (train[TARGET] == 1).sum()
    )
    shap_model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=3,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=float(xgb_scale),
        objective="binary:logistic",
        eval_metric="aucpr",
        random_state=SEED,
        n_jobs=-1,
    )
    shap_model.fit(shap_train_features, train[TARGET])

    shap_explainer = shap.TreeExplainer(shap_model)
    shap_values = shap_explainer.shap_values(shap_test_features)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_values = np.asarray(shap_values)
    mean_absolute_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_absolute_shap)[::-1][:5]

    shap_probabilities = shap_model.predict_proba(shap_test_features)[:, 1]
    highest_index = int(np.argmax(shap_probabilities))
    lowest_index = int(np.argmin(shap_probabilities))
    median_index = int(
        np.argsort(shap_probabilities)[len(shap_probabilities) // 2]
    )

    base_value = shap_explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = np.asarray(base_value).reshape(-1)[0]
    base_value = float(base_value)

    raw_outputs = shap_model.predict(
        shap_test_features,
        output_margin=True,
    )
    shap_order_details = []
    for label, index in [
        ("Highest predicted risk", highest_index),
        ("Near median predicted risk", median_index),
        ("Lowest predicted risk", lowest_index),
    ]:
        reconstructed = base_value + float(shap_values[index].sum())
        assert abs(reconstructed - float(raw_outputs[index])) < 1e-4
        top_feature_positions = np.argsort(
            np.abs(shap_values[index])
        )[::-1][:3]
        contributions = [
            (
                str(shap_feature_names[position]),
                float(shap_values[index, position]),
            )
            for position in top_feature_positions
        ]
        risk_probability = float(shap_probabilities[index])
        direction = "raises" if contributions[0][1] > 0 else "lowers"
        plain_language = (
            f"{label}: the model estimates a cancellation probability of "
            f"{risk_probability:.3f}; the leading feature {direction} the "
            f"risk relative to the model baseline."
        )
        shap_order_details.append({
            "label": label,
            "test_index": index,
            "probability": risk_probability,
            "base_value": base_value,
            "raw_output": float(raw_outputs[index]),
            "reconstructed": reconstructed,
            "contributions": contributions,
            "plain_language": plain_language,
        })

    # Save final fitted pipeline and threshold.
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    cancel_pipeline_path = models_dir / "cancel_pipeline.joblib"
    joblib.dump(final_pipeline, cancel_pipeline_path, compress=3)
    cancel_pipeline_bytes = cancel_pipeline_path.stat().st_size

    threshold_path = models_dir / "cancel_threshold.json"
    threshold_path.write_text(
        json.dumps({
            "threshold": chosen_threshold,
            "selected_by": "training out-of-fold predicted probabilities",
            "false_negative_cost_inr": NEG_COST,
            "false_positive_cost_inr": POS_COST,
            "oof_cost_per_1000": chosen_threshold_cost_oof,
        }, indent=2),
        encoding="utf-8",
    )

    pd.DataFrame(experiment_rows).to_csv(
        root / "experiments" / "cancel_experiment_log.csv",
        index=False,
    )

    report = [
        "# Part B - Cancellation-Risk Classification",
        "",
        "## 9. Framing and Imbalance Diagnostics",
        "",
        f"- Positive class: cancelled = 1",
        f"- Training class counts: {train_counts}",
        f"- Test class counts: {test_counts}",
        f"- Training positive rate: {positive_rate_train:.6f}",
        f"- Test positive rate: {positive_rate_test:.6f}",
        f"- Never-cancelled dummy accuracy on test: {dummy_accuracy:.6f}",
        f"- No-skill precision-recall AUC: {no_skill_ap:.6f}",
        "",
        "Accuracy is misleading because it is dominated by the large completed-order class.",
        " ROC-AUC can look strong while ranking positive and negative cases poorly; precision-recall",
        " AUC directly reflects precision and recall for the rare cancellation class.",
        "",
        "## 10. Leakage Audit",
        "",
        f"- Plain logistic test ROC-AUC with `refund_issued` and `delivery_time_min`: {leak_test_auc:.6f}",
        "",
        "`refund_issued` is recorded after the cancellation outcome, and `delivery_time_min` is a",
        " post-delivery target. Neither is available when a cancellation risk estimate is made.",
        " Both are excluded. `prep_time_min` and `rider_load` were not used as their order-time",
        " availability is not defensible; they remain excluded.",
        "",
        "## 11. Logistic Regression",
        "",
        "### Default and Class-weighted Test Results",
        "",
        markdown_table(
            ["Approach", "TN", "FP", "FN", "TP", "F1", "Precision", "Recall"],
            [
                [
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                    format_number(row[5]),
                    format_number(row[6]),
                    format_number(row[7]),
                ]
                for row in logistic_results
            ],
        ),
        "",
        "- Default confusion matrix:",
        f"  {default_matrix_for_hand.tolist()}",
        f"- Default hand-verified precision: {default_precision_for_hand:.6f}",
        f"- Default hand-verified recall: {default_recall_for_hand:.6f}",
        f"- Default hand-verified F1: {default_f1_for_hand:.6f}",
        "",
        "Five-test-order class-versus-probability differences:",
        "",
        markdown_table(
            ["Test row", "Actual", "Predicted at 0.5", "Predicted probability"],
            [
                [
                    index,
                    int(test.iloc[index][TARGET]),
                    int(default_predictions[index]),
                    format_number(default_probabilities[index], 8),
                ]
                for index in range(5)
            ],
        ),
        "",
        "## 12. Five-Approach Validation Comparison",
        "",
        markdown_table(
            [
                "Approach",
                "Precision",
                "Recall",
                "F1",
                "Precision-recall AUC",
                "ROC-AUC",
                "PR-AUC fold std",
            ],
            [
                [
                    row["approach"],
                    format_number(row["precision_mean"]),
                    format_number(row["recall_mean"]),
                    format_number(row["f1_mean"]),
                    format_number(row["ap_mean"]),
                    format_number(row["roc_mean"]),
                    format_number(row["ap_std"]),
                ]
                for row in approach_summary
            ],
        ),
        "",
        f"- Selected approach by mean precision-recall AUC: `{chosen_approach}`",
        f"- Top-two mean difference: {top_two_gap:.6f}",
        f"- Second approach fold standard deviation: {second_fold_std:.6f}",
        f"- Near-tie: {'yes' if near_tie else 'no'}",
        "",
        "The comparison uses the same stratified 5-fold split for every approach",
        " (`shuffle=True`, `random_state=42`). SMOTE is inside `imblearn.pipeline.Pipeline`,",
        " so it samples only each training fold.",
        "",
        "## 13. Decision Tree and Pruning",
        "",
        f"- Unpruned training precision-recall AUC: {unpruned_train_ap:.6f}",
        f"- Unpruned test precision-recall AUC: {unpruned_test_ap:.6f}",
        f"- Pruned training precision-recall AUC: {pruned_train_ap:.6f}",
        f"- Pruned test precision-recall AUC: {pruned_test_ap:.6f}",
        f"- Hand-computed root Gini: {hand_gini:.12f}",
        f"- Library root Gini: {library_gini:.12f}",
        f"- Root Gini difference: {abs(hand_gini-library_gini):.12g}",
        "",
        "The pruned tree rules (depth 4):",
        "",
        "```text",
        pruned_rules,
        "```",
        "",
        "## 14. Business-Cost Threshold",
        "",
        f"- False negative cost: INR {NEG_COST}",
        f"- False positive cost: INR {POS_COST}",
        f"- Threshold sweep: 0.05 to 0.95 in steps of 0.01",
        f"- Selected threshold from training out-of-fold probabilities: {chosen_threshold:.2f}",
        f"- Selected-threshold OOF cost per 1,000: INR {chosen_threshold_cost_oof:.6f}",
        f"- Test cost at selected threshold: INR {chosen_cost:.6f} per 1,000",
        f"- Test recall at selected threshold: {chosen_recall:.6f}",
        f"- Test precision at selected threshold: {chosen_precision:.6f}",
        f"- Test confusion matrix at selected threshold: {chosen_matrix.tolist()}",
        f"- Test cost at 0.5: INR {default_cost:.6f} per 1,000",
        f"- Test recall at 0.5: {default_recall:.6f}",
        f"- Test precision at 0.5: {default_precision:.6f}",
        f"- Test confusion matrix at 0.5: {default_matrix.tolist()}",
        "",
        "## 15. SHAP Explanations",
        "",
        "### Global Top Five Features",
        "",
        markdown_table(
            ["Feature", "Mean absolute SHAP value"],
            [
                [
                    str(shap_feature_names[index]),
                    format_number(mean_absolute_shap[index], 8),
                ]
                for index in top_indices
            ],
        ),
        "",
        "### Three Test-Order Explanations",
        "",
    ]

    # Append SHAP order details separately for correct Markdown formatting.
    for detail in shap_order_details:
        report.extend([
            f"#### {detail['label']}",
            "",
            f"- Predicted probability: {detail['probability']:.6f}",
            f"- Base value: {detail['base_value']:.8f}",
            f"- Raw model output: {detail['raw_output']:.8f}",
            f"- Base plus sum of SHAP values: {detail['reconstructed']:.8f}",
            "",
            markdown_table(
                ["Top feature", "SHAP contribution"],
                [
                    [feature, format_number(contribution, 8)]
                    for feature, contribution in detail["contributions"]
                ],
            ),
            "",
            detail["plain_language"],
            "",
        ])

    report.extend([
        "## 16. Saved Artefact",
        "",
        f"- Saved pipeline: `{cancel_pipeline_path.as_posix()}`",
        f"- Pipeline size: {cancel_pipeline_bytes} bytes ({cancel_pipeline_bytes / 1024 / 1024:.3f} MB)",
        f"- Threshold file: `{threshold_path.as_posix()}`",
        f"- Selected threshold: {chosen_threshold:.2f}",
        "",
    ])

    (root / "reports" / "partB_cancel_risk.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print(f"Training positive count: {train_counts[1]}")
    print(f"Test positive count: {test_counts[1]}")
    print(f"Dummy accuracy: {dummy_accuracy:.6f}")
    print(f"No-skill precision-recall AUC: {no_skill_ap:.6f}")
    print(f"Leakage-logistic test ROC-AUC: {leak_test_auc:.6f}")
    print(f"Chosen approach: {chosen_approach}")
    print(
        f"Selected threshold: {chosen_threshold:.2f}",
        f"OOF cost/1000: {chosen_threshold_cost_oof:.6f}",
    )
    print(
        f"Test at threshold: cost/1000={chosen_cost:.6f}",
        f"recall={chosen_recall:.6f}",
        f"precision={chosen_precision:.6f}",
    )
    print(
        f"Test at 0.5: cost/1000={default_cost:.6f}",
        f"recall={default_recall:.6f}",
        f"precision={default_precision:.6f}",
    )
    print(
        f"Hand metrics assert passed:",
        f"{default_precision_for_hand:.6f}",
        f"{default_recall_for_hand:.6f}",
        f"{default_f1_for_hand:.6f}",
    )
    print(f"Root Gini: hand={hand_gini:.12f}, library={library_gini:.12f}")
    print(f"SHAP additivity: passed for 3 test orders")
    print(f"Cancellation pipeline size: {cancel_pipeline_bytes} bytes")
    print("Report written: reports/partB_cancel_risk.md")


if __name__ == "__main__":
    main()
