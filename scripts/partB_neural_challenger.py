"""Train and evaluate the PyTorch neural cancellation challenger."""

import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
TARGET = "cancelled"
MAX_EPOCHS = 60
PATIENCE = 8
BATCH_SIZE = 256


class CancelMLP(nn.Module):
    """Cancellation network: input -> 64 -> BN -> ReLU -> 32 -> BN -> ReLU -> 1."""

    def __init__(self, input_size: int):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.output = nn.Linear(32, 1)
        self.initialize_weights()

    def initialize_weights(self):
        for layer in (self.fc1, self.fc2, self.output):
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, features):
        hidden = F.relu(self.bn1(self.fc1(features)))
        hidden = F.relu(self.bn2(self.fc2(hidden)))
        return self.output(hidden).squeeze(-1)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dense_cancel_features(cancel_pipeline, frame):
    """Use the fitted Stage 2 preprocessing pipeline and convert it to dense arrays."""
    featured = cancel_pipeline["build_features"].transform(frame)
    transformed = cancel_pipeline["preprocessor"].transform(featured)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return np.asarray(transformed, dtype=np.float32)


def train_one_epoch(model, loader, criterion, optimizer):
    """Run one mini-batch training epoch."""
    model.train()
    total_loss = 0.0
    total_rows = 0
    for features, labels in loader:
        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch_size = features.size(0)
        total_loss += float(loss.item()) * batch_size
        total_rows += batch_size
    return total_loss / max(total_rows, 1)


@torch.no_grad()
def evaluate_logits(model, features):
    model.eval()
    tensor = torch.as_tensor(features, dtype=torch.float32)
    return model(tensor).cpu().numpy()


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


def cost_per_1000(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()
    return (120 * fn + 15 * fp) / len(y_true) * 1000


def classification_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "cost": float(cost_per_1000(y_true, predictions)),
        "confusion_matrix": matrix.tolist(),
    }


def parameter_count_formula(input_size):
    linear_parameters = (
        input_size * 64 + 64
        + 64 * 32 + 32
        + 32 * 1 + 1
    )
    batch_norm_parameters = 64 * 2 + 32 * 2
    return linear_parameters + batch_norm_parameters


def main():
    set_seed()
    root = Path(".")

    train = pd.read_csv(root / "data" / "train.csv")
    test = pd.read_csv(root / "data" / "test.csv")
    y_train = train[TARGET].to_numpy(dtype=np.int64)

    cancel_pipeline = joblib.load(root / "models" / "cancel_pipeline.joblib")
    threshold_config = json.loads(
        (root / "models" / "cancel_threshold.json").read_text(encoding="utf-8")
    )
    stage2_threshold = float(threshold_config["threshold"])

    train_features = dense_cancel_features(cancel_pipeline, train)
    test_features = dense_cancel_features(cancel_pipeline, test)
    input_size = train_features.shape[1]

    fit_indices, val_indices = train_test_split(
        np.arange(len(train)),
        test_size=0.20,
        random_state=SEED,
        stratify=y_train,
    )
    fit_indices = np.asarray(fit_indices, dtype=np.int64)
    val_indices = np.asarray(val_indices, dtype=np.int64)

    fit_features = train_features[fit_indices]
    fit_labels = y_train[fit_indices].astype(np.float32)
    val_features = train_features[val_indices]
    val_labels = y_train[val_indices].astype(np.float32)

    fit_dataset = TensorDataset(
        torch.as_tensor(fit_features, dtype=torch.float32),
        torch.as_tensor(fit_labels, dtype=torch.float32),
    )
    fit_loader = DataLoader(
        fit_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    model = CancelMLP(input_size)
    positive_count = int(fit_labels.sum())
    negative_count = int(len(fit_labels) - positive_count)
    positive_weight = negative_count / positive_count
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight], dtype=torch.float32)
    )
    optimizer = Adam(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    formula_parameters = parameter_count_formula(input_size)
    model_parameters = sum(parameter.numel() for parameter in model.parameters())
    assert formula_parameters == model_parameters

    history = []
    best_ap = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    best_state = None

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_loss = train_one_epoch(
            model,
            fit_loader,
            criterion,
            optimizer,
        )

        val_logits = evaluate_logits(model, val_features)
        val_probabilities = 1 / (1 + np.exp(-val_logits))
        val_ap = float(
            average_precision_score(val_labels.astype(np.int64), val_probabilities)
        )
        learning_rate = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_ap)

        history.append({
            "epoch": epoch,
            "loss": epoch_loss,
            "val_pr_auc": val_ap,
            "learning_rate": learning_rate,
        })

        if val_ap > best_ap + 1e-9:
            best_ap = val_ap
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("Neural training did not produce a best state")

    model.load_state_dict(best_state)
    original_best_logits = evaluate_logits(model, val_features)

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    weight_path = models_dir / "cancel_mlp.pt"
    torch.save(best_state, weight_path)

    reloaded_model = CancelMLP(input_size)
    reloaded_model.load_state_dict(
        torch.load(weight_path, map_location="cpu", weights_only=True)
    )
    reloaded_model.eval()
    reloaded_logits = evaluate_logits(reloaded_model, val_features)
    reload_max_difference = float(
        np.max(np.abs(original_best_logits - reloaded_logits))
    )
    assert reload_max_difference < 1e-6

    test_logits = evaluate_logits(reloaded_model, test_features)
    test_probabilities = 1 / (1 + np.exp(-test_logits))
    neural_metrics = classification_metrics(
        test[TARGET].to_numpy(dtype=np.int64),
        test_probabilities,
        stage2_threshold,
    )

    stage2_pipeline = cancel_pipeline
    stage2_probabilities = stage2_pipeline.predict_proba(test)[:, 1]
    stage2_metrics = classification_metrics(
        test[TARGET].to_numpy(dtype=np.int64),
        stage2_probabilities,
        stage2_threshold,
    )

    weight_size = weight_path.stat().st_size

    report_rows = [
        [
            row["epoch"],
            format_number(row["loss"], 8),
            format_number(row["val_pr_auc"], 8),
            format_number(row["learning_rate"], 10),
        ]
        for row in history
    ]

    neural_confusion = neural_metrics["confusion_matrix"]
    stage2_confusion = stage2_metrics["confusion_matrix"]

    recommendation = (
        "Serve the logistic cancellation pipeline unless the neural network's higher "
        "cost-adjusted value justifies its added complexity. The model with the lower "
        "test cost and stronger precision-recall performance is preferable; logistic "
        "regression remains easier to explain and audit for operations teams."
    )

    if (
        neural_metrics["cost"] < stage2_metrics["cost"]
        and neural_metrics["pr_auc"] >= stage2_metrics["pr_auc"]
    ):
        recommendation = (
            "The neural challenger has the lower test operating cost and at least comparable "
            "precision-recall performance, so it can be considered for serving. However, the "
            "Stage 2 pipeline is more interpretable and should be retained as the simpler "
            "fallback unless the accuracy and cost advantage remains stable in monitoring."
        )
    elif stage2_metrics["cost"] <= neural_metrics["cost"]:
        recommendation = (
            "The Stage 2 logistic pipeline should be served. It has the lower test operating "
            "cost and remains substantially more interpretable for operations teams, while "
            "the neural challenger adds training and serving complexity without a sufficient "
            "accuracy or cost advantage."
        )

    report = [
        "# Part B - Neural Cancellation Challenger",
        "",
        "## 17. Architecture",
        "",
        f"- Input features: {input_size}",
        "- Hidden layer 1: 64 units",
        "- Batch normalization: 64 units before ReLU",
        "- Hidden layer 2: 32 units",
        "- Batch normalization: 32 units before ReLU",
        "- Output: 1 unit, linear logits",
        "- Initialization: He (Kaiming normal) for all linear weights",
        f"- Formula parameter count: {formula_parameters}",
        f"- `sum(p.numel())` parameter count: {model_parameters}",
        f"- Parameter counts equal: {'yes' if formula_parameters == model_parameters else 'no'}",
        "",
        "## 18. Loss and Optimizer",
        "",
        f"- Fit-subset positive count: {positive_count}",
        f"- Fit-subset negative count: {negative_count}",
        f"- Positive class weight: {positive_weight:.6f}",
        "- Loss: `BCEWithLogitsLoss` with positive-class weighting",
        "- Optimizer: Adam",
        "- Learning rate: 0.001",
        "",
        "## 19. Validation and Training",
        "",
        f"- Training/validation split: 80/20 of Stage 2 training data",
        f"- Stratified: yes; seed={SEED}",
        f"- Mini-batch size: {BATCH_SIZE}",
        "- Training DataLoader shuffles rows",
        "- Evaluation uses gradient tracking disabled",
        "",
        "## 20. Training History",
        "",
        markdown_table(
            ["Epoch", "Training loss", "Validation PR-AUC", "Learning rate"],
            report_rows,
        ),
        "",
        f"- Best epoch: {best_epoch}",
        f"- Best validation PR-AUC: {best_ap:.8f}",
        f"- Maximum 60 epochs: {'yes' if len(history) <= MAX_EPOCHS else 'no'}",
        f"- Training stopped after: {len(history)} epochs",
        f"- Early-stopping patience: {PATIENCE}",
        f"- Saved weights: `{weight_path.as_posix()}`",
        f"- Saved weight size: {weight_size} bytes ({weight_size / 1024 / 1024:.3f} MB)",
        f"- Reload maximum validation-logit difference: {reload_max_difference:.10f}",
        f"- Reload assertion (< 1e-6): {'passed' if reload_max_difference < 1e-6 else 'failed'}",
        "",
        "## 21. Test Comparison",
        "",
        f"- Shared Stage 2 threshold: {stage2_threshold:.2f}",
        "",
        markdown_table(
            ["Model", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "Cost/1,000"],
            [
                [
                    "Stage 2 logistic",
                    format_number(stage2_metrics["precision"]),
                    format_number(stage2_metrics["recall"]),
                    format_number(stage2_metrics["f1"]),
                    format_number(stage2_metrics["pr_auc"]),
                    format_number(stage2_metrics["roc_auc"]),
                    format_number(stage2_metrics["cost"]),
                ],
                [
                    "Neural challenger",
                    format_number(neural_metrics["precision"]),
                    format_number(neural_metrics["recall"]),
                    format_number(neural_metrics["f1"]),
                    format_number(neural_metrics["pr_auc"]),
                    format_number(neural_metrics["roc_auc"]),
                    format_number(neural_metrics["cost"]),
                ],
            ],
        ),
        "",
        f"- Stage 2 confusion matrix: {stage2_confusion}",
        f"- Neural confusion matrix: {neural_confusion}",
        "",
        "### Recommendation",
        "",
        recommendation,
        "",
    ]

    (root / "reports" / "partB_neural_challenger.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print(f"Input size: {input_size}")
    print(
        f"Parameter count formula={formula_parameters}",
        f"model={model_parameters}",
    )
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation PR-AUC: {best_ap:.8f}")
    print(f"Reload max logit difference: {reload_max_difference:.10f}")
    print(
        "Stage 2:",
        f"precision={stage2_metrics['precision']:.6f}",
        f"recall={stage2_metrics['recall']:.6f}",
        f"F1={stage2_metrics['f1']:.6f}",
        f"PR-AUC={stage2_metrics['pr_auc']:.6f}",
        f"ROC-AUC={stage2_metrics['roc_auc']:.6f}",
        f"cost/1000={stage2_metrics['cost']:.6f}",
    )
    print(
        "Neural:",
        f"precision={neural_metrics['precision']:.6f}",
        f"recall={neural_metrics['recall']:.6f}",
        f"F1={neural_metrics['f1']:.6f}",
        f"PR-AUC={neural_metrics['pr_auc']:.6f}",
        f"ROC-AUC={neural_metrics['roc_auc']:.6f}",
        f"cost/1000={neural_metrics['cost']:.6f}",
    )
    print(f"Saved weights: {weight_size} bytes")
    print("Report written: reports/partB_neural_challenger.md")


if __name__ == "__main__":
    main()
