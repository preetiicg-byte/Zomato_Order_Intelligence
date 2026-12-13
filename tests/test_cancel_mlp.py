"""Automated checks for the Stage 3 neural cancellation challenger."""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.partB_neural_challenger import (
    CancelMLP,
    evaluate_logits,
    parameter_count_formula,
    set_seed,
    train_one_epoch,
)


def test_cancel_mlp_architecture_and_parameter_count():
    model = CancelMLP(29)
    assert isinstance(model.fc1, nn.Linear)
    assert model.fc1.out_features == 64
    assert isinstance(model.bn1, nn.BatchNorm1d)
    assert model.fc2.in_features == 64
    assert model.fc2.out_features == 32
    assert isinstance(model.bn2, nn.BatchNorm1d)
    assert model.output.in_features == 32
    assert model.output.out_features == 1

    formula = parameter_count_formula(29)
    actual = sum(parameter.numel() for parameter in model.parameters())
    assert formula == actual

    logits = model(torch.randn(8, 29))
    assert logits.shape == (8,)
    assert torch.isfinite(logits).all()


def test_one_training_epoch_runs_and_updates_weights():
    set_seed(42)
    model = CancelMLP(29)
    features = torch.randn(300, 29)
    labels = torch.randint(0, 2, (300,), dtype=torch.float32)
    loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.fc1.weight.detach().clone()
    loss = train_one_epoch(model, loader, criterion, optimizer)
    after = model.fc1.weight.detach().clone()

    assert np.isfinite(loss)
    assert not torch.equal(before, after)


def test_saved_weights_reload_and_reproducible_output():
    weight_path = Path("models/cancel_mlp.pt")
    assert weight_path.exists()

    set_seed(42)
    model1 = CancelMLP(29)
    model1.load_state_dict(
        torch.load(weight_path, map_location="cpu", weights_only=True)
    )
    set_seed(42)
    model2 = CancelMLP(29)
    model2.load_state_dict(
        torch.load(weight_path, map_location="cpu", weights_only=True)
    )

    features = np.random.default_rng(42).normal(size=(16, 29)).astype(np.float32)
    logits1 = evaluate_logits(model1, features)
    logits2 = evaluate_logits(model2, features)

    assert logits1.shape == (16,)
    assert np.isfinite(logits1).all()
    assert np.max(np.abs(logits1 - logits2)) < 1e-6
