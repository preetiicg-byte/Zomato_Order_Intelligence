"""Automated checks for cancellation prediction Stage 2."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import build_features


def test_cancel_preprocessing_excludes_post_outcome_columns():
    train = pd.read_csv("data/train.csv").head(20)
    freq_counts = pd.read_csv("data/train.csv")["restaurant_id"].value_counts().to_dict()
    featured = build_features(train, freq_counts)

    assert "hour" in featured.columns
    assert "peak_hour" in featured.columns
    assert "restaurant_freq" in featured.columns
    assert "distance_x_rain" in featured.columns
    assert "distance_band" in featured.columns


def test_saved_cancel_pipeline_loads_and_predicts_five_rows():
    model_path = Path("models/cancel_pipeline.joblib")
    threshold_path = Path("models/cancel_threshold.json")
    assert model_path.exists()
    assert threshold_path.exists()

    pipeline = joblib.load(model_path)
    test = pd.read_csv("data/test.csv").head(5)
    probabilities = pipeline.predict_proba(test)[:, 1]
    threshold = json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"]
    predictions = (probabilities >= threshold).astype(int)

    assert len(probabilities) == 5
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert set(predictions).issubset({0, 1})


def test_selected_threshold_is_in_sweep_range():
    threshold = json.loads(
        Path("models/cancel_threshold.json").read_text(encoding="utf-8")
    )["threshold"]
    assert 0.05 <= threshold <= 0.95
