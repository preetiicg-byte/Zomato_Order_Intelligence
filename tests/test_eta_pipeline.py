"""Automated checks for the saved ETA pipeline."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import build_features


def test_build_features_returns_expected_columns():
    source = pd.read_csv("data/train.csv").head(20)
    freq_counts = pd.read_csv("data/train.csv")["restaurant_id"].value_counts().to_dict()
    featured = build_features(source, freq_counts)

    required = {
        "hour",
        "peak_hour",
        "hour_sin",
        "hour_cos",
        "restaurant_freq",
        "distance_x_rain",
        "distance_band",
    }
    assert required.issubset(featured.columns)
    assert featured["peak_hour"].isin([0, 1]).all()
    assert featured["distance_band"].notna().all()


def test_saved_eta_pipeline_loads_and_predicts_five_rows():
    model_path = Path("models/eta_pipeline.joblib")
    assert model_path.exists(), "Saved ETA pipeline is missing"

    pipeline = joblib.load(model_path)
    test = pd.read_csv("data/test.csv").head(5)
    predictions = pipeline.predict(test)

    assert len(predictions) == 5
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()
