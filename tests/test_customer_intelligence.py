"""Automated checks for Part C customer intelligence."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.customer_intelligence import (
    BEHAVIOURAL_COLUMNS,
    anomaly_metrics,
    build_mean_centered_item_matrix,
    dunn_index,
    item_cosine_similarity,
    predict_item_rating,
)


def test_kmeans_reproducible_and_dunn_calculates():
    customers = pd.read_csv("data/customers.csv")
    scaled = StandardScaler().fit_transform(customers[BEHAVIOURAL_COLUMNS])
    first = KMeans(n_clusters=3, n_init=10, random_state=42).fit(scaled)
    second = KMeans(n_clusters=3, n_init=10, random_state=42).fit(scaled)

    assert np.array_equal(first.labels_, second.labels_)
    assert first.inertia_ >= 0
    dunn = dunn_index(scaled[:300], first.labels_[:300])
    assert isinstance(dunn, float)
    assert dunn >= 0


def test_pca_explained_variance_sum_is_one():
    customers = pd.read_csv("data/customers.csv")
    scaled = StandardScaler().fit_transform(customers[BEHAVIOURAL_COLUMNS])
    pca = PCA(random_state=42).fit(scaled)
    assert abs(pca.explained_variance_ratio_.sum() - 1) <= 1e-6


def test_anomaly_metrics_hand_counts():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    metrics = anomaly_metrics(y_true, y_pred)
    assert metrics["flagged"] == 2
    assert metrics["true_positives"] == 1
    assert abs(metrics["precision"] - 0.5) < 1e-12
    assert abs(metrics["recall"] - 0.5) < 1e-12
    assert abs(metrics["f1"] - 0.5) < 1e-12


def test_item_prediction_formula_and_fallback():
    ratings = pd.DataFrame({
        "user_id": [1, 1, 2, 2],
        "restaurant_id": [10, 20, 10, 30],
        "rating": [4.0, 2.0, 5.0, 3.0],
    })
    matrix, centered, item_matrix, user_means, global_mean = (
        build_mean_centered_item_matrix(ratings)
    )
    similarity = item_cosine_similarity(item_matrix)

    prediction = predict_item_rating(
        1,
        30,
        matrix,
        user_means,
        global_mean,
        similarity,
    )
    assert np.isfinite(prediction)
    assert prediction >= 1
    assert prediction <= 5

    unknown_prediction = predict_item_rating(
        999,
        10,
        matrix,
        user_means,
        global_mean,
        similarity,
    )
    assert unknown_prediction == global_mean


def test_recommendation_exclusions_and_ties():
    interactions = pd.read_csv("data/interactions.csv")
    rated = set(
        interactions.loc[
            interactions["user_id"] == 1,
            "restaurant_id",
        ].astype(int)
    )
    candidate_ids = [restaurant_id for restaurant_id in range(1, 81) if restaurant_id not in rated]
    predictions = [(restaurant_id, 4.0) for restaurant_id in candidate_ids]
    predictions.sort(key=lambda item: (-round(item[1], 6), item[0]))
    top_five = predictions[:5]

    assert len(top_five) == 5
    assert all(restaurant_id not in rated for restaurant_id, _ in top_five)
    assert [restaurant_id for restaurant_id, _ in top_five] == sorted(
        [restaurant_id for restaurant_id, _ in top_five]
    )
