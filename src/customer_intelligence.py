"""Customer segmentation, anomaly detection, and item-based recommendation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances


BEHAVIOURAL_COLUMNS = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]


def dunn_index(features: np.ndarray, labels: np.ndarray) -> float:
    """Calculate the Dunn index: minimum inter-cluster divided by maximum intra-cluster distance."""
    features = np.asarray(features)
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return 0.0

    distances = pairwise_distances(features)
    maximum_intra_cluster = 0.0
    for label in unique_labels:
        indices = np.flatnonzero(labels == label)
        if len(indices) > 1:
            cluster_distances = distances[np.ix_(indices, indices)]
            maximum_intra_cluster = max(
                maximum_intra_cluster,
                float(cluster_distances.max()),
            )

    minimum_inter_cluster = np.inf
    for label_index, first_label in enumerate(unique_labels):
        first_indices = np.flatnonzero(labels == first_label)
        for second_label in unique_labels[label_index + 1 :]:
            second_indices = np.flatnonzero(labels == second_label)
            cross_distances = distances[np.ix_(first_indices, second_indices)]
            minimum_inter_cluster = min(
                minimum_inter_cluster,
                float(cross_distances.min()),
            )

    if not np.isfinite(minimum_inter_cluster) or maximum_intra_cluster == 0:
        return 0.0
    return float(minimum_inter_cluster / maximum_intra_cluster)


def impute_medians(train, test, numeric_columns):
    """Impute numeric columns using medians learned from train."""
    train_copy = train.copy()
    test_copy = test.copy()
    values = {}
    for column in numeric_columns:
        median = float(train_copy[column].median())
        if pd.isna(median):
            raise ValueError(f"No usable median for {column}")
        train_copy[column] = train_copy[column].fillna(median)
        test_copy[column] = test_copy[column].fillna(median)
        values[column] = median
    return train_copy, test_copy, values


def anomaly_metrics(y_true, y_pred):
    """Return flagged count and precision/recall/F1 against anomaly truth."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    true_positives = int(np.sum((y_true == 1) & (y_pred == 1)))
    false_positives = int(np.sum((y_true == 0) & (y_pred == 1)))
    false_negatives = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "flagged": int(y_pred.sum()),
        "true_positives": true_positives,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def build_mean_centered_item_matrix(ratings, seed=42):
    """Build sparse user-restaurant matrix and mean-centred item columns."""
    if not isinstance(ratings, pd.DataFrame):
        raise TypeError("ratings must be a pandas DataFrame")
    required = {"user_id", "restaurant_id", "rating"}
    if not required.issubset(ratings.columns):
        raise ValueError("ratings is missing required columns")

    global_mean = float(ratings["rating"].mean())
    matrix = ratings.pivot_table(
        index="user_id",
        columns="restaurant_id",
        values="rating",
        aggfunc="mean",
    )
    user_means = ratings.groupby("user_id")["rating"].mean()
    rated_mask = matrix.notna()
    centered = matrix.sub(user_means, axis=0).where(rated_mask, 0.0)
    item_matrix = centered.to_numpy(dtype=float).T
    return matrix, centered, item_matrix, user_means, global_mean


def item_cosine_similarity(item_matrix):
    """Cosine similarity for mean-centred item columns with zeros for unrated entries."""
    item_matrix = np.asarray(item_matrix, dtype=float)
    norms = np.linalg.norm(item_matrix, axis=1)
    dot = item_matrix @ item_matrix.T
    denominator = np.outer(norms, norms)
    similarity = np.divide(
        dot,
        denominator,
        out=np.zeros_like(dot, dtype=float),
        where=denominator > 0,
    )
    return similarity


def predict_item_rating(
    user_id,
    restaurant_id,
    matrix,
    user_means,
    global_mean,
    similarity,
):
    """Predict one rating with the exact Part C weighted-neighbour formula."""
    if user_id not in matrix.index:
        return float(global_mean)

    user_row = matrix.loc[user_id]
    rated_restaurants = [
        int(candidate)
        for candidate in user_row.dropna().index
        if int(candidate) != int(restaurant_id)
    ]
    if not rated_restaurants:
        user_mean = float(user_means.loc[user_id])
        return user_mean

    restaurant_columns = list(matrix.columns)
    restaurant_to_position = {
        int(restaurant): position
        for position, restaurant in enumerate(restaurant_columns)
    }
    target_position = restaurant_to_position.get(int(restaurant_id))
    if target_position is None:
        user_mean = float(user_means.loc[user_id])
        return user_mean

    neighbours = []
    for neighbour_id in rated_restaurants:
        neighbour_position = restaurant_to_position[neighbour_id]
        score = float(similarity[target_position, neighbour_position])
        if score > 0:
            neighbours.append((neighbour_id, score))

    neighbours.sort(key=lambda item: (-item[1], item[0]))
    neighbours = neighbours[:10]
    if not neighbours:
        return float(user_means.loc[user_id])

    user_mean = float(user_means.loc[user_id])
    weighted_sum = 0.0
    absolute_similarity_sum = 0.0
    for neighbour_id, score in neighbours:
        rated_value = float(user_row.loc[neighbour_id])
        centred_rating = rated_value - user_mean
        weighted_sum += score * centred_rating
        absolute_similarity_sum += abs(score)
    if absolute_similarity_sum == 0:
        return user_mean
    return float(user_mean + weighted_sum / absolute_similarity_sum)
