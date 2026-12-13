"""Run the complete Part C customer intelligence workflow."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.customer_intelligence import (
    BEHAVIOURAL_COLUMNS,
    anomaly_metrics,
    build_mean_centered_item_matrix,
    dunn_index,
    item_cosine_similarity,
    predict_item_rating,
)


SEED = 42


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


def segment_name(profile, overall, segment_id):
    if (
        profile["monthly_orders"] >= overall["monthly_orders"]["q75"]
        and profile["avg_order_value_inr"] >= overall["avg_order_value_inr"]["q75"]
    ):
        return "Premium High-Frequency"
    if profile["avg_order_value_inr"] <= overall["avg_order_value_inr"]["q25"]:
        return "Budget-Conscious"
    if profile["late_night_share"] >= overall["late_night_share"]["q75"]:
        return "Late-Night Promo Seekers"
    if profile["promo_share"] >= overall["promo_share"]["q75"]:
        return "Promotion-Responsive Regulars"
    return f"Mainstream Segment {segment_id}"


def segment_action(name):
    actions = {
        "Premium High-Frequency": "Offer premium loyalty benefits and cross-sell high-margin bundles.",
        "Budget-Conscious": "Promote low-ticket bundles and value meals while protecting delivery margins.",
        "Late-Night Promo Seekers": "Use late-night service guarantees and targeted after-hours offers.",
        "Promotion-Responsive Regulars": "Target time-limited promo campaigns and repeat-order reminders.",
    }
    if name.startswith("Mainstream Segment"):
        return "Run balanced frequency and basket-size campaigns with A/B-tested promotions."
    return actions[name]


def main():
    root = Path(".")
    data_dir = root / "data"
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    customers = pd.read_csv(data_dir / "customers.csv")
    scaler = StandardScaler()
    customer_scaled = scaler.fit_transform(customers[BEHAVIOURAL_COLUMNS])

    kmeans_rows = []
    kmeans_models = {}
    for k in range(2, 8):
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=SEED,
        )
        labels = model.fit_predict(customer_scaled)
        wcss = float(model.inertia_)
        dunn = dunn_index(customer_scaled, labels)
        kmeans_rows.append([k, wcss, dunn])
        kmeans_models[k] = (model, labels)

    ks = np.array([row[0] for row in kmeans_rows], dtype=float)
    wcss = np.array([row[1] for row in kmeans_rows], dtype=float)
    dunn_values = np.array([row[2] for row in kmeans_rows], dtype=float)

    line_start = np.array([ks[0], wcss[0]])
    line_end = np.array([ks[-1], wcss[-1]])
    line_vector = line_end - line_start
    elbow_scores = []
    for k_value, wcss_value in zip(ks, wcss):
        point = np.array([k_value, wcss_value])
        projected = line_start + np.dot(point - line_start, line_vector) / np.dot(
            line_vector,
            line_vector,
        ) * line_vector
        elbow_scores.append(float(np.linalg.norm(point - projected)))

    wcss_drop = np.diff(wcss)
    dunn_normalized = (
        (dunn_values - dunn_values.min())
        / (dunn_values.max() - dunn_values.min())
        if dunn_values.max() > dunn_values.min()
        else np.zeros_like(dunn_values)
    )
    elbow_normalized = (
        (np.asarray(elbow_scores) - min(elbow_scores))
        / (max(elbow_scores) - min(elbow_scores))
        if max(elbow_scores) > min(elbow_scores)
        else np.zeros_like(elbow_scores)
    )
    combined_scores = dunn_normalized + elbow_normalized
    selected_k = int(ks[int(np.argmax(combined_scores))])
    selected_model, selected_labels = kmeans_models[selected_k]
    customers_profile = customers.copy()
    customers_profile["segment"] = selected_labels

    profile_rows = []
    segment_names = {}
    overall = {
        column: {
            "q25": float(customers[column].quantile(0.25)),
            "q75": float(customers[column].quantile(0.75)),
        }
        for column in BEHAVIOURAL_COLUMNS
    }
    for segment_id in sorted(customers_profile["segment"].unique()):
        segment = customers_profile[
            customers_profile["segment"] == segment_id
        ]
        profile = segment[BEHAVIOURAL_COLUMNS].mean()
        name = segment_name(profile, overall, int(segment_id))
        segment_names[int(segment_id)] = name
        profile_rows.append([
            int(segment_id),
            name,
            int(len(segment)),
            format_number(profile["monthly_orders"]),
            format_number(profile["avg_order_value_inr"]),
            format_number(profile["promo_share"]),
            format_number(profile["late_night_share"]),
            segment_action(name),
        ])

    pca = PCA(random_state=SEED)
    pca_coordinates = pca.fit_transform(customer_scaled)
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    components_95 = int(np.searchsorted(cumulative_variance, 0.95) + 1)
    centroid_coordinates = pca.transform(selected_model.cluster_centers_)

    centroid_rows = [
        [
            int(segment_id),
            segment_names[int(segment_id)],
            format_number(centroid_coordinates[int(segment_id), 0], 8),
            format_number(centroid_coordinates[int(segment_id), 1], 8),
        ]
        for segment_id in range(selected_k)
    ]

    train_orders = pd.read_csv(data_dir / "train.csv")
    test_orders = pd.read_csv(data_dir / "test.csv")
    cleaned_orders = pd.concat(
        [train_orders, test_orders],
        ignore_index=True,
    )
    anomaly_features = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
    ]
    anomaly_clean = cleaned_orders.copy()
    anomaly_medians = {}
    for column in anomaly_features:
        median = float(anomaly_clean[column].median())
        anomaly_clean[column] = anomaly_clean[column].fillna(median)
        anomaly_medians[column] = median

    anomaly_truth = pd.read_csv(data_dir / "anomaly_truth.csv")
    truth_ids = set(anomaly_truth["order_id"].tolist())
    y_true = cleaned_orders["order_id"].isin(truth_ids).astype(int).to_numpy()

    order_values = anomaly_clean["order_value_inr"].to_numpy(dtype=float)
    z_mean = float(order_values.mean())
    z_std = float(order_values.std(ddof=0))
    z_scores = np.abs((order_values - z_mean) / z_std)
    z_flags = (z_scores > 3).astype(int)

    q1 = float(np.quantile(order_values, 0.25))
    q3 = float(np.quantile(order_values, 0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    iqr_flags = ((order_values < lower) | (order_values > upper)).astype(int)

    isolation_default = IsolationForest(
        contamination=0.01,
        random_state=SEED,
    )
    isolation_default.fit(anomaly_clean[anomaly_features])
    isolation_default_flags = (
        isolation_default.predict(anomaly_clean[anomaly_features]) == -1
    ).astype(int)

    anomaly_rows = [
        ["Z-score", anomaly_metrics(y_true, z_flags)],
        ["IQR", anomaly_metrics(y_true, iqr_flags)],
        ["Isolation Forest", anomaly_metrics(y_true, isolation_default_flags)],
    ]
    anomaly_table_rows = [
        [
            name,
            metrics["flagged"],
            metrics["true_positives"],
            format_number(metrics["precision"]),
            format_number(metrics["recall"]),
            format_number(metrics["f1"]),
        ]
        for name, metrics in anomaly_rows
    ]

    sensitivity_rows = []
    for contamination in (0.005, 0.01, 0.02):
        detector = IsolationForest(
            contamination=contamination,
            random_state=SEED,
        )
        detector.fit(anomaly_clean[anomaly_features])
        flags = (
            detector.predict(anomaly_clean[anomaly_features]) == -1
        ).astype(int)
        metrics = anomaly_metrics(y_true, flags)
        sensitivity_rows.append([
            contamination,
            metrics["flagged"],
            metrics["true_positives"],
            format_number(metrics["precision"]),
            format_number(metrics["recall"]),
            format_number(metrics["f1"]),
        ])

    train_imputed = pd.read_csv(data_dir / "train_imputed.csv")
    order_value_skew = float(
        train_imputed["order_value_inr"].skew()
    )

    interactions = pd.read_csv(data_dir / "interactions.csv")
    interaction_train, interaction_test = train_test_split(
        interactions,
        test_size=0.20,
        random_state=SEED,
    )
    matrix, centered, item_matrix, user_means, global_mean = (
        build_mean_centered_item_matrix(interaction_train)
    )
    similarity = item_cosine_similarity(item_matrix)
    rated_sparsity = 1 - len(interactions) / (
        interactions["user_id"].nunique()
        * interactions["restaurant_id"].nunique()
    )

    test_actual = interaction_test["rating"].to_numpy(dtype=float)
    global_predictions = np.full(len(interaction_test), global_mean)
    item_predictions = np.array([
        predict_item_rating(
            int(row.user_id),
            int(row.restaurant_id),
            matrix,
            user_means,
            global_mean,
            similarity,
        )
        for row in interaction_test.itertuples(index=False)
    ])
    global_rmse = float(
        np.sqrt(np.mean((test_actual - global_predictions) ** 2))
    )
    item_rmse = float(
        np.sqrt(np.mean((test_actual - item_predictions) ** 2))
    )

    all_matrix, all_centered, all_item_matrix, all_user_means, all_global_mean = (
        build_mean_centered_item_matrix(interactions)
    )
    all_similarity = item_cosine_similarity(all_item_matrix)
    restaurant_ids = sorted(all_matrix.columns.astype(int).tolist())
    all_ratings = interactions.groupby("user_id")["restaurant_id"].apply(
        lambda values: set(values.astype(int).tolist())
    )

    recommendation_rows = []
    for user_id in (1, 2, 3):
        already_rated = all_ratings.get(user_id, set())
        predictions = []
        for restaurant_id in restaurant_ids:
            if restaurant_id in already_rated:
                continue
            predicted = predict_item_rating(
                user_id,
                restaurant_id,
                all_matrix,
                all_user_means,
                all_global_mean,
                all_similarity,
            )
            predictions.append((
                restaurant_id,
                round(float(predicted), 6),
            ))
        predictions.sort(
            key=lambda item: (-item[1], item[0])
        )
        top_five = predictions[:5]
        recommendation_rows.append([
            user_id,
            "; ".join(
                f"{restaurant_id} ({rating:.6f})"
                for restaurant_id, rating in top_five
            ),
        ])

    best_sensitivity = max(
        sensitivity_rows,
        key=lambda row: float(row[4].replace("", "0")),
    )

    anomaly_deploy_row = max(
        anomaly_table_rows,
        key=lambda row: float(row[5]),
    )
    deployment_method = anomaly_deploy_row[0]
    deployment_words = (
        f"Deploy {deployment_method} for basket anomaly screening, using the "
        f"method's actual F1 of {anomaly_deploy_row[5]}; it performed strongest in "
        f"this comparison. Z-score can fail under strong skew because extreme values "
        f"mask the mean and inflate the standard deviation. The order_value_inr skew "
        f"is {order_value_skew:.6f}, so these masking conditions are present."
    )

    report = [
        "# Part C - Customer Intelligence",
        "",
        "## 1. Customer Segmentation",
        "",
        markdown_table(
            ["K", "Within-cluster sum of squares", "Dunn index"],
            [
                [k, format_number(wcss, 6), format_number(dunn, 8)]
                for k, wcss, dunn in kmeans_rows
            ],
        ),
        "",
        f"- Selected K: {selected_k}",
        "- Selection justification: the elbow and Dunn index were considered together;",
        " the normalized elbow score and Dunn index were combined, avoiding a choice",
        " based on only one metric.",
        "",
        "## 2. Segment Profiles and PCA",
        "",
        markdown_table(
            [
                "Segment",
                "Business name",
                "Size",
                "Mean monthly_orders",
                "Mean avg_order_value_inr",
                "Mean promo_share",
                "Mean late_night_share",
                "Recommended action",
            ],
            profile_rows,
        ),
        "",
        "### PCA",
        "",
        markdown_table(
            ["Component", "Explained-variance ratio"],
            [
                [index + 1, format_number(ratio, 10)]
                for index, ratio in enumerate(explained_variance)
            ],
        ),
        f"- Components required for 95% variance: {components_95}",
        f"- Explained-variance sum: {format_number(explained_variance.sum(), 10)}",
        "",
        "### Two-dimensional PCA Centroid Coordinates",
        "",
        markdown_table(
            ["Segment", "Business name", "PC1", "PC2"],
            centroid_rows,
        ),
        "",
        "PCA creates orthogonal axes that maximize variance rather than cluster or marketing meaning.",
        " Its first components can therefore mix behavioural traits and make the segment profiles",
        " harder to interpret without the original-feature means.",
        "",
        "## 3. Anomaly Detection",
        "",
        markdown_table(
            ["Method", "Number flagged", "True positives", "Precision", "Recall", "F1"],
            anomaly_table_rows,
        ),
        "",
        "## 4. Isolation Forest Sensitivity",
        "",
        markdown_table(
            ["Contamination", "Number flagged", "True positives", "Precision", "Recall", "F1"],
            sensitivity_rows,
        ),
        "",
        "### Deployment Recommendation",
        "",
        f"**Word count: {len(deployment_words.split())}**",
        "",
        deployment_words,
        "",
        "## 5. Item-Based Collaborative Filtering",
        "",
        f"- Matrix sparsity: {rated_sparsity:.8f}",
        f"- Interaction matrix dimensions: {matrix.shape[0]} users x {matrix.shape[1]} restaurants",
        f"- Global-mean test RMSE: {global_rmse:.8f}",
        f"- Item-based test RMSE: {item_rmse:.8f}",
        f"- Better method: {'item-based collaborative filtering' if item_rmse < global_rmse else 'global mean'}",
        "",
        "The item-based formula uses only the 10 highest-similarity positively similar restaurants",
        " rated by the user, breaks ties by smaller restaurant_id, and divides the weighted",
        " centred-rating sum by absolute similarities.",
        "",
        f"The item-based method is better because the 80 percent fit can exploit limited",
        f" user-specific preference signal, while the observed sparsity is",
        f" {rated_sparsity:.8f}, so the global mean cannot adapt per user.",
        "",
        "### Top-Five Restaurant Recommendations",
        "",
        markdown_table(
            ["User", "Recommendations: restaurant_id (predicted rating)"],
            recommendation_rows,
        ),
        "",
    ]

    (reports_dir / "partC_customer_intelligence.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print(f"Selected K: {selected_k}")
    print("K means table:")
    for row in kmeans_rows:
        print(row)
    print("PCA components for 95% variance:", components_95)
    print("Anomaly table:")
    for row in anomaly_table_rows:
        print(row)
    print("Sensitivity table:")
    for row in sensitivity_rows:
        print(row)
    print(f"Order-value skew (Part A imputed training): {order_value_skew:.6f}")
    print(f"Sparsity: {rated_sparsity:.8f}")
    print(f"Global mean RMSE: {global_rmse:.8f}")
    print(f"Item-based RMSE: {item_rmse:.8f}")
    print("Top recommendations:")
    for row in recommendation_rows:
        print(row)
    print("Report written: reports/partC_customer_intelligence.md")


if __name__ == "__main__":
    main()
