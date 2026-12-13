"""Train and evaluate the ETA regression stage of the Zomato capstone."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
)


SEED = 42
TARGET = "delivery_time_min"


def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def make_pipeline(freq_counts, model, linear=False):
    if linear:
        encoder = OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
        )
    else:
        encoder = OneHotEncoder(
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
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        (
            "build_features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
            ),
        ),
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider] + body)


def main():
    root = Path(".")
    train = pd.read_csv(root / "data" / "train.csv")
    test = pd.read_csv(root / "data" / "test.csv")

    train_hash = hashlib.sha256((root / "data" / "train.csv").read_bytes()).hexdigest()
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    eta_train, eta_val = train_test_split(
        train,
        test_size=0.20,
        random_state=SEED,
    )
    eta_train = eta_train.reset_index(drop=True)
    eta_val = eta_val.reset_index(drop=True)

    experiment_columns = [
        "run_id",
        "model",
        "data_version",
        "params_json",
        "cv_rmse_mean",
        "cv_rmse_std",
        "val_rmse",
        "test_rmse",
        "test_mae",
        "test_r2",
        "notes",
    ]
    experiment_rows = []

    def add_run(run_id, model_name, params, cv_mean="", cv_std="", val_rmse="", test_metrics=None, notes=""):
        test_rmse = ""
        test_mae = ""
        test_r2 = ""
        if test_metrics is not None:
            test_rmse, test_mae, test_r2 = test_metrics
        experiment_rows.append({
            "run_id": run_id,
            "model": model_name,
            "data_version": train_hash,
            "params_json": json.dumps(params, sort_keys=True),
            "cv_rmse_mean": "" if cv_mean is None else cv_mean,
            "cv_rmse_std": "" if cv_std is None else cv_std,
            "val_rmse": "" if val_rmse is None else val_rmse,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "test_r2": test_r2,
            "notes": notes,
        })

    baseline_prediction = np.full(len(test), train[TARGET].mean())
    baseline_test_rmse = rmse(test[TARGET], baseline_prediction)
    baseline_test_mae = mean_absolute_error(test[TARGET], baseline_prediction)
    baseline_test_r2 = r2_score(test[TARGET], baseline_prediction)
    success_target = baseline_test_rmse * 0.70

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    linear_pipeline = make_pipeline(
        freq_counts,
        LinearRegression(),
        linear=True,
    )
    linear_pipeline.fit(eta_train, eta_train[TARGET])
    linear_val_prediction = linear_pipeline.predict(eta_val)
    linear_val_rmse = rmse(eta_val[TARGET], linear_val_prediction)
    add_run(
        "LINEAR",
        "LinearRegression",
        {"fit_intercept": True},
        val_rmse=linear_val_rmse,
        notes="fit on ETA 80 percent part",
    )

    rank_pipeline = make_pipeline(
        freq_counts,
        LinearRegression(),
        linear=True,
    )
    rank_pipeline.fit(eta_train, eta_train[TARGET])
    transformed = rank_pipeline["preprocessor"].transform(
        rank_pipeline["build_features"].transform(eta_train)
    )
    dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    rank_with_intercept = np.linalg.matrix_rank(
        np.column_stack([np.ones(len(dense)), dense])
    )
    rank_shape_columns = dense.shape[1] + 1
    print(
        f"Linear design rank: {rank_with_intercept} "
        f"out of {rank_shape_columns}; shape={dense.shape}"
    )

    linear_model = linear_pipeline["model"]
    linear_feature_names = linear_pipeline["preprocessor"].get_feature_names_out()
    linear_coefficients = pd.Series(
        linear_model.coef_,
        index=linear_feature_names,
    ).sort_values(key=lambda values: values.abs(), ascending=False)
    largest_linear = linear_coefficients.head(3)

    k_rows = []
    k_candidates = {}
    for k in range(3, 32, 2):
        k_pipeline = make_pipeline(
            freq_counts,
            KNeighborsRegressor(n_neighbors=k),
            linear=False,
        )
        cv_scores = cross_validate(
            k_pipeline,
            eta_train,
            eta_train[TARGET],
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
        )
        cv_rmse = -cv_scores["test_score"]
        k_pipeline.fit(eta_train, eta_train[TARGET])
        val_rmse = rmse(
            eta_val[TARGET],
            k_pipeline.predict(eta_val),
        )
        k_candidates[k] = val_rmse
        k_rows.append([
            k,
            f"{cv_rmse.mean():.6f}",
            f"{cv_rmse.std():.6f}",
            f"{val_rmse:.6f}",
        ])
        add_run(
            f"K{k}",
            "KNeighborsRegressor",
            {"n_neighbors": k},
            cv_mean=f"{cv_rmse.mean():.6f}",
            cv_std=f"{cv_rmse.std():.6f}",
            val_rmse=f"{val_rmse:.6f}",
            notes="odd k; 5-fold ETA training CV",
        )
    best_k = min(k_candidates, key=k_candidates.get)

    alpha_grid = np.logspace(-4, 4, 9)
    ridge_rows = []
    ridge_candidates = {}

    def regularised_cv(model_name, estimator, grid):
        search = GridSearchCV(
            make_pipeline(freq_counts, estimator, linear=True),
            {"model__alpha": grid},
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(eta_train, eta_train[TARGET])
        val_rmse = rmse(
            eta_val[TARGET],
            search.predict(eta_val),
        )
        chosen_alpha = search.best_params_["model__alpha"]
        return search, chosen_alpha, val_rmse

    ridge_search, ridge_alpha, ridge_val = regularised_cv(
        "Ridge",
        Ridge(random_state=SEED),
        alpha_grid,
    )
    for params, mean_score, std_score in zip(
        ridge_search.cv_results_["params"],
        ridge_search.cv_results_["mean_test_score"],
        ridge_search.cv_results_["std_test_score"],
    ):
        alpha = params["model__alpha"]
        cv_rmse = -mean_score
        ridge_rows.append([
            format(alpha, ".8g"),
            f"{cv_rmse:.6f}",
            f"{std_score:.6f}",
        ])
        ridge_alpha_pipeline = make_pipeline(
            freq_counts,
            Ridge(alpha=float(alpha)),
            linear=True,
        )
        ridge_alpha_pipeline.fit(eta_train, eta_train[TARGET])
        ridge_val_for_alpha = rmse(
            eta_val[TARGET],
            ridge_alpha_pipeline.predict(eta_val),
        )
        add_run(
            f"RIDGE_{format(alpha, '.8g')}",
            "Ridge",
            {"alpha": float(alpha)},
            cv_mean=f"{cv_rmse:.6f}",
            cv_std=f"{std_score:.6f}",
            val_rmse=f"{ridge_val_for_alpha:.6f}",
            notes="exhaustive grid search; full pipeline",
        )
        ridge_candidates[float(alpha)] = float(ridge_val_for_alpha)

    lasso_pipeline = make_pipeline(
        freq_counts,
        Lasso(random_state=SEED, max_iter=10000),
        linear=True,
    )
    lasso_search = GridSearchCV(
        lasso_pipeline,
        {"model__alpha": alpha_grid},
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    lasso_search.fit(eta_train, eta_train[TARGET])
    lasso_alpha = lasso_search.best_params_["model__alpha"]
    lasso_val = rmse(
        eta_val[TARGET],
        lasso_search.predict(eta_val),
    )
    lasso_rows = []
    lasso_candidate_results = {}
    for params, mean_score, std_score in zip(
        lasso_search.cv_results_["params"],
        lasso_search.cv_results_["mean_test_score"],
        lasso_search.cv_results_["std_test_score"],
    ):
        alpha = params["model__alpha"]
        cv_rmse = -mean_score
        lasso_rows.append([format(alpha, ".8g"), f"{cv_rmse:.6f}", f"{std_score:.6f}"])
        lasso_alpha_pipeline = make_pipeline(
            freq_counts,
            Lasso(alpha=float(alpha), random_state=SEED, max_iter=10000),
            linear=True,
        )
        lasso_alpha_pipeline.fit(eta_train, eta_train[TARGET])
        val = rmse(
            eta_val[TARGET],
            lasso_alpha_pipeline.predict(eta_val),
        )
        lasso_candidate_results[float(alpha)] = float(val)
        add_run(
            f"LASSO_{format(alpha, '.8g')}",
            "Lasso",
            {"alpha": float(alpha)},
            cv_mean=f"{cv_rmse:.6f}",
            cv_std=f"{std_score:.6f}",
            val_rmse=f"{val:.6f}",
            notes="logarithmic grid; 5-fold CV",
        )

    elastic_pipeline = make_pipeline(
        freq_counts,
        ElasticNet(random_state=SEED, max_iter=10000),
        linear=True,
    )
    elastic_search = GridSearchCV(
        elastic_pipeline,
        {
            "model__alpha": alpha_grid,
            "model__l1_ratio": [0.2, 0.5, 0.8],
        },
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    elastic_search.fit(eta_train, eta_train[TARGET])
    elastic_params = elastic_search.best_params_
    elastic_alpha = elastic_params["model__alpha"]
    elastic_l1 = elastic_params["model__l1_ratio"]
    elastic_val = rmse(
        eta_val[TARGET],
        elastic_search.predict(eta_val),
    )
    elastic_rows = []
    elastic_candidate_results = {}
    elastic_cv_rows = []
    for params, mean_score, std_score in zip(
        elastic_search.cv_results_["params"],
        elastic_search.cv_results_["mean_test_score"],
        elastic_search.cv_results_["std_test_score"],
    ):
        alpha = params["model__alpha"]
        l1 = params["model__l1_ratio"]
        cv_rmse = -mean_score
        elastic_cv_rows.append([
            format(alpha, ".8g"),
            format(l1, ".1f"),
            f"{cv_rmse:.6f}",
        ])
        elastic_params_pipeline = make_pipeline(
            freq_counts,
            ElasticNet(
                alpha=float(alpha),
                l1_ratio=float(l1),
                random_state=SEED,
                max_iter=10000,
            ),
            linear=True,
        )
        elastic_params_pipeline.fit(eta_train, eta_train[TARGET])
        val = rmse(
            eta_val[TARGET],
            elastic_params_pipeline.predict(eta_val),
        )
        elastic_candidate_results[(float(alpha), float(l1))] = float(val)
        add_run(
            f"ELASTIC_{format(alpha, '.8g')}_{format(l1, '.1f')}",
            "ElasticNet",
            {"alpha": float(alpha), "l1_ratio": float(l1)},
            cv_mean=f"{cv_rmse:.6f}",
            cv_std=f"{std_score:.6f}",
            val_rmse=f"{val:.6f}",
            notes="logarithmic alpha grid; 5-fold CV",
        )

    lasso_final_model = lasso_search.best_estimator_
    lasso_feature_names = lasso_final_model["preprocessor"].get_feature_names_out()
    lasso_coefficients = pd.Series(
        lasso_final_model["model"].coef_,
        index=lasso_feature_names,
    )
    lasso_zero_features = lasso_coefficients[
        lasso_coefficients.abs() < 1e-12
    ].index.tolist()

    ridge_final_model = ridge_search.best_estimator_
    ridge_zero_coefficients = int(
        np.sum(np.abs(ridge_final_model["model"].coef_) < 1e-12)
    )

    elastic_final_model = elastic_search.best_estimator_

    rf_random_grid = {
        "model__n_estimators": [80, 120, 160, 200],
        "model__max_depth": [6, 10, 14, None],
        "model__min_samples_leaf": [2, 5, 10, 20],
        "model__max_features": ["sqrt", 0.7, 1.0],
    }
    rf_search = RandomizedSearchCV(
        make_pipeline(
            freq_counts,
            RandomForestRegressor(
                random_state=SEED,
                n_jobs=-1,
                bootstrap=True,
                oob_score=False,
            ),
            linear=False,
        ),
        rf_random_grid,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=5,
        random_state=SEED,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(eta_train, eta_train[TARGET])
    rf_val = rmse(
        eta_val[TARGET],
        rf_search.predict(eta_val),
    )
    for params, mean_score, std_score in zip(
        rf_search.cv_results_["params"],
        rf_search.cv_results_["mean_test_score"],
        rf_search.cv_results_["std_test_score"],
    ):
        model_params = {
            key.replace("model__", ""): value
            for key, value in params.items()
        }
        rf_config_pipeline = make_pipeline(
            freq_counts,
            RandomForestRegressor(
                n_estimators=int(model_params["n_estimators"]),
                max_depth=model_params["max_depth"],
                min_samples_leaf=int(model_params["min_samples_leaf"]),
                max_features=model_params["max_features"],
                random_state=SEED,
                n_jobs=-1,
            ),
            linear=False,
        )
        rf_config_pipeline.fit(eta_train, eta_train[TARGET])
        val = rmse(
            eta_val[TARGET],
            rf_config_pipeline.predict(eta_val),
        )
        add_run(
            f"RF_{len(experiment_rows)}",
            "RandomForestRegressor",
            model_params,
            cv_mean=f"{-mean_score:.6f}",
            cv_std=f"{std_score:.6f}",
            val_rmse=f"{val:.6f}",
            notes="randomized search, 20 configurations",
        )

    rf_oob_pipeline = make_pipeline(
        freq_counts,
        RandomForestRegressor(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=5,
            max_features=1.0,
            bootstrap=True,
            oob_score=True,
            random_state=SEED,
            n_jobs=-1,
        ),
        linear=False,
    )
    rf_oob_pipeline.fit(eta_train, eta_train[TARGET])
    rf_oob_r2 = float(rf_oob_pipeline["model"].oob_score_)
    rf_oob_val_r2 = r2_score(
        eta_val[TARGET],
        rf_oob_pipeline.predict(eta_val),
    )
    rf_test_r2_reporting = r2_score(
        test[TARGET],
        rf_oob_pipeline.predict(test),
    )

    rf_val_permutation = permutation_importance(
        rf_oob_pipeline,
        eta_val,
        eta_val[TARGET],
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=SEED,
        n_jobs=-1,
    )
    feature_names = rf_oob_pipeline["preprocessor"].get_feature_names_out()
    rf_feature_importances = pd.Series(
        rf_oob_pipeline["model"].feature_importances_,
        index=feature_names,
    ).sort_values(ascending=False)
    permutation_series = pd.Series(
        rf_val_permutation.importances_mean,
        index=eta_val.columns,
    ).sort_values(ascending=False)

    xgb_preprocessor = make_pipeline(
        freq_counts,
        XGBRegressor(
            n_estimators=1,
            random_state=SEED,
        ),
        linear=False,
    )[:-1]
    xgb_preprocessor.fit(eta_train)
    eta_train_xgb = xgb_preprocessor.transform(eta_train)
    eta_val_xgb = xgb_preprocessor.transform(eta_val)

    xgb_model = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=3,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=-1,
        early_stopping_rounds=30,
        eval_metric="rmse",
    )
    xgb_model.fit(
        eta_train_xgb,
        eta_train[TARGET],
        eval_set=[(eta_val_xgb, eta_val[TARGET])],
        verbose=False,
    )
    xgb_val = rmse(
        eta_val[TARGET],
        xgb_model.predict(eta_val_xgb),
    )
    best_xgb_iteration = int(xgb_model.best_iteration)
    add_run(
        "XGB",
        "XGBoost",
        {
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_weight": 3,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "early_stopping_rounds": 30,
        },
        val_rmse=f"{xgb_val:.6f}",
        notes=f"early stopping; best_iteration={best_xgb_iteration}",
    )

    val_candidates = {}
    val_candidates["LINEAR"] = (linear_val_rmse, linear_pipeline)
    val_candidates["KNN"] = (
        k_candidates[best_k],
        make_pipeline(
            freq_counts,
            KNeighborsRegressor(n_neighbors=best_k),
            linear=False,
        ).fit(eta_train, eta_train[TARGET]),
    )
    val_candidates["RIDGE"] = (ridge_val, ridge_search.best_estimator_)
    val_candidates["LASSO"] = (lasso_val, lasso_search.best_estimator_)
    val_candidates["ELASTICNET"] = (elastic_val, elastic_search.best_estimator_)
    val_candidates["RANDOM_FOREST"] = (rf_val, rf_search.best_estimator_)
    val_candidates["XGBOOST"] = (xgb_val, None)

    chosen_name, (chosen_val_rmse, chosen_pipeline) = min(
        val_candidates.items(),
        key=lambda item: item[1][0],
    )

    if chosen_name == "XGBOOST":
        chosen_pipeline = make_pipeline(
            freq_counts,
            XGBRegressor(
                n_estimators=max(best_xgb_iteration + 1, 1),
                learning_rate=0.05,
                max_depth=6,
                min_child_weight=3,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                random_state=SEED,
                n_jobs=-1,
            ),
            linear=False,
        )

    chosen_pipeline.fit(train, train[TARGET])
    test_prediction = chosen_pipeline.predict(test)
    final_test_rmse = rmse(test[TARGET], test_prediction)
    final_test_mae = mean_absolute_error(test[TARGET], test_prediction)
    final_test_r2 = r2_score(test[TARGET], test_prediction)

    add_run(
        "FINAL",
        chosen_name,
        (
            {"n_neighbors": best_k}
            if chosen_name == "KNN"
            else {"chosen_validation_rmse": float(chosen_val_rmse)}
        ),
        val_rmse=f"{chosen_val_rmse:.6f}",
        test_metrics=(f"{final_test_rmse:.6f}", f"{final_test_mae:.6f}", f"{final_test_r2:.6f}"),
        notes="selected on ETA validation only; refit on all 9568 training rows",
    )

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "eta_pipeline.joblib"
    joblib.dump(chosen_pipeline, model_path, compress=3)
    model_bytes = model_path.stat().st_size
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    residuals = test[TARGET].to_numpy(dtype=float) - test_prediction
    residual_mean = float(residuals.mean())
    residual_std = float(residuals.std(ddof=1))

    city_rows = []
    for city in sorted(test["city"].dropna().unique()):
        mask = test["city"].eq(city)
        city_rows.append([
            city,
            int(mask.sum()),
            f"{rmse(test.loc[mask, TARGET], test_prediction[mask]):.6f}",
        ])

    distance_rows = []
    distance_mask_missing = test["distance_km"].isna()
    missing_rmse = rmse(
        test.loc[distance_mask_missing, TARGET],
        test_prediction[distance_mask_missing.to_numpy()],
    )
    missing_residual_std = float(
        residuals[distance_mask_missing.to_numpy()].std(ddof=1)
    )
    band_specs = [
        ("short", test["distance_km"].ge(0) & test["distance_km"].lt(3)),
        ("medium", test["distance_km"].ge(3) & test["distance_km"].lt(8)),
        ("long", test["distance_km"].ge(8)),
    ]
    for name, mask in band_specs:
        mask_array = mask.to_numpy()
        if mask_array.any():
            distance_rows.append([
                name,
                int(mask_array.sum()),
                f"{rmse(test.loc[mask, TARGET], test_prediction[mask_array]):.6f}",
            ])

    distance_rows.append([
        "distance missing",
        int(distance_mask_missing.sum()),
        f"{missing_rmse:.6f}",
    ])

    experiment_df = pd.DataFrame(experiment_rows, columns=experiment_columns)
    experiments_dir = root / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    experiment_df.to_csv(experiments_dir / "experiment_log.csv", index=False)

    report = [
        "# Part B - ETA Regression Model",
        "",
        "## 1. Problem Framing",
        "",
        "- Target: `delivery_time_min`",
        "- Problem type: supervised regression",
        "- Success metric: RMSE in minutes",
        "- Baseline: training-set mean predicted for every order",
        f"- Baseline test RMSE: {baseline_test_rmse:.6f} minutes",
        f"- Baseline test MAE: {baseline_test_mae:.6f} minutes",
        f"- Baseline test R-squared: {baseline_test_r2:.6f}",
        f"- 30 percent RMSE target: {success_target:.6f} minutes or lower",
        f"- Selected model: {chosen_name}",
        f"- Final test RMSE: {final_test_rmse:.6f} minutes",
        "- Result:",
        (
            "The final model meets the 30 percent RMSE reduction criterion."
            if final_test_rmse <= success_target
            else "The final model does not meet the 30 percent RMSE reduction criterion."
        ),
        "",
        "## 2. Feature Engineering and Leakage Register",
        "",
        "`build_features(df, freq_counts)` joins restaurants, derives hour and peak-hour features,"
        " creates cyclical hour features, encodes restaurant frequency once from training data,"
        " and creates a rain-distance interaction and distance band.",
        " It is the first step of every saved pipeline through `FunctionTransformer`.",
        " Frequency counts use no target.",
        "",
        markdown_table(
            ["Order column", "Included?", "Reason"],
            [
                ["order_id", "No", "Identifier with no predictive meaning."],
                ["customer_id", "No", "Customer identifier; omitted to avoid identity memorization."],
                ["restaurant_id", "Indirectly", "Frequency-encoded through training counts."],
                ["order_ts", "Derived", "Hour, peak-hour and cyclical hour features are used."],
                ["city", "Yes", "Known geographic context at estimate time."],
                ["items", "Yes", "Likely known when an ETA is requested."],
                ["order_value_inr", "Yes", "Known at order time."],
                ["distance_km", "Yes", "Known from route/order context."],
                ["prep_time_min", "No", "Not reliably known as an ETA input for future orders."],
                ["rider_load", "No", "Rider-load value may not be known when the estimate is shown."],
                ["weather", "Yes", "Weather context is available at estimate time."],
                ["payment_mode", "Yes", "Known from the order."],
                ["promo_used", "Yes", "Known from the order."],
                ["delivery_time_min", "No", "Target."],
                ["cancelled", "No", "Post-order outcome and target-adjacent leakage."],
                ["refund_issued", "No", "Post-order outcome."],
                ["is_value_outlier", "No", "Part A auxiliary flag; omitted from the serving feature set."],
            ],
        ),
        "",
        f"- Linear-family design matrix shape: {dense.shape}",
        f"- Linear-family design matrix columns plus intercept: {rank_shape_columns}",
        f"- Full column rank: {rank_with_intercept}",
        f"- Rank equals column count plus intercept: {'yes' if rank_with_intercept == rank_shape_columns else 'no'}",
        "",
        "## 3. Linear and Distance-based Models",
        "",
        "### K cross-validation",
        "",
        markdown_table(
            ["k", "Mean CV RMSE", "CV standard deviation", "ETA validation RMSE"],
            k_rows,
        ),
        f"- Best k by ETA validation RMSE: {best_k}",
        "",
        "### Three Largest Linear Coefficients",
        "",
        markdown_table(
            ["Feature", "Coefficient (minutes)", "Interpretation"],
            [
                [
                    feature,
                    f"{coefficient:.6f}",
                    "For a one-unit standardized or transformed feature change, the model changes ETA by this many minutes, holding others fixed.",
                ]
                for feature, coefficient in largest_linear.items()
            ],
        ),
        "",
        "## 4. Regularisation",
        "",
        "### Ridge grid",
        "",
        markdown_table(["Alpha", "CV RMSE", "CV standard deviation"], ridge_rows),
        f"- Chosen Ridge alpha: {ridge_alpha:.8g}",
        f"- Ridge validation RMSE: {ridge_val:.6f}",
        f"- Ridge coefficients smaller than 1e-12: {ridge_zero_coefficients}",
        "",
        "### Lasso grid",
        "",
        markdown_table(["Alpha", "CV RMSE", "CV standard deviation"], lasso_rows),
        f"- Chosen Lasso alpha: {lasso_alpha:.8g}",
        f"- Lasso validation RMSE: {lasso_val:.6f}",
        f"- Lasso coefficients exactly or numerically zero: {len(lasso_zero_features)}",
        "",
        "Lasso zeroed features:",
        "",
        markdown_table(
            ["Feature"],
            [[feature] for feature in lasso_zero_features],
        ),
        "",
        "Lasso can set coefficients exactly to zero because the L1 penalty has a sparse solution;"
        " Ridge's L2 penalty shrinks coefficients toward zero but retains the full feature set.",
        "",
        "### ElasticNet grid",
        "",
        markdown_table(
            ["Alpha", "l1_ratio", "CV RMSE"],
            elastic_cv_rows,
        ),
        f"- Chosen ElasticNet alpha: {elastic_alpha:.8g}",
        f"- Chosen l1_ratio: {elastic_l1:.1f}",
        f"- ElasticNet validation RMSE: {elastic_val:.6f}",
        "",
        "## 5. Tree Ensembles",
        "",
        f"- Random forest OOB R-squared: {rf_oob_r2:.6f}",
        f"- Random forest ETA-validation R-squared: {rf_oob_val_r2:.6f}",
        f"- Random forest held-out test R-squared, reporting only: {rf_test_r2_reporting:.6f}",
        f"- XGBoost best iteration: {best_xgb_iteration}",
        f"- XGBoost ETA-validation RMSE: {xgb_val:.6f}",
        "",
        "### Random Forest Impurity Importance",
        "",
        markdown_table(
            ["Feature", "Importance"],
            [
                [feature, f"{importance:.8f}"]
                for feature, importance in rf_feature_importances.head(5).items()
            ],
        ),
        "",
        "### Random Forest Permutation Importance",
        "",
        markdown_table(
            ["Feature", "Mean importance"],
            [
                [feature, f"{importance:.8f}"]
                for feature, importance in permutation_series.head(5).items()
            ],
        ),
        "",
        "Impurity and permutation importance can disagree because impurity importance is based"
        " on training splits and is biased toward feature properties, while permutation importance"
        " directly measures validation RMSE degradation.",
        "",
        "## 6. Validation and Experiment Tracking",
        "",
        "- The test set was used only once for the selected model.",
        "- Every validation RMSE was calculated on the fixed 80/20 ETA validation split."
        " The 80 percent ETA training part was used for that model fit.",
        f"- Data/hash version: `{train_hash}`",
        f"- Experiment rows: {len(experiment_df)}",
        "",
        "The complete experiment log is recorded in `experiments/experiment_log.csv`.",
        "",
        "## 7. Residual and Segment Analysis",
        "",
        f"- Residual mean (actual minus predicted): {residual_mean:.6f} minutes",
        f"- Residual standard deviation: {residual_std:.6f} minutes",
        "",
        "### RMSE by City",
        "",
        markdown_table(["City", "Test orders", "RMSE"], city_rows),
        "",
        "### RMSE by Distance Band",
        "",
        markdown_table(
            ["Band", "Test orders", "RMSE"],
            [
                ["short: 0 <= distance < 3", distance_rows[0][1], distance_rows[0][2]],
                ["medium: 3 <= distance < 8", distance_rows[1][1], distance_rows[1][2]],
                ["long: distance >= 8", distance_rows[2][1], distance_rows[2][2]],
                ["distance missing", distance_rows[3][1], distance_rows[3][2]],
            ],
        ),
        "",
        f"- Residual standard deviation for distance-missing rows: {missing_residual_std:.6f}",
        "",
        "The distance bands show the observed error pattern in the test set.",
        " A growing band RMSE would indicate widening uncertainty and should be presented as"
        " an ETA range or confidence note; a stable pattern means the point estimate is consistent.",
        f" A typical ETA estimate is off by about {final_test_mae:.2f} minutes.",
        "",
        "## 8. Saved Artefact",
        "",
        f"- Saved pipeline: `{model_path.as_posix()}`",
        f"- File size: {model_bytes} bytes ({model_bytes / 1024 / 1024:.3f} MB)",
        f"- SHA-256: `{model_hash}`",
        "",
        "The saved pipeline starts with `build_features` and contains the fitted preprocessing.",
        " A model file must never be loaded from an untrusted source.",
        "",
    ]

    (root / "reports" / "partB_eta_model.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print(f"Baseline test RMSE: {baseline_test_rmse:.6f}")
    print(f"30 percent target RMSE: {success_target:.6f}")
    print(f"Chosen model: {chosen_name}")
    print(
        f"FINAL test RMSE={final_test_rmse:.6f}",
        f"MAE={final_test_mae:.6f}",
        f"R2={final_test_r2:.6f}",
    )
    print(f"Model size: {model_bytes} bytes")
    print(f"Model SHA-256: {model_hash}")
    print(f"Experiment rows: {len(experiment_df)}")
    print("Report written: reports/partB_eta_model.md")


if __name__ == "__main__":
    main()
