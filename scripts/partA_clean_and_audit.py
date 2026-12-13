"""Run the complete Part A data foundation and statistical audit."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders, flag_outliers, impute_train_test


SELECTED_MISSING_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITY_ORDER = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER_ORDER = ["clear", "rain", "heavy_rain"]


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join([header, divider] + body)


def format_number(value, digits=6):
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "nan"
        return f"{value:.{digits}f}"
    return str(value)


def main():
    root = Path(".")
    data_dir = root / "data"
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(
        data_dir / "orders.csv",
        keep_default_na=False,
        na_values=[""],
    )
    raw_copy = raw.copy(deep=True)
    raw_row_count = len(raw)

    cleaned, audit = clean_orders(raw)

    assert not cleaned.duplicated().any(), "Cleaned data contains duplicate rows"
    assert set(cleaned["city"].unique()) == set(CITY_ORDER), (
        f"Unexpected city values: {sorted(cleaned['city'].unique())}"
    )
    assert (cleaned["items"] >= 1).all(), "Cleaned items contains a value below 1"
    assert cleaned["distance_km"].dropna().gt(0).all(), (
        "Cleaned distance_km contains a non-positive value"
    )
    assert cleaned["order_ts"].notna().all(), "Cleaned order_ts contains missing values"
    lower_bound = pd.Timestamp("2026-01-01 00:00")
    upper_bound = pd.Timestamp("2026-04-30 23:59")
    assert cleaned["order_ts"].between(lower_bound, upper_bound).all(), (
        "Cleaned order_ts contains a timestamp outside the required window"
    )
    assert pd.api.types.is_numeric_dtype(cleaned["order_value_inr"]), (
        "order_value_inr is not numeric"
    )
    print(f"Cleaned row count: {len(cleaned)}")

    train, test = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=42,
        stratify=cleaned["cancelled"],
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    train, test, outlier_audit = flag_outliers(train, test)
    train.to_csv(data_dir / "train.csv", index=False)
    test.to_csv(data_dir / "test.csv", index=False)
    print(
        "Split sizes:",
        f"train={len(train)},",
        f"test={len(test)}",
    )
    print(
        "Outlier counts:",
        f"train={outlier_audit['train_flagged']},",
        f"test={outlier_audit['test_flagged']}",
    )

    train_imputed, test_imputed, imputation_values = impute_train_test(train, test)
    train_imputed.to_csv(data_dir / "train_imputed.csv", index=False)
    test_imputed.to_csv(data_dir / "test_imputed.csv", index=False)

    assert raw.equals(raw_copy), "The raw in-memory orders data changed unexpectedly"
    assert pd.read_csv(
        data_dir / "train.csv",
        keep_default_na=False,
        na_values=[""],
    ).isna()[SELECTED_MISSING_COLUMNS].sum().sum() == train[SELECTED_MISSING_COLUMNS].isna().sum().sum()

    print("Imputation values:")
    for column, value in imputation_values.items():
        print(f"  {column}: {value}")
    print(
        "Imputed missing values:",
        f"train={int(train_imputed.isna().sum().sum())},",
        f"test={int(test_imputed.isna().sum().sum())}",
    )

    restaurants = pd.read_csv(data_dir / "restaurants.csv")
    customers = pd.read_csv(data_dir / "customers.csv")
    customers = customers.drop(columns=["city"])

    merged = train_imputed.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
    )
    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )
    assert not (merged["_merge_restaurant"] == "left_only").any(), (
        "The restaurant merge has unmatched training rows"
    )
    assert not (merged["_merge_customer"] == "left_only").any(), (
        "The customer merge has unmatched training rows"
    )
    merge_restaurant_unmatched = int(
        (merged["_merge_restaurant"] == "left_only").sum()
    )
    merge_customer_unmatched = int(
        (merged["_merge_customer"] == "left_only").sum()
    )
    print(
        "Merge unmatched:",
        f"restaurant={merge_restaurant_unmatched},",
        f"customer={merge_customer_unmatched}",
    )

    pandas_city_weather = (
        merged.groupby(["city", "weather"], observed=True)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )

    pandas_city_60 = (
        merged.assign(delivery_over_60=merged["delivery_time_min"] > 60)
        .groupby("city", observed=True)["delivery_over_60"]
        .mean()
        .mul(100)
        .reindex(CITY_ORDER)
    )

    delivery = merged["delivery_time_min"].to_numpy(dtype=float)
    city_array = merged["city"].to_numpy(dtype=str)
    weather_array = merged["weather"].to_numpy(dtype=str)

    numpy_city_60 = np.array([
        100 * delivery[city_array == city][
            delivery[city_array == city] > 60
        ].size / delivery[city_array == city].size
        if (city_array == city).sum() > 0
        else 0.0
        for city in CITY_ORDER
    ])
    pandas_city_60_array = pandas_city_60.to_numpy(dtype=float)
    city60_max_difference = float(
        np.max(np.abs(numpy_city_60 - pandas_city_60_array))
    )
    assert city60_max_difference <= 1e-6, (
        "Pandas and NumPy per-city percentages differ beyond 1e-6"
    )

    numpy_mean_matrix = np.array([
        [
            delivery[(city_array == city) & (weather_array == weather)].mean()
            if ((city_array == city) & (weather_array == weather)).any()
            else np.nan
            for weather in WEATHER_ORDER
        ]
        for city in CITY_ORDER
    ])
    pandas_mean_matrix = (
        merged.pivot_table(
            index="city",
            columns="weather",
            values="delivery_time_min",
            aggfunc="mean",
            observed=True,
        )
        .reindex(index=CITY_ORDER, columns=WEATHER_ORDER)
        .to_numpy(dtype=float)
    )
    matrix_max_difference = float(
        np.nanmax(np.abs(numpy_mean_matrix - pandas_mean_matrix))
    )
    assert matrix_max_difference <= 1e-6, (
        "Pandas and NumPy mean matrices differ beyond 1e-6"
    )
    print(f"NumPy/Pandas per-city percentage maximum difference: {city60_max_difference:.12f}")
    print(f"NumPy/Pandas 5x3 matrix maximum difference: {matrix_max_difference:.12f}")

    skewness_delivery = float(train_imputed["delivery_time_min"].skew())
    skewness_value = float(train_imputed["order_value_inr"].skew())
    skewness_delivery_log = float(
        np.log1p(train_imputed["delivery_time_min"].clip(lower=0)).skew()
    )
    skewness_value_log = float(
        np.log1p(train_imputed["order_value_inr"].clip(lower=0)).skew()
    )

    correlation = train_imputed.select_dtypes(include=[np.number]).corr(
        numeric_only=True
    )["delivery_time_min"].drop(labels=["delivery_time_min"], errors="ignore")
    correlation = correlation.dropna().sort_values(key=lambda values: values.abs(), ascending=False)
    top_correlations = correlation.head(3)

    # Data-quality dimensions from the raw and cleaning stages.
    raw_accuracy_mask = (
        raw_copy["items"].eq(0)
        | pd.to_numeric(raw_copy["distance_km"], errors="coerce").lt(0)
    )
    accuracy_affected = int(raw_accuracy_mask.sum())
    raw_completeness_mask = raw_copy[SELECTED_MISSING_COLUMNS].isna().any(axis=1)
    weather_na_count = int(raw_copy["weather"].eq("NA").sum())
    completeness_affected = int(raw_completeness_mask.sum())
    raw_date_formats = raw_copy["order_ts"].astype("string").str.contains(
        r"(?:^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$|^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$)",
        regex=True,
    )
    consistency_affected = int(
        (
            raw_copy["city"].astype("string").str.strip().str.lower().ne(
                raw_copy["city"].astype("string").str.strip().str.title().str.lower()
            )
            | ~raw_date_formats
            | raw_copy["order_value_inr"].astype("string").str.contains("INR", na=False)
        ).sum()
    )
    outside_window = cleaned["order_ts"].lt(lower_bound) | cleaned["order_ts"].gt(upper_bound)
    timeliness_affected = int(outside_window.sum())

    rng = np.random.default_rng(42)
    clear_sample = train_imputed.loc[
        train_imputed["weather"] == "clear", "delivery_time_min"
    ].sample(n=500, random_state=42).to_numpy()
    rain_sample = train_imputed.loc[
        train_imputed["weather"] == "rain", "delivery_time_min"
    ].sample(n=500, random_state=42).to_numpy()

    clear_normality = stats.shapiro(clear_sample)
    rain_normality = stats.shapiro(rain_sample)
    both_normal = clear_normality.pvalue >= 0.05 and rain_normality.pvalue >= 0.05

    if both_normal:
        weather_test_name = "Independent two-sample t-test"
        weather_test = stats.ttest_ind(clear_sample, rain_sample, equal_var=False)
        weather_h0 = "Mean delivery time is equal for clear and rain weather."
        weather_h1 = "Mean delivery time differs for clear and rain weather."
    else:
        weather_test_name = "Mann-Whitney U test"
        weather_test = stats.mannwhitneyu(clear_sample, rain_sample, alternative="two-sided")
        weather_h0 = "Clear and rain weather have the same delivery-time distribution."
        weather_h1 = "Clear and rain weather have different delivery-time distributions."

    weather_decision = (
        "Reject H0: weather is associated with a statistically significant difference "
        "in delivery time."
        if weather_test.pvalue < 0.05
        else "Fail to reject H0: there is not enough evidence of a delivery-time difference."
    )

    city_groups = [
        train_imputed.loc[
            train_imputed["city"] == city, "delivery_time_min"
        ].to_numpy()
        for city in CITY_ORDER
    ]
    if both_normal:
        city_test_name = "One-way ANOVA"
        city_test = stats.f_oneway(*city_groups)
    else:
        city_test_name = "Kruskal-Wallis test"
        city_test = stats.kruskal(*city_groups)
    city_decision = (
        "Reject H0: mean delivery time differs across at least two cities."
        if city_test.pvalue < 0.05
        else "Fail to reject H0: no significant city-level difference was detected."
    )

    observed = pd.crosstab(
        train_imputed["payment_mode"],
        train_imputed["cancelled"],
    )
    chi2, chi_pvalue, chi_dof, expected = stats.chi2_contingency(observed)

    delivery_values = train_imputed["delivery_time_min"].to_numpy(dtype=float)
    delivery_mean = float(delivery_values.mean())
    delivery_std = float(delivery_values.std(ddof=1))
    delivery_n = len(delivery_values)
    ci_margin = 1.96 * delivery_std / np.sqrt(delivery_n)
    ci_lower = delivery_mean - ci_margin
    ci_upper = delivery_mean + ci_margin

    type_i_error = (
        "For test 1, a Type I error would mean concluding that clear and rain weather "
        "produce different delivery times when, in reality, their distributions are the same."
    )
    type_ii_error = (
        "For test 1, a Type II error would mean failing to detect a real delivery-time "
        "difference between clear and rain weather."
    )

    print(f"Skewness delivery_time_min: {skewness_delivery:.6f}")
    print(f"Skewness delivery_time_min log1p: {skewness_delivery_log:.6f}")
    print(f"Skewness order_value_inr: {skewness_value:.6f}")
    print(f"Skewness order_value_inr log1p: {skewness_value_log:.6f}")
    print(
        "Weather normality:",
        f"clear W={clear_normality.statistic:.6f}, p={clear_normality.pvalue:.12g};",
        f"rain W={rain_normality.statistic:.6f}, p={rain_normality.pvalue:.12g}",
    )
    print(
        f"{weather_test_name}: statistic={weather_test.statistic:.6f},",
        f"p-value={weather_test.pvalue:.12g}",
    )
    print(
        f"{city_test_name}: statistic={city_test.statistic:.6f},",
        f"p-value={city_test.pvalue:.12g}",
    )
    print(
        "Chi-square:",
        f"statistic={chi2:.6f}, p-value={chi_pvalue:.12g}, dof={chi_dof}",
    )
    print(
        f"95% mean delivery-time CI: [{ci_lower:.6f}, {ci_upper:.6f}]",
    )

    raw_missing_selected = int(
        raw_copy[SELECTED_MISSING_COLUMNS].isna().sum().sum()
    )
    audit_rows = [
        [
            0,
            "raw input",
            "",
            raw_row_count,
            raw_missing_selected,
            "",
        ],
        [
            1,
            "remove exact duplicates",
            raw_row_count,
            audit[0]["row_count"],
            audit[0]["missing_cell_count"],
            audit[0]["rows_removed"],
        ]
    ]
    for record in audit:
        if record["step"] == 1:
            continue
        previous_rows = audit_rows[-1][3]
        audit_rows.append([
            record["step"],
            record["step_name"],
            previous_rows,
            record["row_count"],
            record["missing_cell_count"],
            record.get("rows_removed", ""),
        ])
    audit_rows.append([
        5,
        "outlier flags (training fences)",
        len(train),
        len(train),
        int(train[SELECTED_MISSING_COLUMNS].isna().sum().sum()),
        "",
    ])
    audit_rows.append([
        6,
        "impute from training values",
        len(train),
        len(train),
        int(train_imputed[SELECTED_MISSING_COLUMNS].isna().sum().sum()),
        "",
    ])

    skew_rows = [
        ["delivery_time_min", format_number(skewness_delivery), format_number(skewness_delivery_log)],
        ["order_value_inr", format_number(skewness_value), format_number(skewness_value_log)],
    ]
    correlation_rows = [
        [feature, format_number(coefficient, 8)]
        for feature, coefficient in top_correlations.items()
    ]
    data_quality_rows = [
        [
            "Accuracy",
            f"Impossible item counts and negative distances: {accuracy_affected} affected rows.",
            accuracy_affected,
            "Cleaning step 4",
        ],
        [
            "Completeness",
            f"Missing numeric/weather values: {completeness_affected} affected rows; text NA weather rows: {weather_na_count}.",
            completeness_affected,
            "Cleaning step 2",
        ],
        [
            "Consistency",
            f"Two timestamp formats, city spelling/case variants, and text-valued order values affect {consistency_affected} rows.",
            consistency_affected,
            "Cleaning steps 2 and 3",
        ],
        [
            "Timeliness",
            "No timestamps outside the required window or in the future."
            if timeliness_affected == 0
            else f"{timeliness_affected} timestamps outside the required window.",
            timeliness_affected,
            "Cleaning step 3",
        ],
    ]

    pandas_group_rows = [
        [
            row["city"],
            row["weather"],
            format_number(row["mean_delivery_time_min"]),
            int(row["order_count"]),
            format_number(row["cancellation_rate"]),
        ]
        for _, row in pandas_city_weather.iterrows()
    ]
    city60_rows = [
        [city, format_number(pandas_city_60.loc[city])]
        for city in CITY_ORDER
    ]

    observed_table = markdown_table(
        ["payment_mode"] + [str(column) for column in observed.columns],
        [
            [index] + [int(value) for value in row]
            for index, row in observed.iterrows()
        ],
    )
    expected_table = markdown_table(
        ["payment_mode"] + [str(column) for column in observed.columns],
        [
            [index] + [format_number(value) for value in row]
            for index, row in zip(observed.index, expected)
        ],
    )

    report = [
        "# Part A - Data Foundation and Statistical Audit",
        "",
        "All exploratory statistics and imputation values are learned from the imputed training set only.",
        "The test set was not used for outlier fences, imputation, skewness, correlations, or hypothesis tests.",
        "",
        "## Cleaning, Split, Outlier, and Imputation Audit",
        "",
        markdown_table(
            ["Step", "Operation", "Rows before", "Rows after", "Missing selected cells", "Rows removed"],
            audit_rows,
        ),
        "",
        f"- Raw rows: {raw_row_count}",
        f"- Cleaned rows: {len(cleaned)}",
        f"- Training rows: {len(train)}",
        f"- Test rows: {len(test)}",
        f"- Training outlier flags: {outlier_audit['train_flagged']}",
        f"- Test outlier flags: {outlier_audit['test_flagged']}",
        f"- Training IQR Q1: {format_number(outlier_audit['q1'])}",
        f"- Training IQR Q3: {format_number(outlier_audit['q3'])}",
        f"- Training IQR: {format_number(outlier_audit['iqr'])}",
        f"- Lower fence: {format_number(outlier_audit['lower_fence'])}",
        f"- Upper fence: {format_number(outlier_audit['upper_fence'])}",
        "",
        "## Training-only Imputation Values",
        "",
        markdown_table(
            ["Column", "Value"],
            [[column, format_number(value) if not isinstance(value, str) else value]
             for column, value in imputation_values.items()],
        ),
        "",
        f"- Train missing values after imputation: {int(train_imputed.isna().sum().sum())}",
        f"- Test missing values after imputation: {int(test_imputed.isna().sum().sum())}",
        "",
        "## Merge Validation",
        "",
        f"- `_merge_restaurant` unmatched rows: {merge_restaurant_unmatched}",
        f"- `_merge_customer` unmatched rows: {merge_customer_unmatched}",
        "",
        "## Pandas Aggregations",
        "",
        markdown_table(
            ["City", "Weather", "Mean delivery_time_min", "Order count", "Cancellation rate"],
            pandas_group_rows,
        ),
        "",
        "### Delivery Time Above 60 Minutes by City",
        "",
        markdown_table(["City", "Percentage"], city60_rows),
        "",
        "## NumPy/Pandas Comparison",
        "",
        f"- Maximum absolute difference for per-city percentages: {format_number(city60_max_difference, 12)}",
        f"- Maximum absolute difference for the 5x3 mean matrix: {format_number(matrix_max_difference, 12)}",
        "",
        "## Exploratory Statistics",
        "",
        "### Skewness",
        "",
        markdown_table(
            ["Field", "Before log1p", "After log1p"],
            skew_rows,
        ),
        "",
        "### Three Features Most Correlated with Delivery Time",
        "",
        markdown_table(
            ["Feature", "Correlation coefficient"],
            correlation_rows,
        ),
        "",
        "### Data Quality",
        "",
        markdown_table(
            ["Dimension", "Concrete defect", "Affected rows", "Cleaning step"],
            data_quality_rows,
        ),
        "",
        "## Hypothesis Tests",
        "",
        "### Test 1: Clear versus Rain Delivery Time",
        "",
        f"- H0: {weather_h0}",
        f"- H1: {weather_h1}",
        f"- Normality: clear Shapiro-Wilk W={format_number(clear_normality.statistic)}, "
        f"p={format_number(clear_normality.pvalue, 12)}; rain Shapiro-Wilk "
        f"W={format_number(rain_normality.statistic)}, "
        f"p={format_number(rain_normality.pvalue, 12)}.",
        f"- Test: {weather_test_name}",
        f"- Test statistic: {format_number(weather_test.statistic)}",
        f"- p-value: {format_number(weather_test.pvalue, 12)}",
        "- Significance level: 0.05",
        f"- Decision: {weather_decision}",
        f"- Justification: {'Both samples looked normal, so the independent t-test was used.' if both_normal else 'At least one sample did not look normal, so the Mann-Whitney U test was used.'}",
        "",
        "### Test 2: Delivery Time Across Five Cities",
        "",
        "- H0: Mean delivery time is equal across all five cities.",
        "- H1: At least one city has a different mean delivery time.",
        f"- Test: {city_test_name}",
        f"- Test statistic: {format_number(city_test.statistic)}",
        f"- p-value: {format_number(city_test.pvalue, 12)}",
        "- Significance level: 0.05",
        f"- Decision: {city_decision}",
        "",
        "### Test 3: Payment Mode and Cancellation Independence",
        "",
        "- H0: Payment mode and cancellation are independent.",
        "- H1: Payment mode and cancellation are associated.",
        f"- Test statistic: {format_number(chi2)}",
        f"- Degrees of freedom: {chi_dof}",
        f"- p-value: {format_number(chi_pvalue, 12)}",
        "- Significance level: 0.05",
        "- Decision: "
        + (
            "Reject H0: payment mode and cancellation are statistically associated."
            if chi_pvalue < 0.05
            else "Fail to reject H0: no statistically significant association was detected."
        ),
        "",
        "#### Observed Frequencies",
        "",
        observed_table,
        "",
        "#### Expected Frequencies",
        "",
        expected_table,
        "",
        "- Business interpretation: A significant association does not prove that payment mode "
        "causes cancellation because the test identifies association, not causation.",
        "",
        "### Test 4: 95% Confidence Interval for Mean Delivery Time",
        "",
        f"- H0: Not applicable to this interval estimate.",
        f"- H1: Not applicable to this interval estimate.",
        f"- Sample mean: {format_number(delivery_mean)}",
        f"- Sample standard deviation: {format_number(delivery_std)}",
        f"- Sample size: {delivery_n}",
        f"- 95% confidence interval: [{format_number(ci_lower)}, {format_number(ci_upper)}]",
        "- Significance level: 0.05 (used for the 95% confidence level)",
        "- Interpretation: If this sampling procedure were repeated many times, about 95% "
        "of the resulting confidence intervals would contain the true mean delivery time.",
        "",
        "### Type I and Type II Errors",
        "",
        f"- {type_i_error}",
        f"- {type_ii_error}",
        "",
    ]

    (reports_dir / "partA_data_audit.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )
    print("Report written: reports/partA_data_audit.md")


if __name__ == "__main__":
    main()
