# ================================================================
# SCRIPT 09: VALIDATION FORECAST ERROR ANALYSIS
# Project: Consumer Complaint Forecasting
#
# Objective:
# Conduct a detailed error analysis of the five forecasting
# models using the two established chronological validation folds.
#
# Models:
# 1. Naive Baseline
# 2. Seasonal Naive Baseline
# 3. Holt Linear Trend
# 4. Holt Damped Trend
# 5. Holt-Winters Additive
#
# Analysis:
# - Overall error characteristics
# - Fold-level error characteristics
# - Overprediction and underprediction
# - Largest forecast errors
# - Monthly forecast errors
# - Actual versus predicted values
# - Residual distributions
# - Residual patterns over time
#
# IMPORTANT:
# Only validation predictions are used.
# The final test period is NOT accessed.
# ================================================================


# ================================================================
# 1. IMPORT LIBRARIES
# ================================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error


# ================================================================
# 2. DEFINE PROJECT PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "model_comparison"
    / "validation_model_predictions.csv"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "validation_error_analysis"
)

FIGURES_DIR = (
    RESULTS_DIR
    / "figures"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# 3. LOAD VALIDATION PREDICTIONS
# ================================================================

print("\nLoading validation predictions...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Validation predictions not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

print(f"Dataset shape: {df.shape}")

print("\nAvailable columns:")
print(df.columns.tolist())


# ================================================================
# 4. VALIDATE REQUIRED COLUMNS
# ================================================================

required_columns = [
    "Fold",
    "Date",
    "Model",
    "Actual_Complaints",
    "Predicted_Complaints"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ================================================================
# 5. PREPARE DATA
# ================================================================

print("\nPreparing validation prediction data...")

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df["Actual_Complaints"] = pd.to_numeric(
    df["Actual_Complaints"],
    errors="coerce"
)

df["Predicted_Complaints"] = pd.to_numeric(
    df["Predicted_Complaints"],
    errors="coerce"
)

df = df.dropna(
    subset=required_columns
).copy()

df = df.sort_values(
    ["Model", "Date"]
).reset_index(drop=True)

# Verify the expected models.
expected_models = [
    "Naive Baseline",
    "Seasonal Naive Baseline",
    "Holt Linear Trend",
    "Holt Damped Trend",
    "Holt-Winters Additive"
]

actual_models = sorted(
    df["Model"].unique()
)

if set(actual_models) != set(expected_models):
    raise ValueError(
        "Unexpected model list detected.\n"
        f"Expected: {expected_models}\n"
        f"Found: {actual_models}"
    )

# Verify validation folds.
expected_folds = ["Fold 1", "Fold 2"]

if set(df["Fold"].unique()) != set(expected_folds):
    raise ValueError(
        "Unexpected validation folds detected."
    )

# Verify the expected number of predictions.
expected_rows = 120

if len(df) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} prediction records, "
        f"but found {len(df)}."
    )

coverage = df.groupby(
    ["Fold", "Model"]
).size()

if not (coverage == 12).all():
    raise ValueError(
        "Each model must have exactly 12 predictions "
        "in each validation fold."
    )

print("Data preparation completed.")
print(f"Validation prediction records: {len(df)}")
print(f"Models: {df['Model'].nunique()}")
print(f"Validation folds: {df['Fold'].nunique()}")


# ================================================================
# 6. VERIFY VALIDATION DATE RANGES
# ================================================================

print("\n" + "=" * 75)
print("VALIDATION PERIOD VERIFICATION")
print("=" * 75)

for fold_name in expected_folds:

    fold_data = df[
        df["Fold"] == fold_name
    ]

    print(f"\n{fold_name}")

    print(
        f"Start: {fold_data['Date'].min():%Y-%m}"
    )

    print(
        f"End:   {fold_data['Date'].max():%Y-%m}"
    )

    print(
        f"Prediction records: {len(fold_data)}"
    )

print("\nFinal test period remains excluded.")


# ================================================================
# 7. CALCULATE FORECAST ERRORS
# ================================================================

print("\nCalculating forecast errors...")

# Residual:
# Positive = underprediction
# Negative = overprediction

df["Residual"] = (
    df["Actual_Complaints"]
    - df["Predicted_Complaints"]
)

df["Absolute_Error"] = np.abs(
    df["Residual"]
)

df["Squared_Error"] = (
    df["Residual"] ** 2
)

df["Absolute_Percentage_Error"] = (
    df["Absolute_Error"]
    / df["Actual_Complaints"]
) * 100

df["Error_Direction"] = np.where(
    df["Residual"] > 0,
    "Underprediction",
    np.where(
        df["Residual"] < 0,
        "Overprediction",
        "Exact Prediction"
    )
)

print("Forecast errors calculated successfully.")


# ================================================================
# 8. OVERALL MODEL ERROR SUMMARY
# ================================================================

print("\nCalculating overall model error summaries...")

overall_summary = []

for model_name, group in df.groupby("Model"):

    actual = group["Actual_Complaints"].values

    predicted = group["Predicted_Complaints"].values

    residuals = group["Residual"].values

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    wape = (
        np.sum(group["Absolute_Error"])
        / np.sum(group["Actual_Complaints"])
    ) * 100

    overall_summary.append({

        "Model": model_name,
        "Observations": len(group),

        "MAE": mae,
        "RMSE": rmse,
        "WAPE_Percent": wape,

        "Mean_Residual": np.mean(residuals),
        "Median_Residual": np.median(residuals),

        "Residual_Std": np.std(
            residuals,
            ddof=1
        ),

        "Mean_Absolute_Error": np.mean(
            group["Absolute_Error"]
        ),

        "Mean_Absolute_Percentage_Error": np.mean(
            group["Absolute_Percentage_Error"]
        ),

        "Underpredictions": (
            group["Error_Direction"]
            == "Underprediction"
        ).sum(),

        "Overpredictions": (
            group["Error_Direction"]
            == "Overprediction"
        ).sum(),

        "Exact_Predictions": (
            group["Error_Direction"]
            == "Exact Prediction"
        ).sum()

    })

overall_summary_df = pd.DataFrame(
    overall_summary
)

overall_summary_df = overall_summary_df.sort_values(
    "WAPE_Percent"
)


# ================================================================
# 9. FOLD-LEVEL ERROR SUMMARY
# ================================================================

print("\nCalculating fold-level error summaries...")

fold_summary = []

for (fold_name, model_name), group in df.groupby(
    ["Fold", "Model"]
):

    actual = group["Actual_Complaints"].values

    predicted = group["Predicted_Complaints"].values

    residuals = group["Residual"].values

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    wape = (
        np.sum(group["Absolute_Error"])
        / np.sum(group["Actual_Complaints"])
    ) * 100

    fold_summary.append({

        "Fold": fold_name,
        "Model": model_name,
        "Observations": len(group),

        "MAE": mae,
        "RMSE": rmse,
        "WAPE_Percent": wape,

        "Mean_Residual": np.mean(residuals),

        "Underpredictions": (
            group["Error_Direction"]
            == "Underprediction"
        ).sum(),

        "Overpredictions": (
            group["Error_Direction"]
            == "Overprediction"
        ).sum()

    })

fold_summary_df = pd.DataFrame(
    fold_summary
)


# ================================================================
# 10. IDENTIFY LARGEST FORECAST ERRORS
# ================================================================

print("\nIdentifying largest forecast errors...")

largest_errors = (
    df.sort_values(
        "Absolute_Error",
        ascending=False
    )
    .groupby("Model")
    .head(5)
    .sort_values(
        ["Model", "Absolute_Error"],
        ascending=[True, False]
    )
    .copy()
)

largest_errors = largest_errors[
    [
        "Fold",
        "Date",
        "Model",
        "Actual_Complaints",
        "Predicted_Complaints",
        "Residual",
        "Absolute_Error",
        "Absolute_Percentage_Error",
        "Error_Direction"
    ]
]


# ================================================================
# 11. CREATE MONTHLY ERROR RECORDS
# ================================================================

print("\nCreating monthly error records...")

monthly_errors = df[
    [
        "Fold",
        "Date",
        "Model",
        "Actual_Complaints",
        "Predicted_Complaints",
        "Residual",
        "Absolute_Error",
        "Absolute_Percentage_Error",
        "Error_Direction"
    ]
].copy()

monthly_errors["Month"] = (
    monthly_errors["Date"].dt.strftime("%Y-%m")
)

monthly_errors = monthly_errors[
    [
        "Fold",
        "Month",
        "Date",
        "Model",
        "Actual_Complaints",
        "Predicted_Complaints",
        "Residual",
        "Absolute_Error",
        "Absolute_Percentage_Error",
        "Error_Direction"
    ]
]


# ================================================================
# 12. INVESTIGATE ERROR DIRECTION
# ================================================================

print("\nInvestigating overprediction and underprediction...")

direction_summary = (
    df.groupby(
        ["Model", "Error_Direction"]
    )
    .size()
    .unstack(
        fill_value=0
    )
    .reset_index()
)

for column in [
    "Underprediction",
    "Overprediction",
    "Exact Prediction"
]:

    if column not in direction_summary.columns:
        direction_summary[column] = 0


# ================================================================
# 13. INVESTIGATE HIGH-VOLUME MONTH ERRORS
# ================================================================

print("\nInvestigating forecast errors during high-volume months...")

# A high-volume month is defined here as a month where the
# actual complaint count exceeds the 75th percentile of the
# 24 validation-month actual complaint counts.
#
# This is a descriptive analysis, not a new model-selection rule.

actual_monthly = (
    df[
        ["Date", "Actual_Complaints"]
    ]
    .drop_duplicates()
    .sort_values("Date")
)

high_volume_threshold = actual_monthly[
    "Actual_Complaints"
].quantile(0.75)

df["Volume_Category"] = np.where(
    df["Actual_Complaints"] > high_volume_threshold,
    "High Volume",
    "Other Months"
)

volume_error_summary = []

for (model_name, volume_category), group in df.groupby(
    ["Model", "Volume_Category"]
):

    volume_error_summary.append({

        "Model": model_name,
        "Volume_Category": volume_category,
        "Observations": len(group),

        "MAE": group["Absolute_Error"].mean(),

        "Mean_Residual": group["Residual"].mean(),

        "WAPE_Percent": (
            group["Absolute_Error"].sum()
            / group["Actual_Complaints"].sum()
        ) * 100

    })

volume_error_summary_df = pd.DataFrame(
    volume_error_summary
)


# ================================================================
# 14. DISPLAY OVERALL ERROR SUMMARY
# ================================================================

print("\n" + "=" * 75)
print("OVERALL FORECAST ERROR SUMMARY")
print("=" * 75)

print(
    overall_summary_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}"
    )
)


# ================================================================
# 15. DISPLAY FOLD-LEVEL ERROR SUMMARY
# ================================================================

print("\n" + "=" * 75)
print("FOLD-LEVEL FORECAST ERROR SUMMARY")
print("=" * 75)

for fold_name in expected_folds:

    print(f"\n{fold_name.upper()}")

    fold_results = fold_summary_df[
        fold_summary_df["Fold"] == fold_name
    ].sort_values("WAPE_Percent")

    print(
        fold_results.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )


# ================================================================
# 16. DISPLAY ERROR DIRECTION SUMMARY
# ================================================================

print("\n" + "=" * 75)
print("OVERPREDICTION AND UNDERPREDICTION SUMMARY")
print("=" * 75)

print(
    direction_summary.to_string(
        index=False
    )
)


# ================================================================
# 17. DISPLAY LARGEST ERRORS
# ================================================================

print("\n" + "=" * 75)
print("FIVE LARGEST FORECAST ERRORS PER MODEL")
print("=" * 75)

for model_name in expected_models:

    print(f"\n{model_name}")

    model_errors = largest_errors[
        largest_errors["Model"] == model_name
    ]

    print(
        model_errors.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )


# ================================================================
# 18. DISPLAY HIGH-VOLUME MONTH ANALYSIS
# ================================================================

print("\n" + "=" * 75)
print("HIGH-VOLUME MONTH ERROR ANALYSIS")
print("=" * 75)

print(
    f"High-volume threshold: "
    f"{high_volume_threshold:.2f} complaints"
)

print(
    volume_error_summary_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}"
    )
)


# ================================================================
# 19. PLOT ACTUAL VERSUS PREDICTED VALUES
# ================================================================

print("\nGenerating actual-versus-predicted figures...")

for model_name in expected_models:

    model_data = df[
        df["Model"] == model_name
    ].sort_values("Date")

    plt.figure(figsize=(12, 6))

    plt.plot(
        model_data["Date"],
        model_data["Actual_Complaints"],
        marker="o",
        label="Actual Complaints"
    )

    plt.plot(
        model_data["Date"],
        model_data["Predicted_Complaints"],
        marker="o",
        linestyle="--",
        label="Predicted Complaints"
    )

    plt.title(
        f"Actual vs Predicted Complaint Volume: {model_name}"
    )

    plt.xlabel("Month")

    plt.ylabel("Number of Complaints")

    plt.xticks(
        rotation=45
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "")
        + "_actual_vs_predicted.png"
    )

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ================================================================
# 20. PLOT RESIDUALS OVER TIME
# ================================================================

print("\nGenerating residual-over-time figures...")

for model_name in expected_models:

    model_data = df[
        df["Model"] == model_name
    ].sort_values("Date")

    plt.figure(figsize=(12, 6))

    plt.axhline(
        y=0,
        linestyle="--",
        label="Zero Error"
    )

    plt.plot(
        model_data["Date"],
        model_data["Residual"],
        marker="o"
    )

    plt.title(
        f"Forecast Residuals Over Time: {model_name}"
    )

    plt.xlabel("Month")

    plt.ylabel("Residual (Actual - Predicted)")

    plt.xticks(
        rotation=45
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "")
        + "_residuals_over_time.png"
    )

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ================================================================
# 21. PLOT RESIDUAL DISTRIBUTIONS
# ================================================================

print("\nGenerating residual distribution figure...")

plt.figure(figsize=(12, 7))

residual_data = [
    df.loc[
        df["Model"] == model_name,
        "Residual"
    ].values
    for model_name in expected_models
]

plt.boxplot(
    residual_data,
    tick_labels=expected_models
)

plt.axhline(
    y=0,
    linestyle="--",
    label="Zero Error"
)

plt.title(
    "Residual Distribution Across Forecasting Models"
)

plt.xlabel("Forecasting Model")

plt.ylabel("Residual (Actual - Predicted)")

plt.xticks(
    rotation=25,
    ha="right"
)

plt.legend()

plt.grid(
    True,
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "residual_distribution_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ================================================================
# 22. PLOT ABSOLUTE ERROR COMPARISON
# ================================================================

print("\nGenerating absolute error comparison figure...")

plt.figure(figsize=(12, 7))

absolute_error_data = [
    df.loc[
        df["Model"] == model_name,
        "Absolute_Error"
    ].values
    for model_name in expected_models
]

plt.boxplot(
    absolute_error_data,
    tick_labels=expected_models
)

plt.title(
    "Absolute Forecast Error Distribution by Model"
)

plt.xlabel("Forecasting Model")

plt.ylabel("Absolute Error (Complaints)")

plt.xticks(
    rotation=25,
    ha="right"
)

plt.grid(
    True,
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "absolute_error_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ================================================================
# 23. SAVE ANALYSIS RESULTS
# ================================================================

print("\nSaving validation error analysis results...")

output_files = {

    "overall_summary":
        RESULTS_DIR / "overall_error_summary.csv",

    "fold_summary":
        RESULTS_DIR / "fold_error_summary.csv",

    "monthly_errors":
        RESULTS_DIR / "monthly_forecast_errors.csv",

    "largest_errors":
        RESULTS_DIR / "largest_forecast_errors.csv",

    "direction_summary":
        RESULTS_DIR / "error_direction_summary.csv",

    "volume_summary":
        RESULTS_DIR / "high_volume_error_summary.csv"

}

overall_summary_df.to_csv(
    output_files["overall_summary"],
    index=False
)

fold_summary_df.to_csv(
    output_files["fold_summary"],
    index=False
)

monthly_errors.to_csv(
    output_files["monthly_errors"],
    index=False
)

largest_errors.to_csv(
    output_files["largest_errors"],
    index=False
)

direction_summary.to_csv(
    output_files["direction_summary"],
    index=False
)

volume_error_summary_df.to_csv(
    output_files["volume_summary"],
    index=False
)


# ================================================================
# 24. FINAL VALIDATION
# ================================================================

print("\n" + "=" * 75)
print("SCRIPT 09 COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nSaved CSV files:")

for path in output_files.values():
    print(path)

print("\nSaved figures:")

for path in sorted(FIGURES_DIR.glob("*.png")):
    print(path)

print("\nSummary:")

print(f"Models analysed: {len(expected_models)}")

print(f"Validation folds: {len(expected_folds)}")

print(f"Total prediction records: {len(df)}")

print("\nFinal test period: NOT ACCESSED")

print(
    "\nValidation forecast error analysis completed."
)

print("=" * 75)