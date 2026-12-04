# ================================================================
# SCRIPT 08: VALIDATION MODEL COMPARISON
# Project: Consumer Complaint Forecasting
#
# Objective:
# Compare baseline and exponential smoothing forecasting models
# using identical chronological validation observations.
#
# Models:
# 1. Naive Baseline
# 2. Seasonal Naive Baseline
# 3. Holt Linear Trend
# 4. Holt Damped Trend
# 5. Holt-Winters Additive
#
# Evaluation metrics:
# - Mean Absolute Error (MAE)
# - Root Mean Squared Error (RMSE)
# - Weighted Absolute Percentage Error (WAPE)
#
# IMPORTANT:
# Only the two validation folds are evaluated.
# The final test period is explicitly excluded.
# ================================================================


# ================================================================
# 1. IMPORT LIBRARIES
# ================================================================

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error


# ================================================================
# 2. DEFINE PROJECT PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BASELINE_PATH = (
    PROJECT_ROOT
    / "results"
    / "baseline_evaluation"
    / "baseline_predictions.csv"
)

EXPONENTIAL_PATH = (
    PROJECT_ROOT
    / "results"
    / "exponential_smoothing"
    / "exponential_smoothing_predictions.csv"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "model_comparison"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# 3. DEFINE VALIDATION PERIODS
# ================================================================

# Fold 1:
# August 2020 - July 2021
#
# Fold 2:
# August 2021 - July 2022
#
# Final test:
# August 2022 - July 2023
#
# The final test period is deliberately excluded.

fold_periods = {

    "Fold 1": {
        "start": "2020-08-01",
        "end": "2021-07-01"
    },

    "Fold 2": {
        "start": "2021-08-01",
        "end": "2022-07-01"
    }

}

EXPECTED_OBSERVATIONS = 12

EXPECTED_TOTAL_VALIDATION = 24


# ================================================================
# 4. CHECK INPUT FILES
# ================================================================

print("\nLoading saved model predictions...")

if not BASELINE_PATH.exists():
    raise FileNotFoundError(
        f"Baseline predictions not found: {BASELINE_PATH}"
    )

if not EXPONENTIAL_PATH.exists():
    raise FileNotFoundError(
        f"Exponential smoothing predictions not found: "
        f"{EXPONENTIAL_PATH}"
    )


# ================================================================
# 5. LOAD PREDICTION FILES
# ================================================================

baseline_df = pd.read_csv(BASELINE_PATH)

exponential_df = pd.read_csv(EXPONENTIAL_PATH)

print(
    f"Baseline predictions shape: {baseline_df.shape}"
)

print(
    f"Exponential smoothing predictions shape: "
    f"{exponential_df.shape}"
)


# ================================================================
# 6. VALIDATE REQUIRED COLUMNS
# ================================================================

baseline_required = [
    "month",
    "actual",
    "naive_forecast",
    "seasonal_naive_forecast"
]

exponential_required = [
    "Fold",
    "Date",
    "Model",
    "Actual_Complaints",
    "Predicted_Complaints"
]

missing_baseline = [
    column
    for column in baseline_required
    if column not in baseline_df.columns
]

missing_exponential = [
    column
    for column in exponential_required
    if column not in exponential_df.columns
]

if missing_baseline:
    raise ValueError(
        f"Missing baseline columns: {missing_baseline}"
    )

if missing_exponential:
    raise ValueError(
        f"Missing exponential smoothing columns: "
        f"{missing_exponential}"
    )


# ================================================================
# 7. PREPARE BASELINE PREDICTIONS
# ================================================================

print("\nPreparing baseline predictions...")

baseline_df["Date"] = pd.to_datetime(
    baseline_df["month"],
    errors="coerce"
)

baseline_df["Actual_Complaints"] = pd.to_numeric(
    baseline_df["actual"],
    errors="coerce"
)

baseline_df["Naive_Prediction"] = pd.to_numeric(
    baseline_df["naive_forecast"],
    errors="coerce"
)

baseline_df["Seasonal_Naive_Prediction"] = pd.to_numeric(
    baseline_df["seasonal_naive_forecast"],
    errors="coerce"
)

baseline_df = baseline_df.dropna(
    subset=[
        "Date",
        "Actual_Complaints",
        "Naive_Prediction",
        "Seasonal_Naive_Prediction"
    ]
).copy()


# ================================================================
# 8. PREPARE EXPONENTIAL SMOOTHING PREDICTIONS
# ================================================================

print("\nPreparing exponential smoothing predictions...")

exponential_df["Date"] = pd.to_datetime(
    exponential_df["Date"],
    errors="coerce"
)

exponential_df["Actual_Complaints"] = pd.to_numeric(
    exponential_df["Actual_Complaints"],
    errors="coerce"
)

exponential_df["Predicted_Complaints"] = pd.to_numeric(
    exponential_df["Predicted_Complaints"],
    errors="coerce"
)

exponential_df = exponential_df.dropna(
    subset=[
        "Date",
        "Actual_Complaints",
        "Predicted_Complaints",
        "Model",
        "Fold"
    ]
).copy()


# ================================================================
# 9. ASSIGN VALIDATION FOLDS USING DATES
# ================================================================

def assign_fold(date):

    for fold_name, period in fold_periods.items():

        start = pd.Timestamp(period["start"])
        end = pd.Timestamp(period["end"])

        if start <= date <= end:

            return fold_name

    return None


baseline_df["Fold"] = baseline_df["Date"].apply(
    assign_fold
)

exponential_df["Fold"] = exponential_df["Date"].apply(
    assign_fold
)

# Remove observations outside the two validation folds.
# This excludes the final test period.

baseline_validation = baseline_df[
    baseline_df["Fold"].notna()
].copy()

exponential_validation = exponential_df[
    exponential_df["Fold"].notna()
].copy()


# ================================================================
# 10. VALIDATE CHRONOLOGICAL VALIDATION OBSERVATIONS
# ================================================================

print("\n" + "=" * 75)
print("VALIDATION PERIOD CHECK")
print("=" * 75)

for fold_name, period in fold_periods.items():

    baseline_fold = baseline_validation[
        baseline_validation["Fold"] == fold_name
    ]

    exponential_fold = exponential_validation[
        exponential_validation["Fold"] == fold_name
    ]

    baseline_dates = set(
        baseline_fold["Date"]
    )

    exponential_dates = set(
        exponential_fold["Date"]
    )

    print(f"\n{fold_name}")

    print(
        f"Baseline observations: {len(baseline_fold)}"
    )

    print(
        f"Exponential smoothing observations: "
        f"{len(exponential_fold)}"
    )

    if len(baseline_fold) != EXPECTED_OBSERVATIONS:
        raise ValueError(
            f"{fold_name}: Expected 12 baseline observations."
        )

    if len(exponential_fold) != (
        EXPECTED_OBSERVATIONS * 3
    ):
        raise ValueError(
            f"{fold_name}: Expected 36 exponential smoothing "
            f"prediction rows (12 per model)."
        )

    if baseline_dates != exponential_dates:
        raise ValueError(
            f"{fold_name}: Baseline and exponential smoothing "
            f"dates do not match."
        )

    # Verify the actual complaint counts match.
    baseline_actual = (
        baseline_fold
        .set_index("Date")["Actual_Complaints"]
        .sort_index()
    )

    exponential_actual = (
        exponential_fold
        .groupby("Date")["Actual_Complaints"]
        .first()
        .sort_index()
    )

    if not np.allclose(
        baseline_actual.values,
        exponential_actual.values
    ):
        raise ValueError(
            f"{fold_name}: Actual complaint counts do not match."
        )

    # Confirm that each exponential smoothing model has
    # exactly 12 predictions in this fold.

    model_counts = exponential_fold.groupby(
        "Model"
    ).size()

    if len(model_counts) != 3 or not (
        model_counts == EXPECTED_OBSERVATIONS
    ).all():

        raise ValueError(
            f"{fold_name}: Exponential smoothing model "
            f"prediction counts are incorrect."
        )

    print("Date alignment: PASSED")
    print("Actual complaint counts: MATCHED")

print("\nBoth validation folds passed all checks.")


# ================================================================
# 11. CONSTRUCT A COMMON PREDICTION DATASET
# ================================================================

print("\nConstructing common model prediction dataset...")

comparison_records = []

# ------------------------------------------------
# 11A. NAIVE BASELINE
# ------------------------------------------------

for _, row in baseline_validation.iterrows():

    comparison_records.append({

        "Fold": row["Fold"],
        "Date": row["Date"],
        "Model": "Naive Baseline",
        "Actual_Complaints": row["Actual_Complaints"],
        "Predicted_Complaints": row["Naive_Prediction"]

    })


# ------------------------------------------------
# 11B. SEASONAL NAIVE BASELINE
# ------------------------------------------------

for _, row in baseline_validation.iterrows():

    comparison_records.append({

        "Fold": row["Fold"],
        "Date": row["Date"],
        "Model": "Seasonal Naive Baseline",
        "Actual_Complaints": row["Actual_Complaints"],
        "Predicted_Complaints": row[
            "Seasonal_Naive_Prediction"
        ]

    })


# ------------------------------------------------
# 11C. EXPONENTIAL SMOOTHING MODELS
# ------------------------------------------------

for _, row in exponential_validation.iterrows():

    comparison_records.append({

        "Fold": row["Fold"],
        "Date": row["Date"],
        "Model": row["Model"],
        "Actual_Complaints": row["Actual_Complaints"],
        "Predicted_Complaints": row["Predicted_Complaints"]

    })


comparison_df = pd.DataFrame(
    comparison_records
)

comparison_df["Absolute_Error"] = np.abs(
    comparison_df["Actual_Complaints"]
    - comparison_df["Predicted_Complaints"]
)

comparison_df["Squared_Error"] = (
    comparison_df["Actual_Complaints"]
    - comparison_df["Predicted_Complaints"]
) ** 2


# ================================================================
# 12. VERIFY MODEL COVERAGE
# ================================================================

print("\n" + "=" * 75)
print("MODEL COVERAGE CHECK")
print("=" * 75)

model_coverage = comparison_df.groupby(
    ["Fold", "Model"]
).size().unstack()

print(model_coverage)

if model_coverage.isna().any().any():
    raise ValueError(
        "Some models are missing validation predictions."
    )

if not (model_coverage == EXPECTED_OBSERVATIONS).all().all():
    raise ValueError(
        "Each model must have exactly 12 predictions per fold."
    )

if len(comparison_df) != 120:
    raise ValueError(
        f"Expected 120 prediction rows, "
        f"but found {len(comparison_df)}."
    )

print("\nModel coverage validation: PASSED")


# ================================================================
# 13. DEFINE EVALUATION METRICS
# ================================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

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
        np.sum(np.abs(actual - predicted))
        / np.sum(np.abs(actual))
    ) * 100

    return {

        "MAE": mae,
        "RMSE": rmse,
        "WAPE_Percent": wape

    }


# ================================================================
# 14. CALCULATE FOLD-LEVEL MODEL PERFORMANCE
# ================================================================

print("\nCalculating fold-level model performance...")

fold_metrics = []

for (fold_name, model_name), group in comparison_df.groupby(
    ["Fold", "Model"]
):

    metrics = calculate_metrics(
        group["Actual_Complaints"],
        group["Predicted_Complaints"]
    )

    fold_metrics.append({

        "Fold": fold_name,
        "Model": model_name,
        "Observations": len(group),
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "WAPE_Percent": metrics["WAPE_Percent"]

    })


fold_metrics_df = pd.DataFrame(
    fold_metrics
)


# ================================================================
# 15. CALCULATE COMBINED VALIDATION PERFORMANCE
# ================================================================

print("\nCalculating combined validation performance...")

combined_metrics = []

for model_name, group in comparison_df.groupby("Model"):

    metrics = calculate_metrics(
        group["Actual_Complaints"],
        group["Predicted_Complaints"]
    )

    combined_metrics.append({

        "Model": model_name,
        "Validation_Observations": len(group),
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "WAPE_Percent": metrics["WAPE_Percent"]

    })


combined_metrics_df = pd.DataFrame(
    combined_metrics
)

combined_metrics_df = combined_metrics_df.sort_values(
    "WAPE_Percent"
).reset_index(drop=True)

combined_metrics_df["WAPE_Rank"] = (
    combined_metrics_df.index + 1
)


# ================================================================
# 16. DISPLAY FOLD-LEVEL RESULTS
# ================================================================

print("\n" + "=" * 75)
print("FOLD-LEVEL MODEL COMPARISON")
print("=" * 75)

for fold_name in fold_periods.keys():

    print(f"\n{fold_name.upper()}")

    fold_results = fold_metrics_df[
        fold_metrics_df["Fold"] == fold_name
    ].sort_values("WAPE_Percent")

    print(
        fold_results.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )


# ================================================================
# 17. DISPLAY COMBINED RESULTS
# ================================================================

print("\n" + "=" * 75)
print("COMBINED VALIDATION MODEL COMPARISON")
print("=" * 75)

print(
    combined_metrics_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}"
    )
)


# ================================================================
# 18. IDENTIFY BEST MODEL
# ================================================================

best_model = combined_metrics_df.iloc[0]

print("\n" + "=" * 75)
print("BEST MODEL ON COMBINED VALIDATION PERFORMANCE")
print("=" * 75)

print(f"Model: {best_model['Model']}")
print(f"MAE: {best_model['MAE']:.3f}")
print(f"RMSE: {best_model['RMSE']:.3f}")
print(f"WAPE: {best_model['WAPE_Percent']:.3f}%")

print(
    "\nNote: Model selection must also consider "
    "performance consistency across both folds."
)


# ================================================================
# 19. SAVE RESULTS
# ================================================================

fold_metrics_path = (
    RESULTS_DIR
    / "validation_fold_model_comparison.csv"
)

combined_metrics_path = (
    RESULTS_DIR
    / "combined_validation_model_comparison.csv"
)

predictions_path = (
    RESULTS_DIR
    / "validation_model_predictions.csv"
)

fold_metrics_df.to_csv(
    fold_metrics_path,
    index=False
)

combined_metrics_df.to_csv(
    combined_metrics_path,
    index=False
)

comparison_df.to_csv(
    predictions_path,
    index=False
)


# ================================================================
# 20. FINAL VALIDATION
# ================================================================

print("\n" + "=" * 75)
print("SCRIPT 08 COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nSaved files:")

print(fold_metrics_path)
print(combined_metrics_path)
print(predictions_path)

print("\nValidation observations evaluated: 24")
print("Models compared: 5")
print("Predictions evaluated: 120")

print("\nFinal test period: NOT ACCESSED")

print(
    "\nAll five models were evaluated using "
    "identical chronological validation observations."
)

print("=" * 75)