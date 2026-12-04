# ================================================================
# SCRIPT 06: CHRONOLOGICAL SPLITTING AND BASELINE FORECASTING
# ================================================================
#
# Purpose:
# 1. Construct expanding-window validation folds.
# 2. Establish a final chronological test period.
# 3. Generate naive forecasts.
# 4. Generate seasonal naive forecasts.
# 5. Evaluate baseline forecasting performance.
#
# ================================================================


from pathlib import Path

import numpy as np
import pandas as pd


# ================================================================
# 1. PROJECT PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "monthly_complaints_modeling.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "baseline_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ================================================================
# 2. LOAD MODELLING DATASET
# ================================================================

print("Loading prepared forecasting dataset...")

monthly = pd.read_csv(DATA_PATH)

monthly["month"] = pd.to_datetime(monthly["month"])

monthly = monthly.sort_values("month").reset_index(drop=True)

if len(monthly) != 74:
    raise ValueError(
        f"Expected 74 observations, found {len(monthly)}."
    )

if monthly["complaint_count"].isna().any():
    raise ValueError("Missing target values detected.")

print(f"Observations loaded: {len(monthly)}")


# ================================================================
# 3. DEFINE CHRONOLOGICAL FOLDS
# ================================================================

print("\nConstructing chronological evaluation folds...")

# Index positions use zero-based indexing.
#
# Fold 1:
# Training:   observations 0-37  (38 months)
# Validation: observations 38-49 (12 months)
#
# Fold 2:
# Training:   observations 0-49  (50 months)
# Validation: observations 50-61 (12 months)
#
# Final test:
# Training:   observations 0-61  (62 months)
# Testing:    observations 62-73 (12 months)

folds = {
    "Fold 1": {
        "train_end": 38,
        "validation_start": 38,
        "validation_end": 50
    },
    "Fold 2": {
        "train_end": 50,
        "validation_start": 50,
        "validation_end": 62
    }
}

split_records = []

for fold_name, boundaries in folds.items():

    train = monthly.iloc[:boundaries["train_end"]]

    validation = monthly.iloc[
        boundaries["validation_start"]:
        boundaries["validation_end"]
    ]

    split_records.append({
        "Dataset": fold_name,
        "Training_start": train["month"].min(),
        "Training_end": train["month"].max(),
        "Training_observations": len(train),
        "Evaluation_start": validation["month"].min(),
        "Evaluation_end": validation["month"].max(),
        "Evaluation_observations": len(validation)
    })


# Final test split.
final_train = monthly.iloc[:62]

final_test = monthly.iloc[62:]

split_records.append({
    "Dataset": "Final test",
    "Training_start": final_train["month"].min(),
    "Training_end": final_train["month"].max(),
    "Training_observations": len(final_train),
    "Evaluation_start": final_test["month"].min(),
    "Evaluation_end": final_test["month"].max(),
    "Evaluation_observations": len(final_test)
})

split_summary = pd.DataFrame(split_records)

print("\n" + "=" * 70)
print("CHRONOLOGICAL SPLIT SUMMARY")
print("=" * 70)

print(split_summary.to_string(index=False))


# ================================================================
# 4. VERIFY CHRONOLOGICAL SEPARATION
# ================================================================

print("\nVerifying chronological separation...")

for fold_name, boundaries in folds.items():

    train = monthly.iloc[:boundaries["train_end"]]

    validation = monthly.iloc[
        boundaries["validation_start"]:
        boundaries["validation_end"]
    ]

    if train["month"].max() >= validation["month"].min():
        raise ValueError(
            f"Chronological leakage detected in {fold_name}."
        )

if final_train["month"].max() >= final_test["month"].min():
    raise ValueError("Chronological leakage detected in final test.")

print("PASS: Training observations precede evaluation observations.")

print("PASS: Final test period is chronologically separated.")


# ================================================================
# 5. DEFINE EVALUATION METRICS
# ================================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(np.mean(errors ** 2))

    wape = (
        np.sum(np.abs(errors))
        / np.sum(np.abs(actual))
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_percent": wape
    }


# ================================================================
# 6. GENERATE BASELINE FORECASTS
# ================================================================

def generate_baseline_forecasts(train, evaluation, evaluation_name):

    actual = evaluation["complaint_count"].to_numpy()

    # Naive forecast:
    # Repeat the last observed training value.
    last_value = train["complaint_count"].iloc[-1]

    naive_predictions = np.repeat(
        last_value,
        len(evaluation)
    )

    # Seasonal naive forecast:
    # Use the corresponding month from the previous year.
    seasonal_predictions = []

    for evaluation_month in evaluation["month"]:

        previous_year_month = (
            evaluation_month - pd.DateOffset(years=1)
        )

        historical_value = train.loc[
            train["month"] == previous_year_month,
            "complaint_count"
        ]

        if historical_value.empty:
            raise ValueError(
                f"Missing seasonal reference for "
                f"{evaluation_month:%Y-%m}."
            )

        seasonal_predictions.append(
            historical_value.iloc[0]
        )

    seasonal_predictions = np.asarray(
        seasonal_predictions,
        dtype=float
    )

    predictions = pd.DataFrame({
        "month": evaluation["month"].to_numpy(),
        "actual": actual,
        "naive_forecast": naive_predictions,
        "seasonal_naive_forecast": seasonal_predictions
    })

    predictions["naive_error"] = (
        predictions["actual"]
        - predictions["naive_forecast"]
    )

    predictions["seasonal_naive_error"] = (
        predictions["actual"]
        - predictions["seasonal_naive_forecast"]
    )

    predictions["evaluation_period"] = evaluation_name

    return predictions


# ================================================================
# 7. EVALUATE VALIDATION FOLDS
# ================================================================

print("\nGenerating validation baseline forecasts...")

all_predictions = []
all_metrics = []

for fold_name, boundaries in folds.items():

    train = monthly.iloc[:boundaries["train_end"]]

    validation = monthly.iloc[
        boundaries["validation_start"]:
        boundaries["validation_end"]
    ]

    predictions = generate_baseline_forecasts(
        train,
        validation,
        fold_name
    )

    all_predictions.append(predictions)

    for model_name, forecast_column in [
        ("Naive", "naive_forecast"),
        ("Seasonal naive", "seasonal_naive_forecast")
    ]:

        metrics = calculate_metrics(
            predictions["actual"],
            predictions[forecast_column]
        )

        all_metrics.append({
            "Evaluation_period": fold_name,
            "Model": model_name,
            **metrics
        })


# ================================================================
# 8. EVALUATE FINAL TEST PERIOD
# ================================================================

print("\nGenerating final test baseline forecasts...")

final_predictions = generate_baseline_forecasts(
    final_train,
    final_test,
    "Final test"
)

all_predictions.append(final_predictions)

for model_name, forecast_column in [
    ("Naive", "naive_forecast"),
    ("Seasonal naive", "seasonal_naive_forecast")
]:

    metrics = calculate_metrics(
        final_predictions["actual"],
        final_predictions[forecast_column]
    )

    all_metrics.append({
        "Evaluation_period": "Final test",
        "Model": model_name,
        **metrics
    })


# ================================================================
# 9. COMBINE AND DISPLAY RESULTS
# ================================================================

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

metrics_df = pd.DataFrame(all_metrics)

print("\n" + "=" * 70)
print("BASELINE FORECASTING PERFORMANCE")
print("=" * 70)

print(metrics_df.round(3).to_string(index=False))


# ================================================================
# 10. DISPLAY FINAL TEST PREDICTIONS
# ================================================================

print("\n" + "=" * 70)
print("FINAL TEST PERIOD: ACTUAL VS BASELINE FORECASTS")
print("=" * 70)

print(
    final_predictions[
        [
            "month",
            "actual",
            "naive_forecast",
            "seasonal_naive_forecast"
        ]
    ].to_string(index=False)
)


# ================================================================
# 11. SAVE RESULTS
# ================================================================

split_summary.to_csv(
    OUTPUT_DIR / "chronological_split_summary.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "baseline_predictions.csv",
    index=False
)

metrics_df.to_csv(
    OUTPUT_DIR / "baseline_evaluation_metrics.csv",
    index=False
)


# ================================================================
# 12. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("CHRONOLOGICAL EVALUATION COMPLETED")
print("=" * 70)

print("Validation folds: 2")

print("Final test observations: 12")

print("Baseline models evaluated: 2")

print("Metrics calculated: MAE, RMSE and WAPE")

print("\nAll outputs saved to:")

print(OUTPUT_DIR)

print("\nEvaluation completed successfully.")