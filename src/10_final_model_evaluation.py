# ================================================================
# SCRIPT 10: FINAL MODEL EVALUATION
# Project: Consumer Complaint Forecasting
#
# Purpose:
#   Evaluate all five forecasting models on the reserved
#   final test period: August 2022 to July 2023.
#
# Models:
#   1. Naive
#   2. Seasonal Naive
#   3. Holt Linear Trend
#   4. Holt Damped Trend
#   5. Holt-Winters Additive
#
# Important:
#   - Training data ends in July 2022.
#   - The final test period contains 12 observations.
#   - Test observations are never used for model fitting.
#   - No model tuning is performed using final test results.
# ================================================================


from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ================================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "monthly_complaints_modeling.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "final_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


TRAIN_END = pd.Timestamp("2022-07-01")

TEST_START = pd.Timestamp("2022-08-01")

TEST_END = pd.Timestamp("2023-07-01")

FORECAST_HORIZON = 12


# ================================================================
# 2. LOAD MODELING DATASET
# ================================================================

print("Loading modeling dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Modeling dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "month",
    "complaint_count"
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
# 3. VALIDATE AND PREPARE TIME SERIES
# ================================================================

print("\nPreparing monthly time series...")

df["month"] = pd.to_datetime(
    df["month"],
    errors="raise"
)

df = df.sort_values("month").reset_index(drop=True)

if df["month"].duplicated().any():
    raise ValueError(
        "Duplicate monthly observations detected."
    )

if df["complaint_count"].isna().any():
    raise ValueError(
        "Missing complaint counts detected."
    )

if not np.isfinite(df["complaint_count"]).all():
    raise ValueError(
        "Non-finite complaint counts detected."
    )

if (df["complaint_count"] < 0).any():
    raise ValueError(
        "Negative complaint counts detected."
    )

if not np.all(
    df["complaint_count"]
    == np.floor(df["complaint_count"])
):
    raise ValueError(
        "Complaint counts must be whole numbers."
    )

df = df.set_index("month")

df.index = pd.DatetimeIndex(
    df.index,
    freq="MS"
)

series = df["complaint_count"].astype(float)

print(f"Total observations: {len(series)}")
print(f"First month: {series.index.min():%Y-%m}")
print(f"Last month:  {series.index.max():%Y-%m}")


# ================================================================
# 4. CREATE FINAL TRAINING AND TEST SETS
# ================================================================

print("\nCreating final chronological split...")

train = series.loc[:TRAIN_END]

test = series.loc[TEST_START:TEST_END]

if len(train) != 62:
    raise ValueError(
        f"Expected 62 training observations, found {len(train)}."
    )

if len(test) != FORECAST_HORIZON:
    raise ValueError(
        f"Expected 12 test observations, found {len(test)}."
    )

if train.index.max() != TRAIN_END:
    raise ValueError(
        "Training period does not end in July 2022."
    )

if test.index.min() != TEST_START:
    raise ValueError(
        "Test period does not begin in August 2022."
    )

if test.index.max() != TEST_END:
    raise ValueError(
        "Test period does not end in July 2023."
    )

if train.index.max() >= test.index.min():
    raise ValueError(
        "Training and test periods overlap."
    )

print("\nFINAL TRAINING PERIOD")
print("---------------------")
print(f"Start: {train.index.min():%Y-%m}")
print(f"End:   {train.index.max():%Y-%m}")
print(f"Observations: {len(train)}")

print("\nFINAL TEST PERIOD")
print("-----------------")
print(f"Start: {test.index.min():%Y-%m}")
print(f"End:   {test.index.max():%Y-%m}")
print(f"Observations: {len(test)}")


# ================================================================
# 5. DEFINE EVALUATION METRICS
# ================================================================

def calculate_metrics(actual, predicted):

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
        "WAPE_percent": wape
    }


# ================================================================
# 6. GENERATE FORECASTS
# ================================================================

print("\nGenerating final test forecasts...")

predictions = pd.DataFrame(
    index=test.index
)

predictions.index.name = "month"

predictions["actual"] = test.values


# ------------------------------------------------
# MODEL 1: NAIVE
# ------------------------------------------------

print("\nFitting Naive baseline...")

last_observation = train.iloc[-1]

predictions["Naive"] = np.repeat(
    last_observation,
    FORECAST_HORIZON
)


# ------------------------------------------------
# MODEL 2: SEASONAL NAIVE
# ------------------------------------------------

print("Fitting Seasonal Naive baseline...")

seasonal_values = train.iloc[-12:].values

predictions["Seasonal_Naive"] = seasonal_values


# ------------------------------------------------
# MODEL 3: HOLT LINEAR TREND
# ------------------------------------------------

print("Fitting Holt Linear Trend...")

holt_linear_model = ExponentialSmoothing(
    train,
    trend="add",
    seasonal=None,
    initialization_method="estimated"
)

holt_linear_fit = holt_linear_model.fit(
    optimized=True
)

predictions["Holt_Linear"] = (
    holt_linear_fit.forecast(
        FORECAST_HORIZON
    ).values
)


# ------------------------------------------------
# MODEL 4: HOLT DAMPED TREND
# ------------------------------------------------

print("Fitting Holt Damped Trend...")

holt_damped_model = ExponentialSmoothing(
    train,
    trend="add",
    damped_trend=True,
    seasonal=None,
    initialization_method="estimated"
)

holt_damped_fit = holt_damped_model.fit(
    optimized=True
)

predictions["Holt_Damped"] = (
    holt_damped_fit.forecast(
        FORECAST_HORIZON
    ).values
)


# ------------------------------------------------
# MODEL 5: HOLT-WINTERS ADDITIVE
# ------------------------------------------------

print("Fitting Holt-Winters Additive...")

holt_winters_model = ExponentialSmoothing(
    train,
    trend="add",
    seasonal="add",
    seasonal_periods=12,
    initialization_method="estimated"
)

holt_winters_fit = holt_winters_model.fit(
    optimized=True
)

predictions["Holt_Winters_Additive"] = (
    holt_winters_fit.forecast(
        FORECAST_HORIZON
    ).values
)


# ================================================================
# 7. VALIDATE FORECAST OUTPUTS
# ================================================================

print("\nValidating forecast outputs...")

model_columns = [
    "Naive",
    "Seasonal_Naive",
    "Holt_Linear",
    "Holt_Damped",
    "Holt_Winters_Additive"
]

if predictions[model_columns].isna().any().any():
    raise ValueError(
        "Missing forecast values detected."
    )

if not np.isfinite(
    predictions[model_columns].to_numpy()
).all():
    raise ValueError(
        "Non-finite forecast values detected."
    )

if predictions[model_columns].shape != (
    FORECAST_HORIZON,
    5
):
    raise ValueError(
        "Unexpected forecast dimensions."
    )

print("All five models generated 12 forecasts successfully.")


# ================================================================
# 8. CALCULATE FINAL TEST PERFORMANCE
# ================================================================

print("\nCalculating final test performance...")

performance_records = []

for model_name in model_columns:

    metrics = calculate_metrics(
        predictions["actual"].values,
        predictions[model_name].values
    )

    performance_records.append({

        "Model": model_name,

        "MAE": metrics["MAE"],

        "RMSE": metrics["RMSE"],

        "WAPE_percent": metrics["WAPE_percent"]

    })


performance = pd.DataFrame(
    performance_records
)

performance = performance.sort_values(
    "MAE"
).reset_index(drop=True)

performance.insert(
    0,
    "Rank",
    range(1, len(performance) + 1)
)


# ================================================================
# 9. SAVE FINAL PREDICTIONS
# ================================================================

predictions_output = (
    OUTPUT_DIR
    / "final_test_predictions.csv"
)

predictions.to_csv(
    predictions_output,
    index=True
)


# ================================================================
# 10. SAVE FINAL PERFORMANCE SUMMARY
# ================================================================

performance_output = (
    OUTPUT_DIR
    / "final_test_model_performance.csv"
)

performance.to_csv(
    performance_output,
    index=False
)


# ================================================================
# 11. DISPLAY FINAL RESULTS
# ================================================================

print("\n" + "=" * 75)
print("FINAL TEST MODEL PERFORMANCE")
print("=" * 75)

print(
    performance.to_string(
        index=False,
        formatters={
            "MAE": "{:.3f}".format,
            "RMSE": "{:.3f}".format,
            "WAPE_percent": "{:.3f}%".format
        }
    )
)


# ================================================================
# 12. DISPLAY ACTUAL VS PREDICTED VALUES
# ================================================================

print("\n" + "=" * 75)
print("FINAL TEST ACTUAL VS PREDICTED VALUES")
print("=" * 75)

print(
    predictions.round(2).to_string()
)


# ================================================================
# 13. COMPARE PREFERRED MODEL AGAINST NAIVE BASELINE
# ================================================================

print("\n" + "=" * 75)
print("HOLT DAMPED VS NAIVE BASELINE")
print("=" * 75)

naive_mae = performance.loc[
    performance["Model"] == "Naive",
    "MAE"
].iloc[0]

damped_mae = performance.loc[
    performance["Model"] == "Holt_Damped",
    "MAE"
].iloc[0]

naive_rmse = performance.loc[
    performance["Model"] == "Naive",
    "RMSE"
].iloc[0]

damped_rmse = performance.loc[
    performance["Model"] == "Holt_Damped",
    "RMSE"
].iloc[0]

naive_wape = performance.loc[
    performance["Model"] == "Naive",
    "WAPE_percent"
].iloc[0]

damped_wape = performance.loc[
    performance["Model"] == "Holt_Damped",
    "WAPE_percent"
].iloc[0]


mae_improvement = (
    (naive_mae - damped_mae)
    / naive_mae
) * 100

rmse_improvement = (
    (naive_rmse - damped_rmse)
    / naive_rmse
) * 100

wape_improvement = (
    (naive_wape - damped_wape)
    / naive_wape
) * 100


print(f"Naive MAE:       {naive_mae:.3f}")
print(f"Holt Damped MAE: {damped_mae:.3f}")
print(f"MAE improvement: {mae_improvement:.2f}%")

print()

print(f"Naive RMSE:       {naive_rmse:.3f}")
print(f"Holt Damped RMSE: {damped_rmse:.3f}")
print(f"RMSE improvement: {rmse_improvement:.2f}%")

print()

print(f"Naive WAPE:       {naive_wape:.3f}%")
print(f"Holt Damped WAPE: {damped_wape:.3f}%")
print(f"WAPE improvement: {wape_improvement:.2f}%")


# ================================================================
# 14. FINAL COMPLETION SUMMARY
# ================================================================

print("\n" + "=" * 75)
print("FINAL MODEL EVALUATION COMPLETED")
print("=" * 75)

print("\nTraining observations:", len(train))
print("Test observations:", len(test))
print("Models evaluated:", len(model_columns))

print("\nSaved outputs:")

print(predictions_output)

print(performance_output)

print("\nFinal test evaluation completed successfully.")