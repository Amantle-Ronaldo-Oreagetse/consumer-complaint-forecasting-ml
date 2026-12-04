# ================================================================
# SCRIPT 12: FINAL MODEL FITTING AND SERIALIZATION
# Project: Consumer Complaint Forecasting
#
# Selected model:
#   Holt Damped Trend
#
# Purpose:
#   1. Fit the selected model using all 74 observations.
#   2. Serialize the fitted model using joblib.
#   3. Save model metadata.
#   4. Reload and verify the saved model.
#   5. Generate 12-month future forecasts.
#
# Historical training period:
#   June 2017 - July 2023
#
# Forecast period:
#   August 2023 - July 2024
#
# IMPORTANT:
#   The final test period has already been evaluated.
#   No further model selection or parameter tuning occurs here.
# ================================================================


from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import statsmodels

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

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "holt_damped_forecasting"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "deployment_forecasts"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


MODEL_FILE = (
    MODEL_DIR
    / "holt_damped_model.joblib"
)

METADATA_FILE = (
    MODEL_DIR
    / "model_metadata.json"
)

FORECAST_FILE = (
    RESULTS_DIR
    / "holt_damped_future_forecast.csv"
)


FORECAST_HORIZON = 12

EXPECTED_OBSERVATIONS = 74

EXPECTED_START = pd.Timestamp("2017-06-01")

EXPECTED_END = pd.Timestamp("2023-07-01")


# ================================================================
# 2. LOAD THE COMPLETE MODELING DATASET
# ================================================================

print("Loading complete modeling dataset...")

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
# 3. PREPARE AND VALIDATE TIME SERIES
# ================================================================

print("\nPreparing historical time series...")

df["month"] = pd.to_datetime(
    df["month"],
    errors="raise"
)

df = (
    df.sort_values("month")
    .reset_index(drop=True)
)

if df["month"].duplicated().any():
    raise ValueError(
        "Duplicate monthly observations detected."
    )

if df["complaint_count"].isna().any():
    raise ValueError(
        "Missing complaint counts detected."
    )

if not np.isfinite(
    df["complaint_count"].to_numpy(dtype=float)
).all():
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


# Construct monthly time series.

series = pd.Series(
    df["complaint_count"].astype(float).values,
    index=pd.DatetimeIndex(
        df["month"],
        freq="MS"
    ),
    name="complaint_count"
)


# ================================================================
# 4. VERIFY THE COMPLETE TRAINING PERIOD
# ================================================================

print("\nChecking historical observations...")

if len(series) != EXPECTED_OBSERVATIONS:
    raise ValueError(
        f"Expected {EXPECTED_OBSERVATIONS} observations, "
        f"found {len(series)}."
    )

if series.index.min() != EXPECTED_START:
    raise ValueError(
        "Unexpected starting month."
    )

if series.index.max() != EXPECTED_END:
    raise ValueError(
        "Unexpected ending month."
    )

expected_dates = pd.date_range(
    start=EXPECTED_START,
    end=EXPECTED_END,
    freq="MS"
)

if not series.index.equals(expected_dates):
    raise ValueError(
        "Monthly observations are not continuous."
    )


print("\nHISTORICAL TRAINING DATA")
print("------------------------")

print(f"Observations: {len(series)}")

print(f"Start: {series.index.min():%Y-%m}")

print(f"End:   {series.index.max():%Y-%m}")

print(f"Mean monthly complaints: {series.mean():.2f}")

print(f"Minimum monthly complaints: {series.min():.0f}")

print(f"Maximum monthly complaints: {series.max():.0f}")


# ================================================================
# 5. FIT FINAL HOLT DAMPED TREND MODEL
# ================================================================

print("\nFitting final Holt Damped Trend model...")

final_model = ExponentialSmoothing(
    series,
    trend="add",
    damped_trend=True,
    seasonal=None,
    initialization_method="estimated"
)

final_fit = final_model.fit(
    optimized=True
)

print("\nFinal model fitted successfully.")

print("\nModel configuration:")
print("Trend: Additive")
print("Damped trend: True")
print("Seasonality: None")
print("Initialization: Estimated")
print("Optimization: True")


# ================================================================
# 6. DISPLAY FITTED MODEL PARAMETERS
# ================================================================

print("\n" + "=" * 70)

print("FINAL MODEL PARAMETERS")

print("=" * 70)

for parameter, value in final_fit.params.items():

    print(f"{parameter}: {value}")


# ================================================================
# 7. GENERATE ORIGINAL MODEL FORECASTS
# ================================================================

print("\nGenerating forecasts from the fitted model...")

original_forecast = final_fit.forecast(
    FORECAST_HORIZON
)

forecast_dates = pd.date_range(
    start=EXPECTED_END + pd.offsets.MonthBegin(1),
    periods=FORECAST_HORIZON,
    freq="MS"
)

original_forecast = pd.Series(
    np.asarray(original_forecast),
    index=forecast_dates,
    name="predicted_complaints"
)

if len(original_forecast) != FORECAST_HORIZON:
    raise ValueError(
        "Unexpected forecast horizon."
    )

if not np.isfinite(original_forecast.values).all():
    raise ValueError(
        "Non-finite forecast values detected."
    )

if (original_forecast < 0).any():
    raise ValueError(
        "Negative complaint forecasts detected."
    )


# ================================================================
# 8. SERIALIZE FINAL MODEL USING JOBLIB
# ================================================================

print("\nSaving fitted model using joblib...")

joblib.dump(
    final_fit,
    MODEL_FILE
)

if not MODEL_FILE.exists():
    raise RuntimeError(
        "Model serialization failed."
    )

print("\nModel saved successfully.")

print(MODEL_FILE)

print(
    f"Model file size: "
    f"{MODEL_FILE.stat().st_size / 1024:.2f} KB"
)


# ================================================================
# 9. PREPARE MODEL METADATA
# ================================================================

print("\nPreparing model metadata...")

metadata = {

    "project": "Consumer Complaint Forecasting",

    "model_name": "Holt Damped Trend",

    "model_type": "Exponential Smoothing",

    "selection_basis": (
        "Selected based on combined chronological "
        "validation performance."
    ),

    "validation_performance": {

        "MAE": 146.598,

        "RMSE": 182.242,

        "WAPE_percent": 15.675

    },

    "final_test_performance": {

        "MAE": 154.691,

        "RMSE": 232.763,

        "WAPE_percent": 12.983

    },

    "configuration": {

        "trend": "add",

        "damped_trend": True,

        "seasonal": None,

        "initialization_method": "estimated",

        "optimized": True

    },

    "training_data": {

        "observations": int(len(series)),

        "start_month": str(
            series.index.min().date()
        ),

        "end_month": str(
            series.index.max().date()
        ),

        "target_variable": "complaint_count",

        "frequency": "Monthly"

    },

    "forecast_configuration": {

        "forecast_horizon": FORECAST_HORIZON,

        "forecast_start": str(
            forecast_dates.min().date()
        ),

        "forecast_end": str(
            forecast_dates.max().date()
        )

    },

    "software_versions": {

        "python_compatible_model": "Python 3.14",

        "pandas": pd.__version__,

        "numpy": np.__version__,

        "statsmodels": statsmodels.__version__,

        "joblib": joblib.__version__

    },

    "model_file": MODEL_FILE.name

}


with open(
    METADATA_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


print("Metadata saved successfully.")

print(METADATA_FILE)


# ================================================================
# 10. RELOAD SAVED MODEL
# ================================================================

print("\nReloading serialized model...")

loaded_model = joblib.load(
    MODEL_FILE
)

print("Serialized model loaded successfully.")


# ================================================================
# 11. VERIFY RELOADED MODEL FORECASTS
# ================================================================

print("\nVerifying reloaded model predictions...")

reloaded_forecast = loaded_model.forecast(
    FORECAST_HORIZON
)

reloaded_forecast = np.asarray(
    reloaded_forecast
)

original_forecast_values = np.asarray(
    original_forecast
)

if not np.allclose(
    original_forecast_values,
    reloaded_forecast,
    rtol=1e-9,
    atol=1e-9
):
    raise AssertionError(
        "Reloaded model forecasts do not match original forecasts."
    )

print(
    "SUCCESS: Original and reloaded model forecasts match."
)


# ================================================================
# 12. SAVE FUTURE FORECASTS
# ================================================================

print("\nPreparing future forecast output...")

forecast_output = pd.DataFrame({

    "month": forecast_dates,

    "predicted_complaints": original_forecast_values

})

forecast_output["predicted_complaints_rounded"] = (
    forecast_output["predicted_complaints"]
    .round()
    .astype(int)
)

forecast_output.to_csv(
    FORECAST_FILE,
    index=False
)


# ================================================================
# 13. DISPLAY FUTURE FORECASTS
# ================================================================

print("\n" + "=" * 70)

print("12-MONTH FUTURE COMPLAINT FORECAST")

print("=" * 70)

print(
    forecast_output.round({
        "predicted_complaints": 2
    }).to_string(index=False)
)


# ================================================================
# 14. FINAL SERIALIZATION VERIFICATION
# ================================================================

print("\n" + "=" * 70)

print("MODEL SERIALIZATION VERIFICATION")

print("=" * 70)

print("Model file exists:", MODEL_FILE.exists())

print("Metadata file exists:", METADATA_FILE.exists())

print("Forecast file exists:", FORECAST_FILE.exists())

print(
    "Reloaded model verification: PASSED"
)

print(
    "Forecast horizon:",
    FORECAST_HORIZON
)

print(
    "Training observations:",
    len(series)
)


# ================================================================
# 15. COMPLETION SUMMARY
# ================================================================

print("\n" + "=" * 70)

print("FINAL MODEL FITTING AND SERIALIZATION COMPLETED")

print("=" * 70)

print("\nSaved model:")

print(MODEL_FILE)

print("\nSaved metadata:")

print(METADATA_FILE)

print("\nSaved future forecasts:")

print(FORECAST_FILE)

print("\nThe final Holt Damped model is ready for inference.")