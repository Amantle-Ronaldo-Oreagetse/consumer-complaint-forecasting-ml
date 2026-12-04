"""
SCRIPT 13: STANDALONE MODEL INFERENCE

Purpose:
    Load the serialized Holt Damped forecasting model and generate
    forecasts for a user-defined number of future months.

Important:
    - The model is loaded from disk; it is NOT retrained.
    - Forecast dates are based on the model's historical training endpoint.
    - The current dataset ends in July 2023.
    - These forecasts therefore begin in August 2023, not the current date.

Input:
    models/holt_damped_forecasting/holt_damped_model.joblib
    models/holt_damped_forecasting/model_metadata.json

Output:
    results/inference/holt_damped_inference_forecast.csv
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "holt_damped_forecasting"
    / "holt_damped_model.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "models"
    / "holt_damped_forecasting"
    / "model_metadata.json"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "inference"

OUTPUT_PATH = (
    OUTPUT_DIR
    / "holt_damped_inference_forecast.csv"
)

# Change this value to generate a different forecast horizon.
# Examples: 6, 12, or 24 months.
FORECAST_HORIZON = 12


# ============================================================
# 2. VALIDATE CONFIGURATION
# ============================================================

print("=" * 70)
print("STANDALONE MODEL INFERENCE")
print("=" * 70)

if (
    isinstance(FORECAST_HORIZON, bool)
    or not isinstance(FORECAST_HORIZON, int)
    or FORECAST_HORIZON <= 0
):
    raise ValueError(
        "FORECAST_HORIZON must be a positive integer."
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Saved model not found: {MODEL_PATH}"
    )

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Model metadata not found: {METADATA_PATH}"
    )

print(f"\nForecast horizon: {FORECAST_HORIZON} months")


# ============================================================
# 3. LOAD MODEL METADATA
# ============================================================

print("\nLoading model metadata...")

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

print("Model metadata loaded successfully.")

print("\nModel information:")
print(f"Model name: {metadata.get('model_name', 'Not specified')}")
print(f"Model type: {metadata.get('model_type', 'Not specified')}")


# ============================================================
# 4. LOAD SERIALIZED MODEL
# ============================================================

print("\nLoading saved forecasting model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 5. VERIFY TRAINING ENDPOINT
# ============================================================

print("\nVerifying model training period...")

training_data = metadata.get("training_data", {})

training_end = training_data.get("end_month")

if training_end is None:
    raise KeyError(
        "The metadata does not contain training_data['end_month']."
    )

training_end = pd.to_datetime(training_end)

# Retrieve the final date stored in the fitted model.
model_index = model.model._index

if not isinstance(model_index, pd.DatetimeIndex):
    raise TypeError(
        "The fitted model does not contain a DatetimeIndex."
    )

model_end = pd.Timestamp(model_index[-1])

if model_end.to_period("M") != training_end.to_period("M"):
    raise ValueError(
        "Training endpoint mismatch between the saved model "
        "and its metadata."
    )

print(f"Training start: {training_data.get('start_month')}")
print(f"Training end:   {training_end:%Y-%m-%d}")


# ============================================================
# 6. GENERATE FORECASTS
# ============================================================

print("\nGenerating forecasts...")

forecast_values = np.asarray(
    model.forecast(FORECAST_HORIZON),
    dtype=float
)

if len(forecast_values) != FORECAST_HORIZON:
    raise ValueError(
        "The model returned an unexpected number of forecasts."
    )

if not np.isfinite(forecast_values).all():
    raise ValueError(
        "Forecasts contain missing or infinite values."
    )

if (forecast_values < 0).any():
    raise ValueError(
        "Forecasts contain negative complaint counts."
    )

# Generate monthly dates immediately after the training endpoint.
forecast_dates = pd.date_range(
    start=training_end.to_period("M").to_timestamp() + pd.offsets.MonthBegin(1),
    periods=FORECAST_HORIZON,
    freq="MS"
)


# ============================================================
# 7. CONSTRUCT INFERENCE OUTPUT
# ============================================================

forecast_results = pd.DataFrame({
    "Forecast_Month": forecast_dates,
    "Predicted_Complaints": forecast_values,
    "Rounded_Predicted_Complaints": np.rint(
        forecast_values
    ).astype(int)
})

forecast_results["Forecast_Month"] = (
    forecast_results["Forecast_Month"].dt.strftime("%Y-%m")
)

print("\nForecast generation completed.")


# ============================================================
# 8. VERIFY AGAINST SCRIPT 12 OUTPUT
# ============================================================

# ============================================================
# 8. VERIFY AGAINST SCRIPT 12 OUTPUT
# ============================================================

print("\nChecking consistency with the original deployment forecast...")

REFERENCE_PATH = (
    PROJECT_ROOT
    / "results"
    / "deployment_forecasts"
    / "holt_damped_future_forecast.csv"
)

if FORECAST_HORIZON == 12 and REFERENCE_PATH.exists():

    reference = pd.read_csv(REFERENCE_PATH)

    # Identify numeric columns that could contain forecast values.
    numeric_columns = reference.select_dtypes(
        include="number"
    ).columns.tolist()

    matching_column = None

    for column in numeric_columns:

        reference_values = reference[column].to_numpy(
            dtype=float
        )

        if len(reference_values) != FORECAST_HORIZON:
            continue

        if np.isfinite(reference_values).all():

            if np.allclose(
                forecast_values,
                reference_values,
                rtol=1e-9,
                atol=1e-9
            ):
                matching_column = column
                break

    if matching_column is not None:

        print(
            "PASS: Inference forecasts match the original "
            "deployment forecasts."
        )

        print(
            f"Matched reference column: {matching_column}"
        )

    else:

        raise AssertionError(
            "Inference forecasts could not be matched against "
            "any numeric column in the original deployment file.\n"
            f"Available columns: {reference.columns.tolist()}"
        )

else:

    print(
        "Reference comparison skipped. "
        "A 12-month reference forecast is required."
    )


# ============================================================
# 9. SAVE INFERENCE RESULTS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

forecast_results.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nInference results saved successfully.")


# ============================================================
# 10. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("INFERENCE RESULTS")
print("=" * 70)

print(forecast_results.to_string(index=False))

print("\n" + "=" * 70)
print("INFERENCE SUMMARY")
print("=" * 70)

print(f"Number of forecast months: {len(forecast_results)}")

print(
    "First forecast month:     "
    f"{forecast_results['Forecast_Month'].iloc[0]}"
)

print(
    "Last forecast month:      "
    f"{forecast_results['Forecast_Month'].iloc[-1]}"
)

print(
    "Average forecast:         "
    f"{forecast_values.mean():.2f}"
)

print(
    "Minimum forecast:         "
    f"{forecast_values.min():.2f}"
)

print(
    "Maximum forecast:         "
    f"{forecast_values.max():.2f}"
)

print(f"\nOutput file: {OUTPUT_PATH}")

print("\nSCRIPT 13 COMPLETED SUCCESSFULLY.")