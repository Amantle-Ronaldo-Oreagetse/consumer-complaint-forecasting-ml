# ================================================================
# SCRIPT 07: EXPONENTIAL SMOOTHING MODELS
# Project: Consumer Complaint Forecasting
#
# Objective:
# Evaluate three exponential smoothing forecasting models using
# the same chronological validation folds established in Script 06.
#
# Models:
# 1. Holt's Linear Trend
# 2. Holt's Damped Trend
# 3. Holt-Winters Additive Seasonality
#
# Evaluation metrics:
# - Mean Absolute Error (MAE)
# - Root Mean Squared Error (RMSE)
# - Weighted Absolute Percentage Error (WAPE)
#
# IMPORTANT:
# The final test period is NOT used in this script.
# ================================================================


# ================================================================
# 1. IMPORT LIBRARIES
# ================================================================

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
except ImportError as error:
    raise ImportError(
        "Statsmodels is required for this script.\n"
        "Install it using: python -m pip install statsmodels"
    ) from error


# ================================================================
# 2. DEFINE PROJECT PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "monthly_complaints_modeling.csv"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "exponential_smoothing"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ================================================================
# 3. LOAD FORECASTING DATASET
# ================================================================

print("\nLoading monthly forecasting dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print(f"Dataset shape: {df.shape}")
print("\nAvailable columns:")
print(df.columns.tolist())


# ================================================================
# 4. IDENTIFY DATE AND COMPLAINT COUNT COLUMNS
# ================================================================

# The script accommodates common column-name variations.

date_candidates = [
    "month",
    "Month",
    "date",
    "Date",
    "submission_month",
    "Submission_Month"
]

count_candidates = [
    "complaint_count",
    "Complaint_Count",
    "monthly_complaints",
    "Monthly_Complaints",
    "complaints",
    "Complaints",
    "count",
    "Count"
]

date_column = next(
    (column for column in date_candidates if column in df.columns),
    None
)

count_column = next(
    (column for column in count_candidates if column in df.columns),
    None
)

if date_column is None:
    raise ValueError(
        "Could not identify the monthly date column. "
        "Check the available columns printed above."
    )

if count_column is None:
    raise ValueError(
        "Could not identify the complaint count column. "
        "Check the available columns printed above."
    )

print(f"\nDate column identified: {date_column}")
print(f"Complaint count column identified: {count_column}")


# ================================================================
# 5. PREPARE TIME SERIES
# ================================================================

df[date_column] = pd.to_datetime(
    df[date_column],
    errors="coerce"
)

df[count_column] = pd.to_numeric(
    df[count_column],
    errors="coerce"
)

df = df.dropna(
    subset=[date_column, count_column]
).copy()

df = df.sort_values(date_column)

df = df.set_index(date_column)

# Convert dates to monthly frequency.
df.index = df.index.to_period("M").to_timestamp()

# Ensure there is exactly one observation per month.
if df.index.duplicated().any():
    raise ValueError(
        "Duplicate monthly observations detected."
    )

series = df[count_column].astype(float)

series = series.asfreq("MS")

if series.isna().any():
    raise ValueError(
        "Missing monthly observations detected. "
        "Resolve these before fitting forecasting models."
    )

if len(series) != 74:
    raise ValueError(
        f"Expected 74 modeling observations, "
        f"but found {len(series)}."
    )

print("\nTime series preparation completed.")
print(f"Number of observations: {len(series)}")
print(f"First observation: {series.index.min():%Y-%m}")
print(f"Last observation:  {series.index.max():%Y-%m}")


# ================================================================
# 6. DEFINE CHRONOLOGICAL VALIDATION FOLDS
# ================================================================

# These are identical to the validation folds used in Script 06.

folds = {
    "Fold 1": {
        "train_end": 38,
        "validation_end": 50
    },

    "Fold 2": {
        "train_end": 50,
        "validation_end": 62
    }
}

FORECAST_HORIZON = 12


# ================================================================
# 7. DEFINE FORECASTING MODELS
# ================================================================

models = {

    "Holt Linear Trend": {
        "trend": "add",
        "damped_trend": False,
        "seasonal": None
    },

    "Holt Damped Trend": {
        "trend": "add",
        "damped_trend": True,
        "seasonal": None
    },

    "Holt-Winters Additive": {
        "trend": "add",
        "damped_trend": False,
        "seasonal": "add",
        "seasonal_periods": 12
    }

}


# ================================================================
# 8. DEFINE EVALUATION METRICS
# ================================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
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
# 9. FIT MODELS AND GENERATE VALIDATION FORECASTS
# ================================================================

print("\n" + "=" * 75)
print("EXPONENTIAL SMOOTHING MODEL EVALUATION")
print("=" * 75)

all_predictions = []
all_metrics = []

for fold_name, fold_config in folds.items():

    train_end = fold_config["train_end"]
    validation_end = fold_config["validation_end"]

    train = series.iloc[:train_end]

    validation = series.iloc[
        train_end:validation_end
    ]

    print("\n" + "=" * 75)
    print(f"{fold_name.upper()}")
    print("=" * 75)

    print(
        f"Training period: "
        f"{train.index.min():%Y-%m} to "
        f"{train.index.max():%Y-%m}"
    )

    print(
        f"Training observations: {len(train)}"
    )

    print(
        f"Validation period: "
        f"{validation.index.min():%Y-%m} to "
        f"{validation.index.max():%Y-%m}"
    )

    print(
        f"Validation observations: {len(validation)}"
    )

    if len(validation) != FORECAST_HORIZON:
        raise ValueError(
            f"{fold_name} does not contain "
            f"{FORECAST_HORIZON} validation observations."
        )

    for model_name, model_config in models.items():

        print("\n" + "-" * 65)
        print(f"Fitting: {model_name}")

        try:

            # Fit the model using training observations only.
            with warnings.catch_warnings(record=True) as caught_warnings:

                warnings.simplefilter("always")

                model = ExponentialSmoothing(
                    train,
                    initialization_method="estimated",
                    **model_config
                )

                fitted_model = model.fit(
                    optimized=True
                )

            # Generate a 12-month forecast.
            forecast = fitted_model.forecast(
                FORECAST_HORIZON
            )

            forecast = pd.Series(
                np.asarray(forecast),
                index=validation.index
            )

            # Evaluate predictions.
            metrics = calculate_metrics(
                validation.values,
                forecast.values
            )

            print(f"MAE:  {metrics['MAE']:.3f}")
            print(f"RMSE: {metrics['RMSE']:.3f}")
            print(f"WAPE: {metrics['WAPE_Percent']:.3f}%")

            if caught_warnings:
                print(
                    f"Model generated "
                    f"{len(caught_warnings)} warning(s)."
                )

                for warning_message in caught_warnings[:3]:
                    print(
                        "Warning:",
                        str(warning_message.message)
                    )

            # Store evaluation metrics.
            all_metrics.append({

                "Fold": fold_name,
                "Model": model_name,
                "Training_Observations": len(train),
                "Validation_Observations": len(validation),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "WAPE_Percent": metrics["WAPE_Percent"],
                "Status": "Successful"

            })

            # Store individual predictions.
            for date, actual, predicted in zip(
                validation.index,
                validation.values,
                forecast.values
            ):

                all_predictions.append({

                    "Fold": fold_name,
                    "Date": date,
                    "Model": model_name,
                    "Actual_Complaints": actual,
                    "Predicted_Complaints": predicted,
                    "Absolute_Error": abs(
                        actual - predicted
                    )

                })

        except Exception as error:

            print(
                f"MODEL FAILED: {model_name}"
            )

            print(f"Reason: {error}")

            all_metrics.append({

                "Fold": fold_name,
                "Model": model_name,
                "Training_Observations": len(train),
                "Validation_Observations": len(validation),
                "MAE": np.nan,
                "RMSE": np.nan,
                "WAPE_Percent": np.nan,
                "Status": f"Failed: {error}"

            })


# ================================================================
# 10. CREATE RESULTS DATAFRAMES
# ================================================================

metrics_df = pd.DataFrame(all_metrics)

predictions_df = pd.DataFrame(all_predictions)


# ================================================================
# 11. CALCULATE COMBINED VALIDATION PERFORMANCE
# ================================================================

print("\n" + "=" * 75)
print("COMBINED VALIDATION PERFORMANCE")
print("=" * 75)

combined_metrics = []

for model_name in models.keys():

    model_predictions = predictions_df[
        predictions_df["Model"] == model_name
    ]

    if model_predictions.empty:
        continue

    combined = calculate_metrics(
        model_predictions["Actual_Complaints"],
        model_predictions["Predicted_Complaints"]
    )

    combined_metrics.append({

        "Model": model_name,
        "Validation_Observations": len(model_predictions),
        "MAE": combined["MAE"],
        "RMSE": combined["RMSE"],
        "WAPE_Percent": combined["WAPE_Percent"]

    })

    print(f"\n{model_name}")

    print(f"MAE:  {combined['MAE']:.3f}")
    print(f"RMSE: {combined['RMSE']:.3f}")
    print(f"WAPE: {combined['WAPE_Percent']:.3f}%")


combined_metrics_df = pd.DataFrame(
    combined_metrics
)


# ================================================================
# 12. SAVE RESULTS
# ================================================================

metrics_path = (
    RESULTS_DIR
    / "exponential_smoothing_fold_metrics.csv"
)

predictions_path = (
    RESULTS_DIR
    / "exponential_smoothing_predictions.csv"
)

combined_path = (
    RESULTS_DIR
    / "exponential_smoothing_combined_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

combined_metrics_df.to_csv(
    combined_path,
    index=False
)


# ================================================================
# 13. DISPLAY FOLD-LEVEL RESULTS
# ================================================================

print("\n" + "=" * 75)
print("FOLD-LEVEL MODEL PERFORMANCE")
print("=" * 75)

print(
    metrics_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}"
    )
)


# ================================================================
# 14. DISPLAY COMBINED RESULTS
# ================================================================

print("\n" + "=" * 75)
print("COMBINED VALIDATION RESULTS")
print("=" * 75)

if not combined_metrics_df.empty:

    combined_metrics_df = combined_metrics_df.sort_values(
        "WAPE_Percent"
    )

    print(
        combined_metrics_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    print("\nBest model by combined validation WAPE:")

    print(
        combined_metrics_df.iloc[0]["Model"]
    )

else:

    print("No models completed successfully.")


# ================================================================
# 15. FINAL VALIDATION
# ================================================================

print("\n" + "=" * 75)
print("SCRIPT 07 COMPLETED")
print("=" * 75)

print("\nOutput files:")

print(metrics_path)
print(predictions_path)
print(combined_path)

print("\nFinal test data was NOT accessed.")

print(
    "\nThe exponential smoothing models have been evaluated "
    "using the two established chronological validation folds."
)

print(
    "\nModel selection should consider both fold-level "
    "and combined validation performance."
)

print("=" * 75)