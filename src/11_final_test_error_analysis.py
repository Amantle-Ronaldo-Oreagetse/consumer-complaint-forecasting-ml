# ================================================================
# SCRIPT 11: FINAL TEST ERROR ANALYSIS
# Project: Consumer Complaint Forecasting
#
# Purpose:
#   Conduct a detailed error analysis of all five forecasting
#   models on the reserved final test period.
#
# Models:
#   1. Naive
#   2. Seasonal Naive
#   3. Holt Linear Trend
#   4. Holt Damped Trend
#   5. Holt-Winters Additive
#
# Analysis:
#   - Overall error summary
#   - Monthly forecast errors
#   - Largest forecasting errors
#   - Underprediction vs overprediction
#   - High-volume month performance
#   - Actual vs predicted plots
#   - Residual plots
#   - Error distribution plots
#
# Residual definition:
#   Residual = Actual - Predicted
#
#   Positive residual: Underprediction
#   Negative residual: Overprediction
# ================================================================


from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ================================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "final_evaluation"
    / "final_test_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "final_error_analysis"
)

FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


MODEL_COLUMNS = [
    "Naive",
    "Seasonal_Naive",
    "Holt_Linear",
    "Holt_Damped",
    "Holt_Winters_Additive"
]

EXPECTED_TEST_OBSERVATIONS = 12


# ================================================================
# 2. LOAD FINAL TEST PREDICTIONS
# ================================================================

print("Loading final test predictions...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Final predictions file not found: {INPUT_FILE}"
    )

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["month"]
)

required_columns = [
    "month",
    "actual"
] + MODEL_COLUMNS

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
# 3. VALIDATE DATA
# ================================================================

print("\nValidating final test predictions...")

df = df.sort_values("month").reset_index(drop=True)

if len(df) != EXPECTED_TEST_OBSERVATIONS:
    raise ValueError(
        f"Expected {EXPECTED_TEST_OBSERVATIONS} test observations, "
        f"found {len(df)}."
    )

if df["month"].duplicated().any():
    raise ValueError(
        "Duplicate test months detected."
    )

if df[required_columns[1:]].isna().any().any():
    raise ValueError(
        "Missing actual or predicted values detected."
    )

if not np.isfinite(
    df[required_columns[1:]].to_numpy()
).all():
    raise ValueError(
        "Non-finite actual or predicted values detected."
    )

expected_dates = pd.date_range(
    start="2022-08-01",
    end="2023-07-01",
    freq="MS"
)

if not df["month"].reset_index(drop=True).equals(
    pd.Series(expected_dates, name="month")
):
    raise ValueError(
        "Unexpected test dates. Expected August 2022 to July 2023."
    )

print("Validation successful.")

print(f"Test observations: {len(df)}")
print(f"First month: {df['month'].min():%Y-%m}")
print(f"Last month:  {df['month'].max():%Y-%m}")


# ================================================================
# 4. CALCULATE MONTHLY FORECAST ERRORS
# ================================================================

print("\nCalculating monthly forecast errors...")

error_records = []

for _, row in df.iterrows():

    for model in MODEL_COLUMNS:

        actual = row["actual"]

        predicted = row[model]

        residual = actual - predicted

        absolute_error = abs(residual)

        percentage_error = (
            absolute_error / actual
        ) * 100 if actual != 0 else np.nan

        if residual > 0:
            error_direction = "Underprediction"

        elif residual < 0:
            error_direction = "Overprediction"

        else:
            error_direction = "Exact prediction"

        error_records.append({

            "month": row["month"],

            "Model": model,

            "Actual": actual,

            "Predicted": predicted,

            "Residual": residual,

            "Absolute_Error": absolute_error,

            "Absolute_Percentage_Error": percentage_error,

            "Error_Direction": error_direction

        })


monthly_errors = pd.DataFrame(
    error_records
)


# ================================================================
# 5. OVERALL ERROR SUMMARY
# ================================================================

print("\nCalculating overall error summaries...")

overall_records = []

for model in MODEL_COLUMNS:

    model_errors = monthly_errors[
        monthly_errors["Model"] == model
    ]

    residuals = model_errors["Residual"]

    absolute_errors = model_errors["Absolute_Error"]

    actuals = model_errors["Actual"]

    predictions = model_errors["Predicted"]

    mae = absolute_errors.mean()

    rmse = np.sqrt(
        np.mean(residuals ** 2)
    )

    wape = (
        absolute_errors.sum()
        / actuals.abs().sum()
    ) * 100

    mean_error = residuals.mean()

    mean_absolute_percentage_error = (
        model_errors["Absolute_Percentage_Error"].mean()
    )

    overall_records.append({

        "Model": model,

        "MAE": mae,

        "RMSE": rmse,

        "WAPE_percent": wape,

        "MAPE_percent": mean_absolute_percentage_error,

        "Mean_Residual": mean_error,

        "Mean_Absolute_Error": mae,

        "Maximum_Absolute_Error": absolute_errors.max(),

        "Underpredictions": (
            residuals > 0
        ).sum(),

        "Overpredictions": (
            residuals < 0
        ).sum(),

        "Exact_Predictions": (
            residuals == 0
        ).sum()

    })


overall_summary = pd.DataFrame(
    overall_records
)

overall_summary = overall_summary.sort_values(
    "MAE"
).reset_index(drop=True)

overall_summary.insert(
    0,
    "Rank",
    range(1, len(overall_summary) + 1)
)


# ================================================================
# 6. LARGEST FORECAST ERRORS
# ================================================================

print("\nIdentifying largest forecasting errors...")

largest_errors = monthly_errors.sort_values(
    "Absolute_Error",
    ascending=False
).reset_index(drop=True)

largest_errors.insert(
    0,
    "Error_Rank",
    range(1, len(largest_errors) + 1)
)

largest_errors = largest_errors.head(15)


# ================================================================
# 7. ERROR DIRECTION ANALYSIS
# ================================================================

print("\nAnalysing underprediction and overprediction...")

direction_records = []

for model in MODEL_COLUMNS:

    model_errors = monthly_errors[
        monthly_errors["Model"] == model
    ]

    under = model_errors[
        model_errors["Error_Direction"] == "Underprediction"
    ]

    over = model_errors[
        model_errors["Error_Direction"] == "Overprediction"
    ]

    exact = model_errors[
        model_errors["Error_Direction"] == "Exact prediction"
    ]

    direction_records.append({

        "Model": model,

        "Underpredictions": len(under),

        "Overpredictions": len(over),

        "Exact_Predictions": len(exact),

        "Mean_Underprediction_Error": (
            under["Absolute_Error"].mean()
            if len(under) > 0 else 0
        ),

        "Mean_Overprediction_Error": (
            over["Absolute_Error"].mean()
            if len(over) > 0 else 0
        ),

        "Total_Underprediction_Error": (
            under["Absolute_Error"].sum()
        ),

        "Total_Overprediction_Error": (
            over["Absolute_Error"].sum()
        )

    })


direction_summary = pd.DataFrame(
    direction_records
)


# ================================================================
# 8. HIGH-VOLUME MONTH ERROR ANALYSIS
# ================================================================

print("\nAnalysing high-volume months...")

# Use the 75th percentile of actual complaint counts
# within the final test period as the high-volume threshold.

high_volume_threshold = df["actual"].quantile(0.75)

print(
    f"High-volume threshold (75th percentile): "
    f"{high_volume_threshold:.2f}"
)

df["Volume_Category"] = np.where(
    df["actual"] >= high_volume_threshold,
    "High-volume",
    "Other months"
)

high_volume_records = []

for model in MODEL_COLUMNS:

    for category in [
        "High-volume",
        "Other months"
    ]:

        selected_months = df[
            df["Volume_Category"] == category
        ]

        actual = selected_months["actual"].values

        predicted = selected_months[model].values

        residuals = actual - predicted

        absolute_errors = np.abs(residuals)

        if len(actual) == 0:
            continue

        mae = absolute_errors.mean()

        rmse = np.sqrt(
            np.mean(residuals ** 2)
        )

        wape = (
            absolute_errors.sum()
            / np.abs(actual).sum()
        ) * 100

        high_volume_records.append({

            "Model": model,

            "Volume_Category": category,

            "Number_of_Months": len(actual),

            "MAE": mae,

            "RMSE": rmse,

            "WAPE_percent": wape

        })


high_volume_summary = pd.DataFrame(
    high_volume_records
)


# ================================================================
# 9. SAVE ERROR ANALYSIS TABLES
# ================================================================

print("\nSaving error analysis tables...")

overall_summary.to_csv(
    OUTPUT_DIR / "final_error_summary.csv",
    index=False
)

monthly_errors.to_csv(
    OUTPUT_DIR / "monthly_forecast_errors.csv",
    index=False
)

largest_errors.to_csv(
    OUTPUT_DIR / "largest_forecast_errors.csv",
    index=False
)

direction_summary.to_csv(
    OUTPUT_DIR / "error_direction_summary.csv",
    index=False
)

high_volume_summary.to_csv(
    OUTPUT_DIR / "high_volume_error_summary.csv",
    index=False
)


# ================================================================
# 10. ACTUAL VS PREDICTED PLOTS
# ================================================================

print("\nGenerating actual vs predicted plots...")

for model in MODEL_COLUMNS:

    plt.figure(figsize=(12, 6))

    plt.plot(
        df["month"],
        df["actual"],
        marker="o",
        label="Actual"
    )

    plt.plot(
        df["month"],
        df[model],
        marker="o",
        linestyle="--",
        label="Predicted"
    )

    plt.title(
        f"Actual vs Predicted Complaint Volume: {model}"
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

    plt.savefig(
        FIGURE_DIR / f"{model.lower()}_actual_vs_predicted.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ================================================================
# 11. RESIDUALS OVER TIME
# ================================================================

print("\nGenerating residual-over-time plots...")

for model in MODEL_COLUMNS:

    model_errors = monthly_errors[
        monthly_errors["Model"] == model
    ]

    plt.figure(figsize=(12, 6))

    plt.plot(
        model_errors["month"],
        model_errors["Residual"],
        marker="o",
        label="Residual"
    )

    plt.axhline(
        y=0,
        linestyle="--",
        label="Zero error"
    )

    plt.title(
        f"Forecast Residuals Over Time: {model}"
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

    plt.savefig(
        FIGURE_DIR / f"{model.lower()}_residuals_over_time.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ================================================================
# 12. RESIDUAL DISTRIBUTION
# ================================================================

print("\nGenerating residual distribution plot...")

plt.figure(figsize=(12, 7))

for model in MODEL_COLUMNS:

    model_errors = monthly_errors[
        monthly_errors["Model"] == model
    ]

    plt.hist(
        model_errors["Residual"],
        bins=8,
        alpha=0.4,
        label=model
    )

plt.axvline(
    x=0,
    linestyle="--",
    label="Zero residual"
)

plt.title(
    "Distribution of Forecast Residuals"
)

plt.xlabel("Residual (Actual - Predicted)")

plt.ylabel("Frequency")

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "residual_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ================================================================
# 13. ABSOLUTE ERROR DISTRIBUTION
# ================================================================

print("\nGenerating absolute error distribution plot...")

plt.figure(figsize=(12, 7))

for model in MODEL_COLUMNS:

    model_errors = monthly_errors[
        monthly_errors["Model"] == model
    ]

    plt.hist(
        model_errors["Absolute_Error"],
        bins=8,
        alpha=0.4,
        label=model
    )

plt.title(
    "Distribution of Absolute Forecast Errors"
)

plt.xlabel("Absolute Error")

plt.ylabel("Frequency")

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "absolute_error_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ================================================================
# 14. DISPLAY OVERALL ERROR SUMMARY
# ================================================================

print("\n" + "=" * 80)

print("FINAL TEST OVERALL ERROR SUMMARY")

print("=" * 80)

print(
    overall_summary.to_string(
        index=False,
        formatters={
            "MAE": "{:.3f}".format,
            "RMSE": "{:.3f}".format,
            "WAPE_percent": "{:.3f}%".format,
            "MAPE_percent": "{:.3f}%".format,
            "Mean_Residual": "{:.3f}".format,
            "Mean_Absolute_Error": "{:.3f}".format,
            "Maximum_Absolute_Error": "{:.3f}".format
        }
    )
)


# ================================================================
# 15. DISPLAY LARGEST FORECAST ERRORS
# ================================================================

print("\n" + "=" * 80)

print("15 LARGEST FORECAST ERRORS")

print("=" * 80)

print(
    largest_errors[
        [
            "Error_Rank",
            "month",
            "Model",
            "Actual",
            "Predicted",
            "Residual",
            "Absolute_Error",
            "Error_Direction"
        ]
    ].round(2).to_string(index=False)
)


# ================================================================
# 16. DISPLAY ERROR DIRECTION SUMMARY
# ================================================================

print("\n" + "=" * 80)

print("ERROR DIRECTION SUMMARY")

print("=" * 80)

print(
    direction_summary.round(2).to_string(index=False)
)


# ================================================================
# 17. DISPLAY HIGH-VOLUME ERROR SUMMARY
# ================================================================

print("\n" + "=" * 80)

print("HIGH-VOLUME MONTH ERROR SUMMARY")

print("=" * 80)

print(
    high_volume_summary.round(3).to_string(index=False)
)


# ================================================================
# 18. JULY 2023 ERROR INVESTIGATION
# ================================================================

print("\n" + "=" * 80)

print("JULY 2023 FORECAST ERRORS")

print("=" * 80)

july_errors = monthly_errors[
    monthly_errors["month"] == pd.Timestamp("2023-07-01")
]

print(
    july_errors[
        [
            "Model",
            "Actual",
            "Predicted",
            "Residual",
            "Absolute_Error",
            "Error_Direction"
        ]
    ].round(2).to_string(index=False)
)


# ================================================================
# 19. FINAL OUTPUT SUMMARY
# ================================================================

print("\n" + "=" * 80)

print("FINAL TEST ERROR ANALYSIS COMPLETED")

print("=" * 80)

print("\nSaved tables:")

print(OUTPUT_DIR / "final_error_summary.csv")

print(OUTPUT_DIR / "monthly_forecast_errors.csv")

print(OUTPUT_DIR / "largest_forecast_errors.csv")

print(OUTPUT_DIR / "error_direction_summary.csv")

print(OUTPUT_DIR / "high_volume_error_summary.csv")

print("\nSaved figures:")

print(FIGURE_DIR)

print("\nModels analysed:", len(MODEL_COLUMNS))

print("Test observations:", len(df))

print("Monthly error records:", len(monthly_errors))

print("\nFinal test error analysis completed successfully.")