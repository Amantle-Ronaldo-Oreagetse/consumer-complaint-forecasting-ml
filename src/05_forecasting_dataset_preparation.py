# ================================================================
# SCRIPT 05: FORECASTING DATASET PREPARATION
# ================================================================

from pathlib import Path

import pandas as pd


# ================================================================
# 1. PROJECT PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Consumer_Complaints.xlsx"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "forecasting_preparation"
)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ================================================================
# 2. LOAD DATA
# ================================================================

print("Loading complaints dataset...")

df = pd.read_excel(
    DATA_PATH,
    sheet_name="Data"
)

df["Date submitted"] = pd.to_datetime(
    df["Date submitted"],
    errors="coerce"
)

print(f"Dataset shape: {df.shape}")


# ================================================================
# 3. VALIDATE SUBMISSION DATES
# ================================================================

print("\nValidating submission dates...")

invalid_dates = df["Date submitted"].isna().sum()

print(f"Invalid or missing submission dates: {invalid_dates}")

if invalid_dates > 0:
    raise ValueError(
        "Invalid submission dates detected. "
        "Resolve these before forecasting preparation."
    )


# ================================================================
# 4. AGGREGATE MONTHLY COMPLAINT COUNTS
# ================================================================

print("\nAggregating monthly complaint counts...")

df["Month"] = (
    df["Date submitted"]
    .dt.to_period("M")
)

monthly = (
    df.groupby("Month")
    .size()
    .rename("complaint_count")
    .to_frame()
)

# Convert monthly periods into timestamps.
monthly.index = monthly.index.to_timestamp()

monthly.index.name = "month"

# Check the complete calendar range.
expected_months = pd.date_range(
    start=monthly.index.min(),
    end=monthly.index.max(),
    freq="MS"
)

missing_months = expected_months.difference(
    monthly.index
)

print(f"Original monthly observations: {len(monthly)}")
print(f"Expected calendar months: {len(expected_months)}")
print(f"Missing calendar months: {len(missing_months)}")

if len(missing_months) > 0:
    print("\nMissing months:")
    print(missing_months)

    raise ValueError(
        "Missing calendar months detected. "
        "Investigate before proceeding."
    )


# ================================================================
# 5. ADD TIME-BASED FEATURES
# ================================================================

print("\nCreating time-based features...")

monthly["year"] = monthly.index.year

monthly["month_number"] = monthly.index.month

monthly["quarter"] = monthly.index.quarter

monthly["days_in_month"] = monthly.index.days_in_month


# ================================================================
# 6. SAVE COMPLETE MONTHLY SERIES
# ================================================================

monthly.reset_index().to_csv(
    PROCESSED_DIR / "monthly_complaints_all.csv",
    index=False
)

print("\nComplete monthly series saved.")


# ================================================================
# 7. IDENTIFY PARTIAL ENDPOINT MONTHS
# ================================================================

print("\nIdentifying partial reporting months...")

first_month = monthly.index.min()
last_month = monthly.index.max()

print(f"First reporting month: {first_month:%Y-%m}")
print(f"Last reporting month: {last_month:%Y-%m}")

# Exclude the first and last reporting months.
modeling = monthly.iloc[1:-1].copy()

print("\nEndpoint treatment:")
print(f"Excluded first month: {first_month:%Y-%m}")
print(f"Excluded last month: {last_month:%Y-%m}")


# ================================================================
# 8. VALIDATE MODELLING DATASET
# ================================================================

print("\nValidating modelling dataset...")

expected_modeling_months = pd.date_range(
    start=modeling.index.min(),
    end=modeling.index.max(),
    freq="MS"
)

if len(modeling) != 74:
    raise ValueError(
        f"Expected 74 complete months, found {len(modeling)}."
    )

if not modeling.index.equals(expected_modeling_months):
    raise ValueError(
        "Modelling dataset contains missing or irregular months."
    )

if modeling["complaint_count"].isna().any():
    raise ValueError(
        "Missing complaint counts detected."
    )

if (modeling["complaint_count"] <= 0).any():
    raise ValueError(
        "Unexpected zero or negative monthly complaint count."
    )


# ================================================================
# 9. SAVE MODELLING DATASET
# ================================================================

modeling.reset_index().to_csv(
    PROCESSED_DIR / "monthly_complaints_modeling.csv",
    index=False
)

print("Modelling dataset saved.")


# ================================================================
# 10. DISPLAY DATASET SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("FORECASTING DATASET PREPARATION SUMMARY")
print("=" * 70)

print(f"\nOriginal observations: {len(monthly)}")

print(f"Excluded partial months: {len(monthly) - len(modeling)}")

print(f"Final modelling observations: {len(modeling)}")

print(
    f"Modelling start: "
    f"{modeling.index.min():%Y-%m}"
)

print(
    f"Modelling end: "
    f"{modeling.index.max():%Y-%m}"
)

print("\nFirst five modelling observations:")

print(
    modeling[["complaint_count"]]
    .head()
    .to_string()
)

print("\nLast five modelling observations:")

print(
    modeling[["complaint_count"]]
    .tail()
    .to_string()
)

print("\nDescriptive statistics:")

print(
    modeling["complaint_count"]
    .describe()
    .round(2)
)

print("\nTime-based feature preview:")

print(modeling.head().to_string())


# ================================================================
# 11. FINAL VALIDATION
# ================================================================

print("\n" + "=" * 70)
print("FORECASTING DATASET VALIDATION")
print("=" * 70)

print("PASS: No invalid submission dates.")

print("PASS: No missing calendar months.")

print("PASS: First and last reporting months excluded.")

print("PASS: 74 complete monthly observations retained.")

print("PASS: No missing complaint counts.")

print("PASS: All complaint counts are positive.")

print("\nPreparation completed successfully.")

print("\nProcessed dataset location:")
print(PROCESSED_DIR)

print("\nResults location:")
print(RESULTS_DIR)