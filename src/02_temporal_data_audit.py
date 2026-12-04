from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"

OUTPUT_DIR = PROJECT_ROOT / "results" / "temporal_audit"

COMPLAINTS_FILE = DATA_DIR / "Consumer_Complaints.xlsx"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading complaints dataset...")

df = pd.read_excel(
    COMPLAINTS_FILE,
    sheet_name="Data"
)

print(f"Dataset loaded: {df.shape}")


# ============================================================
# 3. DATE VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("DATE VALIDATION")
print("=" * 70)

df["Date submitted"] = pd.to_datetime(
    df["Date submitted"],
    errors="coerce"
)

df["Date received"] = pd.to_datetime(
    df["Date received"],
    errors="coerce"
)

print("\nMissing submission dates:",
      df["Date submitted"].isna().sum())

print("Missing received dates:",
      df["Date received"].isna().sum())


# ============================================================
# 4. COMPLAINT FORWARDING INTERVAL
# ============================================================

print("\n" + "=" * 70)
print("COMPLAINT FORWARDING INTERVAL")
print("=" * 70)

df["Forwarding interval days"] = (
    df["Date received"] - df["Date submitted"]
).dt.total_seconds() / 86400

negative_intervals = (
    df["Forwarding interval days"] < 0
).sum()

zero_intervals = (
    df["Forwarding interval days"] == 0
).sum()

positive_intervals = (
    df["Forwarding interval days"] > 0
).sum()

print(f"\nNegative intervals: {negative_intervals:,}")
print(f"Zero-day intervals: {zero_intervals:,}")
print(f"Positive intervals: {positive_intervals:,}")

print("\nForwarding interval descriptive statistics:")

print(
    df["Forwarding interval days"]
    .describe()
    .to_string()
)

print("\nForwarding interval percentiles:")

print(
    df["Forwarding interval days"]
    .quantile([0.50, 0.75, 0.90, 0.95, 0.99])
    .to_string()
)

if negative_intervals > 0:

    print("\nWARNING: Negative forwarding intervals detected.")

    print(
        df.loc[
            df["Forwarding interval days"] < 0,
            [
                "Complaint ID",
                "Date submitted",
                "Date received",
                "Forwarding interval days"
            ]
        ].head(10).to_string(index=False)
    )


# ============================================================
# 5. CREATE MONTHLY COMPLAINT COUNTS
# ============================================================

print("\n" + "=" * 70)
print("MONTHLY COMPLAINT VOLUMES")
print("=" * 70)

df["Submission month"] = (
    df["Date submitted"].dt.to_period("M")
)

monthly_counts = (
    df.groupby("Submission month")
    .size()
    .rename("Complaint count")
    .reset_index()
)

print("\nFirst 10 reporting months:")

print(monthly_counts.head(10).to_string(index=False))

print("\nLast 10 reporting months:")

print(monthly_counts.tail(10).to_string(index=False))

print(f"\nObserved reporting months: {len(monthly_counts)}")

print(
    f"Average monthly complaints: "
    f"{monthly_counts['Complaint count'].mean():,.2f}"
)

print(
    f"Median monthly complaints: "
    f"{monthly_counts['Complaint count'].median():,.2f}"
)


# ============================================================
# 6. CALENDAR MONTH COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("CALENDAR MONTH COVERAGE")
print("=" * 70)

expected_months = pd.period_range(
    start=df["Date submitted"].min().to_period("M"),
    end=df["Date submitted"].max().to_period("M"),
    freq="M"
)

observed_months = monthly_counts["Submission month"]

missing_months = expected_months.difference(
    observed_months
)

print(f"Expected calendar months: {len(expected_months)}")

print(f"Observed calendar months: {len(observed_months)}")

print(f"Missing calendar months: {len(missing_months)}")

if len(missing_months) > 0:

    print("\nMissing months:")

    for month in missing_months:
        print(month)

else:

    print("\nAll calendar months contain at least one complaint.")


# ============================================================
# 7. CREATE COMPLETE MONTHLY CALENDAR
# ============================================================

monthly_series = (
    monthly_counts
    .set_index("Submission month")
    .reindex(expected_months)
)

monthly_series.index.name = "Submission month"

monthly_series["Complaint count"] = (
    monthly_series["Complaint count"]
)

monthly_series["Reporting status"] = (
    monthly_series["Complaint count"]
    .isna()
    .map({
        True: "No observed records",
        False: "Observed records"
    })
)

print("\nMonthly reporting status:")

print(
    monthly_series["Reporting status"]
    .value_counts()
    .to_string()
)


# ============================================================
# 8. FIRST AND LAST REPORTING MONTHS
# ============================================================

print("\n" + "=" * 70)
print("PARTIAL REPORTING MONTH INVESTIGATION")
print("=" * 70)

first_date = df["Date submitted"].min()

last_date = df["Date submitted"].max()

first_month = first_date.to_period("M")

last_month = last_date.to_period("M")

first_month_records = (
    df["Submission month"] == first_month
).sum()

last_month_records = (
    df["Submission month"] == last_month
).sum()

print(f"\nFirst reporting date: {first_date}")

print(f"First reporting month: {first_month}")

print(f"Complaints in first month: {first_month_records:,}")

print(f"\nLast reporting date: {last_date}")

print(f"Last reporting month: {last_month}")

print(f"Complaints in last month: {last_month_records:,}")

print("\nFirst month calendar days:",
      first_month.days_in_month)

print("Last month calendar days:",
      last_month.days_in_month)


# ============================================================
# 9. ANNUAL COMPLAINT DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("ANNUAL COMPLAINT DISTRIBUTION")
print("=" * 70)

df["Submission year"] = df["Date submitted"].dt.year

annual_counts = (
    df.groupby("Submission year")
    .size()
    .rename("Complaint count")
    .reset_index()
)

print(annual_counts.to_string(index=False))


# ============================================================
# 10. MONTHLY VOLATILITY
# ============================================================

print("\n" + "=" * 70)
print("MONTHLY COMPLAINT VOLATILITY")
print("=" * 70)

print("\nMonthly complaint count statistics:")

print(
    monthly_counts["Complaint count"]
    .describe()
    .to_string()
)

print(
    "\nMonthly standard deviation:",
    f"{monthly_counts['Complaint count'].std():,.2f}"
)

print(
    "\nMonthly coefficient of variation:",
    f"{monthly_counts['Complaint count'].std() / monthly_counts['Complaint count'].mean():.4f}"
)


# ============================================================
# 11. SAVE AUDIT RESULTS
# ============================================================

monthly_output = monthly_series.reset_index()

monthly_output.to_csv(
    OUTPUT_DIR / "monthly_complaint_counts_audit.csv",
    index=False
)

annual_counts.to_csv(
    OUTPUT_DIR / "annual_complaint_counts.csv",
    index=False
)

print("\n" + "=" * 70)
print("TEMPORAL AUDIT COMPLETED")
print("=" * 70)

print("\nSaved outputs:")

print(
    OUTPUT_DIR / "monthly_complaint_counts_audit.csv"
)

print(
    OUTPUT_DIR / "annual_complaint_counts.csv"
)

print("\nOriginal dataset remains unchanged.")