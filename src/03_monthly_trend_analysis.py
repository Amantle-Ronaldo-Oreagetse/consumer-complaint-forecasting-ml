from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"

RESULTS_DIR = PROJECT_ROOT / "results"

FIGURES_DIR = RESULTS_DIR / "figures"

COMPLAINTS_FILE = DATA_DIR / "Consumer_Complaints.xlsx"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading complaints dataset...")

df = pd.read_excel(
    COMPLAINTS_FILE,
    sheet_name="Data"
)

df["Date submitted"] = pd.to_datetime(
    df["Date submitted"]
)

print(f"Dataset loaded: {df.shape}")


# ============================================================
# 3. CONSTRUCT MONTHLY TIME SERIES
# ============================================================

print("\nConstructing monthly complaint time series...")

df["Submission month"] = (
    df["Date submitted"].dt.to_period("M")
)

monthly = (
    df.groupby("Submission month")
    .size()
    .rename("Complaint count")
    .reset_index()
)

monthly["Month"] = monthly["Submission month"].dt.to_timestamp()

monthly["Year"] = monthly["Month"].dt.year

monthly["Month number"] = monthly["Month"].dt.month

monthly = monthly.sort_values("Month").reset_index(drop=True)


# ============================================================
# 4. LONG-TERM TREND ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("LONG-TERM TREND ANALYSIS")
print("=" * 70)

monthly["3-month rolling average"] = (
    monthly["Complaint count"]
    .rolling(window=3)
    .mean()
)

monthly["6-month rolling average"] = (
    monthly["Complaint count"]
    .rolling(window=6)
    .mean()
)

monthly["12-month rolling average"] = (
    monthly["Complaint count"]
    .rolling(window=12)
    .mean()
)

print("\nFirst 15 monthly observations:")

print(
    monthly[
        [
            "Month",
            "Complaint count",
            "3-month rolling average",
            "6-month rolling average",
            "12-month rolling average"
        ]
    ].head(15).to_string(index=False)
)

print("\nLatest 15 monthly observations:")

print(
    monthly[
        [
            "Month",
            "Complaint count",
            "3-month rolling average",
            "6-month rolling average",
            "12-month rolling average"
        ]
    ].tail(15).to_string(index=False)
)


# ============================================================
# 5. MONTH-OF-YEAR ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("MONTH-OF-YEAR COMPLAINT DISTRIBUTION")
print("=" * 70)

seasonal_summary = (
    monthly.groupby("Month number")["Complaint count"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(2)
)

print(seasonal_summary.to_string())


# ============================================================
# 6. INVESTIGATE JULY 2023
# ============================================================

print("\n" + "=" * 70)
print("JULY 2023 INVESTIGATION")
print("=" * 70)

july_2023 = monthly[
    (monthly["Year"] == 2023) &
    (monthly["Month number"] == 7)
]

if not july_2023.empty:

    july_value = july_2023["Complaint count"].iloc[0]

    previous_month = monthly[
        monthly["Month"] == pd.Timestamp("2023-06-01")
    ]

    next_month = monthly[
        monthly["Month"] == pd.Timestamp("2023-08-01")
    ]

    historical_julys = monthly[
        (monthly["Month number"] == 7) &
        (monthly["Year"] < 2023)
    ]

    print(f"July 2023 complaints: {july_value:,}")

    if not previous_month.empty:

        previous_value = previous_month["Complaint count"].iloc[0]

        print(f"June 2023 complaints: {previous_value:,}")

        print(
            f"Change from June: "
            f"{((july_value / previous_value) - 1) * 100:.2f}%"
        )

    if not next_month.empty:

        next_value = next_month["Complaint count"].iloc[0]

        print(f"August 2023 complaints: {next_value:,}")

        print(
            f"Change from July: "
            f"{((next_value / july_value) - 1) * 100:.2f}%"
        )

    print("\nHistorical July observations:")

    print(
        monthly.loc[
            (monthly["Month number"] == 7),
            ["Year", "Complaint count"]
        ].to_string(index=False)
    )

    if not historical_julys.empty:

        historical_average = (
            historical_julys["Complaint count"].mean()
        )

        print(
            f"\nHistorical July average: "
            f"{historical_average:,.2f}"
        )

        print(
            f"July 2023 relative to historical July average: "
            f"{((july_value / historical_average) - 1) * 100:.2f}%"
        )


# ============================================================
# 7. MONTH-TO-MONTH CHANGES
# ============================================================

print("\n" + "=" * 70)
print("MONTH-TO-MONTH CHANGES")
print("=" * 70)

monthly["Previous month complaints"] = (
    monthly["Complaint count"].shift(1)
)

monthly["Monthly change"] = (
    monthly["Complaint count"] -
    monthly["Previous month complaints"]
)

monthly["Monthly percentage change"] = (
    monthly["Complaint count"].pct_change() * 100
)

print("\nLargest monthly increases:")

print(
    monthly.nlargest(10, "Monthly change")[
        ["Month", "Complaint count", "Monthly change",
         "Monthly percentage change"]
    ].to_string(index=False)
)

print("\nLargest monthly decreases:")

print(
    monthly.nsmallest(10, "Monthly change")[
        ["Month", "Complaint count", "Monthly change",
         "Monthly percentage change"]
    ].to_string(index=False)
)


# ============================================================
# 8. VISUALISATION: MONTHLY COMPLAINT TREND
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    monthly["Month"],
    monthly["Complaint count"],
    marker="o",
    markersize=3,
    label="Monthly complaints"
)

plt.plot(
    monthly["Month"],
    monthly["12-month rolling average"],
    linewidth=2,
    label="12-month rolling average"
)

plt.title("Monthly Consumer Complaint Volume (2017–2023)")

plt.xlabel("Submission month")

plt.ylabel("Number of complaints")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "monthly_complaint_trend.png",
    dpi=300
)

plt.close()


# ============================================================
# 9. VISUALISATION: MONTH-OF-YEAR DISTRIBUTION
# ============================================================

plt.figure(figsize=(11, 6))

plt.boxplot(
    [
        monthly.loc[
            monthly["Month number"] == month,
            "Complaint count"
        ].values
        for month in range(1, 13)
    ],
    tick_labels=[
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]
)

plt.title("Monthly Complaint Distribution by Calendar Month")

plt.xlabel("Calendar month")

plt.ylabel("Number of complaints")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "monthly_seasonality_boxplot.png",
    dpi=300
)

plt.close()


# ============================================================
# 10. VISUALISATION: ANNUAL COMPLAINT VOLUME
# ============================================================

annual = (
    monthly.groupby("Year")["Complaint count"]
    .sum()
)

plt.figure(figsize=(11, 6))

plt.bar(
    annual.index.astype(str),
    annual.values
)

plt.title("Annual Consumer Complaint Volume")

plt.xlabel("Year")

plt.ylabel("Number of complaints")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "annual_complaint_volume.png",
    dpi=300
)

plt.close()


# ============================================================
# 11. SAVE ANALYSIS RESULTS
# ============================================================

monthly.to_csv(
    RESULTS_DIR / "monthly_trend_analysis.csv",
    index=False
)

seasonal_summary.to_csv(
    RESULTS_DIR / "monthly_seasonality_summary.csv"
)


# ============================================================
# 12. COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MONTHLY TREND ANALYSIS COMPLETED")
print("=" * 70)

print("\nSaved files:")

print(RESULTS_DIR / "monthly_trend_analysis.csv")

print(RESULTS_DIR / "monthly_seasonality_summary.csv")

print(FIGURES_DIR / "monthly_complaint_trend.png")

print(FIGURES_DIR / "monthly_seasonality_boxplot.png")

print(FIGURES_DIR / "annual_complaint_volume.png")

print("\nOriginal dataset remains unchanged.")