# ================================================================
# SCRIPT 04: JULY 2023 COMPLAINT SPIKE INVESTIGATION
# ================================================================
#
# Purpose:
# Investigate the unusually high complaint volume recorded in
# July 2023 by examining daily complaint submission patterns.
#
# Dataset:
# data/raw/Consumer_Complaints.xlsx
#
# Outputs:
# results/july_2023_investigation/
#
# ================================================================


from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ================================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Consumer_Complaints.xlsx"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "july_2023_investigation"
)

FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ================================================================
# 2. LOAD DATA
# ================================================================

print("Loading complaints dataset...")

df = pd.read_excel(DATA_PATH, sheet_name="Data")

df["Date submitted"] = pd.to_datetime(
    df["Date submitted"],
    errors="coerce"
)

print(f"Dataset loaded: {df.shape}")


# ================================================================
# 3. SELECT JUNE, JULY AND AUGUST 2023
# ================================================================

print("\nSelecting June, July and August 2023...")

start_date = "2023-06-01"
end_date = "2023-08-28"

period_df = df.loc[
    (df["Date submitted"] >= start_date)
    & (df["Date submitted"] <= end_date)
].copy()

print(f"Selected records: {len(period_df):,}")


# ================================================================
# 4. CONSTRUCT DAILY COMPLAINT COUNTS
# ================================================================

print("\nConstructing daily complaint counts...")

daily_counts = (
    period_df
    .set_index("Date submitted")
    .resample("D")
    .size()
    .rename("Complaint count")
    .to_frame()
)

# Calculate a 7-day rolling average.
daily_counts["7-day rolling average"] = (
    daily_counts["Complaint count"]
    .rolling(window=7)
    .mean()
)

# Add month information.
daily_counts["Month"] = (
    daily_counts.index.to_period("M").astype(str)
)

# Add day of week.
daily_counts["Day of week"] = (
    daily_counts.index.day_name()
)

daily_counts.index.name = "Date"


# ================================================================
# 5. DAILY COMPLAINT VOLUME SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("DAILY COMPLAINT VOLUME SUMMARY")
print("=" * 70)

monthly_daily_summary = (
    daily_counts
    .groupby("Month")["Complaint count"]
    .agg(
        Number_of_days="count",
        Mean_daily_complaints="mean",
        Median_daily_complaints="median",
        Standard_deviation="std",
        Minimum="min",
        Maximum="max",
        Total_complaints="sum"
    )
)

print(monthly_daily_summary.round(2).to_string())


# ================================================================
# 6. IDENTIFY THE HIGHEST-VOLUME DAYS
# ================================================================

print("\n" + "=" * 70)
print("TOP 15 DAYS BY COMPLAINT VOLUME")
print("=" * 70)

top_days = (
    daily_counts
    .sort_values(
        by="Complaint count",
        ascending=False
    )
    .head(15)
)

print(top_days.to_string())


# ================================================================
# 7. INVESTIGATE DAILY PATTERNS WITHIN JULY
# ================================================================

print("\n" + "=" * 70)
print("JULY 2023 DAILY COMPLAINT DISTRIBUTION")
print("=" * 70)

july_daily = daily_counts.loc[
    daily_counts["Month"] == "2023-07"
].copy()

print("\nFirst 10 days of July:")
print(july_daily.head(10).to_string())

print("\nLast 10 days of July:")
print(july_daily.tail(10).to_string())


# Calculate the contribution of the five highest-volume days.
july_total = july_daily["Complaint count"].sum()

top_five_july = (
    july_daily["Complaint count"]
    .nlargest(5)
    .sum()
)

top_five_percentage = (
    top_five_july / july_total
) * 100

print("\nFive highest-volume July days:")
print(f"Combined complaints: {top_five_july:,}")
print(f"Percentage of July complaints: {top_five_percentage:.2f}%")


# ================================================================
# 8. COMPARE DAILY COMPLAINTS BY DAY OF THE WEEK
# ================================================================

print("\n" + "=" * 70)
print("DAILY COMPLAINT VOLUME BY DAY OF THE WEEK")
print("=" * 70)

weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

weekday_summary = (
    daily_counts
    .groupby(
        ["Month", "Day of week"]
    )["Complaint count"]
    .agg(["mean", "median", "max"])
)

print(weekday_summary.round(2).to_string())


# ================================================================
# 9. CREATE DAILY COMPLAINT VOLUME PLOT
# ================================================================

print("\nCreating daily complaint volume plot...")

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(
    daily_counts.index,
    daily_counts["Complaint count"],
    marker="o",
    markersize=3,
    linewidth=1,
    label="Daily complaints"
)

ax.plot(
    daily_counts.index,
    daily_counts["7-day rolling average"],
    linewidth=2,
    label="7-day rolling average"
)

ax.axvline(
    pd.Timestamp("2023-07-01"),
    linestyle="--",
    alpha=0.6
)

ax.axvline(
    pd.Timestamp("2023-08-01"),
    linestyle="--",
    alpha=0.6
)

ax.set_title(
    "Daily Consumer Complaint Volume: June–August 2023"
)

ax.set_xlabel("Date")
ax.set_ylabel("Number of complaints")

ax.legend()
ax.grid(alpha=0.3)

fig.autofmt_xdate()
plt.tight_layout()

fig.savefig(
    FIGURE_DIR / "daily_complaint_volume.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ================================================================
# 10. CREATE JULY DAILY DISTRIBUTION PLOT
# ================================================================

print("Creating July daily distribution plot...")

fig, ax = plt.subplots(figsize=(14, 5))

ax.bar(
    july_daily.index,
    july_daily["Complaint count"]
)

ax.set_title(
    "Daily Consumer Complaint Volume: July 2023"
)

ax.set_xlabel("Date")
ax.set_ylabel("Number of complaints")

ax.grid(axis="y", alpha=0.3)

fig.autofmt_xdate()
plt.tight_layout()

fig.savefig(
    FIGURE_DIR / "july_2023_daily_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ================================================================
# 11. SAVE RESULTS
# ================================================================

print("\nSaving investigation results...")

daily_counts.to_csv(
    OUTPUT_DIR / "daily_complaint_counts.csv"
)

monthly_daily_summary.to_csv(
    OUTPUT_DIR / "monthly_daily_summary.csv"
)

top_days.to_csv(
    OUTPUT_DIR / "top_complaint_days.csv"
)

weekday_summary.to_csv(
    OUTPUT_DIR / "weekday_complaint_summary.csv"
)


# ================================================================
# 12. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("JULY 2023 INVESTIGATION COMPLETED")
print("=" * 70)

print(f"\nJune complaints: {monthly_daily_summary.loc['2023-06', 'Total_complaints']:,.0f}")
print(f"July complaints: {monthly_daily_summary.loc['2023-07', 'Total_complaints']:,.0f}")
print(f"August complaints: {monthly_daily_summary.loc['2023-08', 'Total_complaints']:,.0f}")

print(f"\nJuly's five highest-volume days accounted for "
      f"{top_five_percentage:.2f}% of its complaints.")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nInvestigation completed successfully.")