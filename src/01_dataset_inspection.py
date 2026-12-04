from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"

COMPLAINTS_FILE = DATA_DIR / "Consumer_Complaints.xlsx"

DICTIONARY_FILE = DATA_DIR / "ConsumerComplaints_DataDictionary.csv"


# ============================================================
# 2. LOAD DATASETS
# ============================================================

print("\nLoading datasets...")

complaints = pd.read_excel(
    COMPLAINTS_FILE,
    sheet_name="Data"
)

dictionary = pd.read_csv(DICTIONARY_FILE)


print("\nDATASETS SUCCESSFULLY LOADED")

print(f"Complaints dataset: {complaints.shape}")
print(f"Data dictionary: {dictionary.shape}")


# ============================================================
# 3. DATASET STRUCTURE
# ============================================================

print("\n" + "=" * 70)
print("DATASET STRUCTURE")
print("=" * 70)

print("\nColumn names:")

for column in complaints.columns:
    print(f"- {column}")


print("\nData types:")

print(complaints.dtypes)


print("\nFirst five records:")

print(complaints.head())


print("\nDataset information:")

complaints.info()


# ============================================================
# 4. PRIMARY KEY INVESTIGATION
# ============================================================

print("\n" + "=" * 70)
print("COMPLAINT ID UNIQUENESS")
print("=" * 70)

total_records = len(complaints)

unique_ids = complaints["Complaint ID"].nunique()

missing_ids = complaints["Complaint ID"].isna().sum()

duplicate_ids = complaints["Complaint ID"].duplicated().sum()

print(f"Total records: {total_records:,}")
print(f"Unique Complaint IDs: {unique_ids:,}")
print(f"Missing Complaint IDs: {missing_ids:,}")
print(f"Duplicate Complaint IDs: {duplicate_ids:,}")

print(
    "\nComplaint ID uniqueness:",
    "PASS" if unique_ids == total_records else "INVESTIGATION REQUIRED"
)


# ============================================================
# 5. DUPLICATE RECORD INVESTIGATION
# ============================================================

print("\n" + "=" * 70)
print("DUPLICATE RECORD INVESTIGATION")
print("=" * 70)

exact_duplicates = complaints.duplicated().sum()

print(f"Exact duplicate rows: {exact_duplicates:,}")

print("\nRecords with duplicate Complaint IDs:")

duplicate_id_records = complaints[
    complaints["Complaint ID"].duplicated(keep=False)
].sort_values("Complaint ID")

print(f"Number of affected records: {len(duplicate_id_records):,}")

if not duplicate_id_records.empty:
    print(duplicate_id_records.head(10))


# ============================================================
# 6. MISSING VALUE INVESTIGATION
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUE ANALYSIS")
print("=" * 70)

missing_summary = pd.DataFrame({
    "Missing_Count": complaints.isna().sum(),
    "Missing_Percentage": (
        complaints.isna().mean() * 100
    )
})

missing_summary = missing_summary.sort_values(
    "Missing_Count",
    ascending=False
)

print(missing_summary.to_string())


# ============================================================
# 7. DATE COLUMN INVESTIGATION
# ============================================================

print("\n" + "=" * 70)
print("DATE COLUMN INVESTIGATION")
print("=" * 70)

date_columns = [
    "Date submitted",
    "Date received"
]

for column in date_columns:

    print(f"\n{column}")

    parsed_dates = pd.to_datetime(
        complaints[column],
        errors="coerce"
    )

    invalid_dates = parsed_dates.isna().sum()

    print(f"Missing or invalid dates: {invalid_dates:,}")

    print(f"Earliest date: {parsed_dates.min()}")

    print(f"Latest date: {parsed_dates.max()}")


# ============================================================
# 8. CATEGORICAL VALUE INVESTIGATION
# ============================================================

print("\n" + "=" * 70)
print("CATEGORICAL VALUE INVESTIGATION")
print("=" * 70)

categorical_columns = complaints.select_dtypes(
    include=["object", "category"]
).columns

for column in categorical_columns:

    print(f"\n{column}")

    print(f"Unique values: {complaints[column].nunique(dropna=True):,}")

    print("\nMost frequent values:")

    print(
        complaints[column]
        .value_counts(dropna=False)
        .head(10)
        .to_string()
    )


# ============================================================
# 9. DATA DICTIONARY INSPECTION
# ============================================================

print("\n" + "=" * 70)
print("DATA DICTIONARY")
print("=" * 70)

print(f"Dictionary columns: {dictionary.columns.tolist()}")

print("\nDictionary contents:")

print(dictionary.to_string(index=False))


# ============================================================
# 10. INITIAL AUDIT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("INITIAL DATA INSPECTION COMPLETED")
print("=" * 70)

print(f"Total complaint records: {total_records:,}")

print(f"Total columns: {complaints.shape[1]}")

print(f"Unique Complaint IDs: {unique_ids:,}")

print(f"Exact duplicate rows: {exact_duplicates:,}")

print(f"Columns containing missing values: "
      f"{complaints.isna().any().sum()}")

print("\nNo original dataset files have been modified.")

print("\nDataset inspection completed successfully.")