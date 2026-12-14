import pandas as pd
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Consumer_Complaints.xlsx"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "business_intelligence"
    / "exports"
)

OUTPUT_FILE = OUTPUT_DIR / "consumer_complaints.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("CONSUMER COMPLAINT DATA PREPARATION")
print("=" * 70)

print("\nLoading original Excel dataset...")

df = pd.read_excel(INPUT_FILE)

print(f"Original dimensions: {df.shape}")


# ============================================================
# STANDARDISE COLUMN NAMES
# ============================================================

print("\nStandardising column names...")

df.columns = [
    "complaint_id",
    "submitted_via",
    "date_submitted",
    "date_received",
    "state",
    "product",
    "sub_product",
    "issue",
    "sub_issue",
    "company_public_response",
    "company_response_to_consumer",
    "timely_response"
]


# ============================================================
# VALIDATE DATA
# ============================================================

print("\nValidating dataset...")

assert len(df) == 62516, "Unexpected number of records."

assert df["complaint_id"].is_unique, (
    "Duplicate complaint IDs detected."
)

assert df["complaint_id"].notna().all(), (
    "Missing complaint IDs detected."
)

assert df["date_submitted"].notna().all()

assert df["date_received"].notna().all()

print("Validation successful.")


# ============================================================
# EXPORT CSV
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8",
    date_format="%Y-%m-%d"
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("EXPORT SUMMARY")
print("=" * 70)

print(f"Records exported: {len(df):,}")
print(f"Columns exported: {len(df.columns)}")

print(f"\nOutput file:\n{OUTPUT_FILE}")

print("\nMissing values preserved:")
print(df.isnull().sum())

print("\nDataset preparation completed successfully.")