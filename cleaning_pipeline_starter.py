"""Reusable cleaning and feature-engineering pipeline for VirtualWorks Task 2.

Run from any working directory:
    python cleaning_pipeline_starter.py

Outputs:
    used_car_listings_clean.csv
    cleaning_log.xlsx
"""
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "used_car_listings.csv"
OUTPUT_FILE = BASE_DIR / "used_car_listings_clean.csv"
LOG_FILE = BASE_DIR / "cleaning_log.xlsx"
REFERENCE_YEAR = 2025


def log_step(name, before, after, details, log_rows):
    print(f"{name:45s} rows before: {before:6d}  after: {after:6d}")
    log_rows.append({
        "Step": len(log_rows) + 1,
        "What you did": name + ": " + details,
        "Rows before": before,
        "Rows after": after,
        "Why": details,
    })


def clean_listings(df: pd.DataFrame, log_rows=None) -> pd.DataFrame:
    """Clean the raw listings. Keeps electric-vehicle engine/mileage as missing."""
    if log_rows is None:
        log_rows = []
    df = df.copy()
    required = {
        "listing_id", "make", "body_type", "fuel", "transmission", "year",
        "km_driven", "owners", "city", "seller_type", "engine_cc",
        "mileage_kmpl", "price_lakh",
    }
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    n = len(df)
    df = df.drop_duplicates()
    log_step("1. Exact duplicates", n, len(df),
             "Removed fully identical rows; retained the first copy.", log_rows)

    n = len(df)
    # The task defines a re-post as equal on every field other than listing_id.
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "listing_id"])
    log_step("2. Re-posted listings", n, len(df),
             "Removed repeated cars whose fields match after excluding listing_id.", log_rows)

    n = len(df)
    for col in ["make", "body_type", "fuel", "transmission", "owners", "city", "seller_type"]:
        df[col] = df[col].astype("string").str.strip()
    df["fuel"] = df["fuel"].str.casefold().map({
        "petrol": "Petrol", "diesel": "Diesel", "cng": "CNG", "electric": "Electric"
    }).fillna(df["fuel"])
    df["transmission"] = df["transmission"].str.casefold().map({
        "m": "Manual", "manual": "Manual", "a": "Automatic", "automatic": "Automatic"
    }).fillna(df["transmission"])
    df["city"] = df["city"].str.casefold().str.strip().map({
        "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
        "new delhi": "Delhi", "delhi": "Delhi",
        "ahmedabad": "Ahmedabad", "chandigarh": "Chandigarh",
        "chennai": "Chennai", "hyderabad": "Hyderabad",
        "jaipur": "Jaipur", "kochi": "Kochi", "kolkata": "Kolkata",
        "lucknow": "Lucknow", "mumbai": "Mumbai", "pune": "Pune",
    }).fillna(df["city"].str.title())
    log_step("3. Standardise labels", n, len(df),
             "Trimmed whitespace; standardised fuel/transmission case and M/A labels; merged Bangalore/Bengaluru and New Delhi/Delhi.", log_rows)

    n = len(df)
    for col in ["year", "km_driven", "engine_cc", "mileage_kmpl", "price_lakh"]:
        df[col] = pd.to_numeric(df[col].replace(r"^\s*$", pd.NA, regex=True), errors="coerce")
    df["owners"] = df["owners"].replace({"": pd.NA, "nan": pd.NA, "<NA>": pd.NA})
    log_step("4. Convert data types", n, len(df),
             "Converted numeric columns to numeric dtype and blank strings to missing values.", log_rows)

    n = len(df)
    # Three obvious price-entry errors are 100x larger than the normal range.
    price_fixes = {980.0: 9.80, 1450.0: 14.50, 1200.0: 12.00}
    df["price_lakh"] = df["price_lakh"].replace(price_fixes)
    # A zero asking price is not a usable market price; treat it as missing for imputation.
    df.loc[df["price_lakh"] <= 0, "price_lakh"] = np.nan
    # More than 500,000 km is treated as an implausible odometer entry for this dataset.
    df = df.loc[df["km_driven"].between(0, 500_000, inclusive="both")].copy()
    # Valid years are constrained to the observed/modelled range in the supplied data dictionary.
    df = df.loc[df["year"].between(2010, REFERENCE_YEAR, inclusive="both")].copy()
    log_step("5. Correct/drop impossible values", n, len(df),
             "Corrected three obvious 100x price typos (980/1450/1200 to 9.80/14.50/12.00 lakh), treated zero prices as missing, and removed odometer values above 500,000 km and years outside 2010–2025 rather than capping them.", log_rows)

    n = len(df)
    # Missing values are imputed within sensible groups where possible.
    non_electric = df["fuel"].ne("Electric")
    mileage_medians = df.loc[non_electric].groupby(["fuel", "body_type"])["mileage_kmpl"].transform("median")
    missing_non_ev = non_electric & df["mileage_kmpl"].isna()
    df.loc[missing_non_ev, "mileage_kmpl"] = mileage_medians.reindex(df.index)[missing_non_ev]
    # fallback if a group has no observed mileage
    df.loc[missing_non_ev & df["mileage_kmpl"].isna(), "mileage_kmpl"] = df.loc[non_electric, "mileage_kmpl"].median()
    # EV engine/mileage are structurally not applicable, so leave them NaN.
    engine_medians = df.loc[non_electric].groupby("make")["engine_cc"].transform("median")
    missing_engine = non_electric & df["engine_cc"].isna()
    df.loc[missing_engine, "engine_cc"] = engine_medians.reindex(df.index)[missing_engine]
    df.loc[missing_engine & df["engine_cc"].isna(), "engine_cc"] = df.loc[non_electric, "engine_cc"].median()
    if df["owners"].notna().any():
        df["owners"] = df["owners"].fillna(df["owners"].mode().iloc[0])
    price_by_make = df.groupby("make")["price_lakh"].transform("median")
    df["price_lakh"] = df["price_lakh"].fillna(price_by_make).fillna(df["price_lakh"].median())
    log_step("6. Handle missing values", n, len(df),
             "Imputed non-EV mileage by fuel/body type and engine size by make (then global median fallback); filled missing owners with mode and missing/zero prices with make median. Kept EV engine_cc and mileage_kmpl missing because they are not applicable.", log_rows)

    # Ensure stable numeric dtypes after imputation.
    df["year"] = df["year"].astype("int64")
    df["km_driven"] = df["km_driven"].astype("int64")
    df["engine_cc"] = pd.to_numeric(df["engine_cc"], errors="coerce")
    df["mileage_kmpl"] = pd.to_numeric(df["mileage_kmpl"], errors="coerce")
    df["price_lakh"] = pd.to_numeric(df["price_lakh"], errors="coerce")
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame, log_rows=None) -> pd.DataFrame:
    """Create five model-friendly features before one-hot encoding."""
    df = df.copy()
    df["car_age"] = (REFERENCE_YEAR - df["year"]).clip(lower=0)
    df["km_per_year"] = df["km_driven"] / df["car_age"].replace(0, 1)
    df["is_first_owner"] = (df["owners"] == "1st").astype("int8")
    df["is_automatic"] = (df["transmission"] == "Automatic").astype("int8")
    df["is_electric"] = (df["fuel"] == "Electric").astype("int8")
    return df


def encode_categories(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical predictors; retain listing_id as an identifier."""
    categorical = ["make", "body_type", "fuel", "transmission", "owners", "city", "seller_type"]
    return pd.get_dummies(df, columns=categorical, prefix=categorical, dtype="int8")


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_FILE}")
    raw = pd.read_csv(INPUT_FILE)
    log_rows = []
    cleaned = clean_listings(raw, log_rows)
    before = len(cleaned)
    featured = add_features(cleaned)
    log_step("7. Create engineered features", before, len(featured),
             "Added car_age, km_per_year, is_first_owner, is_automatic and is_electric.", log_rows)
    before = len(featured)
    encoded = encode_categories(featured)
    log_step("8. One-hot encode categories", before, len(encoded),
             "One-hot encoded make, body_type, fuel, transmission, owners, city and seller_type; listing_id remains an identifier.", log_rows)

    encoded.to_csv(OUTPUT_FILE, index=False)
    # Write an auditable Excel cleaning log and feature dictionary.
    with pd.ExcelWriter(LOG_FILE, engine="openpyxl") as writer:
        pd.DataFrame(log_rows, columns=["Step", "What you did", "Rows before", "Rows after", "Why"]).to_excel(
            writer, sheet_name="Cleaning log", index=False)
        features = pd.DataFrame([
            ["car_age", f"{REFERENCE_YEAR} - year (minimum 0)", "Approximate vehicle age; age can influence resale value."],
            ["km_per_year", "km_driven / max(car_age, 1)", "Average annual usage intensity; helps compare vehicles of different ages."],
            ["is_first_owner", "1 if owners == '1st', else 0", "Captures whether the listing is from a first-owner vehicle."],
            ["is_automatic", "1 if transmission == 'Automatic', else 0", "Binary indicator for transmission type."],
            ["is_electric", "1 if fuel == 'Electric', else 0", "Identifies electric vehicles; useful because EV mileage/engine fields are not applicable."],
        ], columns=["Feature", "Formula / rule", "Why it may help a model"])
        features.to_excel(writer, sheet_name="New features", index=False)
    print(f"Saved cleaned dataset: {OUTPUT_FILE}")
    print(f"Saved cleaning log: {LOG_FILE}")
    print(f"Final shape: {encoded.shape}")


if __name__ == "__main__":
    main()
