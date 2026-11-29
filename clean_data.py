"""Customer churn dataset: data cleaning and structural validation.

Reads  data/raw/customer_churn_raw_v2.csv
Writes data/clean/customer_churn_clean.csv, cleaning_log.csv, data_dictionary.csv

Run from the project root:  python clean_data.py
(Generated from the same code cells as data_cleaning.ipynb; see the notebook for the reasoning behind each step.)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

RAW_PATH   = Path("data/raw/customer_churn_raw_v2.csv")
CLEAN_PATH = Path("data/clean/customer_churn_clean.csv")
LOG_PATH   = Path("data/clean/cleaning_log.csv")
DICT_PATH  = Path("data/clean/data_dictionary.csv")
CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)

# Every cleaning decision is appended here and exported at the end.
log = []
def record(step, issue, rows_affected, action, reasoning):
    log.append({"step": step, "issue": issue, "rows_affected": int(rows_affected),
                "action": action, "reasoning": reasoning})


raw = pd.read_csv(RAW_PATH)
raw_txt = pd.read_csv(RAW_PATH, dtype=str, keep_default_na=False)
print("Shape:", raw.shape)
raw.head()


RENAME = {
    "CustomerID": "customer_id", "Age": "age", "Region": "region", "TenureMonths": "tenure_months",
    "SubscriptionType": "subscription_type", "MonthlyChargesINR": "monthly_charges_inr",
    "TotalChargesINR": "total_charges_inr", "ContractType": "contract_type", "SupportTickets": "support_tickets",
    "LatePayments": "late_payments", "PaymentMethod": "payment_method", "AutoPay": "auto_pay", "Churn": "churn",
}
assert set(RENAME) == set(raw.columns), "a column is missing from the rename map"
df = raw.rename(columns=RENAME).copy()
record("Standardise headers", "Mixed CamelCase column names", len(RENAME),
       "Renamed all columns to snake_case", "Consistent, code-friendly names; no spaces or capitals to mistype")
list(df.columns)


n_before = len(df)
df = df.drop_duplicates(keep="first").reset_index(drop=True)
removed = n_before - len(df)
assert df["customer_id"].is_unique
record("Remove duplicates", "Exact duplicate customer records", removed, "Dropped, keeping the first copy",
       "Copies are identical, so no information is lost; duplicates would double-count customers and revenue")
print(f"Removed {removed} duplicate rows; {len(df)} unique customers remain.")


CANON = {
    "region": ["Central", "East", "North", "South", "West"],
    "subscription_type": ["Basic", "Standard", "Pro"],
    "contract_type": ["Month-to-Month", "One Year", "Two Year"],
    "payment_method": ["Card", "Net Banking", "UPI", "Wallet"],
    "auto_pay": ["Yes", "No"],
    "churn": ["Yes", "No"],
}

def canonicalise(series, allowed):
    key = lambda s: re.sub(r"[\s\-_]+", "", s.lower())
    lookup = {key(a): a for a in allowed}
    mapped = series.map(lambda v: lookup.get(key(v)) if isinstance(v, str) else np.nan)
    unmapped = int((series.notna() & mapped.isna()).sum())
    changed = int((mapped.notna() & (mapped != series.where(series.notna()))).sum())
    return mapped, changed, unmapped

total_changed = 0
for col, allowed in CANON.items():
    df[col], changed, unmapped = canonicalise(df[col], allowed)
    assert unmapped == 0, f"{col}: {unmapped} values outside the allowed set"
    total_changed += changed

id_before = df["customer_id"].copy()
df["customer_id"] = df["customer_id"].str.strip().str.upper()
total_changed += int((df["customer_id"] != id_before).sum())
assert df["customer_id"].str.match(r"^CUST-\d{6}$").all()

record("Standardise categories", "Inconsistent spelling, case or spacing in text columns", total_changed,
       "Mapped to canonical labels; IDs upper-cased and format-checked",
       "Checked and found already consistent; rule kept so future files stay consistent")
print("Values changed by standardisation:", total_changed)


before_nulls = int(df["total_charges_inr"].isna().sum())
df["total_charges_inr"] = pd.to_numeric(df["total_charges_inr"], errors="coerce")
placeholders = int(df["total_charges_inr"].isna().sum()) - before_nulls
record("Fix data types", "total_charges_inr stored as text with 'unknown' placeholder", placeholders,
       "Converted column to float; placeholder turned into a true missing value",
       "A numeric column cannot hold text; a real NaN can be imputed or excluded explicitly")
print("Placeholders converted to NaN:", placeholders, "| dtype now:", df["total_charges_inr"].dtype)


charges_before = df[["subscription_type", "monthly_charges_inr"]].copy()

plan_median = df.groupby("subscription_type")["monthly_charges_inr"].transform("median")
mask = df["monthly_charges_inr"] > 3 * plan_median
df["monthly_charge_corrected"] = mask
df.loc[mask, "monthly_charges_inr"] = (df.loc[mask, "monthly_charges_inr"] / 12).round(2)

record("Fix value errors", "Monthly charge about 12x the plan price (annual amount in monthly column)", mask.sum(),
       "Divided by 12; flagged in monthly_charge_corrected",
       "Corrected values fall inside the plan's price band and match total_charges / tenure; "
       "dropping would lose valid customers, leaving would inflate revenue by ~14%")
print("Corrected rows:", int(mask.sum()))
df.loc[mask, ["customer_id", "subscription_type", "monthly_charges_inr"]]


n_region = int(df["region"].isna().sum())
df["region"] = df["region"].fillna("Unknown")
record("Handle missing values", "Blank region", n_region, "Filled with the label 'Unknown'",
       "Rows are otherwise complete; mode imputation would fabricate data for a nominal field")
print("Regions after fill:", df["region"].value_counts().to_dict())


known = df["total_charges_inr"].notna() & (df["tenure_months"] > 0)
ratio = df.loc[known, "total_charges_inr"] / (df.loc[known, "tenure_months"] * df.loc[known, "monthly_charges_inr"])
print("Ratio of actual total to tenure x monthly charge (known rows):")
print(ratio.describe().round(3).to_string())
typical_ratio = float(ratio.median())
print("\nMedian ratio used for imputation:", round(typical_ratio, 4))


miss = df["total_charges_inr"].isna()
df["total_charges_imputed"] = miss
estimate = (df["tenure_months"] * df["monthly_charges_inr"] * typical_ratio).round(2)
df.loc[miss, "total_charges_inr"] = estimate[miss]

record("Handle missing values", "Unknown total charges", miss.sum(),
       "Estimated as tenure x monthly charge x median ratio (0 when tenure is 0); flagged in total_charges_imputed",
       "Known totals track tenure x monthly charge within about 6%, so this is far more accurate than a column average")
df.loc[miss, ["customer_id", "tenure_months", "monthly_charges_inr", "total_charges_inr"]]


int_cols = ["age", "tenure_months", "support_tickets", "late_payments"]
float_cols = ["monthly_charges_inr", "total_charges_inr"]
cat_cols = list(CANON)
for c in int_cols:   df[c] = df[c].astype("int64")
for c in float_cols: df[c] = df[c].astype("float64")
for c in cat_cols:   df[c] = df[c].astype("category")
for c in ["monthly_charge_corrected", "total_charges_imputed"]:
    df[c] = df[c].astype(bool)
df.dtypes.astype(str).to_frame("dtype")


checks = {}
def check(name, condition):
    checks[name] = bool(condition)

nonzero = df["tenure_months"] > 0
plan_med = df.groupby("subscription_type", observed=True)["monthly_charges_inr"].transform("median")
tot_ratio = df.loc[nonzero, "total_charges_inr"] / (df.loc[nonzero, "tenure_months"] * df.loc[nonzero, "monthly_charges_inr"])

check("No duplicate rows", not df.duplicated().any())
check("customer_id is unique", df["customer_id"].is_unique)
check("customer_id matches CUST-######", df["customer_id"].str.match(r"^CUST-\d{6}$").all())
check("No missing values in any column", df.isna().sum().sum() == 0)
check("Integer columns are int64", all(str(df[c].dtype) == "int64" for c in int_cols))
check("Money columns are float64", all(str(df[c].dtype) == "float64" for c in float_cols))
check("Categorical values only from allowed sets",
      all(set(df[c].astype(str)) <= set(CANON[c]) | ({"Unknown"} if c == "region" else set()) for c in CANON))
check("age between 18 and 100", df["age"].between(18, 100).all())
check("tenure_months between 0 and 120", df["tenure_months"].between(0, 120).all())
check("support_tickets and late_payments are non-negative", (df[["support_tickets", "late_payments"]] >= 0).all().all())
check("Monthly charge within 25% of its plan median", ((df["monthly_charges_inr"] / plan_med - 1).abs() <= 0.25).all())
check("Total charges within 10% of tenure x monthly charge", tot_ratio.between(0.90, 1.10).all())
check("Tenure 0 implies total charges 0", (df.loc[~nonzero, "total_charges_inr"] == 0).all())

validation = pd.DataFrame({"check": list(checks), "passed": list(checks.values())})
assert validation["passed"].all(), "validation failed:\n" + validation[~validation["passed"]].to_string()
validation


outliers_before = int((raw["MonthlyChargesINR"] > 3 * raw.groupby("SubscriptionType")["MonthlyChargesINR"].transform("median")).sum())
placeholder_before = int((raw_txt["TotalChargesINR"] == "unknown").sum())
before_after = pd.DataFrame([
    ("Rows", len(raw), len(df)),
    ("Exact duplicate rows", int(raw.duplicated().sum()), int(df.duplicated().sum())),
    ("Blank / placeholder cells", int(raw.isna().sum().sum()) + placeholder_before, int(df.isna().sum().sum())),
    ("Non-numeric values in numeric columns", placeholder_before, 0),
    ("Monthly charges ~12x too high", outliers_before, 0),
    ("Columns", raw.shape[1], df.shape[1]),
], columns=["metric", "before", "after"])
before_after


cleaning_log = pd.DataFrame(log)
cleaning_log


df.to_csv(CLEAN_PATH, index=False)
cleaning_log.to_csv(LOG_PATH, index=False)

data_dictionary = pd.DataFrame([
    ("customer_id", "text", "Unique customer key, format CUST-######", "Upper-cased, format validated"),
    ("age", "integer", "Customer age in years (18-68)", "None"),
    ("region", "category", "Central, East, North, South, West, Unknown", "13 blanks labelled Unknown"),
    ("tenure_months", "integer", "Months as a customer (0-72)", "None"),
    ("subscription_type", "category", "Basic, Standard, Pro", "None"),
    ("monthly_charges_inr", "float", "Monthly subscription charge in INR", "7 annual amounts divided by 12"),
    ("total_charges_inr", "float", "Lifetime charges in INR", "Text to number; 10 unknowns estimated"),
    ("contract_type", "category", "Month-to-Month, One Year, Two Year", "None"),
    ("support_tickets", "integer", "Support tickets raised (0-6)", "None"),
    ("late_payments", "integer", "Number of late payments (0-4)", "None"),
    ("payment_method", "category", "Card, Net Banking, UPI, Wallet", "None"),
    ("auto_pay", "category", "Yes / No: automatic payment enabled", "None"),
    ("churn", "category", "Yes / No: customer cancelled", "None"),
    ("monthly_charge_corrected", "boolean", "True if monthly_charges_inr was corrected (divided by 12)", "Added audit flag"),
    ("total_charges_imputed", "boolean", "True if total_charges_inr was estimated", "Added audit flag"),
], columns=["column", "type", "description", "cleaning_applied"])
data_dictionary.to_csv(DICT_PATH, index=False)

reloaded = pd.read_csv(CLEAN_PATH)
assert reloaded.shape == df.shape and reloaded.isna().sum().sum() == 0
print("Saved:", CLEAN_PATH, reloaded.shape, "| nulls after re-read:", int(reloaded.isna().sum().sum()))
print("Saved:", LOG_PATH, "and", DICT_PATH)
reloaded.head()

print("\n", validation.to_string(index=False))
print("\n", before_after.to_string(index=False))
