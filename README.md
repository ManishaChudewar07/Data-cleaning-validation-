# Data Cleaning & Structural Validation

Cleans a raw customer-churn dataset (605 rows, 13 columns, INR amounts) into a validated, analysis-ready file, with every decision documented.

**Deliverables**
- `data_cleaning.ipynb` - Jupyter notebook: inspection, cleaning, reasoning, validation (outputs included)
- `clean_data.py` - the same pipeline as a standalone script
- `data/clean/customer_churn_clean.csv` - cleaned dataset (600 rows, 15 columns)
- `data/clean/cleaning_log.csv` - every fix with row counts and reasoning
- `data/clean/data_dictionary.csv` - column definitions

## Issues found and how they were handled

| Issue | Rows | Treatment | Why |
|---|---|---|---|
| Exact duplicate records | 5 | Dropped (keep first) | Identical copies; would double-count customers |
| CamelCase column headers | 13 cols | Renamed to `snake_case` | Consistent, code-friendly |
| `TotalChargesINR` stored as text with `unknown` | 10 (11 raw) | Converted to numeric; estimated as tenure x monthly charge x 0.98 | Known totals track that formula within ~6%; column mean would be far off |
| Monthly charge ~12x plan price (annual amount) | 7 | Divided by 12; flagged | Matches plan price band and total/tenure |
| Blank `Region` | 13 | Labelled `Unknown` | Mode imputation would invent data for a nominal field |
| Category spelling / spaces | 0 | Canonical labels enforced | Already consistent |
| Date formats | n/a | None | Dataset has no date columns |

Two audit columns (`monthly_charge_corrected`, `total_charges_imputed`) mark every altered row.

13 automated validation checks must pass before export (unique IDs, no nulls, dtypes, allowed categories, value ranges, total-vs-tenure consistency).

## Run
```bash
pip install -r requirements.txt
jupyter notebook data_cleaning.ipynb    # or:  python clean_data.py
```
Run from the project root. Both produce identical output files.

## Assumption to confirm
The 7 high monthly charges are treated as annual amounts. The evidence is strong but it is an inference; the flag column lets anyone reverse it.
