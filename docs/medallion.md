# Medallion Data Lakehouse Architecture

This document tells the end-to-end story of how raw LendingClub consumer credit records flow through our PySpark Medallion pipeline (**Bronze → Silver → Gold**), tracking every column selected, row filter, cleaning rule, constraint, and engineering decision along the way.

---

## The Starting Point: Raw LendingClub Dataset
- **Source file:** `data/accepted_2007_to_2018Q4.csv.gz` (`392.6 MB` compressed, `~1.68 GB` uncompressed)
- **Scale:** `2,260,701` data rows across `151` columns
- **What we discovered when profiling the raw data:**
  1. **Embedded text footers:** Because LendingClub merged multiple quarterly exports into one file, stray summary lines like `"Total amount funded in policy code 1: 6417608175"` sit inside the `id` column (e.g., at line 421,097), crashing naive integer type inference.
  2. **Heavy class imbalance for collections:** Nearly half of the dataset (`1,076,751` rows) is `Fully Paid` (zero balance, irrelevant to collections), and `Current` loans (`878,317` rows) dominate the remaining active book—while critical delinquency tiers like `Default` have only `40` rows in the entire 2.26M-row file.
  3. **Write-off accounting quirk:** On `Charged Off` loans, LendingClub sets `out_prncp = 0.0` once charged off, even though unpaid principal (`loan_amnt - total_rec_prncp`) still averages `$11,075.72`.
  4. **Float-formatted integers & blank cells:** Integer fields such as `delinq_2yrs` and `fico_range_low` are stored as `'0.0'` or `'675.0'`, which fails Spark 4's strict ANSI-mode `STRING → INT` cast unless handled explicitly.

---

## 1. Bronze Layer (`etl/bronze.py` → `data/bronze/loans_raw`)

### The Story: *Capturing a Faithful, Balanced 5,000-Account Snapshot*
The Bronze layer's job is **raw preservation without distortion**. Rather than trying to clean types or drop nulls while reading a 2.26M-row file, Bronze reads everything safely as plain text (`inferSchema=False`, `multiLine=True`, `escape='"'`), strips out non-loan noise, selects only the columns relevant to loan servicing, and draws a deterministic **5,000-account sample** biased toward active and delinquent cohorts.

### Columns Chosen (`53` Source Columns + `2` Lineage Columns = `55` Total)
Out of the `151` raw columns, we dropped `98` columns not needed for single-borrower servicing decisions (such as secondary co-borrower `sec_app_*` / `*_joint` fields, raw `url` links, free-text `desc` blurbs, and redundant investor-funded `*_inv` splits) and kept `53` source columns:

| Domain Group | Selected Columns |
| :--- | :--- |
| **Identifiers & Loan Terms (10)** | `id`, `loan_amnt`, `funded_amnt`, `term`, `int_rate`, `installment`, `grade`, `sub_grade`, `purpose`, `title` |
| **Borrower Profile & Credit (15)** | `emp_title`, `emp_length`, `home_ownership`, `annual_inc`, `verification_status`, `addr_state`, `dti`, `delinq_2yrs`, `fico_range_low`, `fico_range_high`, `inq_last_6mths`, `mths_since_last_delinq`, `open_acc`, `pub_rec`, `pub_rec_bankruptcies` |
| **Balances & Utilization (6)** | `revol_bal`, `revol_util`, `total_acc`, `tot_coll_amt`, `tot_cur_bal`, `delinq_amnt` |
| **Servicing & Repayment History (17)** | `issue_d`, `loan_status`, `pymnt_plan`, `out_prncp`, `total_pymnt`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `recoveries`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d`, `last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low`, `collections_12_mths_ex_med`, `acc_now_delinq` |
| **Hardship & Settlement Flags (5)** | `hardship_flag`, `hardship_status`, `debt_settlement_flag`, `settlement_status`, `settlement_amount` |
| **Bronze Lineage Added (2)** | `_ingested_at` (`current_timestamp()`), `_source_file` (`"data/accepted_2007_to_2018Q4.csv.gz"`) |

### Exact Filtering & Sampling Rules
1. **Valid Loan ID Filter:** `id.rlike("^[0-9]+$")`
   - *Why:* Eliminates embedded quarterly summary footer lines (like `"Total amount funded..."`) and blank rows without risking type-cast crashes.
2. **Servicing Status Whitelist:** `loan_status IN ('Default', 'Late (31-120 days)', 'Late (16-30 days)', 'In Grace Period', 'Charged Off', 'Current')`
   - *Why:* Excludes `1,076,751` `Fully Paid` loans (no balance left to service) and `2,749` legacy `"Does not meet the credit policy..."` rows.
3. **Deterministic Stratified Sampling (`SAMPLING_SEED = 42`):**
   - Instead of PySpark's probabilistic `sampleBy()` (which produces approximate counts), Bronze partitions by `loan_status`, orders each bucket by `xxhash64(id, 42)`, and keeps `row_number() <= target`—staying 100% distributed in Spark with exact, reproducible counts:

| `loan_status` | Full Dataset | Bronze Sample | Why This Target |
| :--- | ---: | ---: | :--- |
| `Late (31-120 days)` | 21,467 | **1,200** | Core mid/late-stage delinquency outreach & escalation |
| `Late (16-30 days)` | 4,349 | **1,000** | Early/mid-stage delinquency intervention |
| `In Grace Period` | 8,436 | **1,000** | Soft reminder & grace-period channel testing |
| `Charged Off` | 268,559 | **1,000** | Settlement eligibility & severe-delinquency guardrails |
| `Current` | 878,317 | **760** | Healthy non-delinquent baseline (`NO_ACTION` control) |
| `Default` | 40 | **40** | 100% of all available default accounts |
| **Total** | — | **5,000** | Balanced cohort (`4,240` delinquent/default + `760` current) |

### Output & Execution
- **Output:** `data/bronze/loans_raw/` (single-part CSV via `coalesce(1)`, `~2.0 MB`, `5,000` rows × `55` columns)
- **Windows FS Note:** `etl/spark_session.py` configures pure-Java `BareLocalFileSystem` (`com.sparkutils:hadoop-bare-naked-local-fs:0.2.0`) on Windows so Spark writes cleanly without `winutils.exe`.
- **Run:** `uv run python -m etl.bronze` (add `--keep-ui` to inspect `http://localhost:4040`)

---

## 2. Silver Layer (`etl/silver.py` → `data/silver/loans_clean`)

### The Story: *Cleaning Dirty Strings, Enforcing Constraints & Fixing `Charged Off` Balances*
Now that Bronze holds our 5,000 raw accounts safely on disk, the Silver layer turns messy CSV text into a **trustworthy, strongly typed, deduplicated Parquet table**. Every type ambiguity, missing value, and accounting quirk is resolved once here so downstream Gold scoring, DuckDB SQL queries, and the AI agent can rely on clean invariants.

### Row Filtering & Primary-Key Constraints
1. **Identifier Standardization:** Trimmed whitespace (`F.trim(F.col("id"))`) and renamed `id` → `loan_id` (kept as a clean string identifier).
2. **Core Non-Null Guard:** Filtered to `loan_id IS NOT NULL AND loan_id != '' AND loan_status IS NOT NULL AND loan_amnt IS NOT NULL`.
3. **Uniqueness Constraint:** Applied `.dropDuplicates(["loan_id"])`—guaranteeing `1` row per `loan_id` (`5,000` rows, `5,000` unique `loan_id`s verified).

### Column Cleaning, Parsing & Type Casting
1. **Blank-to-Null Normalization (`F.nullif(F.trim(col), "")`):**
   - Empty CSV cells (`""`) are converted to true SQL `NULL` before any numeric cast so Spark 4 ANSI mode does not throw `CAST_INVALID_INPUT`.
2. **Floating-Point Casts (`19` columns → `DoubleType`):**
   - `loan_amnt`, `funded_amnt`, `int_rate`, `installment`, `annual_inc`, `dti` *(renamed `dti_ratio`)*, `revol_bal`, `revol_util`, `out_prncp`, `total_pymnt`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `recoveries`, `last_pymnt_amnt`, `tot_coll_amt`, `tot_cur_bal`, `delinq_amnt`, `settlement_amount`.
3. **Integer Casts via Intermediate Double (`13` columns → `DoubleType → IntegerType`):**
   - Because LendingClub writes integer counts like `'0.0'` and `'675.0'`, direct `STRING → INT` throws `CAST_INVALID_INPUT` under Spark 4 ANSI mode. Casting `STRING → DOUBLE → INT` cleanly preserves all values for:
     `delinq_2yrs`, `fico_range_low`, `fico_range_high`, `inq_last_6mths`, `mths_since_last_delinq`, `open_acc`, `pub_rec`, `total_acc`, `last_fico_range_high`, `last_fico_range_low`, `collections_12_mths_ex_med`, `acc_now_delinq`, `pub_rec_bankruptcies`.
4. **Regex String Parsing (`term`, `emp_length`):**
   - `term` (`"36 months"` / `"60 months"`) → `term_months` (`IntegerType` via `regexp_extract(..., r"(\d+)", 1)` + `nullif` guard).
   - `emp_length` (`"< 1 year"`, `"3 years"`, `"10+ years"`, `NULL`) → `emp_length_years` (`IntegerType`, mapping `"< 1"` → `0` and extracting digits otherwise).
5. **Boolean Flag Normalization:**
   - Normalized case/whitespace (`upper(trim(col)) == "Y"`, defaulting `NULL` to `False`):
     - `hardship_flag` → `has_hardship`
     - `debt_settlement_flag` → `has_debt_settlement`
     - `pymnt_plan` (lowercase `'y'`/`'n'` in raw CSV) → `has_payment_plan`

### Null Imputation Rules
| Column(s) | Imputed Value | Observed Missingness & Domain Reason |
| :--- | :---: | :--- |
| `dti` (`dti_ratio`) | `0.0` | `5` rows missing in Bronze sample; prevents null propagation in risk scoring |
| `revol_util` | `0.0` | `3` rows missing in Bronze sample; assumes zero revolving utilization when unrecorded |
| `mths_since_last_delinq` | `999` | `~48%` (`2,390` rows) missing because borrower has no prior recorded delinquency |
| `emp_length_years` | `0` | Missing employment length treated as `0` years |
| `delinq_2yrs`, `pub_rec`, `pub_rec_bankruptcies`, `collections_12_mths_ex_med`, `acc_now_delinq`, `inq_last_6mths` | `0` | Missing Bureau count fields defaulted to zero events |
| `tot_coll_amt`, `tot_cur_bal`, `delinq_amnt`, `recoveries`, `total_rec_late_fee`, `total_rec_prncp`, `out_prncp`, `settlement_amount`, `last_pymnt_amnt` | `0.0` | Missing monetary fields defaulted to `$0.00` |

### Derived Servicing Metrics & Accounting Fix
- `fico_score`: Midpoint `(fico_range_low + fico_range_high) / 2.0`
- `last_fico_score`: Midpoint `(last_fico_range_low + last_fico_range_high) / 2.0`
- `loan_balance`:
  ```text
  if out_prncp > 0 -> out_prncp
  else             -> round(greatest(loan_amnt - total_rec_prncp, 0.0), 2)
  ```
  *Why:* All `1,000` `Charged Off` accounts have `out_prncp = 0.0` in LendingClub's raw export, whereas unpaid principal averages `$11,075.72`. Deriving `loan_balance` preserves realistic balances across every delinquent and charged-off cohort.
- `_silver_processed_at`: `current_timestamp()`

### Output & Quality Verification
- **Output:** `data/silver/loans_clean/` (single-part Snappy Parquet, `515,235` bytes / `~503 KB`, down from `~2.0 MB` Bronze CSV)
- **Verified Invariants:**
  - `5,000` total rows, `5,000` unique `loan_id`s
  - `0` nulls across `loan_id`, `loan_amnt`, `loan_balance`, `dti_ratio`, `loan_status`, and `fico_score`
  - Verified readable via both PySpark and DuckDB (`read_parquet('data/silver/loans_clean/*.parquet')`)
- **Run:** `uv run python -m etl.silver` (add `--keep-ui` to inspect `http://localhost:4040`)

---

## 3. Gold Layer (`etl/gold.py` → `data/gold/` + MongoDB)

### The Story: *Feature Engineering, Risk Scoring & Splitting into Our Dual-Database Layer*
With Silver holding 5,000 clean, type-safe accounts, the Gold layer turns raw loan attributes into **actionable servicing intelligence** and splits the data across two purpose-built storage engines:
1. **DuckDB over Gold Parquet (`data/gold/`):** Fast analytical SQL over structured financial metrics, delinquency cohorts, and Propensity-to-Pay scores.
2. **MongoDB (`collections_compliance`):** Semi-structured operational interaction logs (`calls_last_7d`, dispute state, timestamped agent notes) plus an indexed audit collection for the AI agent's final decisions.

### Columns Selected & Derived in Gold (`27` Columns in `borrower_metrics`)
From the Silver Parquet schema, Gold drops raw intermediate strings (`emp_title`, raw `id`, raw `Y/N` flag strings, `last_credit_pull_d`, etc.) and keeps/derives `27` structured columns:

| Group | Columns |
| :--- | :--- |
| **Account & Loan Terms (12)** | `loan_id`, `loan_amnt`, `loan_balance`, `term_months`, `int_rate`, `installment`, `annual_inc`, `dti_ratio`, `fico_score`, `last_fico_score`, `delinq_2yrs`, `mths_since_last_delinq` |
| **Profile & Servicing Flags (9)** | `loan_status`, `grade`, `sub_grade`, `purpose`, `addr_state`, `home_ownership`, `has_hardship`, `has_debt_settlement`, `has_payment_plan` |
| **Gold Engineered Features (5)** | `days_past_due`, `delinquency_cohort`, `propensity_to_pay`, `risk_tier`, `settlement_eligible` |
| **Lineage (1)** | `_gold_processed_at` (`current_timestamp()`) |

### Domain Rules, Constraints & Formulas
1. **Deterministic `days_past_due` & `delinquency_cohort`:**
   - LendingClub reports status buckets rather than integer days past due. Using `xxhash64(loan_id, 42)` for reproducibility, Gold maps each `loan_status` into bounded `days_past_due` ranges and assigns `delinquency_cohort`:
     - `Current` → `0` DPD → `CURRENT`
     - `In Grace Period` → `1–15` DPD → `EARLY_STAGE`
     - `Late (16-30 days)` → `16–30` DPD → `EARLY_STAGE`
     - `Late (31-120 days)` → `31–90` DPD → `MID_STAGE`; `91–120` DPD → `LATE_STAGE`
     - `Default` / `Charged Off` → `121–180` DPD → `CHARGE_OFF_OR_DEFAULT`
2. **Propensity-to-Pay Score (`propensity_to_pay`, bounded `[0.05, 0.95]`):**
   - Profiling Silver revealed `173` rows with LendingClub's `< 300` sentinel in `last_fico_score` (`min = 249.5`), and `dti_ratio` outliers up to `999.0`.
   - Gold falls back to origination `fico_score` whenever `last_fico_score < 300`, clamps normalized inputs to `[0.0, 1.0]`, and computes:
     ```text
     propensity_to_pay = clamp(
         0.45 * clamp((effective_fico - 500) / 350, 0, 1)
       + 0.25 * (1 - clamp(days_past_due / 180, 0, 1))
       + 0.20 * (1 - clamp(dti_ratio / 45, 0, 1))
       + 0.10 * (1 - clamp(delinq_2yrs / 5, 0, 1)),
       0.05, 0.95
     )
     ```
   - Observed range across all `5,000` accounts: `0.1507` to `0.9493`.
3. **Risk Tier & Settlement Eligibility Constraints:**
   - `risk_tier`:
     - `LOW`: `days_past_due == 0`
     - `MEDIUM`: `days_past_due <= 30 AND propensity_to_pay >= 0.50`
     - `HIGH`: `days_past_due <= 90 AND propensity_to_pay >= 0.40`
     - `CRITICAL`: all remaining severe/low-propensity accounts
   - `settlement_eligible`: `True` when `days_past_due >= 90 AND loan_balance >= 1000.0` (`1,411` eligible accounts total).

### Materialized Gold Cohort Summary (`data/gold/cohort_summary`)
| `delinquency_cohort` | `risk_tier` | Accounts | Avg Balance | Avg DTI | Avg DPD | Avg P2P | Settlement Eligible |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CHARGE_OFF_OR_DEFAULT` | `CRITICAL` | 1,040 | $11,017.94 | 19.90 | 150.8 | 0.3560 | 1,013 |
| `CURRENT` | `LOW` | 760 | $10,297.74 | 19.56 | 0.0 | 0.7203 | 0 |
| `EARLY_STAGE` | `CRITICAL` | 9 | $8,897.62 | 42.40 | 20.2 | 0.3757 | 0 |
| `EARLY_STAGE` | `HIGH` | 129 | $7,398.33 | 27.53 | 18.7 | 0.4672 | 0 |
| `EARLY_STAGE` | `MEDIUM` | 1,862 | $11,139.78 | 18.95 | 15.1 | 0.6463 | 0 |
| `LATE_STAGE` | `CRITICAL` | 398 | $11,646.85 | 22.25 | 105.6 | 0.4515 | 386 |
| `MID_STAGE` | `CRITICAL` | 82 | $9,334.91 | 31.47 | 72.2 | 0.3659 | 1 |
| `MID_STAGE` | `HIGH` | 720 | $10,880.53 | 18.58 | 60.2 | 0.5271 | 11 |

### MongoDB Operational Seeding (`collections_compliance`)
Because LendingClub omits private servicing logs, Gold deterministically seeds `5,000` operational documents keyed by `loan_id` (`random.Random(int(loan_id))`) using idempotent `ReplaceOne(..., upsert=True)` bulk writes:
- **`borrower_ops` (`5,000` documents):**
  - Fields: `loan_id` (unique index), `calls_last_7d`, `preferred_channel` (`VOICE` / `SMS` / `EMAIL`), `has_active_dispute`, `dispute_status` (`NONE` / `PENDING_VERIFICATION` / `ACTIVE_LEGAL`), `recent_notes` (array of timestamped `{timestamp, channel, author, note}` objects aligned with account state), `seeded_at`.
  - Seeded guardrail test coverage: `795` active disputes (`303` `ACTIVE_LEGAL`), `1,914` accounts at `calls_last_7d >= 3`.
- **`decision_audit_log` (initialized & indexed):**
  - Indexes created on `loan_id`, `created_at`, `guardrail_triggered`, and `escalated_to_human` for the LangGraph agent's decision audit trail.

### Output & Execution
- **Parquet Outputs:**
  - `data/gold/borrower_metrics/` (`5,000` rows × `27` columns, queried by DuckDB)
  - `data/gold/cohort_summary/` (`8` aggregated cohort rows)
- **Run:** `uv run python -m etl.gold` (add `--keep-ui` to inspect `http://localhost:4040`)
