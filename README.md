# Zippto Night Owl

## Are Late-Night Orders Making or Losing Money?

**Zippto Night Owl** is a data analytics project created for the **AccioJob India AI Open competition**. It analyzes food-delivery orders placed between **00:00 and 04:00 IST**, compares late-night performance with daytime performance, evaluates the free-delivery experiment, and presents the results through a professional Streamlit dashboard.

The project follows a phased workflow:

1. Inspect the dataset.
2. Clean and validate the raw data.
3. Calculate the 12 business answers.
4. Present the results in an interactive dashboard.
---

## Business Problem

Late-night delivery operations may create additional demand, but they also create fixed operating costs. The central business question is:

> **Do late-night orders generate enough revenue to cover rider costs, packaging costs, and the fixed cost of night-enabled stores?**

This project answers that question using verified data from the Phase 2 cleaned dataset and the Phase 3 business-analysis outputs.

---

## Project Objectives

- Normalize mixed UTC and IST timestamps to Asia/Kolkata.
- Standardize city names without changing original raw values.
- Investigate exact duplicates and repeated order IDs separately.
- Separate refunded, cancelled, and delivered order records.
- Validate joins, references, financial fields, timestamps, and dimension records.
- Calculate all 12 questions in `data/raw/questions.md`.
- Compare night and day order economics.
- Analyze refunds, repeat customers, city profitability, and the free-delivery experiment.
- Build a professional Streamlit dashboard using the verified Phase 3 outputs.

---

## Dataset Description

The raw dataset is stored in `data/raw/` and is based on the Zippto Night Owl v1.1 dataset.

| File | Purpose |
|---|---|
| `orders.csv` | Main order data, including status, GMV, discounts, delivery fees, timestamps, and test flags |
| `customers.csv` | Customer dimension |
| `stores.csv` | Store dimension and `night_enabled` flag |
| `riders.csv` | Rider dimension |
| `experiment_assignment.csv` | Customer assignment to control or free-delivery groups |
| `cost_sheet.json` | Gross-margin, packaging, and night-store cost values |
| `cost_rider_by_hour.csv` | Rider cost by IST hour |
| `README.md` | Dataset description |
| `questions.md` | The 12 business questions and definitions |

The raw dataset contains 340,249 order rows across 16 weeks, beginning 3 August 2026. It includes:

- UTC and IST timestamps mixed by `source_system`
- City spelling variations
- Exact duplicate rows
- Repeated order IDs across systems
- Test orders
- Refund rows with `-R` order IDs
- Missing promotional-code values

Raw files are treated as immutable inputs.

---

## Dataset Access

The competition dataset is not included in this public GitHub repository. Users must obtain it from the official competition source and place the original files in `data/raw/`.

Raw source data and detailed processed and aggregated datasets are excluded from GitHub for privacy. Selected summary reports and the final answer table are included.

---

## Technologies Used

- **Python 3.15.3**
- **Pandas** for data loading, transformation, and validation
- **NumPy** for numerical operations
- **DuckDB** for SQL-based analysis
- **SciPy** for Welch's t-test
- **Streamlit** for the interactive dashboard
- **Plotly** for interactive charts
- **SQL** for reproducible business queries
- **OpenPyXL** for Excel interoperability
- **Matplotlib and Seaborn** for supporting analytics workflows
- **Jupyter** for notebook-based exploration

Streamlit and Plotly are included in `requirements.txt`.

---

## Data Cleaning and Validation Methodology

Phase 2 is implemented in `src/02_clean_data.py`, with reusable timestamp and quality-check helpers.

### Timestamp normalization

- `legacy_pos` timestamps ending in `Z` are interpreted as UTC and converted to `Asia/Kolkata`.
- `app` timestamps without timezone information are treated as IST wall-clock values.
- Original `created_at` is preserved.
- A new `created_at_ist` column contains the normalized timezone-aware timestamp.
- Invalid timestamps are recorded instead of guessed.

### City standardization

The original `city` column is preserved and a new `normalized_city` column is created.

The supported mappings include:

- Mumbai: `Mumbai`, `mumbai`, `Bombay`
- Bengaluru: `Bengaluru`, `bengaluru`, `Bangalore`, `BLR`
- Gurugram: `Gurugram`, `gurugram`, `Gurgaon`
- Hyderabad: `Hyderabad`, `hyderabad`, `Hyd`

### Duplicate investigation

The pipeline distinguishes:

- **Exact duplicate rows**: identical records after the first occurrence
- **Repeated order IDs**: multiple records with the same order ID

Repeated IDs are only collapsed after normalized timestamps, cities, and logical fields are validated as the same event. Conflicting records stop the pipeline instead of being silently discarded.

### Refund handling

- Refund rows have status `REFUNDED` and a `-R` order-ID suffix.
- The `-R` suffix is removed to identify the original order.
- Refund rows remain in a separate `refunds.csv`.
- Refund amounts are attributed to the original order's date, city, and night/day group.
- Refund rows are not counted as delivered orders and do not receive additional rider or packaging costs.

### Data-quality checks

The Phase 2 audit validates:

- Missing required values
- Exact duplicates
- Repeated order IDs
- Invalid timestamps
- Customer, store, and rider references
- City consistency across dimensions
- Financial values
- Impossible delivery times
- Rider-cost mappings
- Duplicate dimension records
- Refund links and `-R` suffixes

### Verified Phase 2 results

- Original raw rows: **340,249**
- Exact duplicate rows: **1,133**
- Repeated order IDs: **3,702**
- Canonical records retained: **336,547**
- Test orders excluded: **900**
- Cleaned delivered orders: **316,981**
- Cancelled records: **8,691**
- Refund records: **10,005**
- Conflicting repeated order IDs: **0**
- Invalid timestamps: **0**
- Unmatched refunds: **0**
- Raw-file integrity: **PASS**

The quality audit reports five warnings:

- Missing `promo_code`: 280,899
- Missing `delivered_minutes`: 18,921
- Exact duplicate rows: 1,133
- Repeated order IDs: 3,702
- Test-only customer references: 917

Missing `promo_code` values are not treated as errors. Missing delivery times are retained and not imputed.

---

## Business Analysis Methodology

### Business definitions

- **Night:** 00:00 inclusive to 04:00 exclusive in IST
- **Day:** every other IST hour
- **Since launch:** 28 September 2026, 00:00 IST
- **Main analysis:** cleaned, delivered, non-test orders

### Financial methodology

The actual values are read from `cost_sheet.json` and `cost_rider_by_hour.csv`.

**Net revenue**

```text
Net revenue = gross_margin_on_goods × (GMV − discount) + delivery_fee
```

The current gross-margin value is **22%**.

**Variable costs**

- Packaging cost: **₹7 per delivered order**
- Rider cost: rider cost assigned to the order's IST hour

**Fixed night-store cost**

- Night-store cost: **₹2,300 per night-enabled store per calendar night**
- The complete store × calendar-night grid is built since launch.
- Every enabled store-night is charged, including store-nights with zero orders.

**Contribution margin**

```text
Night total CM =
    Night net revenue
    − Night rider cost
    − Night packaging cost
    − Complete-grid night-store cost

Night CM per order =
    Night total CM / Night delivered order count

Day total CM =
    Day net revenue
    − Day rider cost
    − Day packaging cost
```

Day orders do not receive a night-store cost.

### Refund calculations

```text
Net GMV = delivered GMV + linked negative refund GMV

Refund rate =
    absolute refunded GMV / delivered GMV × 100
```

Refunds are linked to original delivered orders and assigned to the original order's city, date, and night/day period.

### Experiment methodology

The experiment uses **customer-level** values:

1. Count post-launch night orders for every assigned customer.
2. Assign zero night orders to customers with no qualifying night orders.
3. Calculate treatment and control averages.
4. Calculate lift:

```text
Lift (%) =
    (Treatment average / Control average − 1) × 100
```

5. Use a two-sided Welch's t-test because the comparison is at the user level and variances are not assumed equal.

---

## Key Findings

### Executive conclusion

**Late-night operations are currently losing money overall.**

- Night total contribution margin: **−₹631,513.43**
- Night contribution margin per order: **−₹21.52**
- Day total contribution margin: **₹14,030,313.76**
- Day contribution margin per order: **₹97.17**

Night operations are therefore negative on a contribution-margin basis, while day operations are strongly positive.

### Night vs day comparison

| Metric | Night | Day |
|---|---:|---:|
| Post-launch delivered orders | 29,343 | 144,383 |
| AOV | ₹475.08 | ₹575.30 |
| On-time percentage | 80.3122% | 66.5840% |
| Total contribution margin | −₹631,513.43 | ₹14,030,313.76 |
| Contribution margin per order | −₹21.52 | ₹97.17 |

Night-order share since launch: **16.8904%**.

### City net GMV since launch

| Rank | City | Net GMV |
|---:|---|---:|
| 1 | Bengaluru | ₹32,123,771.74 |
| 2 | Mumbai | ₹29,164,027.49 |
| 3 | Gurugram | ₹17,017,372.66 |
| 4 | Hyderabad | ₹16,815,852.52 |

### City night profitability

| City | Night CM per order |
|---|---:|
| Hyderabad | −₹52.14 |
| Gurugram | −₹50.65 |
| Mumbai | −₹9.41 |
| Bengaluru | −₹1.77 |

Hyderabad has the most negative night contribution margin per order.

### Refunds

| Period | Refund rate |
|---|---:|
| Night | 2.7188% |
| Day | 1.8104% |

Absolute linked refund GMV:

- Night: **₹378,998.28**
- Day: **₹1,503,782.75**

### Repeat customers

- Night repeat rate: **85.7159%**
- Repeat customers: **7,687**
- Customers with at least one night order: **8,968**

This indicates strong repeat activity among customers who use the night offering.

### Free-delivery experiment

| Group | Assigned users | Total night orders | Average night orders/user |
|---|---:|---:|---:|
| Free delivery | 21,098 | 15,754 | 0.746706 |
| Control | 20,902 | 13,589 | 0.650129 |

- Percentage lift: **14.8550%**
- Welch t-statistic: **6.391413745619907**
- Welch p-value: **1.66097504932e-10**

The p-value is below 0.05, so the user-level difference is statistically significant at the 5% level. This indicates an association and does not by itself prove causality.

### Store-night fixed cost

- Night-enabled stores: **16**
- Calendar nights since launch: **56**
- Complete store-night combinations: **896**
- Fixed cost per store-night: **₹2,300**
- Total fixed night-store cost: **₹2,060,800**
- Zero-order store-nights in the actual data: **0**
- Night orders from stores not marked `night_enabled`: **0**

### Duplicate and UTC findings

- Exact duplicate rows removed: **1,133**
- Additional repeated-ID rows removed after exact deduplication: **2,569**
- Total duplicate rows removed: **3,702**
- Raw rows stamped in UTC: **102,224**

---

## Dashboard Features

`src/04_dashboard.py` provides a Streamlit dashboard with:

- A dark navy and blue professional analytics theme
- City and period sidebar filters
- Executive KPI cards
- Night vs day order-volume, AOV, on-time, and contribution-margin charts
- City profitability chart
- City net-GMV ranking
- Hourly night-order volume derived from `created_at_ist`
- Refund-rate comparison
- Repeat-customer summary
- Free-delivery experiment averages, lift, p-value, and user distribution
- Store-night fixed-cost summary
- Phase 3 validation-status table
- Expandable 12-answer table
- Clear error messages for missing files, columns, or invalid values

The dashboard loads values from existing Phase 2 and Phase 3 outputs. It does not recalculate or hardcode business metrics.

---

## Project Folder Structure

```text
Zippto-Night-Owl/
├── .venv/
├── data/
│   ├── raw/
│   ├── processed/
│   └── aggregated/
├── notebooks/
├── reports/
├── salesforce/
├── sql/
├── src/
├── tableau/
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```

Key files:

```text
src/
├── 01_inspect_data.py
├── 02_clean_data.py
├── 03_analyze_business.py
├── 04_dashboard.py
├── data_quality_checks.py
└── timezone_utils.py

data/processed/
├── cleaned_orders.csv
├── refunds.csv
├── cancelled_orders.csv
├── duplicate_audit.csv
└── data_quality_summary.csv

data/aggregated/
├── night_day_comparison.csv
├── city_profitability.csv
├── city_net_gmv.csv
├── refund_analysis.csv
├── night_repeat_user_level.csv
├── experiment_results.csv
├── experiment_user_level.csv
├── store_night_grid.csv
└── validation_results.csv

reports/
├── answer_table.csv
├── business_analysis_report.txt
├── data_quality_audit.txt
└── data_inspection.txt

sql/
└── 01_business_analysis.sql
```

---

## Windows 11 Installation

Open **PowerShell** in the project directory:

```powershell
cd C:\Users\ketha\Desktop\Zippto-Night-Owl
```

### 1. Create a virtual environment

```powershell
python -m venv .venv
```

### 2. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell script execution is blocked, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install requirements

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Running the Project

Run commands from the project root.

### Dataset inspection

```powershell
.\.venv\Scripts\python.exe .\src\01_inspect_data.py
```

### Data cleaning and preparation

```powershell
.\.venv\Scripts\python.exe .\src\02_clean_data.py
```

### Business analysis

```powershell
.\.venv\Scripts\python.exe .\src\03_analyze_business.py
```

### Streamlit dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\src\04_dashboard.py
```

The dashboard normally opens at:

```text
http://localhost:8501
```

---

## Business Recommendations

Based only on the verified results:

1. **Review the night-store operating model**
   - Night CM per order is negative at −₹21.52.
   - The complete-grid fixed cost is ₹2,060,800.

2. **Investigate ways to reduce fixed night-store cost**
   - Review store-night staffing, operating hours, and the number of enabled stores.
   - Consider activating stores only when demand supports the fixed cost.

3. **Improve night-order economics**
   - Review rider-cost mappings and delivery efficiency.
   - Explore higher basket values or lower discounts without assuming that a change will automatically improve profitability.

4. **Use the strong repeat behavior**
   - The night repeat rate is 85.7159%.
   - Retention is strong, but repeat activity should be evaluated together with profitability.

5. **Continue testing free delivery carefully**
   - Treatment users placed 14.8550% more night orders on average.
   - The Welch p-value is below 0.05.
   - Because this is an observational comparison of assigned groups, the result indicates association and should not be described as proof of causality.

6. **Monitor city-specific economics**
   - Hyderabad has the most negative night CM per order at −₹52.14.
   - City-level actions should be based on operating-cost and demand evidence rather than GMV alone.

---

## Limitations

- The actual grid contains no zero-order store-nights, but the complete grid logic retains them if present.
- The dashboard uses the Phase 2 and Phase 3 outputs and does not modify the original analysis.
- The experiment is a user-level comparison; the p-value does not prove causality.
- Refund rows are attributed to original order context, not the refund row's own timestamp or city.
- Missing `promo_code` values are retained and are not automatically errors.
- Missing `delivered_minutes` values are retained and are not imputed.
- The data-quality audit reports test-only customer-reference warnings, but test orders are excluded from the main analysis.
- The project does not include a causal experiment design beyond the supplied assignment file.

---

## Competition-Ready Outputs

The project produces:

- A complete Phase 2 data-quality audit
- A 12-answer business-analysis table
- Detailed Phase 3 aggregated CSV files
- A professional business-analysis report
- A reproducible SQL analysis file
- An interactive Streamlit dashboard

All reported findings are derived from the existing project outputs and should be cited using the files in `reports/` and `data/aggregated/`.
