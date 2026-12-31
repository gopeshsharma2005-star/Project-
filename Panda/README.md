# Indian State-Level Crime Trends EDA (`Panda/`)

## 1. Business / Analytical Problem
Law enforcement planners and civic researchers frequently need to compare how different crime categories evolve over a decade across multiple Indian states — distinguishing high-volume property crimes (like Theft) from severe violent crimes (like Murder, Rape, Kidnapping, and Trafficking).

## 2. Project Objective
Explore and visualize state-level crime comparisons between **2014** and **2023** across 6 focus states (**Andhra Pradesh, Bihar, Haryana, Karnataka, Delhi, Maharashtra**) using 6 distinct Matplotlib chart styles inside a reproducible, beginner-friendly Jupyter Notebook ([`Project of graphs.ipynb`](./Project%20of%20graphs.ipynb)).

## 3. Dataset Description & Provenance
- **File:** [`datasets/india_crime_data_2014_2023.csv`](../datasets/india_crime_data_2014_2023.csv)
- **Dimensions:** `18 rows × 9 columns` (9 Indian States/UTs × 2 years: `2014` and `2023`)
- **Columns:** `State/UT`, `Year`, `Murder`, `Rape`, `Kidnapping`, `Assault`, `Theft`, `Robbery`, `Trafficking`
- **Provenance:** Recovered **verbatim** from the saved Cell 1 DataFrame output in the original repository's `Project of graphs.ipynb` (the original local CSV was not previously uploaded; no values were fabricated or modified).

## 4. Tools & Libraries
- Python (`pathlib`), **Pandas**, **NumPy**, **Matplotlib**, **Jupyter Notebook**

## 5. Data Cleaning, Fixes & EDA Summary
Key improvements made while preserving the original learning project:
1. Replaced hardcoded local paths (`C:/Users/gopes/Downloads/...`) with a portable relative path to `../datasets/india_crime_data_2014_2023.csv` and removed the unused `india.png` load that caused `FileNotFoundError`.
2. Fixed a bug in the **Bihar** stackplot that previously plotted hardcoded placeholder values instead of the actual `bh_2014` and `bh_2023` values from the DataFrame.
3. Fixed label typos (`"Harayana"` → `"Haryana"`), added the missing state name to the Maharashtra chart title, added a clear ring legend (`Outer = 2014, Inner = 2023`) to Haryana's nested donut chart, and improved subplot contrast and spacing (`plt.tight_layout()`).
4. Verified `0` missing values and `0` duplicate rows, and added a summary pivot table showing 2014 vs. 2023 totals and percentage changes for all 9 states.

## 6. Key Observed Results (From the 18-Row Dataset)
- **Theft** accounts for the largest share of reported volume across all states in both years (e.g., Delhi Theft rose from `102,000` in 2014 to `280,000` in 2023; Maharashtra Theft rose from `65,000` to `95,000`).
- **Murder** declined from 2014 to 2023 in 5 of the 6 focus states (e.g., Bihar `3,403 → 2,800`, Maharashtra `2,670 → 2,200`, Andhra Pradesh `1,162 → 950`).
- **Kidnapping** rose substantially in Bihar (`2,157 → 12,000`), Karnataka (`258 → 4,000`), Haryana (`1,329 → 4,200`), and Maharashtra (`3,450 → 12,500`).

## 7. Limitations & Future Improvements
- **Snapshot limitation:** Contains only 2014 and 2023 (no intermediate annual series).
- **Population normalization:** Raw counts favor larger states; normalizing per 100,000 residents using official Census population data would enable fairer cross-state risk comparisons.
- **Scale visibility:** Adding a log-scale or dedicated small-multiples chart for lower-volume severe crimes (`Murder`, `Trafficking`) would prevent `Theft` from visually dominating y-axes.

## 8. How to Reproduce
```bash
# From the repository root:
jupyter notebook "Panda/Project of graphs.ipynb"
```
Or execute non-interactively via Anaconda Python:
```bash
python -m jupyter nbconvert --to notebook --execute --inplace "Panda/Project of graphs.ipynb"
```
