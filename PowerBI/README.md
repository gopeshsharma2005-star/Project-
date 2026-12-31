# Power BI Business Intelligence Dashboards

This folder contains two interactive Microsoft Power BI (`.pbix`) portfolio projects analyzing Indian automotive sales (**Tata Motors**) and telecom service performance (**Airtel**).

> **Integrity Notice:** Both original `.pbix` binary files are preserved **completely untouched**. The tables, fields, and visual inventories documented below were verified directly from the internal report layout metadata inside each `.pbix` file — no KPI figures or business results have been fabricated.

---

## Project 1: Tata Motors Multi-Segment Sales Analysis (`TATA.pbix`)

### 1. Business Problem
An automotive manufacturer operating across **Electric**, **Passenger**, and **Commercial** vehicle divisions needs a unified executive dashboard to compare regional demand, revenue, discounting impact, operating costs, and profit margins across Indian states and time periods.

### 2. Project Objective
Build a multi-page interactive Power BI report that allows business stakeholders to filter by vehicle segment, state, and date hierarchy (`Year / Quarter / Month`) to inspect sales volume, discounting trade-offs, and profitability.

### 3. Dataset Structure (Verified from `.pbix` Model)
Contains three segment tables:
- **`Electric Vehicles`** (`Month_Year`, `State`, `Units_Sold`, `Avg_Unit_Price_INR`, `Gross_Sales_INR`, `Discount_Amount_INR`, `Net_Sales_INR`, `Operating_Cost_INR`, `Net_Profit_INR`, `Profit_Margin_Pct`)
- **`Passenger Vehicles`** (`Country`, `Month_Year`, `State`, `Units_Sold`, `Gross_Sales_INR`, `Discount_Amount_INR`, `Net_Sales_INR`, `Operating_Cost_INR`, `Net_Profit_INR`, `Profit_Margin_Pct`)
- **`Commercial Vehicles`** (`Month_Year`, `State`, `Units_Sold`, `Avg_Unit_Price_INR`, `Gross_Sales_INR`, `Discount_Amount_INR`, `Net_Sales_INR`, `Operating_Cost_INR`, `Net_Profit_INR`, `Profit_Margin_Pct`, `Stock_Close_INR`)

### 4. Report Pages & Visual Design (3 Pages, 38 Visuals)
- **Page 1 — `ELECTRIC` (14 visuals):** 4 KPI cards, 2 list slicers, Donut chart, Treemap (*Discount vs. Avg Unit Price vs. Net Profit vs. Cost*), Filled Map (state-level), Line chart (*Net Profit & Net Sales*), Bar chart (*Discount vs. Unit Price*), and Ribbon chart (*Net Profit vs. Gross Sales vs. Operating Cost*).
- **Page 2 — `PASSENGER` (13 visuals):** 3 KPI cards, 2 slicers, 2 Pie charts (*Net Profit & Net Sales by State*), Gauge (*Profit Margin*), Filled Map, Waterfall chart (*Profit Sales vs. Discount*), and Ribbon chart (*Discount vs. Cost*).
- **Page 3 — `COMMERCIAL` (11 visuals):** 2 KPI cards, 2 slicers, Decomposition Tree (interactive root-cause drilldown), Line & Clustered Column Combo chart (*Costing vs. Sales & Profit*), Pie chart (*Units Sold by State*), Area chart (*Stock Closing*), and Stacked Area chart (*Discount vs. Net Sales vs. Profit*).

---

## Project 2: Airtel Telecom Service & Financial Analysis (`airtell.pbix`)

### 1. Business Problem
Telecom operators must simultaneously monitor top-line revenue, operating expenses, customer churn, 4G/5G adoption, data traffic growth, workforce productivity, and stock performance to spot retention and margin pressures early.

### 2. Project Objective
Design a single-page executive overview dashboard tracking Airtel's financial health, subscriber churn, network data traffic, and stock price range across financial years and months.

### 3. Dataset Structure (Verified from `.pbix` Model)
Single analytical table **`airtel refining data`** containing:
- Time dimensions: `financial_year`, `record_date` (with Year/Quarter/Month/Day hierarchy), `record_month`
- Financial metrics: `revenue`, `net_profit`, `lowest_net_profit`, `operating_exp`, `revenue_per_employee`, `stock_price`, `highest_stock_price`
- Telecom & HR metrics: `customers_4g_5g`, `data_traffic`, `churn_rate`, `avg_churn`, `monthly_new_hires`

### 4. Report Page & Visual Design (1 Page, 14 Visuals)
- **Page 1 — `Airtel Data Analysis`:** Custom themed layout with 4 KPI cards, 2 slicers, Area chart (*Lowest vs. Highest Stock Price Over the Year*), Stacked Area chart (*Total Churn vs. Avg Churn*), Waterfall chart (*Revenue Per Employee*), Pie chart (*Customers Using 4G/5G*), 100% Stacked Column chart (*Stock Prices Over Month*), and Column chart (*Data Traffic Over Financial Year*).

---

## Tools & Libraries
- **Microsoft Power BI Desktop** (Data Modeling, DAX/Implicit Aggregations, Interactive Slicers, Custom Themes, Map & Decomposition Tree Visuals)

## Limitations & Future Improvements
1. **Static Previews for GitHub Reviewers:** GitHub cannot render `.pbix` files natively in the browser. Export high-resolution PNG screenshots of each page from Power BI Desktop and place them in `PowerBI/screenshots/` to embed visual previews directly in this README.
2. **Minor Label Cleanup (Next Power BI Desktop Edit):** Fix a few minor chart title typos inside the `.pbix` files (`"Disount"` → `"Discount"`, `"Costting"` → `"Costing"` in `TATA.pbix`, and verify card labels in `airtell.pbix`), and ensure percentage/rate fields (`Profit_Margin_Pct`, `churn_rate`) use explicit DAX averages/weighted ratios rather than `Sum()` aggregations.
3. **Star Schema Modeling:** Consider adding a shared `Calendar` dimension table and `State` lookup table to enable cross-page filtering across Electric, Passenger, and Commercial tabs in `TATA.pbix`.

## How to Open & Explore Locally
1. Install [Microsoft Power BI Desktop](https://powerbi.microsoft.com/desktop/) (free on Windows 11).
2. Double-click [`TATA.pbix`](./TATA.pbix) or [`airtell.pbix`](./airtell.pbix).
3. Use the interactive slicers and click any state/bar/segment to cross-filter all visuals dynamically.
