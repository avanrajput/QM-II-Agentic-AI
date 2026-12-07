# E-Commerce Profitability Decision-Support Application

An interactive management decision-support web application built with **Python**, **Streamlit**, **pandas**, **NumPy**, and **Plotly** to diagnose e-commerce profitability drivers, reconcile order-level unit economics, run what-if sensitivity scenarios, and solve goal-seeking profitability targets.

## Key Features

- **In-Memory, Session-Isolated CSV Upload:** Accepts any compatible CSV regardless of filename, validates required columns and data types, standardizes known city aliases (e.g., `Bangalore` → `Bengaluru`), and keeps all data strictly in server memory per session.
- **Descriptive & Diagnostic Analytics:** Executive KPIs, revenue-to-profit waterfall bridge, daily trends, segment breakdowns (Category, Campaign, Product, Sales Channel, City, Discount Bands), delivery SLA impact, return reasons, and dynamically computed **Management Insights**.
- **Financial Reconciliation:** Explicitly reconciles `Gross_Sales_INR`, `Discount_Pct`, `Net_Sales_INR`, `Retained_Net_Sales_INR`, `Product_Cost_INR` (`Units × Unit_Cost_INR`), `Delivery_Cost_INR`, `Return_Handling_Cost_INR`, and `Contribution_Profit_INR`.
- **What-If & Goal-Seeking Solver:** Simulates discount caps, discount shifts, return-rate reductions, delivery cost changes, COGS changes, return handling cost changes, and optional price elasticity—accounting for interactions without double-counting—plus a goal-seeking solver that distinguishes achievable targets from targets proven unattainable within stated limits.

## Local Setup & Execution

### Prerequisites
- **Python 3.12** (recorded in `.python-version`)

### 1. Create and verify the virtual environment
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run the application locally
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Then open `http://localhost:8501` in your browser and upload a compatible orders CSV file.

### 3. Run automated tests
```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Cloud Deployment (Streamlit Community Cloud)
1. Push `app.py`, `analytics.py`, `requirements.txt`, `.python-version`, `.gitignore`, and `README.md` to GitHub (ensure datasets such as `orders.csv` remain excluded by `.gitignore`).
2. In Streamlit Community Cloud, create a new app pointing to your repository, branch `main`, and main file `app.py` (Python 3.12 will be picked up from `.python-version`).
3. Users upload their own CSV directly in the browser; do not upload confidential or personal data to a public classroom deployment.
