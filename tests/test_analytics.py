import io
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from analytics import (
    DataValidationError,
    ScenarioParams,
    compute_kpis,
    generate_management_insights,
    load_and_clean_csv,
    rank_interventions,
    simulate_scenario,
    solve_goal_seek,
    summarize_by_dimension,
)


def _sample_csv_bytes(modified: bool = False) -> bytes:
    if not modified:
        rows = [
            {
                "Order_ID": "T001",
                "Order_Date": "2025-10-01",
                "Order_Hour": 10,
                "City": "Bangalore",
                "Category": "Fashion",
                "Product": "Sneakers",
                "Sales_Channel": "App",
                "Campaign": "MegaFest",
                "Units": 1,
                "List_Price_INR": 2000,
                "Discount_Pct": 50.0,
                "Gross_Sales_INR": 2000,
                "Net_Sales_INR": 1000.0,
                "Unit_Cost_INR": 800.0,
                "Delivery_Cost_INR": 100.0,
                "Return_Handling_Cost_INR": 120.0,
                "Delivery_Distance_km": 5.0,
                "Promised_Delivery_Hours": 24,
                "Actual_Delivery_Hours": 36.0,
                "Returned": "Yes",
                "Return_Reason": "Size/Fit",
                "Customer_Rating": 2.0,
                "Contribution_Profit_INR": -1020.0,
            },
            {
                "Order_ID": "T002",
                "Order_Date": "2025-10-02",
                "Order_Hour": 14,
                "City": "Bengaluru",
                "Category": "Beauty",
                "Product": "Perfume",
                "Sales_Channel": "Website",
                "Campaign": "No Campaign",
                "Units": 2,
                "List_Price_INR": 1500,
                "Discount_Pct": 10.0,
                "Gross_Sales_INR": 3000,
                "Net_Sales_INR": 2700.0,
                "Unit_Cost_INR": 600.0,
                "Delivery_Cost_INR": 80.0,
                "Return_Handling_Cost_INR": 0.0,
                "Delivery_Distance_km": 3.0,
                "Promised_Delivery_Hours": 36,
                "Actual_Delivery_Hours": 30.0,
                "Returned": "No",
                "Return_Reason": "",
                "Customer_Rating": 4.8,
                "Contribution_Profit_INR": 1420.0,
            },
            {
                "Order_ID": "T003",
                "Order_Date": "2025-10-03",
                "Order_Hour": 18,
                "City": "Mumbai",
                "Category": "Electronics",
                "Product": "Earbuds",
                "Sales_Channel": "Marketplace",
                "Campaign": "Flash Deal",
                "Units": 1,
                "List_Price_INR": 2500,
                "Discount_Pct": 20.0,
                "Gross_Sales_INR": 2500,
                "Net_Sales_INR": 2000.0,
                "Unit_Cost_INR": 1100.0,
                "Delivery_Cost_INR": 90.0,
                "Return_Handling_Cost_INR": 0.0,
                "Delivery_Distance_km": 6.0,
                "Promised_Delivery_Hours": 24,
                "Actual_Delivery_Hours": 22.0,
                "Returned": "No",
                "Return_Reason": "",
                "Customer_Rating": 4.5,
                "Contribution_Profit_INR": 810.0,
            },
        ]
    else:
        rows = [
            {
                "Order_ID": "M001",
                "Order_Date": "2026-01-10",
                "City": "Pune",
                "Category": "Books",
                "Product": "Novel",
                "Sales_Channel": "Website",
                "Campaign": "Winter Read",
                "Units": 3,
                "List_Price_INR": 500,
                "Discount_Pct": 0.0,
                "Gross_Sales_INR": 1500,
                "Net_Sales_INR": 1500.0,
                "Unit_Cost_INR": 200.0,
                "Delivery_Cost_INR": 50.0,
                "Return_Handling_Cost_INR": 0.0,
                "Promised_Delivery_Hours": 48,
                "Actual_Delivery_Hours": 24.0,
                "Returned": "No",
                "Contribution_Profit_INR": 850.0,
            },
            {
                "Order_ID": "M002",
                "Order_Date": "2026-01-11",
                "City": "Delhi",
                "Category": "Books",
                "Product": "Textbook",
                "Sales_Channel": "App",
                "Campaign": "Winter Read",
                "Units": 1,
                "List_Price_INR": 1000,
                "Discount_Pct": 10.0,
                "Gross_Sales_INR": 1000,
                "Net_Sales_INR": 900.0,
                "Unit_Cost_INR": 400.0,
                "Delivery_Cost_INR": 60.0,
                "Return_Handling_Cost_INR": 80.0,
                "Promised_Delivery_Hours": 24,
                "Actual_Delivery_Hours": 40.0,
                "Returned": "Yes",
                "Return_Reason": "Damaged",
                "Contribution_Profit_INR": -540.0,
            },
        ]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_load_and_clean_csv_standardizes_city_and_reconciles():
    df, report = load_and_clean_csv(_sample_csv_bytes())
    assert report.raw_rows == 3
    assert report.clean_rows == 3
    assert report.city_aliases_standardized == 1
    assert set(df["City"].unique()) == {"Bengaluru", "Mumbai"}
    assert report.reconciliation_mismatch_rows == 0
    assert report.reconciliation_max_diff < 1e-6


def test_invalid_files_raise_meaningful_errors():
    with pytest.raises(DataValidationError, match="empty"):
        load_and_clean_csv(b"")

    with pytest.raises(DataValidationError, match="Missing required column"):
        load_and_clean_csv(b"Order_ID,City\n1,Mumbai\n")

    bad_ret = _sample_csv_bytes().replace(b",Yes,", b",Maybe,")
    with pytest.raises(DataValidationError, match="Invalid values in 'Returned'"):
        load_and_clean_csv(bad_ret)


def test_baseline_scenario_reproduces_exact_kpis():
    df, _ = load_and_clean_csv(_sample_csv_bytes())
    base = compute_kpis(df)
    sim = simulate_scenario(df, ScenarioParams())
    assert sim["scenario"]["contribution_profit"] == pytest.approx(base["contribution_profit"])
    assert sim["scenario"]["net_sales"] == pytest.approx(base["net_sales"])
    assert sim["scenario"]["margin_net_pct"] == pytest.approx(base["margin_net_pct"])
    assert sim["scenario"]["return_rate_pct"] == pytest.approx(base["return_rate_pct"])


def test_scenario_interactions_no_double_counting():
    df, _ = load_and_clean_csv(_sample_csv_bytes())
    # T001 has Gross=2000, Disc=50% -> Net=1000, Returned=Yes, COGS=800, Deliv=100, RetCost=120 -> Profit=-1020
    # Cap discount at 25% (new Net=1500) + 100% return reduction (retains 1500, avoids 120 ret cost):
    # T001 new profit = 1500 - 800 - 100 - 0 = +600 (gain = +1620)
    # T002 (10% disc, not returned) and T003 (20% disc, not returned) unaffected -> 1420 + 810 = 2230
    # Total new profit = 600 + 2230 = 2830
    sim = simulate_scenario(
        df,
        ScenarioParams(discount_cap_pct=25.0, return_reduction_pct=100.0, return_handling_change_pct=-50.0),
    )
    assert sim["scenario"]["contribution_profit"] == pytest.approx(2830.0)
    assert sim["scenario"]["return_handling_cost"] == pytest.approx(0.0)


def test_goal_seek_statuses():
    df, _ = load_and_clean_csv(_sample_csv_bytes())
    base = compute_kpis(df)

    met = solve_goal_seek(df, metric="contribution_profit", target_value=base["contribution_profit"])
    assert met["status"] == "already_met"

    sol = solve_goal_seek(df, metric="contribution_profit", target_value=base["contribution_profit"] + 400.0)
    assert sol["status"] == "solution_found"
    assert sol["simulation"]["scenario"]["contribution_profit"] >= base["contribution_profit"] + 400.0 - 1e-4

    unattainable = solve_goal_seek(df, metric="margin_net_pct", target_value=95.0)
    assert unattainable["status"] == "proven_unattainable"


def test_modified_dataset_computes_dynamic_insights_and_rankings():
    df, _ = load_and_clean_csv(_sample_csv_bytes(modified=True))
    insights = generate_management_insights(df)
    joined = " ".join(i["title"] + " " + i["detail"] for i in insights)
    assert "Books" in joined
    assert "Damaged" in joined
    ranked = rank_interventions(df)
    assert not ranked.empty
    assert ranked.iloc[0]["Priority"] == 1


def test_empty_dataframe_handling():
    df, _ = load_and_clean_csv(_sample_csv_bytes())
    empty_df = df.iloc[0:0]
    kpis = compute_kpis(empty_df)
    assert kpis["orders"] == 0
    assert kpis["contribution_profit"] == 0.0
    assert summarize_by_dimension(empty_df, "Category").empty
    assert generate_management_insights(empty_df) == []


def test_streamlit_app_landing_and_session_isolation():
    at1 = AppTest.from_file("../app.py")
    at1.run(timeout=15)
    assert not at1.exception
    assert any("public classroom application" in w.value.lower() for w in at1.warning)
    assert any("upload a compatible" in i.value.lower() for i in at1.info)

    at2 = AppTest.from_file("../app.py")
    at2.run(timeout=15)
    assert not at2.exception
    assert "ds_df" not in at2.session_state
