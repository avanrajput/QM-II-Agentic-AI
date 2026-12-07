"""
Core data validation, cleaning, financial reconciliation, diagnostic analytics,
what-if simulation, and goal-seeking logic for the e-commerce profitability app.

All functions operate strictly in memory on DataFrames passed by the caller.
No files are written to disk and no global/shared caches are used.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS: list[str] = [
    "Order_ID",
    "Order_Date",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Contribution_Profit_INR",
]

OPTIONAL_COLUMNS: list[str] = [
    "Order_Hour",
    "Delivery_Distance_km",
    "Return_Reason",
    "Customer_Rating",
]

NUMERIC_COLUMNS: list[str] = [
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Contribution_Profit_INR",
]

CITY_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
}


class DataValidationError(ValueError):
    """Raised when an uploaded CSV fails schema or content validation."""


@dataclass
class CleaningReport:
    raw_rows: int
    clean_rows: int
    duplicate_order_ids_removed: int
    invalid_dates_removed: int
    invalid_numeric_rows_removed: int
    city_aliases_standardized: int
    missing_ratings_count: int
    missing_return_reason_on_returns: int
    reconciliation_max_diff: float
    reconciliation_mismatch_rows: int
    notes: list[str]


@dataclass
class ScenarioParams:
    discount_cap_pct: float | None = None
    discount_shift_pp: float = 0.0
    return_reduction_pct: float = 0.0
    delivery_cost_change_pct: float = 0.0
    cogs_change_pct: float = 0.0
    return_handling_change_pct: float = 0.0
    price_elasticity: float = 0.0
    target_column: str | None = None
    target_value: str | None = None


def load_and_clean_csv(file_bytes: bytes) -> tuple[pd.DataFrame, CleaningReport]:
    """Parse raw CSV bytes in memory, validate schema, and clean data-quality issues."""
    if not file_bytes or not file_bytes.strip():
        raise DataValidationError("The uploaded file is empty. Please upload a non-empty CSV file.")

    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = file_bytes.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise DataValidationError(
                "Could not decode the file as UTF-8 or Latin-1 text. Please upload a valid CSV file."
            ) from exc

    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        raise DataValidationError(f"Unable to parse CSV file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DataValidationError("The CSV file contains no data rows.")

    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    raw_rows = len(df)
    notes: list[str] = []

    # Trim string columns
    str_cols = ["Order_ID", "City", "Category", "Product", "Sales_Channel", "Campaign", "Returned"]
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()

    # Standardize known city aliases (e.g., Bangalore -> Bengaluru)
    city_lower = df["City"].str.lower()
    alias_mask = city_lower.isin(CITY_ALIASES)
    city_aliases_standardized = int(alias_mask.sum())
    if city_aliases_standardized > 0:
        df.loc[alias_mask, "City"] = city_lower[alias_mask].map(CITY_ALIASES)
        notes.append(f"Standardized {city_aliases_standardized:,} city name alias(es) (e.g., Bangalore → Bengaluru).")

    # Deduplicate exact Order_IDs if present
    dup_count = int(df["Order_ID"].duplicated().sum())
    if dup_count > 0:
        df = df.drop_duplicates(subset=["Order_ID"], keep="first").copy()
        notes.append(f"Removed {dup_count:,} duplicate Order_ID row(s).")

    # Parse Order_Date
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_dates = int(df["Order_Date"].isna().sum())
    if invalid_dates > 0:
        df = df.dropna(subset=["Order_Date"]).copy()
        notes.append(f"Dropped {invalid_dates:,} row(s) with unparseable Order_Date.")
    if df.empty:
        raise DataValidationError("No valid rows remain after parsing Order_Date.")

    # Coerce numeric columns
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    invalid_num_mask = df[NUMERIC_COLUMNS].isna().any(axis=1)
    invalid_numeric_rows = int(invalid_num_mask.sum())
    if invalid_numeric_rows > 0:
        df = df.loc[~invalid_num_mask].copy()
        notes.append(f"Dropped {invalid_numeric_rows:,} row(s) with non-numeric or missing required numeric values.")
    if df.empty:
        raise DataValidationError("No valid rows remain after numeric validation.")

    # Optional numeric columns
    for col in ["Order_Hour", "Delivery_Distance_km", "Customer_Rating"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    if "Return_Reason" not in df.columns:
        df["Return_Reason"] = np.nan

    # Parse Returned flag
    ret_norm = df["Returned"].str.lower()
    valid_ret = ret_norm.isin(["yes", "no", "true", "false", "1", "0"])
    if not valid_ret.all():
        bad_vals = sorted(df.loc[~valid_ret, "Returned"].unique().tolist())[:5]
        raise DataValidationError(
            f"Invalid values in 'Returned' column: {bad_vals}. Expected Yes/No (or True/False, 1/0)."
        )
    df["Is_Returned"] = ret_norm.isin(["yes", "true", "1"])

    # Derived accounting & operational columns
    df["Product_Cost_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Retained_Net_Sales_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Expected_Profit_INR"] = (
        df["Retained_Net_Sales_INR"]
        - df["Product_Cost_INR"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )
    profit_diff = (df["Contribution_Profit_INR"] - df["Expected_Profit_INR"]).abs()
    reconciliation_max_diff = float(profit_diff.max())
    reconciliation_mismatch_rows = int((profit_diff > 0.05).sum())

    df["Is_Late"] = df["Actual_Delivery_Hours"] > df["Promised_Delivery_Hours"]
    df["Delivery_Delay_Hours"] = (df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]).clip(lower=0.0)
    df["Discount_Band"] = pd.cut(
        df["Discount_Pct"],
        bins=[-0.001, 10.0, 20.0, 30.0, 40.0, 100.0],
        labels=["0–10%", "10–20%", "20–30%", "30–40%", ">40%"],
    )

    missing_ratings = int(df["Customer_Rating"].isna().sum())
    missing_ret_reason = int((df["Is_Returned"] & df["Return_Reason"].isna()).sum())
    if missing_ratings > 0:
        notes.append(f"{missing_ratings:,} order(s) have no Customer_Rating (excluded from rating averages).")

    report = CleaningReport(
        raw_rows=raw_rows,
        clean_rows=len(df),
        duplicate_order_ids_removed=dup_count,
        invalid_dates_removed=invalid_dates,
        invalid_numeric_rows_removed=invalid_numeric_rows,
        city_aliases_standardized=city_aliases_standardized,
        missing_ratings_count=missing_ratings,
        missing_return_reason_on_returns=missing_ret_reason,
        reconciliation_max_diff=reconciliation_max_diff,
        reconciliation_mismatch_rows=reconciliation_mismatch_rows,
        notes=notes,
    )
    return df, report


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute overall financial and operational KPIs for a DataFrame."""
    if df.empty:
        return {
            "orders": 0,
            "units": 0.0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "net_sales": 0.0,
            "retained_sales": 0.0,
            "refunded_sales": 0.0,
            "product_cost": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "margin_net_pct": 0.0,
            "margin_retained_pct": 0.0,
            "return_rate_pct": 0.0,
            "late_delivery_pct": 0.0,
            "avg_discount_pct": 0.0,
            "avg_rating": np.nan,
            "unprofitable_orders_pct": 0.0,
            "loss_from_returns": 0.0,
        }

    gross_sales = float(df["Gross_Sales_INR"].sum())
    net_sales = float(df["Net_Sales_INR"].sum())
    retained_sales = float(df["Retained_Net_Sales_INR"].sum())
    refunded_sales = net_sales - retained_sales
    product_cost = float(df["Product_Cost_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    profit = float(df["Contribution_Profit_INR"].sum())
    margin_net = (profit / net_sales * 100.0) if net_sales > 0 else 0.0
    margin_ret = (profit / retained_sales * 100.0) if retained_sales > 0 else 0.0
    avg_rating = float(df["Customer_Rating"].mean()) if df["Customer_Rating"].notna().any() else np.nan

    return {
        "orders": int(len(df)),
        "units": float(df["Units"].sum()),
        "gross_sales": gross_sales,
        "discount_amount": gross_sales - net_sales,
        "net_sales": net_sales,
        "retained_sales": retained_sales,
        "refunded_sales": refunded_sales,
        "product_cost": product_cost,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "contribution_profit": profit,
        "margin_net_pct": margin_net,
        "margin_retained_pct": margin_ret,
        "return_rate_pct": float(df["Is_Returned"].mean() * 100.0),
        "late_delivery_pct": float(df["Is_Late"].mean() * 100.0),
        "avg_discount_pct": float(df["Discount_Pct"].mean()),
        "avg_rating": avg_rating,
        "unprofitable_orders_pct": float((df["Contribution_Profit_INR"] < 0).mean() * 100.0),
        "loss_from_returns": float(df.loc[df["Is_Returned"], "Contribution_Profit_INR"].sum()),
    }


def summarize_by_dimension(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate profitability and operational metrics by a categorical/binned dimension."""
    if df.empty:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, dropna=False, observed=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Retained_Sales_INR=("Retained_Net_Sales_INR", "sum"),
            Product_Cost_INR=("Product_Cost_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Delivery_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )
    grouped["Profit_Margin_Net_Pct"] = np.where(
        grouped["Net_Sales_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Net_Sales_INR"] * 100.0,
        0.0,
    )
    grouped["Profit_Margin_Retained_Pct"] = np.where(
        grouped["Retained_Sales_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Retained_Sales_INR"] * 100.0,
        0.0,
    )
    return grouped.sort_values("Contribution_Profit_INR", ascending=True).reset_index(drop=True)


def generate_management_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Compute data-driven managerial insights strictly from the provided DataFrame."""
    if df.empty:
        return []

    kpis = compute_kpis(df)
    insights: list[dict[str, str]] = []

    # 1. Return drag
    returned_df = df[df["Is_Returned"]]
    non_returned_df = df[~df["Is_Returned"]]
    if not returned_df.empty:
        ret_loss = float(returned_df["Contribution_Profit_INR"].sum())
        non_ret_profit = float(non_returned_df["Contribution_Profit_INR"].sum())
        top_reason = (
            returned_df["Return_Reason"].dropna().value_counts().index[0]
            if returned_df["Return_Reason"].notna().any()
            else "Unspecified"
        )
        insights.append({
            "title": "Product returns are a primary profit drain",
            "detail": (
                f"{kpis['return_rate_pct']:.1f}% of orders ({len(returned_df):,}) were returned, generating "
                f"₹{ret_loss:,.0f} in contribution profit compared to ₹{non_ret_profit:,.0f} from fulfilled orders. "
                f"The most frequent recorded return reason is '{top_reason}'."
            ),
        })

    # 2. Campaign profitability
    camp_df = summarize_by_dimension(df, "Campaign")
    if len(camp_df) > 1:
        worst_camp = camp_df.iloc[0]
        best_camp = camp_df.iloc[-1]
        insights.append({
            "title": f"Campaign performance varies sharply: '{worst_camp['Campaign']}' vs '{best_camp['Campaign']}'",
            "detail": (
                f"'{worst_camp['Campaign']}' yielded ₹{worst_camp['Contribution_Profit_INR']:,.0f} "
                f"({worst_camp['Profit_Margin_Net_Pct']:.1f}% net margin, avg discount {worst_camp['Avg_Discount_Pct']:.1f}%, "
                f"return rate {worst_camp['Return_Rate_Pct']:.1f}%), whereas '{best_camp['Campaign']}' delivered "
                f"₹{best_camp['Contribution_Profit_INR']:,.0f} ({best_camp['Profit_Margin_Net_Pct']:.1f}% net margin)."
            ),
        })

    # 3. Category & high-return / low-margin hotspots
    cat_df = summarize_by_dimension(df, "Category")
    if not cat_df.empty:
        highest_ret_cat = cat_df.sort_values("Return_Rate_Pct", ascending=False).iloc[0]
        lowest_margin_cat = cat_df.sort_values("Profit_Margin_Net_Pct", ascending=True).iloc[0]
        insights.append({
            "title": f"Category spotlight: '{highest_ret_cat['Category']}' return rate & '{lowest_margin_cat['Category']}' margin",
            "detail": (
                f"'{highest_ret_cat['Category']}' has the highest return rate at {highest_ret_cat['Return_Rate_Pct']:.1f}%. "
                f"'{lowest_margin_cat['Category']}' has the lowest net profit margin at {lowest_margin_cat['Profit_Margin_Net_Pct']:.1f}% "
                f"(₹{lowest_margin_cat['Contribution_Profit_INR']:,.0f} profit on ₹{lowest_margin_cat['Net_Sales_INR']:,.0f} net sales)."
            ),
        })

    # 4. Deep discount band erosion
    disc_df = summarize_by_dimension(df, "Discount_Band")
    high_disc = disc_df[disc_df["Discount_Band"] == ">40%"]
    if not high_disc.empty and high_disc.iloc[0]["Orders"] > 0:
        row = high_disc.iloc[0]
        insights.append({
            "title": "Heavy discounting (>40%) erodes unit economics",
            "detail": (
                f"Orders discounted >40% ({int(row['Orders']):,} orders) produced ₹{row['Contribution_Profit_INR']:,.0f} "
                f"in contribution profit ({row['Profit_Margin_Net_Pct']:.1f}% net margin) with a {row['Return_Rate_Pct']:.1f}% return rate."
            ),
        })

    # 5. Delivery SLA & channel comparison
    late_df = df[df["Is_Late"]]
    ontime_df = df[~df["Is_Late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = float(late_df["Is_Returned"].mean() * 100.0)
        ontime_ret = float(ontime_df["Is_Returned"].mean() * 100.0)
        late_rat = float(late_df["Customer_Rating"].mean()) if late_df["Customer_Rating"].notna().any() else np.nan
        ontime_rat = float(ontime_df["Customer_Rating"].mean()) if ontime_df["Customer_Rating"].notna().any() else np.nan
        rating_txt = (
            f" and lower customer ratings ({late_rat:.2f} vs {ontime_rat:.2f})"
            if not np.isnan(late_rat) and not np.isnan(ontime_rat)
            else ""
        )
        insights.append({
            "title": "Late deliveries coincide with higher returns and weaker ratings",
            "detail": (
                f"{kpis['late_delivery_pct']:.1f}% of orders missed their promised delivery window. "
                f"Late orders had a {late_ret:.1f}% return rate vs {ontime_ret:.1f}% for on-time orders{rating_txt}."
            ),
        })

    return insights


def simulate_scenario(df: pd.DataFrame, params: ScenarioParams) -> dict[str, Any]:
    """
    Simulate an operational/pricing scenario on df.

    Guarantees exact baseline reproduction when all ScenarioParams are at neutral defaults.
    Accounts for interactions without double-counting:
    - Discount cap/shift updates Net_Sales from Gross_Sales (clamped to [0, 100]%).
    - Optional price elasticity adjusts effective order volume when average discount changes.
    - Return-rate reduction recovers Retained_Net_Sales (at the *new* Net_Sales) and avoids
      Return_Handling_Cost on eliminated returns, while keeping COGS & Delivery_Cost incurred.
    - Cost changes scale remaining expected COGS, Delivery_Cost, and Return_Handling_Cost.
    """
    if df.empty:
        empty_kpis = compute_kpis(df)
        return {"baseline": empty_kpis, "scenario": empty_kpis, "affected_orders": 0}

    baseline = compute_kpis(df)

    is_neutral = (
        (params.discount_cap_pct is None or params.discount_cap_pct >= float(df["Discount_Pct"].max()))
        and params.discount_shift_pp == 0.0
        and params.return_reduction_pct == 0.0
        and params.delivery_cost_change_pct == 0.0
        and params.cogs_change_pct == 0.0
        and params.return_handling_change_pct == 0.0
    )
    if is_neutral:
        return {"baseline": baseline, "scenario": dict(baseline), "affected_orders": 0}

    # Determine target mask
    if params.target_column and params.target_value and params.target_column in df.columns:
        mask = (df[params.target_column].astype(str) == str(params.target_value)).to_numpy()
    else:
        mask = np.ones(len(df), dtype=bool)

    affected_orders = int(mask.sum())

    orig_disc = df["Discount_Pct"].to_numpy(dtype=float)
    gross = df["Gross_Sales_INR"].to_numpy(dtype=float)
    orig_net = df["Net_Sales_INR"].to_numpy(dtype=float)
    orig_cogs = df["Product_Cost_INR"].to_numpy(dtype=float)
    orig_deliv = df["Delivery_Cost_INR"].to_numpy(dtype=float)
    orig_ret_cost = df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    is_ret = df["Is_Returned"].to_numpy(dtype=bool)
    units = df["Units"].to_numpy(dtype=float)

    # 1. Discount adjustment (only alter orders where discount actually changes)
    new_disc = orig_disc.copy()
    if params.discount_shift_pp != 0.0:
        new_disc[mask] = np.clip(new_disc[mask] + params.discount_shift_pp, 0.0, 100.0)
    if params.discount_cap_pct is not None:
        new_disc[mask] = np.minimum(new_disc[mask], float(params.discount_cap_pct))

    disc_changed = np.abs(new_disc - orig_disc) > 1e-9
    # Preserve exact Net_Sales when discount is unchanged; otherwise scale via (1 - new_disc/100)/(1 - orig_disc/100)
    # fallback to Gross_Sales*(1 - new_disc/100) if orig_disc >= 100
    new_net = orig_net.copy()
    safe_denom = np.where(orig_disc < 99.9, 1.0 - orig_disc / 100.0, 1.0)
    ratio_net = np.where(
        orig_disc < 99.9,
        orig_net * (1.0 - new_disc / 100.0) / safe_denom,
        gross * (1.0 - new_disc / 100.0),
    )
    new_net = np.where(disc_changed, ratio_net, orig_net)

    # 2. Optional price elasticity volume multiplier on affected orders
    vol_mult = np.ones(len(df), dtype=float)
    if params.price_elasticity != 0.0 and disc_changed.any():
        price_ratio = np.where(orig_net > 0, new_net / orig_net, 1.0)
        pct_price_change = price_ratio - 1.0
        vol_mult = np.where(
            disc_changed,
            np.clip(1.0 + params.price_elasticity * pct_price_change, 0.1, 3.0),
            1.0,
        )

    # 3. Return rate reduction (only on currently returned orders within mask)
    ret_factor = np.ones(len(df), dtype=float)
    if params.return_reduction_pct != 0.0:
        ret_factor[mask] = np.clip(1.0 - params.return_reduction_pct / 100.0, 0.0, 1.0)

    # Effective return indicator per order (probabilistic/expected)
    eff_is_ret = np.where(is_ret, ret_factor, 0.0)

    # 4. Scaled revenue & costs (with volume multiplier)
    scen_gross = gross * vol_mult
    scen_net = new_net * vol_mult
    scen_retained = scen_net * (1.0 - eff_is_ret)

    cogs_mult = np.where(mask, 1.0 + params.cogs_change_pct / 100.0, 1.0)
    deliv_mult = np.where(mask, 1.0 + params.delivery_cost_change_pct / 100.0, 1.0)
    ret_cost_mult = np.where(mask, 1.0 + params.return_handling_change_pct / 100.0, 1.0)

    scen_cogs = orig_cogs * vol_mult * cogs_mult
    scen_deliv = orig_deliv * vol_mult * deliv_mult
    # Return handling cost scales with remaining expected returns (eff_is_ret) to avoid double-counting
    scen_ret_cost = orig_ret_cost * vol_mult * ret_factor * ret_cost_mult

    # Also account for any residual reconciliation difference in baseline (0 in clean data)
    # By computing delta from expected profit if needed, or directly:
    scen_profit = scen_retained - scen_cogs - scen_deliv - scen_ret_cost
    # Preserve exact baseline if there was a tiny rounding residual on untouched orders
    if not disc_changed.any() and params.return_reduction_pct == 0.0 and params.cogs_change_pct == 0.0 and params.delivery_cost_change_pct == 0.0 and params.return_handling_change_pct == 0.0:
        scen_profit = df["Contribution_Profit_INR"].to_numpy(dtype=float)

    total_orders = float((vol_mult).sum())
    total_units = float((units * vol_mult).sum())
    total_gross = float(scen_gross.sum())
    total_net = float(scen_net.sum())
    total_retained = float(scen_retained.sum())
    total_cogs = float(scen_cogs.sum())
    total_deliv = float(scen_deliv.sum())
    total_ret_cost = float(scen_ret_cost.sum())
    total_profit = float(scen_profit.sum())

    scen_kpis = {
        "orders": total_orders,
        "units": total_units,
        "gross_sales": total_gross,
        "discount_amount": total_gross - total_net,
        "net_sales": total_net,
        "retained_sales": total_retained,
        "refunded_sales": total_net - total_retained,
        "product_cost": total_cogs,
        "delivery_cost": total_deliv,
        "return_handling_cost": total_ret_cost,
        "contribution_profit": total_profit,
        "margin_net_pct": (total_profit / total_net * 100.0) if total_net > 0 else 0.0,
        "margin_retained_pct": (total_profit / total_retained * 100.0) if total_retained > 0 else 0.0,
        "return_rate_pct": float((eff_is_ret * vol_mult).sum() / total_orders * 100.0) if total_orders > 0 else 0.0,
        "late_delivery_pct": baseline["late_delivery_pct"],
        "avg_discount_pct": float((new_disc * vol_mult).sum() / total_orders) if total_orders > 0 else 0.0,
        "avg_rating": baseline["avg_rating"],
        "unprofitable_orders_pct": float(((scen_profit < 0) * vol_mult).sum() / total_orders * 100.0) if total_orders > 0 else 0.0,
        "loss_from_returns": float((scen_profit * eff_is_ret).sum()),
    }
    return {"baseline": baseline, "scenario": scen_kpis, "affected_orders": affected_orders}


def solve_goal_seek(
    df: pd.DataFrame,
    metric: str,
    target_value: float,
    bounds: dict[str, tuple[float, float]] | None = None,
    price_elasticity: float = 0.0,
    target_column: str | None = None,
    target_value_filter: str | None = None,
) -> dict[str, Any]:
    """
    Find feasible operational/pricing changes to hit a target profit or margin.

    metric: 'contribution_profit' | 'margin_net_pct' | 'margin_retained_pct'
    Returns status in {'already_met', 'solution_found', 'proven_unattainable', 'search_not_found'}.
    """
    if df.empty:
        return {"status": "proven_unattainable", "message": "No orders in the current selection."}

    default_bounds = {
        "discount_cap_pct": (15.0, float(max(df["Discount_Pct"].max(), 15.0))),
        "return_reduction_pct": (0.0, 60.0),
        "delivery_cost_change_pct": (-25.0, 0.0),
        "cogs_change_pct": (-15.0, 0.0),
    }
    if bounds:
        default_bounds.update(bounds)

    base = compute_kpis(df)
    current_val = float(base[metric])

    if current_val >= target_value:
        return {
            "status": "already_met",
            "current_value": current_val,
            "target_value": target_value,
            "max_achievable": current_val,
            "params": ScenarioParams(),
            "simulation": {"baseline": base, "scenario": base},
            "message": f"Current baseline ({current_val:,.2f}) already meets or exceeds the target ({target_value:,.2f}).",
        }

    # Evaluate upper bound (most aggressive allowed improvement) to test attainability
    max_params = ScenarioParams(
        discount_cap_pct=default_bounds["discount_cap_pct"][0],
        return_reduction_pct=default_bounds["return_reduction_pct"][1],
        delivery_cost_change_pct=default_bounds["delivery_cost_change_pct"][0],
        cogs_change_pct=default_bounds["cogs_change_pct"][0],
        price_elasticity=price_elasticity,
        target_column=target_column,
        target_value=target_value_filter,
    )
    max_sim = simulate_scenario(df, max_params)
    max_val = float(max_sim["scenario"][metric])

    if max_val < target_value:
        return {
            "status": "proven_unattainable",
            "current_value": current_val,
            "target_value": target_value,
            "max_achievable": max_val,
            "params": max_params,
            "simulation": max_sim,
            "message": (
                f"Target ({target_value:,.2f}) exceeds the maximum achievable value ({max_val:,.2f}) "
                f"within the configured intervention limits."
            ),
        }

    # Try proportional scaling along the multi-lever path t in [0, 1] using bisection
    cap_hi = float(df["Discount_Pct"].max())
    cap_lo = default_bounds["discount_cap_pct"][0]
    ret_hi = default_bounds["return_reduction_pct"][1]
    deliv_lo = default_bounds["delivery_cost_change_pct"][0]
    cogs_lo = default_bounds["cogs_change_pct"][0]

    def eval_t(t: float) -> tuple[float, ScenarioParams, dict[str, Any]]:
        p = ScenarioParams(
            discount_cap_pct=cap_hi - t * max(cap_hi - cap_lo, 0.0),
            return_reduction_pct=t * ret_hi,
            delivery_cost_change_pct=t * deliv_lo,
            cogs_change_pct=t * cogs_lo,
            price_elasticity=price_elasticity,
            target_column=target_column,
            target_value=target_value_filter,
        )
        sim = simulate_scenario(df, p)
        return float(sim["scenario"][metric]), p, sim

    lo, hi = 0.0, 1.0
    best_p, best_sim, best_val = max_params, max_sim, max_val
    for _ in range(32):
        mid = (lo + hi) / 2.0
        val, p, sim = eval_t(mid)
        if val >= target_value:
            best_p, best_sim, best_val = p, sim, val
            hi = mid
        else:
            lo = mid

    if best_val >= target_value - 1e-6:
        return {
            "status": "solution_found",
            "current_value": current_val,
            "target_value": target_value,
            "achieved_value": best_val,
            "max_achievable": max_val,
            "params": best_p,
            "simulation": best_sim,
            "message": f"Feasible balanced intervention plan found achieving {best_val:,.2f}.",
        }

    return {
        "status": "search_not_found",
        "current_value": current_val,
        "target_value": target_value,
        "max_achievable": max_val,
        "params": max_params,
        "simulation": max_sim,
        "message": "The search did not converge to an exact solution within tolerance; try adjusting bounds.",
    }


def rank_interventions(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate and rank standardized potential management interventions on the current dataset."""
    if df.empty:
        return pd.DataFrame()

    base = compute_kpis(df)
    candidates: list[tuple[str, str, ScenarioParams]] = [
        (
            "Reduce return rate by 25% (focus on top-return categories & quality/sizing)",
            "Return Management",
            ScenarioParams(return_reduction_pct=25.0),
        ),
        (
            "Cap maximum order discount at 30%",
            "Pricing & Promotions",
            ScenarioParams(discount_cap_pct=30.0),
        ),
        (
            "Cap maximum order discount at 25%",
            "Pricing & Promotions",
            ScenarioParams(discount_cap_pct=25.0),
        ),
        (
            "Reduce delivery cost per order by 10%",
            "Logistics & Fulfillment",
            ScenarioParams(delivery_cost_change_pct=-10.0),
        ),
        (
            "Negotiate 5% reduction in unit product cost (COGS)",
            "Procurement & Sourcing",
            ScenarioParams(cogs_change_pct=-5.0),
        ),
        (
            "Reduce return handling cost by 20%",
            "Reverse Logistics",
            ScenarioParams(return_handling_change_pct=-20.0),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, lever, params in candidates:
        sim = simulate_scenario(df, params)["scenario"]
        profit_delta = sim["contribution_profit"] - base["contribution_profit"]
        margin_delta = sim["margin_net_pct"] - base["margin_net_pct"]
        rows.append(
            {
                "Intervention": name,
                "Lever": lever,
                "Estimated_Profit_Gain_INR": profit_delta,
                "Estimated_New_Profit_INR": sim["contribution_profit"],
                "Margin_Gain_pp": margin_delta,
                "Estimated_New_Net_Margin_Pct": sim["margin_net_pct"],
            }
        )

    out = pd.DataFrame(rows).sort_values("Estimated_Profit_Gain_INR", ascending=False).reset_index(drop=True)
    out.insert(0, "Priority", range(1, len(out) + 1))
    return out
