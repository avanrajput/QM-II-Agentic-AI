"""
Management Decision-Support Application for E-Commerce Profitability Analysis.

Processes uploaded CSV datasets strictly in server memory per session.
"""

from __future__ import annotations

import hashlib
import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    CleaningReport,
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


st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "primary": "#2563EB",
    "primary_dark": "#1E3A8A",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "coral": "#EF4444",
    "slate": "#475569",
    "grid": "#E2E8F0",
    "text": "#0F172A",
}
MARGIN_SCALE = [PALETTE["coral"], PALETTE["amber"], PALETTE["emerald"]]


def _inject_custom_css() -> None:
    """Apply cohesive executive styling for cards, tabs, and header banner."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.10);
        }
        .hero-banner h1 {
            color: #FFFFFF;
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.01em;
        }
        .hero-banner p {
            color: #DBEAFE;
            font-size: 0.92rem;
            margin: 0;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            color: #475569;
            font-weight: 600;
            font-size: 0.82rem;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A;
            font-weight: 700;
        }
        [data-baseweb="tab-list"] {
            gap: 0.4rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.25rem;
        }
        [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 1rem;
            font-weight: 600;
            color: #475569;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            color: #2563EB !important;
            background-color: #EFF6FF;
        }
        .insight-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .insight-card strong {
            color: #0F172A;
            display: block;
            margin-bottom: 0.25rem;
        }
        .insight-card span {
            color: #334155;
            font-size: 0.93rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _apply_chart_theme(fig: go.Figure, height: int = 400) -> go.Figure:
    """Standardize Plotly layout to match the application's slate/indigo palette."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=PALETTE["text"], size=12),
        title_font=dict(color=PALETTE["text"], size=15),
        margin=dict(l=20, r=20, t=44, b=36),
        xaxis=dict(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"]),
        yaxis=dict(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _clear_dataset_state() -> None:
    """Clear all uploaded dataset, filter, and scenario keys from session_state."""
    for key in list(st.session_state.keys()):
        if key.startswith(("ds_", "flt_", "scen_", "goal_")):
            del st.session_state[key]


def _format_inr(value: float) -> str:
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:.2f} L"
    return f"{sign}₹{abs_val:,.0f}"


def _render_upload_landing() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>E-Commerce Profitability Decision-Support Studio</h1>
            <p>Diagnose unit economics, uncover margin drains, and simulate operational interventions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning(
        "**Privacy Notice:** This is a public classroom application. Do **not** upload confidential, "
        "proprietary, or personal customer data. Uploaded files are processed strictly in server memory "
        "for your active session only and are never saved to disk or shared across sessions."
    )
    st.info(
        "Upload a compatible e-commerce orders CSV file using the **Upload Orders CSV** control in the "
        "left sidebar (or below) to begin the profitability diagnostic and scenario analysis."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Required CSV Columns")
        st.code("\n".join(REQUIRED_COLUMNS), language="text")
    with col2:
        st.subheader("Optional CSV Columns")
        st.code("\n".join(OPTIONAL_COLUMNS), language="text")
        st.caption(
            "Note: `Returned` accepts `Yes`/`No` (or `True`/`False`, `1`/`0`). "
            "`Order_Date` should be parseable as a calendar date (e.g. `YYYY-MM-DD`)."
        )


def _render_sidebar_upload() -> pd.DataFrame | None:
    st.sidebar.header("1. Dataset Upload")
    st.sidebar.caption(
        "Processed in memory only (session-isolated). Do not upload confidential or personal data."
    )
    uploaded_file = st.sidebar.file_uploader(
        "Upload Orders CSV",
        type=["csv"],
        key="csv_uploader",
        help="Upload any compatible CSV file regardless of filename.",
    )

    if uploaded_file is None:
        if "ds_df" in st.session_state:
            _clear_dataset_state()
        return None

    raw_bytes = uploaded_file.getvalue()
    file_sig = (uploaded_file.name, len(raw_bytes), hashlib.sha256(raw_bytes).hexdigest())

    if st.session_state.get("ds_sig") != file_sig:
        _clear_dataset_state()
        try:
            df, report = load_and_clean_csv(raw_bytes)
        except DataValidationError as exc:
            st.session_state["ds_error"] = str(exc)
            st.session_state["ds_sig"] = file_sig
            return None
        st.session_state["ds_sig"] = file_sig
        st.session_state["ds_name"] = uploaded_file.name
        st.session_state["ds_df"] = df
        st.session_state["ds_report"] = report
        st.session_state.pop("ds_error", None)

    if "ds_error" in st.session_state:
        st.error(f"**Upload Validation Error:** {st.session_state['ds_error']}")
        return None

    return st.session_state.get("ds_df")


def _apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("2. Segment Filters")
    min_date = df["Order_Date"].min().date()
    max_date = df["Order_Date"].max().date()

    if min_date < max_date:
        date_range = st.sidebar.date_input(
            "Order Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="flt_dates",
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_d, end_d = date_range
        else:
            start_d = end_d = date_range[0] if isinstance(date_range, tuple) else date_range
    else:
        start_d = end_d = min_date
        st.sidebar.caption(f"Single Date: {min_date}")

    cities = sorted(df["City"].dropna().unique().tolist())
    sel_cities = st.sidebar.multiselect("City", cities, default=cities, key="flt_cities")

    categories = sorted(df["Category"].dropna().unique().tolist())
    sel_categories = st.sidebar.multiselect("Category", categories, default=categories, key="flt_categories")

    avail_products = sorted(
        df.loc[df["Category"].isin(sel_categories), "Product"].dropna().unique().tolist()
        if sel_categories
        else df["Product"].dropna().unique().tolist()
    )
    sel_products = st.sidebar.multiselect("Product", avail_products, default=avail_products, key="flt_products")

    channels = sorted(df["Sales_Channel"].dropna().unique().tolist())
    sel_channels = st.sidebar.multiselect("Sales Channel", channels, default=channels, key="flt_channels")

    campaigns = sorted(df["Campaign"].dropna().unique().tolist())
    sel_campaigns = st.sidebar.multiselect("Campaign", campaigns, default=campaigns, key="flt_campaigns")

    ret_filter = st.sidebar.radio(
        "Return Status",
        ["All Orders", "Fulfilled Only (Not Returned)", "Returned Only"],
        index=0,
        key="flt_returned",
    )

    mask = (
        (df["Order_Date"].dt.date >= start_d)
        & (df["Order_Date"].dt.date <= end_d)
        & (df["City"].isin(sel_cities))
        & (df["Category"].isin(sel_categories))
        & (df["Product"].isin(sel_products))
        & (df["Sales_Channel"].isin(sel_channels))
        & (df["Campaign"].isin(sel_campaigns))
    )
    if ret_filter == "Fulfilled Only (Not Returned)":
        mask &= ~df["Is_Returned"]
    elif ret_filter == "Returned Only":
        mask &= df["Is_Returned"]

    return df.loc[mask].copy()


def _render_overview_tab(df: pd.DataFrame, kpis: dict[str, float]) -> None:
    st.subheader("Executive Performance Summary")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Orders", f"{int(kpis['orders']):,}", f"{int(kpis['units']):,} units")
    c2.metric("Gross Sales", _format_inr(kpis["gross_sales"]), f"Avg Disc {kpis['avg_discount_pct']:.1f}%")
    c3.metric("Net Sales (Pre-Return)", _format_inr(kpis["net_sales"]), f"Retained {_format_inr(kpis['retained_sales'])}")
    c4.metric(
        "Contribution Profit",
        _format_inr(kpis["contribution_profit"]),
        f"{kpis['margin_net_pct']:.1f}% of Net Sales",
    )
    c5.metric(
        "Return Rate",
        f"{kpis['return_rate_pct']:.1f}%",
        f"Return Loss {_format_inr(kpis['loss_from_returns'])}",
        delta_color="inverse",
    )
    rating_txt = f"{kpis['avg_rating']:.2f} / 5" if not np.isnan(kpis["avg_rating"]) else "N/A"
    c6.metric(
        "Customer Rating",
        rating_txt,
        f"{kpis['late_delivery_pct']:.1f}% Late Deliveries",
        delta_color="inverse",
    )

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Revenue-to-Profit Bridge (INR)")
        waterfall = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "relative", "relative", "total"],
                x=[
                    "Gross Sales",
                    "Discounts",
                    "Refunded (Returns)",
                    "Product Cost (COGS)",
                    "Delivery Cost",
                    "Return Handling",
                    "Contribution Profit",
                ],
                y=[
                    kpis["gross_sales"],
                    -kpis["discount_amount"],
                    -kpis["refunded_sales"],
                    -kpis["product_cost"],
                    -kpis["delivery_cost"],
                    -kpis["return_handling_cost"],
                    kpis["contribution_profit"],
                ],
                connector={"line": {"color": "rgba(100,116,139,0.45)"}},
                increasing={"marker": {"color": PALETTE["emerald"]}},
                decreasing={"marker": {"color": PALETTE["coral"]}},
                totals={"marker": {"color": PALETTE["primary"]}},
            )
        )
        waterfall.update_layout(yaxis_title="INR")
        _apply_chart_theme(waterfall, height=400)
        st.plotly_chart(waterfall, use_container_width=True)

    with col_right:
        st.subheader("Daily Net Sales vs Contribution Profit")
        daily = (
            df.groupby(df["Order_Date"].dt.date)
            .agg(Net_Sales=("Net_Sales_INR", "sum"), Profit=("Contribution_Profit_INR", "sum"))
            .reset_index()
        )
        fig_daily = go.Figure()
        fig_daily.add_trace(
            go.Scatter(
                x=daily["Order_Date"],
                y=daily["Net_Sales"],
                name="Net Sales (INR)",
                mode="lines+markers",
                line=dict(color=PALETTE["primary"], width=2.5),
            )
        )
        fig_daily.add_trace(
            go.Scatter(
                x=daily["Order_Date"],
                y=daily["Profit"],
                name="Contribution Profit (INR)",
                mode="lines+markers",
                line=dict(color=PALETTE["emerald"], width=2.5),
            )
        )
        fig_daily.update_layout(yaxis_title="INR")
        _apply_chart_theme(fig_daily, height=400)
        st.plotly_chart(fig_daily, use_container_width=True)

    st.markdown("---")
    st.subheader("Management Insights")
    insights = generate_management_insights(df)
    if not insights:
        st.info("No insights available for the current selection.")
    else:
        for item in insights:
            st.markdown(
                f"""
                <div class="insight-card">
                    <strong>{html.escape(item['title'])}</strong>
                    <span>{html.escape(item['detail'])}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_drivers_tab(df: pd.DataFrame) -> None:
    st.subheader("Segment Profitability & Operational Drivers")
    dim = st.selectbox(
        "Select Business Dimension",
        ["Campaign", "Category", "Product", "Sales_Channel", "City", "Discount_Band"],
        index=0,
        key="drv_dim",
    )
    seg_df = summarize_by_dimension(df, dim)

    c1, c2 = st.columns(2)
    with c1:
        fig_profit = px.bar(
            seg_df,
            x="Contribution_Profit_INR",
            y=dim,
            orientation="h",
            color="Profit_Margin_Net_Pct",
            color_continuous_scale=MARGIN_SCALE,
            title=f"Contribution Profit by {dim} (colored by Net Margin %)",
            labels={"Contribution_Profit_INR": "Contribution Profit (INR)", "Profit_Margin_Net_Pct": "Net Margin %"},
        )
        _apply_chart_theme(fig_profit, height=420)
        st.plotly_chart(fig_profit, use_container_width=True)

    with c2:
        fig_ret = px.scatter(
            seg_df,
            x="Avg_Discount_Pct",
            y="Return_Rate_Pct",
            size="Net_Sales_INR",
            color="Profit_Margin_Net_Pct",
            hover_name=dim,
            color_continuous_scale=MARGIN_SCALE,
            title=f"Discount % vs Return Rate % by {dim} (bubble size = Net Sales)",
            labels={
                "Avg_Discount_Pct": "Average Discount (%)",
                "Return_Rate_Pct": "Return Rate (%)",
                "Profit_Margin_Net_Pct": "Net Margin %",
            },
        )
        _apply_chart_theme(fig_ret, height=420)
        st.plotly_chart(fig_ret, use_container_width=True)

    st.dataframe(
        seg_df[
            [
                dim,
                "Orders",
                "Net_Sales_INR",
                "Contribution_Profit_INR",
                "Profit_Margin_Net_Pct",
                "Return_Rate_Pct",
                "Late_Delivery_Pct",
                "Avg_Discount_Pct",
                "Avg_Rating",
            ]
        ].style.format(
            {
                "Orders": "{:,}",
                "Net_Sales_INR": "₹{:,.0f}",
                "Contribution_Profit_INR": "₹{:,.0f}",
                "Profit_Margin_Net_Pct": "{:.1f}%",
                "Return_Rate_Pct": "{:.1f}%",
                "Late_Delivery_Pct": "{:.1f}%",
                "Avg_Discount_Pct": "{:.1f}%",
                "Avg_Rating": "{:.2f}",
            }
        ),
        use_container_width=True,
    )

    st.markdown("---")
    d1, d2 = st.columns(2)
    with d1:
        st.subheader("Return Reasons Breakdown")
        ret_only = df[df["Is_Returned"]]
        if ret_only.empty or not ret_only["Return_Reason"].notna().any():
            st.info("No returned orders with recorded return reasons in the current selection.")
        else:
            rr = (
                ret_only.groupby("Return_Reason", dropna=False)
                .agg(Returned_Orders=("Order_ID", "count"), Profit_Impact=("Contribution_Profit_INR", "sum"))
                .reset_index()
                .sort_values("Returned_Orders", ascending=False)
            )
            fig_rr = px.bar(
                rr,
                x="Return_Reason",
                y="Returned_Orders",
                color="Profit_Impact",
                color_continuous_scale=[PALETTE["coral"], PALETTE["amber"]],
                title="Returned Orders by Reason",
            )
            _apply_chart_theme(fig_rr, height=380)
            st.plotly_chart(fig_rr, use_container_width=True)

    with d2:
        st.subheader("Delivery SLA Performance vs Returns & Rating")
        sla = df.assign(Delivery_Status=np.where(df["Is_Late"], "Late (> Promised)", "On-Time (<= Promised)"))
        sla_df = summarize_by_dimension(sla, "Delivery_Status")
        fig_sla = px.bar(
            sla_df,
            x="Delivery_Status",
            y=["Return_Rate_Pct", "Profit_Margin_Net_Pct"],
            barmode="group",
            color_discrete_sequence=[PALETTE["coral"], PALETTE["primary"]],
            title="On-Time vs Late Delivery: Return Rate & Net Margin (%)",
        )
        _apply_chart_theme(fig_sla, height=380)
        st.plotly_chart(fig_sla, use_container_width=True)


def _render_accounting_tab(df: pd.DataFrame, report: CleaningReport, kpis: dict[str, float]) -> None:
    st.subheader("Financial Definitions & Accounting Reconciliation")
    st.markdown(
        """
        **Exact Profit Formula (Verified Row-by-Row):**
        - `Gross_Sales_INR = Units × List_Price_INR`
        - `Net_Sales_INR ≈ Gross_Sales_INR × (1 - Discount_Pct / 100)` *(pre-return invoiced sales)*
        - `Retained_Net_Sales_INR = 0` if `Returned = Yes` else `Net_Sales_INR` *(refunded orders retain ₹0 revenue)*
        - `Product_Cost_INR (COGS) = Units × Unit_Cost_INR` *(incurred on all orders, including returns)*
        - `Contribution_Profit_INR = Retained_Net_Sales_INR − Product_Cost_INR − Delivery_Cost_INR − Return_Handling_Cost_INR`

        **Profit Margin Denominator Options:**
        - **Net Sales Margin (%)** = `Contribution_Profit_INR / Net_Sales_INR × 100` *(primary metric — measures profit per rupee of invoiced sales before returns)*
        - **Retained Sales Margin (%)** = `Contribution_Profit_INR / Retained_Net_Sales_INR × 100` *(measures profit per rupee of non-returned sales)*
        """
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Net Sales Margin", f"{kpis['margin_net_pct']:.2f}%")
    m2.metric("Retained Sales Margin", f"{kpis['margin_retained_pct']:.2f}%")
    m3.metric("Max Row Reconciliation Diff", f"₹{report.reconciliation_max_diff:.6f}")
    m4.metric("Mismatched Rows (>₹0.05)", f"{report.reconciliation_mismatch_rows:,}")

    st.markdown("---")
    st.subheader("Data Cleaning & Quality Summary")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Raw Rows", f"{report.raw_rows:,}")
    q2.metric("Clean Rows", f"{report.clean_rows:,}")
    q3.metric("City Aliases Standardized", f"{report.city_aliases_standardized:,}")
    q4.metric("Missing Customer Ratings", f"{report.missing_ratings_count:,}")

    if report.notes:
        for note in report.notes:
            st.write(f"- {note}")
    else:
        st.success("No data-quality anomalies required row removal or standardization.")


def _render_what_if_tab(df: pd.DataFrame) -> None:
    st.subheader("What-If Scenario & Sensitivity Analysis")
    st.info(
        "**Important Methodological Note:** Scenario outputs are **hypothetical estimates** derived from historical "
        "unit economics—not guaranteed outcomes or causal proof. Leaving all controls at their baseline values "
        "reproduces the exact historical baseline. When multiple levers are combined, return-rate reductions "
        "recover the *post-discount* net sales and avoid return-handling costs on eliminated returns without "
        "double-counting COGS or outbound delivery savings."
    )

    max_observed_disc = float(np.ceil(df["Discount_Pct"].max()))
    scope_col = st.selectbox(
        "Intervention Scope",
        ["All Filtered Orders", "Specific Campaign", "Specific Category", "Specific Sales Channel"],
        key="scen_scope_type",
    )
    target_col: str | None = None
    target_val: str | None = None
    if scope_col == "Specific Campaign":
        target_col = "Campaign"
        target_val = st.selectbox("Select Campaign", sorted(df["Campaign"].unique().tolist()), key="scen_camp")
    elif scope_col == "Specific Category":
        target_col = "Category"
        target_val = st.selectbox("Select Category", sorted(df["Category"].unique().tolist()), key="scen_cat")
    elif scope_col == "Specific Sales Channel":
        target_col = "Sales_Channel"
        target_val = st.selectbox("Select Channel", sorted(df["Sales_Channel"].unique().tolist()), key="scen_chan")

    c1, c2, c3 = st.columns(3)
    with c1:
        disc_cap = st.slider(
            "Maximum Discount Cap (%)",
            min_value=0.0,
            max_value=max(max_observed_disc, 60.0),
            value=max_observed_disc,
            step=1.0,
            key="scen_cap",
        )
        disc_shift = st.slider(
            "Discount Shift (percentage points)",
            min_value=-15.0,
            max_value=10.0,
            value=0.0,
            step=0.5,
            key="scen_shift",
        )
    with c2:
        ret_red = st.slider(
            "Return Rate Reduction (% relative)",
            min_value=0.0,
            max_value=80.0,
            value=0.0,
            step=2.5,
            key="scen_ret",
        )
        deliv_chg = st.slider(
            "Delivery Cost Change (%)",
            min_value=-30.0,
            max_value=20.0,
            value=0.0,
            step=1.0,
            key="scen_deliv",
        )
    with c3:
        cogs_chg = st.slider(
            "Unit Product Cost (COGS) Change (%)",
            min_value=-20.0,
            max_value=15.0,
            value=0.0,
            step=0.5,
            key="scen_cogs",
        )
        ret_cost_chg = st.slider(
            "Return Handling Cost Change (%)",
            min_value=-40.0,
            max_value=20.0,
            value=0.0,
            step=2.5,
            key="scen_retcost",
        )

    elasticity = st.slider(
        "Optional Price Elasticity Assumption (0 = fixed order volume; e.g. -0.3 = lower discounts modestly reduce volume)",
        min_value=-1.0,
        max_value=0.0,
        value=0.0,
        step=0.05,
        key="scen_elast",
    )

    params = ScenarioParams(
        discount_cap_pct=None if disc_cap >= float(df["Discount_Pct"].max()) else disc_cap,
        discount_shift_pp=disc_shift,
        return_reduction_pct=ret_red,
        delivery_cost_change_pct=deliv_chg,
        cogs_change_pct=cogs_chg,
        return_handling_change_pct=ret_cost_chg,
        price_elasticity=elasticity,
        target_column=target_col,
        target_value=target_val,
    )
    sim = simulate_scenario(df, params)
    base, scen = sim["baseline"], sim["scenario"]

    st.markdown("### Baseline (Actual) vs Scenario (Estimated)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Contribution Profit",
        _format_inr(scen["contribution_profit"]),
        f"{_format_inr(scen['contribution_profit'] - base['contribution_profit'])} vs baseline",
    )
    k2.metric(
        "Net Sales Margin",
        f"{scen['margin_net_pct']:.2f}%",
        f"{scen['margin_net_pct'] - base['margin_net_pct']:+.2f} pp",
    )
    k3.metric(
        "Net Sales (Pre-Return)",
        _format_inr(scen["net_sales"]),
        f"{_format_inr(scen['net_sales'] - base['net_sales'])}",
    )
    k4.metric(
        "Return Rate",
        f"{scen['return_rate_pct']:.2f}%",
        f"{scen['return_rate_pct'] - base['return_rate_pct']:+.2f} pp",
        delta_color="inverse",
    )

    comp_df = pd.DataFrame(
        [
            {
                "Metric": "Net Sales (INR)",
                "Baseline (Actual)": base["net_sales"],
                "Scenario (Estimated)": scen["net_sales"],
                "Change": scen["net_sales"] - base["net_sales"],
            },
            {
                "Metric": "Retained Sales (INR)",
                "Baseline (Actual)": base["retained_sales"],
                "Scenario (Estimated)": scen["retained_sales"],
                "Change": scen["retained_sales"] - base["retained_sales"],
            },
            {
                "Metric": "Product Cost / COGS (INR)",
                "Baseline (Actual)": base["product_cost"],
                "Scenario (Estimated)": scen["product_cost"],
                "Change": scen["product_cost"] - base["product_cost"],
            },
            {
                "Metric": "Delivery Cost (INR)",
                "Baseline (Actual)": base["delivery_cost"],
                "Scenario (Estimated)": scen["delivery_cost"],
                "Change": scen["delivery_cost"] - base["delivery_cost"],
            },
            {
                "Metric": "Return Handling Cost (INR)",
                "Baseline (Actual)": base["return_handling_cost"],
                "Scenario (Estimated)": scen["return_handling_cost"],
                "Change": scen["return_handling_cost"] - base["return_handling_cost"],
            },
            {
                "Metric": "Contribution Profit (INR)",
                "Baseline (Actual)": base["contribution_profit"],
                "Scenario (Estimated)": scen["contribution_profit"],
                "Change": scen["contribution_profit"] - base["contribution_profit"],
            },
        ]
    )
    st.dataframe(
        comp_df.style.format(
            {"Baseline (Actual)": "₹{:,.0f}", "Scenario (Estimated)": "₹{:,.0f}", "Change": "₹{:+,.0f}"}
        ),
        use_container_width=True,
    )

    st.markdown("---")
    st.subheader("Goal-Seeking Solver")
    st.write(
        "Specify a target **Contribution Profit** or **Net Sales Margin (%)** to search for a balanced set of "
        "interventions within configurable operational limits."
    )

    g1, g2, g3 = st.columns(3)
    with g1:
        goal_metric_label = st.selectbox(
            "Target Metric",
            ["Net Sales Margin (%)", "Contribution Profit (INR)", "Retained Sales Margin (%)"],
            key="goal_metric",
        )
        metric_map = {
            "Net Sales Margin (%)": "margin_net_pct",
            "Contribution Profit (INR)": "contribution_profit",
            "Retained Sales Margin (%)": "margin_retained_pct",
        }
        metric_key = metric_map[goal_metric_label]
    with g2:
        default_target = (
            round(base[metric_key] + 4.0, 1)
            if "pct" in metric_key
            else round(base[metric_key] * 1.25, -3)
        )
        target_val_input = st.number_input(
            f"Target {goal_metric_label}",
            value=float(default_target),
            step=1.0 if "pct" in metric_key else 100000.0,
            key="goal_target",
        )
    with g3:
        min_cap_bound = st.slider("Lowest Allowed Discount Cap (%)", 0.0, 40.0, 15.0, 1.0, key="goal_b_cap")
        max_ret_bound = st.slider("Max Return Rate Reduction (%)", 0.0, 80.0, 50.0, 5.0, key="goal_b_ret")

    b1, b2 = st.columns(2)
    with b1:
        max_deliv_bound = st.slider("Max Delivery Cost Reduction (%)", 0.0, 35.0, 20.0, 1.0, key="goal_b_deliv")
    with b2:
        max_cogs_bound = st.slider("Max Unit Cost (COGS) Reduction (%)", 0.0, 25.0, 10.0, 1.0, key="goal_b_cogs")

    goal_res = solve_goal_seek(
        df,
        metric=metric_key,
        target_value=float(target_val_input),
        bounds={
            "discount_cap_pct": (min_cap_bound, float(max(df["Discount_Pct"].max(), min_cap_bound))),
            "return_reduction_pct": (0.0, max_ret_bound),
            "delivery_cost_change_pct": (-max_deliv_bound, 0.0),
            "cogs_change_pct": (-max_cogs_bound, 0.0),
        },
        price_elasticity=elasticity,
        target_column=target_col,
        target_value_filter=target_val,
    )

    status = goal_res["status"]
    if status == "already_met":
        st.success(goal_res["message"])
    elif status == "solution_found":
        st.success(goal_res["message"])
        p: ScenarioParams = goal_res["params"]
        s = goal_res["simulation"]["scenario"]
        st.markdown(
            f"""
            **Recommended Balanced Lever Settings (Hypothetical):**
            - Maximum Discount Cap: **{p.discount_cap_pct:.1f}%**
            - Return Rate Reduction: **{p.return_reduction_pct:.1f}%**
            - Delivery Cost Change: **{p.delivery_cost_change_pct:.1f}%**
            - Unit Product Cost (COGS) Change: **{p.cogs_change_pct:.1f}%**
            - Resulting Estimated Profit: **{_format_inr(s['contribution_profit'])}** ({s['margin_net_pct']:.2f}% Net Margin)
            """
        )
    elif status == "proven_unattainable":
        st.error(
            f"**Target Proven Unattainable Within Current Limits:** {goal_res['message']} "
            f"Expand the intervention bounds or adjust the target."
        )
    else:
        st.warning(f"**Search Did Not Converge:** {goal_res['message']}")


def _render_action_plan_tab(df: pd.DataFrame) -> None:
    st.subheader("Prioritized Managerial Action Plan")
    st.write(
        "Potential single-lever interventions are evaluated dynamically on the currently filtered dataset "
        "and ranked by estimated contribution profit gain (assuming other factors remain constant)."
    )
    ranked = rank_interventions(df)
    if ranked.empty:
        st.info("No data available to rank interventions.")
        return

    fig_rank = px.bar(
        ranked.sort_values("Estimated_Profit_Gain_INR", ascending=True),
        x="Estimated_Profit_Gain_INR",
        y="Intervention",
        color="Lever",
        orientation="h",
        color_discrete_sequence=[
            PALETTE["primary"],
            PALETTE["emerald"],
            PALETTE["amber"],
            PALETTE["slate"],
            PALETTE["coral"],
        ],
        title="Estimated Profit Uplift by Intervention (INR)",
        labels={"Estimated_Profit_Gain_INR": "Estimated Profit Gain (INR)"},
    )
    _apply_chart_theme(fig_rank, height=380)
    st.plotly_chart(fig_rank, use_container_width=True)

    st.dataframe(
        ranked.style.format(
            {
                "Estimated_Profit_Gain_INR": "₹{:+,.0f}",
                "Estimated_New_Profit_INR": "₹{:,.0f}",
                "Margin_Gain_pp": "{:+.2f} pp",
                "Estimated_New_Net_Margin_Pct": "{:.2f}%",
            }
        ),
        use_container_width=True,
    )


def main() -> None:
    _inject_custom_css()
    df_raw = _render_sidebar_upload()
    if df_raw is None:
        _render_upload_landing()
        return

    report: CleaningReport = st.session_state["ds_report"]
    file_name: str = st.session_state.get("ds_name", "Uploaded Dataset")

    filtered_df = _apply_filters(df_raw)

    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>E-Commerce Profitability Decision Support</h1>
            <p>Active dataset: <strong>{html.escape(file_name)}</strong> &nbsp;|&nbsp; Showing <strong>{len(filtered_df):,}</strong> of <strong>{len(df_raw):,}</strong> orders &nbsp;|&nbsp; In-memory session analysis</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if filtered_df.empty:
        st.warning("No orders match the current filter selection. Adjust or reset filters in the sidebar.")
        return

    kpis = compute_kpis(filtered_df)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Executive Overview",
            "Profitability Drivers",
            "Data Quality & Accounting",
            "What-If & Goal Seeking",
            "Action Plan",
        ]
    )
    with tab1:
        _render_overview_tab(filtered_df, kpis)
    with tab2:
        _render_drivers_tab(filtered_df)
    with tab3:
        _render_accounting_tab(filtered_df, report, kpis)
    with tab4:
        _render_what_if_tab(filtered_df)
    with tab5:
        _render_action_plan_tab(filtered_df)


if __name__ == "__main__":
    main()
