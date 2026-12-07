"""
Management Decision-Support Application for E-Commerce Profitability Analysis.

Processes uploaded CSV datasets strictly in server memory per session.
"""

from __future__ import annotations

import hashlib
import html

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
    page_title="Profitability Studio · E-Commerce Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "primary": "#4F46E5",       # Indigo-600
    "primary_soft": "#EEF2FF",  # Indigo-50
    "emerald": "#059669",       # Emerald-600
    "rose": "#E11D48",          # Rose-600
    "amber": "#D97706",         # Amber-600
    "slate": "#64748B",         # Slate-500
    "grid": "#F3F4F6",          # Gray-100
    "border": "#E5E7EB",        # Gray-200
    "text": "#111827",          # Gray-900
    "muted": "#6B7280",         # Gray-500
}
MARGIN_SCALE = [PALETTE["rose"], PALETTE["amber"], PALETTE["emerald"]]


def _inject_design_system() -> None:
    """Inject a Linear/Stripe-inspired design system (typography, cards, tabs, controls, responsiveness)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            font-feature-settings: "cv02", "cv03", "cv04", "cv11";
            color: #111827;
        }

        .block-container {
            max-width: 1380px;
            padding: 1.75rem 2.25rem 3rem 2.25rem;
        }

        /* Sidebar surface */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E5E7EB;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.25rem;
        }

        /* Minimalist SaaS top header */
        .page-header {
            display: flex;
            flex-wrap: wrap;
            align-items: flex-end;
            justify-content: space-between;
            gap: 0.75rem;
            padding-bottom: 1.15rem;
            margin-bottom: 1.35rem;
            border-bottom: 1px solid #E5E7EB;
        }
        .page-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #4F46E5;
            background-color: #EEF2FF;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .page-title {
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            line-height: 1.2;
            color: #111827;
            margin: 0;
        }
        .page-subtitle {
            font-size: 0.88rem;
            color: #6B7280;
            margin: 0.3rem 0 0 0;
        }
        .session-pill {
            font-size: 0.78rem;
            font-weight: 500;
            color: #374151;
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 999px;
            padding: 0.35rem 0.85rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
            white-space: nowrap;
        }

        /* Responsive KPI Grid */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 0.875rem;
            margin-bottom: 1.35rem;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
            transition: transform 160ms cubic-bezier(0.2, 0, 0, 1),
                        box-shadow 160ms cubic-bezier(0.2, 0, 0, 1),
                        border-color 160ms ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            border-color: #D1D5DB;
            box-shadow: 0 6px 16px rgba(17, 24, 39, 0.06);
        }
        .kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #6B7280;
            margin-bottom: 0.45rem;
        }
        .kpi-value {
            font-size: 1.48rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums;
            color: #111827;
            line-height: 1.2;
            margin-bottom: 0.5rem;
        }
        .kpi-badge {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 500;
            font-variant-numeric: tabular-nums;
            padding: 0.18rem 0.52rem;
            border-radius: 6px;
        }
        .badge-pos { background-color: #ECFDF5; color: #065F46; }
        .badge-neg { background-color: #FFF1F2; color: #9F1239; }
        .badge-neu { background-color: #F3F4F6; color: #374151; }

        /* Segmented Pill Navigation Tabs */
        [data-baseweb="tab-list"] {
            background-color: #F3F4F6;
            border: 1px solid #E5E7EB;
            border-radius: 10px;
            padding: 4px;
            gap: 4px;
            margin-bottom: 1.25rem;
            overflow-x: auto;
        }
        [data-baseweb="tab"] {
            border-radius: 7px !important;
            padding: 0.48rem 0.95rem !important;
            font-size: 0.86rem !important;
            font-weight: 500 !important;
            color: #4B5563 !important;
            border: none !important;
            transition: background-color 150ms ease, color 150ms ease !important;
        }
        [data-baseweb="tab"]:hover {
            color: #111827 !important;
            background-color: rgba(255, 255, 255, 0.55) !important;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            background-color: #FFFFFF !important;
            color: #111827 !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 3px rgba(16, 24, 40, 0.08) !important;
        }
        [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Section Headings */
        .section-title {
            font-size: 1.02rem;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: #111827;
            margin: 0.25rem 0 0.75rem 0;
        }
        .section-sub {
            font-size: 0.85rem;
            color: #6B7280;
            margin: -0.45rem 0 0.9rem 0;
        }

        /* Bordered containers as crisp white cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
        }

        /* Native st.metric fallback polish */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        }
        [data-testid="stMetricValue"] {
            font-variant-numeric: tabular-nums;
            font-weight: 700;
            letter-spacing: -0.02em;
        }

        /* Insight cards */
        .insight-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-left: 3px solid #4F46E5;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
            transition: border-color 150ms ease, box-shadow 150ms ease;
        }
        .insight-card:hover {
            border-color: #D1D5DB;
            border-left-color: #4F46E5;
            box-shadow: 0 4px 12px rgba(17, 24, 39, 0.05);
        }
        .insight-card strong {
            display: block;
            font-size: 0.92rem;
            font-weight: 600;
            color: #111827;
            margin-bottom: 0.25rem;
        }
        .insight-card span {
            font-size: 0.87rem;
            line-height: 1.5;
            color: #4B5563;
        }

        /* Schema pill list on landing */
        .schema-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-top: 0.5rem;
        }
        .schema-pill {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.76rem;
            color: #374151;
            background-color: #F3F4F6;
            border: 1px solid #E5E7EB;
            border-radius: 6px;
            padding: 0.2rem 0.5rem;
        }

        /* Multiselect tags: refined Indigo instead of bright red */
        [data-baseweb="tag"] {
            background-color: #EEF2FF !important;
            color: #3730A3 !important;
            border-radius: 6px !important;
            border: 1px solid #C7D2FE !important;
        }
        [data-baseweb="tag"] svg {
            fill: #4F46E5 !important;
        }

        /* File uploader dropzone */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #F9FAFB;
            border: 1.5px dashed #D1D5DB;
            border-radius: 10px;
            transition: border-color 160ms ease, background-color 160ms ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #4F46E5;
            background-color: #EEF2FF;
        }

        /* Dataframe border polish */
        [data-testid="stDataFrame"] {
            border: 1px solid #E5E7EB;
            border-radius: 10px;
            overflow: hidden;
        }

        /* Mobile & tablet responsiveness */
        @media (max-width: 768px) {
            .block-container {
                padding: 1rem 1rem 2rem 1rem;
            }
            .page-title {
                font-size: 1.32rem;
            }
            .kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.65rem;
            }
            .kpi-value {
                font-size: 1.22rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _apply_chart_theme(fig: go.Figure, height: int = 390) -> go.Figure:
    """Apply clean, Stripe-inspired Plotly chart styling."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, -apple-system, sans-serif", color=PALETTE["text"], size=12),
        title_font=dict(color=PALETTE["text"], size=14),
        margin=dict(l=16, r=16, t=42, b=32),
        xaxis=dict(showgrid=False, linecolor=PALETTE["border"], tickfont=dict(color=PALETTE["muted"])),
        yaxis=dict(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["border"], tickfont=dict(color=PALETTE["muted"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
        hoverlabel=dict(bgcolor="#111827", font_color="#FFFFFF", bordercolor="#111827", font_size=12),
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


def _render_kpi_cards(cards: list[tuple[str, str, str, str]]) -> None:
    """Render responsive HTML KPI cards: (label, value, badge_text, tone: pos|neg|neu)."""
    items_html = []
    for label, value, badge, tone in cards:
        badge_cls = {"pos": "badge-pos", "neg": "badge-neg"}.get(tone, "badge-neu")
        items_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>'
            f'<span class="kpi-badge {badge_cls}">{html.escape(badge)}</span>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(items_html)}</div>', unsafe_allow_html=True)


def _render_upload_landing() -> None:
    st.markdown(
        """
        <div class="page-header">
            <div>
                <div class="page-eyebrow">Profitability Studio</div>
                <h1 class="page-title">E-Commerce Profitability Decision Support</h1>
                <p class="page-subtitle">Diagnose unit economics, uncover margin drains, and simulate operational interventions.</p>
            </div>
            <div class="session-pill">In-Memory · Session Isolated</div>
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
        "Upload a compatible e-commerce orders CSV file using **Upload Orders CSV** in the left sidebar "
        "to launch the profitability diagnostic and scenario workspace."
    )

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            st.markdown('<div class="section-title">Required CSV Columns</div>', unsafe_allow_html=True)
            pills = "".join(f'<span class="schema-pill">{c}</span>' for c in REQUIRED_COLUMNS)
            st.markdown(f'<div class="schema-pills">{pills}</div>', unsafe_allow_html=True)
    with col2:
        with st.container(border=True):
            st.markdown('<div class="section-title">Optional CSV Columns</div>', unsafe_allow_html=True)
            pills = "".join(f'<span class="schema-pill">{c}</span>' for c in OPTIONAL_COLUMNS)
            st.markdown(f'<div class="schema-pills">{pills}</div>', unsafe_allow_html=True)
            st.caption(
                "`Returned` accepts `Yes`/`No` (or `True`/`False`, `1`/`0`). "
                "`Order_Date` should be parseable as a calendar date (e.g., `YYYY-MM-DD`)."
            )


def _render_sidebar_upload() -> pd.DataFrame | None:
    st.sidebar.markdown("### 1. Dataset")
    st.sidebar.caption("In-memory only. Do not upload confidential or personal data.")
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
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 2. Segment Filters")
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
    rating_txt = f"{kpis['avg_rating']:.2f} / 5" if not np.isnan(kpis["avg_rating"]) else "N/A"
    profit_tone = "pos" if kpis["contribution_profit"] >= 0 else "neg"
    _render_kpi_cards(
        [
            ("Orders", f"{int(kpis['orders']):,}", f"{int(kpis['units']):,} units", "neu"),
            ("Gross Sales", _format_inr(kpis["gross_sales"]), f"Avg disc {kpis['avg_discount_pct']:.1f}%", "neu"),
            ("Net Sales", _format_inr(kpis["net_sales"]), f"Retained {_format_inr(kpis['retained_sales'])}", "neu"),
            (
                "Contribution Profit",
                _format_inr(kpis["contribution_profit"]),
                f"{kpis['margin_net_pct']:.1f}% net margin",
                profit_tone,
            ),
            ("Return Rate", f"{kpis['return_rate_pct']:.1f}%", f"Loss {_format_inr(kpis['loss_from_returns'])}", "neg"),
            ("Customer Rating", rating_txt, f"{kpis['late_delivery_pct']:.1f}% late SLA", "neu"),
        ]
    )

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Revenue-to-Profit Bridge (INR)</div>', unsafe_allow_html=True)
            waterfall = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=["absolute", "relative", "relative", "relative", "relative", "relative", "total"],
                    x=[
                        "Gross Sales",
                        "Discounts",
                        "Refunds",
                        "COGS",
                        "Delivery",
                        "Ret. Handling",
                        "Profit",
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
                    connector={"line": {"color": "#E5E7EB", "width": 1.5}},
                    increasing={"marker": {"color": PALETTE["emerald"]}},
                    decreasing={"marker": {"color": PALETTE["rose"]}},
                    totals={"marker": {"color": PALETTE["primary"]}},
                )
            )
            waterfall.update_layout(yaxis_title="INR")
            _apply_chart_theme(waterfall, height=370)
            st.plotly_chart(waterfall, use_container_width=True)

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="section-title">Daily Net Sales vs Contribution Profit</div>', unsafe_allow_html=True)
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
                    marker=dict(size=5),
                )
            )
            fig_daily.add_trace(
                go.Scatter(
                    x=daily["Order_Date"],
                    y=daily["Profit"],
                    name="Contribution Profit (INR)",
                    mode="lines+markers",
                    line=dict(color=PALETTE["emerald"], width=2.5),
                    marker=dict(size=5),
                )
            )
            fig_daily.update_layout(yaxis_title="INR")
            _apply_chart_theme(fig_daily, height=370)
            st.plotly_chart(fig_daily, use_container_width=True)

    st.markdown('<div class="section-title" style="margin-top:0.5rem;">Management Insights</div>', unsafe_allow_html=True)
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
    st.markdown('<div class="section-title">Segment Profitability & Operational Drivers</div>', unsafe_allow_html=True)
    dim = st.selectbox(
        "Business Dimension",
        ["Campaign", "Category", "Product", "Sales_Channel", "City", "Discount_Band"],
        index=0,
        key="drv_dim",
    )
    seg_df = summarize_by_dimension(df, dim)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            fig_profit = px.bar(
                seg_df,
                x="Contribution_Profit_INR",
                y=dim,
                orientation="h",
                color="Profit_Margin_Net_Pct",
                color_continuous_scale=MARGIN_SCALE,
                title=f"Contribution Profit by {dim}",
                labels={"Contribution_Profit_INR": "Contribution Profit (INR)", "Profit_Margin_Net_Pct": "Margin %"},
            )
            _apply_chart_theme(fig_profit, height=400)
            st.plotly_chart(fig_profit, use_container_width=True)

    with c2:
        with st.container(border=True):
            fig_ret = px.scatter(
                seg_df,
                x="Avg_Discount_Pct",
                y="Return_Rate_Pct",
                size="Net_Sales_INR",
                color="Profit_Margin_Net_Pct",
                hover_name=dim,
                color_continuous_scale=MARGIN_SCALE,
                title=f"Discount % vs Return Rate % by {dim}",
                labels={
                    "Avg_Discount_Pct": "Average Discount (%)",
                    "Return_Rate_Pct": "Return Rate (%)",
                    "Profit_Margin_Net_Pct": "Margin %",
                },
            )
            _apply_chart_theme(fig_ret, height=400)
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

    d1, d2 = st.columns(2, gap="medium")
    with d1:
        with st.container(border=True):
            st.markdown('<div class="section-title">Return Reasons Breakdown</div>', unsafe_allow_html=True)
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
                    color_continuous_scale=[PALETTE["rose"], PALETTE["amber"]],
                    title="Returned Orders by Reason",
                )
                _apply_chart_theme(fig_rr, height=360)
                st.plotly_chart(fig_rr, use_container_width=True)

    with d2:
        with st.container(border=True):
            st.markdown('<div class="section-title">Delivery SLA vs Returns & Margin</div>', unsafe_allow_html=True)
            sla = df.assign(Delivery_Status=np.where(df["Is_Late"], "Late (> Promised)", "On-Time (<= Promised)"))
            sla_df = summarize_by_dimension(sla, "Delivery_Status")
            fig_sla = px.bar(
                sla_df,
                x="Delivery_Status",
                y=["Return_Rate_Pct", "Profit_Margin_Net_Pct"],
                barmode="group",
                color_discrete_sequence=[PALETTE["rose"], PALETTE["primary"]],
                title="On-Time vs Late Delivery (%)",
            )
            _apply_chart_theme(fig_sla, height=360)
            st.plotly_chart(fig_sla, use_container_width=True)


def _render_accounting_tab(df: pd.DataFrame, report: CleaningReport, kpis: dict[str, float]) -> None:
    _render_kpi_cards(
        [
            ("Net Sales Margin", f"{kpis['margin_net_pct']:.2f}%", "Profit / Net Sales", "neu"),
            ("Retained Sales Margin", f"{kpis['margin_retained_pct']:.2f}%", "Profit / Retained Sales", "neu"),
            ("Max Row Diff", f"₹{report.reconciliation_max_diff:.6f}", f"{report.reconciliation_mismatch_rows:,} mismatched", "pos" if report.reconciliation_mismatch_rows == 0 else "neg"),
            ("Clean Rows", f"{report.clean_rows:,}", f"of {report.raw_rows:,} raw rows", "neu"),
        ]
    )

    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        with st.container(border=True):
            st.markdown('<div class="section-title">Financial Definitions & Accounting</div>', unsafe_allow_html=True)
            st.markdown(
                """
                - `Gross_Sales_INR = Units × List_Price_INR`
                - `Net_Sales_INR ≈ Gross_Sales_INR × (1 − Discount_Pct / 100)` *(pre-return invoiced sales)*
                - `Retained_Net_Sales_INR = 0` if `Returned = Yes` else `Net_Sales_INR`
                - `Product_Cost_INR (COGS) = Units × Unit_Cost_INR` *(incurred on all orders)*
                - `Contribution_Profit_INR = Retained_Net_Sales_INR − COGS − Delivery_Cost − Return_Handling_Cost`

                **Profit Margin Denominator:**
                - **Net Sales Margin (%):** `Contribution_Profit / Net_Sales × 100` *(primary)*
                - **Retained Sales Margin (%):** `Contribution_Profit / Retained_Net_Sales × 100`
                """
            )
    with col_b:
        with st.container(border=True):
            st.markdown('<div class="section-title">Data Quality & Cleaning Log</div>', unsafe_allow_html=True)
            st.write(f"- City aliases standardized: **{report.city_aliases_standardized:,}**")
            st.write(f"- Duplicate Order IDs removed: **{report.duplicate_order_ids_removed:,}**")
            st.write(f"- Invalid dates / numerics dropped: **{report.invalid_dates_removed + report.invalid_numeric_rows_removed:,}**")
            st.write(f"- Missing Customer Ratings: **{report.missing_ratings_count:,}** *(excluded from averages)*")
            if report.notes:
                for note in report.notes:
                    st.caption(f"• {note}")
            else:
                st.success("No data-quality anomalies required row removal or standardization.")


def _render_what_if_tab(df: pd.DataFrame) -> None:
    st.info(
        "**Methodological Note:** Scenario outputs are **hypothetical estimates** based on historical unit economics—"
        "not guaranteed outcomes or causal proof. Neutral controls reproduce the exact historical baseline. Combined "
        "levers account for interactions without double-counting."
    )

    with st.container(border=True):
        st.markdown('<div class="section-title">Scenario Controls</div>', unsafe_allow_html=True)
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

        c1, c2, c3 = st.columns(3, gap="medium")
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
            "Optional Price Elasticity Assumption (0 = fixed order volume)",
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

    st.markdown('<div class="section-title" style="margin-top:0.75rem;">Baseline (Actual) vs Scenario (Estimated)</div>', unsafe_allow_html=True)
    p_diff = scen["contribution_profit"] - base["contribution_profit"]
    m_diff = scen["margin_net_pct"] - base["margin_net_pct"]
    r_diff = scen["return_rate_pct"] - base["return_rate_pct"]
    _render_kpi_cards(
        [
            ("Scenario Profit", _format_inr(scen["contribution_profit"]), f"{_format_inr(p_diff)} vs baseline", "pos" if p_diff >= 0 else "neg"),
            ("Scenario Net Margin", f"{scen['margin_net_pct']:.2f}%", f"{m_diff:+.2f} pp", "pos" if m_diff >= 0 else "neg"),
            ("Scenario Net Sales", _format_inr(scen["net_sales"]), f"{_format_inr(scen['net_sales'] - base['net_sales'])}", "neu"),
            ("Scenario Return Rate", f"{scen['return_rate_pct']:.2f}%", f"{r_diff:+.2f} pp", "pos" if r_diff <= 0 else "neg"),
        ]
    )

    comp_df = pd.DataFrame(
        [
            {"Metric": "Net Sales (INR)", "Baseline (Actual)": base["net_sales"], "Scenario (Estimated)": scen["net_sales"], "Change": scen["net_sales"] - base["net_sales"]},
            {"Metric": "Retained Sales (INR)", "Baseline (Actual)": base["retained_sales"], "Scenario (Estimated)": scen["retained_sales"], "Change": scen["retained_sales"] - base["retained_sales"]},
            {"Metric": "Product Cost / COGS (INR)", "Baseline (Actual)": base["product_cost"], "Scenario (Estimated)": scen["product_cost"], "Change": scen["product_cost"] - base["product_cost"]},
            {"Metric": "Delivery Cost (INR)", "Baseline (Actual)": base["delivery_cost"], "Scenario (Estimated)": scen["delivery_cost"], "Change": scen["delivery_cost"] - base["delivery_cost"]},
            {"Metric": "Return Handling Cost (INR)", "Baseline (Actual)": base["return_handling_cost"], "Scenario (Estimated)": scen["return_handling_cost"], "Change": scen["return_handling_cost"] - base["return_handling_cost"]},
            {"Metric": "Contribution Profit (INR)", "Baseline (Actual)": base["contribution_profit"], "Scenario (Estimated)": scen["contribution_profit"], "Change": scen["contribution_profit"] - base["contribution_profit"]},
        ]
    )
    st.dataframe(
        comp_df.style.format({"Baseline (Actual)": "₹{:,.0f}", "Scenario (Estimated)": "₹{:,.0f}", "Change": "₹{:+,.0f}"}),
        use_container_width=True,
    )

    with st.container(border=True):
        st.markdown('<div class="section-title">Goal-Seeking Solver</div>', unsafe_allow_html=True)
        st.markdown('<p class="section-sub">Find a balanced set of operational and pricing changes to hit a target profit or margin within your limits.</p>', unsafe_allow_html=True)

        g1, g2, g3 = st.columns(3, gap="medium")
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

        b1, b2 = st.columns(2, gap="medium")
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
    st.markdown('<div class="section-title">Prioritized Managerial Action Plan</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-sub">Single-lever interventions evaluated dynamically on the active segment and ranked by estimated contribution profit gain.</p>',
        unsafe_allow_html=True,
    )
    ranked = rank_interventions(df)
    if ranked.empty:
        st.info("No data available to rank interventions.")
        return

    with st.container(border=True):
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
                PALETTE["rose"],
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
    _inject_design_system()
    df_raw = _render_sidebar_upload()
    if df_raw is None:
        _render_upload_landing()
        return

    report: CleaningReport = st.session_state["ds_report"]
    file_name: str = st.session_state.get("ds_name", "Uploaded Dataset")
    filtered_df = _apply_filters(df_raw)

    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <div class="page-eyebrow">Profitability Studio</div>
                <h1 class="page-title">E-Commerce Profitability Decision Support</h1>
                <p class="page-subtitle">Dataset: <strong>{html.escape(file_name)}</strong> &nbsp;·&nbsp; Showing <strong>{len(filtered_df):,}</strong> of <strong>{len(df_raw):,}</strong> orders</p>
            </div>
            <div class="session-pill">In-Memory · Session Isolated</div>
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
