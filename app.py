"""PriceWise — a business-first pricing intelligence dashboard."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data_io import REQUIRED, DataError, clean_competitors, clean_products, clean_sales, load_demo_data, read_csv_safely
from core.pipeline import run_analysis
from core.recommend import inr
from core.simulator import simulate
from core.units import to_base

DATA_DIR = Path(__file__).resolve().parent / "data"
ACTION_TAG = {"RAISE": "↗ RAISE", "LOWER": "↘ LOWER", "KEEP": "— KEEP"}

st.set_page_config(page_title="PriceWise | Pricing Intelligence", page_icon=":material/trending_up:", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.block-container { padding-top: 3.5rem; padding-bottom: 2.5rem; max-width: 1440px; }

/* Navy sidebar with explicit high-contrast surfaces for widgets, buttons, and uploaders */
[data-testid="stSidebar"] { background: #10243a; color: #eef5fb; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] .stRadio label span,
[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"],
[data-testid="stSidebar"] [data-testid="stThumbValue"] {
    color: #eef5fb !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #b8cadb !important;
}
[data-testid="stSidebar"] hr { border-color: #294664; }
[data-testid="stSidebar"] button {
    background: #1b344d !important;
    color: #ffffff !important;
    border: 1px solid #3c5f80 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] button:hover {
    background: #254666 !important;
    border-color: #5580a8 !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: #152d45;
    border: 1px solid #2b4a69;
    border-radius: 12px;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
    color: #eef5fb !important;
    fill: #eef5fb !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #152d45;
    border: 1px solid #2b4a69;
    border-radius: 12px;
    padding: 8px 10px;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #1b344d !important;
    border: 1px dashed #4d7296 !important;
    color: #eef5fb !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small,
[data-testid="stSidebar"] [data-testid="stFileUploaderFileName"],
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] small {
    color: #dbe8f4 !important;
}
[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg {
    color: #b8cadb !important;
    fill: #b8cadb !important;
}

/* Hero banner */
.hero {
    background: linear-gradient(115deg, #10243a 0%, #174b5b 62%, #087f8c 100%);
    padding: 24px 28px;
    border-radius: 18px;
    color: #ffffff;
    margin-bottom: 18px;
    box-shadow: 0 10px 26px rgba(16, 36, 58, 0.14);
}
.hero h1 {
    font-family: Manrope, sans-serif;
    color: #ffffff !important;
    font-size: clamp(1.5rem, 2.3vw, 2.1rem);
    font-weight: 800;
    line-height: 1.2;
    margin: 0 0 6px 0;
    letter-spacing: -0.5px;
}
.hero p { color: #d9edf2 !important; margin: 0; font-size: 0.98rem; line-height: 1.45; }
.eyebrow { color: #7de0d0 !important; text-transform: uppercase; font-size: 0.72rem; letter-spacing: 1.8px; font-weight: 800; margin-bottom: 8px; }
.section-title { font-family: Manrope, sans-serif; font-weight: 800; font-size: 1.2rem; margin: 14px 0 10px; }

/* Keep metric labels and values readable without ellipsis clipping */
[data-testid="stMetricLabel"] p {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    line-height: 1.3 !important;
}
[data-testid="stMetricValue"] > div {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    overflow-wrap: break-word;
    font-family: Manrope, sans-serif;
    font-weight: 800;
    font-size: clamp(1.2rem, 1.5vw, 1.75rem) !important;
    line-height: 1.2 !important;
}

/* Tabs & buttons */
.stTabs [data-baseweb="tab-list"] { gap: 8px; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { padding: 10px 14px; font-weight: 600; }
.stButton button, .stDownloadButton button { border-radius: 10px; font-weight: 600; }
.small-note { opacity: 0.78; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def cached_analysis(products: pd.DataFrame, sales: pd.DataFrame, comps: pd.DataFrame, min_margin: float):
    return run_analysis(products, sales, comps, min_margin)

def ensure_demo_files() -> None:
    if not all((DATA_DIR / f).exists() for f in ("my_products.csv", "my_sales.csv", "competitor_prices.csv")):
        from generate_sample_data import generate
        generate(DATA_DIR)

def load_inputs(mode: str):
    if mode == "Use demo data":
        ensure_demo_files()
        return (*load_demo_data(DATA_DIR), True)
    files = [
        st.sidebar.file_uploader("Products CSV", type="csv", key="up_products"),
        st.sidebar.file_uploader("Sales history CSV", type="csv", key="up_sales"),
        st.sidebar.file_uploader("Competitor prices CSV", type="csv", key="up_comps"),
    ]
    if not all(files):
        return None
    return (*[read_csv_safely(f, lab) for f, lab in zip(files, ("products", "sales", "competitors"))], False)

def market_chart(row: pd.Series, matched: pd.DataFrame) -> go.Figure:
    base_qty, base_unit = to_base(row["pack_size"], row["unit"])
    cur_u = row["current_price"] / base_qty
    rec_u = row["recommended_price"] / base_qty
    top_val = max(float(matched["unit_price"].max()), float(cur_u), float(rec_u))

    fig = go.Figure()
    fig.add_bar(
        x=matched["competitor"],
        y=matched["unit_price"].round(2),
        name="Competitors",
        marker_color="#6fa3b5",
        marker_line_width=0,
        hovertemplate="%{x}: ₹%{y:,.2f}<extra></extra>",
    )
    fig.add_hline(
        y=cur_u,
        line_color="#e06b55",
        line_width=2,
        annotation_text=f"Current: {inr(cur_u)}",
        annotation_position="top left",
        annotation_font=dict(color="#e06b55", size=12),
    )
    if row["action"] != "KEEP":
        fig.add_hline(
            y=rec_u,
            line_color="#0e9aa7",
            line_dash="dash",
            line_width=2,
            annotation_text=f"Suggested: {inr(rec_u)}",
            annotation_position="top right",
            annotation_font=dict(color="#0e9aa7", size=12),
        )
    fig.update_layout(
        yaxis_title=f"Price per {base_unit} (₹)",
        height=360,
        margin=dict(l=60, r=28, t=44, b=48),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans"),
        xaxis=dict(showgrid=False, automargin=True, tickangle=-12),
        yaxis=dict(
            gridcolor="rgba(148,163,184,0.22)",
            automargin=True,
            range=[0, top_val * 1.18 if top_val > 0 else 1],
        ),
    )
    return fig

# Sidebar
st.sidebar.markdown("## :material/trending_up: PriceWise")
st.sidebar.caption("PRICING INTELLIGENCE")
st.sidebar.markdown("---")
st.sidebar.markdown("### 01 / DATA SOURCE")
mode = st.sidebar.radio("Choose your data", ["Use demo data", "Upload my CSV files"])
st.sidebar.markdown("---")
st.sidebar.markdown("### 02 / BUSINESS RULE")
min_margin_pct = st.sidebar.slider("Minimum profit margin (%)", 0, 50, 15,
    help="Suggested prices will never fall below cost plus this margin.")
with st.sidebar.expander("CSV templates"):
    for kind, cols in REQUIRED.items():
        st.download_button(
            f"{kind.title()} template",
            pd.DataFrame(columns=cols).to_csv(index=False),
            file_name=f"{kind}_template.csv",
            mime="text/csv",
            key=f"tpl_{kind}",
            icon=":material/download:",
            width="stretch",
            on_click="ignore",
        )
st.sidebar.markdown("---")
st.sidebar.caption("PRICEWISE · SMARTER PRICING, BETTER MARGINS")

# Header
st.markdown("""
<div class="hero">
  <div class="eyebrow">RETAIL PERFORMANCE • PRICING ANALYTICS</div>
  <h1>Know your market. Price with confidence.</h1>
  <p>Your business pricing command centre. Turn product, sales and competitor data into clear actions.</p>
</div>
""", unsafe_allow_html=True)

try:
    inputs = load_inputs(mode)
    if inputs is None:
        st.info("Upload all three CSV files from the sidebar, or select demo data to explore the dashboard.")
        st.stop()
    raw_products, raw_sales, raw_comps, is_demo = inputs
    products, notes_p = clean_products(raw_products)
    sales, notes_s = clean_sales(raw_sales)
    comps, notes_c = clean_competitors(raw_comps)
except DataError as err:
    st.error(str(err))
    st.stop()

if is_demo:
    st.warning("DEMO WORKSPACE · Synthetic sample products and competitor prices. Not real market data.")
notes = notes_p + notes_s + notes_c
if notes:
    with st.expander(f"Data quality notes · {len(notes)}"):
        for n in notes:
            st.write("• " + n)

try:
    analysis = cached_analysis(products, sales, comps, min_margin_pct / 100.0)
except Exception as err:
    st.error("We could not analyse this dataset. Check your files and try again.")
    with st.expander("Technical details"):
        st.code(f"{type(err).__name__}: {err}")
    st.stop()

res: pd.DataFrame = analysis["results"]
matches = analysis["matches"]
label_of = {r.product_id: f"{r.name} ({r.pack_label})" for r in res.itertuples()}
def product_label(pid: str) -> str:
    return label_of.get(pid, str(pid))

# KPI strip
counts = res["action"].value_counts()
profit_total = res.loc[res["action"] != "KEEP", "monthly_profit_change"].sum()
k1, k2, k3, k4 = st.columns([1.25, 1, 1, 1], gap="medium")
k1.metric("Monthly profit impact", inr(profit_total), border=True, height="stretch")
k2.metric("Products to raise", int(counts.get("RAISE", 0)), border=True, height="stretch")
k3.metric("Products to lower", int(counts.get("LOWER", 0)), border=True, height="stretch")
k4.metric("Products to keep", int(counts.get("KEEP", 0)), border=True, height="stretch")
st.markdown('<div class="section-title">Business intelligence overview</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    ":material/auto_awesome: Recommendations",
    ":material/leaderboard: Market position",
    ":material/tune: Price simulator",
    ":material/pie_chart: Business summary",
])

with tab1:
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        st.markdown("#### Pricing action centre")
        st.caption("Prioritised recommendations based on your sales and competitor market.")
    with right:
        choice = st.selectbox("Filter by action", ["All", "RAISE", "LOWER", "KEEP"])
    view = res.sort_values("monthly_profit_change", ascending=False)
    if choice != "All":
        view = view[view["action"] == choice]
    if view.empty:
        st.info("No products in this action group.")
    else:
        table = pd.DataFrame({
            "Product": view["name"],
            "Pack": view["pack_label"],
            "Action": view["action"].map(ACTION_TAG),
            "Current price": view["current_price"],
            "Suggested price": view["recommended_price"],
            "Margin now": view["margin_before_pct"].round(1),
            "Margin after": view["margin_after_pct"].round(1),
            "Profit / mo": view["monthly_profit_change"].round(0),
        })
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            alt="Prioritised product pricing recommendations",
            column_config={
                "Product": st.column_config.TextColumn("Product", width="medium"),
                "Pack": st.column_config.TextColumn("Pack", width="small"),
                "Action": st.column_config.TextColumn("Action", width="small"),
                "Current price": st.column_config.NumberColumn("Current (₹)", format="₹%,.0f"),
                "Suggested price": st.column_config.NumberColumn("Suggested (₹)", format="₹%,.0f"),
                "Margin now": st.column_config.NumberColumn("Margin now", format="%.1f%%"),
                "Margin after": st.column_config.NumberColumn("Margin after", format="%.1f%%"),
                "Profit / mo": st.column_config.NumberColumn("Profit / mo (₹)", format="₹%,.0f"),
            },
        )
        export = view[["product_id", "name", "pack_label", "action", "current_price", "recommended_price",
                       "margin_before_pct", "margin_after_pct", "monthly_profit_change", "reason"]]
        st.download_button(
            "Export recommendations CSV",
            export.to_csv(index=False).encode("utf-8"),
            file_name="pricewise_recommendations.csv",
            mime="text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
        st.markdown("#### Recommendation breakdown")
        pid = st.selectbox("Select a product", list(view["product_id"]), format_func=product_label, key="detail_pid")
        row = res[res["product_id"] == pid].iloc[0]
        if row["action"] == "RAISE":
            st.success(row["reason"], title=f"RAISE · {inr(row['current_price'])} → {inr(row['recommended_price'])}")
        elif row["action"] == "LOWER":
            st.info(row["reason"], title=f"LOWER · {inr(row['current_price'])} → {inr(row['recommended_price'])}")
        else:
            st.info(row["reason"], title=f"KEEP · {inr(row['current_price'])}")
        c1, c2, c3, c4 = st.columns([1.6, 1, 1, 1], gap="medium")
        c1.metric("Market position", row["position_label"], border=True, height="stretch")
        c2.metric("Market median", inr(row["market_median"]) if pd.notna(row["market_median"]) else "n/a", border=True, height="stretch")
        c3.metric("Match confidence", f"{row['match_confidence']:.0f}%" if pd.notna(row["match_confidence"]) else "n/a", border=True, height="stretch")
        c4.metric("Units sold (30d)", f"{row['units_30d']:.0f}", border=True, height="stretch")
        matched = matches.get(pid)
        if matched is not None and len(matched):
            st.plotly_chart(market_chart(row, matched), width="stretch", alt=f"Competitor price comparison for {row['name']}")
            shown = matched[["competitor", "product_name", "pack_size", "unit", "price", "unit_price", "match_score"]].copy()
            shown.columns = ["Competitor", "Product", "Pack size", "Unit", "Price", "Price / base unit", "Match"]
            st.dataframe(
                shown.round(2),
                hide_index=True,
                width="stretch",
                alt=f"Matched competitor records for {row['name']}",
                column_config={
                    "Price": st.column_config.NumberColumn("Price (₹)", format="₹%,.2f"),
                    "Price / base unit": st.column_config.NumberColumn("Base unit (₹)", format="₹%,.2f"),
                    "Match": st.column_config.NumberColumn("Match", format="%.0f%%"),
                },
            )

with tab2:
    st.markdown("#### Competitor price landscape")
    st.caption("Prices are normalised per kg, litre or piece to make pack sizes comparable.")
    pos = pd.DataFrame({
        "Product": res["name"],
        "Pack": res["pack_label"],
        "Your price": res["current_price"],
        "Market low": res["market_low"].round(0),
        "Market median": res["market_median"].round(0),
        "Market high": res["market_high"].round(0),
        "Your position": res["position_label"],
        "Competitors": res["n_competitors"],
        "Match confidence": res["match_confidence"].round(0),
    })
    st.dataframe(
        pos,
        hide_index=True,
        width="stretch",
        alt="Competitor price landscape per base unit",
        column_config={
            "Product": st.column_config.TextColumn("Product", width="medium"),
            "Pack": st.column_config.TextColumn("Pack", width="small"),
            "Your price": st.column_config.NumberColumn("Your price (₹)", format="₹%,.0f"),
            "Market low": st.column_config.NumberColumn("Low (₹)", format="₹%,.0f"),
            "Market median": st.column_config.NumberColumn("Median (₹)", format="₹%,.0f"),
            "Market high": st.column_config.NumberColumn("High (₹)", format="₹%,.0f"),
            "Your position": st.column_config.TextColumn("Market position", width="medium"),
            "Competitors": st.column_config.NumberColumn("Competitors", format="%d"),
            "Match confidence": st.column_config.NumberColumn("Match", format="%.0f%%"),
        },
    )
    st.caption("Market benchmarks are based only on matched competitor records in your dataset.")

with tab3:
    st.markdown("#### Test a pricing decision before you make it")
    st.caption("Explore how a price change may affect sales, revenue and monthly profit.")
    s_left, s_right = st.columns([1.2, 1], gap="large", vertical_alignment="bottom")
    with s_left:
        wpid = st.selectbox("Choose product", list(res["product_id"]), format_func=product_label, key="whatif_pid")
    with s_right:
        change = st.slider("Proposed price change (%)", -20, 20, -5, key="whatif_change")
    wrow = res[res["product_id"] == wpid].iloc[0]
    elas = None if pd.isna(wrow["elasticity"]) else float(wrow["elasticity"])
    sim = simulate(wrow["current_price"], wrow["cost"], wrow["units_30d"], change, elas, min_margin_pct / 100.0)
    if sim["clamped"]:
        st.warning(f"Minimum margin protection applied. The price was adjusted to {inr(sim['new_price'])}.")
    if wrow["units_30d"] <= 0:
        st.info("No sales in the last 30 days. Revenue and profit effects cannot be estimated.")
    a, b, c, d = st.columns(4, gap="medium")
    a.metric("New selling price", inr(sim["new_price"]), f"{sim['new_price'] - wrow['current_price']:+.0f} ₹", border=True, height="stretch")
    b.metric("Est. units / month", f"{sim['new_units']:.0f}", f"{sim['new_units'] - sim['old_units']:+.0f}", border=True, height="stretch")
    c.metric("Estimated revenue", inr(sim["new_revenue"]), f"{sim['revenue_change']:+,.0f} ₹", border=True, height="stretch")
    d.metric("Estimated profit", inr(sim["new_profit"]), f"{sim['profit_change']:+,.0f} ₹", border=True, height="stretch")
    st.info(
        f"Margin: {sim['old_margin_pct']:.1f}% → {sim['new_margin_pct']:.1f}% · "
        f"Demand response factor: {sim['elasticity_used']:.2f} "
        f"({'learned from sales history' if elas is not None else 'typical estimate'})."
    )

with tab4:
    st.markdown("#### Portfolio health")
    a, b = st.columns([1.1, 1], gap="large", vertical_alignment="center")
    with a:
        action_counts = res["action"].value_counts().reindex(["RAISE", "LOWER", "KEEP"], fill_value=0)
        fig = go.Figure(
            go.Pie(
                labels=action_counts.index,
                values=action_counts.values,
                hole=0.66,
                marker=dict(colors=["#159b83", "#4c8ed9", "#94a3b8"]),
                textinfo="label+value",
                textposition="auto",
                insidetextorientation="horizontal",
                hovertemplate="%{label}: %{value} products (%{percent})<extra></extra>",
            )
        )
        fig.update_layout(
            height=330,
            margin=dict(l=24, r=24, t=28, b=24),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans", size=13),
        )
        st.plotly_chart(fig, width="stretch", alt="Portfolio action breakdown donut chart")
    with b:
        b1, b2 = st.columns(2, gap="medium")
        b1.metric("Products analysed", len(res), border=True, height="stretch")
        b2.metric("With market data", int((res["position_label"] != "No market data").sum()), border=True, height="stretch")
        st.metric("Monthly profit impact", inr(profit_total), border=True)
        if analysis["festival"]:
            fname, fdays = analysis["festival"]
            st.warning(f"Calendar insight: {fname} is in {fdays} day(s). Demand may be higher.")
    nodata = res[res["position_label"] == "No market data"]
    if len(nodata):
        st.write("**Products without competitor data:** " + ", ".join(nodata["name"]))
    st.caption("All profit and demand figures are estimates, not guaranteed outcomes.")

st.markdown("---")
st.markdown('<p class="small-note">PRICEWISE · Pricing intelligence for growing businesses · Review recommendations before changing live prices.</p>', unsafe_allow_html=True)
