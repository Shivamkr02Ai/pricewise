"""PriceWise - price recommendations for small business owners (Streamlit UI)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data_io import (
    REQUIRED, DataError, clean_competitors, clean_products, clean_sales,
    load_demo_data, read_csv_safely,
)
from core.pipeline import run_analysis
from core.recommend import inr
from core.simulator import simulate
from core.units import to_base

DATA_DIR = Path(__file__).resolve().parent / "data"
ACTION_TAG = {"RAISE": "🟢 RAISE", "LOWER": "🔵 LOWER", "KEEP": "⚪ KEEP"}

st.set_page_config(page_title="PriceWise", page_icon="💰", layout="wide")


@st.cache_data(show_spinner=False)
def cached_analysis(products: pd.DataFrame, sales: pd.DataFrame, comps: pd.DataFrame, min_margin: float):
    return run_analysis(products, sales, comps, min_margin)


def ensure_demo_files() -> None:
    """Create the demo CSVs if they are missing."""
    if not all((DATA_DIR / f).exists() for f in ("my_products.csv", "my_sales.csv", "competitor_prices.csv")):
        from generate_sample_data import generate
        generate(DATA_DIR)


def load_inputs(mode: str):
    """Return (raw products, raw sales, raw competitors, is_demo) or None if files are missing."""
    if mode == "Use demo data":
        ensure_demo_files()
        return (*load_demo_data(DATA_DIR), True)
    files = [
        st.sidebar.file_uploader("Products CSV (cost, price, stock)", type="csv", key="up_products"),
        st.sidebar.file_uploader("Sales history CSV", type="csv", key="up_sales"),
        st.sidebar.file_uploader("Competitor prices CSV", type="csv", key="up_comps"),
    ]
    if not all(files):
        return None
    labels = ("products", "sales", "competitors")
    return (*[read_csv_safely(f, lab) for f, lab in zip(files, labels)], False)


def market_chart(row: pd.Series, matched: pd.DataFrame) -> go.Figure:
    base_qty, base_unit = to_base(row["pack_size"], row["unit"])
    fig = go.Figure()
    fig.add_bar(x=matched["competitor"], y=matched["unit_price"].round(2), name="Competitors", marker_color="#9aa5b1")
    fig.add_hline(y=row["current_price"] / base_qty, line_color="#d62728",
                  annotation_text=f"Your price now: {inr(row['current_price'] / base_qty)}")
    if row["action"] != "KEEP":
        fig.add_hline(y=row["recommended_price"] / base_qty, line_color="#2ca02c", line_dash="dash",
                      annotation_text=f"Recommended: {inr(row['recommended_price'] / base_qty)}",
                      annotation_position="bottom right")
    fig.update_layout(yaxis_title=f"Price per {base_unit} (₹)", height=340, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.header("1. Your data")
mode = st.sidebar.radio("Where is your data?", ["Use demo data", "Upload my CSV files"])
st.sidebar.header("2. Your rule")
min_margin_pct = st.sidebar.slider(
    "Minimum margin (%)", 0, 50, 15,
    help="I will never suggest a price below your cost plus this margin.",
)
with st.sidebar.expander("Need CSV templates?"):
    for kind, cols in REQUIRED.items():
        st.download_button(f"Download {kind} template", pd.DataFrame(columns=cols).to_csv(index=False),
                           file_name=f"{kind}_template.csv", mime="text/csv", key=f"tpl_{kind}")

# ---------------------------------------------------------------- main
st.title("💰 PriceWise")
st.caption("Tell me your products. I will tell you which prices to change this week, and why.")

try:
    inputs = load_inputs(mode)
    if inputs is None:
        st.info("Please upload all three CSV files in the sidebar, or switch to demo data. "
                "Use the templates in the sidebar to see the expected columns.")
        st.stop()
    raw_products, raw_sales, raw_comps, is_demo = inputs
    products, notes_p = clean_products(raw_products)
    sales, notes_s = clean_sales(raw_sales)
    comps, notes_c = clean_competitors(raw_comps)
except DataError as err:
    st.error(str(err))
    st.stop()

if is_demo:
    st.warning("DEMO DATA (synthetic): these products and competitor prices are made up for demonstration.")
notes = notes_p + notes_s + notes_c
if notes:
    with st.expander(f"Data notes ({len(notes)})"):
        for n in notes:
            st.write("• " + n)

try:
    analysis = cached_analysis(products, sales, comps, min_margin_pct / 100.0)
except Exception as err:  # never show a traceback to the shop owner
    st.error("Something went wrong while analysing your data. Please check your files and try again.")
    with st.expander("Technical details"):
        st.code(f"{type(err).__name__}: {err}")
    st.stop()

res: pd.DataFrame = analysis["results"]
matches = analysis["matches"]
label_of = {r.product_id: f"{r.name} ({r.pack_label})" for r in res.itertuples()}


def product_label(pid) -> str:
    """Readable name for a product id (never returns None)."""
    return label_of.get(pid, str(pid))

tab1, tab2, tab3, tab4 = st.tabs(["Recommendations", "Price position", "What-if", "Summary"])

# ---- Tab 1
with tab1:
    choice = st.radio("Show", ["All", "RAISE", "LOWER", "KEEP"], horizontal=True, key="filter_action")
    view = res.sort_values("monthly_profit_change", ascending=False)
    if choice != "All":
        view = view[view["action"] == choice]
    if view.empty:
        st.info("No products in this group.")
    else:
        table = pd.DataFrame({
            "Product": view["name"], "Pack": view["pack_label"],
            "What to do": view["action"].map(ACTION_TAG),
            "Your price (₹)": view["current_price"], "Recommended (₹)": view["recommended_price"],
            "Margin now (%)": view["margin_before_pct"].round(1),
            "Margin after (%)": view["margin_after_pct"].round(1),
            "Profit change / month (₹)": view["monthly_profit_change"].round(0),
        })
        st.dataframe(table, hide_index=True)
        export = view[["product_id", "name", "pack_label", "action", "current_price", "recommended_price",
                       "margin_before_pct", "margin_after_pct", "monthly_profit_change", "reason"]]
        st.download_button("Download recommendations (CSV)", export.to_csv(index=False).encode("utf-8"),
                           file_name="pricewise_recommendations.csv", mime="text/csv")
        st.divider()
        pid = st.selectbox("Why? Pick a product", list(view["product_id"]), format_func=product_label, key="detail_pid")
        row = res[res["product_id"] == pid].iloc[0]
        box = st.success if row["action"] == "RAISE" else st.info
        box(f"**{row['action']}: {inr(row['current_price'])} → {inr(row['recommended_price'])}**\n\n{row['reason']}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Your position", row["position_label"])
        c2.metric("Market middle (same pack)", inr(row["market_median"]) if pd.notna(row["market_median"]) else "n/a")
        c3.metric("Match confidence", f"{row['match_confidence']:.0f}%" if pd.notna(row["match_confidence"]) else "n/a")
        c4.metric("Sold in last 30 days", f"{row['units_30d']:.0f}")
        matched = matches.get(pid)
        if matched is not None and len(matched):
            st.plotly_chart(market_chart(row, matched))
            shown = matched[["competitor", "product_name", "pack_size", "unit", "price", "unit_price", "match_score"]].copy()
            shown.columns = ["Competitor", "Their product", "Size", "Unit", "Price (₹)", "Price per kg/l/pc (₹)", "Name match (%)"]
            st.dataframe(shown.round(2), hide_index=True)

# ---- Tab 2
with tab2:
    st.write("Where each price sits against competitors, compared by **price per kg / litre / piece** so pack sizes do not mislead.")
    pos = pd.DataFrame({
        "Product": res["name"], "Pack": res["pack_label"], "Your price (₹)": res["current_price"],
        "Market lowest (₹)": res["market_low"].round(0), "Market middle (₹)": res["market_median"].round(0),
        "Market highest (₹)": res["market_high"].round(0), "Your position": res["position_label"],
        "Competitors matched": res["n_competitors"], "Match confidence (%)": res["match_confidence"].round(0),
    })
    st.dataframe(pos, hide_index=True)
    st.caption("Market prices are shown for the same pack size as yours.")

# ---- Tab 3
with tab3:
    st.write("Try a price change and see what it does to revenue and margin.")
    wpid = st.selectbox("Product", list(res["product_id"]), format_func=product_label, key="whatif_pid")
    wrow = res[res["product_id"] == wpid].iloc[0]
    change = st.slider("Change price by (%)", -20, 20, -5, key="whatif_change")
    elas = None if pd.isna(wrow["elasticity"]) else float(wrow["elasticity"])
    sim = simulate(wrow["current_price"], wrow["cost"], wrow["units_30d"], change, elas, min_margin_pct / 100.0)
    if sim["clamped"]:
        st.warning(f"That price is below your minimum margin, so it was set to {inr(sim['new_price'])} "
                   f"(cost plus {min_margin_pct}%).")
    if wrow["units_30d"] <= 0:
        st.info("This product had no sales in the last 30 days, so revenue and profit effects cannot be estimated.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("New price", inr(sim["new_price"]), f"{sim['new_price'] - wrow['current_price']:+.0f} ₹")
    m2.metric("Units / month", f"{sim['new_units']:.0f}", f"{sim['new_units'] - sim['old_units']:+.0f}")
    m3.metric("Revenue / month", inr(sim["new_revenue"]), f"{sim['revenue_change']:+,.0f} ₹")
    m4.metric("Profit / month", inr(sim["new_profit"]), f"{sim['profit_change']:+,.0f} ₹")
    st.caption(f"Margin: {sim['old_margin_pct']:.1f}% → {sim['new_margin_pct']:.1f}%. "
               f"Customer reaction used: {sim['elasticity_used']:.2f} "
               f"({'learned from your sales history' if elas is not None else 'a typical value, not enough sales history'}).")

# ---- Tab 4
with tab4:
    counts = res["action"].value_counts()
    total = res.loc[res["action"] != "KEEP", "monthly_profit_change"].sum()
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Estimated extra profit / month", inr(total))
    s2.metric("Raise price", int(counts.get("RAISE", 0)))
    s3.metric("Lower price", int(counts.get("LOWER", 0)))
    s4.metric("Keep price", int(counts.get("KEEP", 0)))
    if analysis["festival"]:
        fname, fdays = analysis["festival"]
        st.info(f"Festival alert: {fname} is in {fdays} day(s). Demand is usually higher, so avoid unnecessary discounts.")
    nodata = res[res["position_label"] == "No market data"]
    if len(nodata):
        st.write("**No market data for:** " + ", ".join(nodata["name"]))
    st.caption("Estimates assume customers react to price changes in a typical way. Treat them as a guide, not a promise.")
