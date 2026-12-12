# PriceWise - price recommendations for small businesses

Upload your products (cost, price, stock, sales). PriceWise compares each product
with competitor prices **per kg / litre / piece**, then tells you what to do:
**RAISE**, **LOWER** or **KEEP**, the expected margin effect, and the reason in plain language.
It never suggests a price below **cost + your minimum margin**.

## Run it

```bash
python -m venv venv
# Windows: venv\Scripts\activate      Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python generate_sample_data.py        # optional: recreates the DEMO data
pytest                                # all tests should pass
streamlit run app.py
```

Tested with Python 3.12, Streamlit 1.68, pandas 3.0, numpy 2.5, rapidfuzz 3.14, plotly 7.2, pytest 9.2.
Python 3.10 or newer is required.

## Your CSV files

| File | Columns |
|---|---|
| products | product_id, name, pack_size, unit, cost, current_price, stock |
| sales | date (YYYY-MM-DD), product_id, units_sold, price |
| competitors | competitor, product_name, pack_size, unit, price, date |

Units: g, kg, ml, l, pcs. Prices in INR. The sidebar has downloadable templates.

## How a recommendation is made

1. Every price is converted to price per base unit (500 g at Rs 60 = Rs 120/kg).
2. Product names are cleaned (size removed) and fuzzy-matched. Kg never matches litres.
3. Your unit price is placed against competitors (cheapest / middle / most expensive).
4. Rules (see `core/recommend.py`): underpriced and selling well = raise towards the market middle (max 10% per step);
   overpriced and sales falling = lower towards the middle; premium and still selling = keep;
   low stock with strong demand = small raise; no data = keep.
5. Guardrail: final price = max(suggestion, cost x (1 + minimum margin)).
6. Profit effect uses an elasticity learned from your own sales (log-log regression) or a typical -1.2.

## Legal data sources

PriceWise does **not** scrape any website. Competitor prices come only from:
- CSV files the owner provides (own price checks, supplier lists, price lists)
- public government price data (for example Department of Consumer Affairs retail prices)
- official marketplace or partner APIs that allow this use
- the clearly labelled synthetic DEMO data in `data/` (made up, not real market prices)

## Project layout

```
app.py                  Streamlit UI only
core/units.py           pack size parsing, unit prices
core/matching.py        product matching
core/position.py        min / median / max and percentile
core/recommend.py       recommendation engine + guardrail
core/simulator.py       what-if simulator
core/elasticity.py      price elasticity estimate
core/demand.py          festival flag (dates are approximate - update yearly)
core/data_io.py         CSV reading and validation
core/pipeline.py        runs everything for all products
generate_sample_data.py synthetic demo data
tests/                  pytest tests
```
