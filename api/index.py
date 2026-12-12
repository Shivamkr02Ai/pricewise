"""Vercel-ready FastAPI backend for PriceWise pricing intelligence."""
from __future__ import annotations

import io
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.data_io import (  # noqa: E402
    REQUIRED,
    DataError,
    clean_competitors,
    clean_products,
    clean_sales,
    load_demo_data,
    read_csv_safely,
)
from core.pipeline import run_analysis  # noqa: E402
from core.simulator import simulate  # noqa: E402
from core.units import to_base  # noqa: E402

DATA_DIR = ROOT / "data"
PUBLIC_DIR = ROOT / "public"

app = FastAPI(title="PriceWise API", version="1.0.0")


class SimulateRequest(BaseModel):
    current_price: float = Field(..., gt=0)
    cost: float = Field(..., gt=0)
    units_30d: float = Field(..., ge=0)
    change_pct: float = Field(..., ge=-90, le=200)
    elasticity: Optional[float] = None
    min_margin_pct: float = Field(15.0, ge=0, le=50)


def _json_safe(val: Any) -> Any:
    """Convert numpy/pandas scalars and NaN/inf to plain JSON-safe values."""
    if val is None:
        return None
    if isinstance(val, (bool, str)):
        return val
    if hasattr(val, "item") and not isinstance(val, (bytes, bytearray)):
        val = val.item()
    if isinstance(val, float):
        return None if not math.isfinite(val) else val
    if isinstance(val, int):
        return val
    try:
        import pandas as pd  # local import to keep helper self-contained
        if pd.isna(val):
            return None
    except Exception:
        pass
    return str(val)


def _build_payload(
    raw_products,
    raw_sales,
    raw_comps,
    min_margin_pct: float,
    is_demo: bool,
) -> Dict[str, Any]:
    products, notes_p = clean_products(raw_products)
    sales, notes_s = clean_sales(raw_sales)
    comps, notes_c = clean_competitors(raw_comps)

    analysis = run_analysis(products, sales, comps, min_margin_pct / 100.0)
    res = analysis["results"]
    matches = analysis["matches"]

    results_list: List[Dict[str, Any]] = []
    for rec in res.to_dict(orient="records"):
        cleaned = {k: _json_safe(v) for k, v in rec.items()}
        base_qty, base_unit = to_base(float(rec["pack_size"]), str(rec["unit"]))
        cleaned["base_qty"] = base_qty
        cleaned["base_unit"] = base_unit
        cleaned["current_unit_price"] = round(float(rec["current_price"]) / base_qty, 2)
        cleaned["recommended_unit_price"] = round(float(rec["recommended_price"]) / base_qty, 2)
        results_list.append(cleaned)

    matches_payload: Dict[str, List[Dict[str, Any]]] = {}
    for pid, mdf in matches.items():
        if mdf is None or mdf.empty:
            matches_payload[str(pid)] = []
            continue
        cols = ["competitor", "product_name", "pack_size", "unit", "price", "unit_price", "match_score"]
        rows = []
        for mrec in mdf[cols].to_dict(orient="records"):
            rows.append({k: _json_safe(v) for k, v in mrec.items()})
        matches_payload[str(pid)] = rows

    counts = res["action"].value_counts().to_dict()
    profit_total = float(res.loc[res["action"] != "KEEP", "monthly_profit_change"].sum())
    festival = analysis.get("festival")

    return {
        "is_demo": is_demo,
        "min_margin_pct": min_margin_pct,
        "notes": notes_p + notes_s + notes_c,
        "festival": {"name": festival[0], "days": int(festival[1])} if festival else None,
        "summary": {
            "total_products": int(len(res)),
            "with_market_data": int((res["position_label"] != "No market data").sum()),
            "monthly_profit_impact": round(profit_total, 2),
            "counts": {
                "RAISE": int(counts.get("RAISE", 0)),
                "LOWER": int(counts.get("LOWER", 0)),
                "KEEP": int(counts.get("KEEP", 0)),
            },
        },
        "results": results_list,
        "matches": matches_payload,
    }


@app.get("/", response_class=HTMLResponse)
def serve_index():
    """Serve static frontend when running FastAPI directly (e.g. local uvicorn)."""
    index_file = PUBLIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/templates/{kind}")
def download_template(kind: str):
    key = kind.lower().strip()
    if key not in REQUIRED:
        raise HTTPException(status_code=404, detail="Unknown template type")
    csv_body = ",".join(REQUIRED[key]) + "\n"
    return Response(
        content=csv_body,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{key}_template.csv"'},
    )


@app.get("/api/demo")
def analyze_demo(min_margin_pct: float = Query(15.0, ge=0.0, le=50.0)):
    try:
        raw_products, raw_sales, raw_comps = load_demo_data(DATA_DIR)
        return _build_payload(raw_products, raw_sales, raw_comps, min_margin_pct, is_demo=True)
    except DataError as err:
        return JSONResponse(status_code=400, content={"detail": str(err)})


@app.post("/api/analyze")
async def analyze_uploads(
    min_margin_pct: float = Form(15.0),
    products: UploadFile = File(...),
    sales: UploadFile = File(...),
    competitors: UploadFile = File(...),
):
    if not (0.0 <= min_margin_pct <= 50.0):
        return JSONResponse(status_code=400, content={"detail": "Minimum profit margin must be between 0% and 50%."})
    try:
        p_df = read_csv_safely(io.BytesIO(await products.read()), "products")
        s_df = read_csv_safely(io.BytesIO(await sales.read()), "sales")
        c_df = read_csv_safely(io.BytesIO(await competitors.read()), "competitors")
        return _build_payload(p_df, s_df, c_df, min_margin_pct, is_demo=False)
    except DataError as err:
        return JSONResponse(status_code=400, content={"detail": str(err)})


@app.post("/api/simulate")
def simulate_price(req: SimulateRequest):
    sim = simulate(
        price=req.current_price,
        cost=req.cost,
        units=req.units_30d,
        change_pct=req.change_pct,
        elasticity=req.elasticity,
        min_margin=req.min_margin_pct / 100.0,
    )
    return {k: _json_safe(v) for k, v in sim.items()}
