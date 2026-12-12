"""Reading and validating the three CSV files. Errors are written for shop owners."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

from .units import normalize_unit

REQUIRED = {
    "products": ["product_id", "name", "pack_size", "unit", "cost", "current_price", "stock"],
    "sales": ["date", "product_id", "units_sold", "price"],
    "competitors": ["competitor", "product_name", "pack_size", "unit", "price", "date"],
}


class DataError(Exception):
    """A problem with the user's data that can be shown as a friendly message."""


def read_csv_safely(source, label: str) -> pd.DataFrame:
    """Read a CSV path or uploaded file; raise DataError instead of crashing."""
    last_error = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, encoding=encoding)
        except pd.errors.EmptyDataError:
            raise DataError(f"The {label} file is empty. Please upload a CSV with a header row and data.") from None
        except pd.errors.ParserError as exc:
            last_error = exc
            break
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    raise DataError(
        f"I could not read the {label} file as a CSV ({type(last_error).__name__}). "
        "Please save it again as a plain CSV file."
    )


def load_demo_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three demo CSVs (products, sales, competitors)."""
    return (
        read_csv_safely(Path(data_dir) / "my_products.csv", "products"),
        read_csv_safely(Path(data_dir) / "my_sales.csv", "sales"),
        read_csv_safely(Path(data_dir) / "competitor_prices.csv", "competitors"),
    )


def _prepare(raw: pd.DataFrame, kind: str) -> pd.DataFrame:
    if raw is None or len(raw.columns) == 0:
        raise DataError(f"The {kind} file is empty. Please upload a CSV with a header row and data.")
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED[kind] if c not in df.columns]
    if missing:
        raise DataError(
            f"The {kind} file is missing column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED[kind])}."
        )
    if df.empty:
        raise DataError(f"The {kind} file has a header but no data rows.")
    return df[REQUIRED[kind]].copy()


def _safe_unit(value):
    try:
        return normalize_unit(value)
    except ValueError:
        return None


def clean_products(raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Validate the product catalogue. Returns (clean rows, warnings)."""
    df = _prepare(raw, "products")
    notes: List[str] = []
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["name"] = df["name"].astype(str).str.strip()
    for col in ("pack_size", "cost", "current_price", "stock"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["unit"] = df["unit"].map(_safe_unit)

    bad = (
        df["product_id"].isin(["", "nan", "None"])
        | df["name"].isin(["", "nan", "None"])
        | df[["pack_size", "cost", "current_price"]].isna().any(axis=1)
        | df["unit"].isna()
        | (df["pack_size"] <= 0)
        | (df["cost"] <= 0)
        | (df["current_price"] <= 0)
    )
    if bad.any():
        notes.append(
            f"{int(bad.sum())} product row(s) were skipped because of a missing or invalid "
            "name, size, unit, cost or price (cost and price must be above zero)."
        )
    df = df[~bad].copy()

    bad_stock = df["stock"].isna() | (df["stock"] < 0)
    if bad_stock.any():
        notes.append(f"{int(bad_stock.sum())} product(s) had a missing or negative stock; it was treated as 0.")
    df.loc[bad_stock, "stock"] = 0

    dup = df["product_id"].duplicated(keep="first")
    if dup.any():
        notes.append(f"{int(dup.sum())} duplicate product_id row(s) were ignored (the first one is used).")
        df = df[~dup]

    loss = df[df["cost"] > df["current_price"]]
    if not loss.empty:
        names = ", ".join(loss["name"].head(5))
        notes.append(f"{len(loss)} product(s) are sold below cost right now (for example: {names}).")

    if df.empty:
        raise DataError("No usable product rows were found. Please check your products file.")
    return df.reset_index(drop=True), notes


def clean_sales(raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Validate the sales history. Returns (clean rows, warnings)."""
    df = _prepare(raw, "sales")
    notes: List[str] = []
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    bad = df["date"].isna() | df["units_sold"].isna() | df["price"].isna() | (df["units_sold"] < 0) | (df["price"] <= 0)
    if bad.any():
        notes.append(f"{int(bad.sum())} sales row(s) were skipped (bad date, units or price).")
    df = df[~bad]
    if df.empty:
        notes.append("No usable sales rows were found, so demand-based advice is limited.")
    return df.reset_index(drop=True), notes


def clean_competitors(raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Validate competitor prices. Returns (clean rows, warnings)."""
    df = _prepare(raw, "competitors")
    notes: List[str] = []
    df["competitor"] = df["competitor"].astype(str).str.strip()
    df["product_name"] = df["product_name"].astype(str).str.strip()
    df["pack_size"] = pd.to_numeric(df["pack_size"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["unit"] = df["unit"].map(_safe_unit)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["date"] = df["date"].fillna(pd.Timestamp.today().normalize())
    bad = df["pack_size"].isna() | df["price"].isna() | df["unit"].isna() | (df["pack_size"] <= 0) | (df["price"] <= 0)
    if bad.any():
        notes.append(f"{int(bad.sum())} competitor price row(s) were skipped (bad size, unit or price).")
    df = df[~bad]
    if df.empty:
        notes.append("No usable competitor prices were found, so no market comparison is possible.")
    return df.reset_index(drop=True), notes
