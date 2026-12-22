"""Data ingestion, cleaning, and chronological train/test splitting for e-commerce orders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_SEED = 42


def find_raw_dataset(raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    """Return the first supported raw dataset file (.xlsx, .xls, or .csv) in ``raw_dir``."""
    supported_suffixes = (".xlsx", ".xls", ".csv")
    candidates = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in supported_suffixes
    )
    if not candidates:
        raise FileNotFoundError(f"No supported dataset (.xlsx, .xls, .csv) found in {raw_dir}")
    return candidates[0]


def load_raw_orders(
    raw_dir: Path = DEFAULT_RAW_DIR,
    file_path: Path | None = None,
) -> pd.DataFrame:
    """Load the raw e-commerce orders dataset from ``data/raw/``."""
    target = file_path if file_path is not None else find_raw_dataset(raw_dir)
    suffix = target.suffix.lower()
    dtype_overrides = {"InvoiceNo": str, "StockCode": str}

    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(target, dtype=dtype_overrides)
    if suffix == ".csv":
        return pd.read_csv(target, dtype=dtype_overrides)
    raise ValueError(f"Unsupported raw dataset format: {target.suffix}")


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw order rows by removing nulls, cancellations, and invalid values.

    Steps:
    - Drop rows missing ``InvoiceNo`` or ``StockCode``.
    - Trim whitespace on ``InvoiceNo`` and ``StockCode`` and drop empty strings.
    - Drop cancelled invoices whose ``InvoiceNo`` starts with ``"C"`` (case-insensitive).
    - Coerce ``Quantity`` and ``UnitPrice`` to numeric and keep strictly positive rows.
    - Standardize ``Description`` (trim, collapse whitespace, uppercase).
    - Parse ``InvoiceDate`` as datetime and drop unparseable timestamps.
    """
    cleaned = df.copy()

    # Drop missing InvoiceNo or StockCode before string normalization
    cleaned = cleaned.dropna(subset=["InvoiceNo", "StockCode"])

    cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype(str).str.strip()
    cleaned["StockCode"] = cleaned["StockCode"].astype(str).str.strip()

    # Remove empty identifiers and cancelled invoices ("C...")
    valid_ids = (cleaned["InvoiceNo"] != "") & (cleaned["StockCode"] != "")
    not_cancelled = ~cleaned["InvoiceNo"].str.upper().str.startswith("C")
    cleaned = cleaned.loc[valid_ids & not_cancelled].copy()

    # Keep strictly positive Quantity and UnitPrice
    cleaned["Quantity"] = pd.to_numeric(cleaned["Quantity"], errors="coerce")
    cleaned["UnitPrice"] = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
    cleaned = cleaned.loc[(cleaned["Quantity"] > 0) & (cleaned["UnitPrice"] > 0)].copy()

    # Standardize Description
    if "Description" in cleaned.columns:
        cleaned["Description"] = (
            cleaned["Description"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.upper()
        )

    # Parse InvoiceDate as datetime
    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"], errors="coerce")
    cleaned = cleaned.dropna(subset=["InvoiceDate"]).copy()

    return cleaned.reset_index(drop=True)


def filter_quantity_outliers(df: pd.DataFrame, quantile: float = 0.99) -> pd.DataFrame:
    """Remove bulk/wholesale outlier rows where ``Quantity`` exceeds ``quantile``."""
    if df.empty:
        return df.copy()
    threshold = float(df["Quantity"].quantile(quantile))
    return df.loc[df["Quantity"] <= threshold].reset_index(drop=True)


def filter_top_n_skus(df: pd.DataFrame, top_n: int = 200) -> pd.DataFrame:
    """Keep only the top ``top_n`` most frequently picked SKUs by unique order count."""
    if top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    if df.empty:
        return df.copy()

    sku_counts = (
        df.groupby("StockCode")["InvoiceNo"]
        .nunique()
        .reset_index(name="order_count")
        .sort_values(by=["order_count", "StockCode"], ascending=[False, True])
    )
    top_skus = set(sku_counts.head(top_n)["StockCode"])
    return df.loc[df["StockCode"].isin(top_skus)].reset_index(drop=True)


def chronological_order_split(
    df: pd.DataFrame,
    train_ratio: float = 0.75,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split orders chronologically without leaking any single order across train/test.

    Orders are sorted by their order timestamp (earliest ``InvoiceDate`` per ``InvoiceNo``),
    with deterministic tie-breaking by ``InvoiceNo``. The first ``train_ratio`` fraction of
    unique orders goes to train and the remainder to test.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be strictly between 0 and 1")
    if df.empty:
        return df.copy(), df.copy()

    order_dates = (
        df.groupby("InvoiceNo", as_index=False)["InvoiceDate"]
        .min()
        .sort_values(by=["InvoiceDate", "InvoiceNo"], ascending=[True, True])
        .reset_index(drop=True)
    )

    n_orders = len(order_dates)
    if n_orders < 2:
        raise ValueError("At least 2 unique orders are required to perform a train/test split")

    split_idx = max(1, min(int(n_orders * train_ratio), n_orders - 1))
    train_invoices = set(order_dates.iloc[:split_idx]["InvoiceNo"])
    test_invoices = set(order_dates.iloc[split_idx:]["InvoiceNo"])

    train_df = df.loc[df["InvoiceNo"].isin(train_invoices)].reset_index(drop=True)
    test_df = df.loc[df["InvoiceNo"].isin(test_invoices)].reset_index(drop=True)
    return train_df, test_df


def compute_basket_stats(df: pd.DataFrame) -> dict[str, float]:
    """Compute mean, median, and 95th-percentile distinct SKUs per order."""
    if df.empty:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    basket_sizes = df.groupby("InvoiceNo")["StockCode"].nunique()
    return {
        "mean": round(float(basket_sizes.mean()), 4),
        "median": round(float(basket_sizes.median()), 4),
        "p95": round(float(np.percentile(basket_sizes, 95)), 4),
    }


def compute_abc_classification(train_df: pd.DataFrame) -> pd.DataFrame:
    """Assign ABC Pareto classes (A: top 80%, B: next 15%, C: bottom 5%) from train picks."""
    if train_df.empty:
        return pd.DataFrame(
            columns=["StockCode", "pick_count", "pick_share", "cum_share", "abc_class"]
        )

    sku_picks = (
        train_df.groupby("StockCode")["InvoiceNo"]
        .nunique()
        .reset_index(name="pick_count")
        .sort_values(by=["pick_count", "StockCode"], ascending=[False, True])
        .reset_index(drop=True)
    )
    total_picks = sku_picks["pick_count"].sum()
    sku_picks["pick_share"] = sku_picks["pick_count"] / total_picks
    sku_picks["cum_share"] = sku_picks["pick_share"].cumsum()

    # Use prior cumulative share so the SKU crossing a boundary belongs to the higher class
    prev_cum = sku_picks["cum_share"].shift(1, fill_value=0.0)
    sku_picks["abc_class"] = np.where(
        prev_cum < 0.80,
        "A",
        np.where(prev_cum < 0.95, "B", "C"),
    )
    return sku_picks


def compute_eda_summary(
    raw_row_count: int,
    cleaned_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build a JSON-serializable EDA and ABC Pareto summary dictionary."""
    abc_df = compute_abc_classification(train_df)
    total_train_skus = int(len(abc_df))
    total_train_picks = int(abc_df["pick_count"].sum()) if total_train_skus else 0

    abc_summary: dict[str, dict[str, float | int]] = {}
    for cls in ("A", "B", "C"):
        subset = abc_df.loc[abc_df["abc_class"] == cls]
        sku_count = int(len(subset))
        pick_count = int(subset["pick_count"].sum())
        abc_summary[cls] = {
            "sku_count": sku_count,
            "sku_pct": round(100.0 * sku_count / total_train_skus, 2) if total_train_skus else 0.0,
            "pick_count": pick_count,
            "pick_pct": (
                round(100.0 * pick_count / total_train_picks, 2) if total_train_picks else 0.0
            ),
        }

    return {
        "raw_rows": int(raw_row_count),
        "cleaned_rows": int(len(cleaned_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "unique_orders": {
            "overall": int(cleaned_df["InvoiceNo"].nunique()),
            "train": int(train_df["InvoiceNo"].nunique()),
            "test": int(test_df["InvoiceNo"].nunique()),
        },
        "unique_skus": {
            "overall": int(cleaned_df["StockCode"].nunique()),
            "train": int(train_df["StockCode"].nunique()),
            "test": int(test_df["StockCode"].nunique()),
        },
        "date_range": {
            "train_start": str(train_df["InvoiceDate"].min()) if not train_df.empty else None,
            "train_end": str(train_df["InvoiceDate"].max()) if not train_df.empty else None,
            "test_start": str(test_df["InvoiceDate"].min()) if not test_df.empty else None,
            "test_end": str(test_df["InvoiceDate"].max()) if not test_df.empty else None,
        },
        "basket_size": {
            "overall": compute_basket_stats(cleaned_df),
            "train": compute_basket_stats(train_df),
            "test": compute_basket_stats(test_df),
        },
        "abc_pareto_train": abc_summary,
    }


def run_data_prep(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    top_n: int = 200,
    outlier_quantile: float = 0.99,
    train_ratio: float = 0.75,
) -> dict[str, Any]:
    """Execute the full Phase 2 data preparation pipeline and persist artifacts."""
    raw_df = load_raw_orders(raw_dir=raw_dir)
    raw_row_count = len(raw_df)

    cleaned_df = clean_orders(raw_df)
    cleaned_df = filter_quantity_outliers(cleaned_df, quantile=outlier_quantile)
    cleaned_df = filter_top_n_skus(cleaned_df, top_n=top_n)

    train_df, test_df = chronological_order_split(cleaned_df, train_ratio=train_ratio)
    summary = compute_eda_summary(raw_row_count, cleaned_df, train_df, test_df)

    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(processed_dir / "train_orders.parquet", index=False)
    test_df.to_parquet(processed_dir / "test_orders.parquet", index=False)
    with (processed_dir / "eda_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


if __name__ == "__main__":
    eda_summary = run_data_prep()
    print(json.dumps(eda_summary, indent=2))
