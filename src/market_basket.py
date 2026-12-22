"""Market basket analysis via FP-Growth to compute association rules, SKU affinity, and velocity.

Data Hygiene:
    Reads ONLY ``data/processed/train_orders.parquet`` so ``test_orders.parquet`` is
    never leaked into association rule mining or affinity estimation.

Affinity Matrix Definition:
    By default (``normalize=None``), the symmetric ``N x N`` SKU affinity matrix stores
    **raw order co-occurrence counts** — the number of unique training orders containing
    both SKU ``i`` and SKU ``j``. The diagonal is set to ``0`` and all entries are
    non-null. Raw co-occurrence counts directly weight pairwise travel frequency in the
    downstream Quadratic Assignment Problem (QAP) slotting objective.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_TRAIN_PATH = DEFAULT_PROCESSED_DIR / "train_orders.parquet"


def load_train_orders(train_path: Path = DEFAULT_TRAIN_PATH) -> pd.DataFrame:
    """Load cleaned training orders from ``train_orders.parquet``."""
    if train_path.name == "test_orders.parquet":
        raise ValueError("Data hygiene violation: market basket analysis must never read test orders")
    if not train_path.exists():
        raise FileNotFoundError(f"Training orders file not found: {train_path}")
    return pd.read_parquet(train_path)


def build_basket_matrix(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Build a strictly Boolean ``InvoiceNo x StockCode`` presence/absence basket matrix."""
    if orders_df.empty:
        return pd.DataFrame(dtype=bool)

    deduped = orders_df[["InvoiceNo", "StockCode"]].drop_duplicates().copy()
    deduped["present"] = True

    basket = (
        deduped.pivot(index="InvoiceNo", columns="StockCode", values="present")
        .fillna(False)
        .astype(bool)
    )
    basket = basket.sort_index(axis=0).sort_index(axis=1)
    basket.columns.name = "StockCode"
    return basket


def _format_itemset(itemset: frozenset[Any]) -> str:
    """Convert an ``mlxtend`` frozenset of SKUs into a clean comma-separated string."""
    return ", ".join(sorted(str(item) for item in itemset))


def mine_association_rules(
    basket_df: pd.DataFrame,
    min_support: float = 0.005,
    min_confidence: float = 0.1,
    min_lift: float = 1.2,
    max_len: int | None = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mine frequent itemsets via FP-Growth and extract filtered association rules."""
    rule_columns = [
        "antecedents",
        "consequents",
        "antecedent support",
        "consequent support",
        "support",
        "confidence",
        "lift",
    ]
    if basket_df.empty:
        return pd.DataFrame(columns=["support", "itemsets"]), pd.DataFrame(columns=rule_columns)

    bool_basket = basket_df.astype(bool)
    frequent_itemsets = fpgrowth(
        bool_basket,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    if frequent_itemsets.empty:
        return frequent_itemsets, pd.DataFrame(columns=rule_columns)

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )
    if rules.empty:
        return frequent_itemsets, pd.DataFrame(columns=rule_columns)

    rules = rules.loc[rules["lift"] >= min_lift].copy()
    if rules.empty:
        return frequent_itemsets, pd.DataFrame(columns=rule_columns)

    rules["antecedents"] = rules["antecedents"].apply(_format_itemset)
    rules["consequents"] = rules["consequents"].apply(_format_itemset)
    rules = rules.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return frequent_itemsets, rules


def build_affinity_matrix(
    basket_df: pd.DataFrame,
    normalize: str | None = None,
) -> pd.DataFrame:
    """Compute a symmetric ``N x N`` SKU affinity matrix from a Boolean basket matrix.

    Args:
        basket_df: Boolean DataFrame (``InvoiceNo x StockCode``).
        normalize: Optional normalization mode:
            - ``None`` (default): raw order co-occurrence counts (``int64``).
            - ``"support"``: co-occurrence divided by total order count (``float64``).
            - ``"jaccard"``: Jaccard similarity ``|A & B| / |A | B|`` (``float64``).

    Returns:
        Symmetric DataFrame indexed and columned by sorted ``StockCode``, with a zero
        diagonal and no ``NaN`` values.
    """
    if basket_df.empty:
        return pd.DataFrame(dtype=np.int64)

    sorted_skus = sorted(str(sku) for sku in basket_df.columns)
    ordered = basket_df.reindex(columns=sorted_skus, fill_value=False)
    mat = ordered.to_numpy(dtype=np.int64)
    co_occur = mat.T @ mat

    if normalize is None:
        np.fill_diagonal(co_occur, 0)
        affinity = pd.DataFrame(co_occur, index=sorted_skus, columns=sorted_skus, dtype=np.int64)
    elif normalize == "support":
        n_orders = len(ordered)
        norm = co_occur.astype(np.float64) / float(n_orders)
        np.fill_diagonal(norm, 0.0)
        affinity = pd.DataFrame(norm, index=sorted_skus, columns=sorted_skus, dtype=np.float64)
    elif normalize == "jaccard":
        diag = np.diag(co_occur).astype(np.float64)
        union = diag[:, None] + diag[None, :] - co_occur.astype(np.float64)
        norm = np.divide(
            co_occur.astype(np.float64),
            union,
            out=np.zeros_like(union, dtype=np.float64),
            where=union > 0,
        )
        np.fill_diagonal(norm, 0.0)
        affinity = pd.DataFrame(norm, index=sorted_skus, columns=sorted_skus, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported normalize mode: {normalize!r}")

    affinity.index.name = "StockCode"
    affinity.columns.name = "StockCode"
    return affinity


def compute_sku_velocity(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Compute unique training order pick frequency and velocity share per SKU."""
    if orders_df.empty:
        return pd.DataFrame(columns=["StockCode", "order_count", "velocity_share"])

    velocity = (
        orders_df.groupby("StockCode")["InvoiceNo"]
        .nunique()
        .reset_index(name="order_count")
        .sort_values(by=["order_count", "StockCode"], ascending=[False, True])
        .reset_index(drop=True)
    )
    total_picks = float(velocity["order_count"].sum())
    velocity["velocity_share"] = velocity["order_count"] / total_picks if total_picks > 0 else 0.0
    return velocity


def run_market_basket(
    train_path: Path = DEFAULT_TRAIN_PATH,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    min_support: float = 0.005,
    min_confidence: float = 0.1,
    min_lift: float = 1.2,
    max_len: int | None = 2,
    normalize_affinity: str | None = None,
) -> dict[str, Any]:
    """Run Phase 3 market basket analysis on training orders and persist artifacts."""
    train_df = load_train_orders(train_path=train_path)
    basket_df = build_basket_matrix(train_df)
    frequent_itemsets, rules_df = mine_association_rules(
        basket_df,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
    )
    affinity_df = build_affinity_matrix(basket_df, normalize=normalize_affinity)
    velocity_df = compute_sku_velocity(train_df)

    processed_dir.mkdir(parents=True, exist_ok=True)
    rules_df.to_csv(processed_dir / "association_rules.csv", index=False)
    affinity_df.to_parquet(processed_dir / "affinity_matrix.parquet")
    velocity_df.to_csv(processed_dir / "sku_velocity.csv", index=False)

    top_rules = (
        rules_df[["antecedents", "consequents", "support", "confidence", "lift"]]
        .head(5)
        .to_dict(orient="records")
        if not rules_df.empty
        else []
    )
    top_velocity = velocity_df.head(5).to_dict(orient="records")

    return {
        "n_train_orders": int(len(basket_df)),
        "n_unique_skus": int(basket_df.shape[1]),
        "n_frequent_itemsets": int(len(frequent_itemsets)),
        "n_association_rules": int(len(rules_df)),
        "affinity_matrix_shape": list(affinity_df.shape),
        "top_5_rules_by_lift": top_rules,
        "top_5_skus_by_velocity": top_velocity,
    }


if __name__ == "__main__":
    summary = run_market_basket()
    print(json.dumps(summary, indent=2))
