"""Unit tests for Phase 3 market basket analysis (src/market_basket.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.market_basket import (
    build_affinity_matrix,
    build_basket_matrix,
    compute_sku_velocity,
    load_train_orders,
    mine_association_rules,
    run_market_basket,
)


def _make_toy_orders() -> pd.DataFrame:
    """Create a synthetic 3-order toy dataset with duplicate lines and varied quantities.

    Orders:
        O1: SKU_A (qty 10), SKU_B (qty 5), SKU_A (qty 2, duplicate line in same order)
        O2: SKU_A (qty 1), SKU_B (qty 1), SKU_C (qty 20)
        O3: SKU_B (qty 3), SKU_C (qty 4)

    Expected unique order appearances (velocity):
        SKU_B: 3, SKU_A: 2, SKU_C: 2

    Expected pairwise co-occurrences:
        (SKU_A, SKU_B): 2 (O1, O2)
        (SKU_A, SKU_C): 1 (O2)
        (SKU_B, SKU_C): 2 (O2, O3)
    """
    return pd.DataFrame(
        {
            "InvoiceNo": ["O1", "O1", "O1", "O2", "O2", "O2", "O3", "O3"],
            "StockCode": ["SKU_A", "SKU_B", "SKU_A", "SKU_A", "SKU_B", "SKU_C", "SKU_B", "SKU_C"],
            "Quantity": [10, 5, 2, 1, 1, 20, 3, 4],
        }
    )


def test_build_basket_matrix_is_strictly_boolean() -> None:
    """Basket matrix uses strictly bool dtype and presence/absence semantics."""
    basket = build_basket_matrix(_make_toy_orders())

    assert basket.shape == (3, 3)
    assert list(basket.columns) == ["SKU_A", "SKU_B", "SKU_C"]
    assert all(dtype == np.dtype(bool) for dtype in basket.dtypes)
    assert bool(basket.loc["O1", "SKU_A"]) is True
    assert bool(basket.loc["O1", "SKU_C"]) is False


def test_affinity_matrix_symmetry_zero_diagonal_and_exact_counts() -> None:
    """Affinity matrix is symmetric, zero-diagonal, NaN-free, and matches hand counts."""
    basket = build_basket_matrix(_make_toy_orders())
    affinity = build_affinity_matrix(basket)

    assert affinity.shape == (3, 3)
    assert not affinity.isna().any().any()
    assert (affinity.values == affinity.values.T).all()
    assert (np.diag(affinity.values) == 0).all()

    assert affinity.loc["SKU_A", "SKU_B"] == 2
    assert affinity.loc["SKU_B", "SKU_A"] == 2
    assert affinity.loc["SKU_A", "SKU_C"] == 1
    assert affinity.loc["SKU_C", "SKU_A"] == 1
    assert affinity.loc["SKU_B", "SKU_C"] == 2
    assert affinity.loc["SKU_C", "SKU_B"] == 2


def test_sku_velocity_counts_unique_orders_not_quantities() -> None:
    """Velocity reflects unique order appearances, ignoring quantities and duplicate lines."""
    velocity = compute_sku_velocity(_make_toy_orders()).set_index("StockCode")

    assert list(velocity.columns) == ["order_count", "velocity_share"]
    assert velocity.loc["SKU_B", "order_count"] == 3
    assert velocity.loc["SKU_A", "order_count"] == 2
    assert velocity.loc["SKU_C", "order_count"] == 2
    assert velocity["velocity_share"].sum() == pytest.approx(1.0)


def test_mine_association_rules_formats_strings_cleanly() -> None:
    """FP-Growth rules format antecedents and consequents as clean strings, not frozensets."""
    # Construct 4 orders so (A, B) has lift > 1.2
    orders = pd.DataFrame(
        {
            "InvoiceNo": ["O1", "O1", "O2", "O2", "O3", "O4"],
            "StockCode": ["SKU_A", "SKU_B", "SKU_A", "SKU_B", "SKU_C", "SKU_D"],
            "Quantity": [1] * 6,
        }
    )
    basket = build_basket_matrix(orders)
    frequent_itemsets, rules = mine_association_rules(
        basket,
        min_support=0.25,
        min_confidence=0.5,
        min_lift=1.2,
        max_len=2,
    )

    assert not frequent_itemsets.empty
    assert not rules.empty
    assert all(isinstance(v, str) and "frozenset" not in v for v in rules["antecedents"])
    assert all(isinstance(v, str) and "frozenset" not in v for v in rules["consequents"])
    assert (rules["lift"] >= 1.2).all()


def test_no_test_orders_leakage(tmp_path: Path) -> None:
    """Market basket pipeline only reads train_orders.parquet and rejects test_orders.parquet."""
    train_path = tmp_path / "train_orders.parquet"
    _make_toy_orders().to_parquet(train_path, index=False)

    # Pipeline succeeds even when no test_orders.parquet exists in tmp_path
    summary = run_market_basket(
        train_path=train_path,
        processed_dir=tmp_path,
        min_support=0.25,
        min_confidence=0.1,
        min_lift=1.0,
    )
    assert summary["n_train_orders"] == 3
    assert (tmp_path / "association_rules.csv").exists()
    assert (tmp_path / "affinity_matrix.parquet").exists()
    assert (tmp_path / "sku_velocity.csv").exists()

    # Explicitly calling load_train_orders with test_orders.parquet is rejected
    with pytest.raises(ValueError, match="Data hygiene violation"):
        load_train_orders(tmp_path / "test_orders.parquet")
