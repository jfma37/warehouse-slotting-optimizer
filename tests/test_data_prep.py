"""Unit tests for Phase 2 data preparation pipeline (src/data_prep.py)."""

from __future__ import annotations

import pandas as pd

from src.data_prep import (
    chronological_order_split,
    clean_orders,
    compute_abc_classification,
    filter_quantity_outliers,
    filter_top_n_skus,
)


def _make_raw_orders() -> pd.DataFrame:
    """Create a small synthetic raw orders DataFrame with edge cases."""
    return pd.DataFrame(
        {
            "InvoiceNo": [
                " 1001 ",
                "1001",
                "C1002",
                "c1003",
                None,
                "1004",
                "1005",
                "1006",
                "1007",
                "1008",
            ],
            "StockCode": [
                " SKU_A ",
                "SKU_B",
                "SKU_A",
                "SKU_B",
                "SKU_A",
                None,
                "SKU_C",
                "SKU_D",
                "SKU_A",
                "SKU_B",
            ],
            "Description": [
                "  widget   alpha ",
                "Widget Beta",
                "Widget Alpha",
                "Widget Beta",
                "Widget Alpha",
                "Missing SKU",
                "Zero Qty",
                "Neg Price",
                "widget alpha",
                "widget beta",
            ],
            "Quantity": [2, 3, -1, 5, 1, 2, 0, 4, -3, 6],
            "InvoiceDate": [
                "2021-01-01 09:00:00",
                "2021-01-01 09:00:00",
                "2021-01-01 10:00:00",
                "2021-01-01 11:00:00",
                "2021-01-01 12:00:00",
                "2021-01-01 13:00:00",
                "2021-01-01 14:00:00",
                "2021-01-01 15:00:00",
                "2021-01-01 16:00:00",
                "2021-01-02 09:00:00",
            ],
            "UnitPrice": [10.0, 5.0, 10.0, 5.0, 10.0, 2.0, 3.0, -1.5, 10.0, 5.0],
        }
    )


def test_clean_orders_drops_invalid_rows_and_standardizes_fields() -> None:
    """Cancelled invoices, nulls, and non-positive quantities/prices are dropped."""
    cleaned = clean_orders(_make_raw_orders())

    # Only rows 0, 1 (InvoiceNo 1001) and row 9 (InvoiceNo 1008) are valid
    assert len(cleaned) == 3
    assert set(cleaned["InvoiceNo"]) == {"1001", "1008"}
    assert set(cleaned["StockCode"]) == {"SKU_A", "SKU_B"}
    assert (cleaned["Quantity"] > 0).all()
    assert (cleaned["UnitPrice"] > 0).all()
    assert cleaned.loc[0, "Description"] == "WIDGET ALPHA"
    assert pd.api.types.is_datetime64_any_dtype(cleaned["InvoiceDate"])


def test_chronological_split_no_order_leakage_and_ordered_timestamps() -> None:
    """No InvoiceNo appears in both splits and train timestamps are <= test timestamps."""
    df = pd.DataFrame(
        {
            "InvoiceNo": ["O4", "O1", "O1", "O3", "O2", "O2", "O5", "O6", "O7", "O8"],
            "StockCode": ["A", "A", "B", "C", "A", "C", "B", "A", "B", "C"],
            "Quantity": [1] * 10,
            "UnitPrice": [2.0] * 10,
            "InvoiceDate": pd.to_datetime(
                [
                    "2021-01-04 10:00:00",
                    "2021-01-01 10:00:00",
                    "2021-01-01 10:00:00",
                    "2021-01-03 10:00:00",
                    "2021-01-02 10:00:00",
                    "2021-01-02 10:00:00",
                    "2021-01-05 10:00:00",
                    "2021-01-06 10:00:00",
                    "2021-01-07 10:00:00",
                    "2021-01-08 10:00:00",
                ]
            ),
        }
    )

    train_df, test_df = chronological_order_split(df, train_ratio=0.75)

    train_orders = set(train_df["InvoiceNo"])
    test_orders = set(test_df["InvoiceNo"])

    assert len(train_orders) == 6
    assert len(test_orders) == 2
    assert train_orders.isdisjoint(test_orders)
    assert train_df["InvoiceDate"].max() <= test_df["InvoiceDate"].min()


def test_filter_top_n_skus_selects_most_frequent_by_unique_orders() -> None:
    """Top-N filtering ranks SKUs by distinct orders, not raw line-item count."""
    df = pd.DataFrame(
        {
            # SKU_1 appears in 3 unique orders
            # SKU_2 appears in 2 unique orders
            # SKU_3 appears 4 times but all in 1 unique order
            "InvoiceNo": ["O1", "O2", "O3", "O1", "O2", "O1", "O1", "O1", "O1"],
            "StockCode": [
                "SKU_1",
                "SKU_1",
                "SKU_1",
                "SKU_2",
                "SKU_2",
                "SKU_3",
                "SKU_3",
                "SKU_3",
                "SKU_3",
            ],
            "Quantity": [1] * 9,
        }
    )

    filtered = filter_top_n_skus(df, top_n=2)
    assert set(filtered["StockCode"]) == {"SKU_1", "SKU_2"}


def test_filter_quantity_outliers_drops_extreme_bulk_rows() -> None:
    """Rows above the configured quantity quantile are removed."""
    df = pd.DataFrame(
        {
            "InvoiceNo": [f"O{i}" for i in range(100)],
            "StockCode": ["SKU_A"] * 100,
            "Quantity": [5] * 99 + [10000],
        }
    )

    filtered = filter_quantity_outliers(df, quantile=0.99)
    assert len(filtered) == 99
    assert filtered["Quantity"].max() == 5


def test_compute_abc_classification_assigns_pareto_tiers() -> None:
    """ABC Pareto classification partitions SKUs into A, B, and C tiers."""
    rows = (
        [("SKU_A", f"O_A_{i}") for i in range(80)]
        + [("SKU_B", f"O_B_{i}") for i in range(15)]
        + [("SKU_C", f"O_C_{i}") for i in range(5)]
    )
    train_df = pd.DataFrame(rows, columns=["StockCode", "InvoiceNo"])

    abc = compute_abc_classification(train_df).set_index("StockCode")
    assert abc.loc["SKU_A", "abc_class"] == "A"
    assert abc.loc["SKU_B", "abc_class"] == "B"
    assert abc.loc["SKU_C", "abc_class"] == "C"
