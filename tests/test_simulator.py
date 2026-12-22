"""Unit tests for Phase 5 picker simulator and baseline strategies (src/simulator.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.simulator import (
    build_abc_slotting,
    build_random_slotting,
    evaluate_layout,
    simulate_order_distance,
)
from src.warehouse import (
    WarehouseConfig,
    build_warehouse_slots,
    compute_depot_distances,
    compute_distance_matrix,
)


def _make_small_warehouse() -> tuple[np.ndarray, np.ndarray]:
    """Create a small 4-aisle x 3-bay (24-slot) warehouse for unit testing."""
    cfg = WarehouseConfig(num_aisles=4, bays_per_aisle=3, aisle_spacing=3.0, bay_length=1.5)
    slots = build_warehouse_slots(cfg)
    depot_d = compute_depot_distances(slots)
    dist_m = compute_distance_matrix(slots, aisle_length=cfg.aisle_length)
    return dist_m, depot_d


def test_single_item_order_returns_twice_depot_distance() -> None:
    """A 1-item order walks depot -> slot -> depot = 2 * depot_distances[slot]."""
    dist_m, depot_d = _make_small_warehouse()
    sku_to_slot = {"SKU_A": 7}

    d = simulate_order_distance(["SKU_A"], sku_to_slot, dist_m, depot_d)
    assert d == pytest.approx(2.0 * depot_d[7])


def test_empty_order_returns_zero() -> None:
    """An empty order incurs 0.0 travel distance."""
    dist_m, depot_d = _make_small_warehouse()
    assert simulate_order_distance([], {"SKU_A": 0}, dist_m, depot_d) == 0.0


def test_nearest_neighbor_route_exact_hand_calculation() -> None:
    """Verify deterministic Nearest-Neighbor TSP distance on a tiny 3-slot graph."""
    depot_d = np.array([2.0, 5.0, 10.0])
    dist_m = np.array(
        [
            [0.0, 4.0, 9.0],
            [4.0, 0.0, 3.0],
            [9.0, 3.0, 0.0],
        ]
    )
    sku_to_slot = {"A": 0, "B": 1, "C": 2}
    # Expected route: depot -> 0 (2) -> 1 (4) -> 2 (3) -> depot (10) = 19.0
    d = simulate_order_distance(["C", "A", "B", "A"], sku_to_slot, dist_m, depot_d)
    assert d == pytest.approx(19.0)


def test_random_slotting_is_deterministic_with_same_seed() -> None:
    """Same seed produces identical unique slot assignments."""
    skus = [f"SKU_{i:02d}" for i in range(12)]
    layout_1 = build_random_slotting(skus, num_slots=24, seed=42)
    layout_2 = build_random_slotting(skus, num_slots=24, seed=42)

    assert layout_1 == layout_2
    assert len(set(layout_1.values())) == len(skus)


def test_abc_slotting_beats_random_on_skewed_demand() -> None:
    """ABC velocity slotting achieves strictly lower total distance than Random."""
    dist_m, depot_d = _make_small_warehouse()
    skus = [f"SKU_{i:02d}" for i in range(24)]

    # Heavily skewed demand: SKU_00 and SKU_01 dominate orders
    order_rows: list[tuple[str, str]] = []
    for i in range(60):
        order_rows.append((f"O_HOT_{i}", "SKU_00"))
        if i % 2 == 0:
            order_rows.append((f"O_HOT_{i}", "SKU_01"))
    for idx, sku in enumerate(skus[2:], start=2):
        order_rows.append((f"O_COLD_{idx}", sku))

    orders_df = pd.DataFrame(order_rows, columns=["InvoiceNo", "StockCode"])
    velocity_df = (
        orders_df.groupby("StockCode")["InvoiceNo"]
        .nunique()
        .reset_index(name="order_count")
        .sort_values(by=["order_count", "StockCode"], ascending=[False, True])
        .reset_index(drop=True)
    )

    random_layout = build_random_slotting(skus, num_slots=len(depot_d), seed=42)
    abc_layout = build_abc_slotting(velocity_df, depot_d)

    random_metrics = evaluate_layout(orders_df, random_layout, dist_m, depot_d)
    abc_metrics = evaluate_layout(orders_df, abc_layout, dist_m, depot_d)

    assert abc_metrics["num_orders_evaluated"] == random_metrics["num_orders_evaluated"]
    assert abc_metrics["total_distance"] < random_metrics["total_distance"]
