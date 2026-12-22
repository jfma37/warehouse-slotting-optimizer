"""Unit tests for Phase 4 virtual warehouse layout and distance matrix (src/warehouse.py)."""

from __future__ import annotations

import numpy as np
import pytest

from src.warehouse import (
    WarehouseConfig,
    build_warehouse_slots,
    compute_depot_distances,
    compute_distance_matrix,
)


def _get_slot_id(slots_df, aisle: int, bay: int, side: str = "L") -> int:
    """Helper to look up a slot_id by (aisle, bay, side)."""
    match = slots_df.loc[
        (slots_df["aisle"] == aisle)
        & (slots_df["bay"] == bay)
        & (slots_df["side"] == side),
        "slot_id",
    ]
    assert len(match) == 1
    return int(match.iloc[0])


def test_distance_matrix_symmetry_zero_diagonal_and_non_negative() -> None:
    """Distance matrix is symmetric, zero-diagonal, and strictly non-negative."""
    config = WarehouseConfig()
    slots = build_warehouse_slots(config)
    dist = compute_distance_matrix(slots, aisle_length=config.aisle_length)

    assert dist.shape == (200, 200)
    assert np.allclose(dist, dist.T)
    assert np.allclose(np.diag(dist), 0.0)
    assert (dist >= 0.0).all()


def test_distance_matrix_satisfies_triangle_inequality_on_random_triplets() -> None:
    """Triangle inequality D[a, c] <= D[a, b] + D[b, c] holds on 100 random triplets."""
    config = WarehouseConfig()
    slots = build_warehouse_slots(config)
    dist = compute_distance_matrix(slots, aisle_length=config.aisle_length)

    rng = np.random.default_rng(42)
    triplets = rng.integers(0, len(slots), size=(100, 3))

    for a, b, c in triplets:
        assert dist[a, c] <= dist[a, b] + dist[b, c] + 1e-9


def test_hand_calculated_same_aisle_and_cross_aisle_distances() -> None:
    """Verify exact distances for same-aisle, bottom-cross-aisle, and top-cross-aisle routes."""
    config = WarehouseConfig(num_aisles=10, bays_per_aisle=10, aisle_spacing=3.0, bay_length=1.5)
    assert config.aisle_length == pytest.approx(16.5)

    slots = build_warehouse_slots(config)
    dist = compute_distance_matrix(slots, aisle_length=config.aisle_length)

    # 1. Same aisle: (aisle=2, bay=1, y=3.0) <-> (aisle=2, bay=7, y=12.0) => |3.0 - 12.0| = 9.0
    s_same_a = _get_slot_id(slots, aisle=2, bay=1, side="L")
    s_same_b = _get_slot_id(slots, aisle=2, bay=7, side="R")
    assert dist[s_same_a, s_same_b] == pytest.approx(9.0)

    # 2. Different aisles near bottom cross-aisle (routes via y = 0):
    # (aisle=0, bay=0 => x=0.0, y=1.5) <-> (aisle=2, bay=1 => x=6.0, y=3.0)
    # via bottom: |0 - 6| + (1.5 + 3.0) = 10.5; via top: 6 + (15.0 + 13.5) = 34.5
    s_bot_a = _get_slot_id(slots, aisle=0, bay=0, side="L")
    s_bot_b = _get_slot_id(slots, aisle=2, bay=1, side="L")
    assert dist[s_bot_a, s_bot_b] == pytest.approx(10.5)

    # 3. Different aisles near top cross-aisle (routes via y = L = 16.5):
    # (aisle=1, bay=9 => x=3.0, y=15.0) <-> (aisle=4, bay=8 => x=12.0, y=13.5)
    # via top: |3 - 12| + ((16.5 - 15.0) + (16.5 - 13.5)) = 9.0 + (1.5 + 3.0) = 13.5
    # via bottom: 9.0 + (15.0 + 13.5) = 37.5
    s_top_a = _get_slot_id(slots, aisle=1, bay=9, side="L")
    s_top_b = _get_slot_id(slots, aisle=4, bay=8, side="R")
    assert dist[s_top_a, s_top_b] == pytest.approx(13.5)


def test_depot_distances_exact_values() -> None:
    """Depot distances match |x - 0| + y across the warehouse grid."""
    config = WarehouseConfig()
    slots = build_warehouse_slots(config)
    depot_d = compute_depot_distances(slots)

    assert depot_d.shape == (200,)
    assert depot_d.min() == pytest.approx(1.5)
    assert depot_d.max() == pytest.approx(42.0)
    assert depot_d.mean() == pytest.approx(21.75)

    # Specific slot check: aisle=3 (x=9.0), bay=4 (y=7.5) => 16.5
    slot = _get_slot_id(slots, aisle=3, bay=4, side="L")
    assert depot_d[slot] == pytest.approx(16.5)
