"""Unit tests for Phase 6 Simulated Annealing QAP optimizer (src/optimizer.py)."""

from __future__ import annotations

import numpy as np
import pytest

from src.optimizer import (
    compute_full_costs,
    compute_swap_delta,
    run_simulated_annealing,
)
from src.warehouse import (
    WarehouseConfig,
    build_warehouse_slots,
    compute_depot_distances,
    compute_distance_matrix,
)


def _make_synthetic_problem(n_skus: int = 24, seed: int = 42):
    """Build a small 24-slot warehouse with synthetic velocity and symmetric affinity."""
    cfg = WarehouseConfig(num_aisles=4, bays_per_aisle=3, aisle_spacing=3.0, bay_length=1.5)
    slots = build_warehouse_slots(cfg)
    depot_d = compute_depot_distances(slots)
    dist_m = compute_distance_matrix(slots, aisle_length=cfg.aisle_length)

    rng = np.random.default_rng(seed)
    skus = [f"SKU_{i:02d}" for i in range(n_skus)]
    velocity = rng.integers(10, 500, size=n_skus).astype(np.float64)

    raw_aff = rng.integers(0, 50, size=(n_skus, n_skus)).astype(np.float64)
    affinity = 0.5 * (raw_aff + raw_aff.T)
    np.fill_diagonal(affinity, 0.0)

    return skus, velocity, affinity, dist_m, depot_d


def test_compute_swap_delta_matches_full_costs_over_100_random_swaps() -> None:
    """Critical correctness check: O(N) delta matches O(N^2) full recompute within 1e-9."""
    skus, velocity, affinity, dist_m, depot_d = _make_synthetic_problem(n_skus=24, seed=42)
    rng = np.random.default_rng(42)
    sku_slots = rng.permutation(len(skus)).astype(np.int64)

    v_curr, a_curr = compute_full_costs(sku_slots, velocity, affinity, dist_m, depot_d)

    for _ in range(100):
        i, j = rng.choice(len(skus), size=2, replace=False)
        delta_v, delta_a = compute_swap_delta(
            int(i), int(j), sku_slots, velocity, affinity, dist_m, depot_d
        )

        swapped = sku_slots.copy()
        swapped[i], swapped[j] = swapped[j], swapped[i]
        v_new, a_new = compute_full_costs(swapped, velocity, affinity, dist_m, depot_d)

        assert delta_v == pytest.approx(v_new - v_curr, abs=1e-9)
        assert delta_a == pytest.approx(a_new - a_curr, abs=1e-9)

        # Advance state so we also verify chained swaps
        sku_slots = swapped
        v_curr, a_curr = v_new, a_new


def test_sa_returns_valid_bijection_and_is_deterministic() -> None:
    """Returned layout is a valid bijection and identical across runs with seed 42."""
    skus, velocity, affinity, dist_m, depot_d = _make_synthetic_problem(n_skus=24, seed=42)

    res_1 = run_simulated_annealing(
        skus=skus,
        velocity=velocity,
        affinity=affinity,
        distance_matrix=dist_m,
        depot_distances=depot_d,
        alpha=0.5,
        num_iterations=2_000,
        seed=42,
    )
    res_2 = run_simulated_annealing(
        skus=skus,
        velocity=velocity,
        affinity=affinity,
        distance_matrix=dist_m,
        depot_distances=depot_d,
        alpha=0.5,
        num_iterations=2_000,
        seed=42,
    )

    assert set(res_1.sku_to_slot.keys()) == set(skus)
    assert len(set(res_1.sku_to_slot.values())) == len(skus)
    assert res_1.best_objective == pytest.approx(res_2.best_objective, abs=1e-12)
    assert res_1.sku_to_slot == res_2.sku_to_slot
    assert res_1.best_objective <= res_1.initial_objective


def test_sa_alpha_one_moves_tightly_coupled_pair_closer() -> None:
    """With alpha=1.0, SA moves two strongly co-ordered SKUs closer than their initial slots."""
    cfg = WarehouseConfig(num_aisles=4, bays_per_aisle=3, aisle_spacing=3.0, bay_length=1.5)
    slots = build_warehouse_slots(cfg)
    depot_d = compute_depot_distances(slots)
    dist_m = compute_distance_matrix(slots, aisle_length=cfg.aisle_length)

    n_skus = len(slots)
    skus = [f"SKU_{i:02d}" for i in range(n_skus)]
    velocity = np.ones(n_skus, dtype=np.float64)

    # Only SKU_00 and SKU_23 have strong affinity, and they start at opposite ends of the warehouse
    affinity = np.zeros((n_skus, n_skus), dtype=np.float64)
    affinity[0, n_skus - 1] = 1000.0
    affinity[n_skus - 1, 0] = 1000.0

    initial_layout = {sku: idx for idx, sku in enumerate(skus)}
    initial_pair_dist = dist_m[initial_layout["SKU_00"], initial_layout[f"SKU_{n_skus - 1:02d}"]]
    assert initial_pair_dist > 0.0

    result = run_simulated_annealing(
        skus=skus,
        velocity=velocity,
        affinity=affinity,
        distance_matrix=dist_m,
        depot_distances=depot_d,
        initial_layout=initial_layout,
        alpha=1.0,
        num_iterations=3_000,
        seed=42,
    )

    final_pair_dist = dist_m[
        result.sku_to_slot["SKU_00"],
        result.sku_to_slot[f"SKU_{n_skus - 1:02d}"],
    ]
    assert final_pair_dist < initial_pair_dist
