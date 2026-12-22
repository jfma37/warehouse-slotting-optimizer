"""Unit tests for Phase 7 evaluation, alpha sweep, and economic impact (src/evaluation.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    compute_economic_impact,
    compute_pct_reduction,
    run_alpha_sweep,
)
from src.simulator import build_abc_slotting, evaluate_layout
from src.warehouse import (
    WarehouseConfig,
    build_warehouse_slots,
    compute_depot_distances,
    compute_distance_matrix,
)


def test_compute_economic_impact_exact_calendar_days() -> None:
    """Verify exact hand-calculated meters -> seconds -> hours -> annual cost savings."""
    # 4320 m / 1.2 m/s = 3600 s = 1.0 hour in test period
    # 365 / 73 = 5.0 annual factor -> 5.0 hours/yr * 22.0 USD/hr = 110.0 USD/yr
    impact = compute_economic_impact(
        distance_saved_m=4320.0,
        walking_speed_m_per_s=1.2,
        hourly_labor_cost=22.0,
        currency="USD",
        test_period_days=73.0,
    )

    assert impact["assumptions"]["annual_factor"] == pytest.approx(5.0)
    assert impact["results"]["hours_saved_test_period"] == pytest.approx(1.0)
    assert impact["results"]["projected_annual_distance_saved_m"] == pytest.approx(21600.0)
    assert impact["results"]["projected_annual_hours_saved"] == pytest.approx(5.0)
    assert impact["results"]["projected_annual_cost_savings"] == pytest.approx(110.0)


def test_compute_economic_impact_exact_order_volume() -> None:
    """Verify order-volume annualization mode computes exact annual savings."""
    # 8640 m / 1.2 m/s = 7200 s = 2.0 hours; 10000 / 1000 = 10x -> 20 hrs * 25 EUR = 500 EUR
    impact = compute_economic_impact(
        distance_saved_m=8640.0,
        walking_speed_m_per_s=1.2,
        hourly_labor_cost=25.0,
        currency="EUR",
        num_test_orders=1000,
        annual_order_volume=10000,
    )

    assert impact["assumptions"]["annualization_method"] == "order_volume"
    assert impact["assumptions"]["annual_factor"] == pytest.approx(10.0)
    assert impact["results"]["projected_annual_hours_saved"] == pytest.approx(20.0)
    assert impact["results"]["projected_annual_cost_savings"] == pytest.approx(500.0)


def test_compute_pct_reduction_accuracy() -> None:
    """Verify percentage reduction handles positive, zero, and negative savings."""
    assert compute_pct_reduction(1000.0, 900.0) == pytest.approx(10.0)
    assert compute_pct_reduction(1000.0, 1000.0) == pytest.approx(0.0)
    assert compute_pct_reduction(1000.0, 1050.0) == pytest.approx(-5.0)
    assert compute_pct_reduction(0.0, 100.0) == pytest.approx(0.0)


def test_run_alpha_sweep_covers_all_alphas_with_no_nans() -> None:
    """Alpha sweep produces one valid NaN-free row per requested alpha value."""
    cfg = WarehouseConfig(num_aisles=3, bays_per_aisle=2, aisle_spacing=3.0, bay_length=1.5)
    slots = build_warehouse_slots(cfg)
    depot_d = compute_depot_distances(slots)
    dist_m = compute_distance_matrix(slots, aisle_length=cfg.aisle_length)

    n_skus = len(slots)
    skus = [f"SKU_{i:02d}" for i in range(n_skus)]
    rng = np.random.default_rng(42)
    velocity = rng.integers(5, 100, size=n_skus).astype(np.float64)
    raw_aff = rng.integers(0, 20, size=(n_skus, n_skus)).astype(np.float64)
    affinity = 0.5 * (raw_aff + raw_aff.T)
    np.fill_diagonal(affinity, 0.0)

    vel_df = pd.DataFrame({"StockCode": skus, "order_count": velocity})
    abc_layout = build_abc_slotting(vel_df, depot_d)

    test_orders = pd.DataFrame(
        {
            "InvoiceNo": ["T1", "T1", "T2", "T2", "T3", "T3", "T3"],
            "StockCode": ["SKU_00", "SKU_01", "SKU_02", "SKU_03", "SKU_00", "SKU_04", "SKU_05"],
        }
    )
    abc_total = float(evaluate_layout(test_orders, abc_layout, dist_m, depot_d)["total_distance"])

    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    sweep_df, best_alpha, best_layout = run_alpha_sweep(
        skus=skus,
        velocity=velocity,
        affinity=affinity,
        distance_matrix=dist_m,
        depot_distances=depot_d,
        test_orders=test_orders,
        abc_layout=abc_layout,
        abc_test_total_distance=abc_total,
        alpha_values=alphas,
        num_iterations=500,
        seed=42,
    )

    assert list(sweep_df["alpha"]) == alphas
    assert not sweep_df.isna().any().any()
    assert best_alpha in alphas
    assert set(best_layout.keys()) == set(skus)
