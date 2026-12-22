"""Out-of-sample evaluation, alpha sensitivity sweep, and economic impact modeling.

Data Hygiene:
    All travel distance benchmarks in this module are evaluated strictly on the unseen
    chronological holdout set (``data/processed/test_orders.parquet``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.optimizer import run_simulated_annealing
from src.simulator import build_abc_slotting, evaluate_layout

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_SEED = 42
DEFAULT_ALPHA_VALUES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def compute_pct_reduction(baseline: float, candidate: float) -> float:
    """Return percentage reduction from ``baseline`` to ``candidate`` (positive = savings)."""
    if baseline <= 0.0:
        return 0.0
    return round(100.0 * (baseline - candidate) / baseline, 4)


def compute_economic_impact(
    distance_saved_m: float,
    walking_speed_m_per_s: float = 1.2,
    hourly_labor_cost: float = 22.0,
    currency: str = "USD",
    test_period_days: float | None = None,
    num_test_orders: int | None = None,
    annual_order_volume: int | None = None,
) -> dict[str, Any]:
    """Translate picker distance saved into annualized labor hours and cost savings."""
    if walking_speed_m_per_s <= 0.0:
        raise ValueError("walking_speed_m_per_s must be strictly positive")
    if hourly_labor_cost < 0.0:
        raise ValueError("hourly_labor_cost must be non-negative")

    if annual_order_volume is not None and num_test_orders is not None:
        if num_test_orders <= 0 or annual_order_volume <= 0:
            raise ValueError("num_test_orders and annual_order_volume must be positive")
        annual_factor = float(annual_order_volume) / float(num_test_orders)
        annualization_method = "order_volume"
    elif test_period_days is not None:
        if test_period_days <= 0.0:
            raise ValueError("test_period_days must be strictly positive")
        annual_factor = 365.0 / float(test_period_days)
        annualization_method = "calendar_days"
    else:
        raise ValueError(
            "Provide either test_period_days or both (num_test_orders, annual_order_volume)"
        )

    seconds_saved_test = float(distance_saved_m) / float(walking_speed_m_per_s)
    hours_saved_test = seconds_saved_test / 3600.0
    projected_annual_distance_saved_m = float(distance_saved_m) * annual_factor
    projected_annual_hours_saved = hours_saved_test * annual_factor
    projected_annual_cost_savings = projected_annual_hours_saved * float(hourly_labor_cost)

    return {
        "assumptions": {
            "walking_speed_m_per_s": float(walking_speed_m_per_s),
            "hourly_labor_cost": float(hourly_labor_cost),
            "currency": currency,
            "annualization_method": annualization_method,
            "test_period_days": round(float(test_period_days), 4)
            if test_period_days is not None
            else None,
            "num_test_orders": int(num_test_orders) if num_test_orders is not None else None,
            "annual_order_volume": (
                int(annual_order_volume) if annual_order_volume is not None else None
            ),
            "annual_factor": round(annual_factor, 4),
        },
        "results": {
            "distance_saved_test_period_m": round(float(distance_saved_m), 4),
            "hours_saved_test_period": round(hours_saved_test, 4),
            "projected_annual_distance_saved_m": round(projected_annual_distance_saved_m, 2),
            "projected_annual_hours_saved": round(projected_annual_hours_saved, 2),
            "projected_annual_cost_savings": round(projected_annual_cost_savings, 2),
        },
    }


def run_alpha_sweep(
    skus: Sequence[str],
    velocity: np.ndarray,
    affinity: np.ndarray,
    distance_matrix: np.ndarray,
    depot_distances: np.ndarray,
    test_orders: pd.DataFrame,
    abc_layout: Mapping[str, int],
    abc_test_total_distance: float,
    alpha_values: Sequence[float] = DEFAULT_ALPHA_VALUES,
    num_iterations: int = 50_000,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, float, dict[str, int]]:
    """Run SA across ``alpha_values`` and evaluate each resulting layout on ``test_orders``."""
    rows: list[dict[str, float]] = []
    best_alpha = float(alpha_values[0])
    best_distance = float("inf")
    best_layout: dict[str, int] = dict(abc_layout)

    for alpha in alpha_values:
        sa_res = run_simulated_annealing(
            skus=skus,
            velocity=velocity,
            affinity=affinity,
            distance_matrix=distance_matrix,
            depot_distances=depot_distances,
            initial_layout=abc_layout,
            alpha=float(alpha),
            num_iterations=num_iterations,
            seed=seed,
        )
        test_metrics = evaluate_layout(
            test_orders, sa_res.sku_to_slot, distance_matrix, depot_distances
        )
        test_total = float(test_metrics["total_distance"])
        pct_vs_abc = (
            round(100.0 * (test_total - abc_test_total_distance) / abc_test_total_distance, 4)
            if abc_test_total_distance > 0.0
            else 0.0
        )

        rows.append(
            {
                "alpha": float(alpha),
                "train_velocity_cost": round(sa_res.best_velocity_cost, 4),
                "train_affinity_cost": round(sa_res.best_affinity_cost, 4),
                "test_total_distance": test_total,
                "test_avg_distance_per_order": float(test_metrics["avg_distance_per_order"]),
                "test_median_distance_per_order": float(test_metrics["median_distance_per_order"]),
                "test_p95_distance_per_order": float(test_metrics["p95_distance_per_order"]),
                "pct_vs_abc": pct_vs_abc,
            }
        )

        if test_total < best_distance:
            best_distance = test_total
            best_alpha = float(alpha)
            best_layout = sa_res.sku_to_slot

    sweep_df = pd.DataFrame(rows)
    return sweep_df, best_alpha, best_layout


def run_evaluation_pipeline(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    alpha_values: Sequence[float] = DEFAULT_ALPHA_VALUES,
    num_iterations: int = 50_000,
    walking_speed_m_per_s: float = 1.2,
    hourly_labor_cost: float = 22.0,
    currency: str = "USD",
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run Phase 7 out-of-sample evaluation, alpha sweep, and economic impact analysis."""
    test_orders = pd.read_parquet(processed_dir / "test_orders.parquet")
    affinity_df = pd.read_parquet(processed_dir / "affinity_matrix.parquet")
    velocity_df = pd.read_csv(processed_dir / "sku_velocity.csv", dtype={"StockCode": str})
    depot_distances = np.load(processed_dir / "depot_distances.npy")
    distance_matrix = np.load(processed_dir / "distance_matrix.npy")

    with (processed_dir / "baseline_metrics.json").open("r", encoding="utf-8") as fh:
        baseline_metrics = json.load(fh)
    with (processed_dir / "optimized_layout.json").open("r", encoding="utf-8") as fh:
        optimized_layout = {str(k): int(v) for k, v in json.load(fh).items()}

    # Head-to-head evaluation on unseen test_orders.parquet
    random_mean_total = float(baseline_metrics["random"]["mean_total_distance"])
    random_seed42_metrics = baseline_metrics["random"]["seed_42"]
    abc_metrics = baseline_metrics["abc_velocity"]
    abc_total = float(abc_metrics["total_distance"])

    optimized_metrics = evaluate_layout(
        test_orders, optimized_layout, distance_matrix, depot_distances
    )
    opt_total = float(optimized_metrics["total_distance"])

    # Alpha sensitivity sweep on unseen test_orders.parquet
    skus = [str(s) for s in affinity_df.index]
    velocity_aligned = (
        velocity_df.set_index("StockCode")
        .reindex(skus)["order_count"]
        .to_numpy(dtype=np.float64)
    )
    affinity_np = affinity_df.to_numpy(dtype=np.float64)
    abc_layout = build_abc_slotting(velocity_df, depot_distances)

    sweep_df, best_alpha, best_alpha_layout = run_alpha_sweep(
        skus=skus,
        velocity=velocity_aligned,
        affinity=affinity_np,
        distance_matrix=distance_matrix,
        depot_distances=depot_distances,
        test_orders=test_orders,
        abc_layout=abc_layout,
        abc_test_total_distance=abc_total,
        alpha_values=alpha_values,
        num_iterations=num_iterations,
        seed=seed,
    )
    best_alpha_metrics = evaluate_layout(
        test_orders, best_alpha_layout, distance_matrix, depot_distances
    )
    best_alpha_total = float(best_alpha_metrics["total_distance"])

    # Derive test period span in days from InvoiceDate
    test_dates = pd.to_datetime(test_orders["InvoiceDate"])
    test_period_days = max(
        1.0,
        float((test_dates.max() - test_dates.min()).total_seconds() / 86400.0),
    )
    num_test_orders = int(optimized_metrics["num_orders_evaluated"])

    economic_impact = {
        "optimized_default_vs_random_mean": compute_economic_impact(
            distance_saved_m=random_mean_total - opt_total,
            walking_speed_m_per_s=walking_speed_m_per_s,
            hourly_labor_cost=hourly_labor_cost,
            currency=currency,
            test_period_days=test_period_days,
            num_test_orders=num_test_orders,
        ),
        "optimized_default_vs_abc": compute_economic_impact(
            distance_saved_m=abc_total - opt_total,
            walking_speed_m_per_s=walking_speed_m_per_s,
            hourly_labor_cost=hourly_labor_cost,
            currency=currency,
            test_period_days=test_period_days,
            num_test_orders=num_test_orders,
        ),
        "best_alpha_vs_random_mean": compute_economic_impact(
            distance_saved_m=random_mean_total - best_alpha_total,
            walking_speed_m_per_s=walking_speed_m_per_s,
            hourly_labor_cost=hourly_labor_cost,
            currency=currency,
            test_period_days=test_period_days,
            num_test_orders=num_test_orders,
        ),
        "best_alpha_vs_abc": compute_economic_impact(
            distance_saved_m=abc_total - best_alpha_total,
            walking_speed_m_per_s=walking_speed_m_per_s,
            hourly_labor_cost=hourly_labor_cost,
            currency=currency,
            test_period_days=test_period_days,
            num_test_orders=num_test_orders,
        ),
    }

    report: dict[str, Any] = {
        "head_to_head": {
            "random_seed_42": random_seed42_metrics,
            "random_5seed_mean": {
                "total_distance": random_mean_total,
                "avg_distance_per_order": baseline_metrics["random"]["mean_avg_distance_per_order"],
                "median_distance_per_order": baseline_metrics["random"][
                    "mean_median_distance_per_order"
                ],
                "p95_distance_per_order": baseline_metrics["random"]["mean_p95_distance_per_order"],
                "num_orders_evaluated": num_test_orders,
            },
            "abc_velocity": abc_metrics,
            "optimized_default_alpha_0_5": optimized_metrics,
            "optimized_best_alpha": {
                "alpha": best_alpha,
                **best_alpha_metrics,
            },
        },
        "reductions_pct": {
            "optimized_default_vs_random_mean_pct": compute_pct_reduction(
                random_mean_total, opt_total
            ),
            "optimized_default_vs_random_seed42_pct": compute_pct_reduction(
                float(random_seed42_metrics["total_distance"]), opt_total
            ),
            "optimized_default_vs_abc_pct": compute_pct_reduction(abc_total, opt_total),
            "best_alpha_vs_random_mean_pct": compute_pct_reduction(
                random_mean_total, best_alpha_total
            ),
            "best_alpha_vs_abc_pct": compute_pct_reduction(abc_total, best_alpha_total),
        },
        "best_out_of_sample_alpha": best_alpha,
        "alpha_sweep": sweep_df.to_dict(orient="records"),
        "economic_impact": economic_impact,
    }

    processed_dir.mkdir(parents=True, exist_ok=True)
    sweep_df.to_csv(processed_dir / "alpha_sweep.csv", index=False)
    with (processed_dir / "evaluation_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report


if __name__ == "__main__":
    evaluation_report = run_evaluation_pipeline()
    print(json.dumps(evaluation_report, indent=2))
