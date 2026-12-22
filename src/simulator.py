"""Order-picking route simulator and baseline slotting benchmarks (Random & ABC/Velocity).

Routing Policy:
    Each order starts at the packing depot ``(0.0, 0.0)``, visits every unique SKU in the
    order via a deterministic Nearest-Neighbor TSP heuristic (tie-breaking on lowest
    ``slot_id``), and returns to the depot after the final pick.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_SEED = 42


def simulate_order_distance(
    order_skus: Iterable[str],
    sku_to_slot: Mapping[str, int],
    distance_matrix: np.ndarray,
    depot_distances: np.ndarray,
) -> float:
    """Simulate picker round-trip walking distance (meters) for a single order.

    Uses a deterministic Nearest-Neighbor TSP heuristic starting and ending at the depot.
    Returns ``0.0`` for an empty order.
    """
    unique_slots = sorted({int(sku_to_slot[sku]) for sku in order_skus})
    if not unique_slots:
        return 0.0
    if len(unique_slots) == 1:
        return float(2.0 * depot_distances[unique_slots[0]])

    # Choose the first stop closest to the depot (deterministic tie-break by sorted slot_id)
    best_idx = 0
    best_dist = float(depot_distances[unique_slots[0]])
    for i in range(1, len(unique_slots)):
        d = float(depot_distances[unique_slots[i]])
        if d < best_dist:
            best_dist = d
            best_idx = i

    current_slot = unique_slots.pop(best_idx)
    total_distance = best_dist

    # Greedily visit the nearest remaining slot
    while unique_slots:
        row = distance_matrix[current_slot]
        best_idx = 0
        best_dist = float(row[unique_slots[0]])
        for i in range(1, len(unique_slots)):
            d = float(row[unique_slots[i]])
            if d < best_dist:
                best_dist = d
                best_idx = i
        current_slot = unique_slots.pop(best_idx)
        total_distance += best_dist

    # Return from the last picked slot to the depot
    total_distance += float(depot_distances[current_slot])
    return float(total_distance)


def extract_order_baskets(orders_df: pd.DataFrame) -> list[list[str]]:
    """Group an orders DataFrame by ``InvoiceNo`` into unique ``StockCode`` baskets."""
    if orders_df.empty:
        return []
    grouped = (
        orders_df.groupby("InvoiceNo", sort=True)["StockCode"]
        .unique()
        .tolist()
    )
    return [list(skus) for skus in grouped]


def evaluate_layout(
    orders_df: pd.DataFrame,
    sku_to_slot: Mapping[str, int],
    distance_matrix: np.ndarray,
    depot_distances: np.ndarray,
) -> dict[str, float | int]:
    """Evaluate a SKU-to-slot assignment across all orders in ``orders_df``."""
    baskets = extract_order_baskets(orders_df)
    if not baskets:
        return {
            "total_distance": 0.0,
            "avg_distance_per_order": 0.0,
            "median_distance_per_order": 0.0,
            "p95_distance_per_order": 0.0,
            "num_orders_evaluated": 0,
        }

    distances = np.fromiter(
        (
            simulate_order_distance(skus, sku_to_slot, distance_matrix, depot_distances)
            for skus in baskets
        ),
        dtype=np.float64,
        count=len(baskets),
    )

    return {
        "total_distance": round(float(np.sum(distances)), 4),
        "avg_distance_per_order": round(float(np.mean(distances)), 4),
        "median_distance_per_order": round(float(np.median(distances)), 4),
        "p95_distance_per_order": round(float(np.percentile(distances, 95)), 4),
        "num_orders_evaluated": int(len(distances)),
    }


def build_random_slotting(
    skus: Sequence[str],
    num_slots: int,
    seed: int = RANDOM_SEED,
) -> dict[str, int]:
    """Randomly assign each SKU to a distinct warehouse slot using ``seed``."""
    sorted_skus = sorted(str(sku) for sku in skus)
    if num_slots < len(sorted_skus):
        raise ValueError(
            f"Not enough warehouse slots ({num_slots}) for {len(sorted_skus)} SKUs"
        )
    rng = np.random.default_rng(seed)
    chosen_slots = rng.choice(num_slots, size=len(sorted_skus), replace=False)
    return {sku: int(slot) for sku, slot in zip(sorted_skus, chosen_slots, strict=True)}


def build_abc_slotting(
    velocity_df: pd.DataFrame,
    depot_distances: np.ndarray,
) -> dict[str, int]:
    """Assign highest-velocity SKUs to slots with the smallest ``depot_distances``."""
    ranked = velocity_df.sort_values(
        by=["order_count", "StockCode"],
        ascending=[False, True],
    ).reset_index(drop=True)

    num_slots = len(depot_distances)
    if num_slots < len(ranked):
        raise ValueError(
            f"Not enough warehouse slots ({num_slots}) for {len(ranked)} SKUs"
        )

    # Stable sort by depot distance (ties broken by lowest slot_id)
    closest_slots = np.argsort(depot_distances, kind="mergesort")
    return {
        str(sku): int(slot)
        for sku, slot in zip(ranked["StockCode"], closest_slots[: len(ranked)], strict=True)
    }


def run_baseline_benchmarks(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    random_seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> dict[str, Any]:
    """Evaluate Random (5-seed + seed 42) and ABC baselines on unseen ``test_orders.parquet``."""
    test_orders = pd.read_parquet(processed_dir / "test_orders.parquet")
    velocity_df = pd.read_csv(processed_dir / "sku_velocity.csv", dtype={"StockCode": str})
    depot_distances = np.load(processed_dir / "depot_distances.npy")
    distance_matrix = np.load(processed_dir / "distance_matrix.npy")

    skus = velocity_df["StockCode"].tolist()
    num_slots = len(depot_distances)

    # Random baseline across seeds (save seed 42 layout)
    random_runs: dict[str, dict[str, float | int]] = {}
    random_layout_42: dict[str, int] | None = None
    for seed in random_seeds:
        layout = build_random_slotting(skus, num_slots=num_slots, seed=seed)
        if seed == RANDOM_SEED:
            random_layout_42 = layout
        random_runs[str(seed)] = evaluate_layout(
            test_orders, layout, distance_matrix, depot_distances
        )

    if random_layout_42 is None:
        random_layout_42 = build_random_slotting(skus, num_slots=num_slots, seed=RANDOM_SEED)

    random_totals = [float(m["total_distance"]) for m in random_runs.values()]
    random_avgs = [float(m["avg_distance_per_order"]) for m in random_runs.values()]
    random_medians = [float(m["median_distance_per_order"]) for m in random_runs.values()]
    random_p95s = [float(m["p95_distance_per_order"]) for m in random_runs.values()]

    random_summary = {
        "seeds": list(random_seeds),
        "seed_42": random_runs.get(str(RANDOM_SEED)),
        "mean_total_distance": round(float(np.mean(random_totals)), 4),
        "std_total_distance": round(float(np.std(random_totals)), 4),
        "mean_avg_distance_per_order": round(float(np.mean(random_avgs)), 4),
        "std_avg_distance_per_order": round(float(np.std(random_avgs)), 4),
        "mean_median_distance_per_order": round(float(np.mean(random_medians)), 4),
        "mean_p95_distance_per_order": round(float(np.mean(random_p95s)), 4),
        "num_orders_evaluated": int(next(iter(random_runs.values()))["num_orders_evaluated"]),
    }

    # ABC / Velocity baseline
    abc_layout = build_abc_slotting(velocity_df, depot_distances)
    abc_metrics = evaluate_layout(test_orders, abc_layout, distance_matrix, depot_distances)

    abc_vs_random_mean_pct = round(
        100.0
        * (random_summary["mean_total_distance"] - float(abc_metrics["total_distance"]))
        / random_summary["mean_total_distance"],
        2,
    )

    report = {
        "random": random_summary,
        "abc_velocity": abc_metrics,
        "abc_reduction_vs_random_mean_pct": abc_vs_random_mean_pct,
    }

    processed_dir.mkdir(parents=True, exist_ok=True)
    with (processed_dir / "baseline_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    with (processed_dir / "random_layout.json").open("w", encoding="utf-8") as fh:
        json.dump(random_layout_42, fh, indent=2)
    with (processed_dir / "abc_layout.json").open("w", encoding="utf-8") as fh:
        json.dump(abc_layout, fh, indent=2)

    return report


if __name__ == "__main__":
    metrics = run_baseline_benchmarks()
    print(json.dumps(metrics, indent=2))
