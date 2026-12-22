"""SKU slotting optimization via Simulated Annealing on a normalized QAP surrogate.

Objective Formulation:
    Given a SKU-to-slot assignment ``slot(i)`` for ``i in 0..N-1``:
    - Velocity Cost: ``V = sum_i velocity[i] * depot_distances[slot(i)]``
    - Affinity Cost: ``A = sum_{i < j} affinity[i, j] * distance_matrix[slot(i), slot(j)]``
    - Normalized Objective:
      ``J = (1 - alpha) * (V / V_init) + alpha * (A / A_init)``
      where ``(V_init, A_init)`` are the costs of the ABC velocity warm-start layout.

Incremental O(N) Swap Update:
    Swapping SKU ``i`` (at ``s_i``) and SKU ``j`` (at ``s_j``) leaves ``D[s_i, s_j]``
    invariant and updates ``(V, A)`` in O(N) time:
    - ``delta_V = (v_i - v_j) * (d_depot[s_j] - d_depot[s_i])``
    - ``delta_A = sum_{k != i, j} (w_{ik} - w_{jk}) * (D[s_j, slot(k)] - D[s_i, slot(k)])``
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.simulator import build_abc_slotting

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_SEED = 42


@dataclass
class SAResult:
    """Container for Simulated Annealing optimization outputs and diagnostics."""

    sku_to_slot: dict[str, int]
    initial_velocity_cost: float
    initial_affinity_cost: float
    initial_objective: float
    best_velocity_cost: float
    best_affinity_cost: float
    best_objective: float
    velocity_change_pct: float
    affinity_change_pct: float
    alpha: float
    num_iterations: int
    accepted_moves: int
    runtime_seconds: float
    convergence_history: pd.DataFrame


def compute_full_costs(
    sku_slots: np.ndarray,
    velocity: np.ndarray,
    affinity: np.ndarray,
    distance_matrix: np.ndarray,
    depot_distances: np.ndarray,
) -> tuple[float, float]:
    """Compute exact ``(velocity_cost, affinity_cost)`` from scratch in O(N^2) time."""
    velocity_cost = float(np.dot(velocity, depot_distances[sku_slots]))
    assigned_distances = distance_matrix[np.ix_(sku_slots, sku_slots)]
    affinity_cost = float(0.5 * np.sum(affinity * assigned_distances))
    return velocity_cost, affinity_cost


def compute_swap_delta(
    i: int,
    j: int,
    sku_slots: np.ndarray,
    velocity: np.ndarray,
    affinity: np.ndarray,
    distance_matrix: np.ndarray,
    depot_distances: np.ndarray,
) -> tuple[float, float]:
    """Compute exact ``(delta_V, delta_A)`` for swapping SKU ``i`` and SKU ``j`` in O(N) time.

    Assumes ``affinity`` and ``distance_matrix`` are symmetric with zero diagonals.
    The full dot product over ``k in 0..N-1`` includes ``k = i`` and ``k = j``, each
    contributing ``-affinity[i, j] * distance_matrix[s_i, s_j]``; adding back
    ``2.0 * affinity[i, j] * distance_matrix[s_i, s_j]`` cancels both terms exactly.
    """
    if i == j:
        return 0.0, 0.0

    s_i = int(sku_slots[i])
    s_j = int(sku_slots[j])

    delta_v = float((velocity[i] - velocity[j]) * (depot_distances[s_j] - depot_distances[s_i]))

    diff_aff = affinity[i] - affinity[j]
    diff_dist = distance_matrix[s_j, sku_slots] - distance_matrix[s_i, sku_slots]
    delta_a = float(np.dot(diff_aff, diff_dist) + 2.0 * affinity[i, j] * distance_matrix[s_i, s_j])
    return delta_v, delta_a


def compute_normalized_objective(
    velocity_cost: float,
    affinity_cost: float,
    v_init: float,
    a_init: float,
    alpha: float,
) -> float:
    """Compute the scale-invariant normalized QAP objective ``J``."""
    v_norm = velocity_cost / v_init if v_init > 0.0 else 0.0
    a_norm = affinity_cost / a_init if a_init > 0.0 else 0.0
    return float((1.0 - alpha) * v_norm + alpha * a_norm)


def run_simulated_annealing(
    skus: Sequence[str],
    velocity: np.ndarray,
    affinity: np.ndarray,
    distance_matrix: np.ndarray,
    depot_distances: np.ndarray,
    initial_layout: Mapping[str, int] | None = None,
    alpha: float = 0.5,
    num_iterations: int = 50_000,
    t_start: float = 0.005,
    t_end: float = 1e-6,
    cooling_rate: float | None = None,
    seed: int = RANDOM_SEED,
    log_interval: int = 500,
) -> SAResult:
    """Optimize SKU slotting via Simulated Annealing with O(N) incremental swap deltas."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if num_iterations < 1:
        raise ValueError(f"num_iterations must be >= 1, got {num_iterations}")
    if t_start <= 0.0 or t_end <= 0.0:
        raise ValueError("t_start and t_end must be strictly positive")

    sku_list = [str(s) for s in skus]
    n_skus = len(sku_list)
    if n_skus < 2:
        raise ValueError("At least 2 SKUs are required for swap-based Simulated Annealing")

    vel = np.asarray(velocity, dtype=np.float64)
    aff = np.asarray(affinity, dtype=np.float64)
    dist_m = np.asarray(distance_matrix, dtype=np.float64)
    depot_d = np.asarray(depot_distances, dtype=np.float64)

    # Warm start from ABC layout if no initial layout is supplied
    if initial_layout is None:
        vel_df = pd.DataFrame({"StockCode": sku_list, "order_count": vel})
        initial_layout = build_abc_slotting(vel_df, depot_d)

    current_slots = np.array([int(initial_layout[sku]) for sku in sku_list], dtype=np.int64)
    if len(set(current_slots.tolist())) != n_skus:
        raise ValueError("initial_layout must assign every SKU to a unique slot")

    v_init, a_init = compute_full_costs(current_slots, vel, aff, dist_m, depot_d)
    current_v = v_init
    current_a = a_init
    current_j = compute_normalized_objective(current_v, current_a, v_init, a_init, alpha)
    initial_j = current_j

    best_slots = current_slots.copy()
    best_j = current_j

    if cooling_rate is None:
        cooling_rate = (t_end / t_start) ** (1.0 / max(1, num_iterations - 1))

    v_scale = (1.0 - alpha) / v_init if v_init > 0.0 else 0.0
    a_scale = alpha / a_init if a_init > 0.0 else 0.0

    rng = np.random.default_rng(seed)
    temp = float(t_start)
    accepted_moves = 0

    history_rows: list[dict[str, float | int]] = [
        {
            "iteration": 0,
            "current_J": current_j,
            "best_J": best_j,
            "temperature": temp,
        }
    ]

    t0 = time.perf_counter()
    for step in range(1, num_iterations + 1):
        i = int(rng.integers(0, n_skus))
        j = int(rng.integers(0, n_skus - 1))
        if j >= i:
            j += 1

        delta_v, delta_a = compute_swap_delta(i, j, current_slots, vel, aff, dist_m, depot_d)
        delta_j = v_scale * delta_v + a_scale * delta_a

        if delta_j <= 0.0 or rng.random() < math.exp(-delta_j / temp):
            current_slots[i], current_slots[j] = current_slots[j], current_slots[i]
            current_v += delta_v
            current_a += delta_a
            current_j += delta_j
            accepted_moves += 1

            if current_j < best_j:
                best_j = current_j
                best_slots = current_slots.copy()

        temp = max(t_end, temp * cooling_rate)

        if step % log_interval == 0 or step == num_iterations:
            history_rows.append(
                {
                    "iteration": step,
                    "current_J": current_j,
                    "best_J": best_j,
                    "temperature": temp,
                }
            )

    runtime_seconds = time.perf_counter() - t0

    # Recompute exact costs on best_slots to eliminate any floating-point drift
    best_v, best_a = compute_full_costs(best_slots, vel, aff, dist_m, depot_d)
    best_j_exact = compute_normalized_objective(best_v, best_a, v_init, a_init, alpha)

    vel_change_pct = round(100.0 * (best_v - v_init) / v_init, 2) if v_init > 0.0 else 0.0
    aff_change_pct = round(100.0 * (best_a - a_init) / a_init, 2) if a_init > 0.0 else 0.0

    best_layout = {sku: int(slot) for sku, slot in zip(sku_list, best_slots, strict=True)}
    convergence_df = pd.DataFrame(history_rows)

    return SAResult(
        sku_to_slot=best_layout,
        initial_velocity_cost=v_init,
        initial_affinity_cost=a_init,
        initial_objective=initial_j,
        best_velocity_cost=best_v,
        best_affinity_cost=best_a,
        best_objective=best_j_exact,
        velocity_change_pct=vel_change_pct,
        affinity_change_pct=aff_change_pct,
        alpha=float(alpha),
        num_iterations=int(num_iterations),
        accepted_moves=int(accepted_moves),
        runtime_seconds=round(float(runtime_seconds), 4),
        convergence_history=convergence_df,
    )


def run_optimization_pipeline(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    alpha: float = 0.5,
    num_iterations: int = 50_000,
    t_start: float = 0.005,
    t_end: float = 1e-6,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Load Phase 3/4 artifacts, run Simulated Annealing, and save Phase 6 outputs."""
    affinity_df = pd.read_parquet(processed_dir / "affinity_matrix.parquet")
    velocity_df = pd.read_csv(processed_dir / "sku_velocity.csv", dtype={"StockCode": str})
    depot_distances = np.load(processed_dir / "depot_distances.npy")
    distance_matrix = np.load(processed_dir / "distance_matrix.npy")

    skus = [str(s) for s in affinity_df.index]
    velocity_aligned = (
        velocity_df.set_index("StockCode")
        .reindex(skus)["order_count"]
        .to_numpy(dtype=np.float64)
    )
    affinity_np = affinity_df.to_numpy(dtype=np.float64)

    abc_layout = build_abc_slotting(velocity_df, depot_distances)
    result = run_simulated_annealing(
        skus=skus,
        velocity=velocity_aligned,
        affinity=affinity_np,
        distance_matrix=distance_matrix,
        depot_distances=depot_distances,
        initial_layout=abc_layout,
        alpha=alpha,
        num_iterations=num_iterations,
        t_start=t_start,
        t_end=t_end,
        seed=seed,
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    with (processed_dir / "optimized_layout.json").open("w", encoding="utf-8") as fh:
        json.dump(result.sku_to_slot, fh, indent=2)
    result.convergence_history.to_csv(processed_dir / "sa_convergence.csv", index=False)

    return {
        "alpha": result.alpha,
        "num_iterations": result.num_iterations,
        "accepted_moves": result.accepted_moves,
        "runtime_seconds": result.runtime_seconds,
        "initial_J": round(result.initial_objective, 6),
        "best_J": round(result.best_objective, 6),
        "initial_velocity_cost": round(result.initial_velocity_cost, 4),
        "best_velocity_cost": round(result.best_velocity_cost, 4),
        "velocity_change_pct": result.velocity_change_pct,
        "initial_affinity_cost": round(result.initial_affinity_cost, 4),
        "best_affinity_cost": round(result.best_affinity_cost, 4),
        "affinity_change_pct": result.affinity_change_pct,
    }


if __name__ == "__main__":
    summary = run_optimization_pipeline()
    print(json.dumps(summary, indent=2))
