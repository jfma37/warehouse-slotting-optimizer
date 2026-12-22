"""2D multi-aisle warehouse grid modeling, slot coordinates, and aisle-navigation distances.

Geometry:
    - Single I/O Packing Depot at ``(0.0, 0.0)`` on the bottom cross-aisle (``y = 0.0``).
    - Top cross-aisle at ``y = L``, where ``L = (bays_per_aisle + 1) * bay_length``.
    - Aisle centerlines at ``x = aisle * aisle_spacing`` for ``aisle in 0..num_aisles-1``.
    - Bay pick points at ``y = (bay + 1) * bay_length`` for ``bay in 0..bays_per_aisle-1``.
    - Each bay has two rack faces (``"L"`` and ``"R"``) sharing the aisle centerline ``(x, y)``.

Distance Metric (no walking through shelves):
    - Depot to slot ``a``: ``|x_a - 0.0| + y_a``.
    - Same aisle (``aisle_a == aisle_b``): ``|y_a - y_b|``.
    - Different aisles (``aisle_a != aisle_b``):
      ``|x_a - x_b| + min(y_a + y_b, (L - y_a) + (L - y_b))``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@dataclass(frozen=True)
class WarehouseConfig:
    """Configuration for a 2D multi-aisle rectangular warehouse."""

    num_aisles: int = 10
    bays_per_aisle: int = 10
    aisle_spacing: float = 3.0
    bay_length: float = 1.5
    sides_per_bay: tuple[str, ...] = ("L", "R")

    def __post_init__(self) -> None:
        if self.num_aisles <= 0 or self.bays_per_aisle <= 0:
            raise ValueError("num_aisles and bays_per_aisle must be positive integers")
        if self.aisle_spacing <= 0.0 or self.bay_length <= 0.0:
            raise ValueError("aisle_spacing and bay_length must be strictly positive")
        if not self.sides_per_bay:
            raise ValueError("sides_per_bay must contain at least one rack side")

    @property
    def aisle_length(self) -> float:
        """Total aisle length ``L`` between bottom (``y=0``) and top (``y=L``) cross-aisles."""
        return float((self.bays_per_aisle + 1) * self.bay_length)

    @property
    def num_slots(self) -> int:
        """Total number of storage slots ``M`` in the warehouse."""
        return self.num_aisles * self.bays_per_aisle * len(self.sides_per_bay)


def build_warehouse_slots(config: WarehouseConfig = WarehouseConfig()) -> pd.DataFrame:
    """Generate the slot catalog DataFrame with columns ``(slot_id, x, y, aisle, bay, side)``."""
    rows: list[dict[str, Any]] = []
    slot_id = 0
    for aisle in range(config.num_aisles):
        x = float(aisle * config.aisle_spacing)
        for bay in range(config.bays_per_aisle):
            y = float((bay + 1) * config.bay_length)
            for side in config.sides_per_bay:
                rows.append(
                    {
                        "slot_id": slot_id,
                        "x": x,
                        "y": y,
                        "aisle": aisle,
                        "bay": bay,
                        "side": side,
                    }
                )
                slot_id += 1
    return pd.DataFrame(rows)


def compute_depot_distances(slots_df: pd.DataFrame) -> np.ndarray:
    """Compute 1D walking distance array of shape ``(M,)`` from depot ``(0.0, 0.0)``."""
    ordered = slots_df.sort_values("slot_id", ascending=True)
    x = ordered["x"].to_numpy(dtype=np.float64)
    y = ordered["y"].to_numpy(dtype=np.float64)
    return np.abs(x - 0.0) + y


def compute_distance_matrix(slots_df: pd.DataFrame, aisle_length: float) -> np.ndarray:
    """Compute symmetric ``(M, M)`` shortest aisle-navigation distance matrix."""
    if aisle_length <= 0.0:
        raise ValueError("aisle_length must be strictly positive")

    ordered = slots_df.sort_values("slot_id", ascending=True)
    x = ordered["x"].to_numpy(dtype=np.float64)
    y = ordered["y"].to_numpy(dtype=np.float64)
    aisle = ordered["aisle"].to_numpy()

    same_aisle = aisle[:, None] == aisle[None, :]
    same_aisle_dist = np.abs(y[:, None] - y[None, :])

    via_bottom = y[:, None] + y[None, :]
    via_top = (aisle_length - y[:, None]) + (aisle_length - y[None, :])
    diff_aisle_dist = np.abs(x[:, None] - x[None, :]) + np.minimum(via_bottom, via_top)

    dist_matrix = np.where(same_aisle, same_aisle_dist, diff_aisle_dist).astype(np.float64)
    np.fill_diagonal(dist_matrix, 0.0)
    return dist_matrix


def run_warehouse_layout(
    config: WarehouseConfig = WarehouseConfig(),
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    min_slots: int | None = None,
) -> dict[str, Any]:
    """Build warehouse layout and distance arrays, verifying capacity and saving artifacts."""
    if min_slots is None:
        velocity_path = processed_dir / "sku_velocity.csv"
        if velocity_path.exists():
            min_slots = int(len(pd.read_csv(velocity_path)))

    if min_slots is not None and config.num_slots < min_slots:
        raise ValueError(
            f"Warehouse capacity ({config.num_slots} slots) is smaller than required "
            f"SKU count ({min_slots})"
        )

    slots_df = build_warehouse_slots(config)
    depot_distances = compute_depot_distances(slots_df)
    distance_matrix = compute_distance_matrix(slots_df, aisle_length=config.aisle_length)

    processed_dir.mkdir(parents=True, exist_ok=True)
    slots_df.to_csv(processed_dir / "warehouse_slots.csv", index=False)
    np.save(processed_dir / "depot_distances.npy", depot_distances)
    np.save(processed_dir / "distance_matrix.npy", distance_matrix)

    return {
        "num_slots": int(len(slots_df)),
        "aisle_length": float(config.aisle_length),
        "distance_matrix_shape": list(distance_matrix.shape),
        "depot_distances": {
            "min": round(float(depot_distances.min()), 4),
            "max": round(float(depot_distances.max()), 4),
            "mean": round(float(depot_distances.mean()), 4),
        },
    }


if __name__ == "__main__":
    summary = run_warehouse_layout()
    print(json.dumps(summary, indent=2))
