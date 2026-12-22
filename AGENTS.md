# AGENTS.md — Warehouse Slotting Optimizer

## Project Goal
End-to-end Python pipeline that mines product affinities (FP-Growth) from e-commerce orders, models a 2D multi-aisle warehouse, optimizes SKU slotting via Simulated Annealing (QAP surrogate), and evaluates travel distance savings vs. Random and ABC baselines.

## Repository Layout
- `data/raw/` — original dataset (gitignored, read-only)
- `data/processed/` — cleaned orders, matrices, and reports (gitignored)
- `src/` — core modules: `data_prep.py`, `market_basket.py`, `warehouse.py`, `simulator.py`, `optimizer.py`, `evaluation.py`
- `notebooks/` — EDA and static plot checks
- `tests/` — `pytest` unit tests mirroring `src/`
- `app/` — Streamlit dashboard (`dashboard.py`)

## Key Commands
- Run tests: `pytest`
- Run single test file: `pytest tests/test_warehouse.py -v`
- Launch app: `streamlit run app/dashboard.py`

## Engineering Conventions
- **Python 3.11+**, type hints on all public functions, concise docstrings.
- **Reproducibility:** always use random seed `42` for splits, baselines, and optimization.
- **Paths:** use `pathlib.Path` relative to project root; never hardcode absolute paths.
- **Algorithm choices:** use `mlxtend`'s **FP-Growth** (not Apriori) for association rules.
- **Data hygiene:** chronological train/test split (75% train / 25% test). Never leak `test_orders.parquet` into market basket mining or optimization.

## Processed Data Artifacts (update as phases complete)
- `data/processed/train_orders.parquet` (Phase 2)
- `data/processed/test_orders.parquet` (Phase 2)
- `data/processed/eda_summary.json` (Phase 2)
- `data/processed/association_rules.csv` (Phase 3)
- `data/processed/affinity_matrix.parquet` (Phase 3)
- `data/processed/sku_velocity.csv` (Phase 3)
- `data/processed/warehouse_slots.csv` (Phase 4)
- `data/processed/depot_distances.npy` (Phase 4)
- `data/processed/distance_matrix.npy` (Phase 4)
- `data/processed/baseline_metrics.json` (Phase 5)
- `data/processed/random_layout.json` (Phase 5)
- `data/processed/abc_layout.json` (Phase 5)
- `data/processed/optimized_layout.json` (Phase 6)
- `data/processed/sa_convergence.csv` (Phase 6)
- `data/processed/evaluation_report.json` (Phase 7)
- `data/processed/alpha_sweep.csv` (Phase 7)

## Working Rules for Agents
- Do not modify `data/raw/` files.
- Keep functions small and pure where possible so they are easy to unit-test with synthetic DataFrames.
- After modifying any file in `src/`, run `pytest` and report the result before finishing.
- Update the "Processed Data Artifacts" section above if you introduce a new output file.
