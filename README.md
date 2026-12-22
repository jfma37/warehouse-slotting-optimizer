# Warehouse Slotting Optimizer

> An end-to-end operations research and decision-support tool that uses **FP-Growth** market basket analysis and **Simulated Annealing (QAP)** to optimize SKU warehouse layouts—reducing simulated picker travel distance and translating operational gains into projected annual labor savings.

[Live Streamlit Demo](https://jfma37-warehouse-slotting-optimizer.streamlit.app/) · [Architecture](#system-architecture) · [Results](#quantified-impact) · [Quickstart](#quickstart)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Launch%20Demo-FF4B4B.svg)](https://jfma37-warehouse-slotting-optimizer.streamlit.app/)
[![Tests](https://img.shields.io/badge/pytest-29%20passed-brightgreen.svg)](#quickstart)

---

## Executive Summary

### Business Problem
Order picking accounts for over 50% of warehouse operating labor, and walking time dominates picking time. Traditional **ABC / Velocity slotting** places high-frequency SKUs near the I/O packing depot but ignores **order co-occurrence**—forcing pickers to traverse multiple aisles when frequently bought-together items sit far apart.

### Methodology
Using `541,909` raw transactions from the **UCI Online Retail** dataset (`155,691` cleaned rows scoped to the top `200` SKUs across `17,171` unique orders), we enforce a strict chronological **75% train (`12,878` orders) / 25% test (`4,293` unseen orders)** split with zero order leakage. Training baskets feed **FP-Growth** (`5,813` frequent itemsets, `8,997` association rules) and a symmetric `200 × 200` raw co-occurrence affinity matrix. A **Simulated Annealing** solver with $O(N)$ incremental swap deltas optimizes a scale-invariant Quadratic Assignment Problem (QAP) objective over a realistic 10-aisle × 10-bay (`200`-slot, `16.5 m` aisle) warehouse grid, evaluated strictly out-of-sample with a deterministic Nearest-Neighbor TSP picker simulator.

### Quantified Impact
*Evaluated strictly out-of-sample on `4,293` unseen holdout orders (`2011-10-11` → `2011-12-09`):*

| Strategy | Total Distance (m) | Avg / Order (m) | Median / Order (m) | P95 / Order (m) | vs. Random Mean | vs. ABC Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random (5-Seed Mean)** | `476,113.2` | `110.90` | `105.00` | `203.40` | — | — |
| **Random (Seed 42)** | `475,122.0` | `110.67` | `105.00` | `201.00` | `-0.21%` | — |
| **ABC / Velocity** | `462,822.0` | `107.81` | `102.00` | `198.00` | `-2.79%` | — |
| **Optimized SA (`α = 0.5`)** | `425,172.0` | `99.04` | `93.00` | `180.00` | **`-10.70%`** | **`-8.13%`** |
| **Optimized SA (Best `α = 1.0`)** | **`412,734.0`** | **`96.14`** | **`90.00`** | **`174.00`** | **`-13.31%`** | **`-10.82%`** |

### Projected Annual Labor & Cost Savings
*(Assumptions from `evaluation_report.json`: walking speed `1.2 m/s`, loaded picker wage `$22.00/hr` USD, `59.01`-day unseen test span → `6.1853×` annualization factor.)*

- **Balanced Default (`α = 0.5`):**
  - vs. Random Mean: **`315.1 km/yr`** saved → **`72.94 hrs/yr`** → **`$1,604.60/yr`**
  - vs. ABC Baseline: **`232.9 km/yr`** saved → **`53.91 hrs/yr`** → **`$1,185.94/yr`**
- **Out-of-Sample Winner (`α = 1.0`):**
  - vs. Random Mean: **`392.0 km/yr`** saved → **`90.74 hrs/yr`** → **`$1,996.39/yr`**
  - vs. ABC Baseline: **`309.8 km/yr`** saved → **`71.71 hrs/yr`** → **`$1,577.73/yr`**

> **Key Supply-Chain Insight:** Because unseen test baskets average `9.08` distinct SKUs per order, inter-SKU travel dominates depot-to-first-pick distance—causing out-of-sample travel distance to decrease monotonically as affinity weight `α` increases from `0.0` (pure ABC) to `1.0` (pure affinity clustering).

---

## System Architecture

```mermaid
flowchart LR
    A["Raw UCI Orders (Online Retail.xlsx)"] --> B["Cleaning & 75/25 Split (src/data_prep.py)"]
    B -->|"Train: 12,878 orders"| C["FP-Growth & Affinity Matrix (src/market_basket.py)"]
    B -->|"Test: 4,293 unseen orders"| F["Out-of-Sample Simulator (src/simulator.py & evaluation.py)"]
    D["2D Aisle Distance Matrix (src/warehouse.py)"] --> E["Simulated Annealing QAP (src/optimizer.py)"]
    C --> E
    D --> F
    E -->|"Optimized Layout"| F
    F -->|"Metrics, Alpha Sweep & Savings"| G["Interactive Streamlit Dashboard (app/dashboard.py)"]
```

---

## Methodology Highlights

1. **FP-Growth over Apriori (`src/market_basket.py`):** Uses `mlxtend.frequent_patterns.fpgrowth` on a strictly Boolean `12,878 × 200` training basket matrix, avoiding Apriori's exponential candidate generation while producing `5,813` frequent itemsets and `8,997` rules in ~1 second.
2. **Realistic Multi-Aisle Navigation (`src/warehouse.py`):** Pickers cannot walk through shelving racks. Same-aisle moves follow $|y_a - y_b|$; cross-aisle moves route via whichever cross-aisle (bottom $y = 0$ or top $y = L = 16.5\text{ m}$) is shorter:
   $$D(a, b) = |x_a - x_b| + \min\!\bigl(y_a + y_b,\; (L - y_a) + (L - y_b)\bigr)$$
   All distances satisfy symmetry, non-negativity, and the triangle inequality.
3. **$O(N)$ Incremental Simulated Annealing (`src/optimizer.py`):** Warm-starting from the ABC layout ($J_0 = 1.0$), we optimize the scale-invariant objective $J = (1 - \alpha)(V / V_{\text{init}}) + \alpha(A / A_{\text{init}})$. Rather than recomputing the full $O(N^2)$ QAP sum on each candidate swap of SKUs $(i, j)$, we evaluate $(\Delta V, \Delta A)$ in a single vectorized $O(N)$ dot product (verified within `1e-9` of exact recomputation across 100 chained swaps), completing `50,000` iterations in **`0.37 seconds`**.

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. Run the full unit test suite
pytest -v

# 3. Reproduce the end-to-end pipeline (requires data/raw/Online Retail.xlsx)
python -m src.data_prep
python -m src.market_basket
python -m src.warehouse
python -m src.simulator
python -m src.optimizer
python -m src.evaluation

# 4. Launch the interactive dashboard
streamlit run app/dashboard.py
```

---

## Key Assumptions & Limitations

- **Single I/O Depot:** All pick routes start and finish at `(0.0, 0.0)`; multi-dock or zone-picking handoffs are not modeled.
- **Uniform SKU Cube & Weight:** Every slot holds one SKU with no volume, weight, crushability, or ergonomic heavy-item constraints.
- **Static Slotting:** Assignments are fixed across the test window rather than dynamically re-slotted for seasonal demand shifts.
- **Single-Picker Routing:** Evaluates one picker at a time with Nearest-Neighbor TSP; aisle congestion and picker blocking are excluded.
- **Economic Parameters:** Labor savings depend on assumed walking pace (`1.2 m/s`), loaded wage (`$22.00/hr` USD), and linear annualization from the `59.01`-day Q4 holdout window (note: Q4 retail volume is seasonally higher than annual average).

## Future Work

- **Dynamic Seasonal Re-Slotting:** Periodically re-optimize slot assignments with a physical relocation cost penalty to balance travel savings against re-slotting labor.
- **Multi-Picker Congestion Simulation:** Extend `src/simulator.py` with discrete-event simulation to model narrow-aisle blocking when multiple pickers converge on hot affinity clusters.
- **3D Vertical "Golden Zone" Slotting:** Incorporate rack elevation levels (`z`-axis) and ergonomic pick-time penalties alongside SKU weight/cube constraints.
