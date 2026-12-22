"""Interactive Streamlit dashboard for the Warehouse Slotting Optimizer.

Loads precomputed Phase 2–7 artifacts from ``data/processed/`` using ``pathlib.Path``
and ``@st.cache_data`` for instant rendering.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEMO_DATA_DIR = PROJECT_ROOT / "demo_data"
SIDE_OFFSET_M = 0.38


def resolve_data_dir(
    processed_dir: Path = PROCESSED_DIR,
    demo_dir: Path = DEMO_DATA_DIR,
) -> Path:
    """Return ``data/processed/`` when populated locally, else fall back to ``demo_data/``."""
    if (processed_dir / "evaluation_report.json").exists():
        return processed_dir
    if (demo_dir / "evaluation_report.json").exists():
        return demo_dir
    raise FileNotFoundError(
        f"Dashboard artifacts not found in {processed_dir} or {demo_dir}. "
        "Run the pipeline or ensure demo_data/ is present."
    )


@st.cache_data(show_spinner=False)
def load_dashboard_artifacts(data_dir: Path | None = None) -> dict[str, Any]:
    """Load all precomputed JSON, CSV, and Parquet artifacts from ``data_dir``."""
    resolved_dir = data_dir if data_dir is not None else resolve_data_dir()
    with (resolved_dir / "evaluation_report.json").open("r", encoding="utf-8") as fh:
        eval_report = json.load(fh)
    with (resolved_dir / "random_layout.json").open("r", encoding="utf-8") as fh:
        random_layout = {str(k): int(v) for k, v in json.load(fh).items()}
    with (resolved_dir / "abc_layout.json").open("r", encoding="utf-8") as fh:
        abc_layout = {str(k): int(v) for k, v in json.load(fh).items()}
    with (resolved_dir / "optimized_layout.json").open("r", encoding="utf-8") as fh:
        optimized_layout = {str(k): int(v) for k, v in json.load(fh).items()}

    slots_df = pd.read_csv(resolved_dir / "warehouse_slots.csv")
    velocity_df = pd.read_csv(resolved_dir / "sku_velocity.csv", dtype={"StockCode": str})
    alpha_sweep_df = pd.read_csv(resolved_dir / "alpha_sweep.csv")
    convergence_df = pd.read_csv(resolved_dir / "sa_convergence.csv")
    rules_df = pd.read_csv(
        resolved_dir / "association_rules.csv",
        dtype={"antecedents": str, "consequents": str},
    )
    affinity_df = pd.read_parquet(resolved_dir / "affinity_matrix.parquet")

    return {
        "data_source": resolved_dir.name,
        "eval_report": eval_report,
        "random_layout": random_layout,
        "abc_layout": abc_layout,
        "optimized_layout": optimized_layout,
        "slots_df": slots_df,
        "velocity_df": velocity_df,
        "alpha_sweep_df": alpha_sweep_df,
        "convergence_df": convergence_df,
        "rules_df": rules_df,
        "affinity_df": affinity_df,
    }


def extract_top_affinity_pairs(
    affinity_df: pd.DataFrame,
    top_k: int = 15,
) -> list[tuple[str, str, float]]:
    """Return the top ``top_k`` unordered SKU pairs by co-occurrence count."""
    skus = [str(s) for s in affinity_df.index]
    mat = affinity_df.to_numpy(dtype=np.float64)
    upper_i, upper_j = np.triu_indices_from(mat, k=1)
    weights = mat[upper_i, upper_j]
    top_indices = np.argsort(weights)[::-1][:top_k]

    pairs: list[tuple[str, str, float]] = []
    for idx in top_indices:
        w = float(weights[idx])
        if w > 0.0:
            pairs.append((skus[int(upper_i[idx])], skus[int(upper_j[idx])], w))
    return pairs


def build_layout_frame(
    layout: dict[str, int],
    slots_df: pd.DataFrame,
    velocity_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join a ``sku_to_slot`` mapping with slot coordinates and SKU velocity."""
    assign_df = pd.DataFrame(
        {"StockCode": list(layout.keys()), "slot_id": list(layout.values())}
    )
    merged = assign_df.merge(slots_df, on="slot_id", how="left").merge(
        velocity_df[["StockCode", "order_count", "velocity_share"]],
        on="StockCode",
        how="left",
    )
    merged["plot_x"] = np.where(
        merged["side"] == "L",
        merged["x"] - SIDE_OFFSET_M,
        merged["x"] + SIDE_OFFSET_M,
    )
    return merged


def build_warehouse_heatmap_figure(
    title: str,
    layout_df: pd.DataFrame,
    cmin: float,
    cmax: float,
    top_pairs: list[tuple[str, str, float]] | None = None,
    show_colorbar: bool = False,
) -> go.Figure:
    """Create a 2D warehouse floor-plan scatter heatmap with optional affinity links."""
    fig = go.Figure()

    if top_pairs:
        coord_lookup = layout_df.set_index("StockCode")[["plot_x", "y"]].to_dict(orient="index")
        line_x: list[float | None] = []
        line_y: list[float | None] = []
        for sku_a, sku_b, _ in top_pairs:
            if sku_a in coord_lookup and sku_b in coord_lookup:
                line_x.extend([coord_lookup[sku_a]["plot_x"], coord_lookup[sku_b]["plot_x"], None])
                line_y.extend([coord_lookup[sku_a]["y"], coord_lookup[sku_b]["y"], None])
        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                line={"color": "rgba(255, 99, 71, 0.45)", "width": 1.6},
                hoverinfo="skip",
                name="Top 15 Affinity Pairs",
                showlegend=False,
            )
        )

    customdata = np.stack(
        [
            layout_df["StockCode"].astype(str),
            layout_df["slot_id"].astype(int),
            layout_df["aisle"].astype(int),
            layout_df["bay"].astype(int),
            layout_df["side"].astype(str),
            layout_df["order_count"].astype(int),
        ],
        axis=-1,
    )

    fig.add_trace(
        go.Scatter(
            x=layout_df["plot_x"],
            y=layout_df["y"],
            mode="markers",
            marker={
                "size": 10,
                "symbol": "square",
                "color": layout_df["order_count"],
                "colorscale": "YlOrRd",
                "cmin": cmin,
                "cmax": cmax,
                "line": {"width": 0.5, "color": "rgba(30, 30, 30, 0.35)"},
                "showscale": show_colorbar,
                "colorbar": {"title": "Orders", "thickness": 12} if show_colorbar else None,
            },
            customdata=customdata,
            hovertemplate=(
                "<b>SKU %{customdata[0]}</b><br>"
                "Slot ID: %{customdata[1]}<br>"
                "Aisle %{customdata[2]} | Bay %{customdata[3]} (%{customdata[4]})<br>"
                "Train Orders: %{customdata[5]}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    # Mark I/O Packing Depot at (0.0, 0.0)
    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[0.0],
            mode="markers+text",
            marker={"size": 14, "symbol": "star", "color": "#1f77b4", "line": {"width": 1, "color": "white"}},
            text=["Depot (0, 0)"],
            textposition="bottom right",
            hovertemplate="<b>I/O Packing Depot</b><br>(0.0 m, 0.0 m)<extra></extra>",
            showlegend=False,
        )
    )

    fig.update_layout(
        title={"text": title, "x": 0.5, "xanchor": "center", "font": {"size": 15}},
        xaxis_title="X — Aisle Position (m)",
        yaxis_title="Y — Bay Depth (m)",
        height=440,
        margin={"l": 45, "r": 20, "t": 45, "b": 45},
        xaxis={"range": [-2.0, 29.0], "dtick": 3},
        yaxis={"range": [-1.5, 17.5], "dtick": 3},
        plot_bgcolor="rgba(248, 249, 251, 1)",
    )
    return fig


def build_alpha_sweep_figure(alpha_sweep_df: pd.DataFrame, best_alpha: float) -> go.Figure:
    """Create a dual-axis Plotly chart showing test distance and % vs. ABC across alpha."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=alpha_sweep_df["alpha"],
            y=alpha_sweep_df["test_total_distance"],
            mode="lines+markers",
            name="Test Total Distance (m)",
            line={"color": "#1f77b4", "width": 3},
            marker={"size": 9},
            hovertemplate="alpha=%{x:.1f}<br>Test Distance=%{y:,.0f} m<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=alpha_sweep_df["alpha"],
            y=alpha_sweep_df["pct_vs_abc"],
            mode="lines+markers",
            name="% Change vs. ABC",
            line={"color": "#2ca02c", "width": 2.5, "dash": "dash"},
            marker={"size": 8, "symbol": "diamond"},
            hovertemplate="alpha=%{x:.1f}<br>vs. ABC=%{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )

    best_row = alpha_sweep_df.loc[alpha_sweep_df["alpha"] == best_alpha].iloc[0]
    fig.add_trace(
        go.Scatter(
            x=[best_row["alpha"]],
            y=[best_row["test_total_distance"]],
            mode="markers",
            name=f"Best Out-of-Sample (α = {best_alpha:.1f})",
            marker={"size": 16, "symbol": "star", "color": "#d62728"},
            hovertemplate=(
                f"<b>Winner: α = {best_alpha:.1f}</b><br>"
                f"Test Distance: {best_row['test_total_distance']:,.0f} m<br>"
                f"vs. ABC: {best_row['pct_vs_abc']:.2f}%<extra></extra>"
            ),
        ),
        secondary_y=False,
    )

    fig.add_annotation(
        x=float(best_row["alpha"]),
        y=float(best_row["test_total_distance"]),
        text=f"Winner: α = {best_alpha:.1f} ({best_row['pct_vs_abc']:.2f}% vs. ABC)",
        showarrow=True,
        arrowhead=2,
        ax=-90,
        ay=-35,
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#d62728",
    )

    fig.update_layout(
        title="Out-of-Sample Pareto Trade-Off: Velocity (α = 0) vs. Affinity (α = 1)",
        xaxis_title="Affinity Weight (α)",
        height=400,
        margin={"l": 55, "r": 55, "t": 50, "b": 45},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    fig.update_yaxes(title_text="Test Total Distance (m)", secondary_y=False)
    fig.update_yaxes(title_text="% Change vs. ABC Baseline", secondary_y=True)
    return fig


def build_convergence_figure(convergence_df: pd.DataFrame) -> go.Figure:
    """Plot Simulated Annealing current_J and best_J convergence over iterations."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=convergence_df["iteration"],
            y=convergence_df["current_J"],
            mode="lines",
            name="Current J (Accepted State)",
            line={"color": "rgba(31, 119, 180, 0.35)", "width": 1.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=convergence_df["iteration"],
            y=convergence_df["best_J"],
            mode="lines",
            name="Best-Ever J",
            line={"color": "#d62728", "width": 3},
        )
    )
    fig.add_hline(
        y=1.0,
        line_dash="dot",
        line_color="gray",
        annotation_text="ABC Warm Start (J = 1.0)",
        annotation_position="top right",
    )

    fig.update_layout(
        title="Simulated Annealing Convergence (α = 0.5, 50,000 Iterations)",
        xaxis_title="Iteration",
        yaxis_title="Normalized QAP Objective (J)",
        height=400,
        margin={"l": 55, "r": 25, "t": 50, "b": 45},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def main() -> None:
    """Render the Warehouse Slotting Optimizer Streamlit application."""
    st.set_page_config(
        page_title="Warehouse Slotting Optimizer",
        page_icon="📦",
        layout="wide",
    )

    artifacts = load_dashboard_artifacts()
    report = artifacts["eval_report"]
    slots_df = artifacts["slots_df"]
    velocity_df = artifacts["velocity_df"]
    alpha_sweep_df = artifacts["alpha_sweep_df"]
    convergence_df = artifacts["convergence_df"]
    rules_df = artifacts["rules_df"]
    affinity_df = artifacts["affinity_df"]

    # Sidebar controls & economic assumptions
    st.sidebar.title("Controls & Assumptions")
    show_affinity_links = st.sidebar.toggle("Show Top 15 Affinity Pairs", value=True)
    kpi_mode = st.sidebar.radio(
        "KPI Reporting Layout",
        options=["Optimized SA (α = 0.5)", "Best Out-of-Sample SA (α = 1.0)"],
        index=0,
    )

    if kpi_mode == "Optimized SA (α = 0.5)":
        vs_rand_pct = report["reductions_pct"]["optimized_default_vs_random_mean_pct"]
        vs_abc_pct = report["reductions_pct"]["optimized_default_vs_abc_pct"]
        econ_vs_rand = report["economic_impact"]["optimized_default_vs_random_mean"]
        econ_vs_abc = report["economic_impact"]["optimized_default_vs_abc"]
        selected_label = "α = 0.5 (balanced default)"
    else:
        vs_rand_pct = report["reductions_pct"]["best_alpha_vs_random_mean_pct"]
        vs_abc_pct = report["reductions_pct"]["best_alpha_vs_abc_pct"]
        econ_vs_rand = report["economic_impact"]["best_alpha_vs_random_mean"]
        econ_vs_abc = report["economic_impact"]["best_alpha_vs_abc"]
        selected_label = f"α = {report['best_out_of_sample_alpha']:.1f} (out-of-sample winner)"

    assumptions = econ_vs_rand["assumptions"]
    currency = assumptions["currency"]

    st.sidebar.markdown("---")
    st.sidebar.subheader("Economic Assumptions")
    st.sidebar.markdown(
        f"- **Walking Speed:** `{assumptions['walking_speed_m_per_s']} m/s`\n"
        f"- **Loaded Labor Cost:** `{assumptions['hourly_labor_cost']:.2f} {currency}/hr`\n"
        f"- **Test Holdout Span:** `{assumptions['test_period_days']:.2f} days` "
        f"(`{assumptions['num_test_orders']:,}` orders)\n"
        f"- **Annualization Factor:** `{assumptions['annual_factor']:.4f}×`\n"
        f"- **Artifact Source:** `{artifacts['data_source']}/`"
    )

    # Title
    st.title("📦 Warehouse Slotting Optimizer")
    st.caption(
        "FP-Growth Market Basket Analysis + Simulated Annealing (O(N) QAP) evaluated strictly "
        f"on unseen holdout orders — currently showing **{selected_label}**."
    )

    # KPI Header Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "% Distance Reduced vs. Random",
        f"{vs_rand_pct:.2f}%",
        delta=f"{econ_vs_rand['results']['distance_saved_test_period_m']:,.0f} m saved (test)",
    )
    col2.metric(
        "% Distance Reduced vs. ABC",
        f"{vs_abc_pct:.2f}%",
        delta=f"{econ_vs_abc['results']['distance_saved_test_period_m']:,.0f} m saved (test)",
    )
    col3.metric(
        "Projected Annual Hours Saved",
        f"{econ_vs_rand['results']['projected_annual_hours_saved']:.2f} hrs",
        delta=f"{econ_vs_abc['results']['projected_annual_hours_saved']:.2f} hrs vs. ABC",
    )
    col4.metric(
        f"Projected Annual Cost Savings ({currency})",
        f"${econ_vs_rand['results']['projected_annual_cost_savings']:,.2f}",
        delta=f"${econ_vs_abc['results']['projected_annual_cost_savings']:,.2f} vs. ABC",
    )

    st.markdown("---")

    # Side-by-Side Warehouse Layout Heatmaps
    st.subheader("2D Warehouse Layout Heatmaps (Random vs. ABC vs. Optimized SA)")
    st.caption(
        "Slots are positioned on the 10-aisle × 10-bay floor plan (200 slots, 16.5 m aisles) and "
        "colored by training pick frequency. Toggle **Show Top 15 Affinity Pairs** in the sidebar "
        "to inspect how co-ordered SKUs collapse into tight neighborhoods under SA."
    )

    random_df = build_layout_frame(artifacts["random_layout"], slots_df, velocity_df)
    abc_df = build_layout_frame(artifacts["abc_layout"], slots_df, velocity_df)
    opt_df = build_layout_frame(artifacts["optimized_layout"], slots_df, velocity_df)

    cmin = float(velocity_df["order_count"].min())
    cmax = float(velocity_df["order_count"].max())
    top_pairs = extract_top_affinity_pairs(affinity_df, top_k=15) if show_affinity_links else None

    h1, h2, h3 = st.columns(3)
    with h1:
        st.plotly_chart(
            build_warehouse_heatmap_figure(
                "Random Slotting (Seed 42)", random_df, cmin, cmax, top_pairs=top_pairs
            ),
            width="stretch",
        )
    with h2:
        st.plotly_chart(
            build_warehouse_heatmap_figure(
                "ABC / Velocity Slotting", abc_df, cmin, cmax, top_pairs=top_pairs
            ),
            width="stretch",
        )
    with h3:
        st.plotly_chart(
            build_warehouse_heatmap_figure(
                "Optimized SA (α = 0.5)",
                opt_df,
                cmin,
                cmax,
                top_pairs=top_pairs,
                show_colorbar=True,
            ),
            width="stretch",
        )

    st.markdown("---")

    # Alpha Sensitivity & SA Convergence
    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            build_alpha_sweep_figure(alpha_sweep_df, float(report["best_out_of_sample_alpha"])),
            width="stretch",
        )
    with c_right:
        st.plotly_chart(
            build_convergence_figure(convergence_df),
            width="stretch",
        )

    # Data & Rules Explorer
    with st.expander("Data & Association Rules Explorer", expanded=False):
        tab_rules, tab_bench = st.tabs(
            ["Top 15 Association Rules (by Lift)", "Out-of-Sample Benchmark Table"]
        )
        with tab_rules:
            display_cols = ["antecedents", "consequents", "support", "confidence", "lift"]
            st.dataframe(
                rules_df[display_cols].head(15),
                width="stretch",
                hide_index=True,
            )
        with tab_bench:
            h2h = report["head_to_head"]
            bench_rows = [
                {"Strategy": "Random (5-Seed Mean)", **h2h["random_5seed_mean"]},
                {"Strategy": "Random (Seed 42)", **h2h["random_seed_42"]},
                {"Strategy": "ABC / Velocity", **h2h["abc_velocity"]},
                {"Strategy": "Optimized SA (α = 0.5)", **h2h["optimized_default_alpha_0_5"]},
                {
                    "Strategy": f"Optimized SA (Best α = {h2h['optimized_best_alpha']['alpha']:.1f})",
                    **{
                        k: v
                        for k, v in h2h["optimized_best_alpha"].items()
                        if k != "alpha"
                    },
                },
            ]
            st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
