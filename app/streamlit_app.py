"""Interactive Portfolio Dashboard for Smart Retail Demand Recovery."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DIAG_DIR = REPORTS / "diagnostics"
UPGRADED_DIR = REPORTS / "modeling" / "upgraded"
ABLATION_DIR = REPORTS / "modeling" / "target_ablation"

st.set_page_config(
    page_title="Smart Retail — Demand Recovery & Forecasting",
    page_icon="🛒",
    layout="wide",
)


@st.cache_data
def load_reports() -> dict[str, pd.DataFrame]:
    return {
        "upgraded_metrics": pd.read_csv(UPGRADED_DIR / "metrics.csv"),
        "feature_importance": pd.read_csv(UPGRADED_DIR / "feature_importance.csv"),
        "ablation_metrics": pd.read_csv(ABLATION_DIR / "metrics.csv"),
        "cost_matrix": pd.read_csv(DIAG_DIR / "business_cost_matrix.csv"),
        "err_horizon": pd.read_csv(DIAG_DIR / "error_by_horizon.csv"),
        "err_stockout": pd.read_csv(DIAG_DIR / "error_by_stockout_tier.csv"),
        "err_volume": pd.read_csv(DIAG_DIR / "error_by_volume_tier.csv"),
        "err_category": pd.read_csv(DIAG_DIR / "error_by_category.csv"),
        "drift": pd.read_csv(DIAG_DIR / "drift_report.csv"),
    }


def main() -> None:
    st.title("Smart Retail: Stockout Demand Recovery & Forecasting")
    st.caption(
        "FreshRetailNet-50K (50,000 store-product pairs | 350,000 official test rows) — "
        "Comparing Observed Sales vs. Causal Median Demand Recovery (alpha = 0.5)"
    )

    required_files = [
        UPGRADED_DIR / "metrics.csv",
        DIAG_DIR / "business_cost_matrix.csv",
        DIAG_DIR / "drift_report.csv",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required_files if not p.exists()]
    if missing:
        st.error(
            "Missing report artifacts. Please run `Scripts/evaluate_portfolio_diagnostics.py` first.\n"
            f"Missing: {', '.join(missing)}"
        )
        return

    data = load_reports()
    upgraded = data["upgraded_metrics"]
    test_df = upgraded[upgraded["split"] == "test_eval"]

    # Top KPI banner
    obs_ns = test_df[(test_df["model_name"] == "lgbm_upgraded_observed") & (test_df["group"] == "no_stockout")].iloc[0]
    rec_ns = test_df[(test_df["model_name"] == "lgbm_upgraded_median_a0.5") & (test_df["group"] == "no_stockout")].iloc[0]
    cost_31 = data["cost_matrix"][
        (data["cost_matrix"]["group"] == "no_stockout") & (data["cost_matrix"]["cost_ratio_label"] == "3:1")
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Test MAE (No Stockout)",
        f"{rec_ns['mae']:.4f}",
        f"{rec_ns['vs_upgraded_obs_mae_change_pct']:.2f}% vs Observed",
        delta_color="inverse",
    )
    c2.metric(
        "Test WAPE (No Stockout)",
        f"{rec_ns['wape_pct']:.2f}%",
        f"{rec_ns['vs_upgraded_obs_wape_diff_pp']:.2f} pp vs Observed",
        delta_color="inverse",
    )
    c3.metric(
        "Inventory Cost Reduction (3:1)",
        f"{cost_31['cost_reduction_pct']:.2f}%",
        f"{cost_31['stockout_units_reduced']:,.0f} fewer stockout units",
    )
    c4.metric(
        "In-Stock Fill Rate (No Stockout)",
        f"{cost_31['candidate_fill_rate_pct']:.2f}%",
        f"+{cost_31['candidate_fill_rate_pct'] - cost_31['baseline_fill_rate_pct']:.2f} pp",
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Model & Alpha Comparison",
        "Business Cost Simulator",
        "Segmented Error Analysis",
        "Drift & Monitoring",
    ])

    with tab1:
        st.subheader("Official Test Evaluation (June 26 – July 2, 2024)")
        core_models = [
            "seasonal_naive",
            "lgbm_basic_observed",
            "lgbm_upgraded_observed",
            "lgbm_upgraded_median_a0.5",
        ]
        comp = test_df[test_df["model_name"].isin(core_models)].copy()
        fig_wape = px.bar(
            comp,
            x="wape_pct",
            y="model_name",
            color="group",
            barmode="group",
            orientation="h",
            text=comp["wape_pct"].map(lambda v: f"{v:.2f}%"),
            labels={"wape_pct": "WAPE (%)", "model_name": "Model", "group": "Evaluation Group"},
            title="Test WAPE Progression: Seasonal Naive -> Basic -> Upgraded Observed -> Upgraded Recovered",
        )
        fig_wape.update_layout(yaxis={"categoryorder": "array", "categoryarray": core_models[::-1]})
        st.plotly_chart(fig_wape, use_container_width=True)

        st.subheader("Recovery Strength (alpha) Trade-off: MAE vs. Bias")
        med_alpha = test_df[
            (test_df["feature_tier"] == "upgraded") & (test_df["recovery_method"].isin(["none", "median"]))
        ].sort_values("alpha")
        col_a, col_b = st.columns(2)
        with col_a:
            fig_mae = px.line(
                med_alpha, x="alpha", y="mae", color="group", markers=True,
                title="Test MAE across alpha", labels={"mae": "MAE", "alpha": "Recovery Strength (alpha)"},
            )
            st.plotly_chart(fig_mae, use_container_width=True)
        with col_b:
            fig_bias = px.line(
                med_alpha, x="alpha", y="bias_pct", color="group", markers=True,
                title="Test Bias (%) across alpha", labels={"bias_pct": "Bias (%)", "alpha": "Recovery Strength (alpha)"},
            )
            fig_bias.add_hline(y=0.0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_bias, use_container_width=True)

    with tab2:
        st.subheader("Interactive Asymmetric Replenishment Cost Simulator")
        st.write(
            "Adjust unit stockout penalty (lost gross margin / customer churn) vs. overstock penalty "
            "(holding / spoilage cost) to evaluate real test-week cost impact using exact test error units."
        )
        scol1, scol2, scol3 = st.columns(3)
        eval_group = scol1.selectbox("Evaluation Group", ["no_stockout", "all_days"], index=0)
        stockout_unit_cost = scol2.slider("Stockout Cost per Unit ($)", 0.5, 10.0, 3.0, 0.5)
        overstock_unit_cost = scol3.slider("Overstock / Spoilage Cost per Unit ($)", 0.5, 5.0, 1.0, 0.5)

        row_ref = data["cost_matrix"][data["cost_matrix"]["group"] == eval_group].iloc[0]
        base_cost = (
            stockout_unit_cost * row_ref["baseline_stockout_units"]
            + overstock_unit_cost * row_ref["baseline_overstock_units"]
        )
        cand_cost = (
            stockout_unit_cost * row_ref["candidate_stockout_units"]
            + overstock_unit_cost * row_ref["candidate_overstock_units"]
        )
        savings = base_cost - cand_cost
        savings_pct = 100.0 * savings / base_cost if base_cost > 0 else 0.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Observed Model (A) Weekly Cost", f"${base_cost:,.0f}")
        m2.metric("Recovered Model (D) Weekly Cost", f"${cand_cost:,.0f}")
        m3.metric("Weekly Cost Savings", f"${savings:,.0f}", f"{savings_pct:+.2f}%")

        fig_cost = go.Figure(data=[
            go.Bar(
                name="Observed (Arm A)",
                x=["Stockout Cost", "Overstock Cost", "Total Cost"],
                y=[
                    stockout_unit_cost * row_ref["baseline_stockout_units"],
                    overstock_unit_cost * row_ref["baseline_overstock_units"],
                    base_cost,
                ],
                marker_color="#3B82F6",
            ),
            go.Bar(
                name="Recovered (Arm D, alpha=0.5)",
                x=["Stockout Cost", "Overstock Cost", "Total Cost"],
                y=[
                    stockout_unit_cost * row_ref["candidate_stockout_units"],
                    overstock_unit_cost * row_ref["candidate_overstock_units"],
                    cand_cost,
                ],
                marker_color="#0F766E",
            ),
        ])
        fig_cost.update_layout(barmode="group", title=f"Weekly Replenishment Cost Breakdown ({eval_group})")
        st.plotly_chart(fig_cost, use_container_width=True)
        st.dataframe(data["cost_matrix"], use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Segmented Error Analysis (No Recorded Stockouts, Test Eval)")
        seg_choice = st.radio(
            "Breakdown Dimension",
            ["Forecast Horizon (Day 1-7)", "28-Day Stockout History Tier", "28-Day Sales Volume Tier", "Management Group"],
            horizontal=True,
        )
        mapping = {
            "Forecast Horizon (Day 1-7)": data["err_horizon"],
            "28-Day Stockout History Tier": data["err_stockout"],
            "28-Day Sales Volume Tier": data["err_volume"],
            "Management Group": data["err_category"],
        }
        seg_df = mapping[seg_choice].copy()
        seg_df["mae_reduction_pct"] = -seg_df["mae_change_pct"]

        fig_seg = px.bar(
            seg_df,
            x="segment",
            y="mae_reduction_pct",
            text=seg_df["mae_reduction_pct"].map(lambda v: f"{v:+.2f}%"),
            color="mae_reduction_pct",
            color_continuous_scale="Teal",
            title=f"MAE Reduction (%) — Arm D vs Arm A by {seg_choice}",
            labels={"segment": seg_choice, "mae_reduction_pct": "MAE Reduction (%)"},
        )
        st.plotly_chart(fig_seg, use_container_width=True)
        st.dataframe(seg_df, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Train vs. Eval Feature & Target Drift (PSI & KS-test)")
        drift_df = data["drift"].copy()
        fig_drift = px.bar(
            drift_df.sort_values("psi", ascending=True),
            x="psi",
            y="feature",
            color="psi_status",
            orientation="h",
            color_discrete_map={"stable": "#0F766E", "moderate_shift": "#D97706", "major_shift": "#DC2626"},
            title="Population Stability Index (PSI): Train (Apr 25 – Jun 25) vs. Eval (Jun 26 – Jul 2)",
        )
        fig_drift.add_vline(x=0.10, line_dash="dash", line_color="#D97706", annotation_text="0.10 Moderate")
        fig_drift.add_vline(x=0.25, line_dash="dash", line_color="#DC2626", annotation_text="0.25 Major")
        st.plotly_chart(fig_drift, use_container_width=True)
        st.dataframe(drift_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
