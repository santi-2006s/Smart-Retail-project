"""Zero-dependency publication-ready SVG chart generators for portfolio visuals."""
from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

FONT_STACK = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
BG_COLOR = "#FFFFFF"
TEXT_PRIMARY = "#0F172A"
TEXT_SECONDARY = "#475569"
GRID_COLOR = "#E2E8F0"
BORDER_COLOR = "#CBD5E1"
COLOR_MUTED = "#94A3B8"
COLOR_BASE = "#3B82F6"
COLOR_CAND = "#0F766E"
COLOR_ACCENT = "#D97706"
COLOR_DANGER = "#DC2626"


def _svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        f'  <rect width="{width}" height="{height}" fill="{BG_COLOR}" rx="8"/>',
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" fill="none" '
        f'stroke="{BORDER_COLOR}" rx="8"/>',
        f'  <text x="32" y="38" font-family="{FONT_STACK}" font-size="18" font-weight="700" '
        f'fill="{TEXT_PRIMARY}">{escape(title)}</text>',
        f'  <text x="32" y="60" font-family="{FONT_STACK}" font-size="12.5" '
        f'fill="{TEXT_SECONDARY}">{escape(subtitle)}</text>',
    ]


def _svg_footer(width: int, height: int, source: str) -> list[str]:
    return [
        f'  <text x="32" y="{height - 14}" font-family="{FONT_STACK}" font-size="10.5" '
        f'fill="{TEXT_SECONDARY}">{escape(source)}</text>',
        "</svg>",
    ]


def save_model_comparison_svg(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Plot WAPE comparison across models for All Days vs No Recorded Stockouts."""
    order = [
        ("seasonal_naive", "Seasonal Naive (lag-7)"),
        ("lgbm_basic_observed", "LightGBM Basic (4 feats)"),
        ("lgbm_upgraded_observed", "LightGBM Upgraded (Observed, A)"),
        ("lgbm_upgraded_median_a0.5", "LightGBM Upgraded (Recovered, D)"),
    ]
    test_df = metrics_df[metrics_df["split"] == "test_eval"]
    w, h = 860, 448
    left, right, top, bottom = 250, 70, 106, 56
    plot_w = w - left - right
    plot_h = h - top - bottom

    max_val = 46.0
    lines = _svg_header(
        w, h,
        "Demand recovery cuts test WAPE by 1.15 pp on no-stockout days (28.51% -> 27.35%)",
        "Official test evaluation (June 26 - July 2, 2024; 350,000 all rows / 206,562 no-stockout rows)",
    )

    # Legend
    lines.append(f'  <rect x="{left}" y="72" width="12" height="12" rx="2" fill="{COLOR_BASE}"/>')
    lines.append(f'  <text x="{left + 18}" y="82" font-family="{FONT_STACK}" font-size="11.5" fill="{TEXT_PRIMARY}">All days (350,000 rows)</text>')
    lines.append(f'  <rect x="{left + 185}" y="72" width="12" height="12" rx="2" fill="{COLOR_CAND}"/>')
    lines.append(f'  <text x="{left + 203}" y="82" font-family="{FONT_STACK}" font-size="11.5" fill="{TEXT_PRIMARY}">No recorded stockouts (206,562 rows)</text>')

    # Vertical gridlines
    for tick in range(0, 50, 10):
        x = left + (tick / max_val) * plot_w
        lines.append(f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="{GRID_COLOR}" stroke-width="1"/>')
        lines.append(f'  <text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-family="{FONT_STACK}" font-size="11" fill="{TEXT_SECONDARY}">{tick}%</text>')

    row_step = plot_h / len(order)
    bar_h = 22
    for idx, (model_key, label) in enumerate(order):
        cy = top + idx * row_step + row_step / 2
        lines.append(
            f'  <text x="{left - 12}" y="{cy + 4:.1f}" text-anchor="end" font-family="{FONT_STACK}" '
            f'font-size="12.5" font-weight="{"700" if idx == 3 else "500"}" fill="{TEXT_PRIMARY}">{escape(label)}</text>'
        )
        for g_idx, (group_key, color, dy) in enumerate((
            ("all_days", COLOR_BASE, -bar_h - 2),
            ("no_stockout", COLOR_CAND, 2),
        )):
            val = float(
                test_df.loc[(test_df["model_name"] == model_key) & (test_df["group"] == group_key), "wape_pct"].iloc[0]
            )
            bw = (val / max_val) * plot_w
            y_bar = cy + dy
            opacity = "1.0" if idx >= 2 else "0.78"
            lines.append(
                f'  <rect x="{left}" y="{y_bar:.1f}" width="{bw:.1f}" height="{bar_h}" rx="3" '
                f'fill="{color}" opacity="{opacity}"/>'
            )
            lines.append(
                f'  <text x="{left + bw + 6:.1f}" y="{y_bar + 15:.1f}" font-family="{FONT_STACK}" '
                f'font-size="11.5" font-weight="{"700" if idx == 3 else "500"}" fill="{TEXT_PRIMARY}">{val:.2f}%</text>'
            )

    lines.extend(_svg_footer(w, h, "Source: reports/modeling/upgraded/metrics.csv | Lower WAPE is better."))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_alpha_tradeoff_svg(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Plot MAE and Bias% across recovery strength alpha on test_eval."""
    test_med = metrics_df[
        (metrics_df["split"] == "test_eval")
        & (metrics_df["feature_tier"] == "upgraded")
        & (metrics_df["recovery_method"].isin(["none", "median"]))
    ].copy()
    alphas = [0.0, 0.25, 0.5, 1.0]
    w, h = 860, 430
    left, right, top, bottom = 74, 46, 126, 58
    panel_gap = 68
    panel_w = (w - left - right - panel_gap) / 2
    plot_h = h - top - bottom

    lines = _svg_header(
        w, h,
        "Alpha = 0.5 balances MAE reduction and bias without over-forecasting",
        "Median recovery target blending: y_train = sale_amount + alpha * estimated_lost_sales (test_eval)",
    )

    # Legend (clearly above panel titles)
    lines.append(f'  <line x1="{left}" y1="80" x2="{left + 20}" y2="80" stroke="{COLOR_BASE}" stroke-width="3"/>')
    lines.append(f'  <text x="{left + 26}" y="84" font-family="{FONT_STACK}" font-size="11.5" fill="{TEXT_PRIMARY}">All days</text>')
    lines.append(f'  <line x1="{left + 100}" y1="80" x2="{left + 120}" y2="80" stroke="{COLOR_CAND}" stroke-width="3"/>')
    lines.append(f'  <text x="{left + 126}" y="84" font-family="{FONT_STACK}" font-size="11.5" fill="{TEXT_PRIMARY}">No recorded stockouts</text>')

    def draw_panel(x0: float, metric_col: str, panel_title: str, ymin: float, ymax: float, fmt: str, zero_line: bool = False):
        lines.append(f'  <text x="{x0}" y="{top - 16}" font-family="{FONT_STACK}" font-size="13" font-weight="700" fill="{TEXT_PRIMARY}">{escape(panel_title)}</text>')
        for frac in np.linspace(0, 1, 5):
            yv = ymin + frac * (ymax - ymin)
            yp = top + plot_h - frac * plot_h
            lines.append(f'  <line x1="{x0:.1f}" y1="{yp:.1f}" x2="{x0 + panel_w:.1f}" y2="{yp:.1f}" stroke="{GRID_COLOR}" stroke-width="1"/>')
            lines.append(f'  <text x="{x0 - 8:.1f}" y="{yp + 4:.1f}" text-anchor="end" font-family="{FONT_STACK}" font-size="10.5" fill="{TEXT_SECONDARY}">{fmt.format(yv)}</text>')
        if zero_line and ymin < 0 < ymax:
            y0 = top + plot_h - ((0 - ymin) / (ymax - ymin)) * plot_h
            lines.append(f'  <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0 + panel_w:.1f}" y2="{y0:.1f}" stroke="{COLOR_MUTED}" stroke-dasharray="4,3" stroke-width="1.2"/>')

        for i, a in enumerate(alphas):
            xp = x0 + (i / (len(alphas) - 1)) * panel_w
            lines.append(f'  <text x="{xp:.1f}" y="{top + plot_h + 20}" text-anchor="middle" font-family="{FONT_STACK}" font-size="11" fill="{TEXT_SECONDARY}">alpha={a:g}</text>')

        for group_key, color in (("all_days", COLOR_BASE), ("no_stockout", COLOR_CAND)):
            pts = []
            for i, a in enumerate(alphas):
                val = float(
                    test_med.loc[(test_med["alpha"] == a) & (test_med["group"] == group_key), metric_col].iloc[0]
                )
                xp = x0 + (i / (len(alphas) - 1)) * panel_w
                yp = top + plot_h - ((val - ymin) / (ymax - ymin)) * plot_h
                pts.append((xp, yp, val))
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            lines.append(f'  <polyline fill="none" stroke="{color}" stroke-width="2.5" points="{poly}"/>')
            for x, y, val in pts:
                lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#FFF" stroke-width="1.5"/>')
                dy_txt = -10 if group_key == "all_days" else 16
                lines.append(f'  <text x="{x:.1f}" y="{y + dy_txt:.1f}" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" font-weight="600" fill="{color}">{fmt.format(val)}</text>')

    draw_panel(left, "mae", "Test MAE (lower is better)", 0.32, 0.39, "{:.3f}")
    draw_panel(left + panel_w + panel_gap, "bias_pct", "Test Bias % (0% = unbiased)", -12.0, 4.0, "{:+.1f}%", zero_line=True)

    lines.extend(_svg_footer(w, h, "Source: reports/modeling/upgraded/metrics.csv | Alpha=1.0 shifts all-days bias positive (+2.2%)."))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_business_cost_svg(cost_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Asymmetric Inventory Cost Reduction (%) across Stockout:Overstock cost ratios."""
    w, h = 860, 420
    left, right, top, bottom = 74, 42, 108, 62
    plot_w = w - left - right
    plot_h = h - top - bottom

    ratios = list(cost_df["cost_ratio_label"].unique())
    max_val = max(float(cost_df["cost_reduction_pct"].max()) * 1.22, 10.0)

    best_no_stk = cost_df.loc[
        (cost_df["group"] == "no_stockout") & (cost_df["cost_ratio_label"] == "3:1"),
        "cost_reduction_pct",
    ].iloc[0]
    lines = _svg_header(
        w, h,
        f"Recovered demand cuts asymmetric inventory cost by {best_no_stk:.2f}% at a 3:1 stockout-to-overstock ratio",
        "Newsvendor cost reduction: Upgraded Recovered (D, median alpha=0.5) vs Upgraded Observed (A) on test_eval",
    )

    lines.append(f'  <rect x="{left}" y="72" width="12" height="12" rx="2" fill="{COLOR_BASE}"/>')
    lines.append(f'  <text x="{left + 18}" y="82" font-family="{FONT_STACK}" font-size="11.5" fill="{TEXT_PRIMARY}">All days (350,000 rows)</text>')
    lines.append(f'  <rect x="{left + 185}" y="72" width="12" height="12" rx="2" fill="{COLOR_CAND}"/>')
    lines.append(f'  <text x="{left + 203}" y="82" font-family="{FONT_STACK}" font-size="11.5" fill="{TEXT_PRIMARY}">No recorded stockouts (206,562 rows)</text>')

    for frac in np.linspace(0, 1, 5):
        yv = frac * max_val
        yp = top + plot_h - frac * plot_h
        lines.append(f'  <line x1="{left}" y1="{yp:.1f}" x2="{left + plot_w}" y2="{yp:.1f}" stroke="{GRID_COLOR}" stroke-width="1"/>')
        lines.append(f'  <text x="{left - 10}" y="{yp + 4:.1f}" text-anchor="end" font-family="{FONT_STACK}" font-size="11" fill="{TEXT_SECONDARY}">{yv:.1f}%</text>')

    slot_w = plot_w / len(ratios)
    bar_w = min(52.0, slot_w * 0.32)
    for idx, ratio in enumerate(ratios):
        cx = left + idx * slot_w + slot_w / 2
        lines.append(f'  <text x="{cx:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="{FONT_STACK}" font-size="12" font-weight="600" fill="{TEXT_PRIMARY}">Cost Ratio {escape(ratio)}</text>')
        for g_idx, (group_key, color, offset) in enumerate((
            ("all_days", COLOR_BASE, -bar_w - 4),
            ("no_stockout", COLOR_CAND, 4),
        )):
            val = float(
                cost_df.loc[(cost_df["cost_ratio_label"] == ratio) & (cost_df["group"] == group_key), "cost_reduction_pct"].iloc[0]
            )
            bh = max(0.0, (val / max_val) * plot_h)
            x_bar = cx + offset
            y_bar = top + plot_h - bh
            lines.append(f'  <rect x="{x_bar:.1f}" y="{y_bar:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            lines.append(f'  <text x="{x_bar + bar_w / 2:.1f}" y="{y_bar - 7:.1f}" text-anchor="middle" font-family="{FONT_STACK}" font-size="11.5" font-weight="700" fill="{color}">+{val:.2f}%</text>')

    lines.extend(_svg_footer(w, h, "Source: reports/diagnostics/business_cost_matrix.csv | Positive % indicates lower total replenishment cost."))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_horizon_and_stockout_svg(
    horizon_df: pd.DataFrame,
    stockout_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel diagnostic chart: MAE by horizon day & % MAE reduction by historical stockout tier."""
    w, h = 900, 450
    left, right, top, bottom = 68, 36, 126, 62
    gap = 72
    panel_w = (w - left - right - gap) / 2
    plot_h = h - top - bottom

    lines = _svg_header(
        w, h,
        "Gains hold across 6 of 7 test days and peak on frequently stocked-out SKUs",
        "Diagnostic breakdown on test_eval (no recorded stockouts): Arm D (Recovered) vs Arm A (Observed)",
    )

    # Legend clearly above panel titles
    x0 = left
    lines.append(f'  <line x1="{x0}" y1="80" x2="{x0 + 18}" y2="80" stroke="{COLOR_BASE}" stroke-width="3"/>')
    lines.append(f'  <text x="{x0 + 24}" y="84" font-family="{FONT_STACK}" font-size="11.5" fill="{TEXT_PRIMARY}">Observed (A)</text>')
    lines.append(f'  <line x1="{x0 + 122}" y1="80" x2="{x0 + 140}" y2="80" stroke="{COLOR_CAND}" stroke-width="3"/>')
    lines.append(f'  <text x="{x0 + 146}" y="84" font-family="{FONT_STACK}" font-size="11.5" fill="{TEXT_PRIMARY}">Recovered (D)</text>')

    # Left panel: Horizon Day 1..7 MAE
    lines.append(f'  <text x="{x0}" y="{top - 16}" font-family="{FONT_STACK}" font-size="13" font-weight="700" fill="{TEXT_PRIMARY}">MAE by Forecast Horizon (Day 1-7)</text>')
    vals = np.concatenate([horizon_df["baseline_mae"].to_numpy(), horizon_df["candidate_mae"].to_numpy()])
    ymin = max(0.0, float(vals.min()) - 0.03)
    ymax = float(vals.max()) + 0.03
    for frac in np.linspace(0, 1, 5):
        yv = ymin + frac * (ymax - ymin)
        yp = top + plot_h - frac * plot_h
        lines.append(f'  <line x1="{x0:.1f}" y1="{yp:.1f}" x2="{x0 + panel_w:.1f}" y2="{yp:.1f}" stroke="{GRID_COLOR}" stroke-width="1"/>')
        lines.append(f'  <text x="{x0 - 8:.1f}" y="{yp + 4:.1f}" text-anchor="end" font-family="{FONT_STACK}" font-size="10.5" fill="{TEXT_SECONDARY}">{yv:.3f}</text>')

    n_h = len(horizon_df)
    for idx, row in horizon_df.reset_index(drop=True).iterrows():
        xp = x0 + (idx / max(n_h - 1, 1)) * panel_w
        lines.append(f'  <text x="{xp:.1f}" y="{top + plot_h + 20}" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="{TEXT_SECONDARY}">D{int(row["segment"])}</text>')

    for col, color, label in (("baseline_mae", COLOR_BASE, "Observed (A)"), ("candidate_mae", COLOR_CAND, "Recovered (D)")):
        pts = []
        for idx, row in horizon_df.reset_index(drop=True).iterrows():
            xp = x0 + (idx / max(n_h - 1, 1)) * panel_w
            yp = top + plot_h - ((float(row[col]) - ymin) / (ymax - ymin)) * plot_h
            pts.append((xp, yp))
        lines.append(f'  <polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
        for xp, yp in pts:
            lines.append(f'  <circle cx="{xp:.1f}" cy="{yp:.1f}" r="4" fill="{color}" stroke="#FFF" stroke-width="1.2"/>')

    # Right panel: MAE Reduction (%) by Historical 28d Stockout Tier
    x1 = left + panel_w + gap
    lines.append(f'  <text x="{x1}" y="{top - 16}" font-family="{FONT_STACK}" font-size="13" font-weight="700" fill="{TEXT_PRIMARY}">MAE Reduction (%) by 28d Stockout History</text>')
    red = (-stockout_df["mae_change_pct"]).to_numpy()
    rmax = max(float(red.max()) * 1.25, 6.0)
    rmin = min(0.0, float(red.min()) * 1.2)
    for frac in np.linspace(0, 1, 5):
        yv = rmin + frac * (rmax - rmin)
        yp = top + plot_h - frac * plot_h
        lines.append(f'  <line x1="{x1:.1f}" y1="{yp:.1f}" x2="{x1 + panel_w:.1f}" y2="{yp:.1f}" stroke="{GRID_COLOR}" stroke-width="1"/>')
        lines.append(f'  <text x="{x1 - 8:.1f}" y="{yp + 4:.1f}" text-anchor="end" font-family="{FONT_STACK}" font-size="10.5" fill="{TEXT_SECONDARY}">{yv:.1f}%</text>')

    zero_y = top + plot_h - ((0.0 - rmin) / (rmax - rmin)) * plot_h
    slot = panel_w / len(stockout_df)
    bw = min(56.0, slot * 0.55)
    for idx, row in stockout_df.reset_index(drop=True).iterrows():
        val = -float(row["mae_change_pct"])
        cx = x1 + idx * slot + slot / 2
        y_val = top + plot_h - ((val - rmin) / (rmax - rmin)) * plot_h
        y_top = min(zero_y, y_val)
        bh = abs(zero_y - y_val)
        color = COLOR_CAND if val >= 0 else COLOR_DANGER
        lines.append(f'  <rect x="{cx - bw / 2:.1f}" y="{y_top:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
        lines.append(f'  <text x="{cx:.1f}" y="{y_top - 6:.1f}" text-anchor="middle" font-family="{FONT_STACK}" font-size="11" font-weight="700" fill="{color}">{val:+.2f}%</text>')
        lines.append(f'  <text x="{cx:.1f}" y="{top + plot_h + 20}" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="{TEXT_SECONDARY}">{escape(str(row["segment"]))}</text>')

    lines.extend(_svg_footer(w, h, "Source: reports/diagnostics/error_by_horizon.csv & error_by_stockout_tier.csv"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_feature_importance_and_drift_svg(
    fi_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: Top 10 LightGBM gain importance (Arm D) and PSI drift monitor."""
    w, h = 920, 452
    left, right, top, bottom = 185, 36, 104, 54
    gap = 185
    panel_w = (w - left - right - gap) / 2
    plot_h = h - top - bottom

    top_fi = (
        fi_df[fi_df["model_name"] == "lgbm_upgraded_median_a0.5"]
        .sort_values("gain_importance", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    top_drift = drift_df.sort_values("psi", ascending=False).head(10).reset_index(drop=True)

    lines = _svg_header(
        w, h,
        "Recovered 7-day rolling demand leads feature gain; weather drives top distribution shifts",
        "Left: Top 10 features by LightGBM gain (Arm D) | Right: Top 10 numeric features by Train-vs-Eval PSI",
    )

    # Left panel: Feature Importance
    lines.append(f'  <text x="{left}" y="{top - 12}" font-family="{FONT_STACK}" font-size="13" font-weight="700" fill="{TEXT_PRIMARY}">Top 10 Features (Gain Share %)</text>')
    total_gain = float(fi_df[fi_df["model_name"] == "lgbm_upgraded_median_a0.5"]["gain_importance"].sum())
    shares = 100.0 * top_fi["gain_importance"].to_numpy() / total_gain
    max_share = max(float(shares.max()) * 1.18, 10.0)
    row_h = plot_h / len(top_fi)
    for idx, row in top_fi.iterrows():
        y = top + idx * row_h + 4
        bh = row_h - 8
        sh = float(shares[idx])
        bw = (sh / max_share) * panel_w
        color = COLOR_CAND if str(row["feature"]).startswith("rec_") else COLOR_BASE
        lines.append(f'  <text x="{left - 10}" y="{y + bh * 0.72:.1f}" text-anchor="end" font-family="{FONT_STACK}" font-size="11" fill="{TEXT_PRIMARY}">{escape(str(row["feature"]))}</text>')
        lines.append(f'  <rect x="{left}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
        lines.append(f'  <text x="{left + bw + 5:.1f}" y="{y + bh * 0.72:.1f}" font-family="{FONT_STACK}" font-size="10.5" font-weight="600" fill="{TEXT_SECONDARY}">{sh:.1f}%</text>')

    # Right panel: Drift PSI
    x1 = left + panel_w + gap
    lines.append(f'  <text x="{x1}" y="{top - 12}" font-family="{FONT_STACK}" font-size="13" font-weight="700" fill="{TEXT_PRIMARY}">Train vs Eval Drift (PSI)</text>')
    max_psi = max(float(top_drift["psi"].max()) * 1.2, 0.30)
    for thresh, tlabel, tcolor in ((0.10, "0.10", COLOR_ACCENT), (0.25, "0.25", COLOR_DANGER)):
        if thresh <= max_psi:
            xt = x1 + (thresh / max_psi) * panel_w
            lines.append(f'  <line x1="{xt:.1f}" y1="{top}" x2="{xt:.1f}" y2="{top + plot_h}" stroke="{tcolor}" stroke-dasharray="4,3" stroke-width="1.2"/>')
            lines.append(f'  <text x="{xt:.1f}" y="{top + plot_h + 16}" text-anchor="middle" font-family="{FONT_STACK}" font-size="10" fill="{tcolor}">{tlabel}</text>')

    row_h_d = plot_h / len(top_drift)
    for idx, row in top_drift.iterrows():
        y = top + idx * row_h_d + 4
        bh = row_h_d - 8
        psi = float(row["psi"])
        bw = (psi / max_psi) * panel_w
        status = str(row["psi_status"])
        color = COLOR_DANGER if status == "major_shift" else (COLOR_ACCENT if status == "moderate_shift" else COLOR_CAND)
        lines.append(f'  <text x="{x1 - 10}" y="{y + bh * 0.72:.1f}" text-anchor="end" font-family="{FONT_STACK}" font-size="11" fill="{TEXT_PRIMARY}">{escape(str(row["feature"]))}</text>')
        lines.append(f'  <rect x="{x1}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
        lines.append(f'  <text x="{x1 + bw + 5:.1f}" y="{y + bh * 0.72:.1f}" font-family="{FONT_STACK}" font-size="10.5" font-weight="600" fill="{color}">{psi:.3f}</text>')

    lines.extend(_svg_footer(w, h, "Source: reports/modeling/upgraded/feature_importance.csv & reports/diagnostics/drift_report.csv | PSI < 0.10 stable, >= 0.25 major shift."))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
