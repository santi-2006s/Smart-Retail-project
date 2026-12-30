"""Data and target drift monitoring utilities (PSI and KS-test)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def classify_psi(psi_value: float) -> str:
    """Classify PSI magnitude using standard industry thresholds."""
    if not np.isfinite(psi_value):
        return "unknown"
    if psi_value < 0.10:
        return "stable"
    if psi_value < 0.25:
        return "moderate_shift"
    return "major_shift"


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and target arrays."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return float("nan")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        # Constant feature in reference distribution.
        ref_val = edges[0]
        exp_pct = np.array([1.0 - eps, eps])
        same_ratio = float(np.mean(act == ref_val))
        act_pct = np.clip(np.array([same_ratio, 1.0 - same_ratio]), eps, 1.0)
        act_pct = act_pct / act_pct.sum()
        return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / len(exp), eps, None)
    act_pct = np.clip(act_counts / len(act), eps, None)
    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_ks_statistic(expected: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return float("nan"), float("nan")
    res = ks_2samp(exp, act)
    return float(res.statistic), float(res.pvalue)


def compute_drift_report(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    numeric_features: Sequence[str],
    bins: int = 10,
) -> pd.DataFrame:
    """Build a feature-level drift table comparing train vs eval distributions."""
    rows = []
    for feat in numeric_features:
        exp = train_df[feat].to_numpy(dtype=np.float64, copy=False)
        act = eval_df[feat].to_numpy(dtype=np.float64, copy=False)
        exp_clean = exp[np.isfinite(exp)]
        act_clean = act[np.isfinite(act)]
        train_mean = float(np.mean(exp_clean)) if len(exp_clean) else np.nan
        eval_mean = float(np.mean(act_clean)) if len(act_clean) else np.nan
        mean_shift_pct = (
            100.0 * (eval_mean - train_mean) / abs(train_mean)
            if np.isfinite(train_mean) and abs(train_mean) > 1e-12
            else np.nan
        )
        psi = compute_psi(exp_clean, act_clean, bins=bins)
        ks_stat, ks_pval = compute_ks_statistic(exp_clean, act_clean)
        rows.append({
            "feature": feat,
            "train_mean": train_mean,
            "eval_mean": eval_mean,
            "mean_shift_pct": mean_shift_pct,
            "psi": psi,
            "psi_status": classify_psi(psi),
            "ks_stat": ks_stat,
            "ks_pvalue": ks_pval,
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
