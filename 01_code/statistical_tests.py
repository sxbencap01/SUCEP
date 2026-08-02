from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import auc, roc_curve


def bootstrap_ci(values, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cliffs_delta(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan
    gt = sum(np.sum(xi > y) for xi in x)
    lt = sum(np.sum(xi < y) for xi in x)
    return float((gt - lt) / (len(x) * len(y)))


def significance_table(details: pd.DataFrame, target: str = "SUCEP") -> pd.DataFrame:
    rows = []
    if details.empty or target not in details["method"].unique():
        return pd.DataFrame(rows)
    target_df = details[details["method"] == target]
    for method in sorted(details["method"].unique()):
        if method == target:
            continue
        other = details[details["method"] == method]
        for metric, alt in [("risk_score", "less"), ("real_curve_deviation", "two-sided")]:
            x = target_df[metric].values
            y = other[metric].values
            p = np.nan
            if len(x) > 5 and len(y) > 5:
                try:
                    _, p = mannwhitneyu(x, y, alternative=alt)
                except Exception:
                    p = np.nan
            lo, hi = bootstrap_ci(x)
            rows.append({
                "comparison": f"{target} vs {method}",
                "metric": metric,
                "target_mean": float(np.nanmean(x)),
                "baseline_mean": float(np.nanmean(y)),
                "target_ci95_low": lo,
                "target_ci95_high": hi,
                "mannwhitney_p": p,
                "cliffs_delta": cliffs_delta(x, y),
                "alternative": alt,
            })
    return pd.DataFrame(rows)


def risk_auc_table(details: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, g in details.groupby("method"):
        valid = g.dropna(subset=["defect_label", "risk_score"])
        if valid["defect_label"].nunique() < 2:
            roc_auc = np.nan
        else:
            fpr, tpr, _ = roc_curve(valid["defect_label"], valid["risk_score"])
            roc_auc = float(auc(fpr, tpr))
        rows.append({"method": method, "risk_auc_vs_real_GT_label": roc_auc, "n": len(valid)})
    return pd.DataFrame(rows)

