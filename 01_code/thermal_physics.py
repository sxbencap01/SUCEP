from __future__ import annotations

import numpy as np
import pandas as pd

from process_config import ProcessConfig, RECIPE_COLS, SOLDER_PASTE_PROFILES


def simulate_reflow_response(recipe: np.ndarray, row: pd.Series, cfg: ProcessConfig) -> dict[str, float]:
    paste = SOLDER_PASTE_PROFILES[cfg.paste_type]
    comp_count = max(float(row.get("component_count", 1.0)), 1.0)
    density = max(float(row.get("component_density", 1.0)), 1e-6)
    pad_entropy = max(float(row.get("pad_entropy", 1.0)), 0.0)
    thermal_mass = np.log1p(comp_count) * (1.0 + 0.12 * np.log1p(density)) * (1.0 + 0.03 * pad_entropy)
    thermal_mass = float(np.clip(thermal_mass, 1.0, 25.0))
    k_large = cfg.k_heat_base / (1.0 + 0.08 * thermal_mass)
    k_small = cfg.k_heat_base * (1.0 + 0.04 * thermal_mass)
    speed = max(float(recipe[10]), 1.0)
    dt_zone = cfg.zone_length_cm / speed
    large_t = 25.0
    small_t = 25.0
    large_peak = 25.0
    small_peak = 25.0
    above_melt_time = 0.0
    max_delta = 0.0
    for idx, env in enumerate(recipe[:10]):
        # The ten controllable oven zones are modeled as preheat, soak and
        # peak zones. Post-oven cooling is natural and is not represented as a
        # controllable temperature setting in this recommendation vector.
        a_large = np.exp(-k_large * dt_zone)
        a_small = np.exp(-k_small * dt_zone)
        large_t = a_large * large_t + (1 - a_large) * env
        small_t = a_small * small_t + (1 - a_small) * env
        large_peak = max(large_peak, large_t)
        small_peak = max(small_peak, small_t)
        max_delta = max(max_delta, abs(small_t - large_t))
        if min(large_t, small_t) > paste["melting_point"]:
            above_melt_time += dt_zone * 60.0
    risk = metallurgical_risk(large_peak, small_peak, max_delta, above_melt_time, paste)
    # Hard violations are limited to recipe/device red lines. Board-level thermal
    # response is a surrogate here, so it is reported as calibrated risk instead.
    hard_violation = int(
        np.any(np.asarray(recipe[:10], dtype=float) < 25.0)
        or np.any(np.asarray(recipe[:10], dtype=float) > paste["max_temp_limit"] + 20.0)
        or float(recipe[10]) < 35.0
        or float(recipe[10]) > 130.0
    )
    return {
        "large_peak": float(large_peak),
        "small_peak": float(small_peak),
        "max_delta_t": float(max_delta),
        "tal_seconds": float(above_melt_time),
        "risk_score": float(risk),
        "violation": hard_violation,
    }


def metallurgical_risk(large_peak: float, small_peak: float, max_delta: float, tal_seconds: float, paste: dict) -> float:
    risk = 0.0
    if large_peak < paste["melting_point"] + 5:
        risk += (paste["melting_point"] + 5 - large_peak) * 2.0
    if large_peak < paste["peak_min"]:
        risk += (paste["peak_min"] - large_peak) * 0.8
    if small_peak > paste["max_temp_limit"]:
        risk += (small_peak - paste["max_temp_limit"]) * 2.0
    if small_peak > paste["peak_max"]:
        risk += (small_peak - paste["peak_max"]) * 0.6
    if max_delta > paste["delta_t_limit"]:
        risk += (max_delta - paste["delta_t_limit"]) * 1.5
    if tal_seconds < 20:
        risk += (20 - tal_seconds) * 0.1
    if tal_seconds > 120:
        risk += (tal_seconds - 120) * 0.1
    return float(max(risk, 0.0))


def project_recipe(recipe: np.ndarray, row: pd.Series, cfg: ProcessConfig, strength: float = 1.0) -> np.ndarray:
    paste = SOLDER_PASTE_PROFILES[cfg.paste_type]
    out = np.asarray(recipe, dtype=float).copy()
    # Conservative physics-informed projection: keep close to real adopted
    # curves while enforcing the three-stage in-oven profile: preheat
    # (zones 0-2), soak (zones 3-6) and peak (zones 7-9). Cooling occurs
    # after the oven and is not optimized as a controllable zone.
    out[:3] = np.clip(out[:3], 105, 175)
    out[3:7] = np.clip(out[3:7], paste["soak_min"], paste["soak_max"])
    out[7:10] = np.clip(out[7:10], paste["peak_min"], min(paste["peak_max"] + 5, paste["max_temp_limit"]))
    out[:3] = np.maximum.accumulate(out[:3])
    out[3:7] = np.maximum.accumulate(out[3:7])
    out[7:10] = np.maximum.accumulate(out[7:10])
    out[3] = max(out[3], min(out[2], paste["soak_max"]))
    out[6] = max(out[6], paste["peak_min"] - 45.0)
    out[3:6] = np.maximum(out[3:6], out[6] - 38.0)
    out[7] = max(out[7], paste["peak_min"], min(out[6], paste["max_temp_limit"]))
    out[3:7] = np.maximum.accumulate(out[3:7])
    out[7:10] = np.maximum.accumulate(out[7:10])
    for i in range(1, 10):
        out[i] = max(out[i], out[i - 1])
        out[i] = min(out[i], out[i - 1] + 45.0)
    density = float(row.get("component_density", 0.0))
    count = float(row.get("component_count", 1.0))
    mass_adjust = np.clip(np.log1p(count) / 12.0, 0.7, 1.25)
    out[10] = np.clip(out[10] / (1.0 + 0.08 * (mass_adjust - 1.0) * strength), 45, 110)
    base = out.copy()
    best = out.copy()
    best_obj = np.inf
    for peak_shift in [-8, -4, 0, 4, 8, 12]:
        for peak_plateau_shift in [-4, 0, 4]:
            for speed_mult in [0.88, 0.94, 1.0, 1.06, 1.12]:
                cand = base.copy()
                cand[7:10] = np.clip(cand[7:10] + peak_shift * strength, paste["peak_min"] - 5, paste["max_temp_limit"] + 5)
                cand[9] = np.clip(cand[9] + peak_plateau_shift * strength, paste["peak_min"], paste["max_temp_limit"] + 5)
                cand[7:10] = np.maximum.accumulate(cand[7:10])
                cand[6] = max(cand[6], paste["peak_min"] - 45.0)
                cand[3:6] = np.maximum(cand[3:6], cand[6] - 38.0)
                for i in range(1, 10):
                    cand[i] = max(cand[i], cand[i - 1])
                    cand[i] = min(cand[i], cand[i - 1] + 45.0)
                cand[10] = np.clip(cand[10] * (1.0 + (speed_mult - 1.0) * strength), 45, 110)
                resp = simulate_reflow_response(cand, row, cfg)
                closeness = float(np.mean(np.abs(cand[:10] - recipe[:10])) + abs(cand[10] - recipe[10]) / 5.0)
                smoothness_excess = np.maximum(np.abs(np.diff(cand[:10])) - cfg.smoothness_limit_c, 0.0)
                smoothness_penalty = float(np.mean(smoothness_excess ** 2)) if smoothness_excess.size else 0.0
                obj = resp["risk_score"] + 0.12 * closeness + cfg.smoothness_penalty_weight * smoothness_penalty
                if obj < best_obj:
                    best_obj = obj
                    best = cand
    return best


def evaluate_predictions(pred_df: pd.DataFrame, job_df: pd.DataFrame, cfg: ProcessConfig, method: str) -> tuple[dict, pd.DataFrame]:
    truth = job_df[["JobName"] + RECIPE_COLS + ["defect_label"]].copy()
    m = pred_df.merge(truth, on="JobName", suffixes=("_pred", "_true"))
    risk_threshold = empirical_risk_threshold(job_df, cfg)
    rows = []
    for _, r in m.iterrows():
        recipe_pred = np.array([r[f"{c}_pred"] for c in RECIPE_COLS], dtype=float)
        recipe_true = np.array([r[f"{c}_true"] for c in RECIPE_COLS], dtype=float)
        job_row = job_df.loc[job_df["JobName"] == r["JobName"]].iloc[0]
        resp_pred = simulate_reflow_response(recipe_pred, job_row, cfg)
        resp_true = simulate_reflow_response(recipe_true, job_row, cfg)
        temp_mae = float(np.mean(np.abs(recipe_pred[:10] - recipe_true[:10])))
        speed_mae = float(abs(recipe_pred[10] - recipe_true[10]))
        curve_dev = float(temp_mae + speed_mae / 5.0)
        hard_violation = int(resp_pred["violation"])
        high_risk_warning = int(resp_pred["risk_score"] > risk_threshold)
        rows.append({
            "JobName": r["JobName"],
            "method": method,
            "temp_mae": temp_mae,
            "speed_mae": speed_mae,
            "real_curve_deviation": curve_dev,
            "risk_score": resp_pred["risk_score"],
            "expert_risk_score": resp_true["risk_score"],
            "violation": hard_violation,
            "hard_process_violation": hard_violation,
            "calibrated_high_risk_warning": high_risk_warning,
            "empirical_risk_threshold": risk_threshold,
            "max_delta_t": resp_pred["max_delta_t"],
            "defect_label": r["defect_label"],
        })
    detail = pd.DataFrame(rows)
    if detail.empty:
        return {"method": method, "failed_rate": 1.0}, detail
    summary = {
        "method": method,
        "temp_mae": float(detail["temp_mae"].mean()),
        "speed_mae": float(detail["speed_mae"].mean()),
        "real_curve_deviation": float(detail["real_curve_deviation"].mean()),
        "physical_violation_rate": float(detail["violation"].mean() * 100.0),
        "hard_process_violation_rate": float(detail["hard_process_violation"].mean() * 100.0),
        "calibrated_high_risk_warning_rate": float(detail["calibrated_high_risk_warning"].mean() * 100.0),
        "risk_score_mean": float(detail["risk_score"].mean()),
        "delta_t_mean": float(detail["max_delta_t"].mean()),
        "failed_rate": 0.0,
    }
    return summary, detail


def empirical_risk_threshold(job_df: pd.DataFrame, cfg: ProcessConfig, quantile: float = 0.95) -> float:
    risks = []
    for _, row in job_df.iterrows():
        recipe = row[RECIPE_COLS].to_numpy(dtype=float)
        risks.append(simulate_reflow_response(recipe, row, cfg)["risk_score"])
    return float(np.nanquantile(risks, quantile))

