from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from process_config import DB_PATH, RECIPE_COLS, TEMP_COLS, resolve_db_path


def load_production_data(db_path: Path = DB_PATH) -> pd.DataFrame:
    db_path = resolve_db_path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    query = (
        "SELECT aoi_all.JobName, length, width, height, partNumber, padID, pos_x, pos_y, "
        "temperature_0, temperature_1, temperature_2, temperature_3, temperature_4, "
        "temperature_5, temperature_6, temperature_7, temperature_8, temperature_9, "
        "speed, JudgeRes "
        'FROM "aoi_all" '
        "JOIN HLH_NEW on aoi_all.no_id == HLH_NEW.ID "
        "JOIN drawing on aoi_all.JobName == drawing.JobName"
    )
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql(query, conn)

    text_cols = ["JobName", "partNumber", "padID"]
    for col in text_cols:
        df[col] = df[col].astype(str).fillna("")
    numeric_cols = ["length", "width", "height", "pos_x", "pos_y"] + RECIPE_COLS
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df["JudgeRes"].dtype == object:
        df["JudgeRes"] = df["JudgeRes"].map({"G": 1, "T": 0}).fillna(pd.to_numeric(df["JudgeRes"], errors="coerce"))
    else:
        df["JudgeRes"] = pd.to_numeric(df["JudgeRes"], errors="coerce")
    return df


def build_job_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for job, g in df.groupby("JobName", sort=False):
        x_min, x_max = g["pos_x"].min(), g["pos_x"].max()
        y_min, y_max = g["pos_y"].min(), g["pos_y"].max()
        area = max((x_max - x_min) * (y_max - y_min), 1e-6)
        pad_counts = g["padID"].value_counts()
        part_counts = g["partNumber"].value_counts()
        recipe = g[RECIPE_COLS].mean(numeric_only=True)
        row = {
            "JobName": job,
            "product_family": _product_family(job),
            "component_count": int(len(g)),
            "unique_padID": int(g["padID"].nunique()),
            "unique_partNumber": int(g["partNumber"].nunique()),
            "board_length": float(g["length"].mean()),
            "board_width": float(g["width"].mean()),
            "board_height": float(g["height"].mean()),
            "layout_area": float(area),
            "component_density": float(len(g) / area),
            "pos_x_mean": float(g["pos_x"].mean()),
            "pos_x_std": float(g["pos_x"].std(ddof=0)),
            "pos_y_mean": float(g["pos_y"].mean()),
            "pos_y_std": float(g["pos_y"].std(ddof=0)),
            "pad_entropy": _entropy(pad_counts.values),
            "part_entropy": _entropy(part_counts.values),
            "yield_rate": float(g["JudgeRes"].mean()),
            "defect_label": int(1 - round(float(g["JudgeRes"].mean()))) if not g["JudgeRes"].isna().all() else np.nan,
        }
        for col in RECIPE_COLS:
            row[col] = float(recipe[col])
        rows.append(row)
    job_df = pd.DataFrame(rows)
    job_df["recipe_key"] = job_df[RECIPE_COLS].round(3).astype(str).agg("|".join, axis=1)
    codes, uniques = pd.factorize(job_df["recipe_key"], sort=True)
    job_df["recipe_cluster"] = codes
    return job_df


def data_quality_audit(raw_df: pd.DataFrame, job_df: pd.DataFrame) -> pd.DataFrame:
    judge_counts = raw_df["JudgeRes"].value_counts(dropna=False).to_dict()
    missing = raw_df.isna().mean().sort_values(ascending=False)
    rows = [
        {"metric": "raw_records", "value": len(raw_df), "note": "Joined production rows"},
        {"metric": "jobs", "value": raw_df["JobName"].nunique(), "note": "Unique boards/jobs"},
        {"metric": "partNumber_unique", "value": raw_df["partNumber"].nunique(), "note": "Full partNumber retained"},
        {"metric": "padID_unique", "value": raw_df["padID"].nunique(), "note": "Full padID retained"},
        {"metric": "real_recipe_curves", "value": job_df["recipe_key"].nunique(), "note": "Distinct real production temperature/speed curves"},
        {"metric": "good_rows", "value": judge_counts.get(1.0, 0), "note": "JudgeRes mapped G=1"},
        {"metric": "defect_rows", "value": judge_counts.get(0.0, 0), "note": "JudgeRes mapped T=0"},
    ]
    for col, rate in missing.head(12).items():
        rows.append({"metric": f"missing_rate::{col}", "value": float(rate), "note": "Column missing fraction"})
    return pd.DataFrame(rows)


def recipe_cluster_audit(job_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = job_df.groupby("recipe_cluster")
    for cluster, g in grouped:
        row = {
            "recipe_cluster": int(cluster),
            "board_count": int(len(g)),
            "coverage_rate": float(len(g) / len(job_df)),
            "mean_yield_rate": float(g["yield_rate"].mean()),
            "median_component_count": float(g["component_count"].median()),
        }
        for col in RECIPE_COLS:
            row[col] = float(g[col].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("board_count", ascending=False)


def leakage_risk_audit(job_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    jobs = job_df["JobName"].to_numpy().copy()
    rng.shuffle(jobs)
    cut = int(0.8 * len(jobs))
    train = set(jobs[:cut])
    job_df = job_df.copy()
    job_df["split"] = np.where(job_df["JobName"].isin(train), "train", "test")
    rows = []
    for dim in ["product_family", "recipe_cluster"]:
        pivot = pd.crosstab(job_df[dim], job_df["split"])
        for key, r in pivot.iterrows():
            rows.append({
                "dimension": dim,
                "group": str(key),
                "train_count": int(r.get("train", 0)),
                "test_count": int(r.get("test", 0)),
                "appears_in_both": bool(r.get("train", 0) > 0 and r.get("test", 0) > 0),
            })
    return pd.DataFrame(rows)


def _entropy(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.sum() <= 0:
        return 0.0
    p = values / values.sum()
    return float(-(p * np.log(p + 1e-12)).sum())


def _product_family(job: str) -> str:
    parts = str(job).split("-")
    return parts[0] if parts else str(job)[:10]

