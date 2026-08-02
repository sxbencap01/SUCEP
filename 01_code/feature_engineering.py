from __future__ import annotations

import numpy as np
import pandas as pd

from process_config import RECIPE_COLS


FEATURE_COLS = [
    "component_count",
    "unique_padID",
    "unique_partNumber",
    "board_length",
    "board_width",
    "board_height",
    "layout_area",
    "component_density",
    "pos_x_mean",
    "pos_x_std",
    "pos_y_mean",
    "pos_y_std",
    "pad_entropy",
    "part_entropy",
]


def feature_frame(job_df: pd.DataFrame) -> pd.DataFrame:
    out = job_df[["JobName"] + FEATURE_COLS].copy()
    out[FEATURE_COLS] = out[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for col in FEATURE_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def standardize_train_test(train_x: pd.DataFrame, test_x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train_x.copy()
    test = test_x.copy()
    mu = train[FEATURE_COLS].mean()
    sigma = train[FEATURE_COLS].std(ddof=0).replace(0, 1.0)
    train[FEATURE_COLS] = (train[FEATURE_COLS] - mu) / sigma
    test[FEATURE_COLS] = (test[FEATURE_COLS] - mu) / sigma
    return train, test


def split_jobs(job_df: pd.DataFrame, seed: int, train_ratio: float = 0.8) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    jobs = job_df["JobName"].to_numpy().copy()
    rng.shuffle(jobs)
    cut = max(1, int(train_ratio * len(jobs)))
    return jobs[:cut].tolist(), jobs[cut:].tolist()


def product_family_holdout(job_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    family_counts = job_df["product_family"].value_counts()
    eligible = family_counts[family_counts >= 5]
    if eligible.empty:
        return split_jobs(job_df, seed=2026)
    holdout_family = eligible.index[-1]
    test_jobs = job_df.loc[job_df["product_family"] == holdout_family, "JobName"].tolist()
    train_jobs = job_df.loc[job_df["product_family"] != holdout_family, "JobName"].tolist()
    return train_jobs, test_jobs


def recipe_matrix(job_df: pd.DataFrame) -> pd.DataFrame:
    return job_df[["JobName"] + RECIPE_COLS].copy()


def recipe_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    temp = np.mean(np.abs(a[:10] - b[:10]))
    speed = abs(a[10] - b[10]) / 5.0
    return float(temp + speed)

