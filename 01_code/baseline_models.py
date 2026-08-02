from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

try:
    import xgboost as xgb
except Exception:  # pragma: no cover
    xgb = None

from process_config import ProcessConfig, RECIPE_COLS
from feature_engineering import FEATURE_COLS, feature_frame, recipe_distance, standardize_train_test
from thermal_physics import project_recipe


def predict_all_methods(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str], cfg: ProcessConfig) -> dict[str, tuple[pd.DataFrame, float]]:
    methods = {
        "ExpertMean": baseline_expert_mean,
        "TemplateNearest": baseline_template_nearest,
        "KNN": baseline_knn,
        "RandomForest": baseline_rf,
        "XGBoost": baseline_xgboost,
        "DistributionNearest": baseline_pure_wasserstein,
        "StructureRF": baseline_graph_rf,
    }
    out = {}
    for name, fn in methods.items():
        start = time.perf_counter()
        pred = fn(job_df, train_jobs, test_jobs, cfg)
        elapsed = time.perf_counter() - start
        out[name] = (pred, elapsed)
    return out


def baseline_expert_mean(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str], cfg: ProcessConfig) -> pd.DataFrame:
    train = job_df[job_df["JobName"].isin(train_jobs)]
    mean_recipe = train[RECIPE_COLS].mean().to_numpy(dtype=float)
    return _rows_from_recipe(test_jobs, mean_recipe)


def baseline_template_nearest(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str], cfg: ProcessConfig) -> pd.DataFrame:
    train = job_df[job_df["JobName"].isin(train_jobs)].copy()
    test = job_df[job_df["JobName"].isin(test_jobs)].copy()
    rows = []
    for _, row in test.iterrows():
        nearest = _nearest_by_features(train, row, include_family_prior=True).iloc[0]
        rows.append(_row(row["JobName"], nearest[RECIPE_COLS].to_numpy(dtype=float)))
    return pd.DataFrame(rows)


def baseline_knn(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str], cfg: ProcessConfig) -> pd.DataFrame:
    return _sklearn_regressor(job_df, train_jobs, test_jobs, KNeighborsRegressor(n_neighbors=5, weights="distance"))


def baseline_rf(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str], cfg: ProcessConfig) -> pd.DataFrame:
    return _sklearn_regressor(job_df, train_jobs, test_jobs, RandomForestRegressor(n_estimators=180, random_state=42, n_jobs=-1, min_samples_leaf=2))


def baseline_xgboost(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str], cfg: ProcessConfig) -> pd.DataFrame:
    if xgb is None:
        return baseline_rf(job_df, train_jobs, test_jobs, cfg)
    train = job_df[job_df["JobName"].isin(train_jobs)]
    if len(train) < 8:
        return baseline_rf(job_df, train_jobs, test_jobs, cfg)
    x_train, x_test = _train_test_features(job_df, train_jobs, test_jobs)
    y_train = train.set_index("JobName").loc[x_train["JobName"], RECIPE_COLS]
    params = dict(n_estimators=220, max_depth=4, learning_rate=0.06, random_state=42, objective="reg:squarederror")
    try:
        model = xgb.XGBRegressor(**params, tree_method="hist", device="cuda")
        model.fit(x_train[FEATURE_COLS], y_train)
        pred = model.predict(x_test[FEATURE_COLS])
    except Exception:
        model = xgb.XGBRegressor(**params, tree_method="hist")
        model.fit(x_train[FEATURE_COLS], y_train)
        pred = model.predict(x_test[FEATURE_COLS])
    return _pred_frame(x_test["JobName"].tolist(), pred)


def baseline_pure_wasserstein(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str], cfg: ProcessConfig) -> pd.DataFrame:
    train = job_df[job_df["JobName"].isin(train_jobs)].copy()
    test = job_df[job_df["JobName"].isin(test_jobs)].copy()
    rows = []
    for _, row in test.iterrows():
        score = (
            (np.log1p(train["component_count"]) - np.log1p(row["component_count"])).abs()
            + 0.2 * (train["pad_entropy"] - row["pad_entropy"]).abs()
            + 0.2 * (train["part_entropy"] - row["part_entropy"]).abs()
        )
        nearest = train.loc[score.idxmin()]
        rows.append(_row(row["JobName"], nearest[RECIPE_COLS].to_numpy(dtype=float)))
    return pd.DataFrame(rows)


def baseline_graph_rf(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str], cfg: ProcessConfig) -> pd.DataFrame:
    graph_cols = ["component_count", "component_density", "pad_entropy", "part_entropy", "layout_area", "unique_padID"]
    train = job_df[job_df["JobName"].isin(train_jobs)].copy()
    test = job_df[job_df["JobName"].isin(test_jobs)].copy()
    if len(train) < 8:
        return baseline_template_nearest(job_df, train_jobs, test_jobs, cfg)
    x_train = train[graph_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    x_test = test[graph_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    model = RandomForestRegressor(n_estimators=160, random_state=7, n_jobs=-1, min_samples_leaf=2)
    model.fit(x_train, train[RECIPE_COLS])
    pred = model.predict(x_test)
    return _pred_frame(test["JobName"].tolist(), pred)


def constrained_case_retrieval_seed(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str], cfg: ProcessConfig) -> pd.DataFrame:
    return case_retrieval_recommend_variant(job_df, train_jobs, test_jobs, cfg, variant="FullCaseRetrieval")


def case_retrieval_recommend_variant(
    job_df: pd.DataFrame,
    train_jobs: list[str],
    test_jobs: list[str],
    cfg: ProcessConfig,
    variant: str = "FullCaseRetrieval",
) -> pd.DataFrame:
    use_yield_weight = variant not in {"NoYieldWeight"}
    use_cluster_prior = variant not in {"NoClusterPrior"}
    use_gamma = variant not in {"RetrievalOnly"}
    use_projection = variant not in {"RetrievalOnly", "NoPhysicsProjection"}
    train = job_df[job_df["JobName"].isin(train_jobs)].copy()
    test = job_df[job_df["JobName"].isin(test_jobs)].copy()
    rows = []
    for _, row in test.iterrows():
        candidates = _nearest_by_features(train, row, include_family_prior=False).head(cfg.max_fgw_candidates).copy()
        candidates = _score_case_candidates(candidates, row, train, use_yield_weight, use_cluster_prior)
        top = candidates.sort_values("case_score").head(max(1, cfg.aggregation_top_k)).copy()
        weights = _softmax_weights(top["case_score"].to_numpy(dtype=float), cfg.retrieval_temperature)
        recipe_matrix = top[RECIPE_COLS].to_numpy(dtype=float)
        recipe = np.average(recipe_matrix, axis=0, weights=weights)
        if use_gamma:
            count_ref = float(np.average(top["component_count"].to_numpy(dtype=float), weights=weights))
            gamma = np.cbrt(max(row["component_count"], 1.0) / max(count_ref, 1.0))
            gamma = float(np.clip(gamma, 0.75, 1.25))
            recipe[10] = recipe[10] / gamma
        if use_projection:
            recipe = project_recipe(recipe, row, cfg)
        rows.append(_row(row["JobName"], recipe))
    return pd.DataFrame(rows)


def case_retrieval_trace(
    job_df: pd.DataFrame,
    train_jobs: list[str],
    test_jobs: list[str],
    cfg: ProcessConfig,
    variant: str = "FullCaseRetrieval",
) -> pd.DataFrame:
    use_yield_weight = variant not in {"NoYieldWeight"}
    use_cluster_prior = variant not in {"NoClusterPrior"}
    train = job_df[job_df["JobName"].isin(train_jobs)].copy()
    test = job_df[job_df["JobName"].isin(test_jobs)].copy()
    rows = []
    for _, row in test.iterrows():
        candidates = _nearest_by_features(train, row, include_family_prior=False).head(cfg.max_fgw_candidates).copy()
        candidates = _score_case_candidates(candidates, row, train, use_yield_weight, use_cluster_prior)
        top = candidates.sort_values("case_score").head(max(1, cfg.aggregation_top_k)).copy()
        weights = _softmax_weights(top["case_score"].to_numpy(dtype=float), cfg.retrieval_temperature)
        for rank, ((_, cand), weight) in enumerate(zip(top.iterrows(), weights), start=1):
            rows.append({
                "JobName": row["JobName"],
                "variant": variant,
                "rank": rank,
                "candidate_job": cand["JobName"],
                "weight": float(weight),
                "feature_distance": float(cand["feature_distance"]),
                "yield_penalty": float(cand["yield_penalty"]),
                "cluster_prior": float(cand["cluster_prior"]),
                "case_score": float(cand["case_score"]),
                "candidate_recipe_cluster": int(cand["recipe_cluster"]),
            })
    return pd.DataFrame(rows)


def _score_case_candidates(
    candidates: pd.DataFrame,
    row: pd.Series,
    train: pd.DataFrame,
    use_yield_weight: bool,
    use_cluster_prior: bool,
) -> pd.DataFrame:
    cluster_freq = train["recipe_cluster"].value_counts(normalize=True)
    out = candidates.copy()
    feature_distance = []
    yield_penalty = []
    cluster_prior = []
    scores = []
    for _, cand in out.iterrows():
        geom = _feature_distance(cand, row)
        y_pen = 1.0 - float(cand.get("yield_rate", 0.8))
        c_prior = float(cluster_freq.get(cand["recipe_cluster"], 0.0))
        score = geom
        if use_yield_weight:
            score += 0.6 * y_pen
        if use_cluster_prior:
            score -= 0.35 * c_prior
        feature_distance.append(geom)
        yield_penalty.append(y_pen)
        cluster_prior.append(c_prior)
        scores.append(score)
    out["feature_distance"] = feature_distance
    out["yield_penalty"] = yield_penalty
    out["cluster_prior"] = cluster_prior
    out["case_score"] = scores
    return out


def _softmax_weights(scores: np.ndarray, temperature: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    scale = max(float(temperature), 1e-6)
    z = -(scores - np.nanmin(scores)) / scale
    z = np.clip(z, -60, 60)
    w = np.exp(z)
    if not np.isfinite(w).all() or w.sum() <= 0:
        return np.ones_like(scores) / max(len(scores), 1)
    return w / w.sum()


def _sklearn_regressor(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str], model) -> pd.DataFrame:
    train = job_df[job_df["JobName"].isin(train_jobs)]
    if len(train) < 6:
        return baseline_template_nearest(job_df, train_jobs, test_jobs, ProcessConfig())
    x_train, x_test = _train_test_features(job_df, train_jobs, test_jobs)
    y_train = train.set_index("JobName").loc[x_train["JobName"], RECIPE_COLS]
    model.fit(x_train[FEATURE_COLS], y_train)
    pred = model.predict(x_test[FEATURE_COLS])
    return _pred_frame(x_test["JobName"].tolist(), pred)


def _train_test_features(job_df: pd.DataFrame, train_jobs: list[str], test_jobs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = feature_frame(job_df)
    train_x = features[features["JobName"].isin(train_jobs)]
    test_x = features[features["JobName"].isin(test_jobs)]
    return standardize_train_test(train_x, test_x)


def _nearest_by_features(train: pd.DataFrame, row: pd.Series, include_family_prior: bool) -> pd.DataFrame:
    scores = train.apply(lambda r: _feature_distance(r, row), axis=1)
    if include_family_prior:
        scores = scores + 0.25 * (train["product_family"] != row["product_family"]).astype(float)
    out = train.copy()
    out["_dist"] = scores
    return out.sort_values("_dist")


def _feature_distance(a: pd.Series, b: pd.Series) -> float:
    terms = [
        abs(np.log1p(a["component_count"]) - np.log1p(b["component_count"])),
        0.5 * abs(np.log1p(a["unique_padID"]) - np.log1p(b["unique_padID"])),
        0.5 * abs(np.log1p(a["unique_partNumber"]) - np.log1p(b["unique_partNumber"])),
        0.3 * abs(np.log1p(a["layout_area"]) - np.log1p(b["layout_area"])),
        0.2 * abs(a["pad_entropy"] - b["pad_entropy"]),
        0.2 * abs(a["part_entropy"] - b["part_entropy"]),
    ]
    return float(np.sum(terms))


def _rows_from_recipe(jobs: list[str], recipe: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame([_row(job, recipe) for job in jobs])


def _row(job: str, recipe: np.ndarray) -> dict:
    return {"JobName": job, **{col: float(recipe[i]) for i, col in enumerate(RECIPE_COLS)}}


def _pred_frame(jobs: list[str], pred: np.ndarray) -> pd.DataFrame:
    arr = np.asarray(pred, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    rows = [_row(job, arr[i]) for i, job in enumerate(jobs)]
    return pd.DataFrame(rows)

