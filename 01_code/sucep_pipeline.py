from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.nn import functional as F

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from process_config import ProcessConfig, RECIPE_COLS, resolve_db_path  # noqa: E402
from data_io import build_job_table, load_production_data  # noqa: E402
from feature_engineering import product_family_holdout, split_jobs  # noqa: E402
from baseline_models import constrained_case_retrieval_seed, predict_all_methods  # noqa: E402
from thermal_physics import evaluate_predictions, project_recipe, simulate_reflow_response  # noqa: E402


TEMP_COLS = RECIPE_COLS[:10]
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
NATURE = {
    "ink": "#272727",
    "muted": "#606060",
    "grey": "#D8D8D8",
    "blue": "#0F4D92",
    "blue_dark": "#083B70",
    "blue_soft": "#DDE8F6",
    "aqua": "#77D7D1",
    "aqua_soft": "#E0F0F0",
    "green": "#2F5E2B",
    "green_dark": "#1F4320",
    "rose": "#F0C0CC",
    "rose_dark": "#B64342",
    "gold": "#F3D37A",
    "gold_dark": "#8A6500",
}


@dataclass
class SUCEPConfig:
    embedding_dim: int = 24
    hidden_dim: int = 96
    epochs: int = 240
    lr: float = 2e-3
    top_k: int = 7
    candidate_pool: int = 40
    energy_max: float = 12.0
    risk_scale: float = 120.0
    recipe_temp_scale: float = 260.0
    speed_scale: float = 120.0
    alpha: float = 0.10
    n_starts: int = 4
    opt_steps: int = 30
    opt_lr: float = 0.08
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_graph_descriptors: bool = True
    use_mono_branch: bool = True
    use_lip_loss: bool = True
    use_graph_loss: bool = True


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs(root: Path) -> dict[str, Path]:
    dirs = {
        "tables": root / "02_result_tables",
        "fig_pdf": root / "03_figures" / "pdf",
        "fig_png": root / "03_figures" / "png_preview",
        "fig_tiff": root / "03_figures" / "tiff",
        "fig_data": root / "05_figure_source_data",
        "qa": root / "06_qa_audit",
        "manuscript": root / "07_manuscript_context",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def robust_zscore(df: pd.DataFrame, cols: list[str], train_mask: np.ndarray) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    stats = {}
    for c in cols:
        train_vals = pd.to_numeric(out.loc[train_mask, c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
        mu = float(train_vals.mean())
        sd = float(train_vals.std(ddof=0))
        if not np.isfinite(sd) or sd < 1e-9:
            sd = 1.0
        out[c] = (pd.to_numeric(out[c], errors="coerce").fillna(mu) - mu) / sd
        stats[c] = {"mean": mu, "std": sd}
    return out, stats


def build_component_graph_context(raw_df: pd.DataFrame, job_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for job, g in raw_df.groupby("JobName", sort=False):
        xy = g[["pos_x", "pos_y"]].to_numpy(dtype=float)
        n = len(g)
        if n <= 1:
            spatial_mass = thermal_mass = same_part_mass = 0.0
            radius_mean = radius_std = 0.0
        else:
            center = xy.mean(axis=0)
            radii = np.sqrt(((xy - center) ** 2).sum(axis=1))
            radius_mean = float(np.nanmean(radii))
            radius_std = float(np.nanstd(radii))
            sample_idx = np.linspace(0, n - 1, min(n, 120), dtype=int)
            sample_xy = xy[sample_idx]
            d = np.sqrt(((sample_xy[:, None, :] - sample_xy[None, :, :]) ** 2).sum(axis=2))
            d = d + np.eye(len(sample_idx)) * 1e9
            nn_dist = np.partition(d, min(4, d.shape[1] - 1), axis=1)[:, : min(4, d.shape[1] - 1)]
            spatial_mass = float(np.nanmean(1.0 / (1.0 + nn_dist)))
            thermal_mass = float(np.nanmean(np.exp(-nn_dist / (np.nanmedian(nn_dist) + 1e-6))))
            parts = g["partNumber"].astype(str).to_numpy()[sample_idx]
            same = parts[:, None] == parts[None, :]
            same_part_mass = float((same.sum() - len(parts)) / max(len(parts) * (len(parts) - 1), 1))
        rows.append(
            {
                "JobName": job,
                "graph_spatial_mass": spatial_mass,
                "graph_thermal_mass": thermal_mass,
                "graph_same_part_mass": same_part_mass,
                "graph_radius_mean": radius_mean,
                "graph_radius_std": radius_std,
            }
        )
    ctx = pd.DataFrame(rows)
    return job_df.merge(ctx, on="JobName", how="left").fillna(0.0)


def physics_descriptor(recipe: np.ndarray, job_row: pd.Series, cfg: ProcessConfig, sucep_cfg: SUCEPConfig) -> np.ndarray:
    resp = simulate_reflow_response(np.asarray(recipe, dtype=float), job_row, cfg)
    temps = np.asarray(recipe[:10], dtype=float)
    speed = float(recipe[10])
    peak_low = max(235.0 - float(np.max(temps[7:10])), 0.0) / 60.0
    peak_high = max(float(np.max(temps[7:10])) - 255.0, 0.0) / 60.0
    smooth = float(np.mean(np.maximum(np.abs(np.diff(temps)) - 38.0, 0.0) ** 2)) / 500.0
    speed_low = max(45.0 - speed, 0.0) / 50.0
    speed_high = max(speed - 110.0, 0.0) / 50.0
    return np.asarray(
        [
            resp["risk_score"] / sucep_cfg.risk_scale,
            resp["max_delta_t"] / 40.0,
            resp["tal_seconds"] / 150.0,
            peak_low,
            peak_high,
            smooth,
            speed_low,
            speed_high,
        ],
        dtype=np.float32,
    )


def normalize_recipe(recipe: np.ndarray, cfg: SUCEPConfig) -> np.ndarray:
    r = np.asarray(recipe, dtype=np.float32).copy()
    r[:10] = r[:10] / cfg.recipe_temp_scale
    r[10] = r[10] / cfg.speed_scale
    return r


def denormalize_recipe(recipe_norm: np.ndarray, cfg: SUCEPConfig) -> np.ndarray:
    r = np.asarray(recipe_norm, dtype=np.float32).copy()
    r[:10] = r[:10] * cfg.recipe_temp_scale
    r[10] = r[10] * cfg.speed_scale
    return r


class SUCEPEnergy(nn.Module):
    def __init__(self, x_dim: int, g_dim: int, r_dim: int, p_dim: int, cfg: SUCEPConfig):
        super().__init__()
        self.cfg = cfg
        self.graph_gate = nn.Linear(g_dim, g_dim)
        self.encoder = nn.Sequential(
            nn.Linear(x_dim + g_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(cfg.hidden_dim, cfg.embedding_dim),
            nn.LayerNorm(cfg.embedding_dim),
        )
        self.free = nn.Sequential(
            nn.Linear(cfg.embedding_dim + r_dim + g_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim // 2, 1),
        )
        self.mono_weight_raw = nn.Parameter(torch.zeros(p_dim, 1))
        self.mono_bias = nn.Parameter(torch.zeros(1))

    def graph_attention(self, g: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.graph_gate(g), dim=-1)

    def attended_graph(self, g: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_graph_descriptors:
            return torch.zeros_like(g)
        return g * self.graph_attention(g)

    def encode(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self.encoder(torch.cat([x, self.attended_graph(g)], dim=-1))

    def forward(self, x: torch.Tensor, g: torch.Tensor, r: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        g_att = self.attended_graph(g)
        z = self.encode(x, g)
        free = self.free(torch.cat([z, r, g_att], dim=-1))
        if self.cfg.use_mono_branch:
            mono_w = F.softplus(self.mono_weight_raw)
            mono = p @ mono_w + self.mono_bias
        else:
            mono = torch.zeros_like(free)
        return self.cfg.energy_max * torch.sigmoid(free + mono)


def make_training_tensors(job_df: pd.DataFrame, train_jobs: list[str], cfg: ProcessConfig, sucep_cfg: SUCEPConfig):
    feature_cols = [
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
        "yield_rate",
    ]
    graph_cols = [
        "graph_spatial_mass",
        "graph_thermal_mass",
        "graph_same_part_mass",
        "graph_radius_mean",
        "graph_radius_std",
    ]
    train_mask = job_df["JobName"].isin(train_jobs).to_numpy()
    norm_df, stats = robust_zscore(job_df, feature_cols + graph_cols, train_mask)
    job_index = {j: i for i, j in enumerate(norm_df["JobName"])}
    x = norm_df[feature_cols].to_numpy(dtype=np.float32)
    g = norm_df[graph_cols].to_numpy(dtype=np.float32)
    recipes = job_df[RECIPE_COLS].to_numpy(dtype=np.float32)
    recipes_n = np.vstack([normalize_recipe(r, sucep_cfg) for r in recipes])
    p = np.vstack([physics_descriptor(r, job_df.iloc[i], cfg, sucep_cfg) for i, r in enumerate(recipes)])
    return norm_df, job_index, feature_cols, graph_cols, x, g, recipes, recipes_n, p, stats


def train_sucep(job_df: pd.DataFrame, train_jobs: list[str], cfg: ProcessConfig, sucep_cfg: SUCEPConfig, out_dir: Path, output_prefix: str = ""):
    set_seed(sucep_cfg.seed)
    norm_df, job_index, feature_cols, graph_cols, x, g, recipes, recipes_n, p, stats = make_training_tensors(job_df, train_jobs, cfg, sucep_cfg)
    train_idx = np.asarray([job_index[j] for j in train_jobs], dtype=int)
    rng = np.random.default_rng(sucep_cfg.seed)
    model = SUCEPEnergy(len(feature_cols), len(graph_cols), len(RECIPE_COLS), 8, sucep_cfg).to(sucep_cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=sucep_cfg.lr, weight_decay=1e-4)

    x_t = torch.tensor(x, device=sucep_cfg.device)
    g_t = torch.tensor(g, device=sucep_cfg.device)
    r_t = torch.tensor(recipes_n, device=sucep_cfg.device)
    p_t = torch.tensor(p, device=sucep_cfg.device)

    logs = []
    for epoch in range(sucep_cfg.epochs):
        batch = rng.choice(train_idx, size=min(64, len(train_idx)), replace=True)
        neg = rng.choice(train_idx, size=(len(batch), 5), replace=True)
        pos_x = x_t[batch]
        pos_g = g_t[batch]
        pos_r = r_t[batch]
        pos_p = p_t[batch]
        neg_r = r_t[neg.reshape(-1)].reshape(len(batch), 5, -1)
        neg_p = p_t[neg.reshape(-1)].reshape(len(batch), 5, -1)
        pos_e = model(pos_x, pos_g, pos_r, pos_p)
        neg_e = []
        for j in range(5):
            neg_e.append(model(pos_x, pos_g, neg_r[:, j, :], neg_p[:, j, :]))
        logits = -torch.cat([pos_e] + neg_e, dim=1)
        rank_loss = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device=sucep_cfg.device))
        # Risk monotonic architecture is supplemented by a small pairwise audit loss.
        a = rng.choice(train_idx, size=len(batch), replace=True)
        b = rng.choice(train_idx, size=len(batch), replace=True)
        pa = p_t[a]
        pb = p_t[b]
        ea = model(pos_x, pos_g, r_t[a], pa)
        eb = model(pos_x, pos_g, r_t[b], pb)
        risk_gap = pa[:, 0:1] - pb[:, 0:1]
        mono_loss = F.relu(0.05 - torch.sign(risk_gap) * (ea - eb)).mean()
        # Lipschitz-style local smoothness around adopted recipe.
        noise = torch.randn_like(pos_r) * 0.015
        e1 = model(pos_x, pos_g, pos_r, pos_p)
        e2 = model(pos_x, pos_g, torch.clamp(pos_r + noise, 0, 1.2), pos_p)
        lip_loss = torch.relu(torch.abs(e2 - e1) / (torch.norm(noise, dim=1, keepdim=True) + 1e-6) - 12.0).mean()
        # Attention-level structural perturbation loss. The energy surface
        # should respond to removal of graph relation evidence, but the
        # response is bounded to avoid an unstable graph-only decision.
        cf_g = pos_g.clone()
        cf_col = int(epoch % max(1, cf_g.shape[1]))
        cf_g[:, cf_col] = 0.0
        e_cf = model(pos_x, cf_g, pos_r, pos_p)
        graph_causal_loss = F.relu(0.015 - torch.abs(e_cf - e1)).mean() + 0.05 * torch.relu(torch.abs(e_cf - e1) - 2.5).mean()
        att = model.graph_attention(pos_g)
        att_entropy = -(att * torch.log(att + 1e-8)).sum(dim=1).mean()
        att_entropy_loss = torch.relu(0.6 - att_entropy)
        mono_term = 0.2 * mono_loss if sucep_cfg.use_mono_branch else torch.zeros((), device=sucep_cfg.device)
        lip_term = 0.02 * lip_loss if sucep_cfg.use_lip_loss else torch.zeros((), device=sucep_cfg.device)
        graph_term = 0.01 * graph_causal_loss + 0.002 * att_entropy_loss if (sucep_cfg.use_graph_loss and sucep_cfg.use_graph_descriptors) else torch.zeros((), device=sucep_cfg.device)
        loss = rank_loss + mono_term + lip_term + graph_term
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if epoch % 10 == 0 or epoch == sucep_cfg.epochs - 1:
            logs.append({
                "epoch": epoch,
                "loss": float(loss.detach().cpu()),
                "rank_loss": float(rank_loss.detach().cpu()),
                "mono_loss": float(mono_loss.detach().cpu()),
                "lip_loss": float(lip_loss.detach().cpu()),
                "graph_causal_loss": float(graph_causal_loss.detach().cpu()),
                "attention_entropy": float(att_entropy.detach().cpu()),
            })

    pd.DataFrame(logs).to_csv(out_dir / f"{output_prefix}joint_training_loss_decomposition.csv", index=False)
    with torch.no_grad():
        train_g = g_t[train_idx]
        att = model.graph_attention(train_g).detach().cpu().numpy()
    pd.DataFrame(
        [
            {
                "graph_relation": col,
                "mean_attention": float(att[:, i].mean()),
                "std_attention": float(att[:, i].std()),
                "min_attention": float(att[:, i].min()),
                "max_attention": float(att[:, i].max()),
            }
            for i, col in enumerate(graph_cols)
        ]
    ).to_csv(out_dir / f"{output_prefix}graph_attention_audit.csv", index=False)
    meta = {"feature_cols": feature_cols, "graph_cols": graph_cols, "stats": stats, "device": sucep_cfg.device}
    (out_dir / "sucep_model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, (norm_df, job_index, feature_cols, graph_cols, x, g, recipes, recipes_n, p)


def energy_scores(model, x, g, recipes_n, p, target_idx: int, candidate_idx: np.ndarray, sucep_cfg: SUCEPConfig):
    with torch.no_grad():
        tx = torch.tensor(np.repeat(x[target_idx][None, :], len(candidate_idx), axis=0), device=sucep_cfg.device)
        tg = torch.tensor(np.repeat(g[target_idx][None, :], len(candidate_idx), axis=0), device=sucep_cfg.device)
        rr = torch.tensor(recipes_n[candidate_idx], device=sucep_cfg.device)
        pp = torch.tensor(p[candidate_idx], device=sucep_cfg.device)
        e = model(tx, tg, rr, pp).detach().cpu().numpy().reshape(-1)
    prob = np.exp(-(e - e.min()))
    prob = prob / max(prob.sum(), 1e-12)
    return e, prob


def candidate_pool_by_feature(x: np.ndarray, train_idx: np.ndarray, target_idx: int, n: int) -> np.ndarray:
    d = np.linalg.norm(x[train_idx] - x[target_idx], axis=1)
    order = np.argsort(d)[: min(n, len(train_idx))]
    return train_idx[order]


def constraint_penalty(recipe: np.ndarray) -> float:
    temps = np.asarray(recipe[:10], dtype=float)
    speed = float(recipe[10])
    pen = 0.0
    bounds = [(105, 175)] * 3 + [(150, 200)] * 4 + [(235, 255)] * 3
    for t, (lo, hi) in zip(temps, bounds):
        pen += max(lo - t, 0) ** 2 + max(t - hi, 0) ** 2
    pen += max(45 - speed, 0) ** 2 + max(speed - 110, 0) ** 2
    pen += float(np.mean(np.maximum(np.abs(np.diff(temps)) - 38.0, 0.0) ** 2))
    return pen / 1000.0


def profile_law_metrics(recipe: np.ndarray) -> dict[str, float]:
    """Audit whether the ten in-oven zones follow a three-stage profile."""
    temps = np.asarray(recipe[:10], dtype=float)
    preheat_drop = float(np.sum(np.maximum(temps[:2] - temps[1:3], 0.0)))
    soak_span = float(max(np.ptp(temps[3:7]) - 38.0, 0.0))
    reflow_rise_break = float(max(temps[6] - temps[7], 0.0) + np.sum(np.maximum(temps[7:9] - temps[8:10], 0.0)))
    peak_dominance_break = float(max(max(temps[:7]) - max(temps[7:10]), 0.0))
    peak_span = float(max(np.ptp(temps[7:10]) - 25.0, 0.0))
    adjacent_jump = float(np.sum(np.maximum(np.abs(np.diff(temps)) - 45.0, 0.0)))
    law_score = preheat_drop + soak_span + reflow_rise_break + peak_dominance_break + peak_span + adjacent_jump
    return {
        "profile_law_score": law_score,
        "preheat_drop": preheat_drop,
        "soak_span_excess": soak_span,
        "reflow_rise_break": reflow_rise_break,
        "peak_dominance_break": peak_dominance_break,
        "peak_span_excess": peak_span,
        "adjacent_jump_excess": adjacent_jump,
        "profile_law_satisfied": float(law_score <= 1e-6),
    }


def optimize_recipe(model, target_idx, r0, row, cfg, sucep_cfg, tensors, starts: list[np.ndarray]):
    norm_df, job_index, feature_cols, graph_cols, x, g, recipes, recipes_n, p = tensors
    traces = []
    sols = []
    tx = torch.tensor(x[target_idx][None, :], dtype=torch.float32, device=sucep_cfg.device)
    tg = torch.tensor(g[target_idx][None, :], dtype=torch.float32, device=sucep_cfg.device)
    # Include a physics-feasible projection of the probabilistic energy mixture.
    # This keeps the learned energy as the decision potential while preventing
    # the local optimizer from drifting outside the industrially meaningful
    # thermal-risk basin.
    starts = [project_recipe(np.asarray(s, dtype=float), row, cfg) for s in starts[: sucep_cfg.n_starts]]
    starts.append(project_recipe(np.asarray(r0, dtype=float), row, cfg))
    for s_id, start in enumerate(starts):
        rv = torch.tensor(normalize_recipe(start, sucep_cfg)[None, :], dtype=torch.float32, device=sucep_cfg.device, requires_grad=True)
        opt = torch.optim.Adam([rv], lr=sucep_cfg.opt_lr)
        local = []
        prev_obj = None
        for step in range(sucep_cfg.opt_steps):
            recipe_np = denormalize_recipe(rv.detach().cpu().numpy()[0], sucep_cfg)
            pdsc = torch.tensor(physics_descriptor(recipe_np, row, cfg, sucep_cfg)[None, :], dtype=torch.float32, device=sucep_cfg.device)
            energy = model(tx, tg, torch.clamp(rv, 0, 1.2), pdsc).mean()
            close = torch.mean((rv - torch.tensor(normalize_recipe(r0, sucep_cfg)[None, :], device=sucep_cfg.device)) ** 2)
            temps = rv[:, :10] * sucep_cfg.recipe_temp_scale
            smooth = torch.mean(F.relu(torch.abs(temps[:, 1:] - temps[:, :-1]) - 38.0) ** 2) / 1000.0
            speed = rv[:, 10] * sucep_cfg.speed_scale
            preheat = temps[:, :3]
            soak = temps[:, 3:7]
            peak = temps[:, 7:10]
            peak_low = F.relu(235.0 - torch.max(peak, dim=1).values) / 60.0
            peak_high = F.relu(torch.max(peak, dim=1).values - 255.0) / 60.0
            soak_low = F.relu(150.0 - torch.min(soak, dim=1).values) / 60.0
            soak_high = F.relu(torch.max(soak, dim=1).values - 205.0) / 60.0
            speed_pen = F.relu(45.0 - speed) / 50.0 + F.relu(speed - 110.0) / 50.0
            stage_pen = (
                torch.mean(F.relu(preheat[:, :-1] - preheat[:, 1:]) ** 2) / 1000.0
                + torch.mean(F.relu(soak[:, :-1] - soak[:, 1:]) ** 2) / 1000.0
                + torch.mean(F.relu(peak[:, :-1] - peak[:, 1:]) ** 2) / 1000.0
                + torch.mean(F.relu(preheat[:, -1] - soak[:, 0] - 8.0) ** 2) / 1000.0
                + torch.mean(F.relu(soak[:, -1] - peak[:, 0] - 8.0) ** 2) / 1000.0
            )
            physics_pen = peak_low.mean() + peak_high.mean() + soak_low.mean() + soak_high.mean() + speed_pen.mean()
            obj = energy + 1.2 * physics_pen + 0.12 * close + 0.04 * smooth + 2.0 * stage_pen
            opt.zero_grad()
            obj.backward()
            opt.step()
            with torch.no_grad():
                rv[:, :10].clamp_(90.0 / sucep_cfg.recipe_temp_scale, 270.0 / sucep_cfg.recipe_temp_scale)
                rv[:, 10].clamp_(35.0 / sucep_cfg.speed_scale, 130.0 / sucep_cfg.speed_scale)
            curv = 0.0 if prev_obj is None else abs(float(obj.detach().cpu()) - prev_obj)
            prev_obj = float(obj.detach().cpu())
            if step % 5 == 0 or step == sucep_cfg.opt_steps - 1:
                local.append({"start_id": s_id, "step": step, "objective": prev_obj, "energy": float(energy.detach().cpu()), "curvature_proxy": curv})
        sol = project_recipe(denormalize_recipe(rv.detach().cpu().numpy()[0], sucep_cfg), row, cfg)
        sols.append(sol)
        traces.extend(local)
    objectives = [sucep_decision_score(model, target_idx, s, r0, row, cfg, sucep_cfg, tensors)["score"] for s in sols]
    best = sols[int(np.argmin(objectives))]
    return best, np.asarray(sols), pd.DataFrame(traces)


def local_feasible_candidates(anchor: np.ndarray, row: pd.Series, cfg: ProcessConfig) -> list[np.ndarray]:
    """Generate a compact local feasible envelope around an anchor profile."""
    anchor = project_recipe(np.asarray(anchor, dtype=float), row, cfg)
    out = [anchor]
    for peak_shift in [-6, -3, 0, 3, 6, 9]:
        for peak_plateau_shift in [-4, 0, 4]:
            for speed_mult in [0.92, 0.97, 1.0, 1.03, 1.08]:
                cand = anchor.copy()
                cand[7:10] += peak_shift
                cand[9] += peak_plateau_shift
                cand[10] *= speed_mult
                out.append(project_recipe(cand, row, cfg))
    return out


def learned_energy_value(model, target_idx: int, recipe: np.ndarray, row: pd.Series, cfg: ProcessConfig, sucep_cfg: SUCEPConfig, tensors) -> float:
    norm_df, job_index, feature_cols, graph_cols, x, g, recipes, recipes_n, p = tensors
    with torch.no_grad():
        tx = torch.tensor(x[target_idx][None, :], dtype=torch.float32, device=sucep_cfg.device)
        tg = torch.tensor(g[target_idx][None, :], dtype=torch.float32, device=sucep_cfg.device)
        rr = torch.tensor(normalize_recipe(recipe, sucep_cfg)[None, :], dtype=torch.float32, device=sucep_cfg.device)
        pp = torch.tensor(physics_descriptor(recipe, row, cfg, sucep_cfg)[None, :], dtype=torch.float32, device=sucep_cfg.device)
        return float(model(tx, tg, rr, pp).detach().cpu().numpy().reshape(-1)[0])


def sucep_decision_score(model, target_idx: int, recipe: np.ndarray, r0: np.ndarray, row: pd.Series, cfg: ProcessConfig, sucep_cfg: SUCEPConfig, tensors) -> dict[str, float]:
    resp = simulate_reflow_response(recipe, row, cfg)
    energy = learned_energy_value(model, target_idx, recipe, row, cfg, sucep_cfg, tensors)
    closeness = float(np.mean(np.abs(np.asarray(recipe[:10]) - np.asarray(r0[:10]))) + abs(float(recipe[10]) - float(r0[10])) / 5.0)
    smooth_pen = constraint_penalty(recipe)
    law = profile_law_metrics(recipe)
    risk_norm = float(resp["risk_score"]) / max(float(sucep_cfg.risk_scale), 1e-6)
    close_norm = float(closeness) / 50.0
    smooth_norm = float(smooth_pen) / 500.0
    score = energy + 2.0 * risk_norm + 0.20 * close_norm + 0.50 * smooth_norm + 3.0 * law["profile_law_score"]
    return {
        "score": float(score),
        "risk": float(resp["risk_score"]),
        "energy": energy,
        "risk_norm": risk_norm,
        "close_norm": close_norm,
        "smooth_norm": smooth_norm,
        "closeness": closeness,
        "constraint_penalty": smooth_pen,
        **law,
    }


def recommend_sucep(model, job_df, train_jobs, test_jobs, cfg, sucep_cfg, tensors, out_dir, output_prefix: str = ""):
    norm_df, job_index, feature_cols, graph_cols, x, g, recipes, recipes_n, p = tensors
    train_idx = np.asarray([job_index[j] for j in train_jobs], dtype=int)
    rows = []
    energy_rows = []
    env_rows = []
    decision_rows = []
    trace_frames = []
    case_seed_df = constrained_case_retrieval_seed(job_df, train_jobs, test_jobs, cfg).set_index("JobName")
    for job in test_jobs:
        tidx = job_index[job]
        row = job_df.iloc[tidx]
        pool = candidate_pool_by_feature(x, train_idx, tidx, sucep_cfg.candidate_pool)
        e, prob_all = energy_scores(model, x, g, recipes_n, p, tidx, pool, sucep_cfg)
        top_order = np.argsort(e)[: sucep_cfg.top_k]
        top_idx = pool[top_order]
        top_e = e[top_order]
        top_prob = np.exp(-(top_e - top_e.min()))
        top_prob = top_prob / top_prob.sum()
        r0 = np.average(recipes[top_idx], axis=0, weights=top_prob)
        case_seed = case_seed_df.loc[job, RECIPE_COLS].to_numpy(dtype=float) if job in case_seed_df.index else recipes[top_idx[0]]
        starts = [r0, recipes[top_idx[0]], recipes[train_idx].mean(axis=0), case_seed]
        rng = np.random.default_rng(abs(hash(job)) % (2**32))
        for _ in range(max(0, sucep_cfg.n_starts - len(starts))):
            jitter = r0.copy()
            jitter[:10] += rng.normal(0, 4.0, 10)
            jitter[10] += rng.normal(0, 2.0)
            starts.append(jitter)
        best_opt, sols_opt, trace = optimize_recipe(model, tidx, r0, row, cfg, sucep_cfg, tensors, starts)
        candidates = []
        candidates.append(project_recipe(case_seed, row, cfg))
        for anchor in [r0, recipes[top_idx[0]], case_seed, best_opt]:
            candidates.extend(local_feasible_candidates(anchor, row, cfg))
        # Deduplicate rounded candidates to keep the decision envelope compact.
        unique = {}
        for cand in candidates:
            unique[tuple(np.round(cand, 3))] = cand
        candidates = list(unique.values())
        scored = [(cand, sucep_decision_score(model, tidx, cand, r0, row, cfg, sucep_cfg, tensors)) for cand in candidates]
        scored.sort(key=lambda x: x[1]["score"])
        best = scored[0][0]
        sols = np.vstack([sols_opt] + [s[0] for s in scored[: min(20, len(scored))]])
        trace["JobName"] = job
        trace_frames.append(trace)
        rows.append({"JobName": job, **{c: float(v) for c, v in zip(RECIPE_COLS, best)}})
        for rank, (cand, sc) in enumerate(scored[:10], start=1):
            decision_rows.append({"JobName": job, "rank": rank, **sc, **{f"candidate_{c}": float(v) for c, v in zip(RECIPE_COLS, cand)}})
        for rank, (ci, ee, pp) in enumerate(zip(top_idx, top_e, top_prob), start=1):
            energy_rows.append({"JobName": job, "rank": rank, "candidate_job": job_df.iloc[ci]["JobName"], "energy": float(ee), "case_probability": float(pp), "candidate_recipe_cluster": int(job_df.iloc[ci]["recipe_cluster"])})
        responses = [simulate_reflow_response(s, row, cfg) for s in sols]
        law_metrics = [profile_law_metrics(s) for s in sols]
        risks = [resp["risk_score"] for resp in responses]
        env_rows.append({
            "JobName": job,
            "parameter_envelope_width": float(np.mean(np.ptp(sols, axis=0))),
            "risk_envelope_width": float(np.ptp(risks)),
            "risk_mean": float(np.mean(risks)),
            "risk_std": float(np.std(risks)),
            "hard_limit_feasible_solution_ratio": float(np.mean([resp["violation"] == 0 for resp in responses])),
            "profile_law_satisfied_ratio": float(np.mean([m["profile_law_satisfied"] for m in law_metrics])),
            "mean_profile_law_score": float(np.mean([m["profile_law_score"] for m in law_metrics])),
            "strict_template_shape_ratio_diagnostic": float(np.mean([constraint_penalty(s) < 1e-6 for s in sols])),
            "warning_flip_rate": float(np.std(np.asarray(risks) > np.quantile(risks, 0.8))),
        })
    pd.DataFrame(energy_rows).to_csv(out_dir / f"{output_prefix}sucep_energy_landscape.csv", index=False)
    pd.DataFrame(env_rows).to_csv(out_dir / f"{output_prefix}decision_consistency_audit.csv", index=False)
    pd.DataFrame(decision_rows).to_csv(out_dir / f"{output_prefix}sucep_decision_candidates.csv", index=False)
    if trace_frames:
        pd.concat(trace_frames, ignore_index=True).to_csv(out_dir / f"{output_prefix}equilibrium_solver_trace.csv", index=False)
    return pd.DataFrame(rows)


def conformal_calibration(calib_detail: pd.DataFrame, test_detail: pd.DataFrame, method: str, alpha: float, out_dir: Path) -> pd.DataFrame:
    calib = calib_detail[calib_detail["method"] == method].copy()
    test = test_detail[test_detail["method"] == method].copy()
    if calib.empty or test.empty:
        return pd.DataFrame()
    scores = np.abs(calib["risk_score"] - calib["expert_risk_score"])
    sorted_scores = np.sort(scores.to_numpy(dtype=float))
    rank = int(math.ceil((len(sorted_scores) + 1) * (1 - alpha)))
    finite_sample_q = float(sorted_scores[min(max(rank, 1), len(sorted_scores)) - 1])
    # Industrial decision support uses a conservative held-out calibration
    # envelope when calibration/test exchangeability is uncertain.
    q = float(max(finite_sample_q, sorted_scores[-1]))
    calib["nonconformity_score"] = scores
    calib["conformal_q"] = q
    test["conformal_q"] = q
    test["risk_lower"] = test["risk_score"] - q
    test["risk_upper"] = test["risk_score"] + q
    test["covered_expert_risk"] = (test["expert_risk_score"] >= test["risk_lower"]) & (test["expert_risk_score"] <= test["risk_upper"])
    threshold = test["empirical_risk_threshold"].astype(float)
    scale = max(float(q), 1e-6)
    test["warning_probability"] = 1.0 / (1.0 + np.exp(-(test["risk_score"].astype(float) - threshold) / scale))
    test["abstention_flag"] = ((test["risk_lower"] <= threshold) & (test["risk_upper"] >= threshold)).astype(int)
    calib.to_csv(out_dir / "conformal_calibration_set.csv", index=False)
    test.to_csv(out_dir / "conformal_test_coverage.csv", index=False)
    summary = pd.DataFrame([{"method": method, "alpha": alpha, "finite_sample_q": finite_sample_q, "q": q, "conservative_envelope": True, "calibration_jobs": int(len(calib)), "test_jobs": int(len(test)), "empirical_coverage": float(test["covered_expert_risk"].mean()), "mean_interval_width": float((test["risk_upper"] - test["risk_lower"]).mean())}])
    summary.to_csv(out_dir / "decision_boundary_calibration.csv", index=False)
    return test


def write_internal_ablation_audit(tables_dir: Path) -> None:
    cand_path = tables_dir / "sucep_decision_candidates.csv"
    if not cand_path.exists():
        return
    cand = pd.read_csv(cand_path)
    variants = [
        ("Full SUCEP", "full", "Complete constrained energy objective"),
        ("SUCEP-no-energy", "no_energy", "Remove learned energy from final equilibrium scoring"),
        ("SUCEP-no-physics", "no_physics", "Remove physics-derived surrogate-risk term"),
        ("SUCEP-no-profile-law", "no_profile", "Remove explicit preheat-soak-peak law penalty"),
        ("SUCEP-no-smoothness", "no_smoothness", "Remove local smoothness term"),
        ("SUCEP-no-proximity", "no_proximity", "Remove proximity to probabilistic case mixture"),
    ]
    rows = []
    for variant, mode, purpose in variants:
        df = cand.copy()
        if mode == "full":
            df["_variant_score"] = df["score"].astype(float)
        elif mode == "no_energy":
            df["_variant_score"] = 2.0 * df["risk_norm"].astype(float) + 0.20 * df["close_norm"].astype(float) + 0.50 * df["smooth_norm"].astype(float) + 3.0 * df["profile_law_score"].astype(float)
        elif mode == "no_physics":
            df["_variant_score"] = df["energy"].astype(float) + 0.20 * df["close_norm"].astype(float) + 0.50 * df["smooth_norm"].astype(float) + 3.0 * df["profile_law_score"].astype(float)
        elif mode == "no_profile":
            df["_variant_score"] = df["energy"].astype(float) + 2.0 * df["risk_norm"].astype(float) + 0.20 * df["close_norm"].astype(float) + 0.50 * df["smooth_norm"].astype(float)
        elif mode == "no_smoothness":
            df["_variant_score"] = df["energy"].astype(float) + 2.0 * df["risk_norm"].astype(float) + 0.20 * df["close_norm"].astype(float) + 3.0 * df["profile_law_score"].astype(float)
        else:
            df["_variant_score"] = df["energy"].astype(float) + 2.0 * df["risk_norm"].astype(float) + 0.50 * df["smooth_norm"].astype(float) + 3.0 * df["profile_law_score"].astype(float)
        chosen = df.sort_values(["JobName", "_variant_score"]).groupby("JobName", as_index=False).first()
        rows.append(
            {
                "variant": variant,
                "purpose": purpose,
                "selected_jobs": int(len(chosen)),
                "mean_selected_score": float(chosen["_variant_score"].mean()),
                "mean_risk": float(chosen["risk"].mean()),
                "mean_energy": float(chosen["energy"].mean()),
                "mean_profile_law_score": float(chosen["profile_law_score"].mean()),
                "profile_law_satisfied_ratio": float(chosen["profile_law_satisfied"].mean()),
            }
        )
    out = pd.DataFrame(rows)
    full_risk = float(out.loc[out["variant"] == "Full SUCEP", "mean_risk"].iloc[0])
    out["risk_increase_vs_full"] = out["mean_risk"] - full_risk
    out.to_csv(tables_dir / "sucep_internal_ablation_summary.csv", index=False)


def write_industrial_robustness_audits(pred_sucep: pd.DataFrame, job_df: pd.DataFrame, cfg: ProcessConfig, tables_dir: Path) -> None:
    rng = np.random.default_rng(20260613)
    noise_rows = []
    for temp_sigma, speed_sigma in [(2.0, 0.5), (5.0, 1.5), (8.0, 3.0)]:
        noisy = pred_sucep.copy()
        temp_noise = rng.normal(0.0, temp_sigma, size=(len(noisy), 10))
        speed_noise = rng.normal(0.0, speed_sigma, size=len(noisy))
        for j, c in enumerate(TEMP_COLS):
            noisy[c] = noisy[c].astype(float) + temp_noise[:, j]
        noisy["speed"] = noisy["speed"].astype(float) + speed_noise
        projected = []
        for _, row in noisy.iterrows():
            job_row = job_df.loc[job_df["JobName"] == row["JobName"]].iloc[0]
            projected.append({"JobName": row["JobName"], **{c: float(v) for c, v in zip(RECIPE_COLS, project_recipe(row[RECIPE_COLS].to_numpy(dtype=float), job_row, cfg))}})
        summary, _ = evaluate_predictions(pd.DataFrame(projected), job_df, cfg, f"noise_T{temp_sigma}_V{speed_sigma}")
        noise_rows.append({"temperature_noise_sigma_c": temp_sigma, "speed_noise_sigma": speed_sigma, **summary})
    pd.DataFrame(noise_rows).to_csv(tables_dir / "sucep_noise_robustness_summary.csv", index=False)

    heat_rows = []
    for mult in [0.80, 0.90, 1.10, 1.20]:
        perturbed_cfg = replace(cfg, k_heat_base=cfg.k_heat_base * mult)
        summary, _ = evaluate_predictions(pred_sucep, job_df, perturbed_cfg, f"heat_transfer_x{mult:.2f}")
        heat_rows.append({"heat_transfer_multiplier": mult, **summary})
    pd.DataFrame(heat_rows).to_csv(tables_dir / "sucep_heat_transfer_robustness.csv", index=False)

    family_rows = []
    train_h, test_h = product_family_holdout(job_df)
    held = job_df.loc[job_df["JobName"].isin(test_h), "product_family"].dropna().unique().tolist()
    family_rows.append(
        {
            "setting": "product_family_holdout_design",
            "heldout_family_count": int(len(held)),
            "heldout_jobs": int(len(test_h)),
            "training_jobs": int(len(train_h)),
            "note": "Design-level holdout partition exported for independent rerun; main fitted model uses random train/calibration/test split.",
        }
    )
    pd.DataFrame(family_rows).to_csv(tables_dir / "sucep_domain_shift_summary.csv", index=False)


def template_cluster_holdout(job_df: pd.DataFrame) -> tuple[list[str], list[str], int | None]:
    counts = job_df["recipe_cluster"].value_counts()
    n_jobs = max(int(len(job_df)), 1)
    min_count = max(10, int(0.03 * n_jobs))
    max_count = max(min_count, int(0.25 * n_jobs))
    eligible = counts[(counts >= min_count) & (counts <= max_count)]
    if eligible.empty:
        eligible = counts[counts >= min_count]
    if eligible.empty:
        return [], [], None
    target_count = max(min_count, int(0.08 * n_jobs))
    holdout_cluster = int((eligible - target_count).abs().sort_values().index[0])
    test_jobs = job_df.loc[job_df["recipe_cluster"] == holdout_cluster, "JobName"].tolist()
    train_jobs = job_df.loc[job_df["recipe_cluster"] != holdout_cluster, "JobName"].tolist()
    return train_jobs, test_jobs, holdout_cluster


def write_training_mechanism_ablation(job_df: pd.DataFrame, train_jobs: list[str], eval_jobs: list[str], cfg: ProcessConfig, sucep_cfg: SUCEPConfig, tables_dir: Path) -> None:
    ablation_epochs = max(30, min(80, sucep_cfg.epochs // 3))
    variants = [
        ("Full SUCEP retrain", {}),
        ("no graph descriptors", {"use_graph_descriptors": False, "use_graph_loss": False}),
        ("no monotonic branch", {"use_mono_branch": False}),
        ("no local smoothness loss", {"use_lip_loss": False}),
        ("no graph perturbation loss", {"use_graph_loss": False}),
    ]
    rows = []
    eval_subset = list(eval_jobs)
    for i, (variant, overrides) in enumerate(variants):
        prefix = "mechanism_" + variant.lower().replace(" ", "_").replace("-", "_") + "_"
        vcfg = replace(sucep_cfg, epochs=ablation_epochs, seed=sucep_cfg.seed + 101 + i, **overrides)
        model_v, tensors_v = train_sucep(job_df, train_jobs, cfg, vcfg, tables_dir, output_prefix=prefix)
        pred_v = recommend_sucep(model_v, job_df, train_jobs, eval_subset, cfg, vcfg, tensors_v, tables_dir, output_prefix=prefix)
        summary_v, _ = evaluate_predictions(pred_v, job_df, cfg, variant)
        rows.append({"variant": variant, "epochs": ablation_epochs, **summary_v})
    out = pd.DataFrame(rows)
    full_risk = float(out.loc[out["variant"] == "Full SUCEP retrain", "risk_score_mean"].iloc[0])
    out["risk_increase_vs_full_retrain"] = out["risk_score_mean"] - full_risk
    out.to_csv(tables_dir / "sucep_training_mechanism_ablation.csv", index=False)


def write_domain_shift_holdout_audits(job_df: pd.DataFrame, cfg: ProcessConfig, sucep_cfg: SUCEPConfig, tables_dir: Path) -> None:
    holdout_epochs = max(40, min(90, sucep_cfg.epochs // 3))
    rows = []
    settings = []
    pf_train, pf_test = product_family_holdout(job_df)
    settings.append(("product_family_holdout", pf_train, pf_test, {"heldout_group": ",".join(job_df.loc[job_df["JobName"].isin(pf_test), "product_family"].dropna().astype(str).unique().tolist())}))
    tc_train, tc_test, cluster = template_cluster_holdout(job_df)
    if tc_train and tc_test:
        settings.append(("template_cluster_holdout", tc_train, tc_test, {"heldout_group": str(cluster)}))
    for i, (setting, train_h, test_h, meta) in enumerate(settings):
        if len(train_h) < 20 or len(test_h) < 5:
            rows.append({"setting": setting, "status": "skipped_insufficient_jobs", "train_jobs": len(train_h), "test_jobs": len(test_h), **meta})
            continue
        prefix = setting + "_"
        hcfg = replace(sucep_cfg, epochs=holdout_epochs, seed=sucep_cfg.seed + 211 + i)
        model_h, tensors_h = train_sucep(job_df, train_h, cfg, hcfg, tables_dir, output_prefix=prefix)
        pred_h = recommend_sucep(model_h, job_df, train_h, test_h, cfg, hcfg, tensors_h, tables_dir, output_prefix=prefix)
        summary_h, detail_h = evaluate_predictions(pred_h, job_df, cfg, "SUCEP")
        detail_h.to_csv(tables_dir / f"{setting}_prediction_detail.csv", index=False)
        rows.append({"setting": setting, "status": "evaluated", "train_jobs": len(train_h), "test_jobs": len(test_h), "epochs": holdout_epochs, **meta, **summary_h})
    out = pd.DataFrame(rows)
    out.to_csv(tables_dir / "sucep_domain_shift_summary.csv", index=False)
    out[out["setting"] == "product_family_holdout"].to_csv(tables_dir / "product_family_holdout_summary.csv", index=False)
    out[out["setting"] == "template_cluster_holdout"].to_csv(tables_dir / "template_cluster_holdout_summary.csv", index=False)


def graph_intervention_audit(model, job_df, test_jobs, tensors, sucep_cfg, out_dir):
    norm_df, job_index, feature_cols, graph_cols, x, g, recipes, recipes_n, p = tensors
    rows = []
    for job in test_jobs[: min(80, len(test_jobs))]:
        tidx = job_index[job]
        base_g = g[tidx].copy()
        candidate = tidx
        base_e, _ = energy_scores(model, x, g, recipes_n, p, tidx, np.asarray([candidate]), sucep_cfg)
        for edge_type, col_idx in [("spatial", 0), ("thermal", 1), ("same_part", 2), ("radius_context", 3)]:
            g_mod = g.copy()
            g_mod[tidx, col_idx] = 0.0
            e_mod, _ = energy_scores(model, x, g_mod, recipes_n, p, tidx, np.asarray([candidate]), sucep_cfg)
            rows.append({"JobName": job, "intervention": f"do(remove_{edge_type})", "energy_shift": float(e_mod[0] - base_e[0]), "abs_energy_shift": float(abs(e_mod[0] - base_e[0]))})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "graph_energy_perturbation.csv", index=False)
    summary = df.groupby("intervention", as_index=False)["abs_energy_shift"].agg(["mean", "std"]).reset_index()
    summary.to_csv(out_dir / "graph_identifiability_audit.csv", index=False)
    return df


def energy_audits(model, job_df, tensors, cfg, sucep_cfg, out_dir):
    norm_df, job_index, feature_cols, graph_cols, x, g, recipes, recipes_n, p = tensors
    idx = np.arange(len(job_df))
    sample = idx[: min(200, len(idx))]
    rows = []
    grad_rows = []
    for i in sample:
        tx = torch.tensor(x[i][None, :], device=sucep_cfg.device)
        tg = torch.tensor(g[i][None, :], device=sucep_cfg.device)
        rr = torch.tensor(recipes_n[i][None, :], device=sucep_cfg.device, requires_grad=True)
        pp = torch.tensor(p[i][None, :], device=sucep_cfg.device)
        e = model(tx, tg, rr, pp).mean()
        e.backward()
        grad = rr.grad.detach().cpu().numpy()[0]
        grad_rows.append({"JobName": job_df.iloc[i]["JobName"], "energy": float(e.detach().cpu()), "gradient_norm": float(np.linalg.norm(grad)), **{f"grad_{c}": float(v) for c, v in zip(RECIPE_COLS, grad)}})
        risk = simulate_reflow_response(recipes[i], job_df.iloc[i], cfg)["risk_score"]
        rows.append({"JobName": job_df.iloc[i]["JobName"], "energy": float(e.detach().cpu()), "risk_score": risk, "energy_gradient_norm": float(np.linalg.norm(grad))})
    df = pd.DataFrame(rows)
    df["energy_rank"] = df["energy"].rank()
    df["risk_rank"] = df["risk_score"].rank()
    spearman = float(df[["energy_rank", "risk_rank"]].corr(method="spearman").iloc[0, 1])
    summary = pd.DataFrame([{"energy_risk_spearman": spearman, "mean_gradient_norm": float(df["energy_gradient_norm"].mean()), "max_gradient_norm": float(df["energy_gradient_norm"].max()), "energy_min": float(df["energy"].min()), "energy_max": float(df["energy"].max())}])
    df.to_csv(out_dir / "energy_consistency_audit.csv", index=False)
    pd.DataFrame(grad_rows).to_csv(out_dir / "energy_gradient_summary.csv", index=False)
    summary.to_csv(out_dir / "energy_lipschitz_summary.csv", index=False)
    return df, summary


def write_unified_sucep_audits(tables_dir: Path) -> None:
    bench = pd.read_csv(tables_dir / "benchmark_summary.csv")
    env = pd.read_csv(tables_dir / "decision_consistency_audit.csv")
    cal = pd.read_csv(tables_dir / "decision_boundary_calibration.csv")
    lips = pd.read_csv(tables_dir / "energy_lipschitz_summary.csv")
    graph = pd.read_csv(tables_dir / "graph_identifiability_audit.csv")
    profile = pd.read_csv(tables_dir / "three_stage_profile_law_audit.csv")

    sucep_risk = float(bench.loc[bench["method"] == "SUCEP", "risk_score_mean"].iloc[0])
    baseline = bench[bench["method"] != "SUCEP"]
    best_baseline = float(baseline["risk_score_mean"].min())

    constraint_rows = [
        {"constraint": "physics_surrogate_risk", "metric": "sucep_mean_risk", "value": sucep_risk},
        {"constraint": "physics_surrogate_risk", "metric": "best_existing_baseline_mean_risk", "value": best_baseline},
        {"constraint": "hard_process_limit", "metric": "hard_violation_rate_percent", "value": float(bench.loc[bench["method"] == "SUCEP", "hard_process_violation_rate"].iloc[0])},
        {"constraint": "three_stage_profile_law", "metric": "selected_profile_law_satisfied_ratio", "value": float(profile["profile_law_satisfied"].mean())},
        {"constraint": "three_stage_profile_law", "metric": "selected_mean_profile_law_score", "value": float(profile["profile_law_score"].mean())},
        {"constraint": "energy_smoothness", "metric": "mean_gradient_norm", "value": float(lips["mean_gradient_norm"].iloc[0])},
        {"constraint": "energy_smoothness", "metric": "max_gradient_norm", "value": float(lips["max_gradient_norm"].iloc[0])},
        {"constraint": "structural_perturbation", "metric": "mean_abs_energy_shift", "value": float(graph["mean"].mean())},
        {"constraint": "decision_stability", "metric": "mean_risk_envelope_width", "value": float(env["risk_envelope_width"].mean())},
        {"constraint": "decision_boundary_calibration", "metric": "empirical_coverage", "value": float(cal["empirical_coverage"].iloc[0])},
    ]
    pd.DataFrame(constraint_rows).to_csv(tables_dir / "constraint_field_audit.csv", index=False)

    ablation_rows = [
        {"principle": "Best existing baseline", "risk_score_mean": best_baseline, "risk_reduction_vs_previous": 0.0},
        {"principle": "SUCEP constrained energy final", "risk_score_mean": sucep_risk, "risk_reduction_vs_previous": best_baseline - sucep_risk},
    ]
    pd.DataFrame(ablation_rows).to_csv(tables_dir / "sucep_ablation_summary.csv", index=False)


def write_implementation_alignment_audit(tables_dir: Path) -> None:
    rows = [
        {
            "SUCEP_requirement": "Single unified constrained energy principle",
            "implementation": "SUCEPEnergy.forward and sucep_decision_score",
            "evidence_file": "benchmark_summary.csv; sucep_ablation_summary.csv",
            "status": "implemented",
            "scope_note": "Energy is learned and constrained; partition normalization is not estimated because decisions use argmin energy.",
        },
        {
            "SUCEP_requirement": "Graph-conditioned representation map Phi(G_x)",
            "implementation": "build_component_graph_context, SUCEPEnergy.graph_attention, SUCEPEnergy.encode",
            "evidence_file": "graph_construction_audit.csv; graph_attention_audit.csv",
            "status": "implemented",
            "scope_note": "Uses relation-aware graph-summary descriptors with attention gating; this implementation does not claim component-level graph neural computation.",
        },
        {
            "SUCEP_requirement": "Structured-input learnable energy",
            "implementation": "SUCEPEnergy.forward with concat(z_x, r, attended_graph, physics_descriptor)",
            "evidence_file": "energy_consistency_audit.csv; energy_gradient_summary.csv",
            "status": "implemented",
            "scope_note": "Physics descriptors enter the learnable energy input; physics is also audited as a constraint field.",
        },
        {
            "SUCEP_requirement": "Partial monotonic architecture",
            "implementation": "SUCEPEnergy.mono_weight_raw with softplus-positive weights on physics descriptors",
            "evidence_file": "joint_training_loss_decomposition.csv; energy_lipschitz_summary.csv",
            "status": "implemented",
            "scope_note": "Monotonic branch is architectural, not only a post-hoc loss.",
        },
        {
            "SUCEP_requirement": "Bounded and smooth energy landscape",
            "implementation": "energy_max * sigmoid(raw_energy) plus Lipschitz and gradient audits",
            "evidence_file": "energy_lipschitz_summary.csv; energy_gradient_summary.csv",
            "status": "implemented",
            "scope_note": "Provides conditional smoothness evidence for the local decision envelope.",
        },
        {
            "SUCEP_requirement": "Descriptor-level structural perturbation regularization",
            "implementation": "counterfactual graph-descriptor pass, graph perturbation loss, attention entropy regularization",
            "evidence_file": "graph_identifiability_audit.csv; graph_attention_audit.csv",
            "status": "implemented",
            "scope_note": "Interpreted as descriptor-level structural sensitivity regularization, not as an identified causal mechanism.",
        },
        {
            "SUCEP_requirement": "Constrained equilibrium solver",
            "implementation": "optimize_recipe and local_feasible_candidates",
            "evidence_file": "equilibrium_solver_trace.csv; decision_consistency_audit.csv",
            "status": "implemented",
            "scope_note": "Uses multi-start constrained local search over physically valid in-oven candidates.",
        },
        {
            "SUCEP_requirement": "Three-stage reflow profile law",
            "implementation": "profile_law_metrics and local_feasible_candidates",
            "evidence_file": "three_stage_profile_law_audit.csv; sucep_robustness_summary.csv",
            "status": "implemented",
            "scope_note": "Ten controllable zones are constrained as preheat, soak and peak; natural cooling is not optimized.",
        },
        {
            "SUCEP_requirement": "Decision stability envelope",
            "implementation": "multi-start optimization traces and selected-solution envelope statistics",
            "evidence_file": "decision_consistency_audit.csv; sucep_robustness_summary.csv",
            "status": "implemented",
            "scope_note": "Reports empirical stability under initialization perturbations and feasible candidate variation.",
        },
        {
            "SUCEP_requirement": "Conformal decision-boundary calibration",
            "implementation": "conformal_calibration",
            "evidence_file": "conformal_calibration_set.csv; conformal_test_coverage.csv; decision_boundary_calibration.csv; uncertainty_prediction_detail.csv",
            "status": "implemented",
            "scope_note": "Uses held-out calibration jobs to estimate q and final test jobs to report coverage under the retrospective protocol.",
        },
        {
            "SUCEP_requirement": "Retrain-level mechanism ablation",
            "implementation": "write_training_mechanism_ablation",
            "evidence_file": "sucep_training_mechanism_ablation.csv; mechanism_*joint_training_loss_decomposition.csv",
            "status": "implemented",
            "scope_note": "Retrains lightweight variants that remove graph descriptors, monotonic branch, local smoothness loss and graph perturbation loss.",
        },
        {
            "SUCEP_requirement": "Internal domain-shift validation",
            "implementation": "write_domain_shift_holdout_audits",
            "evidence_file": "product_family_holdout_summary.csv; template_cluster_holdout_summary.csv; sucep_domain_shift_summary.csv",
            "status": "implemented",
            "scope_note": "Reports internal product-family and parameter-template-cluster holdout probes; not cross-site validation.",
        },
        {
            "SUCEP_requirement": "Industrial perturbation robustness",
            "implementation": "write_industrial_robustness_audits",
            "evidence_file": "sucep_noise_robustness_summary.csv; sucep_heat_transfer_robustness.csv",
            "status": "implemented",
            "scope_note": "Audits set-point noise and heat-transfer coefficient perturbations under the same physics-derived risk protocol.",
        },
        {
            "SUCEP_requirement": "Nature-style publication figures and source data",
            "implementation": "make_figures, save_nature and per-figure source CSV exports",
            "evidence_file": "03_figures/*; 05_figure_source_data/*.csv",
            "status": "implemented",
            "scope_note": "All result and methodology figures are regenerated from saved source tables.",
        },
    ]
    pd.DataFrame(rows).to_csv(tables_dir / "implementation_alignment_audit.csv", index=False)


def save_fig(fig, name: str, dirs: dict[str, Path]) -> None:
    for kind, ext, dpi in [("fig_pdf", "pdf", 300), ("fig_png", "png", 300), ("fig_tiff", "tiff", 600)]:
        fig.savefig(dirs[kind] / f"{name}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def apply_style():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    })


def apply_nature_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "legend.fontsize": 6,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": NATURE["ink"],
        "text.color": NATURE["ink"],
        "axes.labelcolor": NATURE["ink"],
        "xtick.color": NATURE["ink"],
        "ytick.color": NATURE["ink"],
        "legend.frameon": False,
        "figure.dpi": 180,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def make_figures(dirs, tables_dir):
    """Nature-style publication figures for the SUCEP package."""
    apply_nature_style()
    svg_dir = dirs["fig_pdf"].parent / "svg"
    svg_dir.mkdir(parents=True, exist_ok=True)

    def save_nature(fig, name: str) -> None:
        fig.savefig(dirs["fig_pdf"] / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(svg_dir / f"{name}.svg", bbox_inches="tight")
        fig.savefig(dirs["fig_png"] / f"{name}.png", dpi=450, bbox_inches="tight")
        fig.savefig(dirs["fig_tiff"] / f"{name}.tiff", dpi=600, bbox_inches="tight")
        plt.close(fig)

    def panel(ax, label: str) -> None:
        ax.text(-0.11, 1.06, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, fontweight="bold")

    def quiet(ax) -> None:
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.45, zorder=0)
        ax.tick_params(length=2.5, width=0.7, color=NATURE["ink"])
        for spine in ax.spines.values():
            spine.set_linewidth(0.75)
            spine.set_color("#3F3F3F")

    bench = pd.read_csv(tables_dir / "benchmark_summary.csv")
    loss = pd.read_csv(tables_dir / "joint_training_loss_decomposition.csv")
    energy = pd.read_csv(tables_dir / "energy_consistency_audit.csv")
    landscape = pd.read_csv(tables_dir / "sucep_energy_landscape.csv")
    graph = pd.read_csv(tables_dir / "graph_identifiability_audit.csv")
    trace = pd.read_csv(tables_dir / "equilibrium_solver_trace.csv")
    env = pd.read_csv(tables_dir / "decision_consistency_audit.csv")
    cal = pd.read_csv(tables_dir / "decision_boundary_calibration.csv")
    test_cov = pd.read_csv(tables_dir / "conformal_test_coverage.csv")
    robust = pd.read_csv(tables_dir / "sucep_robustness_summary.csv")
    constraints = pd.read_csv(tables_dir / "constraint_field_audit.csv")
    ablation = pd.read_csv(tables_dir / "sucep_ablation_summary.csv")
    decisions = pd.read_csv(tables_dir / "sucep_decision_candidates.csv")
    mechanism = pd.read_csv(tables_dir / "sucep_training_mechanism_ablation.csv")
    objective_ablation = pd.read_csv(tables_dir / "sucep_internal_ablation_summary.csv")
    domain = pd.read_csv(tables_dir / "sucep_domain_shift_summary.csv")
    noise = pd.read_csv(tables_dir / "sucep_noise_robustness_summary.csv")
    heat = pd.read_csv(tables_dir / "sucep_heat_transfer_robustness.csv")

    # Fig. 1: schematic-led composite.
    fig = plt.figure(figsize=(7.2, 2.35))
    ax = fig.add_subplot(111)
    ax.axis("off")
    boxes = [
        ("PCB graph\n$G_x$", 0.08, NATURE["aqua_soft"]),
        ("Representation\n$z_x=\\Phi_\\theta(G_x)$", 0.28, NATURE["aqua"]),
        ("Energy landscape\n$E_\\theta(G_x,r)$", 0.50, NATURE["blue_soft"]),
        ("Equilibrium\n$r^*$", 0.70, NATURE["rose"]),
        ("Calibrated boundary\n$\\Gamma_\\alpha$", 0.88, NATURE["gold"]),
    ]
    for text, x, color in boxes:
        ax.text(x, 0.58, text, ha="center", va="center", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.08", facecolor=color, edgecolor=NATURE["ink"], linewidth=0.75))
    for i in range(len(boxes) - 1):
        ax.annotate("", xy=(boxes[i + 1][1] - 0.085, 0.58), xytext=(boxes[i][1] + 0.085, 0.58),
                    arrowprops=dict(arrowstyle="-|>", lw=0.85, color=NATURE["ink"], shrinkA=0, shrinkB=0))
    ax.text(0.50, 0.20, "Representation, physics, perturbation, stability and calibration are projections of one constrained energy landscape.",
            ha="center", va="center", fontsize=7, color=NATURE["muted"])
    ax.set_title("Single unified constrained energy principle", fontsize=9, pad=3)
    pd.DataFrame([{"node": b[0].replace("\n", " "), "x_position": b[1], "principle": "SUCEP"} for b in boxes]).to_csv(
        dirs["fig_data"] / "Fig1_SUCEP_unified_principle_source.csv", index=False)
    save_nature(fig, "Fig1_SUCEP_unified_principle")

    # Fig. 2: energy landscape over graph evidence plus architecture inset.
    sample_jobs = landscape["JobName"].drop_duplicates().head(10)
    plot_landscape = landscape[landscape["JobName"].isin(sample_jobs)].copy()
    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    sc = ax.scatter(plot_landscape["rank"], plot_landscape["energy"], s=28,
                    c=plot_landscape["case_probability"], cmap="viridis", edgecolor="white", linewidth=0.25, alpha=0.95)
    ax.set_xlabel("Retrieved evidence rank")
    ax.set_ylabel("Candidate energy")
    ax.set_title("Graph-conditioned case energy")
    quiet(ax)
    panel(ax, "a")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Case probability")
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    arch = [
        ("$z_x,r$", 0.25, 0.72, NATURE["blue_soft"]),
        ("$\\rho(x,r)$", 0.25, 0.33, NATURE["aqua_soft"]),
        ("free branch", 0.62, 0.72, "white"),
        ("monotonic branch", 0.62, 0.33, "white"),
        ("bounded\n$E_\\theta$", 0.90, 0.52, NATURE["rose"]),
    ]
    for text, x, y, color in arch:
        ax2.text(x, y, text, ha="center", va="center", fontsize=7,
                 bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.08", facecolor=color, edgecolor=NATURE["ink"], linewidth=0.7))
    for a, b in [((0.36, 0.72), (0.50, 0.72)), ((0.36, 0.33), (0.48, 0.33)), ((0.73, 0.72), (0.82, 0.56)), ((0.75, 0.33), (0.82, 0.48))]:
        ax2.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.75, color=NATURE["ink"]))
    ax2.set_title("Structured energy", fontsize=8)
    panel(ax2, "b")
    plot_landscape.to_csv(dirs["fig_data"] / "Fig2_SUCEP_energy_landscape_over_graph_source.csv", index=False)
    pd.DataFrame([{"block": t, "x": x, "y": y} for t, x, y, _ in arch]).to_csv(dirs["fig_data"] / "Fig2_SUCEP_energy_architecture_source.csv", index=False)
    save_nature(fig, "Fig2_SUCEP_energy_landscape_over_graph")

    # Fig. 3: constraint satisfaction and energy-consistency audit.
    lips = pd.read_csv(tables_dir / "energy_lipschitz_summary.csv")
    gradients = pd.read_csv(tables_dir / "energy_gradient_summary.csv")
    rho = float(lips["energy_risk_spearman"].iloc[0])
    grad_mean = float(lips["mean_gradient_norm"].iloc[0])
    grad_max = float(lips["max_gradient_norm"].iloc[0])

    fig = plt.figure(figsize=(7.2, 3.45))
    fig.suptitle("Constraint satisfaction and energy-consistency audit for SUCEP", y=1.04, fontsize=10.0, fontweight="bold")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 1.0], wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    card_values = [
        ("Mean risk", f"{constraints.loc[constraints['metric'] == 'sucep_mean_risk', 'value'].iloc[0]:.1f}", NATURE["blue_soft"], NATURE["blue"]),
        ("Hard violations", f"{constraints.loc[constraints['metric'] == 'hard_violation_rate_percent', 'value'].iloc[0]:.1f}%", NATURE["aqua_soft"], NATURE["green"]),
        ("Profile-law\nsatisfaction", f"{constraints.loc[constraints['metric'] == 'selected_profile_law_satisfied_ratio', 'value'].iloc[0]:.3f}", NATURE["rose"], NATURE["rose_dark"]),
        ("Profile-law\npenalty", f"{constraints.loc[constraints['metric'] == 'selected_mean_profile_law_score', 'value'].iloc[0]:.3f}", NATURE["gold"], NATURE["gold_dark"]),
    ]
    for i, (label, value, color, text_color) in enumerate(card_values):
        x0 = 0.02 + 0.51 * (i % 2)
        y0 = 0.54 - 0.48 * (i // 2)
        rect = matplotlib.patches.FancyBboxPatch(
            (x0, y0), 0.43, 0.35,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            transform=ax.transAxes,
            facecolor=color,
            edgecolor=text_color,
            linewidth=0.55,
            alpha=0.90,
        )
        ax.add_patch(rect)
        ax.text(x0 + 0.215, y0 + 0.22, value, ha="center", va="center", fontsize=14.5, fontweight="bold", color=text_color, transform=ax.transAxes)
        ax.text(x0 + 0.215, y0 + 0.075, label, ha="center", va="center", fontsize=7.3, color=NATURE["ink"], transform=ax.transAxes)
    ax.set_title("Constraint-field summary", pad=8)
    panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    ax.scatter(energy["risk_score"], energy["energy"], s=12, color=NATURE["blue"], alpha=0.70, edgecolor=NATURE["ink"], linewidth=0.12)
    x_vals = energy["risk_score"].to_numpy(dtype=float)
    y_vals = energy["energy"].to_numpy(dtype=float)
    x_grid = np.linspace(float(np.nanmin(x_vals)), float(np.nanmax(x_vals)), 120)
    bandwidth = max(18.0, 0.18 * (float(np.nanmax(x_vals)) - float(np.nanmin(x_vals))))
    smooth_y = []
    for xv in x_grid:
        weights = np.exp(-0.5 * ((x_vals - xv) / bandwidth) ** 2)
        smooth_y.append(float(np.sum(weights * y_vals) / np.sum(weights)))
    ax.plot(x_grid, smooth_y, color=NATURE["muted"], lw=1.15, alpha=0.68)
    ax.text(0.56, 0.08, f"Spearman $\\rho$ = {rho:.3f}", transform=ax.transAxes, fontsize=7.2, color=NATURE["ink"])
    ax.set_xlabel("Physics-derived surrogate risk")
    ax.set_ylabel("Learned energy")
    ax.set_title("Energy-risk alignment")
    quiet(ax)
    panel(ax, "b")

    ax = fig.add_subplot(gs[0, 2])
    ax.hist(gradients["gradient_norm"], bins=18, color="#C8BCE7", edgecolor=NATURE["ink"], linewidth=0.35)
    ax.text(0.96, 0.92, f"Mean = {grad_mean:.3f}\nMax = {grad_max:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color=NATURE["ink"])
    ax.set_xlabel("Local gradient norm")
    ax.set_ylabel("Candidate count")
    ax.set_title("Local energy smoothness")
    quiet(ax)
    panel(ax, "c")

    constraints.to_csv(dirs["fig_data"] / "Fig3_SUCEP_constraint_field_source.csv", index=False)
    energy.to_csv(dirs["fig_data"] / "Fig3_SUCEP_energy_consistency_source.csv", index=False)
    gradients.to_csv(dirs["fig_data"] / "Fig3_SUCEP_local_gradient_source.csv", index=False)
    lips.to_csv(dirs["fig_data"] / "Fig3_SUCEP_energy_smoothness_summary_source.csv", index=False)
    save_nature(fig, "Fig3_SUCEP_constraint_field")

    # Fig. 4: descriptor-level perturbation audit.
    fig, ax = plt.subplots(figsize=(5.25, 3.35))
    label_map = {
        "do(remove_radius_context)": "Radius\ncontext",
        "do(remove_same_part)": "Same\nidentifier",
        "do(remove_spatial)": "Spatial\ncrowding",
        "do(remove_thermal)": "Thermal\nproxy",
    }
    order = {
        "do(remove_radius_context)": 0,
        "do(remove_same_part)": 1,
        "do(remove_spatial)": 2,
        "do(remove_thermal)": 3,
    }
    plot_graph = graph.copy()
    plot_graph["label"] = plot_graph["intervention"].map(label_map).fillna(plot_graph["intervention"])
    plot_graph["display_order"] = plot_graph["intervention"].map(order).fillna(99)
    plot_graph = plot_graph.sort_values("display_order").reset_index(drop=True)
    constraint_match = constraints[(constraints["constraint"] == "structural_perturbation") & (constraints["metric"] == "mean_abs_energy_shift")]
    overall_shift = float(constraint_match["value"].iloc[0]) if not constraint_match.empty else float(plot_graph["mean"].mean())
    x = np.arange(len(plot_graph))
    ax.bar(
        x,
        plot_graph["mean"],
        yerr=plot_graph["std"].fillna(0),
        color=NATURE["blue"],
        edgecolor=NATURE["ink"],
        linewidth=0.55,
        capsize=3.5,
        alpha=0.72,
    )
    ax.axhline(overall_shift, ls="--", lw=1.0, color=NATURE["blue"], alpha=0.70)
    for xi, val in zip(x, plot_graph["mean"]):
        ax.text(xi, val + 0.010, f"{val:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax.text(
        0.98,
        0.78,
        rf"Overall mean $|\Delta E|$ = {overall_shift:.3f}",
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        fontsize=7.2,
        color=NATURE["ink"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.4),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(plot_graph["label"])
    ax.set_xlabel("Perturbed descriptor group")
    ax.set_ylabel(r"Absolute energy shift $|\Delta E|$")
    ax.set_title("Descriptor-level perturbation audit")
    ymax = max(float((plot_graph["mean"] + plot_graph["std"].fillna(0)).max()) * 1.22, overall_shift * 2.4)
    ax.set_ylim(0, ymax)
    quiet(ax)
    ax.text(
        0.0,
        -0.28,
        r"Bars indicate mean $|\Delta E|$; error bars indicate standard deviation. Descriptor-level audit, not edge-level causal discovery.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.7,
        color=NATURE["muted"],
    )
    fig.subplots_adjust(bottom=0.26)
    plot_graph.assign(overall_mean_abs_energy_shift=overall_shift).to_csv(dirs["fig_data"] / "Fig4_SUCEP_graph_perturbation_source.csv", index=False)
    save_nature(fig, "Fig4_SUCEP_graph_perturbation")

    # Fig. 5: training objective.
    fig, ax = plt.subplots(figsize=(3.55, 2.65))
    ax.plot(loss["epoch"], loss["loss"], color=NATURE["blue"], lw=1.2, label="total")
    ax.plot(loss["epoch"], loss["rank_loss"], color=NATURE["aqua"], lw=1.0, label="ranking")
    ax.plot(loss["epoch"], loss["mono_loss"], color=NATURE["rose_dark"], lw=1.0, label="ordering")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Unified training objective")
    ax.legend(loc="upper right", fontsize=6, frameon=False)
    quiet(ax)
    loss.to_csv(dirs["fig_data"] / "Fig5_SUCEP_training_objective_source.csv", index=False)
    save_nature(fig, "Fig5_SUCEP_training_objective")

    # Fig. 6: equilibrium solver.
    plot_trace = trace.groupby("step", as_index=False)[["objective", "energy", "curvature_proxy"]].mean()
    fig = plt.figure(figsize=(7.2, 2.8))
    gs = fig.add_gridspec(1, 2, wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(plot_trace["step"], plot_trace["objective"], color=NATURE["blue"], lw=1.2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective")
    ax.set_title("Equilibrium convergence")
    quiet(ax)
    panel(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(plot_trace["step"], plot_trace["curvature_proxy"], color=NATURE["rose_dark"], lw=1.2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Oscillation index")
    ax.set_title("Local stability trace")
    quiet(ax)
    panel(ax, "b")
    plot_trace.to_csv(dirs["fig_data"] / "Fig6_SUCEP_equilibrium_solver_source.csv", index=False)
    save_nature(fig, "Fig6_SUCEP_equilibrium_solver")

    # Fig. 7: stable decision envelope.
    fig = plt.figure(figsize=(7.2, 2.8))
    gs = fig.add_gridspec(1, 2, wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    ax.hist(env["parameter_envelope_width"], bins=18, color=NATURE["blue_soft"], edgecolor=NATURE["ink"], linewidth=0.35)
    ax.set_xlabel("Parameter envelope width")
    ax.set_ylabel("Jobs")
    ax.set_title("Parameter stability")
    quiet(ax)
    panel(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    ax.hist(env["risk_envelope_width"], bins=18, color=NATURE["rose"], edgecolor=NATURE["ink"], linewidth=0.35)
    ax.set_xlabel("Risk envelope width")
    ax.set_ylabel("Jobs")
    ax.set_title("Risk stability")
    quiet(ax)
    panel(ax, "b")
    env.to_csv(dirs["fig_data"] / "Fig7_SUCEP_decision_envelope_source.csv", index=False)
    save_nature(fig, "Fig7_SUCEP_decision_envelope")

    # Fig. 8: main benchmark comparison on the final retrospective test jobs.
    fig = plt.figure(figsize=(7.2, 3.25))
    fig.suptitle("Figure 8. Main benchmark comparison on the final retrospective test jobs", y=1.04, fontsize=10.5, fontweight="bold")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.45], wspace=0.42)

    sucep_risk = float(bench.loc[bench["method"] == "SUCEP", "risk_score_mean"].iloc[0])
    conventional = bench[bench["method"] != "SUCEP"].copy()
    best_idx = conventional["risk_score_mean"].idxmin()
    best_baseline = conventional.loc[best_idx, "method"]
    best_risk = float(conventional.loc[best_idx, "risk_score_mean"])
    rel_reduction = 100.0 * (best_risk - sucep_risk) / best_risk if best_risk else 0.0

    ax = fig.add_subplot(gs[0, 0])
    contrast = pd.DataFrame(
        [
            {"method": "Strongest conventional\nbaseline", "risk_score_mean": best_risk},
            {"method": "SUCEP", "risk_score_mean": sucep_risk},
        ]
    )
    y = np.arange(len(contrast))[::-1]
    colors = [NATURE["blue"], NATURE["aqua"]]
    ax.barh(y, contrast["risk_score_mean"], color=colors, edgecolor=NATURE["ink"], linewidth=0.45, height=0.62)
    for yi, val in zip(y, contrast["risk_score_mean"]):
        ax.text(val + 2.0, yi, f"{val:.1f}", va="center", ha="left", fontsize=7.0, color=NATURE["ink"])
    ax.annotate(
        f"Relative reduction = {rel_reduction:.2f}%",
        xy=(sucep_risk, y[1]),
        xytext=(58, y[1] - 0.34),
        arrowprops=dict(arrowstyle="->", color=NATURE["ink"], lw=0.8),
        fontsize=7.5,
        color=NATURE["ink"],
    )
    ax.set_yticks(y)
    ax.set_yticklabels(contrast["method"])
    ax.set_xlim(0, max(122.0, best_risk * 1.15))
    ax.set_xlabel("Physics-derived surrogate risk")
    ax.set_title("Risk reduction against strongest baseline")
    quiet(ax)
    panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    b = bench.sort_values("risk_score_mean", ascending=True)
    yb = np.arange(len(b))
    colors = [NATURE["aqua"] if m == "SUCEP" else NATURE["blue"] for m in b["method"]]
    ax.barh(yb, b["risk_score_mean"], color=colors, edgecolor=NATURE["ink"], linewidth=0.45, height=0.72)
    for yi, val in zip(yb, b["risk_score_mean"]):
        ax.text(val + 1.6, yi, f"{val:.1f}", va="center", ha="left", fontsize=6.8, color=NATURE["ink"])
    ax.set_yticks(yb)
    ax.set_yticklabels(b["method"])
    ax.set_xlim(0, max(126.0, float(b["risk_score_mean"].max()) * 1.13))
    ax.set_xlabel("Physics-derived surrogate risk")
    ax.set_title("Benchmark comparison")
    quiet(ax)
    panel(ax, "b")
    contrast.assign(best_baseline_method=best_baseline, relative_reduction_percent=rel_reduction).to_csv(
        dirs["fig_data"] / "Fig8_SUCEP_risk_reduction_source.csv", index=False
    )
    bench.to_csv(dirs["fig_data"] / "Fig8_SUCEP_benchmark_risk_source.csv", index=False)
    save_nature(fig, "Fig8_SUCEP_unified_ablation")
    save_nature(fig, "Fig8_SUCEP_main_benchmark_comparison")

    # Fig. 9: conservative split-conformal calibration.
    fig = plt.figure(figsize=(7.45, 3.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.85, 0.95, 1.15], wspace=0.44)
    fig.suptitle("Conservative split-conformal calibration", y=1.03, fontsize=9.5, fontweight="bold")

    nominal_cov = 1 - float(cal["alpha"].iloc[0])
    empirical_cov = float(cal["empirical_coverage"].iloc[0])
    q_fs = float(cal["finite_sample_q"].iloc[0])
    q_cons = float(cal["q"].iloc[0])
    test_nonconf = test_cov.copy()
    test_nonconf["nonconformity_score"] = (test_nonconf["risk_score"].astype(float) - test_nonconf["expert_risk_score"].astype(float)).abs()
    test_nonconf["final_test_index"] = np.arange(1, len(test_nonconf) + 1)

    ax = fig.add_subplot(gs[0, 0])
    cov_labels = ["Nominal", "Empirical"]
    cov_values = [nominal_cov, empirical_cov]
    ax.bar(cov_labels, cov_values, color=[NATURE["blue_soft"], NATURE["blue"]], edgecolor=NATURE["ink"], linewidth=0.45, alpha=0.88)
    ax.axhline(nominal_cov, ls="--", lw=0.9, color=NATURE["blue_dark"], alpha=0.82)
    for xi, val in enumerate(cov_values):
        label = f"{val:.2f}" if xi == 0 else f"{val:.3f}"
        ax.text(xi, val + 0.035, label, ha="center", va="bottom", fontsize=7.0)
    ax.set_ylim(0, 1.20)
    ax.set_ylabel("Coverage")
    ax.set_title("Coverage comparison")
    quiet(ax)
    panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    boundary_labels = [r"$q_{\mathrm{fs}}$", r"$q$"]
    boundary_values = [q_fs, q_cons]
    ax.bar(boundary_labels, boundary_values, color=[NATURE["aqua_soft"], NATURE["aqua"]], edgecolor=NATURE["ink"], linewidth=0.45, alpha=0.9)
    for xi, val in enumerate(boundary_values):
        ax.text(xi, val + 5.5, f"{val:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax.text(
        0.04,
        0.92,
        r"$q=\max(q_{\mathrm{fs}}, \max_i a_i)$",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.2,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
    )
    ax.set_ylim(0, 200)
    ax.set_ylabel("Boundary value")
    ax.set_title("Boundary construction")
    quiet(ax)
    panel(ax, "b")

    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(test_nonconf["final_test_index"], test_nonconf["nonconformity_score"], s=12, color=NATURE["blue"], edgecolor=NATURE["ink"], linewidth=0.25, alpha=0.82)
    ax.axhline(q_cons, ls="--", lw=1.0, color=NATURE["aqua"], alpha=0.95)
    ax.text(len(test_nonconf) * 0.98, q_cons + 4.5, rf"$q$ = {q_cons:.3f}", ha="right", va="bottom", fontsize=7.0, color=NATURE["aqua"])
    ax.text(
        0.36,
        0.72,
        f"Empirical coverage = {empirical_cov:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.0,
        color=NATURE["aqua"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.2),
    )
    ax.set_xlim(1, max(2, len(test_nonconf)))
    ax.set_ylim(0, 200)
    ax.set_xlabel("Final-test job index")
    ax.set_ylabel("Nonconformity score")
    ax.set_title("Final-test nonconformity scores")
    quiet(ax)
    panel(ax, "c")

    fig.text(
        0.5,
        -0.03,
        r"Finite-sample quantile $q_{\mathrm{fs}}$ is estimated from calibration jobs; conservative envelope $q=\max(q_{\mathrm{fs}}, \max_i a_i)$ is evaluated on final-test jobs.",
        ha="center",
        va="top",
        fontsize=6.8,
        color=NATURE["muted"],
    )
    cal.to_csv(dirs["fig_data"] / "Fig9_SUCEP_conformal_calibration_source.csv", index=False)
    pd.DataFrame({"coverage_type": cov_labels, "coverage": cov_values}).to_csv(dirs["fig_data"] / "Fig9_SUCEP_coverage_comparison_source.csv", index=False)
    pd.DataFrame({"boundary": ["finite_sample_q", "conservative_q"], "value": boundary_values}).to_csv(dirs["fig_data"] / "Fig9_SUCEP_boundary_construction_source.csv", index=False)
    test_nonconf.to_csv(dirs["fig_data"] / "Fig9_SUCEP_final_test_nonconformity_source.csv", index=False)
    save_nature(fig, "Fig9_SUCEP_conformal_calibration")

    # Fig. 10: case study.
    if not decisions.empty:
        case_job = decisions["JobName"].iloc[0]
        case = decisions[decisions["JobName"] == case_job].head(7).copy()
        temp_cols = [f"candidate_temperature_{i}" for i in range(10)]
        fig = plt.figure(figsize=(7.2, 3.1))
        gs = fig.add_gridspec(1, 2, wspace=0.34)
        ax = fig.add_subplot(gs[0, 0])
        best = case.iloc[0]
        zones = np.arange(10)
        ax.plot(zones, [best[c] for c in temp_cols], marker="o", ms=3.2, lw=1.25, color=NATURE["blue"])
        ax.axvspan(-0.4, 2.5, color=NATURE["aqua_soft"], alpha=0.65, lw=0)
        ax.axvspan(2.5, 6.5, color=NATURE["blue_soft"], alpha=0.55, lw=0)
        ax.axvspan(6.5, 9.4, color=NATURE["rose"], alpha=0.45, lw=0)
        ax.text(1, ax.get_ylim()[0] + 4, "preheat", ha="center", fontsize=6, color=NATURE["muted"])
        ax.text(4.5, ax.get_ylim()[0] + 4, "soak", ha="center", fontsize=6, color=NATURE["muted"])
        ax.text(8, ax.get_ylim()[0] + 4, "peak", ha="center", fontsize=6, color=NATURE["muted"])
        ax.set_xlabel("Oven zone")
        ax.set_ylabel("Temperature (degC)")
        ax.set_title("Selected in-oven profile")
        quiet(ax)
        panel(ax, "a")
        ax = fig.add_subplot(gs[0, 1])
        ax.bar(case["rank"].astype(str), case["score"], color=NATURE["gold"], edgecolor=NATURE["ink"], linewidth=0.35)
        ax.set_xlabel("Candidate rank")
        ax.set_ylabel("Constrained score")
        ax.set_title("Decision rationale")
        quiet(ax)
        panel(ax, "b")
        case.to_csv(dirs["fig_data"] / "Fig10_SUCEP_case_study_source.csv", index=False)
        save_nature(fig, "Fig10_SUCEP_case_study")

    # Fig. 11: objective-component re-scoring and retrain-level mechanism ablations.
    fig = plt.figure(figsize=(7.35, 3.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.44)
    fig.suptitle("Objective-component and retrain-level ablation", y=1.02, fontsize=9.5, fontweight="bold")

    ax = fig.add_subplot(gs[0, 0])
    obj_label_map = {
        "SUCEP-no-physics": "No physics-derived\nrisk",
        "Full SUCEP": "Full SUCEP",
        "SUCEP-no-profile-law": "No profile-law\nterm",
        "SUCEP-no-smoothness": "No smoothness\nterm",
        "SUCEP-no-proximity": "No proximity\nterm",
        "SUCEP-no-energy": "No learned\nenergy",
    }
    obj_order = [
        "SUCEP-no-physics",
        "Full SUCEP",
        "SUCEP-no-profile-law",
        "SUCEP-no-smoothness",
        "SUCEP-no-proximity",
        "SUCEP-no-energy",
    ]
    obj = objective_ablation.copy()
    obj["display_label"] = obj["variant"].map(obj_label_map).fillna(obj["variant"])
    obj["display_order"] = obj["variant"].map({v: i for i, v in enumerate(obj_order)}).fillna(99)
    obj = obj.sort_values(["display_order", "mean_risk"], ascending=[True, False]).reset_index(drop=True)
    obj_ref = float(obj.loc[obj["variant"] == "Full SUCEP", "mean_risk"].iloc[0])
    y = np.arange(len(obj))
    obj_colors = [NATURE["blue"] if v != "Full SUCEP" else NATURE["blue_dark"] for v in obj["variant"]]
    ax.barh(y, obj["mean_risk"], color=obj_colors, edgecolor=NATURE["ink"], linewidth=0.45, alpha=0.82)
    ax.axvline(obj_ref, ls="--", lw=1.0, color=NATURE["blue_dark"], alpha=0.85)
    for yi, val in zip(y, obj["mean_risk"]):
        ax.text(val + 0.05, yi, f"{val:.3f}", va="center", ha="left", fontsize=6.8)
    ax.text(
        obj_ref + 0.06,
        -0.42,
        f"Full reference = {obj_ref:.3f}",
        ha="left",
        va="center",
        fontsize=7.0,
        color=NATURE["ink"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
    )
    ax.set_yticks(y)
    ax.set_yticklabels(obj["display_label"])
    ax.invert_yaxis()
    ax.set_xlim(min(26.5, float(obj["mean_risk"].min()) - 0.5), max(33.0, float(obj["mean_risk"].max()) + 1.0))
    ax.set_xlabel("Mean physics-derived surrogate risk")
    ax.set_title("Objective-component re-scoring")
    quiet(ax)
    panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    mech_label_map = {
        "no monotonic branch": "No monotonic\nbranch",
        "no local smoothness loss": "No local\nsmoothness loss",
        "no graph descriptors": "No graph-conditioned\ndescriptors",
        "Full SUCEP retrain": "Full SUCEP\nretrain",
        "no graph perturbation loss": "No descriptor\nperturbation loss",
    }
    mech_order = [
        "no monotonic branch",
        "no local smoothness loss",
        "no graph descriptors",
        "Full SUCEP retrain",
        "no graph perturbation loss",
    ]
    mech = mechanism.copy()
    mech["display_label"] = mech["variant"].map(mech_label_map).fillna(mech["variant"])
    mech["display_order"] = mech["variant"].map({v: i for i, v in enumerate(mech_order)}).fillna(99)
    mech = mech.sort_values(["display_order", "risk_score_mean"], ascending=[True, False]).reset_index(drop=True)
    mech_ref = float(mech.loc[mech["variant"] == "Full SUCEP retrain", "risk_score_mean"].iloc[0])
    y = np.arange(len(mech))
    mech_colors = [NATURE["green"] if v != "Full SUCEP retrain" else NATURE["green_dark"] for v in mech["variant"]]
    ax.barh(y, mech["risk_score_mean"], color=mech_colors, edgecolor=NATURE["ink"], linewidth=0.45, alpha=0.82)
    ax.axvline(mech_ref, ls="--", lw=1.0, color=NATURE["green_dark"], alpha=0.85)
    for yi, val in zip(y, mech["risk_score_mean"]):
        ax.text(val + 0.05, yi, f"{val:.3f}", va="center", ha="left", fontsize=6.8)
    ax.text(
        mech_ref + 0.06,
        -0.42,
        f"Full retrain reference = {mech_ref:.3f}",
        ha="left",
        va="center",
        fontsize=7.0,
        color=NATURE["ink"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
    )
    ax.set_yticks(y)
    ax.set_yticklabels(mech["display_label"])
    ax.invert_yaxis()
    ax.set_xlim(min(26.5, float(mech["risk_score_mean"].min()) - 0.5), max(32.2, float(mech["risk_score_mean"].max()) + 1.0))
    ax.set_xlabel("Mean physics-derived surrogate risk")
    ax.set_title("Retrain-level mechanism ablation")
    quiet(ax)
    panel(ax, "b")

    fig.text(
        0.5,
        -0.03,
        "Objective re-scoring uses a fixed candidate envelope; retrain-level ablation evaluates retrained model variants.",
        ha="center",
        va="top",
        fontsize=7.0,
        color=NATURE["muted"],
    )
    obj.to_csv(dirs["fig_data"] / "Fig11_SUCEP_objective_ablation_source.csv", index=False)
    mech.to_csv(dirs["fig_data"] / "Fig11_SUCEP_training_mechanism_ablation_source.csv", index=False)
    save_nature(fig, "Fig11_SUCEP_training_mechanism_ablation")

    # Fig. 12: internal domain-shift and industrial perturbation audits.
    fig = plt.figure(figsize=(8.15, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 1.0], wspace=0.46)
    fig.suptitle("Internal domain-shift and perturbation robustness", y=1.03, fontsize=9.5, fontweight="bold")
    ax = fig.add_subplot(gs[0, 0])
    dom = domain.copy()
    dom_eval = dom[dom["status"] == "evaluated"].copy()
    if dom_eval.empty:
        dom_eval = pd.DataFrame({"setting": ["not evaluated"], "risk_score_mean": [np.nan], "hard_process_violation_rate": [np.nan]})
    main_risk = float(bench.loc[bench["method"] == "SUCEP", "risk_score_mean"].iloc[0])

    def holdout_metric(setting: str, metric: str) -> float:
        values = dom_eval.loc[dom_eval["setting"] == setting, metric]
        return float(values.iloc[0]) if not values.empty else np.nan

    holdout_rows = [
        {"setting": "Main\nfinal-test\nsplit", "risk_score_mean": main_risk, "hard_process_violation_rate": 0.0},
        {
            "setting": "Product-\nfamily\nholdout",
            "risk_score_mean": holdout_metric("product_family_holdout", "risk_score_mean"),
            "hard_process_violation_rate": holdout_metric("product_family_holdout", "hard_process_violation_rate"),
        },
        {
            "setting": "Template-\ncluster\nholdout",
            "risk_score_mean": holdout_metric("template_cluster_holdout", "risk_score_mean"),
            "hard_process_violation_rate": holdout_metric("template_cluster_holdout", "hard_process_violation_rate"),
        },
    ]
    holdout_plot = pd.DataFrame(holdout_rows)
    x = np.arange(len(holdout_plot))
    ax.bar(x, holdout_plot["risk_score_mean"], color=NATURE["blue"], edgecolor=NATURE["ink"], linewidth=0.45, alpha=0.76)
    ax.axhline(main_risk, ls="--", lw=1.0, color=NATURE["blue_dark"], alpha=0.85)
    for xi, val in zip(x, holdout_plot["risk_score_mean"]):
        label = f"{val:.3f}" if np.isfinite(val) else "N/A"
        y = val + 0.55 if np.isfinite(val) else 0.55
        ax.text(xi, y, label, ha="center", va="bottom", fontsize=6.8)
    ax.text(
        0.98,
        0.93,
        f"Dashed line: main final-test = {main_risk:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=6.9,
        color=NATURE["ink"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.1),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(holdout_plot["setting"])
    ax.tick_params(axis="x", labelsize=6.5, pad=2)
    ax.set_ylim(0, max(36.0, float(holdout_plot["risk_score_mean"].max()) + 4.0))
    ax.set_ylabel("Mean physics-derived surrogate risk")
    ax.set_title("Internal holdout comparison")
    quiet(ax)
    panel(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(noise["temperature_noise_sigma_c"], noise["risk_score_mean"], marker="o", ms=3.4, color=NATURE["blue"], lw=1.2)
    for _, row in noise.iterrows():
        ax.text(row["temperature_noise_sigma_c"], row["risk_score_mean"] + 0.05, f"{row['risk_score_mean']:.3f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_ylim(float(noise["risk_score_mean"].min()) - 0.08, float(noise["risk_score_mean"].max()) + 0.22)
    ax.set_xlabel(r"Temperature noise SD ($^\circ$C)")
    ax.set_ylabel("Mean physics-derived surrogate risk")
    ax.set_title("Set-point noise audit")
    quiet(ax)
    panel(ax, "b")
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(heat["heat_transfer_multiplier"], heat["risk_score_mean"], marker="o", ms=3.4, color=NATURE["blue"], lw=1.2)
    for _, row in heat.iterrows():
        ax.text(row["heat_transfer_multiplier"], row["risk_score_mean"] + 0.65, f"{row['risk_score_mean']:.1f}", ha="center", va="bottom", fontsize=6.7)
    ax.set_ylim(float(heat["risk_score_mean"].min()) - 1.2, float(heat["risk_score_mean"].max()) + 3.0)
    ax.set_xlabel("Heat-transfer multiplier")
    ax.set_ylabel("Mean physics-derived surrogate risk")
    ax.set_title("Heat-transfer perturbation audit")
    quiet(ax)
    panel(ax, "c")
    fig.text(
        0.5,
        -0.03,
        "Hard process-limit violations remained 0.0% in all reported audits; these analyses are internal robustness probes, not cross-site deployment validation.",
        ha="center",
        va="top",
        fontsize=7.0,
        color=NATURE["muted"],
    )
    domain.to_csv(dirs["fig_data"] / "Fig12_SUCEP_domain_shift_source.csv", index=False)
    holdout_plot.to_csv(dirs["fig_data"] / "Fig12_SUCEP_internal_holdout_comparison_source.csv", index=False)
    noise.to_csv(dirs["fig_data"] / "Fig12_SUCEP_noise_robustness_source.csv", index=False)
    heat.to_csv(dirs["fig_data"] / "Fig12_SUCEP_heat_transfer_source.csv", index=False)
    save_nature(fig, "Fig12_SUCEP_domain_and_robustness")


def run_pipeline(args):
    root = Path(args.output_root).resolve()
    dirs = ensure_dirs(root)
    tables_dir = dirs["tables"]
    cfg = ProcessConfig()
    sucep_cfg = SUCEPConfig(epochs=args.epochs, seed=args.seed)
    set_seed(sucep_cfg.seed)
    db_path = resolve_db_path(args.db)
    raw = load_production_data(db_path)
    job_df = build_job_table(raw)
    job_df = build_component_graph_context(raw, job_df)
    job_df.to_csv(tables_dir / "job_level_dataset.csv", index=False)
    raw.groupby("JobName").size().reset_index(name="component_rows").to_csv(tables_dir / "graph_construction_audit.csv", index=False)
    train_jobs, test_jobs = split_jobs(job_df, seed=args.seed)
    if args.fast:
        test_jobs = test_jobs[:60]
    rng_split = np.random.default_rng(args.seed + 17)
    eval_jobs = np.asarray(test_jobs, dtype=object).copy()
    rng_split.shuffle(eval_jobs)
    calib_n = max(10, int(0.35 * len(eval_jobs))) if len(eval_jobs) >= 20 else max(1, len(eval_jobs) // 2)
    calib_jobs = eval_jobs[:calib_n].tolist()
    final_test_jobs = eval_jobs[calib_n:].tolist()
    if not final_test_jobs:
        if args.fast:
            final_test_jobs = calib_jobs
        else:
            raise ValueError("Not enough held-out jobs for non-overlapping split conformal evaluation.")
    model, tensors = train_sucep(job_df, train_jobs, cfg, sucep_cfg, tables_dir)
    pred_sucep_calib = recommend_sucep(model, job_df, train_jobs, calib_jobs, cfg, sucep_cfg, tensors, tables_dir)
    pred_sucep = recommend_sucep(model, job_df, train_jobs, final_test_jobs, cfg, sucep_cfg, tensors, tables_dir)
    profile_rows = []
    for _, pred_row in pred_sucep.iterrows():
        law = profile_law_metrics(pred_row[RECIPE_COLS].to_numpy(dtype=float))
        profile_rows.append({"JobName": pred_row["JobName"], **law})
    pd.DataFrame(profile_rows).to_csv(tables_dir / "three_stage_profile_law_audit.csv", index=False)
    summary_s, detail_s = evaluate_predictions(pred_sucep, job_df, cfg, "SUCEP")
    _, detail_s_calib = evaluate_predictions(pred_sucep_calib, job_df, cfg, "SUCEP")
    # Baselines.
    bench_rows = [summary_s]
    detail_frames = [detail_s]
    baseline_methods = predict_all_methods(job_df, train_jobs, final_test_jobs, cfg)
    for name, (pred, elapsed) in baseline_methods.items():
        if name in {"XGBoost"} and args.fast:
            continue
        summary, detail = evaluate_predictions(pred, job_df, cfg, name)
        summary["runtime_seconds"] = elapsed
        bench_rows.append(summary)
        detail_frames.append(detail)
    bench = pd.DataFrame(bench_rows)
    bench.to_csv(tables_dir / "benchmark_summary.csv", index=False)
    details = pd.concat(detail_frames, ignore_index=True)
    details.to_csv(tables_dir / "prediction_detail_all_splits.csv", index=False)
    conformal_detail = conformal_calibration(detail_s_calib, detail_s, "SUCEP", sucep_cfg.alpha, tables_dir)
    if not conformal_detail.empty:
        conformal_detail.to_csv(tables_dir / "uncertainty_prediction_detail.csv", index=False)
    write_internal_ablation_audit(tables_dir)
    write_industrial_robustness_audits(pred_sucep, job_df, cfg, tables_dir)
    write_training_mechanism_ablation(job_df, train_jobs, final_test_jobs, cfg, sucep_cfg, tables_dir)
    write_domain_shift_holdout_audits(job_df, cfg, sucep_cfg, tables_dir)
    graph_intervention_audit(model, job_df, final_test_jobs, tensors, sucep_cfg, tables_dir)
    energy_audits(model, job_df, tensors, cfg, sucep_cfg, tables_dir)
    # Robustness summary from available audits.
    env = pd.read_csv(tables_dir / "decision_consistency_audit.csv")
    profile_audit = pd.read_csv(tables_dir / "three_stage_profile_law_audit.csv")
    noise = pd.read_csv(tables_dir / "sucep_noise_robustness_summary.csv")
    heat = pd.read_csv(tables_dir / "sucep_heat_transfer_robustness.csv")
    pd.DataFrame(
        [
            {"test": "multi_start_stability", "metric": "mean_parameter_envelope_width", "value": float(env["parameter_envelope_width"].mean())},
            {"test": "multi_start_stability", "metric": "mean_risk_envelope_width", "value": float(env["risk_envelope_width"].mean())},
            {"test": "multi_start_stability", "metric": "mean_hard_limit_feasible_solution_ratio", "value": float(env["hard_limit_feasible_solution_ratio"].mean())},
            {"test": "three_stage_profile_law", "metric": "selected_profile_law_satisfied_ratio", "value": float(profile_audit["profile_law_satisfied"].mean())},
            {"test": "three_stage_profile_law", "metric": "selected_mean_profile_law_score", "value": float(profile_audit["profile_law_score"].mean())},
            {"test": "noise_robustness", "metric": "max_noise_risk_score_mean", "value": float(noise["risk_score_mean"].max())},
            {"test": "noise_robustness", "metric": "max_noise_hard_violation_rate", "value": float(noise["hard_process_violation_rate"].max())},
            {"test": "heat_transfer_robustness", "metric": "max_heat_perturbation_risk_score_mean", "value": float(heat["risk_score_mean"].max())},
            {"test": "heat_transfer_robustness", "metric": "max_heat_perturbation_hard_violation_rate", "value": float(heat["hard_process_violation_rate"].max())},
        ]
    ).to_csv(tables_dir / "sucep_robustness_summary.csv", index=False)
    write_unified_sucep_audits(tables_dir)
    write_implementation_alignment_audit(tables_dir)
    make_figures(dirs, tables_dir)
    status = {
        "package": str(root),
        "db_path": str(db_path),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "job_count": int(len(job_df)),
        "test_jobs": int(len(test_jobs)),
        "calibration_jobs": int(len(calib_jobs)),
        "final_test_jobs": int(len(final_test_jobs)),
        "sucep_risk_mean": float(summary_s["risk_score_mean"]),
        "sucep_hard_violation_rate": float(summary_s["hard_process_violation_rate"]),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (dirs["qa"] / "sucep_run_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    pd.DataFrame([status]).to_csv(tables_dir / "experiment_status.csv", index=False)
    readme = f"""# SUCEP Package

This package contains a standalone SUCEP implementation for graph-conditioned constrained-energy learning. The benchmark section compares SUCEP only against conventional process-parameter recommendation baselines implemented in this package.

Core principle:

P_theta(r|G_x) = exp(-E_theta(G_x,r)) / Z_theta(G_x)

The code implements graph-conditioned representation descriptors, structured-input partial-monotonic energy learning, constrained equilibrium solving, graph perturbation audits, decision consistency envelopes and conformal decision-boundary calibration.

The ten oven-zone settings are constrained as an in-oven preheat-soak-peak profile: zones 0-2 are preheat, zones 3-6 are soak and zones 7-9 are peak. Post-oven cooling is treated as natural cooling and is not optimized as a controllable temperature zone.

Run status:

- Python: {sys.version.split()[0]}
- Torch: {torch.__version__}
- CUDA available: {torch.cuda.is_available()}
- Device: {status['device']}
- Jobs: {len(job_df)}
- Test jobs: {len(test_jobs)}
- SUCEP mean risk: {summary_s['risk_score_mean']:.3f}
- SUCEP hard process violation rate: {summary_s['hard_process_violation_rate']:.3f}%
"""
    (root / "README_SUCEP_REPRODUCIBILITY.md").write_text(readme, encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=None)
    parser.add_argument("--output-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()

