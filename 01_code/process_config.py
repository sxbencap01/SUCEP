from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
SUBMISSION_DIR = PACKAGE_DIR.parent
WORKSPACE_DIR = SUBMISSION_DIR.parent


def resolve_db_path(explicit: str | Path | None = None) -> Path:
    """Resolve the production database without assuming it is inside the code folder."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env_path = os.environ.get("SUCEP_DB_PATH")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend([
        WORKSPACE_DIR / "test.db",
        SUBMISSION_DIR / "test.db",
        PACKAGE_DIR / "test.db",
        SUBMISSION_DIR / "01_code" / "toy_reflow_smt.db",
    ])
    for path in candidates:
        path = path.expanduser().resolve()
        if path.exists():
            return path
    return candidates[0].expanduser().resolve() if candidates else (WORKSPACE_DIR / "test.db").resolve()


DB_PATH = resolve_db_path()


@dataclass(frozen=True)
class ProcessConfig:
    paste_type: str = "SAC305"
    zone_length_cm: float = 35.0
    k_heat_base: float = 1.2
    confidence_threshold: float = 30.0
    max_fgw_candidates: int = 25
    aggregation_top_k: int = 7
    retrieval_temperature: float = 0.45
    smoothness_limit_c: float = 38.0
    smoothness_penalty_weight: float = 0.08
    random_seeds: tuple[int, ...] = (42, 1024, 2024, 7, 99)


SOLDER_PASTE_PROFILES = {
    "SAC305": {
        "melting_point": 217.0,
        "peak_min": 235.0,
        "peak_max": 250.0,
        "soak_min": 150.0,
        "soak_max": 200.0,
        "max_temp_limit": 260.0,
        "delta_t_limit": 15.0,
    },
    "Sn42Bi58": {
        "melting_point": 138.0,
        "peak_min": 165.0,
        "peak_max": 185.0,
        "soak_min": 90.0,
        "soak_max": 130.0,
        "max_temp_limit": 200.0,
        "delta_t_limit": 12.0,
    },
}


RECIPE_COLS = [f"temperature_{i}" for i in range(10)] + ["speed"]
TEMP_COLS = [f"temperature_{i}" for i in range(10)]
CORE_OUTPUTS = [
    "data_quality_audit.csv",
    "recipe_cluster_audit.csv",
    "leakage_risk_audit.csv",
    "benchmark_summary.csv",
    "ablation_summary.csv",
    "ablation_detail.csv",
    "case_retrieval_trace.csv",
    "statistical_significance.csv",
    "robustness_summary.csv",
    "claim_readiness_audit.csv",
    "readiness_score.csv",
    "engineering_readiness_score.csv",
    "experiment_status.csv",
]

