from __future__ import annotations

"""Central SUCEP interface.

This file exposes the single unified constrained energy principle:

    P_theta(r | G_x) = exp(-E_theta(G_x, r)) / Z_theta(G_x)

The implementation delegates numerical routines to the executable root-level
pipeline while keeping the manuscript-facing interface explicit.
"""

from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from sucep_pipeline import (  # noqa: E402
    SUCEPConfig,
    SUCEPEnergy,
    build_component_graph_context,
    conformal_calibration,
    energy_scores,
    graph_intervention_audit,
    local_feasible_candidates,
    make_training_tensors,
    optimize_recipe,
    physics_descriptor,
    profile_law_metrics,
    recommend_sucep,
    run_pipeline,
    sucep_decision_score,
    train_sucep,
)


__all__ = [
    "SUCEPConfig",
    "SUCEPEnergy",
    "build_component_graph_context",
    "conformal_calibration",
    "energy_scores",
    "graph_intervention_audit",
    "local_feasible_candidates",
    "make_training_tensors",
    "optimize_recipe",
    "physics_descriptor",
    "profile_law_metrics",
    "recommend_sucep",
    "run_pipeline",
    "sucep_decision_score",
    "train_sucep",
]

