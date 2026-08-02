from __future__ import annotations

"""Unified constraint field for SUCEP.

The constraint field combines physics-derived feasibility descriptors,
three-stage in-oven profile laws, monotonic energy ordering, Lipschitz-style
smoothness and structural perturbation audits.
"""

from sucep_core import graph_intervention_audit, local_feasible_candidates, physics_descriptor, profile_law_metrics

__all__ = ["graph_intervention_audit", "local_feasible_candidates", "physics_descriptor", "profile_law_metrics"]

