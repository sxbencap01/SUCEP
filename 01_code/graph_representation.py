from __future__ import annotations

"""Representation principle for SUCEP.

The representation map Phi_theta(G_x) is implemented through
graph-conditioned descriptors derived from PCB component coordinates,
part relations and thermal-mass proxies. These descriptors are consumed by
the energy function as the geometry generator of the constrained landscape.
"""

from sucep_core import build_component_graph_context, make_training_tensors

__all__ = ["build_component_graph_context", "make_training_tensors"]

