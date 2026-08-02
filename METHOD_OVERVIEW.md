# SUCEP Package

This package contains a standalone SUCEP implementation for graph-conditioned constrained-energy learning. The benchmark section compares SUCEP only against conventional process-parameter recommendation baselines implemented in this package.

Core principle:

P_theta(r|G_x) = exp(-E_theta(G_x,r)) / Z_theta(G_x)

The code implements graph-conditioned representation descriptors, structured-input partial-monotonic energy learning, constrained equilibrium solving, graph perturbation audits, decision consistency envelopes and conformal decision-boundary calibration.

The ten oven-zone settings are constrained as an in-oven preheat-soak-peak profile: zones 0-2 are preheat, zones 3-6 are soak and zones 7-9 are peak. Post-oven cooling is treated as natural cooling and is not optimized as a controllable temperature zone.

Run status:

- Python: 3.9.21
- Torch: 2.4.0+cu121
- CUDA available: True
- Device: NVIDIA GeForce RTX 4060 Ti
- Jobs: 374
- Test jobs: 75
- SUCEP mean risk: 30.198
- SUCEP hard process violation rate: 0.000%
