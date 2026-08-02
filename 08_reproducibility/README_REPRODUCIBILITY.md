# SUCEP Reproducibility Notes

This package is a standalone SUCEP package for graph-conditioned constrained-energy learning in SMT reflow process-parameter recommendation.

1. **Full confidential rerun.**
   Use the real production database with:
   `python 01_code/run_pipeline.py --profile sucep --db D:/smt/solderprocess202603/test.db`

2. **Schema-compatible toy rerun.**
   Generate an anonymous SQLite database with:
   `python 01_code/make_toy_db.py --output 01_code/toy_reflow_smt.db`
   Then run:
   `python 01_code/run_pipeline.py --profile sucep --db 01_code/toy_reflow_smt.db --fast`

3. **Derived-result audit.**
   Inspect the CSV files in `02_result_tables`, the figure source CSV files in `05_figure_source_data`, and the QA files in `06_qa_audit`.

The real production database is not bundled because it contains confidential factory information. The toy database is not evidence for the manuscript conclusions; it only verifies that the pipeline, schema, outputs and plotting workflow are executable end to end.

The ten controllable oven zones are modeled as an in-oven preheat-soak-peak profile: zones 0-2 are preheat, zones 3-6 are soak and zones 7-9 are peak. Post-oven cooling is treated as natural cooling and is not optimized as a controllable temperature zone.

The manuscript claims are limited to retrospective decision support, graph-conditioned constrained-energy learning, physics-derived surrogate-risk reduction, descriptor-level perturbation audit, empirical local-equilibrium stability and conformal decision-boundary calibration. The package does not contain thermocouple response curves, metallurgical inspection results, external-factory validation or online A/B trial data, so those claims must not be made.
