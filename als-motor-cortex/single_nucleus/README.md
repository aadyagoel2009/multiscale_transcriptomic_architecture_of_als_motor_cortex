# Single-nucleus analysis

This folder reproduces Figure 3 and the reported localization and cell-type adjustment analyses. Use the BA4 count matrices and S01/S03 annotations from the Pineda et al. reference and the bulk C1–C7 labels. See the [workflow](../docs/workflow.md#single-nucleus-localization) for input placement and commands.

- [download_ba4.py](download_ba4.py) retrieves the selected BA4 files from Synapse.
- [figure_03_localization.py](../figure_scripts/figure_03_localization.py) audits the input cohort, scores bulk-derived programs in nuclei, and plots their localization.
- [summarize_localization.py](summarize_localization.py) builds donor summaries used by [validate_localization.py](validate_localization.py) for the C4/C7 and shared C1/C3 analyses.
- [deconvolve_cell_types.py](deconvolve_cell_types.py), [audit_cell_type_signatures.py](audit_cell_type_signatures.py), [marker_adjustment.py](marker_adjustment.py), and [pathway_adjustment.py](pathway_adjustment.py) run the composition estimation, marker-panel checks, and adjustment analyses in that order.

Outputs are written under `results_motor_cortex/single_nucleus_program_mapping/` and `results_motor_cortex/cell_type_deconvolution/`.
