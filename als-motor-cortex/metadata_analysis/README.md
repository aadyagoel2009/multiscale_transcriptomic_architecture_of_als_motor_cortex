# Clinical and genetic associations

Run [prepare_metadata.py](prepare_metadata.py) first to join the Target ALS metadata to the k=7 subtype assignments. Use the export and placement described in the [workflow](../docs/workflow.md#data-access-and-placement).

- [subtype_associations.py](subtype_associations.py) tests associations at the seven-subtype level.
- [Figures 7A–C](../figure_scripts/figure_07abc_clinical_regions.py) compare disease duration, ALS/FTD family history, and reported mutation genes across landscape regions.
- [Figure 7D](../figure_scripts/figure_07d_family_history.py) analyzes the continuous landscape and plots its upper-to-lower axis by family history. Run the [landscape analyses](../subtype_overlap_analysis/README.md) first.
- [technical_sensitivity.py](technical_sensitivity.py), [donor_sensitivity.py](donor_sensitivity.py), and [region_sensitivity.py](region_sensitivity.py) evaluate technical covariates, donor-level assignments, and the association after excluding C9orf72-positive samples.

Outputs are written to stage-specific directories under `results_motor_cortex/`.
