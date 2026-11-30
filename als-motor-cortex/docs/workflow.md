# Analysis workflow

Run commands from the repository root with the environment described in the [README](../README.md). The discovery and follow-up stages consume sizeable matrices and may require a high-memory machine. The workflows comprise individual entry points with intermediate-file dependencies.

## Data access and placement

**Target ALS bulk profiles and metadata.** Request access through the [Target ALS Postmortem Tissue Core collection](https://dataengine.targetals.org/collections/postmortem-tissue-core/overview). Place the exported files directly in `data/Postmortem_Tissue_Core/` or set `ALS_BULK_DATA` to the directory containing the original filenames. The discovery input list is defined in [clustering.py](../clustering.py) as `TISSUE_FILES`. Clinical workflows use the ALS cases with multiple datasets export. The filename in the supplied scripts is `collections.postmortem_tissue_core.als_cases_with_multiple_datasets-export-2026-02-04T23:14:18.273476195Z.csv`. Use the matching snapshot where available. The bulk counts, donor metadata, and sample-level intermediate results are supplied through authorized data access and local execution.

**Single-nucleus reference.** Obtain Pineda et al. processed BA4 matrices and annotations from [Synapse syn51105515](https://www.synapse.org/Synapse:syn51105515). The mapper looks for per-sample `counts_fil.mtx`, `row_metadata.tsv`, and `col_metadata.tsv` files, plus `S01_sample_information.xlsx` and `S03_annotation_mapping.csv`. Place them under `single_nucleus/data/` or set `ALS_NUCLEUS_DATA`. Use the downloader's `--help` to inspect its selection and destination options. It accepts a Synapse access token via `SYNAPSE_AUTH_TOKEN` or a local prompt.

**Pathway and gene references.** The project snapshot of `ReactomePathways.gmt` and the precomputed `ensembl_to_symbol.csv` are included. The mapping can be regenerated with `gencode.v49.primary_assembly.annotation.gtf` from [GENCODE human release 49](https://www.gencodegenes.org/human/release_49.html). The marker interaction workflow requests human interactions through the [STRING API](https://string-db.org/help/api/). The original service version was unavailable, so reproduction of the exact edge set remains to be verified.

## Bulk discovery and donor-held-out projection

```sh
python clustering.py
python figure_scripts/figure_02b_consensus.py
python figure_scripts/figure_02c_pathways.py
python "heldout_validation/heldout_projection.py" \
  --n-splits 20 --n-permutations 20 --seed 17 --test-fraction 0.2
```

Discovery writes `k_metrics.csv`, `consensus_k*.csv`, `labels_k*.csv`, and diagnostic figures in `results_motor_cortex/`. Verify that the input sample count is 600 and keep the k=7 labels paired with the input matrix used to generate them. Integer cluster IDs must agree with the manuscript's C1–C7 assignments before comparing downstream panels. Use `subtype_pathways.py` and `subtype_pathways_per_region.py` for subtype pathway characterization and regional sensitivity.

## Single-nucleus localization

```sh
python "figure_scripts/figure_03_localization.py" --stage audit
python "figure_scripts/figure_03_localization.py" --stage all
python "single_nucleus/summarize_localization.py"
python "single_nucleus/validate_localization.py"
```

Run the audit first to check selection, annotation, and donor resolution against the expected 49 BA4 samples. The mapping stage uses bulk subtype labels and the matched Reactome library. The validation script tests donor-level localization and the contribution of shared C1/C3 genes. For cell-type adjustment, run `deconvolve_cell_types.py`, `audit_cell_type_signatures.py`, `marker_adjustment.py`, and `pathway_adjustment.py` in that order. Run the metadata preparation step below before the technical-covariate-adjusted pathway analysis.

## Published programs and pathway-space geometry

```sh
python network_analysis/summarize_pathways.py
python figure_scripts/figure_04a_pathway_signatures.py
python figure_scripts/figure_04b_gene_signatures.py
python figure_scripts/figure_05a_pca.py
python figure_scripts/figure_05bc_pathway_pca.py
python figure_scripts/figure_05d_pathway_profiles.py
python figure_scripts/figure_05ef_hierarchy.py
```

The archived run record identifies `results_motor_cortex/pathway_module_inputs/all_reactome_pathway_activity_matrix.csv` as the pathway comparison input. Keep its sample identifiers aligned with `labels_k7.csv`. For the gene-level comparison, the archived signature input contained placeholders. The archived `published_subtype_gene_signatures_used.csv` records the built-in proxy signatures used in that run. The gene comparison script reads the archived signature table directly. Run `soft_membership.py` for soft subtype membership. Run `subtype_overlap_analysis/neighborhood_mixing.py` and `subtype_overlap_analysis/pathway_variance_partitioning.py` for the corresponding landscape analyses.

## Network and metadata analyses

- Run the family backbone scripts `run_c1_c3_backbone.py` and `run_c5_c6_c7_backbone.py` in `network_analysis/` after bulk discovery. The matching refinement and bridge scripts calculate family-specific follow-ups.
- Run `network_analysis/run_marker_interaction_analysis.py` for subtype marker selection, STRING interaction analysis, topology, and co-expression integration. The paper-oriented plotting entry points are `figure_scripts/figure_06ab_family_networks.py` and `figure_scripts/figure_06c_marker_networks.py`. The pathway-to-module integration entry point is `network_analysis/run_pathway_module_integration.py`.
- Start metadata analyses with `metadata_analysis/prepare_metadata.py`. Its joined output feeds `metadata_analysis/subtype_associations.py` and both Figure 7 scripts in `figure_scripts/`. Run the pathway-space geometry steps first for the continuous analyses. Use `technical_sensitivity.py`, `donor_sensitivity.py`, and `region_sensitivity.py` for the corresponding sensitivity analyses.
