# Figure scripts

Run these scripts from the repository root using the environment in the [main README](../README.md). The filenames follow manuscript numbering. For example, `figure_07abc_clinical_regions.py` generates the clinical region analyses for Figure 7A–C. Each script writes to its analysis directory under `results_motor_cortex/`.

- **Figure 2** · [PAC curve](figure_02a_pac.py), [ordered consensus matrix](figure_02b_consensus.py), and [subtype pathway heatmap](figure_02c_pathways.py).
- **Figure 3** · [Single-nucleus program localization](figure_03_localization.py).
- **Figure 4** · [Pathway signatures](figure_04a_pathway_signatures.py) and [gene signatures](figure_04b_gene_signatures.py).
- **Figure 5** · [Subtype PCA](figure_05a_pca.py), [pathway overlays and directions](figure_05bc_pathway_pca.py), [pathway profiles](figure_05d_pathway_profiles.py), and [subtype hierarchies](figure_05ef_hierarchy.py).
- **Figure 6** · [Family co-expression networks](figure_06ab_family_networks.py) and [subtype marker networks](figure_06c_marker_networks.py).
- **Figure 7** · [Clinical and genetic features by region](figure_07abc_clinical_regions.py) and [landscape position by family history](figure_07d_family_history.py).

The [workflow](../docs/workflow.md) gives the upstream data requirements. The [assembled figures](../figures/README.md) include the study schematic and manually assembled panels.
