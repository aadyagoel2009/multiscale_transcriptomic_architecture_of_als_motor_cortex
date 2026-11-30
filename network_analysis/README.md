# Gene networks

These workflows use the bulk counts, k=7 labels, and Reactome annotations. The marker-interaction analysis also queries STRING. Run scripts from the repository root.

1. For each family, run backbone, refinement, and bridge analyses in that order. The filenames identify the [upper C1/C3](run_c1_c3_backbone.py) and [lower C5/C6/C7](run_c5_c6_c7_backbone.py) families. [Figures 6A–B](../figure_scripts/figure_06ab_family_networks.py) use these results.
2. Run [run_marker_interaction_analysis.py](run_marker_interaction_analysis.py) for subtype marker selection, STRING graphs, enrichment, and integration with co-expression results. Then run [Figure 6C](../figure_scripts/figure_06c_marker_networks.py) to draw the C2, C3, and C6 components.
3. Run [summarize_pathways.py](summarize_pathways.py) to make the Reactome pathway matrix and cluster summaries. [run_pathway_module_integration.py](run_pathway_module_integration.py) uses these summaries and the completed network results.

The remaining modules implement common network operations, including correlation, partitioning, hub scoring, enrichment, and plotting. Stage outputs are written under `results_motor_cortex/`.
