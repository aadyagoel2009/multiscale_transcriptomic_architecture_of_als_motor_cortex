# Manuscript figures

The seven assembled figures are the image files embedded in the supplied manuscript. The commands and links below identify the scripts for the computational panels.

## Figure 1 · Study overview

[Assembled figure](manuscript/figure-01.png). The manuscript schematic shows the study design. The related analysis commands are in the [workflow](../docs/workflow.md). No schematic-generation script was located.

## Figure 2 · Subtype identification

[Assembled figure](manuscript/figure-02.png)

- **A.** PAC across candidate values of k. [PAC plot](../figure_scripts/figure_02a_pac.py) · [Consensus clustering](../clustering.py)
- **B.** Ordered k=7 consensus heatmap. [Consensus heatmap script](../figure_scripts/figure_02b_consensus.py)
- **C.** Subtype pathway-activity heatmap. [Pathway heatmap script](../figure_scripts/figure_02c_pathways.py)

## Figure 3 · Single-nucleus localization

[Assembled figure](manuscript/figure-03.jpeg). [Single-nucleus program mapping](../figure_scripts/figure_03_localization.py)

## Figure 4 · Comparison with published ALS programs

[Assembled figure](manuscript/figure-04.png)

- **A.** Reactome pathway-space comparison. [Pathway signature scoring](../figure_scripts/figure_04a_pathway_signatures.py)
- **B.** Gene-space signature scores by subtype. [Gene signature scoring](../figure_scripts/figure_04b_gene_signatures.py) · [Archived signatures used](../published_subtype_gene_signatures_used.csv)

## Figure 5 · PCA-derived biological landscape

[Assembled figure](manuscript/figure-05.png)

- **A–D.** Subtype PCA, pathway overlays, pathway vectors and subtype pathway distributions. [Subtype PCA](../figure_scripts/figure_05a_pca.py) · [Pathway overlays and vectors](../figure_scripts/figure_05bc_pathway_pca.py) · [Representative pathways](../figure_scripts/figure_05d_pathway_profiles.py)
- **E–F.** Hierarchies of mean pathway profiles and PCA centroids. [Hierarchy script](../figure_scripts/figure_05ef_hierarchy.py)
- **G.** BioRender schematic of the higher-order subtype architecture, preserved in the assembled figure.

## Figure 6 · Family co-expression and subtype marker interactions

[Assembled figure](manuscript/figure-06.png)

- **A–B.** Family-level backbone summaries. [Upper family backbone](../network_analysis/run_c1_c3_backbone.py) · [Lower family backbone](../network_analysis/run_c5_c6_c7_backbone.py) · [Family plotting](../figure_scripts/figure_06ab_family_networks.py)
- **C.** Marker-interaction components for selected subtypes. [Marker workflow](../network_analysis/run_marker_interaction_analysis.py) · [Marker plots](../figure_scripts/figure_06c_marker_networks.py)

## Figure 7 · Clinical and genetic context

[Assembled figure](manuscript/figure-07.png)

- **A–C.** Disease duration, ALS/FTD family history and mutation enrichment by landscape region. [Landscape region analysis](../figure_scripts/figure_07abc_clinical_regions.py)
- **D.** Upper-to-lower axis score by family-history status. [Continuous landscape analysis](../figure_scripts/figure_07d_family_history.py)
