# Subtype landscape

The scripts in this folder use the bulk pathway matrix and k=7 labels. Run them after consensus clustering.

- [Figures 5E–F](../figure_scripts/figure_05ef_hierarchy.py) compare hierarchies based on mean pathway profiles and PCA centroids.
- [neighborhood_mixing.py](neighborhood_mixing.py) quantifies the subtype composition of local neighborhoods in pathway space.
- [pathway_variance_partitioning.py](pathway_variance_partitioning.py) compares how subtype labels and PCA coordinates explain pathway activity.

Outputs are written to stage-specific directories under `results_motor_cortex/`. The [figure guide](../figures/README.md#figure-5--pca-derived-biological-landscape) lists the other Figure 5 panels.
