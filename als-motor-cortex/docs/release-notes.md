# Reproducibility checks

- Parsed the Python sources, checked formatting with Black, and ran Pyflakes across the curated repository.
- Ran the donor-held-out script's built-in synthetic test with five splits and three permutations. It completed and generated summary tables and figures.
- Rebuilt the ordered k=7 consensus heatmap and cluster-level summary from the archived matrix and labels. The labels covered 600 samples in seven clusters. This checks the plotting path using the archived intermediate files.
- Regenerated the Figure 6 network plots from archived intermediate files for the family and marker-network workflows.
- Regenerated Figure 2A and all four Figure 7 panels through their figure scripts using archived study intermediates. The local environment lacked lifelines, so this check did not exercise survival models.
- Loaded the 200 archived Figure 4B signature rows and checked their membership and direction against the original definitions.
- Verified byte-for-byte agreement between the seven packaged figures and the manuscript images.

The runtime checks used a local Python 3.11 environment with existing packages. A fresh installation of the archived direct dependency versions and a full rerun from raw inputs remain unverified. The local R installation lacked GSVA and GSEABase. Figure exports preserve the supplied graphics, including any manual layout steps used to assemble the manuscript images.
