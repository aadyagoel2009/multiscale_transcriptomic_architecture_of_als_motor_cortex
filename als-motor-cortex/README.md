# Multiscale Transcriptomic Architecture of the Amyotrophic Lateral Sclerosis Motor Cortex

Aadya Goel, Shaojun Pei, and Gil Alterovitz

Analysis code and figure assets accompanying the manuscript prepared for *Cell Reports*. The study uses Reactome pathway activity to characterize seven molecular subtypes in 600 postmortem ALS motor cortex samples from 348 donors. Follow-up analyses examine donor-held-out recovery, single-nucleus program localization, relationships to published ALS programs, pathway-space structure, co-expression and interaction networks, and clinical and genetic associations.

## Start here

- [Workflow and data access](docs/workflow.md) gives commands, required inputs, and the order of analysis.
- [Figure guide](figures/README.md) maps the seven manuscript figures to analysis scripts and assembled images.
- [Release notes](docs/release-notes.md) describes the reproducibility checks and their scope.

## Environment

Run commands from the repository root. Start with the direct package versions recovered from the original Python environment, which used Python 3.8. The requirements file records direct dependencies. The full environment and the original R/Bioconductor versions were unavailable.

```sh
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
```

R must be available as `Rscript` with Bioconductor packages `GSVA` and `GSEABase`. Use a compatible Bioconductor release whose GSVA exposes `gsvaParam()`.

```r
install.packages("BiocManager")
BiocManager::install(c("GSVA", "GSEABase"))
```

To exercise the donor-held-out workflow on generated data without fetching study inputs:

```sh
python "heldout_validation/heldout_projection.py" \
  --self-test --n-splits 5 --n-permutations 3
```

## Repository layout

- Root Python scripts load counts, preprocess expression, calculate GSVA, and run consensus clustering.
- [heldout_validation/](heldout_validation/README.md) evaluates recovery across donor-held-out splits.
- [single_nucleus/](single_nucleus/README.md) maps bulk programs into the BA4 reference and evaluates adjustment for cellular composition.
- [subtype_overlap_analysis/](subtype_overlap_analysis/README.md) analyzes subtype geometry and transitions in pathway space.
- [network_analysis/](network_analysis/README.md) contains the family co-expression and subtype marker-interaction workflows.
- [metadata_analysis/](metadata_analysis/README.md) contains clinical and genetic association analyses and sensitivity checks.
- [figure_scripts/](figure_scripts/README.md) contains the computational figure entry points. [figures/](figures/README.md) contains the seven assembled manuscript figures.
- `results_motor_cortex/` is created locally by the analysis scripts.

## Citation

Please cite the associated manuscript by Goel, Pei, and Alterovitz and the versioned repository record when available. Author information is in [CITATION.cff](CITATION.cff).
