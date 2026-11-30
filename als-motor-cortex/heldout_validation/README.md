# Donor-held-out validation

[heldout_projection.py](heldout_projection.py) tests recovery of the seven subtypes and the broader landscape groups in held-out donors. It uses the k=7 labels, motor-cortex counts, and donor identifiers. It writes split metrics, permutation summaries, and confusion plots to `results_motor_cortex/held_out_subtype_projection/`.

Run from the repository root after consensus clustering.

```sh
python heldout_validation/heldout_projection.py --n-splits 20 --n-permutations 20 --seed 17
```

Add `--self-test --n-splits 5 --n-permutations 3` in place of the run options above to exercise the workflow on generated data. See the [workflow](../docs/workflow.md) for data access.
