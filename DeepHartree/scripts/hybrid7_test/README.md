# Hybrid7 finite-difference comparison

Compare seven-point finite-difference densities with AD densities using the
QM9 model on a PySCF level-3 grid. The default samples 100 molecules without
replacement from an external saved QM9 test split, with seed `20260916`.
Fixed Gaussian parameters come from `painn_qm9_l1` and replace checkpoint
fixed buffers.

Run from the repository root:

```bash
python DeepHartree/scripts/hybrid7_test/benchmark.py --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5 --data-split /path/to/qm9_data_split.json
```

The dataset location can also be supplied through `QM9_DATASET_DIR`. If no
HDF5 dataset is available, use `--qm9-archive` for the raw QM9 archive; this
comparison does not require reference density matrices. Neither the dataset,
raw archive, nor saved split is bundled.

The default scan covers `0.01` through `0.10` Bohr in increments of `0.01`
Bohr. AD and hybrid7 use separate inference chunks, with CUDA chunk reduction
on out-of-memory errors. Use `--help` for scan controls and
`--max-molecules 1` for a short check. A recommendation is provisional until
the requested sample is complete.

Outputs under `results/` include selected molecule IDs, per-molecule and
per-step metrics, a step recommendation, input configuration, and errors.
Step ranking uses arithmetic mean weighted NMAE relative to AD. Quadrature
integrals retain their signed weights. `--resume` skips complete molecules
and fills missing step evaluations.
