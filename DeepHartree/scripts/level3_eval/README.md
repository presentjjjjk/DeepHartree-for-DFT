# Density evaluation on level-0 and level-3 grids

Evaluate a QM9 or VQM24 electron-density model on a saved test split. Supported
grid levels are `0` and `3`; density methods are `ad` and `hybrid7`. AD
computes the local-potential Laplacian through second spatial derivatives.
Hybrid7 uses a seven-point central finite-difference stencil.

Checkpoint and fixed Gaussian defaults point to the selected
`painn_<dataset>_l1` project. An HDF5 dataset and matching test split are
required external inputs; neither is bundled. Fixed parameters always come
from the selected project, including for elements shared by both datasets.

Run from the repository root:

```bash
python DeepHartree/scripts/level3_eval/evaluate.py --dataset qm9 --grid-level 3 --method ad --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5 --data-split /path/to/qm9_data_split.json --resume
```

`QM9_DATASET_DIR` and `VQM24_DATASET_DIR` can supply dataset locations.
`--checkpoint`, `--data-split`, and `--fixed-parameter-dir` override model and
split defaults. The evaluator checks that shard names match the dataset.
Use `--device cpu --max-molecules 1` for a small CPU check.

PySCF uses its standard angular-grid pruning by default. Use
`--grid-pruning none` for an unpruned grid; these outputs have an `_unpruned`
suffix. The model inference chunk defaults to 5000 grid points and is reduced
automatically after CUDA out-of-memory errors. `--resume` skips completed
molecules; `--overwrite` replaces the selected combination's outputs.

Outputs under `results/<dataset>_grid<level>_<method>/` include
`per_molecule_metrics.csv`, `summary.csv`, `summary.json`, `run_config.json`,
and error records when failures occur. Metrics include weighted NMAE,
integrated L1 and L2 errors, negative-density statistics, electron-count
errors, and unweighted grid MAE/RMSE. Per-atom integrated errors are molecular
errors divided by atom count, rather than per-atom density labels. Integration
retains signed quadrature weights; absolute values or squares apply to the
integrand, not to the weights.
