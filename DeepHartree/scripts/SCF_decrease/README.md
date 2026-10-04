# QM9 SCF iteration decrease

Datasets, test splits, and model density-matrix outputs are external inputs.
Generate the density matrices with the property evaluator before running
`evaluate.py`; use `--data-split` to specify a matching test split.

This directory measures how much a saved DeepHartree `hybrid` density matrix
reduces density-fitted GPU4PySCF SCF iterations on the saved QM9 test split.
No model inference is performed here. For each molecule, the corresponding
matrix in
`scripts/dm_construction_and_property_calculation/results/qm9/hybrid/<basis>/density_matrices.h5`
is supplied directly as `dm0`.

The calculation supports `def2-svp`, `def2-tzvp`, and `def2-qzvp`. Every basis
uses its own hybrid density-matrix file and the same PBE, density-fitting, grid,
convergence tolerance, maximum-cycle, and auxiliary-basis settings as its
reference calculation.

Reference SCF cycles are read from:

- `def2-svp`: the original QM9 dataset `summary.jsonl`;
- `def2-tzvp` and `def2-qzvp`: `pyscf_dataset/cross_basis_eval` properties.

The relative iteration count is

```text
RIC = hybrid-initialized SCF iterations / reference SCF iterations.
```

Thus `RIC < 1` means that the hybrid density matrix reduces SCF iterations.
References repaired with Newton/SOSCF are recorded but excluded from ordinary
RIC aggregation because their iteration count is not directly comparable to a
standard SCF run.

Run one evaluation per basis from the repository root:

```bash
python DeepHartree/scripts/SCF_decrease/evaluate.py --basis def2-svp --resume
python DeepHartree/scripts/SCF_decrease/evaluate.py --basis def2-tzvp --resume
python DeepHartree/scripts/SCF_decrease/evaluate.py --basis def2-qzvp --resume
```

Set `QM9_DATASET_DIR` or pass `--dataset-dir` when the original QM9 HDF5
dataset is elsewhere. Use `--hybrid-results-root` and `--cross-basis-root` to
override their default repository locations. `--max-molecules 10 --overwrite`
is useful for a smoke test.

Each basis writes an isolated directory under `results/qm9/<basis>/`:

- `scf_iterations.csv`: per-molecule iterations, convergence, RIC, energy,
  elapsed time, and density-matrix validation;
- `summary.json`: completion and aggregate RIC statistics;
- `run_config.json`: exact inputs and SCF settings used for the run.

If a long QZVP run reports `cudaErrorMemoryAllocation`, check the assigned
GPU's free memory with `nvidia-smi`, then restart the job with `--resume`.
Resume retains converged rows and retries failed rows; it does not require
`--overwrite`. The script releases the SCF object and collects garbage before
clearing the GPU memory pools after each molecule. If a clean run still fails
on the same molecule, use a GPU with more free VRAM. Keep the reference grid, density
fitting, and convergence settings unchanged when comparing iteration counts.

## Sampled QM9/VQM24 model RIC

`evaluate_sampled_models.py` is an independent small-molecule workflow that
does not require a precomputed `density_matrices.h5`. It loads the QM9 or
VQM24 checkpoint belonging to the selected dataset, reproducibly samples from
that project's saved test split, constructs the model density matrix in
memory, and runs two fresh SCF calculations per molecule:

1. GPU4PySCF's default initial guess;
2. the model one-shot density matrix as `dm0`.

The reported value is

```text
RIC = model-initialized SCF iterations / default-initialized SCF iterations.
```

By default, the workflow randomly samples 20 neutral closed-shell test
molecules with at most 12 atoms using seed `20260923`. The defaults are
adjustable with `--sample-size`, `--max-atoms`, and `--seed`. The default model
path is the multilevel Hybrid method (local field on level 0 and global XC on
level 3); `--method ad` selects the full level-3 AD construction.

Run once for each dataset:

```bash
python DeepHartree/scripts/SCF_decrease/evaluate_sampled_models.py \
  --dataset qm9 \
  --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5 \
  --method hybrid

python DeepHartree/scripts/SCF_decrease/evaluate_sampled_models.py \
  --dataset vqm24 \
  --dataset-dir /path/to/vqm24_pbe_def2svp_dm_h5 \
  --method hybrid
```

The dataset directory may instead be supplied through `QM9_DATASET_DIR` or
`VQM24_DATASET_DIR`. Results are isolated under
`sampled_results/<dataset>/<method>/<basis>/` and include the selected molecule
list, per-molecule SCF cycles, exact input configuration, and aggregate RIC.
