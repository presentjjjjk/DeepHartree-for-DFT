# Cross-basis reference calculations

Generate PBE/def2-TZVP or PBE/def2-QZVP reference density matrices and
electronic properties for QM9 or VQM24 test molecules. Inputs are an external
def2-SVP HDF5 dataset and a saved split containing matching `test_ids`.
Neither input is bundled.

Each run handles one dataset and basis combination. Run from this directory:

```bash
python generate_reference.py --dataset qm9 --basis def2-tzvp --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5 --data-split /path/to/qm9_data_split.json --resume
```

Use `--dataset vqm24` and/or `--basis def2-qzvp` for other combinations.
`QM9_DATASET_DIR` and `VQM24_DATASET_DIR` can supply dataset paths. The default
split location is the selected model project's `training_results/data_split.json`;
provide `--data-split` if it is elsewhere. GPU4PySCF is the default backend;
use `--backend cpu` for CPU execution.

Calculations use density fitting and a PySCF level-3 grid. Input metadata
must describe neutral closed-shell molecules (`charge=0`, `spin=0`). Failed
SCF calculations are excluded from reference outputs and can be retried with
increased `--max-cycle` and `--resume`. `--max-molecules 1` limits a short
check; `--overwrite` replaces previous outputs for a combination.

Outputs under `results/<dataset>/<basis>/` include `density_matrices.h5`,
`properties.jsonl`, `summary.json`, `run_config.json`, and errors. HDF5 and
JSONL are flushed after each molecule. Default density-matrix storage is
the compressed upper triangle; `--full-dm` stores complete matrices.
Properties include energy components, total energy, frontier orbital
energies and gap, dipole components and norm, SCF cycles, wall time, and
electron-count and energy-reconstruction errors.

Use `python repair_failed.py --help` to inspect failed-job repair options.
