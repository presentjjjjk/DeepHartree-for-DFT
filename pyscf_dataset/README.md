# Dataset preparation

These scripts generate density-fitted PBE/def2-SVP reference density matrices
from QM9, VQM24, and OE62 raw inputs. Raw archives and generated datasets are
excluded from the repository.

## Raw input sources

The source project's download manifests specify these public inputs:

| Dataset | Download | Expected local path |
| --- | --- | --- |
| QM9 | [GDB-9 XYZ archive](https://ndownloader.figshare.com/files/3195389) | `qm9/raw/dsgdb9nsd.xyz.tar.bz2` |
| VQM24 | [DFT_uniques.npz on Zenodo](https://zenodo.org/records/15442257/files/DFT_uniques.npz?download=1) | `vqm24/raw/DFT_uniques.npz` |
| OE62 | [mediaTUM archive](https://dataserv.ub.tum.de/index.php/s/m1507656/download) | `oe62/raw/OE62_mediatum_download.zip` |

Download the inputs and create the corresponding directories locally. Pass
`--qm9-archive`, `--vqm24-npz`, or `--oe62-zip` for another path. Consult the
original providers for dataset citations and license terms.

## Density-matrix generation

Run from this directory so relative input/output defaults resolve here:

```bash
python scripts/compute_qm9_gpu4pyscf_dm_parallel_h5.py --workers 1
python scripts/compute_vqm24_gpu4pyscf_dm_parallel_h5.py --workers 1
python scripts/compute_oe62_mediatum_gpu4pyscf_dm_parallel_h5.py --workers 1
```

The default backend is GPU4PySCF. `--backend cpu` selects PySCF on CPU.
`--max-mols 20` limits a small check. Use `--help` for storage, SCF, and resume
settings. Match `--workers` to available RAM and GPU memory; the default 20
workers can exceed a single GPU's capacity.

Default outputs are `qm9_pbe_def2svp_dm_h5`, `vqm24_pbe_def2svp_dm_h5`, and
`oe62_pbe_def2svp_dm_h5`, containing HDF5 shards, per-molecule summaries,
run settings, and failure records. HDF5 groups store geometry, elements,
density matrices, and calculation metadata.

## Repair and cross-basis calculations

Run repair modules from the repository root:

```bash
python -m pyscf_dataset.scripts.repair_qm9_unconverged_h5 --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5
python -m pyscf_dataset.scripts.repair_vqm24_unconverged_h5 --dataset-dir /path/to/vqm24_pbe_def2svp_dm_h5
```

The VQM24 repair module imports shared QM9 repair helpers, so module execution
from the repository root provides the required import path. Repair tools
update local datasets; use `--help` to inspect retry settings.

See [cross_basis_eval/README.md](cross_basis_eval/README.md) for generating
def2-TZVP or def2-QZVP references from a saved test split. Saved splits,
reference property JSONL files, and generated outputs remain local inputs
and are ignored by Git.
