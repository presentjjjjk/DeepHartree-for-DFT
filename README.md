# DeepHartree: Accelerating LCAO DFT Calculations

DeepHartree is a PaiNN-based neural-field model for constructing molecular electronic structure in a single, non-self-consistent Kohn-Sham step. Starting from a molecular geometry, the model predicts a continuous Hartree potential. The electron density and its gradient follow from the Poisson equation, and numerical integration builds the LCAO Kohn-Sham matrix. One generalized diagonalization then yields the density matrix, frontier orbitals, and electronic-energy components.

![DeepHartree framework](assets/framework.png)

The original vector figure is available as [framework.pdf](assets/framework.pdf).

## What is included

- PaiNN training code and released QM9/VQM24 checkpoints.
- Dataset download and PySCF/GPU4PySCF density-matrix preprocessing scripts.
- Reproducibility scripts for the paper's density, one-shot electronic-structure, SCF-initialization, OE62 size-OOD, and scaling benchmarks.

This public release contains PaiNN components only.

## Repository layout

```text
traning_scripts/
  painn_qm9/                   QM9 training code and checkpoint
  painn_vqm24/                 VQM24 training code and checkpoint
pyscf_dataset/
  scripts/                     Dataset download and HDF5 preprocessing
  qm9/, vqm24/, oe62/          Dataset manifests (raw datasets are not tracked)
test_scripts/                  Paper benchmark and evaluation scripts
assets/                        README framework figure
```

`traning_scripts` preserves the original directory name for compatibility with the evaluation scripts.

## Installation

Use Linux or WSL with a CUDA-capable NVIDIA GPU for the full workflow. PySCF's official wheels are not supported natively on Windows; see the [PySCF installation guide](https://pyscf.org/user/install.html).

Create an environment, install a PyTorch build compatible with the local CUDA runtime, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

The GPU requirements target CUDA 12.x and pin the CuPy/cuTENSOR pair recommended by GPU4PySCF. For CUDA 11.x or 13.x, replace the GPU4PySCF, CuPy, and cuTENSOR packages according to the [GPU4PySCF installation guide](https://pyscf.org/user/gpu.html). CPU-only preprocessing is supported by the dataset scripts; the one-shot and SCF benchmark scripts require the GPU stack.

## Data preparation

The precomputed PBE/def2-SVP density-matrix datasets used by DeepHartree are hosted on Hugging Face:

**[DeepHartree PBE/def2-SVP Density Matrices](https://huggingface.co/datasets/jiankunwu/DeepHartree-PBE-def2SVP-density-matrices)**

Download the complete dataset repository with the Hugging Face CLI:

```bash
python -m pip install -U huggingface_hub
hf download \
  jiankunwu/DeepHartree-PBE-def2SVP-density-matrices \
  --repo-type dataset \
  --local-dir ./deephartree_datasets
```

The downloaded data are organized as:

```text
deephartree_datasets/
  qm9_pbe_def2svp_dm_h5/
  vqm24_pbe_def2svp_dm_h5/
```

Pass one of these directories to the training or evaluation scripts through `--dataset-dir`, for example:

```bash
python test_scripts/evaluate_test_density_errors.py \
  --model painn --dataset qm9 \
  --dataset-dir ./deephartree_datasets/qm9_pbe_def2svp_dm_h5 \
  --max-mols 5 --overwrite
```

Alternatively, the HDF5 shards can be regenerated from the original QM9 or VQM24 data using the included download and PySCF/GPU4PySCF preprocessing scripts:

```bash
python pyscf_dataset/scripts/download_qm_dataset.py --help
python pyscf_dataset/scripts/compute_qm9_gpu4pyscf_dm_parallel_h5.py --help
```

Raw datasets and generated HDF5 shards are intentionally excluded from the GitHub repository. Do not commit raw archives, HDF5 shards, or generated benchmark outputs to the code repository.

## Quick checks

Run commands from the repository root. The following commands use the released QM9 checkpoint and a prepared QM9 HDF5 directory:

```bash
python test_scripts/evaluate_test_density_errors.py \
  --model painn --dataset qm9 \
  --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5 \
  --max-mols 5 --overwrite

python test_scripts/evaluate_test_electronic_structure.py \
  --model painn --dataset qm9 \
  --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5 \
  --max-mols 5 \
  --painn-derivative hybrid7
```

The first command evaluates density MAE, RMSE, and weighted normalized MAE. The second performs one-shot density-matrix construction and reports electronic properties without SCF iteration.

## Reproducing the benchmark families

| Paper result | Entry-point scripts |
| --- | --- |
| Test-set density accuracy | `evaluate_test_density_errors.py` |
| One-shot energies and frontier orbitals | `evaluate_test_electronic_structure.py`, `reference_esprops_for_test_ids.py` |
| SCF iteration reduction | `evaluate_test_scf_iterations.py` |
| OE62 size out-of-distribution evaluation | `select_oe62_hcnof_sample.py`, `compute_oe62_reference_esprops.py`, `evaluate_oe62_qm9_model_esprops.py` |
| Alkane/PEG scaling benchmark | `scale_model_density_matrix.py`, `scale_model_density_matrix_hybrid7.py`, `scale_pyscf_cpu.py`, `scale_pyscf_cpu_df.py` |

All evaluation scripts write resumable output files. Use `--help` on an entry point to view its dataset, checkpoint, device, and output options.

## Training

Each training directory is self-contained. For example:

```bash
cd traning_scripts/painn_qm9
python train.py --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5
```

Training records the selected test split in `training_results/data_split.json`; the evaluation scripts reuse this file to preserve split reproducibility.

## Citation

If you use this code, please cite [DeepHartree: A Poisson-Coupled Neural Field for Scalable Density Functional Theory](https://arxiv.org/abs/2604.22669):

```bibtex
@article{wu2026deephartree,
  title={DeepHartree: A Poisson-Coupled Neural Field for Scalable Density Functional Theory},
  author={Wu, Jiankun and Fan, Jinming and Qian, Chao and Zhou, Shaodong},
  journal={arXiv preprint arXiv:2604.22669},
  year={2026},
  url={https://arxiv.org/abs/2604.22669}
}
```
