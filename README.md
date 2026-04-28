<p align="center">
  <h1 align="center">DeepHartree</h1>
  <h3 align="center">A Poisson-Coupled Neural Field for Scalable Density Functional Theory</h3>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2604.22669"><img src="https://img.shields.io/badge/arXiv-2604.22669-b31b1b.svg" alt="arXiv"></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Framework-PyTorch-orange.svg" alt="PyTorch">
</p>

<p align="center">
  <img src="framework.png" width="100%" alt="DeepHartree Framework">
</p>

This repository contains the official implementation of **DeepHartree**, an E(3)-equivariant neural field coupled with the Poisson equation through automatic differentiation, designed to accelerate linear combination of atomic orbitals (LCAO) density functional theory (DFT). By predicting mutually consistent real-space electron densities and Hartree potentials, DeepHartree resolves the Coulomb bottleneck by substituting $\mathcal{O}(N^4)$ analytical integrals with GPU-accelerated, near-linear $\mathcal{O}(N)$ numerical inference.

## Highlights

- 🔬 **Poisson-Coupled Neural Field** — Simultaneously predicts electron densities and Hartree potentials satisfying the Poisson equation via automatic differentiation
- ⚡ **Near-Linear Scaling** — Replaces $\mathcal{O}(N^4)$ four-center integrals with $\mathcal{O}(N)$ neural inference, enabling scalable DFT
- 🎯 **Two-Level Transferability** — Zero-shot transferability for SCF acceleration across diverse basis sets, functionals, and systems up to 168 atoms; efficient few-shot fine-tuning for larger systems
- 🚀 **SCF Acceleration** — Reduces SCF iterations by up to 40.6% through high-fidelity initial density matrices
- 📊 **Dynamic IR Spectra** — Enables near-coupled-cluster quality infrared simulations with orders-of-magnitude acceleration



## Quick Start

### Training from Scratch

To train a DeepHartree model from scratch on the QM9 electron density dataset:

```bash
cd painn
CUDA_VISIBLE_DEVICES=0 python3 -u train.py
```

> **Note**: The training dataset (~130K molecular density cubes) is hosted separately due to its size. Please download it from **https://huggingface.co/datasets/jiankunwu/qm9-rho-pbe** and update the `dataset_dir` path in `train.py`.

### Inference with Pretrained Weights

Pretrained weights (`best_model.pth`) are provided in the `energy_barrier/` directory and can be used directly for inference across all downstream tasks.

---

## Benchmarks & Reproducibility

### Energy Barrier Evaluation

Compare model-predicted non-SCF energy against converged DFT for a given molecular geometry:

```bash
cd energy_barrier
python main.py
```

This computes the density matrix from DeepHartree's predicted electron density and Hartree potential, then evaluates the total KS energy without SCF iteration, comparing against a fully converged PBE/def2-TZVP reference.

---

### Computational Scaling Test

Benchmark wall-clock time across polyethylene chains of increasing size (2–50 repeat units):

```bash
cd run_time_test
python main.py
```

This compares four methods: standard DFT, density-fitted DFT, DeepHartree (NN only), and DeepHartree (full pipeline including density gradient and single SCF iteration).

<p align="center">
  <img src="time_test.png" width="80%" alt="Timing Comparison">
</p>

---

### Large Molecule Evaluation

Comprehensive property evaluation including kinetic energy, nuclear attraction, Coulomb energy, exchange-correlation energy, total KS/Harris energy, density NMAE, and dipole moments:

```bash
cd large_molecules_energy

# Via SMILES (edit the `smiles` variable in calculate_energy.py)
python calculate_energy.py

# Via XYZ files
python calculate_energy.py structures/Caffeine.xyz structures/Chignolin.xyz
```

Supports molecules from ethanol (9 atoms) to valinomycin (168 atoms). GPU acceleration via `gpu4pyscf` is enabled by default; remove `.to_gpu()` to fall back to CPU-only DFT.

---

## Fine-Tuning on Large Systems

DeepHartree supports efficient few-shot fine-tuning for target molecular systems. The pipeline uses force-field MD sampling followed by DFT density calculation on sampled conformations.

**Step 1**: Generate training data via MD sampling + DFT density evaluation

```bash
cd chignolin_density_finetuning
CUDA_VISIBLE_DEVICES=0 python generate_density_data.py --smiles CCO
```

**Step 2**: Fine-tune the pretrained model

```bash
python train_base_finetune.py
```

**Step 3**: Evaluate on the test set

```bash
python eval_origin.py
```

The fine-tuned model is fully compatible with all upstream evaluation scripts (`energy_barrier/`, `large_molecules_energy/`). Simply replace the `best_model.pth` weight file to observe improved accuracy on the target chemical space.

<p align="center">
  <img src="conf.png" width="80%" alt="Fine-tuning Results">
</p>

---

## Dynamic Infrared Spectra

DeepHartree enables the generation of high-accuracy dynamic IR spectra through dipole autocorrelation function (DACF) analysis. The pipeline combines ANI-1ccx molecular dynamics with DeepHartree dipole prediction and an optional CCSD-level delta-correction.

### Full Pipeline

**Step 1**: Run NVT equilibration + NVE production MD with ANI-1ccx

```bash
cd IR
CUDA_VISIBLE_DEVICES=0 python run_md_ir.py --smiles "CCO"
```

**Step 2**: Compute dipole trajectory using DeepHartree

```bash
CUDA_VISIBLE_DEVICES=0 python spectrum.py --traj "./results_CCO/nve_production.xyz"
```

**Step 3**: Delta-learning correction (CCSD-level accuracy)

```bash
# Select representative structures via farthest point sampling
python select_fps_molecules.py

# Compute CCSD reference densities
python calculate_ccsd_density.py

# Predict baseline dipoles
python predict_baseline_dipole.py

# Train delta-correction model
python train_small_painn_delta.py

# Apply correction to dipole trajectory
python apply_dipole_correction.py
```

**Step 4**: Compute IR spectrum via DACF

```bash
python analyze_ir.py \
  --data ./ANI+MODEL_CORR_ethanol.npy \
  --xtb2-data ./XTB2+XTB2_ethanol.npy \
  --exp ./ethanol.jdx \
  --qm-data ./qm_vibration_ethanol.npz
```

<p align="center">
  <img src="IR.png" width="90%" alt="IR Spectrum Comparison">
</p>

---

## Atomic Prior Density Fitting

The `core_density_fitting/` directory contains the pipeline for generating atomic prior densities used in DeepHartree's delta-learning formulation. Atomic electron densities (stored as `.cub` cube files) are fitted with Gaussian mixtures using a two-stage optimization: 5000 steps of Adam followed by L-BFGS refinement.

```bash
cd core_density_fitting
python erf_fitting.py
```

The fitted parameters (`Q`, `σ`) are stored as JSON files and loaded during model initialization.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{deephartree2026,
  title   = {DeepHartree: A Poisson-Coupled Neural Field for Scalable Density Functional Theory},
  author  = {Jiankun Wu and Jinming Fan and Chao Qian and Shaodong Zhou},
  journal = {arXiv preprint arXiv:2604.22669},
  year    = {2026},
  url     = {https://arxiv.org/abs/2604.22669}
}
```

## License

This project is released under the [MIT License](LICENSE).
