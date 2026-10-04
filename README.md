# DeepHartree

DeepHartree predicts molecular electron density and Hartree fields with a
PaiNN-based equivariant neural network. The model combines fixed and learned
Gaussian density components with a learned local potential. Automatic
differentiation converts the local potential into an electron density through
its Laplacian.

![DeepHartree framework: an equivariant graph neural network predicts Hartree fields, derives electron density through the Poisson equation, and supplies a Kohn-Sham electronic-structure calculation.](assets/framework.png)

*DeepHartree framework and its connection to the LCAO electronic-structure
workflow. [View the PDF](assets/framework.pdf).*

This repository contains the QM9 and VQM24 training implementations, dataset
preparation tools, ablation studies, electronic-property and SCF benchmarks,
and plotting code. The only bundled training outputs are the two pretrained
model state dictionaries. Fixed Gaussian JSON files are required model assets,
and `scripts/scaling/samples.json` is a benchmark input specification.
The `assets/` directory contains the framework illustration used in this README.

## Repository layout

```text
DeepHartree/
  painn_qm9_l1/                 QM9 model and training code
  painn_vqm24_l1/               VQM24 model and training code
  abliation_studies/            Model ablation variants
  scripts/
    level3_eval/               Density evaluation on level-0/level-3 grids
    dm_construction_and_property_calculation/
                               One-shot density matrices and properties
    hybrid7_test/              Finite-difference versus AD comparison
    SCF_decrease/              Model-initialized SCF comparisons
    OOD/                       OE62 out-of-distribution evaluation
    KS_spectrum/               Frontier orbitals and KS spectra
    scaling/                   Molecular-size scaling benchmarks
    Large_sys_wallclocktime/   SCF timing on user-supplied XYZ geometries
    plot_and_analysis/         Plotting and analysis scripts
pyscf_dataset/
  scripts/                     PBE/def2-SVP dataset generation and repair
  cross_basis_eval/            PBE/def2-TZVP and def2-QZVP references
```

## Installation

Use Python 3.10 or later in a dedicated environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The core requirements cover CPU dataset preparation, training, AD inference,
and Matplotlib analysis. PyTorch should be installed with a build suitable
for the intended CPU or CUDA device. CUDA dataset generation, the multilevel
hybrid method, and GPU timing benchmarks also require CuPy and GPU4PySCF.

For a CUDA 12 environment, `requirements-gpu.txt` records the GPU package
versions found in the source project's GPU environment:

```bash
python -m pip install -r requirements-gpu.txt
```

For other CUDA versions, select the matching packages using the
[GPU4PySCF installation instructions](https://github.com/pyscf/gpu4pyscf#installation).
The scripts use GPU4PySCF implementation details; a different version may need
additional validation. Optional orbital and molecular rendering dependencies
are listed in `requirements-visualization.txt`.

## Pretrained models

| Dataset | State dictionary | Elements |
| --- | --- | --- |
| QM9 | `DeepHartree/painn_qm9_l1/training_results/best_model.pth` | H, C, N, O, F |
| VQM24 | `DeepHartree/painn_vqm24_l1/training_results/best_model.pth` | H, C, N, O, F, Si, P, S, Cl, Br |

Load each checkpoint together with the Gaussian JSON files from the same
project. The two projects have different fixed parameters for shared elements.
The checkpoints contain model tensors, without optimizer state or a saved
train/validation/test split. They support inference; `train.py --checkpoint`
expects a full training checkpoint for resuming optimization.

The following CPU example uses only the bundled model assets. Run it from the
repository root; coordinates supplied to the field evaluator are in Bohr,
and density is returned in electrons per Bohr cubed:

```python
from pathlib import Path
import sys

import numpy as np
import torch
from pyscf import gto

root = Path.cwd()
sys.path.insert(0, str(root / "DeepHartree/scripts/dm_construction_and_property_calculation"))
from model_fields import load_fixed_parameters, load_model, predict_ad_fields

project = root / "DeepHartree/painn_qm9_l1"
device = torch.device("cpu")
parameters = load_fixed_parameters(project / "core_density_fitting")
model = load_model(project / "training_results/best_model.pth", parameters, device)
mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp", verbose=0)
points = np.array([[1.0, 0.2, 0.3], [2.0, 0.5, 0.1]])
density, gradient, hartree_potential, atom_charges = predict_ad_fields(
    model, mol, points, device, chunk_size=2
)
print(density)
```

## Dataset preparation and training

Download raw input data separately using [pyscf_dataset/README.md](pyscf_dataset/README.md).
No raw archives, HDF5 datasets, reference properties, evaluation figures, logs, or saved
data splits are bundled. Dataset directories default to locations under this
repository's `pyscf_dataset/`, without depending on a particular machine or
username.

Generate reference density matrices, for example:

```bash
cd pyscf_dataset
python scripts/compute_qm9_gpu4pyscf_dm_parallel_h5.py \
  --workers 1 --out qm9_pbe_def2svp_dm_h5
python scripts/compute_vqm24_gpu4pyscf_dm_parallel_h5.py \
  --workers 1 --out vqm24_pbe_def2svp_dm_h5
cd ..
```

Use `--backend cpu` for CPU reference generation. Run training from the selected
model directory so its new outputs are written to that project's
`training_results/`:

```bash
cd DeepHartree/painn_qm9_l1
python train.py --dataset-dir ../../pyscf_dataset/qm9_pbe_def2svp_dm_h5
```

For VQM24, use `painn_vqm24_l1` and `vqm24_pbe_def2svp_dm_h5`. Each training
script writes a new `data_split.json`, best weights, and full checkpoints.
Use a separate working copy or back up the bundled best weights before
training in these directories, because training writes the same filename.

## Evaluation

Evaluation workflows that select test molecules require an external
`data_split.json` containing `test_ids` matching the input HDF5 shard names
and molecule IDs. Supply it through `--data-split`, or place it in the selected
project's `training_results/`. A newly generated split does not establish the
original pretrained model's held-out set; reproducing that evaluation requires
the original split and matching dataset.

```bash
python DeepHartree/scripts/level3_eval/evaluate.py \
  --dataset qm9 --grid-level 3 --method ad \
  --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5 \
  --data-split /path/to/qm9_data_split.json --device cpu --max-molecules 1
```

The property evaluator also requires external reference property JSONL files
via `--ref-properties-dir` for def2-SVP, or regenerated cross-basis reference
outputs for def2-TZVP/QZVP. OE62 evaluation requires its raw archive and an
external reference JSONL. Each workflow's README describes the required inputs.
Use `--help` to inspect numerical settings and runtime options.

Run benchmarks and plotting scripts directly with Python. Site-specific
scheduler submission scripts are excluded. Generated outputs are ignored by
`.gitignore`, which allows only the two bundled `best_model.pth` files among
checkpoint files.

## License

The code and bundled model assets are distributed under the [MIT License](LICENSE).
External datasets and separately downloaded structures retain their respective
licenses and attribution requirements.
