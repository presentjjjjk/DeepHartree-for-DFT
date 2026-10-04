# Density-matrix construction and property calculation

This self-contained project evaluates a trained DeepHartree model, constructs
the model-density Fock matrix, diagonalizes it once, and saves the resulting
initial density matrix `D^(0)`. The public model methods are `ad` and `hybrid`.
Property evaluation uses the dataset's PBE and density-fitting conventions.

## Model methods

`ad` evaluates the complete density, density gradient, and Hartree potential
on a PySCF level-3 grid using automatic differentiation for the learned local
branch.

`hybrid` separates the learned local and Gaussian global branches. The local
branch is evaluated with the fixed 0.03-Bohr seven-point stencil on a level-0
grid. Gaussian fields are evaluated directly without FMM or spatial
screening. The Gaussian Hartree matrix is constructed analytically with
GPU4PySCF three-centre integrals. Global Gaussian XC is integrated on level 3,
and the nonlinear local correction is integrated on level 0:

```text
rho = rho_G + rho_l

V_eff = J_G^analytic + J_l^0 + V_xc^3[rho_G]
        + V_xc^0[rho_G + rho_l] - V_xc^0[rho_G].
```

The subtraction is required because PBE is nonlinear in the density and its
gradient. It is not replaced by an independent `V_xc[rho_l]` term.

For `hybrid`, the reported composite Harris XC terms use the corresponding
level-3 global plus level-0 correction decomposition. The Hartree
double-counting integral and `delta_FP` use the level-0 total model density;
each result records `fixed_point_grid_level=0`. Post-diagonalization energy
components continue to use density fitting and a level-3 PBE grid for both
methods.

## Outputs

Each dataset/method/basis combination has an isolated directory under
`results/` containing:

- `density_matrices.h5`: one `D^(0)` per molecule, flushed after each molecule.
- `properties.jsonl`: one property record per molecule, flushed after each molecule.
- `summary.json`: aggregate MAEs and completion status.
- `run_config.json`: input hashes, numerical settings, grid roles, and environment.
- `errors.jsonl`: per-molecule failures, when present.

For every molecule the code records the Harris energy, energy components and
total energy from `D^(0)`, HOMO/LUMO/gap from the first diagonalization,
partial-charge dipole, occupied-space overlap `O_occ`, and fixed-point density
error

```text
delta_FP = integral |rho_model - rho[D^(0)]| / N_e.
```

## Basis and reference support

The supported bases remain `def2-SVP`, `def2-TZVP`, and `def2-QZVP` for both
methods. The analytic Gaussian `J_G` contraction uses the selected orbital
basis, so it is rebuilt after every basis choice.

- `def2-SVP` reference properties come from
  `DeepHartree/scripts/ref_properties/<dataset>_test_ref_esprops.jsonl`; the
  original QM9 or VQM24 HDF5 dataset supplies the reference DM for `O_occ`.
- `def2-TZVP` and `def2-QZVP` truth comes from
  `pyscf_dataset/cross_basis_eval/results/<dataset>/<basis>/`.

Reference JSONL files are external inputs and are not bundled. Use
`--ref-properties-dir` to specify their directory. Cross-basis references can
be regenerated with `pyscf_dataset/cross_basis_eval/generate_reference.py`.
A matching external test split is also required; use `--data-split`.

The evaluator checks the reference basis, XC, grid level, charge, spin, atom
count, AO count, molecule IDs, and cross-basis geometry. The fixed Gaussian
parameters are loaded from the selected `painn_qm9_l1` or `painn_vqm24_l1`
project rather than from checkpoint buffers.

## Usage

Run directly from this directory:

```bash
cd DeepHartree/scripts/dm_construction_and_property_calculation

python run_evaluation.py --dataset qm9 --method ad --basis def2-svp
python run_evaluation.py --dataset qm9 --method hybrid --basis def2-svp
python run_evaluation.py --dataset vqm24 --method hybrid --basis def2-tzvp
python run_evaluation.py --dataset vqm24 --method hybrid --basis def2-qzvp
```

The environment must contain PyTorch, PySCF, CuPy, and GPU4PySCF. Set
`QM9_DATASET_DIR` or `VQM24_DATASET_DIR` when a dataset is not at its repository
default location. An explicit `--dataset-dir` takes precedence.

The model inference chunk defaults to 5000 grid points. A CUDA OOM retries the
same molecule with half the active chunk, repeatedly down to one point. The AO
integration block defaults to 4096 grid points and can be changed independently
with `--ao-chunk-size`.

Useful controls include `--resume`, `--overwrite`, `--max-molecules`,
`--device`, `--chunk-size`, and `--ao-chunk-size`; run
`python run_evaluation.py --help` for all options. Chunk sizes are runtime
settings, so `--resume` accepts earlier completed rows produced with another
chunk size when the scientific configuration is unchanged.

If cross-basis truth was generated under a different output root, pass
`--cross-basis-root`. The root must contain
`<dataset>/<basis>/density_matrices.h5`, `properties.jsonl`, `run_config.json`,
and a complete `summary.json`.

Results are written under `results/<dataset>/<method>/<basis>/`, for example
`results/qm9/hybrid/def2-svp/`. The result schema version is 4; directories
from the former finite-difference method are not resumed as `hybrid` results.
