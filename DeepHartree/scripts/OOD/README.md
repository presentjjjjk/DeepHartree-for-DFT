# OE62 out-of-distribution property evaluation

This directory evaluates the OE62 size-OOD set with the new QM9 PaiNN model.
No HDF5 dataset is required. Molecular geometries are read directly from the
original `OE62_mediatum_download.zip`, while the reference JSONL determines
the 1,000 evaluated molecule IDs and supplies their reference properties.

The supported molecules are neutral, closed-shell H/C/N/O/F structures with
more than 29 atoms. Model inference loads
`DeepHartree/painn_qm9_l1/training_results/best_model.pth` and the fixed
Gaussian parameters in `painn_qm9_l1/core_density_fitting`. Density and its
gradient are evaluated exclusively by automatic differentiation (AD); the OOD
benchmark intentionally does not expose the hybrid7 finite-difference path.

All property calculations use PBE, def2-SVP, a PySCF level-3 grid, and density
fitting. The predicted density builds one Fock matrix and is diagonalized once
without an SCF iteration. Outputs include total energy, energy components,
Harris energy, HOMO, LUMO, gap, partial-charge dipole, and `delta_FP`.

## Inputs

The archive and reference JSONL are external inputs and are not bundled.
Supply the reference using `--reference` and download the archive separately.

By default, paths are derived from `evaluate.py` and therefore do not depend on
the repository directory name or the submission working directory:

```text
<repository>/pyscf_dataset/oe62/raw/OE62_mediatum_download.zip
<DeepHartree>/scripts/ref_properties/oe62_hcnof_1000_reference_esprops.jsonl
<DeepHartree>/painn_qm9_l1/training_results/best_model.pth
<DeepHartree>/painn_qm9_l1/core_density_fitting/
```

The old reference IDs have the form
`<deleted-h5-shard>::oe62_<df_62k-row>_<original-index>`. Only the molecule
portion is used to locate the exact row in `df_62k.json`; the obsolete HDF5
shard prefix is retained solely so predictions pair exactly with the existing
reference JSONL.

## Run

Run directly from this directory:

```bash
cd DeepHartree/scripts/OOD
python evaluate.py
```

To use a copied archive or reference file:

```bash
python evaluate.py \
  --oe62-archive /path/to/OE62_mediatum_download.zip \
  --reference /path/to/oe62_reference_properties.jsonl
```

`OE62_ARCHIVE` can be used instead of `--oe62-archive`; an explicit argument
takes precedence. Checkpoint and fixed-parameter locations can be overridden
with `--checkpoint` and `--fixed-parameter-dir`.

Results are written to:

```text
results/ad/
```

Each directory contains `properties.jsonl`, `summary.json`, `run_config.json`,
and, when failures occur, `errors.jsonl`. Use `--resume` after interruption,
`--overwrite` to replace a combination, and `--max-molecules` for a short run.

Model inference uses 1000 grid points per chunk by default. For each molecule,
CUDA OOM handling retries with 500, 250, 125, and so on. The next molecule
starts again from the requested chunk size. Chunk size is a runtime-only setting, so
`--resume` also accepts earlier results generated with smaller chunks and does
not recompute molecule IDs already present in `properties.jsonl`.

## AD stability on large molecules

The learned local potential is converted to density by a Laplacian and to a
density gradient by one additional derivative. The AD path therefore takes
third spatial derivatives. The original grid decoder used `r = |x - R|` and a
radial unit vector. Atom-centred level-3 grids contain points only about
`8e-6` Bohr from a nucleus. At those points the non-smooth radial geometry
amplified third derivatives: on the 106-atom OE62 molecule
`oe62_048286_52943`, the original float32 AD path produced density and gradient
magnitudes of about `1e7` and `1e12`, respectively. Hybrid7 appeared stable
because its 0.03 Bohr stencil implicitly regularized this nuclear cusp and only
backpropagated once.

Model inference remains in native float32. The OOD AD path uses two explicit
numerical safeguards:

- grid-atom radii use the smooth norm `sqrt(r^2 + epsilon^2)`, with
  `epsilon = 0.03` Bohr by default;
- the exponentially small cutoff tail is set to exact zero before inverse
  powers in higher derivatives can overflow.

No finite-difference density or gradient is used. The smoothing scale is
recorded as `ad_radial_epsilon_bohr` in every result and `run_config.json`; it
can be changed with `--ad-radial-epsilon` for a sensitivity analysis.
