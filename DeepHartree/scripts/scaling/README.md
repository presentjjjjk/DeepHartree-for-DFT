# Molecular-size scaling benchmarks

Benchmark deterministic extended alkane and PEG geometries specified by
`samples.json`, ending at the first member above 1000 atoms. Geometry is
constructed from internal coordinates without a conformer search. No raw
dataset or saved split is required. Both model methods reuse the bundled
QM9 checkpoint and its fixed Gaussian parameters.

Methods are `ad`, `hybrid`, `pyscf-cpu`, `pyscf-cpu-df`, `pyscf-gpu`, and
`pyscf-gpu-df`. Model methods construct one density matrix and one-shot
frontier orbitals; PySCF methods run converged SCF. Their complete workflow
timings therefore represent different computational procedures.

## Run

Run from this directory in the appropriate CPU or CUDA environment:

```bash
python benchmark.py --method hybrid
python benchmark.py --method hybrid --no-corr
python benchmark.py --method ad
python benchmark.py --method pyscf-cpu
python benchmark.py --method pyscf-cpu-df
python benchmark.py --method pyscf-gpu
python benchmark.py --method pyscf-gpu-df
python benchmark_cpu_grid.py --overwrite
```

Use `--systems alkane` or `--systems peg` for one family, `--chunk-size` for
model inference, and `--ao-block-size` for streamed AO integration. AO blocks
must be multiples of 256. `--resume` skips compatible completed rows;
`--overwrite` starts a new result set. Use `--help` for all options.

GPU model workflows require CUDA PyTorch, CuPy, and GPU4PySCF. The numerical
AD Coulomb path additionally requires `fmm3dpy` above 400 Gaussian shells.
CPU PySCF baseline and CPU-grid timing do not require a model GPU environment.

## Multilevel hybrid construction

The model density is split into Gaussian global and learned local components:

```text
rho = rho_g + rho_l
V_eff = J_g^analytic + J_l^0 + V_xc^3[rho_g]
        + V_xc^0[rho_g + rho_l] - V_xc^0[rho_g]
```

Local fields use the seven-point stencil with step 0.03 Bohr on level 0.
Global Gaussian XC uses level 3. The nonlinear XC correction is evaluated on
level 0, and Gaussian J uses GPU4PySCF three-centre integrals. With `--no-corr`,
no level-3 grid is constructed and the level-0 total XC replaces the multilevel
XC terms.

Atom/grid neighbors use KD trees. Gaussian density and gradient use streamed,
atom-grouped CUDA kernels with a default absolute per-shell screening tolerance
of `1e-9`. Numerical AD Coulomb uses direct CUDA summation through 400 shells
and FMM3D above that count. AD grid radii use `sqrt(r^2 + epsilon^2)` with
`epsilon=0.03` Bohr; the cutoff tail is truncated to keep third derivatives
finite. Numerical failures stop the affected run.

The implementation streams model fields and AO blocks independently, releasing
unused PyTorch cache before CuPy-heavy stages. It limits allocator pools and
checks free device memory before field blocks. Modified tolerances, chunks,
library versions, and devices require validation of fields, electron count,
density matrices, orbital energies, convergence, and timing.

## Outputs

Outputs are `results/<method>.csv`, `.config.json`, and `.summary.json`.
Hybrid without correction uses `hybrid_no_corr`. Configuration records input
hashes and numerical settings. CPU-grid timing independently measures
`mf.initialize_grids(mol, dm0)` with MINAO preparation outside the timer.

Generate timing data before using
`../plot_and_analysis/scaling/plot_scaling_loglog.py`. Generated CSV files,
figures, summaries, and historical timing notes are not bundled.
