# Large-system SCF wall-clock benchmark

This directory compares two **independent PBE/RKS calculations** on one neutral,
closed-shell XYZ structure:

1. DeepHartree hybrid initialization, followed by SCF from its one-shot density
   matrix. Model grids are built by GPU4PySCF. The level-0 grid is used for local
   fields; the level-3 grid is used for global XC and **reused** by this path's
   SCF. The one-shot matrix uses:
   `J_g + J_l^0 + V_xc^3[rho_g] + V_xc^0[rho_g+rho_l] - V_xc^0[rho_g]`.
   Local `model_fields.py`, `painn_model.py`, and `hybrid_gpu.py` provide the
   streamed field evaluator, analytic global J, and AO integration. The coarse
   grid and analytic J are processed before the fine grid is allocated to
   reduce peak GPU memory use.
2. A separate RKS object and molecule start from PySCF's MINAO guess. Its SCF
   builds its own grid during `kernel()`; neither grid object nor density matrix
   is shared with the model path.

The default basis is `def2-svp`, XC is fixed to `PBE`, and both SCF paths use
GPU4PySCF without density fitting. Both paths evaluate the SCF Coulomb and
exchange-correlation contributions directly. The model's one-shot matrix always uses
GPU4PySCF, including when its subsequent SCF uses CPU PySCF. The checkpoint and fixed Gaussian defaults reuse
`DeepHartree/painn_qm9_l1/`, avoiding duplicate model assets. Runtime packages
are CUDA PyTorch, PySCF, GPU4PySCF, CuPy, NumPy, and SciPy.

## Run

Supply a neutral closed-shell H/C/N/O/F XYZ structure in Angstrom. Geometry
files are external inputs and are not bundled. Run from this directory:

```bash
python benchmark.py /path/to/molecule.xyz --basis def2-svp --model-scf-backend gpu4pyscf --miniao-backend gpu4pyscf --output results/molecule.json
```

Use `--model-scf-backend cpu-pyscf` or `--miniao-backend cpu-pyscf` to change
either subsequent SCF backend independently. The model's one-shot matrix
still requires GPU4PySCF. `--miniao-only --miniao-backend cpu-pyscf` runs only
the CPU baseline. `--checkpoint` and `--fixed-parameter-dir` override model
assets; `--chunk-size` controls local inference memory. `--basis`,
`--grid-level`, `--conv-tol`, `--max-cycle`, and `--threads` control the two
SCF paths. The local model grid remains level 0. Both SCF paths run without
density fitting.

## Timing fields

The JSON output records seconds measured with `perf_counter` and CUDA
synchronization at stage boundaries:

| Model path | Meaning |
| --- | --- |
| `grid_seconds` | Sum of coarse and fine GPU4PySCF grid construction, including transfer to host memory for streamed integration |
| `coarse_grid_seconds`, `fine_grid_seconds` | The two grid stages separately; the fine grid is built after analytic J and coarse AO integration |
| `density_inference_seconds` | Molecule encoding, coarse local/global fields, and streamed fine global fields |
| `matrix_construction_seconds` | Analytic global J, coarse/fine AO/XC integration, core/overlap/Fock construction, excluding fine-field inference |
| `analytic_global_j_seconds` | Analytic global J contraction within matrix construction |
| `diagonalization_seconds` | Generalized eigensolve and occupied-orbital density matrix |
| `scf_seconds` | Subsequent SCF `kernel(dm0=...)` using the already-built fine grid |
| `total_seconds` | Entire model path, including RKS/molecule setup and grid reuse setup, excluding checkpoint load |

The MINAO path reports `setup_seconds`, `scf_seconds` (including MINAO guess and
its independent grid construction), and `total_seconds`. `model_load_seconds`
is checkpoint loading; `model_startup_seconds` also includes importing and
initializing the GPU libraries. `model_cold_total_seconds` adds this startup
time to the model path total.
`warm_speedup` and `cold_speedup` are MINAO total divided by the corresponding
model total and are reported only when both SCF calculations converge. Check
`energy_difference_hartree` and `energy_agreement_within_1e-5_hartree` before
interpreting these ratios.

The original benchmark used a generated 620-atom organic cage, available separately as
`cage/bo/3.xyz` from [Zhou et al., *Digital Discovery* (2023)](https://doi.org/10.1039/D3DD00154G),
available from the [authors' Cage-VAE repository](https://github.com/JiajunZhou96/Cage-VAE/blob/main/cage/bo/3.xyz).
Its SHA-256 is `fce9c1656cf876aa028bf03b586cce9ed3fcaeb020f8d12c964f77ad6ee318e7`.
It is a computationally generated cage, so inspect its geometry and SCF energy
before making a chemical accuracy claim. The QM9-trained checkpoint also sees
this molecular size far outside its training distribution.
