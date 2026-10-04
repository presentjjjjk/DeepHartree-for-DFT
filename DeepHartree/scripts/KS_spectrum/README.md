# KS spectra and frontier-orbital analysis

Select the largest molecule from each external QM9/VQM24 test split, evaluate
the matching pretrained model with AD on a level-3 grid, construct a one-shot
PBE/def2-SVP Fock matrix, and compare its eigensystem with a newly computed
density-fitted reference SCF calculation. Render HOMO/LUMO surfaces and the
chosen KS spectrum window using PyVista and Matplotlib.

Inputs are the two raw datasets, the matching test splits, and the bundled
model assets. Raw archives and saved splits are external inputs. Atom count
is the primary default selection criterion; AO count, electron count, and
split order resolve ties. This AD workflow uses unsmoothed atom-grid distances.

Run from the repository root after installing rendering dependencies:

```bash
python DeepHartree/scripts/KS_spectrum/run_analysis.py --qm9-archive /path/to/dsgdb9nsd.xyz.tar.bz2 --vqm24-npz /path/to/DFT_uniques.npz --qm9-data-split /path/to/qm9_data_split.json --vqm24-data-split /path/to/vqm24_data_split.json
```

GPU4PySCF is the default reference backend. `--reference-backend cpu` selects
CPU reference SCF; `--device cpu` selects CPU model inference. Use
`--painn-grid-chunk-size` to control inference memory and `--formats` to select
PNG, PDF, SVG, or TIFF output. `--help` lists orbital-window and surface controls.

Outputs under `results/` include the combined orbital/spectrum figure,
`orbital_energies.csv`, model/reference eigensystem NPZ files, and a manifest
recording input hashes, molecule IDs, grid and SCF settings. No generated
figures or eigensystems are bundled.
