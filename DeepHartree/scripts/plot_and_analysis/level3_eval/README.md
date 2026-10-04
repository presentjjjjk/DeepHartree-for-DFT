# Level-0 and level-3 distribution figure

This plotting project reads four externally generated AD evaluations in
`DeepHartree/scripts/level3_eval` and generates a 2 × 3 distribution figure.

- Top row: PySCF grid level 0
- Bottom row: PySCF grid level 3
- Columns: wNMAE, L1 Norm, and L2 Norm
- Curves: QM9 and VQM24; dashed vertical lines show dataset medians

Run from any directory:

```bash
python DeepHartree/scripts/plot_and_analysis/level3_eval/plot_level0_level3_distributions.py
```

The script validates that the level-0 and level-3 molecule sets match for each
dataset. It exports PDF, PNG, SVG, and 600-dpi TIFF figures, along with a summary
CSV and a JSON manifest documenting metric definitions and binning.
