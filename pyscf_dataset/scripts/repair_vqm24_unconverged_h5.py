#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Repair unconverged VQM24 density matrices stored by
compute_vqm24_gpu4pyscf_dm_parallel_h5.py.

VQM24 is treated here as a neutral closed-shell dataset: the repair path runs
Newton/SOSCF directly from the existing unconverged density matrix using
GPU4PySCF RKS by default. Only non-converged molecule groups selected from
summary.jsonl are overwritten. The HDF5 group is backed up before each overwrite,
and summary.jsonl is rewritten atomically after successful repairs.

Preview candidates:
    python repair_vqm24_unconverged_h5.py \
      --dataset-dir pyscf_dataset/vqm24_pbe_def2svp_dm_h5 \
      --dry-run

Repair a small batch first:
    python repair_vqm24_unconverged_h5.py \
      --dataset-dir pyscf_dataset/vqm24_pbe_def2svp_dm_h5 \
      --max-mols 3 \
      --yes
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

from pyscf_dataset.scripts.repair_qm9_unconverged_h5 import (
    append_jsonl,
    json_default,
    merge_summary_record,
    parse_ids,
    read_molecule_from_h5,
    read_summary,
    recompute_density_matrix,
    rewrite_summary,
    select_unconverged_records,
    write_h5_result,
)


def resolve_shard(dataset_dir: Path, shard_arg: str) -> Path:
    shard_path = Path(shard_arg)
    if shard_path.is_absolute():
        return shard_path
    direct = dataset_dir / shard_path
    nested = dataset_dir / "shards" / shard_path
    return direct if direct.exists() else nested


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repair unconverged neutral closed-shell VQM24 HDF5 density matrices."
    )
    parser.add_argument("--dataset-dir", default=str(Path(__file__).resolve().parents[2] / "pyscf_dataset/vqm24_pbe_def2svp_dm_h5"))
    parser.add_argument("--summary", default=None, help="Default: <dataset-dir>/summary.jsonl")
    parser.add_argument("--shard", default="shards/vqm24_pbe_def2svp_dm_part_00000.h5")
    parser.add_argument("--ids", nargs="*", default=None, help="Optional dataset IDs, comma separated or space separated.")
    parser.add_argument("--max-mols", type=int, default=None, help="Limit number of repair candidates.")
    parser.add_argument("--dry-run", action="store_true", help="List candidates without running PySCF.")
    parser.add_argument("--yes", action="store_true", help="Actually write HDF5 and summary.jsonl.")
    parser.add_argument("--backend", choices=["gpu", "cpu"], default="gpu",
                        help="SCF backend for repair attempts. Default: gpu uses GPU4PySCF.")
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument("--xc", default="PBE")
    parser.add_argument("--auxbasis", default=None)
    parser.add_argument("--unit", choices=["Angstrom", "Bohr"], default="Angstrom")
    parser.add_argument("--grids-level", type=int, default=3)
    parser.add_argument("--conv-tol", type=float, default=1e-9)
    parser.add_argument("--conv-tol-grad", type=float, default=None)
    parser.add_argument("--max-cycle", type=int, default=80, help="Max cycles for Newton/SOSCF.")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--spin", type=int, default=0)
    parser.add_argument("--cartesian", action="store_true")
    parser.add_argument("--verbose", type=int, default=0)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    summary_path = Path(args.summary) if args.summary else dataset_dir / "summary.jsonl"
    shard_path = resolve_shard(dataset_dir, args.shard)

    if not summary_path.exists():
        raise FileNotFoundError(f"summary.jsonl not found: {summary_path}")
    if not shard_path.exists():
        raise FileNotFoundError(f"HDF5 shard not found: {shard_path}")

    lines = read_summary(summary_path)
    candidates = select_unconverged_records(
        lines,
        shard_path,
        ids=parse_ids(args.ids),
        max_mols=args.max_mols,
    )

    print(f"[summary] {summary_path}")
    print(f"[shard]   {shard_path}")
    print(f"[candidates] {len(candidates)} unconverged VQM24 molecules selected")
    for _, rec in candidates[:20]:
        print(
            f"  {rec.get('dataset_id')} index={rec.get('index')} "
            f"conv={rec.get('converged')} niter={rec.get('niter')} E={rec.get('energy')}"
        )
    if len(candidates) > 20:
        print(f"  ... {len(candidates) - 20} more")

    if args.dry_run or not candidates:
        return
    if not args.yes:
        print("[no-write] Add --yes to recompute and overwrite selected molecules.")
        return

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    backup_dir = dataset_dir / "repair_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    h5_backup_path = backup_dir / f"{shard_path.stem}_vqm24_original_groups_{timestamp}.h5"
    repair_log_path = dataset_dir / f"repair_vqm24_unconverged_{timestamp}.jsonl"
    failed_log_path = dataset_dir / f"repair_vqm24_unconverged_failed_{timestamp}.jsonl"

    updates_by_line: Dict[int, dict] = {}
    repaired = 0
    failed = 0

    for line_idx, old_meta in candidates:
        dataset_id = str(old_meta["dataset_id"])
        print(f"[repair] {dataset_id}")
        try:
            mol_in = read_molecule_from_h5(shard_path, dataset_id)
            result = recompute_density_matrix(mol_in, args)
            write_h5_result(shard_path, h5_backup_path, result)
            new_summary = merge_summary_record(old_meta, result.meta, shard_path)
            new_summary["repair_dataset"] = "vqm24"
            updates_by_line[line_idx] = new_summary
            append_jsonl(repair_log_path, {
                "dataset_id": dataset_id,
                "status": "repaired",
                "summary_line": line_idx,
                "h5_backup": str(h5_backup_path),
                "new_meta": new_summary,
                "attempts": result.attempts,
            })
            repaired += 1
            print(
                f"[ok] {dataset_id} method={result.method} "
                f"conv={result.meta['converged']} niter={result.meta['niter']} "
                f"E={result.meta['energy']}"
            )
        except Exception as exc:
            failed += 1
            append_jsonl(failed_log_path, {
                "dataset_id": dataset_id,
                "status": "failed",
                "summary_line": line_idx,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            print(f"[failed] {dataset_id}: {type(exc).__name__}: {exc}")

    summary_backup = None
    if updates_by_line:
        summary_backup = rewrite_summary(summary_path, lines, updates_by_line, timestamp)

    final = {
        "dataset": "vqm24",
        "selected": len(candidates),
        "repaired": repaired,
        "failed": failed,
        "summary": str(summary_path),
        "summary_backup": None if summary_backup is None else str(summary_backup),
        "h5_backup": str(h5_backup_path),
        "repair_log": str(repair_log_path),
        "failed_log": str(failed_log_path),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    report_path = dataset_dir / f"repair_vqm24_unconverged_report_{timestamp}.json"
    report_path.write_text(json.dumps(final, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    print("[finished]", json.dumps(final, ensure_ascii=False, default=json_default))


if __name__ == "__main__":
    main()
