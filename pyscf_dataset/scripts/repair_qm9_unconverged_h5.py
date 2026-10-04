#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Repair unconverged QM9 density matrices stored by
compute_qm9_gpu4pyscf_dm_parallel_h5.py.

The script reads summary.jsonl, selects records with converged=false from a
target HDF5 shard, runs Newton/SOSCF directly from the existing unconverged
density matrix using GPU4PySCF by default, overwrites the corresponding HDF5
molecule groups, and rewrites the matching summary.jsonl lines.

Recommended first pass:
    python repair_qm9_unconverged_h5.py \
      --dataset-dir pyscf_dataset/qm9_pbe_def2svp_dm_h5 \
      --dry-run

Actual repair:
    python repair_qm9_unconverged_h5.py \
      --dataset-dir pyscf_dataset/qm9_pbe_def2svp_dm_h5 \
      --yes
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class SummaryLine:
    index: int
    raw: str
    obj: Optional[dict]


@dataclass
class MoleculeInput:
    dataset_id: str
    symbols: List[str]
    coords: np.ndarray
    attrs: dict
    existing_dm: np.ndarray
    dm_storage: str
    dm_dtype: np.dtype


@dataclass
class RepairResult:
    meta: dict
    dm: np.ndarray
    attempts: List[dict]
    method: str


def json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def read_summary(summary_path: Path) -> List[SummaryLine]:
    lines: List[SummaryLine] = []
    with summary_path.open("r", encoding="utf-8") as f:
        for idx, raw in enumerate(f):
            stripped = raw.rstrip("\n")
            try:
                obj = json.loads(stripped) if stripped.strip() else None
            except json.JSONDecodeError:
                obj = None
            lines.append(SummaryLine(index=idx, raw=raw, obj=obj))
    return lines


def shard_matches(record: dict, target_shard: Path) -> bool:
    shard = record.get("shard")
    if not shard:
        return False
    shard_path = Path(str(shard))
    return shard_path.name == target_shard.name


def is_false_value(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"false", "0", "no", "n"}
    return not bool(value)


def select_unconverged_records(
    lines: Sequence[SummaryLine],
    target_shard: Path,
    ids: Optional[set],
    max_mols: Optional[int],
) -> List[Tuple[int, dict]]:
    selected: List[Tuple[int, dict]] = []
    seen_ids = set()
    for line in lines:
        rec = line.obj
        if not isinstance(rec, dict):
            continue
        dataset_id = str(rec.get("dataset_id", ""))
        if not dataset_id:
            continue
        if ids is not None and dataset_id not in ids:
            continue
        if not is_false_value(rec.get("converged", False)):
            continue
        if not shard_matches(rec, target_shard):
            continue
        if dataset_id in seen_ids:
            continue
        selected.append((line.index, rec))
        seen_ids.add(dataset_id)
        if max_mols is not None and len(selected) >= max_mols:
            break
    return selected


def decode_symbols(raw_symbols) -> List[str]:
    symbols = []
    for sym in raw_symbols:
        if isinstance(sym, bytes):
            symbols.append(sym.decode("utf-8"))
        else:
            symbols.append(str(sym))
    return symbols


def read_dm_from_group(g) -> Tuple[np.ndarray, str, np.dtype]:
    if "dm_triu" in g:
        shape = tuple(int(x) for x in g.attrs["dm_shape"])
        tri = np.triu_indices(shape[0])
        raw = np.asarray(g["dm_triu"][:])
        dm = np.zeros(shape, dtype=raw.dtype)
        dm[tri] = raw
        dm = dm + dm.T - np.diag(np.diag(dm))
        return dm, "upper_triangle", raw.dtype
    if "dm" in g:
        raw = np.asarray(g["dm"][:])
        return raw, "full", raw.dtype
    raise KeyError("Neither dm_triu nor dm dataset exists in molecule group.")


def read_molecule_from_h5(shard_path: Path, dataset_id: str) -> MoleculeInput:
    import h5py

    with h5py.File(shard_path, "r") as h5:
        root = h5.get("molecules")
        if root is None or dataset_id not in root:
            raise KeyError(f"{dataset_id} not found in {shard_path}")
        g = root[dataset_id]
        coords = np.asarray(g["coords"][:], dtype=np.float64)
        symbols = decode_symbols(g["symbols"][:])
        dm, dm_storage, dm_dtype = read_dm_from_group(g)
        attrs = {k: g.attrs[k] for k in g.attrs.keys()}
    return MoleculeInput(
        dataset_id=dataset_id,
        symbols=symbols,
        coords=coords,
        attrs=attrs,
        existing_dm=dm,
        dm_storage=dm_storage,
        dm_dtype=np.dtype(dm_dtype),
    )


def atom_block(symbols: Sequence[str], coords: np.ndarray) -> str:
    return "\n".join(
        f"{sym:2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for sym, xyz in zip(symbols, coords)
    )


def get_scf_cycles(mf) -> Optional[int]:
    for attr in ("cycles", "cycle", "niter"):
        if hasattr(mf, attr):
            value = getattr(mf, attr)
            try:
                if value is not None:
                    return int(value)
            except Exception:
                pass
    for attr in ("scf_summary", "summary"):
        obj = getattr(mf, attr, None)
        if isinstance(obj, dict):
            for key in ("cycles", "cycle", "niter", "num_cycle"):
                if key in obj:
                    try:
                        return int(obj[key])
                    except Exception:
                        pass
    return None


def finite_float(value) -> Optional[float]:
    try:
        out = float(np.asarray(to_numpy(value)).ravel()[0])
    except Exception:
        return None
    if np.isfinite(out):
        return out
    return None


def to_numpy(value):
    if hasattr(value, "get"):
        return value.get()
    return value


def density_matrix_to_numpy(dm_raw) -> np.ndarray:
    if isinstance(dm_raw, (tuple, list)):
        parts = [np.asarray(to_numpy(part), dtype=np.float64) for part in dm_raw]
        if len(parts) == 2:
            return parts[0] + parts[1]
        return np.asarray(parts, dtype=np.float64)
    dm_arr = np.asarray(to_numpy(dm_raw), dtype=np.float64)
    if dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
        return dm_arr[0] + dm_arr[1]
    return dm_arr


def cleanup_backend(backend: str) -> None:
    if backend != "gpu":
        return
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def prepare_dm0_for_backend(dm0, backend: str):
    if dm0 is None or backend != "gpu":
        return dm0
    try:
        import cupy as cp

        return cp.asarray(dm0)
    except Exception:
        return dm0


def attr_to_str(value, default: str) -> str:
    if value is None:
        return default
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def set_if_present(obj, name: str, value) -> None:
    if hasattr(obj, name):
        setattr(obj, name, value)


def build_soscf_mf(mol, args):
    backend = getattr(args, "backend", "gpu")
    is_open_shell = int(getattr(mol, "spin", 0)) != 0
    if backend == "gpu":
        try:
            from gpu4pyscf.dft import rks, uks
        except Exception as exc:
            raise RuntimeError(
                "Failed to import GPU4PySCF. Use --backend cpu if you want the CPU repair path."
            ) from exc
        mf = uks.UKS(mol, xc=args.xc) if is_open_shell else rks.RKS(mol, xc=args.xc)
    elif backend == "cpu":
        from pyscf import dft

        mf = dft.UKS(mol, xc=args.xc) if is_open_shell else dft.RKS(mol, xc=args.xc)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    if args.auxbasis:
        mf = mf.density_fit(auxbasis=args.auxbasis)
    else:
        mf = mf.density_fit()

    mf.conv_tol = float(args.conv_tol)
    if args.conv_tol_grad is not None:
        set_if_present(mf, "conv_tol_grad", float(args.conv_tol_grad))

    if args.grids_level is not None and hasattr(mf, "grids"):
        mf.grids.level = int(args.grids_level)

    mf = mf.newton()
    mf.max_cycle = int(args.max_cycle)
    set_if_present(mf, "conv_tol", float(args.conv_tol))
    if args.conv_tol_grad is not None:
        set_if_present(mf, "conv_tol_grad", float(args.conv_tol_grad))
    return mf


def run_soscf_from_existing_dm(mol, args, existing_dm: np.ndarray) -> dict:
    t0 = time.time()
    mf = None
    try:
        mf = build_soscf_mf(mol, args)
        backend = getattr(args, "backend", "gpu")
        dm0 = prepare_dm0_for_backend(existing_dm, backend)
        energy = mf.kernel(dm0=dm0)

        wall_time = time.time() - t0
        dm = density_matrix_to_numpy(mf.make_rdm1())
        converged = bool(getattr(mf, "converged", False))
        niter = get_scf_cycles(mf)
        energy_float = finite_float(energy)
        return {
            "name": "soscf_from_existing_dm",
            "backend": backend,
            "converged": converged,
            "niter": niter,
            "energy": energy_float,
            "wall_time_sec": wall_time,
            "dm": dm,
        }
    finally:
        del mf
        cleanup_backend(getattr(args, "backend", "gpu"))


def recompute_density_matrix(mol_in: MoleculeInput, args) -> RepairResult:
    from pyscf import gto

    charge = int(mol_in.attrs.get("charge", args.charge))
    spin = int(mol_in.attrs.get("spin", args.spin))
    basis = attr_to_str(mol_in.attrs.get("basis", args.basis), args.basis)
    unit = attr_to_str(mol_in.attrs.get("unit", getattr(args, "unit", "Angstrom")), "Angstrom")

    mol = gto.M(
        atom=atom_block(mol_in.symbols, mol_in.coords),
        basis=basis,
        charge=charge,
        spin=spin,
        unit=unit,
        verbose=int(args.verbose),
        cart=bool(args.cartesian),
    )

    try:
        result = run_soscf_from_existing_dm(mol, args, mol_in.existing_dm)
        dm = result.pop("dm")
        s_mat = mol.intor("int1e_ovlp")
        nelec_from_dm = float(np.einsum("ij,ji->", dm.astype(np.float64, copy=False), s_mat))
        electron_error = nelec_from_dm - float(mol.nelectron)
        result["nelec_from_dm"] = nelec_from_dm
        result["electron_error"] = electron_error

        print(
            f"    method={result['name']} conv={result['converged']} "
            f"niter={result['niter']} E={result['energy']} "
            f"ne_err={electron_error:+.2e} time={result['wall_time_sec']:.2f}s"
        )

        if not result["converged"]:
            raise RuntimeError("SOSCF from existing DM did not converge.")
        return make_repair_result(mol_in, mol, dm, result, [result], args)
    except Exception as exc:
        print(f"    method=soscf_from_existing_dm failed: {type(exc).__name__}: {exc}")
        raise


def make_repair_result(mol_in: MoleculeInput, mol, dm: np.ndarray, attempt: dict, attempts_log: List[dict], args) -> RepairResult:
    dm_out = np.asarray(dm, dtype=mol_in.dm_dtype)
    if dm_out.shape != mol_in.existing_dm.shape:
        raise ValueError(
            f"DM shape mismatch for {mol_in.dataset_id}: "
            f"new {dm_out.shape}, old {mol_in.existing_dm.shape}"
        )

    meta = {
        "dataset_id": mol_in.dataset_id,
        "filename": str(mol_in.attrs.get("filename", "")),
        "natm": int(mol.natm),
        "nao": int(mol.nao_nr()),
        "nelec": int(mol.nelectron),
        "energy": attempt.get("energy"),
        "converged": bool(attempt.get("converged", False)),
        "niter": attempt.get("niter"),
        "wall_time_sec": float(attempt.get("wall_time_sec", 0.0)),
        "nelec_from_dm": float(attempt.get("nelec_from_dm", np.nan)),
        "electron_error": float(attempt.get("electron_error", np.nan)),
        "repair_method": attempt["name"],
        "repair_backend": "gpu4pyscf" if getattr(args, "backend", "gpu") == "gpu" else "pyscf_cpu",
        "repaired_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return RepairResult(meta=meta, dm=dm_out, attempts=attempts_log, method=attempt["name"])


def dataset_creation_kwargs(old_ds) -> dict:
    kwargs = {}
    if old_ds is None:
        return kwargs
    if old_ds.compression is not None:
        kwargs["compression"] = old_ds.compression
        if old_ds.compression_opts is not None:
            kwargs["compression_opts"] = old_ds.compression_opts
    if old_ds.shuffle:
        kwargs["shuffle"] = old_ds.shuffle
    if old_ds.fletcher32:
        kwargs["fletcher32"] = old_ds.fletcher32
    return kwargs


def backup_group(h5, backup_h5, dataset_id: str) -> None:
    backup_root = backup_h5.require_group("molecules")
    if dataset_id in backup_root:
        del backup_root[dataset_id]
    h5.copy(h5["molecules"][dataset_id], backup_root, name=dataset_id)


def write_h5_result(shard_path: Path, backup_path: Path, result: RepairResult) -> None:
    import h5py

    dataset_id = result.meta["dataset_id"]
    with h5py.File(shard_path, "r+") as h5, h5py.File(backup_path, "a") as backup_h5:
        if "molecules" not in h5 or dataset_id not in h5["molecules"]:
            raise KeyError(f"{dataset_id} not found in {shard_path}")
        backup_group(h5, backup_h5, dataset_id)

        g = h5["molecules"][dataset_id]
        dm = result.dm
        if "dm_triu" in g:
            old_ds = g["dm_triu"]
            kwargs = dataset_creation_kwargs(old_ds)
            del g["dm_triu"]
            tri = np.triu_indices(dm.shape[0])
            g.create_dataset("dm_triu", data=dm[tri], **kwargs)
            g.attrs["dm_shape"] = dm.shape
            g.attrs["dm_storage"] = "upper_triangle"
        else:
            old_ds = g["dm"] if "dm" in g else None
            kwargs = dataset_creation_kwargs(old_ds)
            if "dm" in g:
                del g["dm"]
            g.create_dataset("dm", data=dm, **kwargs)
            g.attrs["dm_shape"] = dm.shape
            g.attrs["dm_storage"] = "full"

        for key, value in result.meta.items():
            if key == "shard":
                continue
            if value is None:
                value = -1 if key == "niter" else ""
            g.attrs[key] = value
        g.attrs["repair_attempts_json"] = json.dumps(result.attempts, ensure_ascii=False, default=json_default)
        h5.flush()


def rewrite_summary(
    summary_path: Path,
    lines: Sequence[SummaryLine],
    updates_by_line: Dict[int, dict],
    timestamp: str,
) -> Path:
    backup_path = summary_path.with_name(f"{summary_path.name}.bak.{timestamp}")
    shutil.copy2(summary_path, backup_path)
    tmp_path = summary_path.with_name(f"{summary_path.name}.tmp.{timestamp}")
    with tmp_path.open("w", encoding="utf-8") as f:
        for line in lines:
            if line.index in updates_by_line:
                f.write(json.dumps(updates_by_line[line.index], ensure_ascii=False, default=json_default) + "\n")
            else:
                f.write(line.raw)
    os.replace(tmp_path, summary_path)
    return backup_path


def append_jsonl(path: Path, obj: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=json_default) + "\n")


def merge_summary_record(old: dict, new_meta: dict, shard_path: Path) -> dict:
    merged = dict(old)
    merged.update({
        "natm": new_meta["natm"],
        "nao": new_meta["nao"],
        "nelec": new_meta["nelec"],
        "energy": new_meta["energy"],
        "converged": new_meta["converged"],
        "niter": new_meta["niter"],
        "wall_time_sec": new_meta["wall_time_sec"],
        "nelec_from_dm": new_meta["nelec_from_dm"],
        "electron_error": new_meta["electron_error"],
        "shard": str(shard_path),
        "repair_method": new_meta["repair_method"],
        "repair_backend": new_meta["repair_backend"],
        "repaired_at": new_meta["repaired_at"],
    })
    return merged


def parse_ids(values: Optional[List[str]]) -> Optional[set]:
    if not values:
        return None
    out = set()
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                out.add(item)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repair unconverged QM9 HDF5 density matrices and rewrite summary.jsonl lines."
    )
    parser.add_argument("--dataset-dir", default=str(Path(__file__).resolve().parents[2] / "pyscf_dataset/qm9_pbe_def2svp_dm_h5"))
    parser.add_argument("--summary", default=None, help="Default: <dataset-dir>/summary.jsonl")
    parser.add_argument("--shard", default="shards/qm9_pbe_def2svp_dm_part_00000.h5")
    parser.add_argument("--ids", nargs="*", default=None, help="Optional dataset IDs, comma separated or space separated.")
    parser.add_argument("--max-mols", type=int, default=None, help="Limit number of repair candidates.")
    parser.add_argument("--dry-run", action="store_true", help="List candidates without running PySCF.")
    parser.add_argument("--yes", action="store_true", help="Actually write HDF5 and summary.jsonl.")
    parser.add_argument("--backend", choices=["gpu", "cpu"], default="gpu",
                        help="SCF backend for repair attempts. Default: gpu uses GPU4PySCF.")
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument("--xc", default="PBE")
    parser.add_argument("--auxbasis", default=None)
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
    shard_path = Path(args.shard)
    if not shard_path.is_absolute():
        direct_shard_path = dataset_dir / shard_path
        nested_shard_path = dataset_dir / "shards" / shard_path
        shard_path = direct_shard_path if direct_shard_path.exists() else nested_shard_path

    if not summary_path.exists():
        raise FileNotFoundError(f"summary.jsonl not found: {summary_path}")
    if not shard_path.exists():
        raise FileNotFoundError(f"HDF5 shard not found: {shard_path}")

    lines = read_summary(summary_path)
    ids = parse_ids(args.ids)
    candidates = select_unconverged_records(lines, shard_path, ids=ids, max_mols=args.max_mols)

    print(f"[summary] {summary_path}")
    print(f"[shard]   {shard_path}")
    print(f"[candidates] {len(candidates)} unconverged molecules selected")
    for _, rec in candidates[:20]:
        print(
            f"  {rec.get('dataset_id')} conv={rec.get('converged')} "
            f"niter={rec.get('niter')} E={rec.get('energy')}"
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
    h5_backup_path = backup_dir / f"{shard_path.stem}_original_groups_{timestamp}.h5"
    repair_log_path = dataset_dir / f"repair_unconverged_{timestamp}.jsonl"
    failed_log_path = dataset_dir / f"repair_unconverged_failed_{timestamp}.jsonl"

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
            err = {
                "dataset_id": dataset_id,
                "status": "failed",
                "summary_line": line_idx,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            append_jsonl(failed_log_path, err)
            print(f"[failed] {dataset_id}: {type(exc).__name__}: {exc}")

    summary_backup = None
    if updates_by_line:
        summary_backup = rewrite_summary(summary_path, lines, updates_by_line, timestamp)

    final = {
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
    report_path = dataset_dir / f"repair_unconverged_report_{timestamp}.json"
    report_path.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[finished]", json.dumps(final, ensure_ascii=False))


if __name__ == "__main__":
    main()
