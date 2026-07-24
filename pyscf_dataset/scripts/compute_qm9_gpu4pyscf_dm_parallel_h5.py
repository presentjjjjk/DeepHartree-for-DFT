#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_qm9_gpu4pyscf_dm_parallel_h5.py

Parallel batch computation of QM9 PBE/def2-SVP density matrices with
density fitting, using GPU4PySCF by default.

Major upgrades:
  1. Parallel molecule processing with --workers, default 20.
  2. HDF5 shard output instead of one .npz/.npy per molecule.
  3. Automatic shard splitting when a shard exceeds --max-shard-gb, default 50 GB.
  4. Resume support by scanning existing HDF5 shards and skipping completed IDs.

Input
-----
QM9 archive, usually:
    qm9/raw/dsgdb9nsd.xyz.tar.bz2

Output
------
out/
  run_config.json
  run_summary.json
  summary.jsonl
  failed.jsonl
  shards/
    qm9_pbe_def2svp_dm_part_00000.h5
    qm9_pbe_def2svp_dm_part_00001.h5
    ...

Each HDF5 shard contains:
  /molecules/<dataset_id>/dm
  /molecules/<dataset_id>/coords
  /molecules/<dataset_id>/symbols

and metadata attributes:
  energy, niter, converged, natm, nao, nelec, charge, spin,
  wall_time_sec, nelec_from_dm, electron_error, basis, xc, auxbasis, etc.

Basic usage
-----------
python compute_qm9_gpu4pyscf_dm_parallel_h5.py \
  --qm9-archive qm9/raw/dsgdb9nsd.xyz.tar.bz2 \
  --out qm9_pbe_def2svp_dm_h5 \
  --max-mols 100000

For a single GPU, 20 GPU4PySCF workers may be too aggressive. If you hit GPU
OOM, use --workers 1, 2, or 4. For CPU debugging:
python compute_qm9_gpu4pyscf_dm_parallel_h5.py --backend cpu --workers 20 --max-mols 20
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import json
import multiprocessing as mp
import os
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

import numpy as np


@dataclass
class QM9Mol:
    dataset_id: str
    filename: str
    natm: int
    symbols: List[str]
    coords: np.ndarray
    raw_comment: str


def parse_qm9_float(x: str) -> float:
    """Parse floats in normal, Fortran, or QM9/Mathematica-like notation.

    Some QM9 XYZ files contain values such as:
        2.1997*^-6
    Python float() cannot parse this directly. It is equivalent to:
        2.1997e-6
    """
    x = x.strip()
    x = x.replace("*^", "e")
    x = x.replace("D", "E").replace("d", "e")
    return float(x)


def parse_qm9_xyz_bytes(data: bytes, filename: str) -> QM9Mol:
    text = data.decode("utf-8", errors="replace").strip().splitlines()
    if len(text) < 2:
        raise ValueError(f"Malformed QM9 xyz: {filename}")

    natm = int(text[0].strip())
    comment = text[1].strip()
    atom_lines = text[2:2 + natm]
    if len(atom_lines) != natm:
        raise ValueError(f"Expected {natm} atom lines, got {len(atom_lines)} in {filename}")

    symbols: List[str] = []
    coords: List[List[float]] = []
    for line in atom_lines:
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed atom line in {filename}: {line}")
        symbols.append(parts[0])
        try:
            coords.append([
                parse_qm9_float(parts[1]),
                parse_qm9_float(parts[2]),
                parse_qm9_float(parts[3]),
            ])
        except Exception as exc:
            raise ValueError(
                f"Failed to parse coordinates in {filename}: line={line!r}"
            ) from exc

    stem = Path(filename).stem
    dataset_id = stem.replace("dsgdb9nsd_", "gdb_")

    return QM9Mol(
        dataset_id=dataset_id,
        filename=filename,
        natm=natm,
        symbols=symbols,
        coords=np.asarray(coords, dtype=np.float64),
        raw_comment=comment,
    )


def iter_qm9_archive(archive: Path) -> Iterator[QM9Mol]:
    archive = Path(archive)
    if archive.suffix == ".xyz":
        yield parse_qm9_xyz_bytes(archive.read_bytes(), archive.name)
        return

    with tarfile.open(archive, mode="r:*") as tar:
        members = [m for m in tar if m.isfile() and m.name.endswith(".xyz")]
        members.sort(key=lambda m: m.name)
        for m in members:
            f = tar.extractfile(m)
            if f is None:
                continue
            yield parse_qm9_xyz_bytes(f.read(), m.name)


def atom_block(symbols: List[str], coords: np.ndarray) -> str:
    return "\n".join(
        f"{s:2s} {x: .10f} {y: .10f} {z: .10f}"
        for s, (x, y, z) in zip(symbols, coords)
    )


def to_numpy(x):
    if hasattr(x, "get"):
        return x.get()
    return x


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
        if hasattr(mf, attr):
            obj = getattr(mf, attr)
            if isinstance(obj, dict):
                for key in ("cycles", "cycle", "niter", "num_cycle"):
                    if key in obj:
                        try:
                            return int(obj[key])
                        except Exception:
                            pass
    return None


def build_mf(mol, cfg: dict, cycle_box: dict):
    backend = cfg["backend"]
    if backend == "gpu":
        try:
            from gpu4pyscf.dft import rks
        except Exception as exc:
            raise RuntimeError(
                "Failed to import GPU4PySCF. Check CUDA library paths or use --backend cpu."
            ) from exc
        mf = rks.RKS(mol, xc=cfg["xc"])
    elif backend == "cpu":
        from pyscf import dft
        mf = dft.RKS(mol, xc=cfg["xc"])
    else:
        raise ValueError(f"Unknown backend: {backend}")

    if cfg["auxbasis"]:
        mf = mf.density_fit(auxbasis=cfg["auxbasis"])
    else:
        mf = mf.density_fit()

    mf.conv_tol = float(cfg["conv_tol"])
    mf.max_cycle = int(cfg["max_cycle"])

    if cfg["grids_level"] is not None and hasattr(mf, "grids"):
        mf.grids.level = int(cfg["grids_level"])

    old_callback = getattr(mf, "callback", None)

    def _callback(envs):
        try:
            cyc = envs.get("cycle", None)
            if cyc is not None:
                cycle_box["n"] = max(int(cycle_box.get("n", 0)), int(cyc) + 1)
            else:
                cycle_box["n"] = int(cycle_box.get("n", 0)) + 1
        except Exception:
            pass
        if old_callback is not None:
            return old_callback(envs)

    mf.callback = _callback
    return mf


def compute_one_worker(qm: QM9Mol, cfg: dict) -> dict:
    if cfg.get("cuda_visible_devices"):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cfg["cuda_visible_devices"]))

    from pyscf import gto

    atoms = atom_block(qm.symbols, qm.coords)
    mol = gto.M(
        atom=atoms,
        basis=cfg["basis"],
        charge=int(cfg["charge"]),
        spin=int(cfg["spin"]),
        unit="Angstrom",
        verbose=int(cfg["verbose"]),
        cart=bool(cfg["cartesian"]),
    )

    cycle_box = {"n": 0}
    t0 = time.time()
    mf = build_mf(mol, cfg, cycle_box)
    energy = mf.kernel()
    wall_time = time.time() - t0

    dm = mf.make_rdm1()
    dtype_np = np.float64 if cfg["dtype"] == "float64" else np.float32
    dm = np.asarray(to_numpy(dm), dtype=dtype_np)

    energy_np = to_numpy(energy)
    try:
        energy_float = float(energy_np)
    except Exception:
        energy_float = float(np.asarray(energy_np).ravel()[0])

    converged = bool(getattr(mf, "converged", False))
    niter = get_scf_cycles(mf)
    if niter is None and cycle_box.get("n", 0) > 0:
        niter = int(cycle_box["n"])

    S = mol.intor("int1e_ovlp")
    nelec_from_dm = float(np.einsum("ij,ji->", dm.astype(np.float64, copy=False), S))
    electron_error = nelec_from_dm - float(mol.nelectron)

    rec = {
        "dataset_id": qm.dataset_id,
        "filename": qm.filename,
        "natm": int(qm.natm),
        "nao": int(mol.nao_nr()),
        "nelec": int(mol.nelectron),
        "charge": int(cfg["charge"]),
        "spin": int(cfg["spin"]),
        "basis": cfg["basis"],
        "xc": cfg["xc"],
        "auxbasis": cfg["auxbasis"],
        "backend": cfg["backend"],
        "energy": energy_float,
        "converged": converged,
        "niter": None if niter is None else int(niter),
        "wall_time_sec": wall_time,
        "nelec_from_dm": nelec_from_dm,
        "electron_error": electron_error,
        "symbols": qm.symbols,
        "coords": qm.coords,
        "atom_string": atoms,
        "raw_comment": qm.raw_comment,
        "dm": dm,
    }

    del mf
    if cfg["backend"] == "gpu":
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
    gc.collect()
    return rec


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


class H5ShardWriter:
    def __init__(
        self,
        out_dir: Path,
        prefix: str,
        max_shard_bytes: int,
        overwrite: bool,
        compression: Optional[str],
        compression_level: Optional[int],
        store_upper: bool,
    ):
        try:
            import h5py  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "h5py is required for HDF5 shard output. Install with: pip install h5py"
            ) from exc

        self.out_dir = Path(out_dir)
        self.shard_dir = self.out_dir / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_shard_bytes = int(max_shard_bytes)
        self.overwrite = overwrite
        self.compression = None if compression == "none" else compression
        self.compression_level = compression_level
        self.store_upper = store_upper
        self.h5 = None
        self.current_path: Optional[Path] = None
        self.index = 0

        if overwrite:
            for p in self.shard_dir.glob(f"{self.prefix}_part_*.h5"):
                p.unlink()

        existing = sorted(self.shard_dir.glob(f"{self.prefix}_part_*.h5"))
        if existing and not overwrite:
            last = existing[-1]
            try:
                self.index = int(last.stem.split("_part_")[-1])
            except Exception:
                self.index = len(existing) - 1
            if last.stat().st_size >= self.max_shard_bytes:
                self.index += 1
        else:
            self.index = 0

        self._open_current()

    def _path_for(self, idx: int) -> Path:
        return self.shard_dir / f"{self.prefix}_part_{idx:05d}.h5"

    def _open_current(self) -> None:
        import h5py

        if self.h5 is not None:
            self.h5.close()
        self.current_path = self._path_for(self.index)
        self.h5 = h5py.File(self.current_path, "a")
        self.h5.require_group("molecules")
        self.h5.attrs["format"] = "DeepHartree QM9 density-matrix HDF5 shard"
        self.h5.attrs["dm_storage"] = "upper_triangle" if self.store_upper else "full"
        self.h5.attrs["created_or_opened_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.h5.flush()

    def _dataset_kwargs(self) -> dict:
        kw = {}
        if self.compression is not None:
            kw["compression"] = self.compression
            if self.compression == "gzip" and self.compression_level is not None:
                kw["compression_opts"] = int(self.compression_level)
        return kw

    def maybe_rotate_before_write(self) -> None:
        assert self.current_path is not None
        if self.current_path.exists() and self.current_path.stat().st_size >= self.max_shard_bytes:
            self.index += 1
            self._open_current()

    def write_record(self, rec: dict) -> str:
        import h5py

        self.maybe_rotate_before_write()
        assert self.h5 is not None
        assert self.current_path is not None

        root = self.h5.require_group("molecules")
        mol_id = str(rec["dataset_id"])

        if mol_id in root:
            if self.overwrite:
                del root[mol_id]
            else:
                return str(self.current_path)

        g = root.create_group(mol_id)
        ds_kw = self._dataset_kwargs()

        dm = np.asarray(rec["dm"])
        if self.store_upper:
            tri = np.triu_indices(dm.shape[0])
            g.create_dataset("dm_triu", data=dm[tri], **ds_kw)
            g.attrs["dm_shape"] = dm.shape
            g.attrs["dm_storage"] = "upper_triangle"
        else:
            g.create_dataset("dm", data=dm, **ds_kw)
            g.attrs["dm_shape"] = dm.shape
            g.attrs["dm_storage"] = "full"

        g.create_dataset("coords", data=np.asarray(rec["coords"], dtype=np.float64), **ds_kw)

        str_dt = h5py.string_dtype(encoding="utf-8")
        g.create_dataset("symbols", data=np.asarray(rec["symbols"], dtype=str_dt), dtype=str_dt)

        attrs = {
            "dataset_id": rec["dataset_id"],
            "filename": rec["filename"],
            "natm": rec["natm"],
            "nao": rec["nao"],
            "nelec": rec["nelec"],
            "charge": rec["charge"],
            "spin": rec["spin"],
            "basis": rec["basis"],
            "xc": rec["xc"],
            "auxbasis": "" if rec["auxbasis"] is None else rec["auxbasis"],
            "backend": rec["backend"],
            "energy": rec["energy"],
            "converged": rec["converged"],
            "niter": -1 if rec["niter"] is None else rec["niter"],
            "wall_time_sec": rec["wall_time_sec"],
            "nelec_from_dm": rec["nelec_from_dm"],
            "electron_error": rec["electron_error"],
            "atom_string": rec["atom_string"],
            "raw_comment": rec["raw_comment"],
        }
        for k, v in attrs.items():
            g.attrs[k] = v

        self.h5.flush()

        if self.current_path.stat().st_size >= self.max_shard_bytes:
            self.index += 1
            self._open_current()

        return str(self.current_path)

    def close(self) -> None:
        if self.h5 is not None:
            self.h5.flush()
            self.h5.close()
            self.h5 = None


def scan_existing_ids(out: Path, prefix: str) -> Set[str]:
    try:
        import h5py
    except Exception:
        return set()

    ids: Set[str] = set()
    shard_dir = out / "shards"
    for p in sorted(shard_dir.glob(f"{prefix}_part_*.h5")):
        try:
            with h5py.File(p, "r") as h5:
                if "molecules" in h5:
                    ids.update(h5["molecules"].keys())
        except Exception as exc:
            print(f"[warn] failed to scan {p}: {exc}", file=sys.stderr)
    return ids


def make_summary_meta(rec: dict, shard_path: str) -> dict:
    return {
        "dataset_id": rec["dataset_id"],
        "filename": rec["filename"],
        "natm": rec["natm"],
        "nao": rec["nao"],
        "nelec": rec["nelec"],
        "energy": rec["energy"],
        "converged": rec["converged"],
        "niter": rec["niter"],
        "wall_time_sec": rec["wall_time_sec"],
        "nelec_from_dm": rec["nelec_from_dm"],
        "electron_error": rec["electron_error"],
        "shard": shard_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel QM9 PBE/def2-SVP density-fitted DFT density-matrix generation with GPU4PySCF."
    )
    parser.add_argument("--qm9-archive", default="qm9/raw/dsgdb9nsd.xyz.tar.bz2")
    parser.add_argument("--out", default="qm9_pbe_def2svp_dm_h5")
    parser.add_argument("--backend", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--workers", type=int, default=20,
                        help="Parallel worker processes. Default: 20.")
    parser.add_argument("--max-pending", type=int, default=None,
                        help="Max queued/running futures. Default: workers*2.")
    parser.add_argument("--mp-context", choices=["spawn", "fork", "forkserver"], default="spawn",
                        help="Multiprocessing start method. Default: spawn, safer for CUDA.")
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument("--xc", default="PBE")
    parser.add_argument("--auxbasis", default=None)
    parser.add_argument("--grids-level", type=int, default=3)
    parser.add_argument("--conv-tol", type=float, default=1e-9)
    parser.add_argument("--max-cycle", type=int, default=100)
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--spin", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-mols", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument("--cartesian", action="store_true")
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--stop-on-error", action="store_true")

    parser.add_argument("--h5-prefix", default="qm9_pbe_def2svp_dm",
                        help="HDF5 shard filename prefix.")
    parser.add_argument("--max-shard-gb", type=float, default=50.0,
                        help="Split HDF5 shard after this size. Default: 50 GB.")
    parser.add_argument("--h5-compression", choices=["none", "gzip", "lzf"], default="none",
                        help="HDF5 compression. Default: none.")
    parser.add_argument("--h5-compression-level", type=int, default=1,
                        help="gzip compression level if --h5-compression gzip. Default: 1.")
    parser.add_argument("--store-upper-triangle", action="store_true",
                        help="Store only upper triangle of symmetric density matrix to reduce size.")
    parser.add_argument("--cuda-visible-devices", default=None,
                        help="Optional CUDA_VISIBLE_DEVICES value set inside workers before GPU imports.")

    args = parser.parse_args()

    if args.grids_level is not None and args.grids_level < 0:
        args.grids_level = None

    archive = Path(args.qm9_archive)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not archive.exists():
        raise FileNotFoundError(
            f"QM9 archive not found: {archive}\n"
            "Download it first, e.g. python download_qm_dataset.py --dataset qm9"
        )

    summary_path = out / "summary.jsonl"
    failed_path = out / "failed.jsonl"
    if args.overwrite:
        for p in (summary_path, failed_path):
            if p.exists():
                p.unlink()

    max_shard_bytes = int(args.max_shard_gb * (1024 ** 3))
    max_pending = args.max_pending or max(1, args.workers * 2)

    cfg = {
        "qm9_archive": str(archive),
        "out": str(out),
        "backend": args.backend,
        "workers": args.workers,
        "basis": args.basis,
        "xc": args.xc,
        "auxbasis": args.auxbasis,
        "grids_level": args.grids_level,
        "conv_tol": args.conv_tol,
        "max_cycle": args.max_cycle,
        "charge": args.charge,
        "spin": args.spin,
        "dtype": args.dtype,
        "cartesian": args.cartesian,
        "verbose": args.verbose,
        "cuda_visible_devices": args.cuda_visible_devices,
        "h5_prefix": args.h5_prefix,
        "max_shard_gb": args.max_shard_gb,
        "h5_compression": args.h5_compression,
        "h5_compression_level": args.h5_compression_level,
        "store_upper_triangle": args.store_upper_triangle,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    existing_ids = set()
    if not args.overwrite:
        existing_ids = scan_existing_ids(out, args.h5_prefix)
        print(f"[resume] found {len(existing_ids)} completed molecule IDs in existing HDF5 shards")

    writer = H5ShardWriter(
        out_dir=out,
        prefix=args.h5_prefix,
        max_shard_bytes=max_shard_bytes,
        overwrite=args.overwrite,
        compression=args.h5_compression,
        compression_level=args.h5_compression_level,
        store_upper=args.store_upper_triangle,
    )

    print("[config]", json.dumps(cfg, ensure_ascii=False))
    print(f"[input]  {archive}")
    print(f"[output] {out}")
    print(f"[workers] {args.workers}, mp_context={args.mp_context}, max_pending={max_pending}")

    attempted = 0
    submitted = 0
    processed = 0
    skipped_existing = 0
    failed = 0

    ctx = mp.get_context(args.mp_context)
    futures: Dict[cf.Future, Tuple[int, QM9Mol]] = {}

    def handle_done(done_futs):
        nonlocal processed, failed
        for fut in done_futs:
            global_idx, qm = futures.pop(fut)
            try:
                rec = fut.result()
                shard_path = writer.write_record(rec)
                meta = make_summary_meta(rec, shard_path)
                append_jsonl(summary_path, meta)
                processed += 1
                print(
                    f"[done] {rec['dataset_id']} idx={global_idx} "
                    f"conv={rec['converged']} niter={rec['niter']} "
                    f"E={rec['energy']:.12f} ne_err={rec['electron_error']:+.2e} "
                    f"time={rec['wall_time_sec']:.2f}s"
                )
            except Exception as exc:
                failed += 1
                err = {
                    "dataset_id": qm.dataset_id,
                    "filename": qm.filename,
                    "natm": qm.natm,
                    "global_idx": global_idx,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                append_jsonl(failed_path, err)
                print(f"[FAILED] {qm.dataset_id} idx={global_idx} {type(exc).__name__}: {exc}", file=sys.stderr)
                if args.stop_on_error:
                    raise

    try:
        with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for global_idx, qm in enumerate(iter_qm9_archive(archive)):
                if global_idx < args.start:
                    continue
                if ((global_idx - args.start) % args.stride) != 0:
                    continue
                if args.num_shards > 1 and (global_idx % args.num_shards) != args.shard_id:
                    continue
                if args.max_mols is not None and attempted >= args.max_mols:
                    break

                attempted += 1

                if qm.dataset_id in existing_ids:
                    skipped_existing += 1
                    if skipped_existing % 1000 == 0:
                        print(f"[skip] existing={skipped_existing} attempted={attempted}")
                    continue

                while len(futures) >= max_pending:
                    done, _ = cf.wait(futures.keys(), return_when=cf.FIRST_COMPLETED)
                    handle_done(done)

                futures[ex.submit(compute_one_worker, qm, cfg)] = (global_idx, qm)
                submitted += 1
                print(f"[submit] {qm.dataset_id} idx={global_idx} natm={qm.natm} pending={len(futures)}")

            while futures:
                done, _ = cf.wait(futures.keys(), return_when=cf.FIRST_COMPLETED)
                handle_done(done)
    finally:
        writer.close()

    final = {
        "attempted": attempted,
        "submitted": submitted,
        "processed": processed,
        "skipped_existing": skipped_existing,
        "failed": failed,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "run_summary.json").write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[finished]", json.dumps(final, ensure_ascii=False))


if __name__ == "__main__":
    main()
