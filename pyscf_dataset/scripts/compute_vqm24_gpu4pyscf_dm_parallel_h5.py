#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_vqm24_gpu4pyscf_dm_parallel_h5.py

Parallel batch computation of VQM24 PBE/def2-SVP density matrices with
density fitting, using GPU4PySCF by default.

This script mirrors the QM9 HDF5 parallel script, but reads VQM24 .npz files,
especially:
    vqm24/raw/DFT_uniques.npz

Main features
-------------
1. Parallel molecule processing with --workers, default 20.
2. HDF5 shard output instead of one .npz/.npy per molecule.
3. Automatic shard splitting when a shard exceeds --max-shard-gb, default 50 GB.
4. Resume support by scanning existing HDF5 shards and skipping completed IDs.
5. Robust VQM24 .npz key detection for coordinates and elements.
6. Optional automatic spin parity handling for odd-electron neutral/charged molecules.

Input
-----
Default:
    vqm24/raw/DFT_uniques.npz

Output
------
out/
  run_config.json
  run_summary.json
  summary.jsonl
  failed.jsonl
  shards/
    vqm24_pbe_def2svp_dm_part_00000.h5
    vqm24_pbe_def2svp_dm_part_00001.h5
    ...

Each HDF5 shard contains:
  /molecules/<dataset_id>/dm
  /molecules/<dataset_id>/coords
  /molecules/<dataset_id>/symbols

For open-shell UKS jobs:
  /molecules/<dataset_id>/dm is total density matrix D_alpha + D_beta.
  If --save-spin-dm is used, dm_alpha and dm_beta are also saved.

Basic usage
-----------
# Small test on GPU. Single-GPU users should usually use --workers 1 or 2.
python compute_vqm24_gpu4pyscf_dm_parallel_h5.py \
  --vqm24-npz vqm24/raw/DFT_uniques.npz \
  --out vqm24_pbe_def2svp_dm_h5 \
  --max-mols 20 \
  --workers 1

# Full dataset, resume enabled by default.
python compute_vqm24_gpu4pyscf_dm_parallel_h5.py \
  --vqm24-npz vqm24/raw/DFT_uniques.npz \
  --out vqm24_pbe_def2svp_dm_h5 \
  --workers 1 \
  --store-upper-triangle \
  --dtype float32

For CPU debugging:
python compute_vqm24_gpu4pyscf_dm_parallel_h5.py \
  --backend cpu \
  --workers 20 \
  --max-mols 20
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np


PERIODIC_TABLE = [
    "",
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
]


ELEMENT_Z = {sym: z for z, sym in enumerate(PERIODIC_TABLE) if sym}


@dataclass
class VQM24Mol:
    dataset_id: str
    filename: str
    index: int
    natm: int
    symbols: List[str]
    coords: np.ndarray
    charge: int
    spin: int
    raw_comment: str


def symbol_from_z_or_symbol(x) -> str:
    """Convert atomic number or symbol-like object to an element symbol."""
    if isinstance(x, bytes):
        x = x.decode(errors="ignore")

    if isinstance(x, str):
        s = x.strip()
        if not s:
            return ""
        if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            z = int(s)
            return PERIODIC_TABLE[z] if 0 < z < len(PERIODIC_TABLE) else ""
        # Normalize common element symbols.
        return s[0].upper() + s[1:].lower()

    try:
        z = int(x)
        return PERIODIC_TABLE[z] if 0 < z < len(PERIODIC_TABLE) else ""
    except Exception:
        return ""


def z_from_symbol(sym: str) -> int:
    return int(ELEMENT_Z.get(sym, 0))


def normalize_symbols(values: Sequence) -> List[str]:
    return [symbol_from_z_or_symbol(v) for v in values]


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


def _lower_key_map(keys: List[str]) -> Dict[str, str]:
    return {str(k).lower(): k for k in keys}


def choose_vqm24_keys(npz, coord_key: Optional[str], z_key: Optional[str], natm_key: Optional[str]):
    """Detect coordinate, element, and natom keys from a VQM24 npz file."""
    keys = list(npz.files)

    if coord_key is not None and coord_key not in keys:
        raise KeyError(f"--coord-key {coord_key!r} not found. Available keys: {keys}")
    if z_key is not None and z_key not in keys:
        raise KeyError(f"--z-key {z_key!r} not found. Available keys: {keys}")
    if natm_key is not None and natm_key not in keys:
        raise KeyError(f"--natm-key {natm_key!r} not found. Available keys: {keys}")

    lower = _lower_key_map(keys)

    def find_named(candidates: List[str]) -> Optional[str]:
        for c in candidates:
            if c in keys:
                return c
        for c in candidates:
            if c.lower() in lower:
                return lower[c.lower()]
        return None

    if coord_key is None:
        coord_key = find_named([
            "R", "r", "coords", "coord", "coordinates", "positions",
            "pos", "xyz", "geometry", "geometries", "conformation", "conformations",
        ])

    if z_key is None:
        z_key = find_named([
            "Z", "z", "atomic_numbers", "numbers", "nuclear_charges",
            "charges", "atom_types", "elements", "symbols", "species",
        ])

    if natm_key is None:
        natm_key = find_named([
            "N", "n", "natoms", "n_atoms", "num_atoms", "natom", "num_atom",
        ])

    # Shape-based coordinate detection.
    if coord_key is None:
        for k in keys:
            arr = npz[k]
            try:
                if arr.dtype == object:
                    first = np.asarray(arr[0])
                    if first.ndim == 2 and first.shape[-1] == 3:
                        coord_key = k
                        break
                elif arr.ndim >= 2 and arr.shape[-1] == 3 and np.issubdtype(arr.dtype, np.number):
                    coord_key = k
                    break
            except Exception:
                pass

    # Shape/content-based element detection.
    if z_key is None:
        for k in keys:
            if k == coord_key:
                continue
            arr = npz[k]
            try:
                if arr.dtype == object:
                    first = np.asarray(arr[0])
                    if first.ndim == 1 and len(first) > 0:
                        syms = normalize_symbols(first[:min(len(first), 10)])
                        if all(s for s in syms):
                            z_key = k
                            break
                elif arr.ndim in (1, 2) and np.issubdtype(arr.dtype, np.number):
                    vals = np.asarray(arr).ravel()
                    vals = vals[np.isfinite(vals)]
                    if vals.size > 0:
                        sample = vals[:min(vals.size, 2000)]
                        if np.nanmin(sample) >= 0 and np.nanmax(sample) <= 118:
                            # Avoid picking energy-like float arrays when possible.
                            if np.allclose(sample, np.round(sample)):
                                z_key = k
                                break
                elif arr.ndim in (1, 2) and arr.dtype.kind in ("U", "S", "O"):
                    sample = np.asarray(arr).ravel()[:20]
                    syms = normalize_symbols(sample)
                    if any(s for s in syms):
                        z_key = k
                        break
            except Exception:
                pass

    if coord_key is None or z_key is None:
        raise KeyError(
            "Could not detect VQM24 coordinate/element keys.\n"
            f"Available keys: {keys}\n"
            "Try passing --coord-key and --z-key explicitly."
        )

    return coord_key, z_key, natm_key


def _as_array(x):
    return np.asarray(x)


def _get_item(arr, i: int):
    """Get molecule i from object/3D/2D arrays."""
    if getattr(arr, "dtype", None) == object:
        return np.asarray(arr[i])
    if arr.ndim >= 3:
        return np.asarray(arr[i])
    if arr.ndim == 2:
        return np.asarray(arr[i])
    if arr.ndim == 1:
        return np.asarray(arr)
    return np.asarray(arr[i])


def _is_flat_by_natoms(coords_arr, z_arr, natm_arr) -> bool:
    if natm_arr is None:
        return False
    try:
        natms = np.asarray(natm_arr, dtype=int).reshape(-1)
        if natms.size <= 1:
            return False
        total_n = int(natms.sum())
        return (
            getattr(coords_arr, "ndim", 0) == 2
            and coords_arr.shape[-1] == 3
            and coords_arr.shape[0] >= total_n
            and np.asarray(z_arr).reshape(-1).shape[0] >= total_n
        )
    except Exception:
        return False


def _clean_symbols_coords(symbols_raw, coords_raw) -> Tuple[List[str], np.ndarray]:
    coords = np.asarray(coords_raw, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[-1] != 3:
        raise ValueError(f"Invalid coords shape: {coords.shape}")

    symbols = normalize_symbols(np.asarray(symbols_raw).reshape(-1))
    m = min(len(symbols), len(coords))
    symbols = symbols[:m]
    coords = coords[:m]

    keep = []
    for s, xyz in zip(symbols, coords):
        if not s:
            keep.append(False)
            continue
        if not np.all(np.isfinite(xyz)):
            keep.append(False)
            continue
        # Padded coordinates are often exactly zero with blank/zero symbol.
        keep.append(True)

    keep_arr = np.asarray(keep, dtype=bool)
    symbols = [s for s, k in zip(symbols, keep_arr) if k]
    coords = coords[keep_arr]

    if len(symbols) == 0:
        raise ValueError("No valid atoms after cleaning")

    return symbols, coords


def _auto_spin_from_parity(symbols: List[str], charge: int, user_spin: int, auto_spin: bool) -> int:
    if not auto_spin:
        return int(user_spin)
    nelec = sum(z_from_symbol(s) for s in symbols) - int(charge)
    if nelec % 2 == 1 and int(user_spin) == 0:
        return 1
    return int(user_spin)


def iter_vqm24_npz(
    npz_path: Path,
    *,
    coord_key: Optional[str],
    z_key: Optional[str],
    natm_key: Optional[str],
    charge: int,
    spin: int,
    auto_spin: bool,
    start: int,
    stride: int,
    num_shards: int,
    shard_id: int,
) -> Iterator[VQM24Mol]:
    """Yield VQM24Mol records from DFT_uniques.npz / DFT_all.npz-like files."""
    npz_path = Path(npz_path)
    data = np.load(npz_path, allow_pickle=True)

    coord_key, z_key, natm_key = choose_vqm24_keys(data, coord_key, z_key, natm_key)

    coords_arr = data[coord_key]
    z_arr = data[z_key]
    natm_arr = data[natm_key] if natm_key is not None else None

    flat_mode = _is_flat_by_natoms(coords_arr, z_arr, natm_arr)

    if flat_mode:
        natms = np.asarray(natm_arr, dtype=int).reshape(-1)
        offsets = np.concatenate([[0], np.cumsum(natms)])
        total = len(natms)
    elif getattr(coords_arr, "dtype", None) == object:
        total = len(coords_arr)
        offsets = None
    elif coords_arr.ndim >= 3:
        total = coords_arr.shape[0]
        offsets = None
    elif coords_arr.ndim == 2:
        # Single molecule fallback.
        total = 1
        offsets = None
    else:
        total = len(coords_arr)
        offsets = None

    raw_comment_base = (
        f"{npz_path.name}; coord_key={coord_key}; z_key={z_key}; "
        f"natm_key={natm_key}; flat_mode={flat_mode}"
    )

    for i in range(total):
        if i < start:
            continue
        if ((i - start) % stride) != 0:
            continue
        if num_shards > 1 and (i % num_shards) != shard_id:
            continue

        if flat_mode:
            a, b = int(offsets[i]), int(offsets[i + 1])
            coords_i = np.asarray(coords_arr[a:b], dtype=np.float64)
            z_i = np.asarray(z_arr).reshape(-1)[a:b]
        else:
            coords_i = _get_item(coords_arr, i)
            z_i = _get_item(z_arr, i)

            if natm_arr is not None:
                try:
                    natm = int(np.asarray(natm_arr[i]).reshape(-1)[0])
                    coords_i = np.asarray(coords_i)[:natm]
                    z_i = np.asarray(z_i).reshape(-1)[:natm]
                except Exception:
                    pass

        try:
            symbols, coords = _clean_symbols_coords(z_i, coords_i)
        except Exception as exc:
            raise ValueError(f"Failed to parse VQM24 molecule index {i}") from exc

        mol_charge = int(charge)
        mol_spin = _auto_spin_from_parity(symbols, mol_charge, int(spin), bool(auto_spin))

        yield VQM24Mol(
            dataset_id=f"vqm24_{i:06d}",
            filename=str(npz_path),
            index=int(i),
            natm=len(symbols),
            symbols=symbols,
            coords=coords,
            charge=mol_charge,
            spin=mol_spin,
            raw_comment=raw_comment_base,
        )


def build_mf(mol, cfg: dict, cycle_box: dict):
    backend = cfg["backend"]
    is_open_shell = int(mol.spin) != 0 or bool(cfg.get("force_uks", False))

    if backend == "gpu":
        try:
            from gpu4pyscf.dft import rks, uks
        except Exception as exc:
            raise RuntimeError(
                "Failed to import GPU4PySCF. Check CUDA library paths or use --backend cpu."
            ) from exc
        mf = uks.UKS(mol, xc=cfg["xc"]) if is_open_shell else rks.RKS(mol, xc=cfg["xc"])
    elif backend == "cpu":
        from pyscf import dft
        mf = dft.UKS(mol, xc=cfg["xc"]) if is_open_shell else dft.RKS(mol, xc=cfg["xc"])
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


def compute_one_worker(vq: VQM24Mol, cfg: dict) -> dict:
    if cfg.get("cuda_visible_devices"):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cfg["cuda_visible_devices"]))

    from pyscf import gto

    atoms = atom_block(vq.symbols, vq.coords)
    mol = gto.M(
        atom=atoms,
        basis=cfg["basis"],
        charge=int(vq.charge),
        spin=int(vq.spin),
        unit=cfg["unit"],
        verbose=int(cfg["verbose"]),
        cart=bool(cfg["cartesian"]),
    )

    cycle_box = {"n": 0}
    t0 = time.time()
    mf = build_mf(mol, cfg, cycle_box)
    energy = mf.kernel()
    wall_time = time.time() - t0

    dm_raw = mf.make_rdm1()
    dtype_np = np.float64 if cfg["dtype"] == "float64" else np.float32

    dm_alpha = None
    dm_beta = None
    if isinstance(dm_raw, (tuple, list)) or (hasattr(dm_raw, "shape") and len(np.shape(dm_raw)) == 3):
        dm_arr = np.asarray(to_numpy(dm_raw), dtype=dtype_np)
        if dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
            dm_alpha = np.asarray(dm_arr[0], dtype=dtype_np)
            dm_beta = np.asarray(dm_arr[1], dtype=dtype_np)
            dm = dm_alpha + dm_beta
        else:
            dm = np.asarray(dm_arr, dtype=dtype_np)
    else:
        dm = np.asarray(to_numpy(dm_raw), dtype=dtype_np)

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
        "dataset_id": vq.dataset_id,
        "filename": vq.filename,
        "index": int(vq.index),
        "natm": int(vq.natm),
        "nao": int(mol.nao_nr()),
        "nelec": int(mol.nelectron),
        "charge": int(vq.charge),
        "spin": int(vq.spin),
        "basis": cfg["basis"],
        "xc": cfg["xc"],
        "auxbasis": cfg["auxbasis"],
        "backend": cfg["backend"],
        "unit": cfg["unit"],
        "energy": energy_float,
        "converged": converged,
        "niter": None if niter is None else int(niter),
        "wall_time_sec": wall_time,
        "nelec_from_dm": nelec_from_dm,
        "electron_error": electron_error,
        "symbols": vq.symbols,
        "coords": vq.coords,
        "atom_string": atoms,
        "raw_comment": vq.raw_comment,
        "dm": dm,
        "dm_alpha": dm_alpha,
        "dm_beta": dm_beta,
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
        save_spin_dm: bool,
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
        self.save_spin_dm = save_spin_dm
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
        self.h5.attrs["format"] = "DeepHartree VQM24 density-matrix HDF5 shard"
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

    def _write_dm(self, group, name: str, dm: np.ndarray, ds_kw: dict) -> None:
        dm = np.asarray(dm)
        if self.store_upper:
            tri = np.triu_indices(dm.shape[0])
            group.create_dataset(name + "_triu", data=dm[tri], **ds_kw)
            group.attrs[name + "_shape"] = dm.shape
            group.attrs[name + "_storage"] = "upper_triangle"
        else:
            group.create_dataset(name, data=dm, **ds_kw)
            group.attrs[name + "_shape"] = dm.shape
            group.attrs[name + "_storage"] = "full"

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

        self._write_dm(g, "dm", np.asarray(rec["dm"]), ds_kw)

        if self.save_spin_dm and rec.get("dm_alpha") is not None and rec.get("dm_beta") is not None:
            self._write_dm(g, "dm_alpha", np.asarray(rec["dm_alpha"]), ds_kw)
            self._write_dm(g, "dm_beta", np.asarray(rec["dm_beta"]), ds_kw)

        g.create_dataset("coords", data=np.asarray(rec["coords"], dtype=np.float64), **ds_kw)

        str_dt = h5py.string_dtype(encoding="utf-8")
        g.create_dataset("symbols", data=np.asarray(rec["symbols"], dtype=str_dt), dtype=str_dt)

        attrs = {
            "dataset_id": rec["dataset_id"],
            "filename": rec["filename"],
            "index": rec["index"],
            "natm": rec["natm"],
            "nao": rec["nao"],
            "nelec": rec["nelec"],
            "charge": rec["charge"],
            "spin": rec["spin"],
            "basis": rec["basis"],
            "xc": rec["xc"],
            "auxbasis": "" if rec["auxbasis"] is None else rec["auxbasis"],
            "backend": rec["backend"],
            "unit": rec["unit"],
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
        "index": rec["index"],
        "natm": rec["natm"],
        "nao": rec["nao"],
        "nelec": rec["nelec"],
        "charge": rec["charge"],
        "spin": rec["spin"],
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
        description="Parallel VQM24 PBE/def2-SVP density-fitted DFT density-matrix generation with GPU4PySCF."
    )
    parser.add_argument("--vqm24-npz", default="vqm24/raw/DFT_uniques.npz",
                        help="Path to VQM24 npz file, default vqm24/raw/DFT_uniques.npz.")
    parser.add_argument("--out", default="vqm24_pbe_def2svp_dm_h5")
    parser.add_argument("--backend", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--workers", type=int, default=20,
                        help="Parallel worker processes. Default: 20. For one GPU, use 1 or 2.")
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
    parser.add_argument("--spin", type=int, default=0,
                        help="2S = Nalpha - Nbeta. Default 0. With --auto-spin, odd-electron molecules use spin=1.")
    parser.add_argument("--auto-spin", action="store_true", default=True,
                        help="Automatically set spin=1 for odd-electron systems when --spin 0. Default: enabled.")
    parser.add_argument("--no-auto-spin", dest="auto_spin", action="store_false",
                        help="Disable automatic odd-electron spin correction.")
    parser.add_argument("--force-uks", action="store_true",
                        help="Use UKS even when spin=0.")
    parser.add_argument("--unit", choices=["Angstrom", "Bohr"], default="Angstrom",
                        help="Coordinate unit in the VQM24 npz. Default: Angstrom.")
    parser.add_argument("--coord-key", default=None, help="Coordinate key in npz, e.g. R or coords.")
    parser.add_argument("--z-key", default=None, help="Atomic number/symbol key in npz, e.g. Z.")
    parser.add_argument("--natm-key", default=None, help="Number-of-atoms key in npz, if present.")
    parser.add_argument("--print-keys", action="store_true",
                        help="Print npz keys and array shapes, then exit.")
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

    parser.add_argument("--h5-prefix", default="vqm24_pbe_def2svp_dm",
                        help="HDF5 shard filename prefix.")
    parser.add_argument("--max-shard-gb", type=float, default=50.0,
                        help="Split HDF5 shard after this size. Default: 50 GB.")
    parser.add_argument("--h5-compression", choices=["none", "gzip", "lzf"], default="none",
                        help="HDF5 compression. Default: none.")
    parser.add_argument("--h5-compression-level", type=int, default=1,
                        help="gzip compression level if --h5-compression gzip. Default: 1.")
    parser.add_argument("--store-upper-triangle", action="store_true",
                        help="Store only upper triangle of symmetric density matrix to reduce size.")
    parser.add_argument("--save-spin-dm", action="store_true",
                        help="For UKS jobs, also save dm_alpha and dm_beta.")
    parser.add_argument("--cuda-visible-devices", default=None,
                        help="Optional CUDA_VISIBLE_DEVICES value set inside workers before GPU imports.")

    args = parser.parse_args()

    if args.grids_level is not None and args.grids_level < 0:
        args.grids_level = None

    npz_path = Path(args.vqm24_npz)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not npz_path.exists():
        raise FileNotFoundError(
            f"VQM24 npz not found: {npz_path}\n"
            "Download it first, e.g. python download_qm_dataset.py --dataset vqm24"
        )

    if args.print_keys:
        data = np.load(npz_path, allow_pickle=True)
        print(f"[npz] {npz_path}")
        for k in data.files:
            arr = data[k]
            print(f"  {k}: shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}")
        return

    summary_path = out / "summary.jsonl"
    failed_path = out / "failed.jsonl"
    if args.overwrite:
        for p in (summary_path, failed_path):
            if p.exists():
                p.unlink()

    max_shard_bytes = int(args.max_shard_gb * (1024 ** 3))
    max_pending = args.max_pending or max(1, args.workers * 2)

    cfg = {
        "vqm24_npz": str(npz_path),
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
        "auto_spin": args.auto_spin,
        "force_uks": args.force_uks,
        "unit": args.unit,
        "coord_key": args.coord_key,
        "z_key": args.z_key,
        "natm_key": args.natm_key,
        "dtype": args.dtype,
        "cartesian": args.cartesian,
        "verbose": args.verbose,
        "cuda_visible_devices": args.cuda_visible_devices,
        "h5_prefix": args.h5_prefix,
        "max_shard_gb": args.max_shard_gb,
        "h5_compression": args.h5_compression,
        "h5_compression_level": args.h5_compression_level,
        "store_upper_triangle": args.store_upper_triangle,
        "save_spin_dm": args.save_spin_dm,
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
        save_spin_dm=args.save_spin_dm,
    )

    print("[config]", json.dumps(cfg, ensure_ascii=False))
    print(f"[input]  {npz_path}")
    print(f"[output] {out}")
    print(f"[workers] {args.workers}, mp_context={args.mp_context}, max_pending={max_pending}")

    attempted = 0
    submitted = 0
    processed = 0
    skipped_existing = 0
    failed = 0

    ctx = mp.get_context(args.mp_context)
    futures: Dict[cf.Future, Tuple[int, VQM24Mol]] = {}

    def handle_done(done_futs):
        nonlocal processed, failed
        for fut in done_futs:
            global_idx, vq = futures.pop(fut)
            try:
                rec = fut.result()
                shard_path = writer.write_record(rec)
                meta = make_summary_meta(rec, shard_path)
                append_jsonl(summary_path, meta)
                processed += 1
                print(
                    f"[done] {rec['dataset_id']} idx={global_idx} "
                    f"natm={rec['natm']} spin={rec['spin']} "
                    f"conv={rec['converged']} niter={rec['niter']} "
                    f"E={rec['energy']:.12f} ne_err={rec['electron_error']:+.2e} "
                    f"time={rec['wall_time_sec']:.2f}s"
                )
            except Exception as exc:
                failed += 1
                err = {
                    "dataset_id": vq.dataset_id,
                    "filename": vq.filename,
                    "index": vq.index,
                    "natm": vq.natm,
                    "global_idx": global_idx,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                append_jsonl(failed_path, err)
                print(f"[FAILED] {vq.dataset_id} idx={global_idx} {type(exc).__name__}: {exc}", file=sys.stderr)
                if args.stop_on_error:
                    raise

    try:
        with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for global_idx, vq in enumerate(iter_vqm24_npz(
                npz_path,
                coord_key=args.coord_key,
                z_key=args.z_key,
                natm_key=args.natm_key,
                charge=args.charge,
                spin=args.spin,
                auto_spin=args.auto_spin,
                start=args.start,
                stride=args.stride,
                num_shards=args.num_shards,
                shard_id=args.shard_id,
            )):
                if args.max_mols is not None and attempted >= args.max_mols:
                    break

                attempted += 1

                if vq.dataset_id in existing_ids:
                    skipped_existing += 1
                    if skipped_existing % 1000 == 0:
                        print(f"[skip] existing={skipped_existing} attempted={attempted}")
                    continue

                while len(futures) >= max_pending:
                    done, _ = cf.wait(futures.keys(), return_when=cf.FIRST_COMPLETED)
                    handle_done(done)

                futures[ex.submit(compute_one_worker, vq, cfg)] = (global_idx, vq)
                submitted += 1
                print(f"[submit] {vq.dataset_id} idx={global_idx} natm={vq.natm} spin={vq.spin} pending={len(futures)}")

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
