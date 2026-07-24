#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_oe62_mediatum_gpu4pyscf_dm_parallel_h5.py

Simplified OE62 density-matrix generation script for the downloaded archive:

    oe62/raw/OE62_mediatum_download.zip

This version is intentionally specialized for the OE62 zip/JSON format that is
handled by sample_datasets_to_gjf.py.  It reads molecules from JSON files inside
OE62_mediatum_download.zip, runs PBE/def2-SVP density-fitted DFT with GPU4PySCF
(or CPU PySCF), and stores density matrices in HDF5 shards.

Output layout
-------------
out/
  run_config.json
  run_summary.json
  summary.jsonl
  failed.jsonl
  shards/
    oe62_pbe_def2svp_dm_part_00000.h5
    oe62_pbe_def2svp_dm_part_00001.h5
    ...

Each molecule group contains:
  /molecules/<dataset_id>/dm
  /molecules/<dataset_id>/coords
  /molecules/<dataset_id>/symbols

Basic usage
-----------
# Inspect the zip and JSON members first.
python compute_oe62_mediatum_gpu4pyscf_dm_parallel_h5.py \
  --oe62-zip oe62/raw/OE62_mediatum_download.zip \
  --print-keys

# Small GPU test.
python compute_oe62_mediatum_gpu4pyscf_dm_parallel_h5.py \
  --oe62-zip oe62/raw/OE62_mediatum_download.zip \
  --out oe62_pbe_def2svp_dm_h5 \
  --backend gpu \
  --workers 1 \
  --max-mols 20 \
  --store-upper-triangle \


# Select only one JSON member in the zip, e.g. df_5k.json.
python compute_oe62_mediatum_gpu4pyscf_dm_parallel_h5.py \
  --json-member df_5k.json \
  --max-mols 100
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import hashlib
import io
import json
import multiprocessing as mp
import os
import re
import sys
import time
import zipfile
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
H5_SCHEMA_VERSION = 2
STRUCTURE_PARSER_VERSION = "oe62_xyz_v2_preserve_comment"


def calculation_signature(cfg: dict) -> str:
    """Hash settings that must not be mixed in one resumable output set."""
    keys = (
        "backend", "basis", "ecp", "xc", "auxbasis", "grids_level",
        "conv_tol", "max_cycle", "charge", "spin", "auto_spin", "force_uks",
        "unit", "dtype", "cartesian", "store_upper_triangle", "save_spin_dm",
    )
    payload = {key: cfg.get(key) for key in keys}
    payload["structure_parser_version"] = STRUCTURE_PARSER_VERSION
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class OE62Mol:
    dataset_id: str
    filename: str
    json_member: str
    index: int
    natm: int
    symbols: List[str]
    coords: np.ndarray
    charge: int
    spin: int
    raw_comment: str


def symbol_from_z_or_symbol(x) -> str:
    if isinstance(x, bytes):
        x = x.decode(errors="ignore")
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return ""
        if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            z = int(s)
            return PERIODIC_TABLE[z] if 0 < z < len(PERIODIC_TABLE) else ""
        s = s[0].upper() + s[1:].lower()
        return s if s in ELEMENT_Z else ""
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


def _safe_id(text: str, fallback: str) -> str:
    s = str(text).strip() if text is not None else ""
    if not s:
        s = fallback
    s = re.sub(r"[^A-Za-z0-9_.+-]+", "_", s)
    return s[:120] if s else fallback


def _candidate_row_id(row: dict, fallback: str) -> str:
    if not isinstance(row, dict):
        return fallback
    for key in [
        "_index", "id", "ID", "name", "Name", "mol_id", "molecule_id", "molecule",
        "csd_code", "CSD_code", "refcode", "REFCODE", "identifier", "uid",
    ]:
        if key in row and row[key] not in (None, ""):
            return _safe_id(row[key], fallback)
    return fallback


def _looks_like_xyz_string(s: str) -> bool:
    if not isinstance(s, str) or "\n" not in s:
        return False
    return bool(re.search(r"(?m)^\s*[A-Z][a-z]?\s+[-+0-9*.DEde]+\s+[-+0-9*.DEde]+\s+[-+0-9*.DEde]+", s))


def _parse_float(x: str) -> float:
    return float(str(x).strip().replace("*^", "e").replace("D", "E").replace("d", "e"))


def _parse_xyz_text(text: str) -> Optional[Tuple[List[str], np.ndarray]]:
    # Keep physical line positions until after the optional XYZ header has
    # been handled.  The second line is a comment and is often blank; removing
    # it before applying the standard two-line header offset drops atom 1.
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    first = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    if first is None:
        return None

    natm = None
    try:
        natm = int(lines[first].strip().split()[0])
        atom_lines = lines[first + 2:first + 2 + natm]
    except Exception:
        atom_lines = lines[first:]

    symbols, coords = [], []
    for ln in atom_lines:
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 4:
            continue
        sym = symbol_from_z_or_symbol(parts[0])
        if not sym:
            continue
        try:
            xyz = [_parse_float(parts[1]), _parse_float(parts[2]), _parse_float(parts[3])]
        except Exception:
            continue
        symbols.append(sym)
        coords.append(xyz)

    if natm is not None and len(symbols) != natm:
        raise ValueError(
            f"XYZ atom-count mismatch: declared={natm}, parsed={len(symbols)}"
        )
    if len(symbols) == 0:
        return None
    return symbols, np.asarray(coords, dtype=np.float64)


def _looks_like_coord_array(obj) -> bool:
    try:
        arr = np.asarray(obj, dtype=float)
    except Exception:
        return False
    return arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] > 0 and np.all(np.isfinite(arr))


def _looks_like_atomic_numbers(obj) -> bool:
    try:
        arr = np.asarray(obj).reshape(-1)
    except Exception:
        return False
    if arr.size == 0 or arr.size > 500:
        return False
    try:
        vals = np.asarray(arr, dtype=int)
    except Exception:
        return False
    return bool(np.all(vals > 0) and np.all(vals < len(PERIODIC_TABLE)))


def _looks_like_symbols(obj) -> bool:
    if not isinstance(obj, (list, tuple, np.ndarray)):
        return False
    try:
        arr = list(np.asarray(obj).reshape(-1))
    except Exception:
        return False
    if len(arr) == 0 or len(arr) > 500:
        return False
    syms = normalize_symbols(arr)
    return all(s for s in syms)


def _array_pair_to_structure(symbols_obj, coords_obj) -> Optional[Tuple[List[str], np.ndarray]]:
    try:
        coords = np.asarray(coords_obj, dtype=np.float64)
    except Exception:
        return None
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) == 0:
        return None
    try:
        syms = normalize_symbols(np.asarray(symbols_obj).reshape(-1))
    except Exception:
        try:
            syms = normalize_symbols(symbols_obj)
        except Exception:
            return None
    m = min(len(syms), len(coords))
    syms = syms[:m]
    coords = coords[:m]
    keep = np.asarray([bool(s) and np.all(np.isfinite(r)) for s, r in zip(syms, coords)], dtype=bool)
    if keep.sum() == 0:
        return None
    return [s for s, k in zip(syms, keep) if k], coords[keep]


def _atom_dict_list_to_structure(obj) -> Optional[Tuple[List[str], np.ndarray]]:
    if not isinstance(obj, list) or len(obj) == 0 or len(obj) > 500:
        return None
    if not all(isinstance(x, dict) for x in obj[:min(len(obj), 20)]):
        return None
    symbols, coords = [], []
    for atom in obj:
        if not isinstance(atom, dict):
            return None
        lower = {str(k).lower(): k for k in atom.keys()}
        sym_val = None
        for name in ["symbol", "element", "species", "atom", "label"]:
            if name in lower:
                sym_val = atom[lower[name]]
                break
        if sym_val is None:
            for name in ["z", "number", "atomic_number", "atomic_numbers"]:
                if name in lower:
                    sym_val = atom[lower[name]]
                    break
        sym = symbol_from_z_or_symbol(sym_val)
        if not sym:
            return None
        if all(k in lower for k in ["x", "y", "z"]):
            try:
                xyz = [float(atom[lower["x"]]), float(atom[lower["y"]]), float(atom[lower["z"]])]
            except Exception:
                return None
        elif "position" in lower:
            try:
                xyz = list(np.asarray(atom[lower["position"]], dtype=float).reshape(-1)[:3])
            except Exception:
                return None
        elif "positions" in lower:
            try:
                xyz = list(np.asarray(atom[lower["positions"]], dtype=float).reshape(-1)[:3])
            except Exception:
                return None
        else:
            return None
        symbols.append(sym)
        coords.append(xyz)
    return symbols, np.asarray(coords, dtype=np.float64)


def _iter_nested_items(obj, path: str = "root", max_nodes: int = 20000):
    stack = [(path, obj)]
    seen = 0
    while stack and seen < max_nodes:
        p, x = stack.pop()
        seen += 1
        yield p, x
        if isinstance(x, dict):
            for k, v in reversed(list(x.items())):
                stack.append((f"{p}.{k}", v))
        elif isinstance(x, (list, tuple)) and len(x) <= 1000:
            for i, v in reversed(list(enumerate(x[:300]))):
                stack.append((f"{p}[{i}]", v))


def _row_to_structure(row) -> Optional[Tuple[List[str], np.ndarray, str]]:
    # 1. XYZ-like string anywhere.
    for path, val in _iter_nested_items(row, max_nodes=8000):
        if isinstance(val, str) and _looks_like_xyz_string(val):
            parsed = _parse_xyz_text(val)
            if parsed is not None and len(parsed[0]) >= 1:
                return parsed[0], parsed[1], path

    # 2. Atom-list dicts anywhere.
    for path, val in _iter_nested_items(row, max_nodes=8000):
        parsed = _atom_dict_list_to_structure(val)
        if parsed is not None:
            return parsed[0], parsed[1], path

    # 3. Dict with named positions + symbols/numbers.
    coord_names = ["positions", "position", "coords", "coordinates", "coord", "xyz", "geometry", "r"]
    number_names = ["numbers", "atomic_numbers", "atomic_number", "z", "Z", "nuclear_charges"]
    symbol_names = ["symbols", "chemical_symbols", "elements", "element", "species"]
    for path, val in _iter_nested_items(row, max_nodes=8000):
        if not isinstance(val, dict):
            continue
        lower_map = {str(k).lower(): k for k in val.keys()}
        ckey = next((lower_map[n.lower()] for n in coord_names if n.lower() in lower_map), None)
        skey = next((lower_map[n.lower()] for n in symbol_names if n.lower() in lower_map), None)
        nkey = next((lower_map[n.lower()] for n in number_names if n.lower() in lower_map), None)
        if ckey is not None and skey is not None:
            parsed = _array_pair_to_structure(val[skey], val[ckey])
            if parsed is not None:
                return parsed[0], parsed[1], f"{path}.{skey}+{ckey}"
        if ckey is not None and nkey is not None:
            parsed = _array_pair_to_structure(val[nkey], val[ckey])
            if parsed is not None:
                return parsed[0], parsed[1], f"{path}.{nkey}+{ckey}"

    # 4. Any coordinate-looking array paired with same-length symbols/numbers anywhere in row.
    coords_candidates = []
    symbol_candidates = []
    number_candidates = []
    for path, val in _iter_nested_items(row, max_nodes=12000):
        if _looks_like_coord_array(val):
            coords_candidates.append((path, val))
        elif _looks_like_symbols(val):
            symbol_candidates.append((path, val))
        elif _looks_like_atomic_numbers(val):
            number_candidates.append((path, val))

    for cpath, cval in coords_candidates:
        clen = np.asarray(cval).shape[0]
        for spath, sval in symbol_candidates:
            try:
                if len(np.asarray(sval).reshape(-1)) == clen:
                    parsed = _array_pair_to_structure(sval, cval)
                    if parsed is not None:
                        return parsed[0], parsed[1], f"{spath}+{cpath}"
            except Exception:
                pass
        for npath, nval in number_candidates:
            try:
                if len(np.asarray(nval).reshape(-1)) == clen:
                    parsed = _array_pair_to_structure(nval, cval)
                    if parsed is not None:
                        return parsed[0], parsed[1], f"{npath}+{cpath}"
            except Exception:
                pass
    return None


def _flatten_json_rows(obj, max_rows: Optional[int] = None) -> Iterator[dict]:
    """Yield row dictionaries from common pandas JSON orientations."""
    count = 0

    def emit(row):
        nonlocal count
        if max_rows is not None and count >= max_rows:
            return False
        count += 1
        return row

    # pandas orient='split'
    if isinstance(obj, dict) and {"columns", "data"}.issubset(obj.keys()):
        cols = obj.get("columns")
        data = obj.get("data")
        index = obj.get("index")
        if isinstance(cols, list) and isinstance(data, list):
            for i, row in enumerate(data):
                if max_rows is not None and count >= max_rows:
                    return
                if isinstance(row, list):
                    d = {str(c): v for c, v in zip(cols, row)}
                    if isinstance(index, list) and i < len(index):
                        d["_index"] = index[i]
                    out = emit(d)
                    if out is not False:
                        yield out
            return

    # records: [{...}, {...}]
    if isinstance(obj, list):
        for row in obj:
            if max_rows is not None and count >= max_rows:
                return
            if isinstance(row, dict):
                out = emit(row)
                if out is not False:
                    yield out
        return

    if isinstance(obj, dict):
        values = list(obj.values())
        keys = list(obj.keys())
        if values and all(isinstance(v, dict) for v in values[:min(len(values), 50)]):
            # Try columns orientation first: {column: {row_id: value}}
            row_ids = []
            for v in values:
                row_ids.extend(list(v.keys())[:100000])
            seen = set()
            ordered_ids = []
            for rid in row_ids:
                if rid not in seen:
                    seen.add(rid)
                    ordered_ids.append(rid)
            for rid in ordered_ids:
                if max_rows is not None and count >= max_rows:
                    return
                row = {str(k): obj[k].get(rid) for k in keys if isinstance(obj.get(k), dict) and rid in obj[k]}
                row["_index"] = rid
                # Only yield if it looks structure-bearing or has several columns.
                out = emit(row)
                if out is not False:
                    yield out
            return

        # Single row dict fallback.
        out = emit(obj)
        if out is not False:
            yield out
        return


def _read_json_from_zip(zf: zipfile.ZipFile, member: str):
    data = zf.read(member)
    text = data.decode("utf-8", errors="replace")
    return json.loads(text)


def list_oe62_zip(oe62_zip: Path, max_rows: int = 3) -> None:
    with zipfile.ZipFile(oe62_zip, "r") as zf:
        names = sorted([n for n in zf.namelist() if not n.endswith("/")])
        print(f"[zip] {oe62_zip}")
        print(f"[zip] {len(names)} files")
        for name in names:
            info = zf.getinfo(name)
            print(f"  {name}  size={info.file_size}")
        json_members = [n for n in names if n.lower().endswith(".json")]
        print(f"[json] {len(json_members)} json members")
        for member in json_members:
            print(f"\n[json-member] {member}")
            try:
                obj = _read_json_from_zip(zf, member)
                print(f"  top_type={type(obj).__name__}")
                if isinstance(obj, dict):
                    print(f"  top_keys={list(obj.keys())[:20]}")
                rows = []
                for row in _flatten_json_rows(obj, max_rows=max_rows):
                    rows.append(row)
                print(f"  sample_rows={len(rows)}")
                for i, row in enumerate(rows):
                    if isinstance(row, dict):
                        print(f"    row {i} keys={list(row.keys())[:30]}")
                        parsed = _row_to_structure(row)
                        if parsed is not None:
                            syms, coords, src = parsed
                            print(f"      parsed natm={len(syms)} first={syms[:5]} source={src}")
                        else:
                            print("      parsed=<failed>")
            except Exception as exc:
                print(f"  [failed] {type(exc).__name__}: {exc}")


def _auto_spin_from_parity(symbols: List[str], charge: int, user_spin: int, auto_spin: bool) -> int:
    if not auto_spin:
        return int(user_spin)
    nelec = sum(z_from_symbol(s) for s in symbols) - int(charge)
    if nelec % 2 == 1 and int(user_spin) == 0:
        return 1
    return int(user_spin)


def iter_oe62_zip(
    oe62_zip: Path,
    *,
    json_member: Optional[str],
    charge: int,
    spin: int,
    auto_spin: bool,
    start: int,
    stride: int,
    num_shards: int,
    shard_id: int,
) -> Iterator[OE62Mol]:
    oe62_zip = Path(oe62_zip)
    with zipfile.ZipFile(oe62_zip, "r") as zf:
        all_names = sorted([n for n in zf.namelist() if not n.endswith("/")])
        if json_member is not None:
            candidates = [n for n in all_names if n == json_member or Path(n).name == json_member]
            if not candidates:
                raise FileNotFoundError(f"JSON member {json_member!r} not found in {oe62_zip}")
            members = candidates
        else:
            members = [n for n in all_names if n.lower().endswith(".json")]
            # df_31k and df_5k are overlapping subsets of df_62k.  Processing
            # all JSON members would silently recompute those molecules under
            # different generated IDs, so default to the full set only.
            full_members = [n for n in members if Path(n).name == "df_62k.json"]
            if full_members:
                members = [sorted(full_members)[0]]
            else:
                members = sorted(members)
        if not members:
            raise FileNotFoundError(f"No .json files found in {oe62_zip}")

        global_row = -1
        emitted = 0
        for member in members:
            obj = _read_json_from_zip(zf, member)
            for row_i, row in enumerate(_flatten_json_rows(obj)):
                global_row += 1
                if global_row < start:
                    continue
                if ((global_row - start) % stride) != 0:
                    continue
                if num_shards > 1 and (global_row % num_shards) != shard_id:
                    continue
                parsed = _row_to_structure(row)
                if parsed is None:
                    continue
                symbols, coords, source_path = parsed
                if len(symbols) == 0:
                    continue
                if isinstance(row, dict) and row.get("number_of_atoms") not in (None, ""):
                    try:
                        declared_natm = int(row["number_of_atoms"])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Invalid number_of_atoms in {member} row {row_i}: "
                            f"{row['number_of_atoms']!r}"
                        ) from exc
                    if len(symbols) != declared_natm:
                        raise ValueError(
                            f"OE62 atom-count mismatch in {member} row {row_i}: "
                            f"declared={declared_natm}, parsed={len(symbols)}"
                        )
                row_id = _candidate_row_id(row, f"row_{global_row:06d}") if isinstance(row, dict) else f"row_{global_row:06d}"
                dataset_id = _safe_id(f"oe62_{global_row:06d}_{row_id}", f"oe62_{global_row:06d}")
                mol_spin = _auto_spin_from_parity(symbols, int(charge), int(spin), bool(auto_spin))
                yield OE62Mol(
                    dataset_id=dataset_id,
                    filename=str(oe62_zip),
                    json_member=member,
                    index=int(global_row),
                    natm=len(symbols),
                    symbols=symbols,
                    coords=np.asarray(coords, dtype=np.float64),
                    charge=int(charge),
                    spin=int(mol_spin),
                    raw_comment=f"member={member}; row_i={row_i}; source={source_path}",
                )
                emitted += 1


def build_mf(mol, cfg: dict, cycle_box: dict):
    backend = cfg["backend"]
    is_open_shell = int(mol.spin) != 0 or bool(cfg.get("force_uks", False))

    if backend == "gpu":
        try:
            from gpu4pyscf.dft import rks, uks
        except Exception as exc:
            raise RuntimeError("Failed to import GPU4PySCF. Use --backend cpu to debug.") from exc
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

    attach_cycle_counter(mf, cycle_box)
    return mf


def attach_cycle_counter(mf, cycle_box: dict, *, chain_existing: bool = True):
    """Attach a stage-local SCF macro-iteration counter.

    First-order SCF callbacks expose ``cycle`` while Newton/SOSCF callbacks
    expose ``imacro`` and invoke the callback once more after the loop.  Using
    max(index + 1) handles both APIs without double-counting the final call.
    """
    old_callback = getattr(mf, "callback", None) if chain_existing else None

    def _callback(envs):
        try:
            if isinstance(envs, dict) and envs.get("imacro") is not None:
                ncycle = int(envs["imacro"]) + 1
                cycle_box["n"] = max(int(cycle_box.get("n", 0)), ncycle)
            elif isinstance(envs, dict) and envs.get("cycle") is not None:
                ncycle = int(envs["cycle"]) + 1
                cycle_box["n"] = max(int(cycle_box.get("n", 0)), ncycle)
            else:
                cycle_box["n"] = int(cycle_box.get("n", 0)) + 1
        except Exception:
            pass
        if old_callback is not None:
            return old_callback(envs)

    mf.callback = _callback
    return mf


def compute_one_worker(om: OE62Mol, cfg: dict) -> dict:
    if cfg.get("cuda_visible_devices"):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cfg["cuda_visible_devices"]))

    from pyscf import gto

    atoms = atom_block(om.symbols, om.coords)
    ecp_setting = cfg.get("ecp", "auto")
    if isinstance(ecp_setting, str) and ecp_setting.lower() == "auto":
        ecp_name = str(cfg["basis"])
    elif ecp_setting in (None, "", "none", "None"):
        ecp_name = None
    else:
        ecp_name = str(ecp_setting)
    ecp_elements = sorted({s for s in om.symbols if z_from_symbol(s) > 36})
    ecp = {s: ecp_name for s in ecp_elements} if ecp_name and ecp_elements else None

    mol = gto.M(
        atom=atoms,
        basis=cfg["basis"],
        ecp=ecp,
        charge=int(om.charge),
        spin=int(om.spin),
        unit=cfg["unit"],
        verbose=int(cfg["verbose"]),
        cart=bool(cfg["cartesian"]),
    )

    initial_cycle_box = {"n": 0}
    t0 = time.time()
    mf = build_mf(mol, cfg, initial_cycle_box)
    energy = mf.kernel()
    initial_converged = bool(getattr(mf, "converged", False))
    initial_niter = get_scf_cycles(mf)
    if initial_niter is None and initial_cycle_box.get("n", 0) > 0:
        initial_niter = int(initial_cycle_box["n"])

    newton_used = False
    newton_niter = None
    if not initial_converged:
        # Continue from the density obtained by the first-order SCF run using
        # PySCF/GPU4PySCF's second-order augmented-Hessian Newton solver.
        dm0 = mf.make_rdm1()
        mf = mf.newton()
        mf.conv_tol = float(cfg["conv_tol"])
        mf.max_cycle = int(cfg["max_cycle"])
        newton_cycle_box = {"n": 0}
        # The Newton wrapper copies the first-order object's ``cycles`` value,
        # so get_scf_cycles(mf) would report the stale first-stage count.
        attach_cycle_counter(mf, newton_cycle_box, chain_existing=False)
        energy = mf.kernel(dm0=dm0)
        newton_used = True
        if newton_cycle_box.get("n", 0) > 0:
            newton_niter = int(newton_cycle_box["n"])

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
    if initial_niter is None or (newton_used and newton_niter is None):
        niter = None
    else:
        niter = int(initial_niter) + (int(newton_niter) if newton_used else 0)

    S = mol.intor("int1e_ovlp")
    nelec_from_dm = float(np.einsum("ij,ji->", dm.astype(np.float64, copy=False), S))
    electron_error = nelec_from_dm - float(mol.nelectron)

    rec = {
        "dataset_id": om.dataset_id,
        "filename": om.filename,
        "json_member": om.json_member,
        "index": int(om.index),
        "natm": int(om.natm),
        "nao": int(mol.nao_nr()),
        "nelec": int(mol.nelectron),
        "charge": int(om.charge),
        "spin": int(om.spin),
        "basis": cfg["basis"],
        "ecp": "" if ecp_name is None else ecp_name,
        "ecp_elements": ecp_elements,
        "xc": cfg["xc"],
        "auxbasis": cfg["auxbasis"],
        "backend": cfg["backend"],
        "unit": cfg["unit"],
        "energy": energy_float,
        "converged": converged,
        "niter": None if niter is None else int(niter),
        "initial_converged": initial_converged,
        "initial_niter": None if initial_niter is None else int(initial_niter),
        "newton_used": newton_used,
        "newton_niter": None if newton_niter is None else int(newton_niter),
        "wall_time_sec": wall_time,
        "nelec_from_dm": nelec_from_dm,
        "electron_error": electron_error,
        "symbols": om.symbols,
        "coords": om.coords,
        "atom_string": atoms,
        "raw_comment": om.raw_comment,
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
        calculation_signature: str,
    ):
        try:
            import h5py  # noqa: F401
        except Exception as exc:
            raise RuntimeError("h5py is required. Install with: pip install h5py") from exc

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
        self.calculation_signature = str(calculation_signature)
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
        root = self.h5.require_group("molecules")
        # Remove abandoned transaction groups from an interrupted write.
        for name in list(root.keys()):
            if name.startswith("__tmp__"):
                del root[name]
        self.h5.attrs["format"] = "DeepHartree OE62 density-matrix HDF5 shard"
        self.h5.attrs["schema_version"] = H5_SCHEMA_VERSION
        self.h5.attrs["structure_parser_version"] = STRUCTURE_PARSER_VERSION
        self.h5.attrs["calculation_signature"] = self.calculation_signature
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

        tmp_id = f"__tmp__{mol_id}"
        if tmp_id in root:
            del root[tmp_id]
        written_path = str(self.current_path)
        g = root.create_group(tmp_id)
        try:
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
                "json_member": rec["json_member"],
                "index": rec["index"],
                "natm": rec["natm"],
                "nao": rec["nao"],
                "nelec": rec["nelec"],
                "charge": rec["charge"],
                "spin": rec["spin"],
                "basis": rec["basis"],
                "ecp": rec["ecp"],
                "ecp_elements": ",".join(rec["ecp_elements"]),
                "xc": rec["xc"],
                "auxbasis": "" if rec["auxbasis"] is None else rec["auxbasis"],
                "backend": rec["backend"],
                "unit": rec["unit"],
                "energy": rec["energy"],
                "converged": rec["converged"],
                "niter": -1 if rec["niter"] is None else rec["niter"],
                "initial_converged": rec["initial_converged"],
                "initial_niter": -1 if rec["initial_niter"] is None else rec["initial_niter"],
                "newton_used": rec["newton_used"],
                "newton_niter": -1 if rec["newton_niter"] is None else rec["newton_niter"],
                "wall_time_sec": rec["wall_time_sec"],
                "nelec_from_dm": rec["nelec_from_dm"],
                "electron_error": rec["electron_error"],
                "atom_string": rec["atom_string"],
                "raw_comment": rec["raw_comment"],
                "write_complete": True,
            }
            for k, v in attrs.items():
                g.attrs[k] = v
            self.h5.flush()
            root.move(tmp_id, mol_id)
            self.h5.flush()
        except Exception:
            if tmp_id in root:
                del root[tmp_id]
                self.h5.flush()
            raise

        if self.current_path.stat().st_size >= self.max_shard_bytes:
            self.index += 1
            self._open_current()
        return written_path

    def close(self) -> None:
        if self.h5 is not None:
            self.h5.flush()
            self.h5.close()
            self.h5 = None


def scan_existing_ids(out: Path, prefix: str, expected_signature: str) -> Set[str]:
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
                    root = h5["molecules"]
                    shard_ids = {name for name in root.keys() if not name.startswith("__tmp__")}
                    parser_version = h5.attrs.get("structure_parser_version", "")
                    if shard_ids and parser_version != STRUCTURE_PARSER_VERSION:
                        raise RuntimeError(
                            f"Existing shard {p} was created with an incompatible or unknown "
                            "OE62 structure parser. Its molecules may be missing the first XYZ "
                            "atom. Use --overwrite or a new --out directory."
                        )
                    shard_signature = h5.attrs.get("calculation_signature", "")
                    if shard_ids and shard_signature != expected_signature:
                        raise RuntimeError(
                            f"Existing shard {p} was created with different calculation "
                            "settings. Refusing to mix basis/XC/charge/spin/storage settings; "
                            "use --overwrite or a new --out directory."
                        )
                    for mol_id in shard_ids:
                        group = root[mol_id]
                        if not bool(group.attrs.get("write_complete", False)):
                            raise RuntimeError(
                                f"Existing molecule group {mol_id!r} in {p} is incomplete. "
                                "Use --overwrite or repair/remove the affected output."
                            )
                        if not bool(group.attrs.get("converged", False)):
                            raise RuntimeError(
                                f"Existing molecule group {mol_id!r} in {p} is not converged. "
                                "Use --overwrite so it can be recomputed."
                            )
                    ids.update(shard_ids)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Failed to validate existing HDF5 shard {p}: {exc}") from exc
    return ids


def make_summary_meta(rec: dict, shard_path: str) -> dict:
    return {
        "dataset_id": rec["dataset_id"],
        "filename": rec["filename"],
        "json_member": rec["json_member"],
        "index": rec["index"],
        "natm": rec["natm"],
        "nao": rec["nao"],
        "nelec": rec["nelec"],
        "charge": rec["charge"],
        "spin": rec["spin"],
        "energy": rec["energy"],
        "converged": rec["converged"],
        "niter": rec["niter"],
        "initial_converged": rec["initial_converged"],
        "initial_niter": rec["initial_niter"],
        "newton_used": rec["newton_used"],
        "newton_niter": rec["newton_niter"],
        "wall_time_sec": rec["wall_time_sec"],
        "nelec_from_dm": rec["nelec_from_dm"],
        "electron_error": rec["electron_error"],
        "shard": shard_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute OE62 PBE/def2-SVP density matrices from OE62_mediatum_download.zip."
    )
    parser.add_argument("--oe62-zip", default="oe62/raw/OE62_mediatum_download.zip",
                        help="Path to OE62_mediatum_download.zip.")
    parser.add_argument("--json-member", default=None,
                        help="Optional JSON member inside the zip, e.g. df_5k.json or df_62k.json.")
    parser.add_argument("--print-keys", action="store_true",
                        help="Print zip members and sample JSON parse info, then exit.")
    parser.add_argument("--out", default="oe62_pbe_def2svp_dm_h5")
    parser.add_argument("--backend", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel worker processes. Default 1. For one GPU, usually use 1 or 2.")
    parser.add_argument("--max-pending", type=int, default=None)
    parser.add_argument("--mp-context", choices=["spawn", "fork", "forkserver"], default="spawn")
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument(
        "--ecp", default="auto",
        help="ECP for elements beyond Kr. 'auto' uses the basis name; 'none' disables ECP. Default: auto.",
    )
    parser.add_argument("--xc", default="PBE")
    parser.add_argument("--auxbasis", default=None)
    parser.add_argument("--grids-level", type=int, default=3)
    parser.add_argument("--conv-tol", type=float, default=1e-9)
    parser.add_argument(
        "--max-cycle", type=int, default=30,
        help="Maximum cycles for each SCF stage. Unconverged first-order SCF runs continue with Newton. Default: 30.",
    )
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--spin", type=int, default=0,
                        help="2S = Nalpha - Nbeta. With --auto-spin, odd-electron molecules use spin=1.")
    parser.add_argument(
        "--auto-spin", action="store_true", default=False,
        help="Opt in to spin=1 for odd-electron structures. OE62 is closed-shell, so the default is disabled.",
    )
    parser.add_argument("--no-auto-spin", dest="auto_spin", action="store_false")
    parser.add_argument("--force-uks", action="store_true")
    parser.add_argument("--unit", choices=["Angstrom", "Bohr"], default="Angstrom")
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
    parser.add_argument("--h5-prefix", default="oe62_pbe_def2svp_dm")
    parser.add_argument("--max-shard-gb", type=float, default=50.0)
    parser.add_argument("--h5-compression", choices=["none", "gzip", "lzf"], default="none")
    parser.add_argument("--h5-compression-level", type=int, default=1)
    parser.add_argument("--store-upper-triangle", action="store_true")
    parser.add_argument("--save-spin-dm", action="store_true")
    parser.add_argument("--cuda-visible-devices", default=None)

    args = parser.parse_args()
    if args.grids_level is not None and args.grids_level < 0:
        args.grids_level = None

    zip_path = Path(args.oe62_zip)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        raise FileNotFoundError(f"OE62 zip not found: {zip_path}")

    if args.print_keys:
        list_oe62_zip(zip_path)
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
        "oe62_zip": str(zip_path),
        "json_member": args.json_member,
        "out": str(out),
        "backend": args.backend,
        "workers": args.workers,
        "basis": args.basis,
        "ecp": args.ecp,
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
    cfg["calculation_signature"] = calculation_signature(cfg)
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    existing_ids = set()
    if not args.overwrite:
        existing_ids = scan_existing_ids(out, args.h5_prefix, cfg["calculation_signature"])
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
        calculation_signature=cfg["calculation_signature"],
    )

    print("[config]", json.dumps(cfg, ensure_ascii=False))
    print(f"[input]  {zip_path}")
    print(f"[output] {out}")
    print(f"[workers] {args.workers}, mp_context={args.mp_context}, max_pending={max_pending}")

    attempted = 0
    submitted = 0
    processed = 0
    skipped_existing = 0
    failed = 0

    ctx = mp.get_context(args.mp_context)
    futures: Dict[cf.Future, Tuple[int, OE62Mol]] = {}

    def handle_done(done_futs):
        nonlocal processed, failed
        for fut in done_futs:
            global_idx, om = futures.pop(fut)
            try:
                rec = fut.result()
                if not rec["converged"]:
                    err = {
                        "dataset_id": rec["dataset_id"],
                        "filename": rec["filename"],
                        "json_member": rec["json_member"],
                        "index": rec["index"],
                        "natm": rec["natm"],
                        "global_idx": global_idx,
                        "error_type": "SCFNotConverged",
                        "error": "First-order SCF and Newton fallback did not converge",
                        "energy": rec["energy"],
                        "initial_niter": rec["initial_niter"],
                        "newton_used": rec["newton_used"],
                        "newton_niter": rec["newton_niter"],
                        "niter": rec["niter"],
                    }
                    if args.stop_on_error:
                        raise RuntimeError(err["error"])
                    failed += 1
                    append_jsonl(failed_path, err)
                    print(
                        f"[UNCONVERGED] {rec['dataset_id']} idx={global_idx} "
                        f"initial_niter={rec['initial_niter']} "
                        f"newton_niter={rec['newton_niter']}",
                        file=sys.stderr,
                    )
                    continue
                shard_path = writer.write_record(rec)
                meta = make_summary_meta(rec, shard_path)
                append_jsonl(summary_path, meta)
                processed += 1
                print(
                    f"[done] {rec['dataset_id']} idx={global_idx} "
                    f"natm={rec['natm']} spin={rec['spin']} "
                    f"conv={rec['converged']} niter={rec['niter']} "
                    f"newton={rec['newton_used']} newton_niter={rec['newton_niter']} "
                    f"E={rec['energy']:.12f} ne_err={rec['electron_error']:+.2e} "
                    f"time={rec['wall_time_sec']:.2f}s"
                )
            except Exception as exc:
                failed += 1
                err = {
                    "dataset_id": om.dataset_id,
                    "filename": om.filename,
                    "json_member": om.json_member,
                    "index": om.index,
                    "natm": om.natm,
                    "global_idx": global_idx,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                append_jsonl(failed_path, err)
                print(f"[FAILED] {om.dataset_id} idx={global_idx} {type(exc).__name__}: {exc}", file=sys.stderr)
                if args.stop_on_error:
                    raise

    try:
        with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for global_idx, om in enumerate(iter_oe62_zip(
                zip_path,
                json_member=args.json_member,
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
                if om.dataset_id in existing_ids:
                    skipped_existing += 1
                    if skipped_existing % 1000 == 0:
                        print(f"[skip] existing={skipped_existing} attempted={attempted}")
                    continue

                while len(futures) >= max_pending:
                    done, _ = cf.wait(futures.keys(), return_when=cf.FIRST_COMPLETED)
                    handle_done(done)

                futures[ex.submit(compute_one_worker, om, cfg)] = (global_idx, om)
                submitted += 1
                print(f"[submit] {om.dataset_id} idx={global_idx} natm={om.natm} spin={om.spin} pending={len(futures)}")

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
