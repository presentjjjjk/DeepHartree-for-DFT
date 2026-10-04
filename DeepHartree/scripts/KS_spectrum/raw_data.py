"""Select and load the largest test molecules from the raw QM9/VQM24 files."""

from __future__ import annotations

import json
import tarfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PERIODIC_TABLE = """
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La
Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po
At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg
Cn Nh Fl Mc Lv Ts Og
""".split()
SYMBOL_BY_Z = {index: symbol for index, symbol in enumerate(PERIODIC_TABLE, 1)}


def load_test_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload.get("test_ids")
    if not isinstance(values, list) or not values:
        raise ValueError(f"No test_ids in {path}")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate test IDs in {path}")
    return [str(value) for value in values]


def _parse_float(value: str) -> float:
    return float(value.strip().replace("*^", "e").replace("D", "E").replace("d", "e"))


def _parse_qm9(data: bytes, filename: str, dataset_id: str) -> dict[str, Any]:
    lines = data.decode("utf-8", errors="replace").strip().splitlines()
    natm = int(lines[0].strip())
    atom_lines = lines[2 : 2 + natm]
    if len(atom_lines) != natm:
        raise ValueError(f"Malformed QM9 XYZ: {filename}")
    symbols, coords = [], []
    for line in atom_lines:
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed atom row in {filename}: {line!r}")
        symbols.append(parts[0])
        coords.append([_parse_float(value) for value in parts[1:4]])
    return _record(dataset_id, symbols, np.asarray(coords, dtype=np.float64), filename)


def _symbol(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return SYMBOL_BY_Z[int(text)]
        return text[:1].upper() + text[1:].lower()
    return SYMBOL_BY_Z[int(value)]


def _record(
    dataset_id: str,
    symbols: Iterable[object],
    coords: np.ndarray,
    source: str,
) -> dict[str, Any]:
    symbols = tuple(_symbol(value) for value in symbols)
    coords = np.asarray(coords, dtype=np.float64)
    if coords.shape != (len(symbols), 3) or not np.isfinite(coords).all():
        raise ValueError(f"Invalid coordinates for {dataset_id}")
    return {
        "dataset_id": dataset_id,
        "symbols": symbols,
        "coords": coords,
        "charge": 0,
        "spin": 0,
        "unit": "Angstrom",
        "cartesian": False,
        "basis": "def2-svp",
        "xc": "PBE",
        "grids_level": 3,
        "source": source,
    }


@lru_cache(maxsize=None)
def _basis_ao_count(symbol: str, basis: str) -> int:
    from pyscf import gto

    count = 0
    for shell in gto.basis.load(basis, symbol):
        angular_momentum = int(shell[0])
        contractions = len(shell[1]) - 1
        count += (2 * angular_momentum + 1) * contractions
    return count


def _size(record: dict[str, Any]) -> tuple[int, int, int]:
    from pyscf import gto

    natm = len(record["symbols"])
    nao = sum(
        _basis_ao_count(symbol, record["basis"])
        for symbol in record["symbols"]
    )
    nelec = sum(gto.charge(symbol) for symbol in record["symbols"])
    record.update(natm=natm, nao=nao, nelec=nelec)
    if nelec % 2:
        raise ValueError(f"Largest candidate is not closed shell: {record['dataset_id']}")
    return natm, nao, nelec


def _choose(records: list[tuple[int, dict[str, Any]]], largest_by: str) -> dict[str, Any]:
    if not records:
        raise RuntimeError("No test molecule was loaded from the raw dataset")
    scored = []
    for position, record in records:
        natm, nao, nelec = _size(record)
        primary = nao if largest_by == "aos" else natm
        secondary = natm if largest_by == "aos" else nao
        scored.append(((primary, secondary, nelec, -position), record))
    return max(scored, key=lambda item: item[0])[1]


def largest_qm9(
    archive: Path, split_path: Path, largest_by: str
) -> dict[str, Any]:
    test_ids = load_test_ids(split_path)
    requested = {
        f"dsgdb9nsd_{dataset_id.split('::', 1)[1].removeprefix('gdb_')}.xyz":
        (position, dataset_id)
        for position, dataset_id in enumerate(test_ids)
    }
    records = []
    with tarfile.open(archive, mode="r:*") as handle:
        for member in handle:
            if not member.isfile():
                continue
            key = Path(member.name).name
            metadata = requested.get(key)
            if metadata is None:
                continue
            extracted = handle.extractfile(member)
            if extracted is None:
                raise OSError(f"Cannot read {member.name} from {archive}")
            position, dataset_id = metadata
            records.append(
                (position, _parse_qm9(extracted.read(), member.name, dataset_id))
            )
    if len(records) != len(test_ids):
        raise KeyError(
            f"QM9 archive supplied {len(records)} of {len(test_ids)} test molecules"
        )
    return _choose(records, largest_by)


def largest_vqm24(
    npz_path: Path, split_path: Path, largest_by: str
) -> dict[str, Any]:
    test_ids = load_test_ids(split_path)
    data = np.load(npz_path, allow_pickle=True)
    if "atoms" not in data or "coordinates" not in data:
        raise KeyError(f"{npz_path} must contain atoms and coordinates")
    atoms, coordinates = data["atoms"], data["coordinates"]
    records = []
    for position, dataset_id in enumerate(test_ids):
        molecule_id = dataset_id.split("::", 1)[1]
        if not molecule_id.startswith("vqm24_"):
            raise ValueError(f"Malformed VQM24 test ID: {dataset_id}")
        index = int(molecule_id.removeprefix("vqm24_"))
        records.append(
            (
                position,
                _record(
                    dataset_id,
                    np.asarray(atoms[index]).reshape(-1),
                    np.asarray(coordinates[index], dtype=np.float64),
                    f"{npz_path.name}[{index}]",
                ),
            )
        )
    return _choose(records, largest_by)
