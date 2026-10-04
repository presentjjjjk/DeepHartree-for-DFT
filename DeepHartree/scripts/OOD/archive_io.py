"""Read selected OE62 geometries directly from the original mediaTUM ZIP."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


ALLOWED_ELEMENTS = frozenset(("H", "C", "N", "O", "F"))
MOLECULE_ID_PATTERN = re.compile(r"^oe62_(\d{6})_(.+)$")


def _find_full_json_member(handle: zipfile.ZipFile) -> str:
    matches = sorted(
        name
        for name in handle.namelist()
        if not name.endswith("/") and Path(name).name == "df_62k.json"
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            "Expected exactly one df_62k.json in the OE62 archive; "
            f"found {matches}"
        )
    return matches[0]


def _parse_xyz(text: str, context: str) -> tuple[tuple[str, ...], np.ndarray]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    first = next((index for index, line in enumerate(lines) if line.strip()), None)
    if first is None:
        raise ValueError(f"Empty XYZ geometry for {context}")
    try:
        natm = int(lines[first].strip().split()[0])
    except (ValueError, IndexError) as error:
        raise ValueError(f"Malformed XYZ atom count for {context}") from error
    atom_lines = lines[first + 2 : first + 2 + natm]
    symbols: list[str] = []
    coords: list[list[float]] = []
    for line in atom_lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        symbol = parts[0].strip()
        try:
            xyz = [
                float(value.replace("*^", "e").replace("D", "E").replace("d", "e"))
                for value in parts[1:4]
            ]
        except ValueError as error:
            raise ValueError(f"Malformed XYZ coordinate for {context}: {line!r}") from error
        symbols.append(symbol)
        coords.append(xyz)
    array = np.asarray(coords, dtype=np.float64)
    if len(symbols) != natm or array.shape != (natm, 3):
        raise ValueError(
            f"XYZ atom-count mismatch for {context}: declared={natm}, "
            f"parsed={len(symbols)}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite XYZ coordinate for {context}")
    if not set(symbols).issubset(ALLOWED_ELEMENTS):
        raise ValueError(
            f"{context} contains elements outside H/C/N/O/F: "
            f"{sorted(set(symbols) - ALLOWED_ELEMENTS)}"
        )
    return tuple(symbols), array


def _parse_requested_id(item: dict[str, Any]) -> tuple[int, str, str, str]:
    dataset_id = str(item["dataset_id"])
    if dataset_id.count("::") != 1:
        raise ValueError(f"Malformed OE62 dataset_id: {dataset_id}")
    shard, molecule_id = dataset_id.split("::", 1)
    match = MOLECULE_ID_PATTERN.fullmatch(molecule_id)
    if match is None:
        raise ValueError(
            f"Cannot map OE62 molecule ID to df_62k.json: {molecule_id}"
        )
    return int(match.group(1)), match.group(2), shard, molecule_id


def iter_archive_records(
    archive_path: Path,
    selected: Iterable[dict[str, Any]],
) -> Iterator[dict[str, Any]]:
    """Yield selected geometries in reference order from ``df_62k.json``.

    The historical HDF5 molecule name ``oe62_<row>_<index>`` was constructed
    directly from the full OE62 table row number and pandas index.  This makes
    the mapping deterministic and independent of the deleted HDF5 shards.
    """
    selected = list(selected)
    parsed_ids = [_parse_requested_id(item) for item in selected]
    requested_rows = [value[0] for value in parsed_ids]
    if len(requested_rows) != len(set(requested_rows)):
        raise ValueError("Selected OE62 references contain duplicate archive rows")

    with zipfile.ZipFile(archive_path, "r") as handle:
        member = _find_full_json_member(handle)
        try:
            payload = json.loads(handle.read(member))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON member {member} in {archive_path}") from error

    if not isinstance(payload, dict) or not {"columns", "index", "data"}.issubset(payload):
        raise ValueError(f"{member} is not a pandas split-orient JSON table")
    columns = payload["columns"]
    indices = payload["index"]
    rows = payload["data"]
    if not isinstance(columns, list) or not isinstance(indices, list) or not isinstance(rows, list):
        raise ValueError(f"Malformed table arrays in {member}")
    if len(indices) != len(rows):
        raise ValueError(f"Index/data length mismatch in {member}")
    try:
        xyz_column = columns.index("xyz_pbe_relaxed")
        natm_column = columns.index("number_of_atoms")
    except ValueError as error:
        raise KeyError(f"Required OE62 geometry columns are absent from {member}") from error

    for item, (row_number, expected_index, shard, molecule_id) in zip(
        selected, parsed_ids
    ):
        dataset_id = str(item["dataset_id"])
        if row_number < 0 or row_number >= len(rows):
            raise IndexError(f"OE62 row {row_number} is outside {member}")
        actual_index = str(indices[row_number])
        if actual_index != expected_index:
            raise ValueError(
                f"OE62 index mismatch for {dataset_id}: archive={actual_index}, "
                f"ID={expected_index}"
            )
        row = rows[row_number]
        if not isinstance(row, list) or len(row) != len(columns):
            raise ValueError(f"Malformed OE62 table row for {dataset_id}")
        symbols, coords = _parse_xyz(str(row[xyz_column]), dataset_id)
        if int(row[natm_column]) != len(symbols):
            raise ValueError(
                f"OE62 number_of_atoms mismatch for {dataset_id}: "
                f"table={row[natm_column]}, XYZ={len(symbols)}"
            )
        yield {
            "dataset_id": dataset_id,
            "shard": shard,
            "mol_id": molecule_id,
            "archive_member": member,
            "archive_row": row_number,
            "archive_index": actual_index,
            "symbols": symbols,
            "coords": coords,
            "charge": 0,
            "spin": 0,
            "unit": "Angstrom",
            "cartesian": False,
            "basis": "def2-svp",
            "xc": "PBE",
            "grid_level": 3,
        }


def build_molecule(record: dict[str, Any], basis: str = "def2-svp") -> Any:
    from pyscf import gto

    atom = "\n".join(
        f"{symbol} {xyz[0]} {xyz[1]} {xyz[2]}"
        for symbol, xyz in zip(record["symbols"], record["coords"])
    )
    mol = gto.M(
        atom=atom,
        basis=basis,
        charge=record["charge"],
        spin=record["spin"],
        unit=record["unit"],
        cart=record["cartesian"],
        verbose=0,
    )
    if mol.spin != 0 or mol.nelectron % 2:
        raise ValueError(
            f"Only neutral closed-shell molecules are supported: "
            f"{record['dataset_id']}"
        )
    return mol
