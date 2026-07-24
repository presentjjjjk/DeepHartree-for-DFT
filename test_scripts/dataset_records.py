"""Lightweight HDF5 record loading shared by electronic-structure scripts."""

import json
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIRS = {
    ("painn", "qm9"): ROOT_DIR / "traning_scripts" / "painn_qm9",
    ("painn", "vqm24"): ROOT_DIR / "traning_scripts" / "painn_vqm24",
}

PERIODIC_TABLE = """
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La
Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po
At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg
Cn Nh Fl Mc Lv Ts Og
""".split()
Z_BY_SYMBOL = {symbol: z for z, symbol in enumerate(PERIODIC_TABLE, 1)}


def decode(value, default=None):
    if value is None:
        return default
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def as_scalar(value):
    if hasattr(value, "get"):
        value = value.get()
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    return float(np.asarray(value).real)


def as_bool(value):
    value = decode(value, False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def source_value(attrs, shard_attrs, config, key, default=None):
    value = attrs.get(key, None)
    if value is None:
        value = shard_attrs.get(key, None)
    if value is None:
        value = config.get(key, default)
    return decode(value, default)


def normalize_auxbasis(value):
    value = decode(value, None)
    return None if value in (None, "", "none", "None") else str(value)


def split_symbols(value):
    value = decode(value, "")
    if isinstance(value, str):
        return [
            item.strip()
            for item in value.replace(",", " ").split()
            if item.strip()
        ]
    return [
        str(decode(item, "")).strip()
        for item in value
        if str(decode(item, "")).strip()
    ]


def normalize_ecp_elements(value, symbols):
    elements = split_symbols(value)
    if elements:
        return elements
    return [symbol for symbol in symbols if Z_BY_SYMBOL.get(symbol, 0) > 36]


def atom_string(symbols, coords):
    return "; ".join(
        f"{symbol} {xyz[0]:.16g} {xyz[1]:.16g} {xyz[2]:.16g}"
        for symbol, xyz in zip(symbols, coords)
    )


def read_run_config(dataset_dir):
    path = Path(dataset_dir) / "run_config.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_density_matrix(group, shard_storage="full"):
    storage = decode(group.attrs.get("dm_storage", shard_storage), "full")
    if storage == "upper_triangle":
        shape = tuple(int(x) for x in np.asarray(group.attrs["dm_shape"]).ravel())
        nao = shape[0]
        tri = np.triu_indices(nao)
        name = "dm_triu" if "dm_triu" in group else "dm"
        dm = np.zeros(shape, dtype=np.float64)
        dm[tri] = np.asarray(group[name][...], dtype=np.float64).ravel()
        return dm + dm.T - np.diag(np.diag(dm))
    return np.asarray(group["dm"][...], dtype=np.float64)


def read_molecule_metadata(
    group, shard_attrs, config, grids_level=None, xc=None, dataset_id=None
):
    attrs = group.attrs
    symbols = [str(decode(symbol, "")) for symbol in group["symbols"][...]]
    coords = np.asarray(group["coords"][...], dtype=np.float64)

    source_ecp = source_value(attrs, shard_attrs, config, "ecp", None)
    has_ecp = decode(source_ecp, None) not in (None, "", "none", "None")
    ecp_elements = (
        normalize_ecp_elements(
            source_value(attrs, shard_attrs, config, "ecp_elements", None), symbols
        )
        if has_ecp
        else []
    )
    source_grid = source_value(attrs, shard_attrs, config, "grids_level", 3)
    if grids_level is not None:
        source_grid = grids_level
    source_xc = source_value(attrs, shard_attrs, config, "xc", "PBE")
    if xc is not None:
        source_xc = xc
    source_atom_string = source_value(attrs, shard_attrs, config, "atom_string", None)

    return {
        "dataset_id": dataset_id,
        "coords": coords,
        "symbols": symbols,
        "atom_string": str(source_atom_string or atom_string(symbols, coords)),
        "nao": int(source_value(attrs, shard_attrs, config, "nao", 0)),
        "nelec": int(source_value(attrs, shard_attrs, config, "nelec", 0)),
        "charge": int(source_value(attrs, shard_attrs, config, "charge", 0)),
        "spin": int(source_value(attrs, shard_attrs, config, "spin", 0)),
        "basis": str(source_value(attrs, shard_attrs, config, "basis", "def2-svp")),
        "xc": str(source_xc),
        "auxbasis": normalize_auxbasis(
            source_value(attrs, shard_attrs, config, "auxbasis", None)
        ),
        "backend": str(source_value(attrs, shard_attrs, config, "backend", "gpu")),
        "unit": str(source_value(attrs, shard_attrs, config, "unit", "Angstrom")),
        "cartesian": as_bool(
            source_value(attrs, shard_attrs, config, "cartesian", False)
        ),
        "grids_level": int(source_grid),
        "ecp": str(source_ecp) if has_ecp else None,
        "ecp_elements": ecp_elements,
        "energy": as_scalar(attrs["energy"]),
    }


def iter_test_molecules(dataset_dir, test_ids, config, grids_level=None, xc=None):
    """Yield ``(dataset_id, metadata, reference_dm)`` in test-ID order."""
    import h5py

    open_shards = {}
    try:
        for dataset_id in test_ids:
            shard_name, mol_id = dataset_id.split("::", 1)
            if shard_name not in open_shards:
                path = Path(dataset_dir) / "shards" / shard_name
                if not path.is_file():
                    path = Path(dataset_dir) / shard_name
                open_shards[shard_name] = h5py.File(path, "r")
            h5 = open_shards[shard_name]
            group = h5["molecules"][mol_id]
            rec = read_molecule_metadata(
                group,
                h5.attrs,
                config,
                grids_level=grids_level,
                xc=xc,
                dataset_id=dataset_id,
            )
            rec["shard"] = shard_name
            rec["mol_id"] = mol_id
            shard_storage = decode(h5.attrs.get("dm_storage", "full"), "full")
            yield dataset_id, rec, load_density_matrix(group, shard_storage)
    finally:
        for h5 in open_shards.values():
            h5.close()
