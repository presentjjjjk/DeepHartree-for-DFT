#!/usr/bin/env python3
"""Create a balanced OE62 H/C/N/O/F selection manifest from HDF5 shards.

The OE62 density-matrix generator stores each molecule in an HDF5 group
``molecules/<mol_id>``.  This script reads only ``symbols`` from those groups,
so producing a selection does not load or duplicate the density matrices.
The resulting JSON manifest is the common input for the two OE62 energy
calculation scripts.

Molecules are first restricted to H/C/N/O/F.  If their number exceeds the
target, they are stratified by atom count and sampled in proportion to each
stratum's population (largest-remainder allocation).  If there are at most the
target number, every eligible molecule is retained.  The selection is
deterministic for a fixed seed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np


ALLOWED_ELEMENTS = frozenset(("H", "C", "N", "O", "F"))
MANIFEST_VERSION = 1


def _decode(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("utf-8")
    return str(value)


def discover_shards(dataset_dir: Path) -> list[Path]:
    """Return OE62 HDF5 shards in the layout written by the generator."""
    nested = sorted((dataset_dir / "shards").glob("*.h5"))
    shards = nested if nested else sorted(dataset_dir.glob("*.h5"))
    if not shards:
        raise FileNotFoundError(
            f"No .h5 shards found under {dataset_dir} or {dataset_dir / 'shards'}"
        )
    return shards


def _relative_shard_name(dataset_dir: Path, shard_path: Path) -> str:
    """Use the basename because loaders support both root and ``shards/``."""
    del dataset_dir
    return shard_path.name


def bin_label(natm: int, bin_width: int, min_atoms: int) -> str:
    lower = min_atoms + ((natm - min_atoms) // bin_width) * bin_width
    return f"{lower}-{lower + bin_width - 1}"


def iter_eligible_molecules(
    dataset_dir: Path,
    *,
    bin_width: int,
    min_atoms: int,
    max_atoms: int | None,
) -> Iterator[dict]:
    """Yield lightweight metadata for molecules supported by the QM9 model."""
    import h5py

    for shard_path in discover_shards(dataset_dir):
        with h5py.File(shard_path, "r") as h5:
            root = h5.get("molecules")
            if root is None:
                continue
            for mol_id in sorted(root.keys()):
                if mol_id.startswith("__tmp__"):
                    continue
                group = root[mol_id]
                if "symbols" not in group:
                    continue
                symbols = [_decode(value).strip() for value in group["symbols"][...]]
                natm = len(symbols)
                if natm < min_atoms or (max_atoms is not None and natm > max_atoms):
                    continue
                if not symbols or not set(symbols).issubset(ALLOWED_ELEMENTS):
                    continue
                shard_name = _relative_shard_name(dataset_dir, shard_path)
                yield {
                    "dataset_id": f"{shard_name}::{mol_id}",
                    "shard": shard_name,
                    "mol_id": mol_id,
                    "natm": natm,
                    "symbols": symbols,
                    "atom_count_bin": bin_label(natm, bin_width, min_atoms),
                }


def stratified_sample(candidates_by_bin: dict[str, list[dict]], count: int, seed: int) -> list[dict]:
    """Sample proportionally within atom-count strata using largest remainders."""
    available = sum(len(items) for items in candidates_by_bin.values())
    if available < count:
        raise ValueError(f"Cannot sample {count} molecules from only {available} candidates")

    labels = sorted(candidates_by_bin, key=lambda label: int(label.split("-", 1)[0]))
    quota = {
        label: (count * len(candidates_by_bin[label])) / available
        for label in labels
    }
    allocation = {label: int(quota[label]) for label in labels}
    remaining = count - sum(allocation.values())
    # Largest-remainder allocation preserves each bin's relative abundance
    # while ensuring that exactly ``count`` samples are selected.
    for label in sorted(
        labels,
        key=lambda label: (quota[label] - allocation[label], -int(label.split("-", 1)[0])),
        reverse=True,
    )[:remaining]:
        allocation[label] += 1

    selected: list[dict] = []
    for label in labels:
        items = candidates_by_bin[label]
        copied = list(items)
        # A bin-specific seed makes a selection stable if HDF5 traversal changes.
        random.Random(f"{seed}:{label}").shuffle(copied)
        selected.extend(copied[: allocation[label]])
    if len(selected) != count:
        raise RuntimeError(f"Stratified allocation selected {len(selected)}, expected {count}")
    return selected


def load_selection(path: str | Path) -> dict:
    """Load and minimally validate a manifest produced by this script."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(f"Unsupported selection manifest: {path}")
    selected = data.get("selected")
    if not isinstance(selected, list) or not selected:
        raise ValueError(f"Selection manifest has no selected molecules: {path}")
    required = {"dataset_id", "shard", "mol_id", "natm", "symbols"}
    for item in selected:
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f"Malformed selection record in {path}: {item!r}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select an atom-count-stratified OE62 subset containing only H, C, N, "
            "O, and F."
        )
    )
    parser.add_argument("--dataset-dir", required=True, help="OE62 HDF5 output directory")
    parser.add_argument("--output", default="oe62_hcnof_1000_selection.json")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument(
        "--bin-width",
        type=int,
        default=1,
        help="Atom-count width of each stratum (default: 1, i.e. exact atom count)",
    )
    parser.add_argument("--min-atoms", type=int, default=1)
    parser.add_argument("--max-atoms", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.bin_width < 1:
        parser.error("--bin-width must be positive")
    if args.min_atoms < 1:
        parser.error("--min-atoms must be positive")
    if args.max_atoms is not None and args.max_atoms < args.min_atoms:
        parser.error("--max-atoms must be at least --min-atoms")

    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    candidates_by_bin: dict[str, list[dict]] = defaultdict(list)
    for candidate in iter_eligible_molecules(
        dataset_dir,
        bin_width=args.bin_width,
        min_atoms=args.min_atoms,
        max_atoms=args.max_atoms,
    ):
        candidates_by_bin[candidate["atom_count_bin"]].append(candidate)

    available_total = sum(len(items) for items in candidates_by_bin.values())
    if available_total <= args.count:
        # The user requested the complete eligible set when it is smaller than
        # the target; do not distort its distribution by sampling again.
        selected = [
            item
            for label in sorted(candidates_by_bin, key=lambda x: int(x.split("-", 1)[0]))
            for item in candidates_by_bin[label]
        ]
        strategy = "all_eligible_molecules_because_available_count_is_at_most_target"
    else:
        selected = stratified_sample(candidates_by_bin, args.count, args.seed)
        strategy = "proportional_stratified_sampling_by_atom_count_largest_remainder"
    for rank, item in enumerate(selected, start=1):
        item["selection_rank"] = rank

    available_counts = {
        label: len(items) for label, items in sorted(candidates_by_bin.items())
    }
    selected_counts = dict(sorted(Counter(item["atom_count_bin"] for item in selected).items()))
    output_path = Path(args.output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "allowed_elements": sorted(ALLOWED_ELEMENTS),
        "selection": {
            "count": args.count,
            "bin_width": args.bin_width,
            "min_atoms": args.min_atoms,
            "max_atoms": args.max_atoms,
            "seed": args.seed,
            "strategy": strategy,
        },
        "available_count_by_bin": available_counts,
        "selected_count_by_bin": selected_counts,
        "selected": selected,
    }
    output_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Eligible H/C/N/O/F molecules: {sum(available_counts.values())}")
    print(f"Selected: {len(selected)} molecules across {len(selected_counts)} atom-count bins")
    print(f"Wrote manifest: {output_path}")
    print("Selected count by bin:", json.dumps(selected_counts, sort_keys=True))


if __name__ == "__main__":
    main()
