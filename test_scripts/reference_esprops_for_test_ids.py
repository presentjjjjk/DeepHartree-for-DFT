#!/usr/bin/env python
"""Compute reference properties for selected test IDs from stored SCF DMs."""

import argparse
import json
import multiprocessing
from pathlib import Path

from dataset_records import PROJECT_DIRS, iter_test_molecules, read_run_config
from postprocess_electronic_structure import compute_electronic_structure


def compute_reference_result(task):
    """Compute one molecule in a worker process."""
    dataset_id, rec, dm_reference, backend_override = task
    props = compute_electronic_structure(
        rec, dm_reference, backend_override=backend_override
    )
    return {
        "dataset_id": dataset_id,
        "shard": rec["shard"],
        "mol_id": rec["mol_id"],
        **props,
        "charge": rec["charge"],
        "spin": rec["spin"],
        "natm": len(rec["symbols"]),
        "nao": rec["nao"],
        "basis": rec["basis"],
        "xc": rec["xc"],
        "grids_level": rec["grids_level"],
    }


def write_results(results, output, total):
    """Write worker results in test-ID order as they become available."""
    for index, result in enumerate(results, start=1):
        print(f"[{index}/{total}] {result['dataset_id']}")
        output.write(json.dumps(result, allow_nan=False) + "\n")
        output.flush()


def main():
    parser = argparse.ArgumentParser(
        description="Reference electronic-structure properties for test-set DMs"
    )
    parser.add_argument("--model", required=True, choices=("painn",))
    parser.add_argument("--dataset", required=True, choices=("qm9", "vqm24"))
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--data-split", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-mols", type=int, default=None)
    parser.add_argument("--grids-level", type=int, default=None)
    parser.add_argument("--backend", default="auto", choices=("auto", "gpu", "cpu"))
    parser.add_argument(
        "--workers",
        type=int,
        default=20,
        help="number of molecule worker processes (default: 20; use 1 for serial)",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    project_dir = PROJECT_DIRS[(args.model, args.dataset)]
    data_split_path = Path(
        args.data_split
        or project_dir / "training_results" / "data_split.json"
    )
    test_ids = json.loads(data_split_path.read_text(encoding="utf-8"))["test_ids"]
    if args.max_mols is not None:
        test_ids = test_ids[: args.max_mols]

    output_path = Path(
        args.output
        or Path("results") / f"{args.model}_{args.dataset}_test_ref_esprops.jsonl"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    config = read_run_config(args.dataset_dir)
    backend_override = None if args.backend == "auto" else args.backend
    worker_count = min(args.workers, max(1, len(test_ids)))

    print(f"Reference set: {len(test_ids)} molecules from {data_split_path}")
    print(f"Writing reference results to {output_path}")
    print(f"Workers: {worker_count} (requested: {args.workers})")

    tasks = (
        (dataset_id, rec, dm_reference, backend_override)
        for dataset_id, rec, dm_reference in iter_test_molecules(
            args.dataset_dir,
            test_ids,
            config,
            grids_level=args.grids_level,
        )
    )
    with output_path.open("w", encoding="utf-8") as output:
        if worker_count == 1:
            write_results(map(compute_reference_result, tasks), output, len(test_ids))
        else:
            # ``spawn`` avoids inheriting an initialized CUDA context when the GPU
            # backend is used.  imap preserves the data-split/test-ID order.
            context = multiprocessing.get_context("spawn")
            with context.Pool(processes=worker_count) as pool:
                results = pool.imap(
                    compute_reference_result,
                    tasks,
                    chunksize=1,
                )
                write_results(results, output, len(test_ids))

    print(f"Done: {len(test_ids)} molecules → {output_path}")


if __name__ == "__main__":
    main()
