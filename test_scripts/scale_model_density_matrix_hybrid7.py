#!/usr/bin/env python
"""QM9-trained PaiNN-to-density-matrix scaling benchmark with hybrid7 fields."""

from scaling_benchmark_common import model_parser, run_model_benchmark


def main() -> None:
    args = model_parser(
        "Benchmark the QM9-trained PaiNN inference-to-density-matrix pipeline (hybrid7 fields).",
        hybrid7=True,
    ).parse_args()
    if args.model != "painn":
        raise ValueError("hybrid7 is supported only by PaiNN; use --model painn")
    run_model_benchmark(args, derivative="hybrid7")


if __name__ == "__main__":
    main()
