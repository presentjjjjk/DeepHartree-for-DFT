#!/usr/bin/env python
"""QM9-trained model-to-density-matrix scaling benchmark with autograd fields."""

from scaling_benchmark_common import model_parser, run_model_benchmark


def main() -> None:
    args = model_parser(
        "Benchmark the QM9-trained model inference-to-density-matrix pipeline (autograd fields).",
        hybrid7=False,
    ).parse_args()
    run_model_benchmark(args, derivative="autograd")


if __name__ == "__main__":
    main()
