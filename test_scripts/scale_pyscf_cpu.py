#!/usr/bin/env python
"""32-core CPU PySCF RKS scaling benchmark without density fitting."""

from scaling_benchmark_common import cpu_parser, run_cpu_benchmark


def main() -> None:
    args = cpu_parser(
        "Run 32-core CPU PySCF RKS scaling on extended alkanes and PEG (no density fitting)."
    ).parse_args()
    run_cpu_benchmark(args, density_fit=False)


if __name__ == "__main__":
    main()
