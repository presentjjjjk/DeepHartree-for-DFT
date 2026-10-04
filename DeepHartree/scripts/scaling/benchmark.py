#!/usr/bin/env python3
"""Run one molecular-size scaling method on the shared sample manifest."""

from benchmark_common import parser, run


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
