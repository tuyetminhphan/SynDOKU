"""Analyze the abstracted KEGG M00001 network like the NOG analyzer.

Run from the repository root with::

    python -m syndoku.benchmarks.kegg.analyze_m00001
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if __package__ in {None, ""} and str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from syndoku.benchmarks.analyse import analyze_networks_to_csv  # noqa: E402


DEFAULT_INPUT = REPOSITORY_ROOT / "data" / "kegg_M00001" / "M00001_abs_rc.json"
DEFAULT_OUTPUT = REPOSITORY_ROOT / "results" / "kegg" / "M00001_network_information.csv"


def analyze_m00001(
    *,
    input_json: str | Path = DEFAULT_INPUT,
    output_csv: str | Path = DEFAULT_OUTPUT,
    example_index: int = 0,
    max_io_level: int = 12,
    decimal_places: int = 3,
    append: bool = False,
) -> Any:
    """Analyze M00001 and save the standard network-information table."""
    source = Path(input_json).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"KEGG M00001 dataset does not exist: {source}")

    destination = Path(output_csv).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    return analyze_networks_to_csv(
        data_paths={"M00001_abs_rc": source},
        output_csv=destination,
        example_index=example_index,
        max_io_level=max_io_level,
        decimal_places=decimal_places,
        append=append,
    )


def build_parser() -> argparse.ArgumentParser:
    """Perform the build parser operation.

    :return: Result of the operation.
    :rtype: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--example-index", type=int, default=0)
    parser.add_argument("--max-io-level", type=int, default=12)
    parser.add_argument("--decimal-places", type=int, default=3)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Replace the matching row while preserving other output rows",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Perform the main operation.

    :param argv: Value for ``argv``.
    :type argv: Sequence[str] | None
    :return: Result of the operation.
    :rtype: int
    """
    options = build_parser().parse_args(argv)
    analyze_m00001(
        input_json=options.input,
        output_csv=options.output,
        example_index=options.example_index,
        max_io_level=options.max_io_level,
        decimal_places=options.decimal_places,
        append=options.append,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
