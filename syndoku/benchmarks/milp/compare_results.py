"""Pair MILP results with their reference backtracking ablation runs.

Example::

    python -m syndoku.benchmarks.milp.compare_results
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BACKTRACK_CSV = REPOSITORY_ROOT / "results" / "nog_ablation" / "ablation.csv"
DEFAULT_MILP_CSV = REPOSITORY_ROOT / "results" / "nog_ablation" / "milp_baseline.csv"
DEFAULT_OUTPUT_CSV = (
    REPOSITORY_ROOT / "results" / "nog_ablation" / "milp_vs_backtrack.csv"
)


def compare_results(
    *,
    backtrack_csv: str | Path = DEFAULT_BACKTRACK_CSV,
    milp_csv: str | Path = DEFAULT_MILP_CSV,
    output_csv: str | Path = DEFAULT_OUTPUT_CSV,
) -> pd.DataFrame:
    """
    Create a network/run-level paired MILP versus backtracking table.

    :param backtrack_csv: Path to the backtracking benchmark CSV.
    :param milp_csv: Path to the MILP benchmark CSV.
    :param output_csv: Destination CSV path.
    :return: Table of paired MILP and backtracking benchmark results.

    **Example**

    .. code-block:: python

        table = compare_results(
            backtrack_csv="backtrack.csv",
            milp_csv="milp.csv",
            output_csv="comparison.csv",
        )
    """
    backtrack = pd.read_csv(backtrack_csv)
    milp = pd.read_csv(milp_csv)

    backtrack = backtrack.loc[
        backtrack["Row type"].astype(str).str.lower().eq("run")
        & backtrack["Status"].astype(str).str.lower().eq("ok")
    ].copy()
    milp = milp.loc[milp["Row type"].astype(str).str.lower().eq("run")].copy()

    backtrack["Run"] = pd.to_numeric(backtrack["Run"], errors="coerce")
    milp["Run"] = pd.to_numeric(milp["Run"], errors="coerce")
    backtrack["Time (s)"] = pd.to_numeric(
        backtrack["Time (s)"],
        errors="coerce",
    )
    milp["Time (s)"] = pd.to_numeric(milp["Time (s)"], errors="coerce")

    backtrack = backtrack.rename(
        columns={
            "Config.": "Reference config",
            "Time (s)": "Backtrack time (s)",
            "Sol.": "Backtrack solutions",
            "Correct sol.": "Backtrack correct solutions",
            "Status": "Backtrack status",
        }
    )
    milp = milp.rename(
        columns={
            "Time (s)": "MILP time (s)",
            "Sol.": "MILP solutions",
            "Correct sol.": "MILP correct solutions",
            "Status": "MILP benchmark status",
        }
    )

    keys = ["Network", "Network size", "Reference config", "Run"]
    paired = milp.merge(
        backtrack[
            keys
            + [
                "Backtrack time (s)",
                "Backtrack solutions",
                "Backtrack correct solutions",
                "Backtrack status",
            ]
        ],
        on=keys,
        how="left",
        validate="many_to_one",
    )
    paired["Comparable solve mode"] = paired["Solve mode"].astype(str).eq("enumerate")
    paired["Backtrack/MILP speedup"] = (
        paired["Backtrack time (s)"] / paired["MILP time (s)"]
    ).where(paired["Comparable solve mode"])
    paired["Same solution count"] = pd.to_numeric(
        paired["MILP solutions"], errors="coerce"
    ) == pd.to_numeric(paired["Backtrack solutions"], errors="coerce")
    paired["Both found ground truth"] = (
        pd.to_numeric(
            paired["MILP correct solutions"],
            errors="coerce",
        ).fillna(0)
        > 0
    ) & (
        pd.to_numeric(
            paired["Backtrack correct solutions"],
            errors="coerce",
        ).fillna(0)
        > 0
    )

    columns = [
        "Network",
        "Network size",
        "Reference config",
        "Run",
        "Solve mode",
        "Comparable solve mode",
        "MILP benchmark status",
        "MILP status",
        "MILP time (s)",
        "Backtrack time (s)",
        "Backtrack/MILP speedup",
        "MILP solutions",
        "Backtrack solutions",
        "Same solution count",
        "MILP correct solutions",
        "Backtrack correct solutions",
        "Both found ground truth",
        "Solve rounds",
        "Invalid MILP candidates",
        "Binary variables",
        "Error",
    ]
    paired = paired[columns].sort_values(
        ["Network size", "Reference config", "Network", "Run"],
        kind="stable",
    )

    output = Path(output_csv).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    paired.to_csv(output, index=False)

    successful = paired.loc[
        paired["MILP benchmark status"].astype(str).str.lower().eq("ok")
        & paired["Backtrack time (s)"].notna()
        & paired["Comparable solve mode"]
    ]
    if successful.empty:
        print("No successful paired MILP/backtracking runs are available yet.")
    else:
        summary = successful.groupby(
            ["Reference config", "Network size"],
            sort=True,
        ).agg(
            pairs=("Network", "size"),
            milp_median_s=("MILP time (s)", "median"),
            backtrack_median_s=("Backtrack time (s)", "median"),
            median_speedup=("Backtrack/MILP speedup", "median"),
            same_solution_fraction=("Same solution count", "mean"),
            ground_truth_fraction=("Both found ground truth", "mean"),
        )
        print(summary.to_string())

    print(f"\nSaved paired comparison to:\n{output}")
    return paired


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command-line argument parser for this benchmark.

    :return: Configured argument parser.

    **Example**

    .. code-block:: python

        parser = build_parser()
        parser.print_help()
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backtrack-csv", type=Path, default=DEFAULT_BACKTRACK_CSV)
    parser.add_argument("--milp-csv", type=Path, default=DEFAULT_MILP_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run this benchmark command.

    :param argv: Command-line arguments without the program name. Use ``None`` for the
        process arguments.
    :return: Process exit status.

    **Example**

    .. code-block:: console

        $ python -m syndoku.benchmarks.milp.compare_results --help
    """
    options = build_parser().parse_args(argv)
    compare_results(
        backtrack_csv=options.backtrack_csv,
        milp_csv=options.milp_csv,
        output_csv=options.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
