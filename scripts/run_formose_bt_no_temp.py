from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from pprint import pformat
from collections.abc import Mapping

import pandas as pd

from syndoku.Benchmark.load_data import from_json
from syndoku.Benchmark.check_result import assess_solve_result
from syndoku.Chem.utils import canonicalize_smiles
from syndoku.Constraint.atom_balance import AtomBalance
from syndoku.Constraint.dbe_identity import DBEIdentity
from syndoku.Constraint.template_validation import TemplateValidation
from syndoku.Solver.solver_backtrack_disjoint import BacktrackSolver
from syndoku.Symmetry.base import Orbit


def jsonable(obj):
    """Convert common Python/SynDOKU objects to JSON-friendly values."""
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj

    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj

    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return jsonable(obj.to_dict())

    if is_dataclass(obj) and not isinstance(obj, type):
        return jsonable(asdict(obj))

    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [jsonable(x) for x in obj]

    if isinstance(obj, (set, frozenset)):
        return [jsonable(x) for x in sorted(obj, key=str)]

    # numpy / pandas scalar fallback
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return jsonable(obj.item())
        except Exception:
            pass

    return str(obj)


def save_json(path: Path, data) -> None:
    path.write_text(
        json.dumps(jsonable(data), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_text(path: Path, data) -> None:
    path.write_text(pformat(jsonable(data), width=120), encoding="utf-8")


def build_solver(use_template_validation: bool = False) -> BacktrackSolver:
    constraints = [
        AtomBalance(),
        DBEIdentity(),
    ]

    if use_template_validation:
        constraints.append(TemplateValidation())

    return BacktrackSolver(
        constraints=constraints,
        use_range_pruning=False,
        use_frequency=True,
        use_mass_pruning=False,
        mass_decimals=12,
        use_symmetry_no_good=False,
        use_symmetry_dominance=False,
        use_symmetry_lex_leader=False,
        use_poset_pruning=False,
        poset_max_iters=3,
        isomer_pruning=False,
        oligomer_pruning=False,
        split_merge_pruning=False,
        exhaustive_formula_pruning=False,
        use_frontier_pruning=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="Data/formose/formose_abs.json")
    parser.add_argument("--outdir", default="results/formose_backtrack_no_all_no_temp")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--instance", default="medium")
    parser.add_argument("--solver-name", default="(new)backtrack_no_all_no_temp")
    parser.add_argument("--stop-at-first", action="store_true")
    parser.add_argument("--traces", action="store_true")
    parser.add_argument("--use-template-validation", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    prob, gt = from_json(path=args.input)

    gt_canon = {
        str(key): canonicalize_smiles(val)
        for key, val in gt.items()
    }

    summary = []
    assessments = []
    result_infos = []

    for i in range(args.rounds):
        print(f"Round {i}/{args.rounds - 1}")

        solver_bt = build_solver(
            use_template_validation=args.use_template_validation
        )

        result_bt = solver_bt.solve(
            problem=prob,
            stop_at_first=args.stop_at_first,
            traces=args.traces,
        )

        orb_objs = tuple(Orbit.from_any(o) for o in prob.symmetry_orbits)
        result_bt.info["orbits"] = orb_objs
        result_bt.info["orbits_count"] = len(orb_objs)

        assess = assess_solve_result(gt_canon, result_bt)

        correct_indices = assess.get("correct_solution_indices", [])

        row = {
            "Instance": args.instance,
            "Round": i,
            "Solver": args.solver_name,
            "Time": result_bt.elapsed_sec,
            "Solution Count": result_bt.info.get("solution_count"),
            "Correct Solution Count": len(correct_indices),
            "Correct Solution Indices": list(correct_indices),
        }

        summary.append(row)
        assessments.append(
            {
                "round": i,
                "assess": assess,
            }
        )
        result_infos.append(
            {
                "round": i,
                "elapsed_sec": result_bt.elapsed_sec,
                "info": result_bt.info,
            }
        )

        print(row)

        # Save incrementally, so partial results survive if a later round crashes.
        save_json(outdir / "summary.json", summary)
        save_json(outdir / "assessments.json", assessments)
        save_json(outdir / "result_infos.json", result_infos)

    df = pd.DataFrame(summary)

    stats = (
        df.groupby(["Instance", "Solver"])
        .agg(
            mean_time=("Time", "mean"),
            std_time=("Time", "std"),
            mean_solutions=("Solution Count", "mean"),
            mean_correct_solutions=("Correct Solution Count", "mean"),
        )
        .reset_index()
    )

    # JSON outputs
    save_json(outdir / "summary.json", summary)
    save_json(outdir / "stats.json", stats.to_dict(orient="records"))
    save_json(outdir / "assessments.json", assessments)
    save_json(outdir / "result_infos.json", result_infos)
    save_json(outdir / "gt_canon.json", gt_canon)

    # Text outputs
    (outdir / "summary.txt").write_text(df.to_string(index=False), encoding="utf-8")
    (outdir / "stats.txt").write_text(stats.to_string(index=False), encoding="utf-8")
    save_text(outdir / "assessments.txt", assessments)

    # CSV outputs, useful for paper tables
    df.to_csv(outdir / "summary.csv", index=False)
    stats.to_csv(outdir / "stats.csv", index=False)

    print("\nSaved outputs to:", outdir)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()