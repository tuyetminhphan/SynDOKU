from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from .backend import SynReactorBackend
from .logging_config import setup_logging
from .model import Problem, SolveOptions
from .solver import PartialUnknownSolver


def _backend(name: str):
    if name in {"synreactor", "synkit"}:
        return SynReactorBackend()
    raise ValueError(
        f"Unknown backend {name!r}. PartialUnk uses SynReactor only. "
        "For notebooks, pass SynReactorBackend(...) or SynReactorBackend(executor=...) directly."
    )


def solve_command(args: argparse.Namespace) -> None:
    setup_logging(args.log_level, args.log_file)

    data = json.loads(args.input.read_text())
    problem = Problem.from_dict(data)

    options = SolveOptions(
        allow_reuse=args.allow_reuse,
        require_all_pool_used=not args.no_require_all_pool_used,
        allow_generated=not args.no_generated,
        max_solutions=args.max_solutions,
        max_states=args.max_states,
        max_generated_tuples_per_application=args.max_generated_tuples,
        allow_output_permutations=args.output_permutations,
        branch_variable_width=args.branch_variable_width,
        branch_only_frontier_letters=not args.branch_all_variables,
        allow_rule_reverse=args.allow_rule_reverse,
        enforce_forward_validation=not args.no_forward_validation,
        allow_separate_inverse_rules=args.allow_separate_inverse_rules,
        auto_assign_singletons=not args.no_auto_singletons,
        allow_partial_solutions=args.partial_solutions,
        stop_when_frontier_exhausted=not args.no_stop_when_frontier_exhausted,
        allow_rule_gaps=args.allow_rule_gaps,
        partial_ignore_pool_coverage=not args.no_partial_ignore_pool_coverage,
        use_partial_order=not args.no_partial_order,
        partial_order_mode=args.partial_order_mode,
        check_formula_balance=not args.no_formula_balance,
        use_formula_pruning=not args.no_formula_pruning,
        formula_pruning_mode=args.formula_pruning_mode,
        max_side_formula_sums=args.max_side_formula_sums,
        max_formula_pruning_rounds=args.max_formula_pruning_rounds,
        prune_pool_coverage=not args.no_pool_coverage_pruning,
        use_orbits=not args.no_orbits,
        orbit_backend=args.orbit_backend,
        orbit_max_count=args.orbit_max_count,
        orbit_timeout_sec=args.orbit_timeout_sec,
        orbit_breaking=not args.no_orbit_breaking,
        orbit_breaking_max_orbit_size=args.orbit_breaking_max_orbit_size,
        orbit_collapse_solutions=not args.no_orbit_collapse,
        keep_traces=args.trace,
        log_diagrams=not args.no_log_diagrams,
        max_certificate_events=args.max_certificate_events,
    )

    result = PartialUnknownSolver(problem, backend=_backend(args.backend), options=options).solve()

    payload: Dict[str, Any] = {
        "info": result.info,
        "solutions": result.solutions,
        "rule_assignments": result.rule_assignments,
        "certificate": result.certificate,
    }
    if args.trace:
        payload["traces"] = result.traces

    text = json.dumps(payload, indent=2 if args.pretty else None, sort_keys=args.pretty)
    if args.output:
        args.output.write_text(text)
    else:
        print(text)

    if args.certificate_out:
        args.certificate_out.write_text(json.dumps(result.certificate, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PartialUnk SynReactor-only partial assignment solver")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("solve", help="Solve a PartialUnk JSON problem")
    s.add_argument("input", type=Path)
    s.add_argument("-o", "--output", type=Path)
    s.add_argument("--certificate-out", type=Path)
    s.add_argument("--pretty", action="store_true")
    s.add_argument("--backend", choices=["synreactor", "synkit"], default="synreactor")
    s.add_argument("--allow-reuse", action="store_true")
    s.add_argument("--no-require-all-pool-used", action="store_true")
    s.add_argument("--no-generated", action="store_true")
    s.add_argument("--max-solutions", type=int, default=20)
    s.add_argument("--max-states", type=int, default=250_000)
    s.add_argument("--max-generated-tuples", type=int, default=200)
    s.add_argument("--output-permutations", action="store_true")
    s.add_argument("--branch-variable-width", type=int, default=8)
    s.add_argument("--branch-all-variables", action="store_true", help="branch over the best variables globally instead of only frontier variables")
    s.add_argument("--allow-rule-reverse", action="store_true", help="allow implicit inverse use of a SynReactor template during frontier inference")
    s.add_argument("--allow-separate-inverse-rules", action="store_true", help="allow RHS-complete inference through separate forward templates with matching inverse arity")
    s.add_argument("--no-forward-validation", action="store_true", help="do not require final assignments to validate lhs>>rhs by forward SynReactor execution")
    s.add_argument("--no-auto-singletons", action="store_true")
    s.add_argument("--partial-solutions", action="store_true")
    s.add_argument("--allow-rule-gaps", action="store_true")
    s.add_argument("--no-stop-when-frontier-exhausted", action="store_true")
    s.add_argument("--no-partial-ignore-pool-coverage", action="store_true")
    s.add_argument("--no-partial-order", action="store_true")
    s.add_argument("--partial-order-mode", choices=["auto", "safe", "domain"], default="auto")
    s.add_argument("--no-formula-balance", action="store_true")
    s.add_argument("--no-formula-pruning", action="store_true")
    s.add_argument("--formula-pruning-mode", choices=["auto", "safe", "domain"], default="auto")
    s.add_argument("--max-side-formula-sums", type=int, default=200_000)
    s.add_argument("--max-formula-pruning-rounds", type=int, default=20)
    s.add_argument("--no-pool-coverage-pruning", action="store_true")
    s.add_argument("--no-orbits", action="store_true")
    s.add_argument("--orbit-backend", choices=["auto", "synkit", "networkx", "none"], default="auto")
    s.add_argument("--orbit-max-count", type=int, default=10_000)
    s.add_argument("--orbit-timeout-sec", type=float, default=20.0)
    s.add_argument("--no-orbit-breaking", action="store_true")
    s.add_argument("--orbit-breaking-max-orbit-size", type=int, default=2)
    s.add_argument("--no-orbit-collapse", action="store_true")
    s.add_argument("--trace", action="store_true")
    s.add_argument("--log-level", default="WARNING")
    s.add_argument("--log-file")
    s.add_argument("--no-log-diagrams", action="store_true")
    s.add_argument("--max-certificate-events", type=int, default=2_000)
    s.set_defaults(func=solve_command)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
