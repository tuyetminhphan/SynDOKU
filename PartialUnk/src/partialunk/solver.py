from __future__ import annotations

import logging
from collections import Counter, defaultdict
from itertools import product
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .applicability import RuleExecutionCache, RuleUseIndex
from .backend import ReactionBackend
from .certificate import Certificate
from .chem import canonical_smiles, formula_equal, formula_counter
from .model import Problem, ReactionSpec, SolveOptions, SolveResult, TupleConstraint
from .formula_pruning import FormulaBalancePruner
from .partial_order import PartialOrderGraph, PartialOrderPruner
from .symmetry import SpeciesOrbitSystem

logger = logging.getLogger("partialunk.solver")


@dataclass
class SearchState:
    assignment: Dict[str, str]
    domains: Dict[str, Set[str]]
    constraints: List[TupleConstraint] = field(default_factory=list)
    rule_support: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    trace: List[str] = field(default_factory=list)
    generated_by: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    # Complete-side applications that could not be supported by the available
    # rule pool.  In strict mode these are contradictions; in partial mode they
    # explain why downstream labels remain unknown.
    rule_gaps: Set[Tuple[str, str, Tuple[str, ...]]] = field(default_factory=set)

    def clone(self) -> "SearchState":
        return SearchState(
            assignment=dict(self.assignment),
            domains={k: set(v) for k, v in self.domains.items()},
            constraints=[
                TupleConstraint(c.name, c.letters, set(c.tuples), c.provenance)
                for c in self.constraints
            ],
            rule_support=defaultdict(set, {k: set(v) for k, v in self.rule_support.items()}),
            trace=list(self.trace),
            generated_by=defaultdict(set, {k: set(v) for k, v in self.generated_by.items()}),
            rule_gaps=set(self.rule_gaps),
        )


class PartialUnknownSolver:
    """Efficient partial assignment solver with complete-side rule propagation.

    The solver searches over molecule assignments to symbolic species. A
    reaction node is propagated only when one complete side is assigned.
    Compatible rules from the rule pool are executed through the backend, and
    their outputs constrain/generate the opposite side. Multi-species outputs
    are kept as tuple constraints.

    Main efficiency features:
      * precomputed rule-use index by reaction side and rule arity;
      * memoized backend rule calls;
      * MRV + rule-completion-gain variable selection;
      * optional mass partial-order arc consistency;
      * optional formula-balance validation;
      * early pool-coverage pruning.
    """

    def __init__(
        self,
        problem: Problem,
        backend: Optional[ReactionBackend] = None,
        options: Optional[SolveOptions] = None,
    ):
        self.problem = problem
        if backend is None:
            raise ValueError("PartialUnk no longer provides a built-in chemistry backend. Pass SynReactorBackend(...) or SynReactorBackend(executor=...).")
        self.backend = backend
        self.options = options if options is not None else SolveOptions()
        self.pool = tuple(canonical_smiles(x) for x in problem.pool)
        self.pool_set = set(self.pool)
        self.species = problem.species

        self.rule_index = RuleUseIndex(
            problem.reactions,
            problem.rules.values(),
            allow_rule_reverse=self.options.allow_rule_reverse,
            allow_separate_inverse_rules=self.options.allow_separate_inverse_rules,
        )
        self.rule_cache = RuleExecutionCache(
            self.backend,
            allow_output_permutations=self.options.allow_output_permutations,
            max_tuples=self.options.max_generated_tuples_per_application,
        )

        self.formula_pruner = FormulaBalancePruner(
            problem,
            max_side_formula_sums=self.options.max_side_formula_sums,
        )
        self.formula_pruning_mode = self._effective_formula_pruning_mode()
        self.rule_support_pruning_mode = self._effective_rule_support_pruning_mode()

        self.partial_order = PartialOrderGraph.from_problem(problem)
        self.order_pruner = PartialOrderPruner(self.partial_order, epsilon=self.options.partial_order_epsilon)
        self.partial_order_mode = self._effective_partial_order_mode()

        if self.options.use_orbits:
            self.orbit_system = SpeciesOrbitSystem.from_problem(
                problem,
                backend=self.options.orbit_backend,
                max_count=self.options.orbit_max_count,
                timeout_sec=self.options.orbit_timeout_sec,
                include_singletons=True,
            )
        else:
            self.orbit_system = SpeciesOrbitSystem.singleton(problem.species, method="disabled")
        self.orbit_break_pairs = self.orbit_system.breaker_pairs(self.options.orbit_breaking_max_orbit_size)
        self._seen_orbit_solution_keys: Set[Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...]] = set()

        self._states_explored = 0
        self._propagation_events = 0
        self._domain_prune_events = 0
        self._formula_prune_events = 0
        self._rule_support_prune_events = 0
        self._rule_support_skip_events = 0
        self._constraint_events = 0
        self._orbit_prune_events = 0
        self._rejected_states = 0
        self._stopped_by_state_limit = False
        self.certificate = Certificate(max_events=self.options.max_certificate_events)

    def solve(self) -> SolveResult:
        logger.info(
            "starting PartialUnk solve: species=%d reactions=%d rules=%d pool=%d",
            len(self.species), len(self.problem.reactions), len(self.problem.rules), len(self.pool)
        )
        logger.info(
            "formula pruning use=%s mode=%s max_side_sums=%d",
            self.options.use_formula_pruning,
            self.formula_pruning_mode,
            self.options.max_side_formula_sums,
        )
        logger.info(
            "rule-support pruning use=%s mode=%s max_product=%d",
            self.options.use_rule_support_pruning,
            self.rule_support_pruning_mode,
            self.options.max_rule_support_domain_product,
        )
        logger.info(
            "partial-order edges=%d use_partial_order=%s mode=%s",
            len(self.partial_order.edges), self.options.use_partial_order, self.partial_order_mode
        )
        logger.info(
            "species orbits=%d nontrivial=%d backend=%s breaking=%s collapse=%s",
            len(self.orbit_system.orbits),
            len(self.orbit_system.nontrivial_orbits),
            self.options.orbit_backend,
            self.options.orbit_breaking,
            self.options.orbit_collapse_solutions,
        )
        if self.options.log_diagrams:
            logger.info("\n%s", self.partial_order.to_ascii())
            logger.info("\n%s", self.orbit_system.to_ascii())

        self.certificate.add(
            "initial_diagnostics",
            "initial partial-order and orbit diagnostics computed",
            partial_order_ascii=self.partial_order.to_ascii(),
            partial_order_mermaid=self.partial_order.to_mermaid(),
            formula_pruning_mode=self.formula_pruning_mode,
            rule_support_pruning_mode=self.rule_support_pruning_mode,
            initial_formula_domain_summary="available after first propagation",
            species_orbits=self.orbit_system.to_dict(),
            orbit_break_pairs=[list(p) for p in self.orbit_break_pairs],
        )

        init_domains = {x: set(self.pool) for x in self.species}
        state = SearchState(assignment={}, domains=init_domains)

        ok = self._propagate(state)
        solutions: List[Dict[str, str]] = []
        traces: List[List[str]] = []
        rule_assignments: List[Dict[str, str]] = []

        if ok:
            self._backtrack(state, solutions, traces, rule_assignments)
        else:
            logger.warning("initial propagation failed")

        if solutions:
            if any(self.options.unknown_token in sol.values() for sol in solutions):
                reason = "partial_solution_found"
                status = "PARTIAL"
            else:
                reason = "solution_found"
                status = "SOLVED"
        elif self._stopped_by_state_limit:
            reason = "state_limit_reached"
            status = "UNKNOWN"
        elif not ok:
            reason = "initial_contradiction"
            status = "UNSOLVABLE"
        else:
            reason = "search_exhausted"
            status = "UNSOLVABLE"

        info = self._build_info(solutions)
        frontier = self._frontier_summary(state)
        self.certificate.finalize(
            status,
            reason,
            **info,
            partial_order=self.partial_order.to_dict(),
            species_orbits=self.orbit_system.to_dict(),
            frontier=frontier,
            diagnosis=self._diagnosis(status, reason),
        )

        result = SolveResult(
            solutions=solutions,
            rule_assignments=rule_assignments,
            info=info,
            traces=traces,
            certificate=self.certificate.to_dict(),
        )
        logger.info("finished solve: status=%s reason=%s solutions=%d states=%d", status, reason, len(solutions), self._states_explored)
        return result

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def _backtrack(
        self,
        state: SearchState,
        solutions: List[Dict[str, str]],
        traces: List[List[str]],
        rule_assignments: List[Dict[str, str]],
    ) -> None:
        if len(solutions) >= self.options.max_solutions:
            return
        if self._states_explored >= self.options.max_states:
            self._stopped_by_state_limit = True
            self.certificate.add("state_limit", "maximum number of states reached", max_states=self.options.max_states)
            return

        self._states_explored += 1

        if self._is_complete(state):
            if self.options.allow_partial_solutions and any(
                state.assignment.get(x) == self.options.unknown_token for x in self.species
            ):
                self._accept_partial_solution(state, solutions, traces, rule_assignments)
            elif self._final_ok(state):
                sol = {x: state.assignment[x] for x in self.species}
                orbit_key = self.orbit_system.canonical_solution_key(sol)
                if self.options.orbit_collapse_solutions and orbit_key in self._seen_orbit_solution_keys:
                    self.certificate.add(
                        "orbit_duplicate_solution",
                        "complete assignment is equivalent to a previously accepted solution under species orbits",
                        details=sol,
                    )
                    logger.debug("orbit-equivalent solution skipped: %s", sol)
                    return
                if sol not in solutions:
                    solutions.append(sol)
                    self._seen_orbit_solution_keys.add(orbit_key)
                    if self.options.keep_traces:
                        traces.append(list(state.trace))
                    rule_assignments.append({k: ",".join(sorted(v)) for k, v in state.rule_support.items()})
                    self.certificate.add("solution", "accepted complete assignment", details=sol)
                    logger.info("solution %d accepted: %s", len(solutions), sol)
            return

        if (
            self.options.prune_pool_coverage
            and not (self.options.allow_partial_solutions and self.options.partial_ignore_pool_coverage)
            and not self._pool_coverage_possible(state)
        ):
            self._rejected_states += 1
            self.certificate.add("pool_coverage_impossible", "remaining letters cannot cover all unused pool molecules")
            return

        if (
            self.options.allow_partial_solutions
            and self.options.stop_when_frontier_exhausted
            and self._frontier_exhausted(state)
        ):
            self._accept_partial_solution(state, solutions, traces, rule_assignments)
            return

        letters = self._candidate_letters(state)
        if not letters:
            if self.options.allow_partial_solutions:
                self._accept_partial_solution(state, solutions, traces, rule_assignments)
            else:
                self._rejected_states += 1
                self.certificate.add("no_variable", "no selectable unassigned letter")
            return

        logger.debug(
            "branch state=%d candidate_letters=%s branch_width=%d",
            self._states_explored,
            letters,
            self.options.branch_variable_width,
        )

        # Important for generated-domain solving:
        #
        # When a true species is absent from the initial pool, choosing that
        # label too early can make the branch impossible because the correct
        # generated value is not in its domain yet.  Therefore we branch over a
        # small ordered set of promising frontier variables, not just over the
        # single best variable.  This allows a seed such as F to fire
        # F>>G+B and generate B before labels such as C are forced.
        for letter in letters:
            values = self._ordered_values(letter, state)
            logger.debug(
                "branch variable option state=%d letter=%s domain_size=%d values=%s",
                self._states_explored,
                letter,
                len(values),
                values[:30],
            )

            for value in values:
                if not self.options.allow_reuse and self._value_used_by_other(letter, value, state):
                    self.certificate.add("reuse_rejected", f"reuse forbidden for {letter}={value}", letters=[letter], value=value)
                    continue

                if not self._orbit_value_allowed(letter, value, state):
                    self.certificate.add(
                        "orbit_value_rejected",
                        "value rejected by orbit symmetry breaker",
                        letters=[letter],
                        value=value,
                        orbit=list(self.orbit_system.orbit_of(letter)),
                    )
                    logger.debug("orbit breaker rejected %s=%s", letter, value)
                    continue

                child = state.clone()
                child.assignment[letter] = value
                child.domains[letter] = {value}
                if self.options.keep_traces:
                    child.trace.append(f"assign {letter}={value}")
                logger.debug("assign %s=%s", letter, value)

                if self._propagate(child):
                    self._backtrack(child, solutions, traces, rule_assignments)
                    if len(solutions) >= self.options.max_solutions:
                        return
                    if self._stopped_by_state_limit:
                        return
                else:
                    self._rejected_states += 1

    def _is_complete(self, state: SearchState) -> bool:
        return all(x in state.assignment for x in self.species)

    def _final_ok(self, state: SearchState) -> bool:
        if any(state.assignment.get(x) == self.options.unknown_token for x in self.species):
            self.certificate.add("final_unknown_values", "strict final solution contains unknown values")
            return False
        if self.options.require_all_pool_used:
            used = set(state.assignment.values()) & self.pool_set
            if used != self.pool_set:
                missing = sorted(self.pool_set - used)
                self.certificate.add("final_pool_coverage", "not all initial pool molecules were used", missing=missing)
                return False

        if not self.options.allow_reuse:
            vals = list(state.assignment.values())
            if len(vals) != len(set(vals)):
                self.certificate.add("final_reuse", "duplicate molecule assignment in final solution")
                return False

        for reaction in self.problem.reactions:
            if self.options.check_formula_balance and not self._reaction_formula_balanced(reaction, state):
                self.certificate.add("final_formula_unbalanced", "assigned reaction is not formula-balanced", reaction=reaction.name)
                return False

            if self.options.enforce_forward_validation:
                ok, support = self._validate_reaction_forward(reaction, state)
                if not ok:
                    self.certificate.add(
                        "final_forward_validation_failed",
                        "assigned reaction is not supported in the abstract graph direction",
                        reaction=reaction.name,
                        reaction_text=reaction.text(),
                        lhs_values=[state.assignment[x] for x in reaction.lhs],
                        rhs_values=[state.assignment[x] for x in reaction.rhs],
                        forward_rule_uses=support,
                    )
                    return False
                state.rule_support[reaction.name].update(support)
            elif not state.rule_support.get(reaction.name):
                self.certificate.add("final_missing_rule_support", "reaction has no successful rule support", reaction=reaction.name)
                return False

        return True

    # ------------------------------------------------------------------
    # Propagation
    # ------------------------------------------------------------------
    def _propagate(self, state: SearchState) -> bool:
        changed = True
        applied: Set[Tuple[str, str, Tuple[str, ...]]] = set()

        while changed:
            changed = False

            ok, domains_changed = self._enforce_tuple_constraints(state)
            if not ok:
                return False
            changed = changed or domains_changed

            if self.options.use_formula_pruning:
                ok, formula_changed = self._enforce_formula_pruning(state)
                if not ok:
                    return False
                changed = changed or formula_changed

            if self.options.use_rule_support_pruning:
                ok, rsp_changed = self._enforce_rule_support_pruning(state)
                if not ok:
                    return False
                changed = changed or rsp_changed

            if self.options.use_partial_order:
                ok, po_changed = self._enforce_partial_order(state)
                if not ok:
                    return False
                changed = changed or po_changed

            if self.options.use_orbits and self.options.orbit_breaking:
                ok, orbit_changed = self._enforce_orbit_breaking(state)
                if not ok:
                    return False
                changed = changed or orbit_changed

            if self.options.auto_assign_singletons:
                ok, singleton_changed = self._auto_assign_singletons(state)
                if not ok:
                    return False
                changed = changed or singleton_changed

            for reaction in self.problem.reactions:
                for input_side in ("lhs", "rhs"):
                    side_letters = reaction.side(input_side)
                    if not self._side_complete(side_letters, state):
                        continue

                    input_values = tuple(state.assignment[x] for x in side_letters)
                    app_key = (reaction.name, input_side, input_values)
                    if app_key in applied or app_key in state.rule_gaps:
                        continue
                    applied.add(app_key)

                    generated = self._generate_for_side(reaction, input_side, input_values, state)
                    if generated is None:
                        return False
                    if generated:
                        changed = True

        return True

    def _auto_assign_singletons(self, state: SearchState) -> Tuple[bool, bool]:
        changed = False
        progress = True
        while progress:
            progress = False
            for letter in self.species:
                if letter in state.assignment:
                    continue
                domain = state.domains[letter]
                if not domain:
                    self.certificate.add("domain_empty", f"empty domain for {letter}", letters=[letter])
                    return False, changed
                if len(domain) == 1:
                    value = next(iter(domain))
                    if not self.options.allow_reuse and self._value_used_by_other(letter, value, state):
                        self.certificate.add("singleton_reuse_conflict", f"singleton {letter}={value} reuses existing value", letters=[letter], value=value)
                        return False, changed
                    if not self._orbit_value_allowed(letter, value, state):
                        self.certificate.add(
                            "singleton_orbit_conflict",
                            f"singleton {letter}={value} violates orbit symmetry breaker",
                            letters=[letter],
                            value=value,
                            orbit=list(self.orbit_system.orbit_of(letter)),
                        )
                        return False, changed
                    state.assignment[letter] = value
                    if self.options.keep_traces:
                        state.trace.append(f"auto {letter}={value}")
                    logger.debug("auto assign singleton %s=%s", letter, value)
                    changed = progress = True
        return True, changed

    def _generate_for_side(
        self,
        reaction: ReactionSpec,
        input_side: str,
        input_values: Tuple[str, ...],
        state: SearchState,
    ) -> Optional[bool]:
        output_side = reaction.opposite_side(input_side)
        output_letters = reaction.side(output_side)
        all_tuples: Set[Tuple[str, ...]] = set()
        support_labels: Set[str] = set()

        use_entries = self.rule_index.get(reaction, input_side)
        if not use_entries:
            # The graph direction is lhs -> rhs.  A complete rhs is useful only
            # when reverse/explicit-inverse inference is enabled.  If there are
            # no such inverse uses, skip it instead of treating it as a
            # contradiction; final directed validation will still check lhs->rhs.
            if input_side == "rhs":
                logger.debug(
                    "skip rhs-complete side without inverse rule uses: reaction=%s input=%s",
                    reaction.name,
                    input_values,
                )
                return False

            if self.options.allow_rule_gaps:
                self._record_rule_gap(
                    state,
                    reaction,
                    input_side,
                    input_values,
                    "no_compatible_rule_arity",
                    "no rule has compatible arity for this complete side",
                )
                return False
            self.certificate.add(
                "no_compatible_rule_arity",
                f"no rule has compatible arity for {reaction.name} from {input_side}",
                reaction=reaction.name,
                side=input_side,
                letters=list(reaction.side(input_side)),
            )
            return None

        logger.debug(
            "complete side ready: reaction=%s side=%s input=%s candidate_rule_uses=%s output_letters=%s",
            reaction.name,
            input_side,
            input_values,
            [use.label() for _, use in use_entries],
            output_letters,
        )

        for rule, use in use_entries:
            tuples = self.rule_cache.apply(rule, input_values, direction=use.direction)
            logger.debug(
                "rule use tried: reaction=%s rule=%s direction=%s input=%s generated=%d preview=%s",
                reaction.name,
                rule.name,
                use.direction,
                input_values,
                len(tuples),
                sorted(tuples)[:5],
            )
            if tuples:
                all_tuples |= tuples
                support_labels.add(use.label())

        allowed = {tup for tup in all_tuples if len(tup) == len(output_letters)}

        if not allowed:
            if self.options.allow_rule_gaps:
                self._record_rule_gap(
                    state,
                    reaction,
                    input_side,
                    input_values,
                    "rule_generation_empty",
                    "complete side could not generate the opposite side with the available rules",
                    candidate_rule_uses=[use.label() for _, use in use_entries],
                    output_letters=list(output_letters),
                )
                return False
            self.certificate.add(
                "rule_generation_empty",
                "complete side could not generate compatible opposite side",
                reaction=reaction.name,
                side=input_side,
                letters=list(output_letters),
                input_values=list(input_values),
                candidate_rule_uses=[use.label() for _, use in use_entries],
            )
            logger.debug("rule generation empty: reaction=%s side=%s input=%s", reaction.name, input_side, input_values)
            return None

        if not self.options.allow_generated:
            allowed = {tup for tup in allowed if all(v in self.pool_set for v in tup)}
            if not allowed:
                self.certificate.add(
                    "generated_disallowed",
                    "rule generated only molecules outside initial pool",
                    reaction=reaction.name,
                    side=input_side,
                    letters=list(output_letters),
                )
                return None

        # If output side is already fully assigned, this is a validation check.
        if all(x in state.assignment for x in output_letters):
            actual = tuple(state.assignment[x] for x in output_letters)
            if actual not in allowed:
                if self.options.allow_rule_gaps:
                    self._record_rule_gap(
                        state,
                        reaction,
                        input_side,
                        input_values,
                        "assigned_output_not_generated",
                        "assigned opposite side is unsupported by the available rules",
                        actual=list(actual),
                        generated_preview=[list(t) for t in sorted(allowed)[:20]],
                        generated_count=len(allowed),
                    )
                    return False
                self.certificate.add(
                    "assigned_output_not_generated",
                    "assigned opposite side is not among rule-generated tuples",
                    reaction=reaction.name,
                    side=input_side,
                    letters=list(output_letters),
                    input_values=list(input_values),
                    actual=list(actual),
                    generated_preview=[list(t) for t in sorted(allowed)[:20]],
                    generated_count=len(allowed),
                )
                logger.debug("assigned output not generated: %s %s actual=%s", reaction.name, input_side, actual)
                return None
            state.rule_support[reaction.name].update(support_labels)
            self._propagation_events += 1
            if self.options.keep_traces:
                state.trace.append(f"validate {reaction.name} {input_side}={input_values} -> {actual}")
            return False

        # Otherwise constrain/generate the output side as a coupled tuple relation.
        for letter, values in zip(output_letters, zip(*allowed)):
            if not self._domain_add_generated_then_intersect(state, letter, set(values), reaction.name):
                return None

        cname = f"{reaction.name}:{input_side}->{output_side}:{input_values}"
        if not any(c.name == cname for c in state.constraints):
            provenance = f"{reaction.name} from {input_side}={input_values} supports {output_letters}"
            state.constraints.append(TupleConstraint(cname, output_letters, allowed, provenance))
            self._constraint_events += 1

        state.rule_support[reaction.name].update(support_labels)
        for tup in allowed:
            for letter, value in zip(output_letters, tup):
                if value not in self.pool_set:
                    state.generated_by[letter].add(f"{reaction.name}:{input_side}->{output_side}")

        self._propagation_events += 1
        if self.options.keep_traces:
            state.trace.append(f"rule {reaction.name} {input_side}={input_values} -> {output_letters} {sorted(allowed)}")
        logger.debug(
            "propagate %s side=%s input=%s output=%s tuples=%d",
            reaction.name, input_side, input_values, output_letters, len(allowed)
        )
        return True

    def _domain_add_generated_then_intersect(self, state: SearchState, letter: str, supported: Set[str], reaction_name: str) -> bool:
        current = state.domains[letter]
        expanded = set(current)
        if self.options.allow_generated:
            expanded |= supported
        new_domain = expanded & supported
        if not new_domain:
            self.certificate.add(
                "domain_empty_after_rule",
                f"domain of {letter} emptied after rule support intersection",
                reaction=reaction_name,
                letters=[letter],
                supported=sorted(supported),
                current=sorted(current),
            )
            return False
        if new_domain != current:
            self._domain_prune_events += 1
            removed = sorted(current - new_domain)
            added = sorted(new_domain - current)
            self.certificate.add(
                "domain_update",
                f"domain of {letter} updated by rule support",
                reaction=reaction_name,
                letters=[letter],
                before=len(current),
                after=len(new_domain),
                removed=removed[:30],
                added=added[:30],
            )
            logger.debug(
                "domain update %s by %s: %d -> %d removed=%s added=%s",
                letter,
                reaction_name,
                len(current),
                len(new_domain),
                removed[:10],
                added[:10],
            )
        state.domains[letter] = new_domain
        return True

    def _enforce_tuple_constraints(self, state: SearchState) -> Tuple[bool, bool]:
        changed = False
        new_constraints: List[TupleConstraint] = []

        for constraint in state.constraints:
            filtered = constraint.filtered(state.assignment, state.domains)
            if not filtered.tuples:
                self.certificate.add(
                    "tuple_constraint_empty",
                    "tuple constraint lost all support",
                    letters=list(constraint.letters),
                    constraint=constraint.name,
                    provenance=constraint.provenance,
                )
                return False, changed

            if len(filtered.tuples) != len(constraint.tuples):
                changed = True

            for idx, letter in enumerate(filtered.letters):
                projection = {t[idx] for t in filtered.tuples}
                old = state.domains[letter]
                expanded = old | projection if self.options.allow_generated else old
                new = expanded & projection
                if not new:
                    self.certificate.add(
                        "domain_empty_after_tuple_projection",
                        f"domain of {letter} emptied by tuple projection",
                        letters=[letter],
                        constraint=constraint.name,
                    )
                    return False, changed
                if new != old:
                    state.domains[letter] = new
                    changed = True
                    self._domain_prune_events += 1

            new_constraints.append(filtered)

        state.constraints = new_constraints
        return True, changed


    def _closed_pool_effective(self) -> bool:
        mode = getattr(self.options, "closed_pool_mode", "auto")
        if mode not in {"auto", "off", "on"}:
            raise ValueError("closed_pool_mode must be one of: auto, off, on")
        if mode == "on":
            return True
        if mode == "off":
            return False
        # Auto means: the pool can cover every species and the user asks for
        # all pool molecules to be used.  This is the common benchmark setting.
        return (
            self.options.require_all_pool_used
            and len(self.pool_set) >= len(self.species)
            and not self.options.allow_partial_solutions
        )

    def _effective_rule_support_pruning_mode(self) -> str:
        mode = getattr(self.options, "rule_support_pruning_mode", "auto")
        if mode not in {"auto", "off", "domain"}:
            raise ValueError("rule_support_pruning_mode must be one of: auto, off, domain")
        if mode == "auto":
            # Rule-support pruning is sound for closed domains.  If generated
            # molecules are allowed, current domains may not yet contain future
            # generated values, so keep it off unless closed_pool_mode says the
            # benchmark is closed over the pool.
            if self.options.allow_generated and not self._closed_pool_effective():
                return "off"
            return "domain"
        return mode

    # ------------------------------------------------------------------
    # Domain-level SynReactor support pruning
    # ------------------------------------------------------------------
    def _enforce_rule_support_pruning(self, state: SearchState) -> Tuple[bool, bool]:
        """Prune domains using actual SynReactor support before branching.

        This is an arc-consistency approximation: for a reaction X+Y>>Z, keep
        a candidate value for X only if there exists some Y and Z in the current
        domains such that a forward SynReactor application of an arity-compatible
        rule can generate Z.  This never invents chemistry; all support is
        obtained by calling ``self.rule_cache.apply(...)``.  It is only enabled
        when domains are considered closed (usually allow_generated=False or
        closed_pool_mode=True).
        """
        if self.rule_support_pruning_mode == "off":
            return True, False

        changed = False
        event_budget = getattr(self.options, "max_rule_support_events_per_round", 1000)

        for reaction in self.problem.reactions:
            ok, changed_r = self._prune_reaction_by_rule_support(state, reaction, event_budget=event_budget)
            if not ok:
                return False, changed
            changed = changed or changed_r
        return True, changed

    def _domain_values_for_letters(self, state: SearchState, letters: Sequence[str]) -> List[List[str]]:
        values: List[List[str]] = []
        for letter in letters:
            if letter in state.assignment:
                values.append([state.assignment[letter]])
            else:
                vals = [v for v in state.domains.get(letter, set()) if v != self.options.unknown_token]
                values.append(sorted(vals))
        return values

    def _domain_product_size(self, value_lists: Sequence[Sequence[str]]) -> int:
        total = 1
        for vals in value_lists:
            total *= max(1, len(vals))
            if total > self.options.max_rule_support_domain_product:
                return total
        return total

    def _tuple_formula_balanced(self, lhs_values: Sequence[str], rhs_values: Sequence[str]) -> bool:
        try:
            return formula_equal(lhs_values, rhs_values)
        except Exception:
            return True

    def _prune_reaction_by_rule_support(
        self,
        state: SearchState,
        reaction: ReactionSpec,
        *,
        event_budget: int,
    ) -> Tuple[bool, bool]:
        # In strict directed solving, lhs->rhs is the only support that proves
        # the abstract reaction.  If the user enabled inverse inference, rhs can
        # also be used as a pruning source, but only with compatible rule uses.
        input_sides = ["lhs"]
        if self.options.allow_rule_reverse or self.options.allow_separate_inverse_rules:
            input_sides.append("rhs")

        changed = False
        for input_side in input_sides:
            use_entries = self.rule_index.get(reaction, input_side)
            if not use_entries:
                continue

            output_side = reaction.opposite_side(input_side)
            input_letters = tuple(reaction.side(input_side))
            output_letters = tuple(reaction.side(output_side))
            input_values_by_letter = self._domain_values_for_letters(state, input_letters)
            output_values_by_letter = self._domain_values_for_letters(state, output_letters)

            if any(not vals for vals in input_values_by_letter + output_values_by_letter):
                self.certificate.add(
                    "rule_support_empty_domain",
                    "empty domain before rule-support pruning",
                    reaction=reaction.name,
                    side=input_side,
                    letters=list(input_letters + output_letters),
                )
                return False, changed

            # Skip very large relations.  Formula pruning usually makes them
            # small enough after one or two rounds; skipping is conservative.
            prod_size = self._domain_product_size(input_values_by_letter)
            if prod_size > self.options.max_rule_support_domain_product:
                self._rule_support_skip_events += 1
                logger.debug(
                    "rule-support pruning skipped: reaction=%s side=%s input_product=%d max=%d",
                    reaction.name,
                    input_side,
                    prod_size,
                    self.options.max_rule_support_domain_product,
                )
                continue

            output_domain_tuples = set(product(*output_values_by_letter))
            if not output_domain_tuples:
                return False, changed

            supported_inputs_by_letter: Dict[str, Set[str]] = {l: set() for l in input_letters}
            supported_outputs_by_letter: Dict[str, Set[str]] = {l: set() for l in output_letters}
            any_support = False
            attempted = 0

            for input_tuple in product(*input_values_by_letter):
                if (
                    not self.options.allow_reuse
                    and len(set(input_letters)) == len(input_letters)
                    and len(set(input_tuple)) < len(input_tuple)
                ):
                    continue

                # Formula prefilter against current output domains.  This
                # prevents expensive SynReactor calls for impossible atom sums.
                # Disable automatically when the user explicitly disabled
                # formula-balance checking, because unit tests or coarse rules
                # may intentionally use non-balanced toy transforms.
                if self.options.rule_support_formula_prefilter and self.options.check_formula_balance:
                    possible_by_formula = False
                    for out_tuple in output_domain_tuples:
                        lhs_vals = input_tuple if input_side == "lhs" else out_tuple
                        rhs_vals = out_tuple if input_side == "lhs" else input_tuple
                        if self._tuple_formula_balanced(lhs_vals, rhs_vals):
                            possible_by_formula = True
                            break
                    if not possible_by_formula:
                        continue

                attempted += 1
                for rule, use in use_entries:
                    generated = self.rule_cache.apply(rule, tuple(input_tuple), direction=use.direction)
                    if not generated:
                        continue
                    matches = generated & output_domain_tuples
                    if not matches:
                        continue

                    any_support = True
                    for idx, letter in enumerate(input_letters):
                        supported_inputs_by_letter[letter].add(input_tuple[idx])
                    for out_tuple in matches:
                        for idx, letter in enumerate(output_letters):
                            supported_outputs_by_letter[letter].add(out_tuple[idx])

                    if len(supported_inputs_by_letter) + len(supported_outputs_by_letter) > event_budget:
                        # This guard protects certificates/logging, not search
                        # correctness.  Continue computing support normally.
                        pass

            if not any_support:
                # If the input side is not assigned, an empty relation means the
                # current domains are inconsistent with this reaction.  This is
                # a strong closed-pool contradiction.
                self.certificate.add(
                    "rule_support_reaction_unsat",
                    "no domain tuple has SynReactor support for this reaction",
                    reaction=reaction.name,
                    reaction_text=reaction.text(),
                    side=input_side,
                    input_product_size=prod_size,
                    attempted=attempted,
                )
                logger.debug(
                    "rule-support unsat: reaction=%s side=%s input_product=%d attempted=%d",
                    reaction.name,
                    input_side,
                    prod_size,
                    attempted,
                )
                return False, changed

            # Prune input and output domains to supported values.
            for letter, supported in {**supported_inputs_by_letter, **supported_outputs_by_letter}.items():
                if letter in state.assignment:
                    if state.assignment[letter] not in supported:
                        self.certificate.add(
                            "rule_support_assignment_wipeout",
                            "assigned value has no SynReactor support",
                            reaction=reaction.name,
                            letter=letter,
                            value=state.assignment[letter],
                        )
                        return False, changed
                    continue

                old = state.domains[letter]
                new_domain = set(old) & supported
                if self.options.unknown_token in old:
                    new_domain.add(self.options.unknown_token)
                if not new_domain:
                    self.certificate.add(
                        "rule_support_domain_wipeout",
                        "domain wiped out by SynReactor support pruning",
                        reaction=reaction.name,
                        letter=letter,
                        before=len(old),
                        removed_preview=sorted(old)[:20],
                    )
                    return False, changed

                if new_domain != old:
                    state.domains[letter] = new_domain
                    changed = True
                    self._rule_support_prune_events += 1
                    self._domain_prune_events += 1
                    removed = sorted(old - new_domain)
                    self.certificate.add(
                        "rule_support_prune",
                        "domain pruned by SynReactor support",
                        reaction=reaction.name,
                        letter=letter,
                        side=input_side,
                        before=len(old),
                        after=len(new_domain),
                        removed_preview=removed[:20],
                    )
                    logger.debug(
                        "rule-support prune %s/%s: %s %d -> %d",
                        reaction.name,
                        input_side,
                        letter,
                        len(old),
                        len(new_domain),
                    )

        return True, changed

    def _effective_formula_pruning_mode(self) -> str:
        mode = getattr(self.options, "formula_pruning_mode", "auto")
        if mode not in {"auto", "safe", "domain"}:
            raise ValueError("formula_pruning_mode must be one of: auto, safe, domain")
        if mode == "auto":
            # Domain-level formula pruning assumes the domain is closed.  If
            # generated molecules may appear later, aggressive pruning can remove
            # molecules that are not yet generated.  However, many benchmark
            # instances provide a closed pool with exactly one molecule per
            # species; in that case aggressive formula pruning is both sound and
            # essential for scalability.
            if self.options.allow_generated and not self._closed_pool_effective():
                return "safe"
            return "domain"
        return mode

    def _enforce_formula_pruning(self, state: SearchState) -> Tuple[bool, bool]:
        if self.formula_pruning_mode == "safe":
            # Assigned complete reactions are validated by _reaction_formula_balanced.
            return True, False

        ok, changed, events = self.formula_pruner.prune_fixpoint(
            state.domains,
            max_rounds=self.options.max_formula_pruning_rounds,
        )
        for event in events:
            payload = event.to_dict()
            kind = payload.pop("kind", "formula_prune")
            self.certificate.add(kind, "formula-balance domain pruning", **payload)
            logger.debug("%s: %s", kind, payload)
        if changed:
            self._formula_prune_events += sum(1 for e in events if e.kind == "formula_prune")
            self._domain_prune_events += sum(1 for e in events if e.kind == "formula_prune")
        return ok, changed

    def _effective_partial_order_mode(self) -> str:
        mode = getattr(self.options, "partial_order_mode", "auto")
        if mode not in {"auto", "safe", "domain"}:
            raise ValueError("partial_order_mode must be one of: auto, safe, domain")
        if mode == "auto":
            # Conservative default. Domain-level mass-order arc pruning is fast,
            # but it can be too aggressive for closed pools containing many
            # same-formula/isomeric molecules and coupled rule choices.  The
            # safe mode still validates assigned endpoints against the inferred
            # order, but does not delete unassigned pool values.  Users can
            # explicitly request ``partial_order_mode="domain"`` for smaller
            # closed-pool cases after checking diagnostics.
            return "safe"
        return mode

    def _enforce_partial_order(self, state: SearchState) -> Tuple[bool, bool]:
        if self.partial_order_mode == "safe":
            concrete_assignment = {
                k: v for k, v in state.assignment.items()
                if v != self.options.unknown_token
            }
            ok, events = self.order_pruner.validate_assigned(concrete_assignment)
            for event in events:
                self.certificate.add(
                    "partial_order_assignment_violation",
                    "assigned values violate inferred mass partial order",
                    **event,
                )
                logger.debug("partial_order_assignment_violation: %s", event)
            return ok, False

        if any(self.options.unknown_token in d for d in state.domains.values()):
            return True, False
        ok, changed, events = self.order_pruner.prune(state.domains)
        for event in events:
            kind = "partial_order_prune" if ok else "partial_order_wipeout"
            self.certificate.add(kind, "partial-order mass constraint applied", **event)
            logger.debug("%s: %s", kind, event)
        if changed:
            self._domain_prune_events += len(events)
        return ok, changed

    # ------------------------------------------------------------------
    # Orbit symmetry breaking
    # ------------------------------------------------------------------
    def _orbit_value_allowed(self, letter: str, value: str, state: SearchState) -> bool:
        """Check pairwise orbit lex constraints for a tentative assignment."""
        if not (self.options.use_orbits and self.options.orbit_breaking):
            return True
        if not self.orbit_break_pairs:
            return True

        temp = dict(state.assignment)
        temp[letter] = value

        for left, right in self.orbit_break_pairs:
            lv = temp.get(left)
            rv = temp.get(right)
            if lv is not None and rv is not None and lv > rv:
                return False
        return True

    def _enforce_orbit_breaking(self, state: SearchState) -> Tuple[bool, bool]:
        """Arc-prune domains against pairwise orbit lexical symmetry breakers.

        For each breaker pair ``left <= right``:
        - if left is assigned, right's domain must contain only values >= left;
        - if right is assigned, left's domain must contain only values <= right;
        - if both are assigned and left > right, the state is rejected.
        """
        if not self.orbit_break_pairs:
            return True, False

        changed = False
        for left, right in self.orbit_break_pairs:
            lv = state.assignment.get(left)
            rv = state.assignment.get(right)

            if lv is not None and rv is not None:
                if lv > rv:
                    self.certificate.add(
                        "orbit_assignment_violation",
                        "assigned values violate orbit symmetry breaker",
                        letters=[left, right],
                        left=left,
                        right=right,
                        left_value=lv,
                        right_value=rv,
                        orbit=list(self.orbit_system.orbit_of(left)),
                    )
                    logger.debug("orbit assignment violation: %s=%s > %s=%s", left, lv, right, rv)
                    return False, changed
                continue

            if lv is not None and right in state.domains and right not in state.assignment:
                old = state.domains[right]
                new = {v for v in old if lv <= v}
                if not new:
                    self.certificate.add(
                        "orbit_domain_wipeout",
                        "right-domain emptied by orbit symmetry breaker",
                        letters=[left, right],
                        left_value=lv,
                        removed=sorted(old),
                    )
                    return False, changed
                if new != old:
                    state.domains[right] = new
                    changed = True
                    self._orbit_prune_events += 1
                    self.certificate.add(
                        "orbit_prune",
                        "right-domain pruned by orbit symmetry breaker",
                        letters=[left, right],
                        left_value=lv,
                        removed=sorted(old - new),
                    )
                    logger.debug("orbit prune %s<=%s: removed from %s: %s", left, right, right, sorted(old - new))

            if rv is not None and left in state.domains and left not in state.assignment:
                old = state.domains[left]
                new = {v for v in old if v <= rv}
                if not new:
                    self.certificate.add(
                        "orbit_domain_wipeout",
                        "left-domain emptied by orbit symmetry breaker",
                        letters=[left, right],
                        right_value=rv,
                        removed=sorted(old),
                    )
                    return False, changed
                if new != old:
                    state.domains[left] = new
                    changed = True
                    self._orbit_prune_events += 1
                    self.certificate.add(
                        "orbit_prune",
                        "left-domain pruned by orbit symmetry breaker",
                        letters=[left, right],
                        right_value=rv,
                        removed=sorted(old - new),
                    )
                    logger.debug("orbit prune %s<=%s: removed from %s: %s", left, right, left, sorted(old - new))

        return True, changed

    # ------------------------------------------------------------------
    # Heuristics
    # ------------------------------------------------------------------
    def _candidate_letters(self, state: SearchState) -> List[str]:
        """Return a bounded ordered set of next variables to branch on.

        The difficult case is generated-domain solving.  A label may need to be
        assigned even before it directly completes a rule side.  In the toy
        benchmark, ``F>>G+B`` first constrains/generates ``B`` and ``G``; then
        assigning ``B`` makes ``A+B`` productive.  A pure "complete one side
        immediately" selector can miss this path by forcing unrelated singleton
        sides such as ``C>>...`` first.

        Therefore the selector is both *rule-aware* and *constraint-aware*:

        1. Productive frontier letters: assigning the letter completes a side
           that actually has compatible rule uses.
        2. Constrained/generated letters: the domain has already been narrowed
           by rule propagation or contains generated molecules.
        3. Ordinary fallback letters.

        If ``branch_only_frontier_letters`` is enabled, class (1) and, when
        requested, class (2) are still kept.  This preserves efficiency without
        losing the generated frontier path.
        """
        unassigned = [x for x in self.species if x not in state.assignment]
        if not unassigned:
            return []

        def key(letter: str) -> Tuple[int, int, int, int, int, int, int, str]:
            gain = self._completion_gain(letter, state)
            constrained = self._is_constrained_letter(letter, state)
            # Constrained/generated letters should be tried before arbitrary
            # frontier labels with full pool domains, because they often are the
            # bridge from a generated molecule to the next productive side.
            bucket = 0 if constrained else (1 if gain > 0 else 2)
            orbit_penalty = self._orbit_order_penalty(letter, state)
            return (
                bucket,
                orbit_penalty,
                len(state.domains[letter]),
                -gain,
                -self.partial_order.degree(letter),
                -self._degree(letter),
                0 if letter in state.generated_by else 1,
                letter,
            )

        ordered = sorted(unassigned, key=key)

        if self.options.branch_only_frontier_letters:
            active = [
                x for x in ordered
                if self._completion_gain(x, state) > 0
                or (
                    self.options.include_constrained_letters_in_frontier
                    and self._is_constrained_letter(x, state)
                )
            ]
            if active:
                ordered = active

        width = max(1, int(self.options.branch_variable_width))
        return ordered[:width]

    def _select_letter(self, state: SearchState) -> Optional[str]:
        unassigned = [x for x in self.species if x not in state.assignment]
        if not unassigned:
            return None

        def key(letter: str) -> Tuple[int, int, int, int, int, int, int, str]:
            gain = self._completion_gain(letter, state)
            constrained = self._is_constrained_letter(letter, state)
            bucket = 0 if constrained else (1 if gain > 0 else 2)
            orbit_penalty = self._orbit_order_penalty(letter, state)
            return (
                bucket,
                orbit_penalty,
                len(state.domains[letter]),
                -gain,
                -self.partial_order.degree(letter),
                -self._degree(letter),
                0 if letter in state.generated_by else 1,
                letter,
            )

        return min(unassigned, key=key)

    def _is_constrained_letter(self, letter: str, state: SearchState) -> bool:
        """Whether a letter has useful non-initial information.

        The initial domain is the whole pool.  A domain is considered
        constrained when rule/tuple propagation has narrowed it, or when it
        contains generated molecules absent from the initial pool.  Such
        variables are valuable bridge variables even if assigning them does not
        immediately complete a reaction side.
        """
        domain = state.domains.get(letter, set())
        if not domain:
            return False
        if domain != self.pool_set:
            return True
        if any(v not in self.pool_set for v in domain):
            return True
        if state.generated_by.get(letter):
            return True
        return False

    def _ordered_values(self, letter: str, state: SearchState) -> List[str]:
        values = list(state.domains[letter])

        def vkey(v: str) -> Tuple[int, int, str]:
            # Prefer pool values, then generated values. Within each group use
            # values that satisfy more tuple constraints first.
            in_pool = 0 if v in self.pool_set else 1
            support = -self._tuple_value_support(letter, v, state)
            return (in_pool, support, v)

        return sorted(values, key=vkey)

    def _completion_gain(self, letter: str, state: SearchState) -> int:
        gain = 0
        assigned_or_this = set(state.assignment) | {letter}
        for reaction in self.problem.reactions:
            if letter in reaction.lhs and set(reaction.lhs) <= assigned_or_this:
                if (not self.options.rule_aware_frontier) or self.rule_index.get(reaction, "lhs"):
                    gain += 1
            if letter in reaction.rhs and set(reaction.rhs) <= assigned_or_this:
                if (not self.options.rule_aware_frontier) or self.rule_index.get(reaction, "rhs"):
                    gain += 1
        return gain

    def _tuple_value_support(self, letter: str, value: str, state: SearchState) -> int:
        support = 0
        for c in state.constraints:
            if letter not in c.letters:
                continue
            idx = c.letters.index(letter)
            support += sum(1 for t in c.tuples if t[idx] == value)
        return support

    def _degree(self, letter: str) -> int:
        return sum(letter in r.species for r in self.problem.reactions)

    def _orbit_order_penalty(self, letter: str, state: SearchState) -> int:
        """Prefer assigning earlier members of a breakable orbit first."""
        if not (self.options.use_orbits and self.options.orbit_breaking):
            return 0
        orbit = self.orbit_system.orbit_of(letter)
        if len(orbit) <= 1 or len(orbit) > self.options.orbit_breaking_max_orbit_size:
            return 0
        idx = orbit.index(letter)
        earlier = orbit[:idx]
        return 1 if any(x not in state.assignment for x in earlier) else 0

    # ------------------------------------------------------------------
    # Partial / unknown completion
    # ------------------------------------------------------------------
    def _frontier_exhausted(self, state: SearchState) -> bool:
        """Return True when assigning any remaining letter would not activate a side.

        In partial mode this is the point where continuing the normal CSP would
        only enumerate arbitrary pool assignments for labels that cannot be
        reached by complete-side rule propagation.  We therefore stop and emit a
        partial certificate with those labels set to ``unknown_token``.
        """
        unassigned = [x for x in self.species if x not in state.assignment]
        if not unassigned:
            return False
        return all(self._completion_gain(x, state) == 0 for x in unassigned)

    def _accept_partial_solution(
        self,
        state: SearchState,
        solutions: List[Dict[str, str]],
        traces: List[List[str]],
        rule_assignments: List[Dict[str, str]],
    ) -> None:
        sol = {
            x: state.assignment.get(x, self.options.unknown_token)
            for x in self.species
        }
        unknowns = [x for x, v in sol.items() if v == self.options.unknown_token]

        # Do not report the same orbit-equivalent partial solution twice.
        orbit_key = self.orbit_system.canonical_solution_key(sol)
        if self.options.orbit_collapse_solutions and orbit_key in self._seen_orbit_solution_keys:
            self.certificate.add(
                "orbit_duplicate_partial_solution",
                "partial assignment is equivalent to a previously accepted partial solution under species orbits",
                unknown_count=len(unknowns),
            )
            return

        if sol not in solutions:
            solutions.append(sol)
            self._seen_orbit_solution_keys.add(orbit_key)
            if self.options.keep_traces:
                traces.append(list(state.trace))
            support = {k: ",".join(sorted(v)) for k, v in state.rule_support.items()}
            if state.rule_gaps:
                support["__rule_gaps__"] = ";".join(
                    f"{r}:{side}:{vals}" for r, side, vals in sorted(state.rule_gaps)
                )
            rule_assignments.append(support)
            self.certificate.add(
                "partial_solution",
                "accepted frontier-consistent partial assignment; unresolved labels were set to unknown_token",
                unknown_letters=unknowns,
                unknown_count=len(unknowns),
                assigned_count=len(self.species) - len(unknowns),
                rule_gap_count=len(state.rule_gaps),
                rule_gaps=[
                    {"reaction": r, "side": side, "input_values": list(vals)}
                    for r, side, vals in sorted(state.rule_gaps)
                ][:50],
                details=sol,
            )
            logger.info(
                "partial solution %d accepted: assigned=%d unknown=%d rule_gaps=%d",
                len(solutions), len(self.species) - len(unknowns), len(unknowns), len(state.rule_gaps)
            )

    def _record_rule_gap(
        self,
        state: SearchState,
        reaction: ReactionSpec,
        input_side: str,
        input_values: Tuple[str, ...],
        kind: str,
        message: str,
        **extra: object,
    ) -> None:
        app_key = (reaction.name, input_side, input_values)
        state.rule_gaps.add(app_key)
        # Avoid passing duplicate standard keys when callers include rich context.
        extra.pop("output_letters", None)
        extra.pop("output_side", None)
        self.certificate.add(
            "rule_gap",
            message,
            gap_kind=kind,
            reaction=reaction.name,
            side=input_side,
            input_values=list(input_values),
            output_side=reaction.opposite_side(input_side),
            output_letters=list(reaction.side(reaction.opposite_side(input_side))),
            **extra,
        )
        if self.options.allow_partial_solutions:
            for letter in reaction.side(reaction.opposite_side(input_side)):
                if letter not in state.assignment:
                    state.assignment[letter] = self.options.unknown_token
                    state.domains[letter] = {self.options.unknown_token}
                    if self.options.keep_traces:
                        state.trace.append(
                            f"unknown {letter} due to rule gap {reaction.name}:{input_side}"
                        )

        logger.debug(
            "rule gap recorded: reaction=%s side=%s input=%s kind=%s",
            reaction.name, input_side, input_values, kind
        )

    # ------------------------------------------------------------------
    # Validation and diagnostics
    # ------------------------------------------------------------------
    def _validate_reaction_forward(self, reaction: ReactionSpec, state: SearchState) -> Tuple[bool, Set[str]]:
        """Validate the assigned reaction in the abstract graph direction.

        Complete-side inference may use the RHS to infer the LHS.  That is useful
        for generating unknown precursors, but it does not by itself prove that
        the final assignment realizes the directed abstract reaction
        ``lhs >> rhs``.  This check applies only forward SynReactor calls from
        the assigned lhs molecules and requires the assigned rhs tuple to be
        generated.

        Implicit reverse use is intentionally not considered here.  If inverse
        chemistry is part of the rule pool, it should be present as a separate
        rule whose *forward* direction matches the abstract reaction.
        """
        if not all(x in state.assignment for x in (*reaction.lhs, *reaction.rhs)):
            return True, set()
        if any(state.assignment[x] == self.options.unknown_token for x in (*reaction.lhs, *reaction.rhs)):
            return True, set()

        lhs_values = tuple(state.assignment[x] for x in reaction.lhs)
        rhs_values = tuple(state.assignment[x] for x in reaction.rhs)
        support: Set[str] = set()

        for rule in self.problem.rules.values():
            if rule.lhs_count != len(reaction.lhs) or rule.rhs_count != len(reaction.rhs):
                continue
            generated = self.rule_cache.apply(rule, lhs_values, direction="forward")
            if rhs_values in generated:
                support.add(f"{rule.name}->lhs")
                logger.debug(
                    "forward final validation passed: reaction=%s rule=%s lhs=%s rhs=%s",
                    reaction.name,
                    rule.name,
                    lhs_values,
                    rhs_values,
                )

        return bool(support), support

    def _reaction_formula_balanced(self, reaction: ReactionSpec, state: SearchState) -> bool:
        if not all(x in state.assignment for x in (*reaction.lhs, *reaction.rhs)):
            return True
        if any(state.assignment[x] == self.options.unknown_token for x in (*reaction.lhs, *reaction.rhs)):
            return True
        lhs = [state.assignment[x] for x in reaction.lhs]
        rhs = [state.assignment[x] for x in reaction.rhs]
        return formula_equal(lhs, rhs)

    def _pool_coverage_possible(self, state: SearchState) -> bool:
        if not self.options.require_all_pool_used:
            return True
        used_pool = set(state.assignment.values()) & self.pool_set
        missing_pool = self.pool_set - used_pool
        unassigned = [x for x in self.species if x not in state.assignment]
        if len(missing_pool) > len(unassigned):
            return False
        # Every missing pool molecule must occur in at least one unassigned domain.
        for mol in missing_pool:
            if not any(mol in state.domains[x] for x in unassigned):
                return False
        return True

    def _side_complete(self, side_letters: Sequence[str], state: SearchState) -> bool:
        return all(
            x in state.assignment and state.assignment[x] != self.options.unknown_token
            for x in side_letters
        )

    def _value_used_by_other(self, letter: str, value: str, state: SearchState) -> bool:
        if value == self.options.unknown_token:
            return False
        return any(k != letter and v == value for k, v in state.assignment.items() if v != self.options.unknown_token)

    def _frontier_summary(self, state: SearchState) -> Dict[str, object]:
        complete = []
        almost = []
        dormant = []
        for reaction in self.problem.reactions:
            any_side_complete = False
            for side in ("lhs", "rhs"):
                letters = reaction.side(side)
                assigned = [x for x in letters if x in state.assignment]
                missing = [x for x in letters if x not in state.assignment]
                if not missing:
                    complete.append({"reaction": reaction.name, "side": side, "letters": list(letters)})
                    any_side_complete = True
                elif len(missing) == 1:
                    almost.append({"reaction": reaction.name, "side": side, "missing": missing, "assigned": assigned})
            if not any_side_complete:
                dormant.append(reaction.name)
        return {"complete_sides": complete, "almost_complete_sides": almost, "dormant_reactions": dormant}

    def _diagnosis(self, status: str, reason: str) -> Dict[str, object]:
        """Summarize the dominant reason a problem solved or failed."""
        counts = dict(self.certificate.event_counts)
        rejection_counts = {
            k: v
            for k, v in counts.items()
            if k not in {"solution", "initial_diagnostics"}
        }
        top = sorted(rejection_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]

        if status == "SOLVED":
            message = "At least one complete molecule/rule assignment satisfies the graph, rule support, pool coverage, formula, partial-order, and orbit checks."
        elif status == "PARTIAL":
            message = "The solver found at least one frontier-consistent partial assignment. Unreachable or unsupported labels were marked with the unknown token; inspect rule_gap and partial_solution certificate events."
        elif reason == "state_limit_reached":
            message = "The search stopped at max_states before proving satisfiable or unsatisfiable."
        elif top:
            message = f"No solution survived the search. Most frequent blocker: {top[0][0]} ({top[0][1]} events)."
        else:
            message = "No solution survived the search; no detailed rejection event dominated."

        return {
            "status": status,
            "reason": reason,
            "message": message,
            "top_event_counts": top,
            "state_limit_reached": self._stopped_by_state_limit,
        }

    def _build_info(self, solutions: List[Dict[str, str]]) -> Dict[str, object]:
        return {
            "solution_count": len(solutions),
            "states_explored": self._states_explored,
            "rejected_states": self._rejected_states,
            "propagation_events": self._propagation_events,
            "domain_prune_events": self._domain_prune_events,
            "formula_prune_events": self._formula_prune_events,
            "rule_support_prune_events": self._rule_support_prune_events,
            "rule_support_skip_events": self._rule_support_skip_events,
            "tuple_constraint_events": self._constraint_events,
            "orbit_prune_events": self._orbit_prune_events,
            "rule_cache_size": self.rule_cache.size,
            "rule_cache_hits": self.rule_cache.hits,
            "rule_cache_misses": self.rule_cache.misses,
            "pool_size": len(self.pool),
            "species_count": len(self.species),
            "reaction_count": len(self.problem.reactions),
            "rule_count": len(self.problem.rules),
            "partial_order_edge_count": len(self.partial_order.edges),
            "orbit_count": len(self.orbit_system.orbits),
            "nontrivial_orbit_count": len(self.orbit_system.nontrivial_orbits),
            "orbit_break_pair_count": len(self.orbit_break_pairs),
            "use_orbits": self.options.use_orbits,
            "orbit_backend": self.options.orbit_backend,
            "orbit_breaking": self.options.orbit_breaking,
            "orbit_breaking_max_orbit_size": self.options.orbit_breaking_max_orbit_size,
            "orbit_collapse_solutions": self.options.orbit_collapse_solutions,
            "allow_generated": self.options.allow_generated,
            "allow_rule_reverse": self.options.allow_rule_reverse,
            "allow_separate_inverse_rules": self.options.allow_separate_inverse_rules,
            "enforce_forward_validation": self.options.enforce_forward_validation,
            "branch_variable_width": self.options.branch_variable_width,
            "branch_only_frontier_letters": self.options.branch_only_frontier_letters,
            "rule_aware_frontier": self.options.rule_aware_frontier,
            "include_constrained_letters_in_frontier": self.options.include_constrained_letters_in_frontier,
            "allow_reuse": self.options.allow_reuse,
            "require_all_pool_used": self.options.require_all_pool_used,
            "allow_partial_solutions": self.options.allow_partial_solutions,
            "allow_rule_gaps": self.options.allow_rule_gaps,
            "stop_when_frontier_exhausted": self.options.stop_when_frontier_exhausted,
            "use_formula_pruning": self.options.use_formula_pruning,
            "formula_pruning_mode": getattr(self.options, "formula_pruning_mode", "auto"),
            "formula_pruning_effective_mode": self.formula_pruning_mode,
            "use_rule_support_pruning": self.options.use_rule_support_pruning,
            "rule_support_pruning_mode": getattr(self.options, "rule_support_pruning_mode", "auto"),
            "rule_support_pruning_effective_mode": self.rule_support_pruning_mode,
            "max_rule_support_domain_product": self.options.max_rule_support_domain_product,
            "rule_support_formula_prefilter": self.options.rule_support_formula_prefilter,
            "closed_pool_mode": getattr(self.options, "closed_pool_mode", "auto"),
            "closed_pool_effective": self._closed_pool_effective(),
            "use_partial_order": self.options.use_partial_order,
            "partial_order_mode": getattr(self.options, "partial_order_mode", "auto"),
            "partial_order_effective_mode": self.partial_order_mode,
            "max_states": self.options.max_states,
            "stopped_by_state_limit": self._stopped_by_state_limit,
        }
