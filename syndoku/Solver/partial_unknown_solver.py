from __future__ import annotations

import logging
from collections import Counter, deque
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .solver import SolveResult
from .partial_unknown_pruner import RuleSupportPruner
from ..Chem.formula import HillFormula
from ..Chem.reaction import Reaction
from ..Chem.utils import formulas_equal
from ..Constraint.base import Constraint
from ..Domain.domain import Domain
from ..Domain.domain_pruner import DomainPruner
from ..Domain.tuple_constraint import TupleConstraint
from ..Opt.letter_selector import LetterSelector
from ..Opt.problem import Problem
from ..PartialOrder.partial_order_pruner import PartialOrderPruner
from ..Symmetry import SymmetryBreaking
from ..TempConstraint.applicability import TemplateExecutionCache, TemplateUseIndex, rxn2temp
from ..TempConstraint.backend import ReactionBackend
from ..Utils.trace import PruningTrace

logger = logging.getLogger("syndoku.partial_unknown.solver")


@dataclass(frozen=True)
class PartialUnknownOptions:
    """
    Options for :class:`PartialUnknownSolver`.

    The defaults are conservative for generated-value solving. Domain-level
    template-support pruning and domain-level poset pruning stay disabled or
    safe unless explicitly requested.

    :param max_solutions: Maximum number of solutions to return.
    :type max_solutions: int
    :param max_states: Maximum number of search states to explore.
    :type max_states: int
    :param allow_reuse: Whether different letters may share the same candidate.
    :type allow_reuse: bool
    :param require_all_pool_used: Whether every original pool candidate must be
        used in a complete solution.
    :type require_all_pool_used: bool
    :param prune_pool_coverage: Whether to reject states that cannot cover the
        required original pool.
    :type prune_pool_coverage: bool
    :param allow_generated: Whether template-generated structures outside the
        original pool may be added to domains.
    :type allow_generated: bool
    :param allow_partial_solutions: Whether unresolved labels may be emitted as
        ``unknown_token``.
    :type allow_partial_solutions: bool
    :param allow_rule_gaps: Whether unsupported complete-side applications may
        create unknown outputs instead of immediate contradictions.
    :type allow_rule_gaps: bool
    :param stop_when_frontier_exhausted: Whether partial search should stop when
        no remaining letter can activate a template frontier.
    :type stop_when_frontier_exhausted: bool
    :param unknown_token: Token used for unresolved labels.
    :type unknown_token: str
    :param keep_traces: Whether to keep human-readable and structured traces.
    :type keep_traces: bool
    :param use_domain_pruning: Whether to use :class:`DomainPruner`.
    :type use_domain_pruning: bool
    :param domain_pruning_max_iters: Maximum initial domain-pruning rounds.
    :type domain_pruning_max_iters: int
    :param domain_pruning_incremental_max_iters: Maximum incremental pruning
        rounds after a domain/assignment revision. A value of ``1`` gives an
        incremental scheduler: each revision receives one cheap pruning pass.
    :type domain_pruning_incremental_max_iters: int
    :param formula_balance_pruning: Whether exhaustive formula-balance pruning is
        enabled inside :class:`DomainPruner`.
    :type formula_balance_pruning: bool
    :param max_formula_sums: Maximum formula sums for exhaustive formula pruning.
    :type max_formula_sums: int
    :param use_mass_pruning: Whether mass pruning is enabled in
        :class:`DomainPruner`.
    :type use_mass_pruning: bool
    :param mass_decimals: Decimal precision for mass quantization.
    :type mass_decimals: int
    :param use_poset_pruning: Whether partial-order pruning/validation is used.
    :type use_poset_pruning: bool
    :param partial_order_mode: One of ``"safe"``, ``"domain"``, or ``"off"``.
    :type partial_order_mode: str
    :param use_rule_support_pruning: Whether to use closed-domain template
        support pruning.
    :type use_rule_support_pruning: bool
    :param rule_support_pruning_mode: One of ``"auto"``, ``"off"``, or
        ``"domain"``.
    :type rule_support_pruning_mode: str
    :param closed_pool_mode: One of ``"auto"``, ``"off"``, or ``"on"``.
    :type closed_pool_mode: str
    :param relaxed_templates: Whether to use relaxed template arity matching.
    :type relaxed_templates: bool
    :param invert_template: Whether template reverse execution is allowed.
    :type invert_template: bool
    :param map_backwards: Whether explicit inverse templates may map RHS to LHS.
    :type map_backwards: bool

    **Example**

    .. code-block:: python

        >>> opts = PartialUnknownOptions(max_solutions=1)
        >>> opts.allow_partial_solutions
        True
    """

    max_solutions: int = 100
    max_states: int = 100_000

    allow_reuse: bool = False
    require_all_pool_used: bool = False
    prune_pool_coverage: bool = True

    allow_generated: bool = True
    allow_partial_solutions: bool = True
    allow_rule_gaps: bool = True
    stop_when_frontier_exhausted: bool = True
    unknown_token: str = "__UNKNOWN__"

    auto_assign_singletons: bool = True
    keep_traces: bool = False
    trace_preview_limit: int = 10

    use_domain_pruning: bool = True
    domain_pruning_max_iters: int = 5
    domain_pruning_incremental_max_iters: int = 1
    formula_balance_pruning: bool = False
    max_formula_sums: int = 200_000
    use_mass_pruning: bool = True
    mass_decimals: int = 5

    use_poset_pruning: bool = True
    partial_order_mode: str = "safe"
    poset_max_iters: int = 3

    use_rule_support_pruning: bool = False
    rule_support_pruning_mode: str = "auto"
    closed_pool_mode: str = "auto"
    max_rule_support_domain_product: int = 20_000
    rule_support_formula_prefilter: bool = True

    relaxed_templates: bool = True
    invert_template: bool = True
    map_backwards: bool = False
    allow_output_permutations: bool = True
    max_generated_tuples_per_application: int = 200
    enforce_forward_validation: bool = True
    check_formula_balance: bool = True

    use_symmetry: bool = True
    use_symmetry_no_good: bool = True
    use_symmetry_dominance: bool = True
    use_symmetry_lex_leader: bool = True
    symmetry_require_equal_init_domains: bool = True

    use_frequency: bool = True
    branch_variable_width: int = 2
    branch_only_frontier_letters: bool = False
    include_constrained_letters_in_frontier: bool = True

    max_certificate_events: int = 10_000


@dataclass
class CertificateEvent:
    """
    One diagnostic event stored in :class:`PartialUnknownCertificate`.

    :param kind: Event category.
    :type kind: str
    :param message: Human-readable event message.
    :type message: str
    :param payload: Structured event payload.
    :type payload: Dict[str, Any]
    """

    kind: str
    message: str
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the event to a JSON-friendly dictionary.

        :return: Serializable event dictionary.
        :rtype: Dict[str, Any]
        """
        return {"kind": self.kind, "message": self.message, **self.payload}


@dataclass
class PartialUnknownCertificate:
    """
    Lightweight certificate-style diagnostics for partial-unknown solving.

    The certificate mirrors the role of PartialUnk's certificate object but uses
    simple dictionaries and :class:`PruningTrace` objects so it fits SynDOKU's
    current code style.

    :param max_events: Maximum number of detailed events to retain.
    :type max_events: int
    :param events: Stored diagnostic events.
    :type events: List[CertificateEvent]
    :param event_counts: Event counts by kind.
    :type event_counts: Counter[str]
    :param finalized: Whether :meth:`finalize` has been called.
    :type finalized: bool
    """

    max_events: int = 10_000
    events: List[CertificateEvent] = field(default_factory=list)
    event_counts: Counter[str] = field(default_factory=Counter)
    finalized: bool = False

    def add(self, kind: str, message: str, **payload: Any) -> None:
        """
        Add a diagnostic event.

        :param kind: Event category.
        :type kind: str
        :param message: Human-readable event message.
        :type message: str
        :param payload: Structured event payload.
        :type payload: Any
        :return: None.
        :rtype: None
        """
        skind = str(kind)
        self.event_counts[skind] += 1
        if len(self.events) < self.max_events:
            self.events.append(CertificateEvent(skind, str(message), dict(payload)))

    def add_trace(self, trace: PruningTrace, message: str = "pruning trace") -> None:
        """
        Add a :class:`PruningTrace` as a certificate event.

        :param trace: Trace object to store.
        :type trace: PruningTrace
        :param message: Human-readable message.
        :type message: str
        :return: None.
        :rtype: None
        """
        payload = trace.to_dict()
        kind = str(payload.get("kind", "trace"))
        event = str(payload.get("event", "trace"))
        self.add(f"{kind}:{event}", message, trace=payload)

    def finalize(self, status: str, reason: str, **payload: Any) -> None:
        """
        Store a final status event.

        :param status: Final status label.
        :type status: str
        :param reason: Final reason label.
        :type reason: str
        :param payload: Additional final metadata.
        :type payload: Any
        :return: None.
        :rtype: None
        """
        if self.finalized:
            return
        self.finalized = True
        self.add("final", "solve finished", status=status, reason=reason, **payload)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the certificate to a JSON-friendly dictionary.

        :return: Serializable certificate dictionary.
        :rtype: Dict[str, Any]
        """
        return {
            "event_counts": dict(self.event_counts),
            "events": [event.to_dict() for event in self.events],
            "truncated": sum(self.event_counts.values()) > len(self.events),
            "max_events": self.max_events,
            "finalized": self.finalized,
        }


class CandidateFormulaCache:
    """
    Formula cache for original and generated candidates.

    Original candidates are read from ``problem.fpool``. Generated candidates are
    interpreted as SMILES and converted once with :meth:`HillFormula.from_smiles`.
    The merged mapping is exposed to formula, mass, and poset pruners through a
    lightweight problem view.

    :param base_fpool: Original candidate formula mapping.
    :type base_fpool: Mapping[str, Any]
    :param unknown_token: Token used for unknown assignments.
    :type unknown_token: str

    **Example**

    .. code-block:: python

        >>> cache = CandidateFormulaCache({"H2": HillFormula.parse("H2")})
        >>> cache.get("H2") is not None
        True
    """

    def __init__(
        self,
        base_fpool: Mapping[str, Any],
        *,
        unknown_token: str = "__UNKNOWN__",
    ) -> None:
        self.base_fpool: Dict[str, Any] = {str(k): v for k, v in base_fpool.items()}
        self.generated_fpool: Dict[str, Any] = {}
        self.unknown_token = str(unknown_token)
        self.hits = 0
        self.misses = 0
        self.failures = 0

    def mapping(self) -> Dict[str, Any]:
        """
        Return a merged formula mapping.

        :return: Mapping containing original and generated formulas.
        :rtype: Dict[str, Any]
        """
        out = dict(self.base_fpool)
        out.update(self.generated_fpool)
        return out

    def get(self, value: str) -> Optional[Any]:
        """
        Look up a formula without trying to create one.

        :param value: Candidate ID.
        :type value: str
        :return: Formula-like object or ``None``.
        :rtype: Optional[Any]
        """
        key = str(value)
        if key in self.base_fpool:
            self.hits += 1
            return self.base_fpool[key]
        if key in self.generated_fpool:
            self.hits += 1
            return self.generated_fpool[key]
        self.misses += 1
        return None

    def ensure(self, value: str) -> Optional[Any]:
        """
        Ensure that a candidate has a cached formula if possible.

        :param value: Candidate ID or generated SMILES.
        :type value: str
        :return: Formula-like object or ``None`` if formula creation failed.
        :rtype: Optional[Any]
        """
        key = str(value)
        if key == self.unknown_token:
            return None
        existing = self.get(key)
        if existing is not None:
            return existing
        try:
            formula = HillFormula.from_smiles(key)
        except Exception:
            self.failures += 1
            logger.debug("could not compute formula for generated candidate %s", key, exc_info=True)
            return None
        self.generated_fpool[key] = formula
        return formula


@dataclass
class PartialUnknownState:
    """
    Mutable search state for partial-unknown solving.

    :param assignment: Current letter-to-candidate assignment.
    :type assignment: Dict[str, str]
    :param domains: Current domains as sets.
    :type domains: Dict[str, Set[str]]
    :param constraints: Active generated tuple constraints.
    :type constraints: List[TupleConstraint]
    :param rule_support: Template labels supporting each reaction.
    :type rule_support: Dict[str, Set[str]]
    :param generated_by: Provenance labels for generated candidates.
    :type generated_by: Dict[str, Set[str]]
    :param rule_gaps: Complete-side applications that could not be supported.
    :type rule_gaps: Set[Tuple[str, str, Tuple[str, ...]]]
    :param trace: Human-readable branch trace.
    :type trace: List[str]
    :param frontier_queue: Queue of reaction sides to revisit.
    :type frontier_queue: Deque[Tuple[str, str]]
    :param queued_frontier: Set of queued reaction-side keys.
    :type queued_frontier: Set[Tuple[str, str]]
    :param applied_apps: Complete-side applications already processed.
    :type applied_apps: Set[Tuple[str, str, Tuple[str, ...]]]
    :param dirty_letters: Letters whose assignment/domain changed since the
        last stable propagation point.
    :type dirty_letters: Set[str]
    :param revision: Monotone revision counter incremented on domain changes.
    :type revision: int
    :param domain_prune_revision: Last revision seen by domain pruning.
    :type domain_prune_revision: int
    :param rule_support_revision: Last revision seen by rule-support pruning.
    :type rule_support_revision: int
    :param poset_revision: Last revision seen by poset pruning.
    :type poset_revision: int
    """

    assignment: Dict[str, str]
    domains: Dict[str, Set[str]]
    constraints: List[TupleConstraint] = field(default_factory=list)
    rule_support: Dict[str, Set[str]] = field(default_factory=dict)
    generated_by: Dict[str, Set[str]] = field(default_factory=dict)
    rule_gaps: Set[Tuple[str, str, Tuple[str, ...]]] = field(default_factory=set)
    trace: List[str] = field(default_factory=list)
    frontier_queue: Deque[Tuple[str, str]] = field(default_factory=deque)
    queued_frontier: Set[Tuple[str, str]] = field(default_factory=set)
    applied_apps: Set[Tuple[str, str, Tuple[str, ...]]] = field(default_factory=set)
    dirty_letters: Set[str] = field(default_factory=set)
    revision: int = 0
    domain_prune_revision: int = -1
    rule_support_revision: int = -1
    poset_revision: int = -1

    def clone(self) -> "PartialUnknownState":
        """
        Return a deep-enough copy for branching.

        :return: Cloned state.
        :rtype: PartialUnknownState
        """
        return PartialUnknownState(
            assignment=dict(self.assignment),
            domains={letter: set(values) for letter, values in self.domains.items()},
            constraints=[
                TupleConstraint(c.name, c.letters, set(c.tuples), c.provenance)
                for c in self.constraints
            ],
            rule_support={k: set(v) for k, v in self.rule_support.items()},
            generated_by={k: set(v) for k, v in self.generated_by.items()},
            rule_gaps=set(self.rule_gaps),
            trace=list(self.trace),
            frontier_queue=deque(self.frontier_queue),
            queued_frontier=set(self.queued_frontier),
            applied_apps=set(self.applied_apps),
            dirty_letters=set(self.dirty_letters),
            revision=int(self.revision),
            domain_prune_revision=int(self.domain_prune_revision),
            rule_support_revision=int(self.rule_support_revision),
            poset_revision=int(self.poset_revision),
        )


class _ProblemFPoolView:
    """
    Lightweight problem view with an extended ``fpool``.

    :param problem: Original SynDOKU problem.
    :type problem: Problem
    :param fpool: Candidate formula mapping to expose to pruners.
    :type fpool: Mapping[str, Any]
    :param allow_unknown: Whether to append the unknown token in domains.
    :type allow_unknown: bool
    :param unknown_token: Token used for unknown assignments.
    :type unknown_token: str
    """

    def __init__(
        self,
        problem: Problem,
        fpool: Mapping[str, Any],
        *,
        allow_unknown: bool,
        unknown_token: str,
    ) -> None:
        self._problem = problem
        self.fpool: Dict[str, Any] = {str(k): v for k, v in fpool.items()}
        self.allow_unknown = bool(allow_unknown)
        self.unknown_token = str(unknown_token)

    def __getattr__(self, name: str) -> Any:
        """
        Forward missing attributes to the wrapped problem.

        :param name: Attribute name.
        :type name: str
        :return: Attribute value from the wrapped problem.
        :rtype: Any
        """
        return getattr(self._problem, name)

    def domain(self) -> Domain:
        """
        Build a full domain over the extended ``fpool``.

        :return: Domain containing all current candidate IDs for every letter.
        :rtype: Domain
        """
        values = list(self.fpool.keys())
        if self.allow_unknown and self.unknown_token not in values:
            values.append(self.unknown_token)
        return Domain.from_mapping({str(L): values for L in self._problem.letters})

    def domain_from_mapping(self, mapping: Mapping[str, Iterable[str]]) -> Domain:
        """
        Build a :class:`Domain` from an explicit mapping.

        :param mapping: Letter-to-candidates mapping.
        :type mapping: Mapping[str, Iterable[str]]
        :return: Domain instance.
        :rtype: Domain
        """
        return Domain.from_mapping(mapping)


class PartialUnknownSolver:
    """
    Partial assignment solver with complete-side template propagation.

    This solver uses SynDOKU's existing abstractions: :class:`Problem`,
    :class:`DomainPruner`, :class:`PartialOrderPruner`, :class:`LetterSelector`,
    :class:`TemplateUseIndex`, :class:`TemplateExecutionCache`,
    :class:`TupleConstraint`, and :class:`SymmetryBreaking`.

    Improvements over the direct PartialUnk port include:

    - generated-candidate formula caching;
    - revision-based incremental pruning scheduling;
    - certificate-style diagnostics;
    - a generated-frontier queue for reaction-side propagation.

    :param problem: SynDOKU problem.
    :type problem: Problem
    :param backend: Optional template execution backend. Required when
        ``problem.tpool`` is non-empty and template propagation is desired.
    :type backend: Optional[ReactionBackend]
    :param constraints: Optional final constraints to check on complete
        assignments.
    :type constraints: Optional[Sequence[Constraint]]
    :param options: Optional solver options.
    :type options: Optional[PartialUnknownOptions]
    """

    def __init__(
        self,
        problem: Problem,
        backend: Optional[ReactionBackend] = None,
        constraints: Optional[Sequence[Constraint]] = None,
        options: Optional[PartialUnknownOptions] = None,
    ) -> None:
        self.problem = problem
        self.backend = backend
        self.constraints: Tuple[Constraint, ...] = tuple(constraints or ())
        self.options = options if options is not None else PartialUnknownOptions()
        self.unknown_token = str(self.options.unknown_token)

        self.pool_set: Set[str] = {str(k) for k in self.problem.fpool.keys()}
        self.formula_cache = CandidateFormulaCache(
            self.problem.fpool,
            unknown_token=self.unknown_token,
        )

        self.domain_pruner = DomainPruner(
            formula_balance_pruning=self.options.formula_balance_pruning,
            max_formula_sums=self.options.max_formula_sums,
            mass_pruning=self.options.use_mass_pruning,
            mass_decimals=self.options.mass_decimals,
        )

        self.poset_pruner: Optional[PartialOrderPruner] = None
        if getattr(problem, "mass_poset", None) is not None:
            self.poset_pruner = PartialOrderPruner(
                problem.mass_poset,
                mass_decimals=self.options.mass_decimals,
            )

        self.template_index: Optional[TemplateUseIndex] = None
        self.template_cache: Optional[TemplateExecutionCache] = None
        self.rule_support_pruner: Optional[RuleSupportPruner] = None
        if self.problem.tpool:
            if backend is None:
                raise ValueError(
                    "PartialUnknownSolver requires a ReactionBackend when problem.tpool is non-empty."
                )
            self.template_index = TemplateUseIndex(
                self.problem.reactions,
                self.problem.tpool,
                relaxed=self.options.relaxed_templates,
                invert_template=self.options.invert_template,
                map_backwards=self.options.map_backwards,
            )
            self.template_cache = TemplateExecutionCache(
                backend,
                allow_output_permutations=self.options.allow_output_permutations,
                max_tuples=self.options.max_generated_tuples_per_application,
            )
            self.rule_support_pruner = RuleSupportPruner(
                self.template_index,
                self.template_cache,
                max_domain_product=self.options.max_rule_support_domain_product,
                allow_reuse=self.options.allow_reuse,
                preserve_unknown=True,
                formula_prefilter=self.options.rule_support_formula_prefilter,
                unknown_token=self.unknown_token,
            )

        self.symmetry: Optional[SymmetryBreaking] = None
        self._seen_solution_keys: Set[Tuple[Tuple[str, str], ...]] = set()

        self._reaction_by_key: Dict[str, Reaction] = {
            reaction.rxn_str: reaction for reaction in self.problem.reactions
        }
        self._frontier_by_letter: Dict[str, Set[Tuple[str, str]]] = {
            str(L): set() for L in self.problem.letters
        }
        self._all_frontier_keys: Set[Tuple[str, str]] = set()
        self._build_frontier_index()

        self._states_explored = 0
        self._rejected_states = 0
        self._propagation_events = 0
        self._domain_prune_events = 0
        self._tuple_constraint_events = 0
        self._rule_gap_events = 0
        self._partial_solution_events = 0
        self._frontier_events = 0
        self._stopped_by_state_limit = False
        self._trace_events: List[PruningTrace] = []
        self.certificate = PartialUnknownCertificate(
            max_events=self.options.max_certificate_events,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self, stop_at_first: bool = False) -> SolveResult:
        """
        Solve the partial-unknown assignment problem.

        :param stop_at_first: Whether to stop after the first accepted solution.
        :type stop_at_first: bool
        :return: SynDOKU ``SolveResult``.
        :rtype: SolveResult
        """
        start = perf_counter()
        self.certificate.add(
            "start",
            "partial-unknown solve started",
            letters=list(self.problem.letters),
            reaction_count=len(self.problem.reactions),
            pool_size=len(self.pool_set),
            template_count=len(self.problem.tpool),
        )

        domains = self._initial_domains()
        domains = self._run_initial_pruning(domains)
        self._init_symmetry(domains)

        state = PartialUnknownState(assignment={}, domains=domains)
        self._enqueue_all_frontier(state)
        ok = self._propagate(state, depth=0)

        solutions: List[Dict[str, str]] = []
        traces: List[List[str]] = []
        rule_assignments: List[Dict[str, str]] = []

        if ok:
            self._backtrack(
                state,
                solutions,
                traces,
                rule_assignments,
                stop_at_first=stop_at_first,
                depth=0,
            )
        else:
            self.certificate.add("initial_contradiction", "initial propagation failed")

        elapsed = perf_counter() - start
        status, reason = self._status_reason(ok, solutions)
        info = self._build_info(status, reason, solutions, traces, rule_assignments)
        self.certificate.finalize(
            status,
            reason,
            solution_count=len(solutions),
            states_explored=self._states_explored,
            rejected_states=self._rejected_states,
        )
        info["certificate"] = self.certificate.to_dict()

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="partial_unknown",
            info=info,
        )

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _build_frontier_index(self) -> None:
        """
        Build the letter-to-reaction-side frontier index.

        :return: None.
        :rtype: None
        """
        for reaction in self.problem.reactions:
            for side in ("lhs", "rhs"):
                key = (reaction.rxn_str, side)
                self._all_frontier_keys.add(key)
                for letter in set(self._expanded_side_letters(reaction, side)):
                    self._frontier_by_letter.setdefault(letter, set()).add(key)

    def _problem_view(self) -> _ProblemFPoolView:
        """
        Return a problem view whose ``fpool`` includes generated candidates.

        :return: Problem-like object exposing the current dynamic ``fpool``.
        :rtype: _ProblemFPoolView
        """
        return _ProblemFPoolView(
            self.problem,
            self.formula_cache.mapping(),
            allow_unknown=(
                bool(getattr(self.problem, "allow_unknown", False))
                or self.options.allow_partial_solutions
            ),
            unknown_token=self.unknown_token,
        )

    def _initial_domains(self) -> Dict[str, Set[str]]:
        """
        Build initial domains from the original pool.

        :return: Mapping from each letter to its initial candidate set.
        :rtype: Dict[str, Set[str]]
        """
        base = [str(k) for k in self.problem.fpool.keys()]
        if self.options.allow_partial_solutions and self.unknown_token not in base:
            base.append(self.unknown_token)
        return {str(L): set(base) for L in self.problem.letters}

    def _run_initial_pruning(self, domains: Dict[str, Set[str]]) -> Dict[str, Set[str]]:
        """
        Run initial formula/mass pruning and optional poset pruning.

        :param domains: Initial domains.
        :type domains: Dict[str, Set[str]]
        :return: Pruned initial domains.
        :rtype: Dict[str, Set[str]]
        """
        if self.options.use_domain_pruning:
            before = self._domains_to_lists(domains)
            pruned = self.domain_pruner.iterative_prune(
                self._problem_view(),
                domains=before,
                assigned=None,
                max_iters=self.options.domain_pruning_max_iters,
                traces=self.options.keep_traces,
                trace_preview_limit=self.options.trace_preview_limit,
            )
            domains = self._lists_to_domains(pruned)
            self._consume_pruner_traces()
            self.certificate.add(
                "initial_domain_pruning",
                "initial DomainPruner pass completed",
                domain_sizes=self._domain_sizes(domains),
            )

        if self._poset_domain_pruning_enabled() and self.poset_pruner is not None:
            result = self.poset_pruner.iterative_prune(
                self._problem_view(),
                domains=self._domains_to_lists(domains),
                assigned=None,
                max_iters=self.options.poset_max_iters,
                traces=self.options.keep_traces,
                trace_preview_limit=self.options.trace_preview_limit,
            )
            if isinstance(result, tuple):
                pruned, traces = result
                self._extend_trace_events(traces)
            else:
                pruned = result
            domains = self._lists_to_domains(pruned)
            self.certificate.add(
                "initial_poset_pruning",
                "initial partial-order domain pruning completed",
                domain_sizes=self._domain_sizes(domains),
            )

        return domains

    def _init_symmetry(self, domains: Dict[str, Set[str]]) -> None:
        """
        Initialize symmetry-breaking helpers.

        :param domains: Initial domains after pruning.
        :type domains: Dict[str, Set[str]]
        :return: None.
        :rtype: None
        """
        if not self.options.use_symmetry:
            return
        if not getattr(self.problem, "symmetry_orbits", None):
            return

        def value_key(cid: str) -> Tuple[Any, ...]:
            try:
                formula = self.formula_cache.get(str(cid))
                mass = formula.monoisotopic_mass() if formula is not None else None
                return (float(mass), str(cid)) if mass is not None else (str(cid),)
            except Exception:
                return (str(cid),)

        self.symmetry = SymmetryBreaking.from_orbits(
            self.problem.symmetry_orbits,
            domains_at_init=self._domains_to_lists(domains),
            value_key=value_key,
            enforce_orbit_order=self.options.use_symmetry_lex_leader,
            sbds_enabled=self.options.use_symmetry_no_good,
            sbdd_enabled=self.options.use_symmetry_dominance,
            require_equal_init_domains=self.options.symmetry_require_equal_init_domains,
        )
        self.certificate.add(
            "symmetry_initialized",
            "symmetry-breaking helpers initialized",
            orbit_count=len(getattr(self.problem, "symmetry_orbits", ())),
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def _backtrack(
        self,
        state: PartialUnknownState,
        solutions: List[Dict[str, str]],
        traces: List[List[str]],
        rule_assignments: List[Dict[str, str]],
        *,
        stop_at_first: bool,
        depth: int,
    ) -> bool:
        """
        Recursive DFS search.

        :param state: Current search state.
        :type state: PartialUnknownState
        :param solutions: Accumulated solutions.
        :type solutions: List[Dict[str, str]]
        :param traces: Accumulated human-readable traces.
        :type traces: List[List[str]]
        :param rule_assignments: Accumulated rule-support summaries.
        :type rule_assignments: List[Dict[str, str]]
        :param stop_at_first: Whether to stop at the first solution.
        :type stop_at_first: bool
        :param depth: Current search depth.
        :type depth: int
        :return: Whether the caller should stop searching.
        :rtype: bool
        """
        if len(solutions) >= self.options.max_solutions:
            return True
        if self._states_explored >= self.options.max_states:
            self._stopped_by_state_limit = True
            self.certificate.add("state_limit", "maximum number of search states reached")
            return True

        self._states_explored += 1

        if self._is_complete(state):
            if self._has_unknown(state.assignment):
                if self.options.allow_partial_solutions:
                    self._accept_partial_solution(state, solutions, traces, rule_assignments)
                    return stop_at_first
                self._reject_state("complete_unknown_not_allowed", state, depth=depth)
                return False
            if self._final_ok(state, depth=depth):
                self._accept_complete_solution(state, solutions, traces, rule_assignments)
                return stop_at_first
            self._reject_state("final_validation_failed", state, depth=depth)
            return False

        if (
            self.options.prune_pool_coverage
            and not self.options.allow_partial_solutions
            and not self._pool_coverage_possible(state)
        ):
            self._reject_state("pool_coverage_impossible", state, depth=depth)
            return False

        if (
            self.options.allow_partial_solutions
            and self.options.stop_when_frontier_exhausted
            and self._frontier_exhausted(state)
        ):
            self._accept_partial_solution(state, solutions, traces, rule_assignments)
            return stop_at_first

        letters = self._candidate_letters(state)
        if not letters:
            if self.options.allow_partial_solutions:
                self._accept_partial_solution(state, solutions, traces, rule_assignments)
                return stop_at_first
            self._reject_state("no_selectable_letter", state, depth=depth)
            return False

        for letter in letters:
            for value in self._ordered_values(letter, state):
                if not self.options.allow_reuse and self._value_used_by_other(letter, value, state):
                    self.certificate.add(
                        "reuse_rejected",
                        "candidate value already used by another letter",
                        depth=depth,
                        letter=letter,
                        value=value,
                    )
                    continue
                if value == self.unknown_token and not self.options.allow_partial_solutions:
                    continue

                child = state.clone()
                self._assign_value(child, letter, value, depth=depth + 1, automatic=False)

                if self.symmetry is not None:
                    dom_lists = self._domains_to_lists(child.domains)
                    if not self.symmetry.pre_branch(
                        dom_lists,
                        child.assignment,
                        focus_letter=letter,
                    ):
                        self._reject_state("symmetry_pre_branch", child, depth=depth + 1, focus_letter=letter)
                        if self.options.use_symmetry_no_good:
                            self.symmetry.post_failure(child.assignment, focus_letter=letter)
                        continue
                    child.domains = self._lists_to_domains(dom_lists)

                if self._propagate(child, depth=depth + 1):
                    should_stop = self._backtrack(
                        child,
                        solutions,
                        traces,
                        rule_assignments,
                        stop_at_first=stop_at_first,
                        depth=depth + 1,
                    )
                    if should_stop:
                        return True
                else:
                    self._reject_state("propagation_failed", child, depth=depth + 1, focus_letter=letter)
                    if self.symmetry is not None and self.options.use_symmetry_no_good:
                        self.symmetry.post_failure(child.assignment, focus_letter=letter)

                if self.symmetry is not None and self.options.use_symmetry_dominance:
                    self.symmetry.mark_done(child.assignment)

        return False

    # ------------------------------------------------------------------
    # Propagation
    # ------------------------------------------------------------------

    def _propagate(self, state: PartialUnknownState, *, depth: int) -> bool:
        """
        Run propagation to a fixpoint using revision scheduling and frontier queue.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: Whether the state remains feasible.
        :rtype: bool
        """
        self._enqueue_all_frontier(state)

        while True:
            start_revision = state.revision
            progress = False

            ok, changed = self._enforce_basic_domains(state, depth=depth)
            if not ok:
                return False
            progress = progress or changed

            ok, changed = self._enforce_tuple_constraints(state, depth=depth)
            if not ok:
                return False
            progress = progress or changed

            if self.options.use_domain_pruning:
                ok, changed = self._enforce_domain_pruning(state, depth=depth)
                if not ok:
                    return False
                progress = progress or changed

            if self._rule_support_pruning_enabled():
                ok, changed = self._enforce_rule_support_pruning(state, depth=depth)
                if not ok:
                    return False
                progress = progress or changed

            if self.options.use_poset_pruning and self.poset_pruner is not None:
                ok, changed = self._enforce_poset(state, depth=depth)
                if not ok:
                    return False
                progress = progress or changed

            if self.symmetry is not None and self.options.use_symmetry_lex_leader:
                ok, changed = self._enforce_symmetry_forward_pruning(state, depth=depth)
                if not ok:
                    return False
                progress = progress or changed

            if self.options.auto_assign_singletons:
                ok, changed = self._auto_assign_singletons(state, depth=depth)
                if not ok:
                    return False
                progress = progress or changed

            ok, changed = self._process_frontier_queue(state, depth=depth)
            if not ok:
                return False
            progress = progress or changed

            if self._any_empty_unassigned_domain(state):
                return False

            stable = (
                not progress
                and state.revision == start_revision
                and not state.frontier_queue
                and state.domain_prune_revision >= state.revision
                and state.rule_support_revision >= state.revision
                and state.poset_revision >= state.revision
            )
            if stable:
                state.dirty_letters.clear()
                return True

    def _touch_state(self, state: PartialUnknownState, letters: Iterable[str]) -> None:
        """
        Mark a state revision and enqueue frontier sides for changed letters.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param letters: Changed letters.
        :type letters: Iterable[str]
        :return: None.
        :rtype: None
        """
        touched = {str(L) for L in letters}
        if not touched:
            return
        state.revision += 1
        state.dirty_letters.update(touched)
        for letter in touched:
            self._enqueue_letter(state, letter)

    def _set_domain(
        self,
        state: PartialUnknownState,
        letter: str,
        values: Iterable[str],
        *,
        depth: int,
        event: str,
        reaction: Optional[Reaction] = None,
        reason: Optional[str] = None,
        trace: bool = True,
    ) -> bool:
        """
        Replace one domain and update incremental propagation metadata.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param letter: Letter whose domain should be replaced.
        :type letter: str
        :param values: New candidate values.
        :type values: Iterable[str]
        :param depth: Search depth.
        :type depth: int
        :param event: Trace/certificate event name.
        :type event: str
        :param reaction: Optional source reaction.
        :type reaction: Optional[Reaction]
        :param reason: Optional reason.
        :type reason: Optional[str]
        :param trace: Whether to emit a structured trace event.
        :type trace: bool
        :return: Whether the domain changed.
        :rtype: bool
        """
        sletter = str(letter)
        old = set(state.domains.get(sletter, set()))
        new = {str(v) for v in values}
        if old == new:
            return False
        state.domains[sletter] = new
        self._touch_state(state, [sletter])
        self._domain_prune_events += 1
        if trace and self.options.keep_traces:
            trace_event = PruningTrace.domain(
                event=event,
                reaction=reaction,
                before={sletter: sorted(old)},
                after={sletter: sorted(new)},
                depth=depth,
                assignment=state.assignment,
                reason=reason,
                preview_limit=self.options.trace_preview_limit,
            )
            self._trace_events.append(trace_event)
            self.certificate.add_trace(trace_event, message="domain changed")
        return True

    def _assign_value(
        self,
        state: PartialUnknownState,
        letter: str,
        value: str,
        *,
        depth: int,
        automatic: bool,
    ) -> None:
        """
        Assign one letter and update queue/revision metadata.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param letter: Letter to assign.
        :type letter: str
        :param value: Candidate value.
        :type value: str
        :param depth: Search depth.
        :type depth: int
        :param automatic: Whether this is an automatic singleton assignment.
        :type automatic: bool
        :return: None.
        :rtype: None
        """
        sletter = str(letter)
        svalue = str(value)
        state.assignment[sletter] = svalue
        self._set_domain(
            state,
            sletter,
            [svalue],
            depth=depth,
            event="auto_assign" if automatic else "assign",
            reason="singleton assignment" if automatic else "branch assignment",
            trace=False,
        )
        if self.options.keep_traces:
            state.trace.append(("auto" if automatic else "assign") + f" {sletter}={svalue}")
        self.certificate.add(
            "auto_assign" if automatic else "assign",
            "letter assigned",
            depth=depth,
            letter=sletter,
            value=svalue,
        )

    def _enforce_basic_domains(
        self,
        state: PartialUnknownState,
        *,
        depth: int,
    ) -> Tuple[bool, bool]:
        """
        Enforce assigned singleton domains and all-different forward checking.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: ``(ok, changed)``.
        :rtype: Tuple[bool, bool]
        """
        changed = False
        for letter, value in list(state.assignment.items()):
            if state.domains.get(letter, set()) != {value}:
                changed = self._set_domain(
                    state,
                    letter,
                    [value],
                    depth=depth,
                    event="assigned_singleton",
                    reason="assigned letters must have singleton domains",
                    trace=False,
                ) or changed

            if not self.options.allow_reuse and value != self.unknown_token:
                for other in self.problem.letters:
                    other = str(other)
                    if other == letter or other in state.assignment:
                        continue
                    old = set(state.domains.get(other, set()))
                    if value in old:
                        new = old - {value}
                        if not new:
                            return False, changed
                        changed = self._set_domain(
                            state,
                            other,
                            new,
                            depth=depth,
                            event="all_different",
                            reason=f"removed value already assigned to {letter}",
                        ) or changed
        return True, changed

    def _enforce_tuple_constraints(
        self,
        state: PartialUnknownState,
        *,
        depth: int,
    ) -> Tuple[bool, bool]:
        """
        Filter tuple constraints and project their supports to domains.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: ``(ok, changed)``.
        :rtype: Tuple[bool, bool]
        """
        changed = False
        new_constraints: List[TupleConstraint] = []

        for constraint in state.constraints:
            filtered = constraint.filtered(state.assignment, state.domains)
            if not filtered.tuples:
                self.certificate.add(
                    "tuple_constraint_empty",
                    "tuple constraint lost all support",
                    depth=depth,
                    constraint=constraint.name,
                    letters=list(constraint.letters),
                )
                return False, changed
            if len(filtered.tuples) != len(constraint.tuples):
                changed = True

            for idx, letter in enumerate(filtered.letters):
                projection = {str(t[idx]) for t in filtered.tuples}
                old = set(state.domains.get(letter, set()))
                expanded = old | projection if self.options.allow_generated else old
                new_domain = expanded & projection
                if not new_domain:
                    return False, changed
                changed = self._set_domain(
                    state,
                    letter,
                    new_domain,
                    depth=depth,
                    event="tuple_projection",
                    reason="tuple constraint projection",
                ) or changed
            new_constraints.append(filtered)

        state.constraints = new_constraints
        return True, changed

    def _enforce_domain_pruning(
        self,
        state: PartialUnknownState,
        *,
        depth: int,
    ) -> Tuple[bool, bool]:
        """
        Run scheduled incremental domain pruning.

        The underlying :class:`DomainPruner` still sees the full domain because
        its internal formula/mass patterns are global. Incrementality is handled
        by a state revision: the pruner runs only after a domain or assignment
        change, and only for ``domain_pruning_incremental_max_iters`` rounds.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: ``(ok, changed)``.
        :rtype: Tuple[bool, bool]
        """
        if state.domain_prune_revision >= state.revision:
            return True, False

        target_revision = state.revision
        before = {L: set(vs) for L, vs in state.domains.items()}
        try:
            pruned = self.domain_pruner.iterative_prune(
                self._problem_view(),
                domains=self._domains_to_lists(state.domains),
                assigned=state.assignment,
                max_iters=max(1, int(self.options.domain_pruning_incremental_max_iters)),
                traces=self.options.keep_traces,
                depth=depth,
                trace_preview_limit=self.options.trace_preview_limit,
            )
        except Exception:
            logger.debug("domain pruning failed", exc_info=True)
            self.certificate.add("domain_pruning_error", "DomainPruner raised an exception", depth=depth)
            return False, False

        self._consume_pruner_traces()
        changed = self._merge_pruned_domains(
            state,
            before,
            self._lists_to_domains(pruned),
            depth=depth,
            event="domain_pruner",
            reason="incremental DomainPruner pass",
        )
        state.domain_prune_revision = target_revision
        return (not self._any_empty_unassigned_domain(state)), changed

    def _enforce_rule_support_pruning(
        self,
        state: PartialUnknownState,
        *,
        depth: int,
    ) -> Tuple[bool, bool]:
        """
        Run scheduled closed-domain template-support pruning.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: ``(ok, changed)``.
        :rtype: Tuple[bool, bool]
        """
        if self.rule_support_pruner is None:
            return True, False
        if state.rule_support_revision >= state.revision:
            return True, False

        target_revision = state.revision
        dirty_reactions = self._reactions_for_letters(state.dirty_letters)
        before = {L: set(vs) for L, vs in state.domains.items()}
        ok, _ = self.rule_support_pruner.prune(
            self._problem_view(),
            state.domains,
            state.assignment,
            reactions=dirty_reactions or None,
            allow_rhs_inference=(self.options.invert_template or self.options.map_backwards),
            trace_events=self._trace_events if self.options.keep_traces else None,
            depth=depth,
            preview_limit=self.options.trace_preview_limit,
        )
        if not ok:
            self.certificate.add("rule_support_contradiction", "rule-support pruning found no support", depth=depth)
            return False, False

        changed = self._merge_pruned_domains(
            state,
            before,
            state.domains,
            depth=depth,
            event="rule_support_pruner",
            reason="closed-domain rule support pruning",
            emit_trace=False,
        )
        state.rule_support_revision = target_revision
        return True, changed

    def _enforce_poset(
        self,
        state: PartialUnknownState,
        *,
        depth: int,
    ) -> Tuple[bool, bool]:
        """
        Run scheduled partial-order validation or domain pruning.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: ``(ok, changed)``.
        :rtype: Tuple[bool, bool]
        """
        if self.poset_pruner is None or self.options.partial_order_mode == "off":
            state.poset_revision = state.revision
            return True, False
        if state.poset_revision >= state.revision:
            return True, False

        target_revision = state.revision
        if self.options.partial_order_mode == "safe":
            concrete = {
                k: v for k, v in state.assignment.items()
                if v != self.unknown_token
            }
            result = self.poset_pruner.validate_assigned(
                self._problem_view(),
                concrete,
                depth=depth,
                traces=self.options.keep_traces,
            )
            if isinstance(result, tuple):
                ok, traces = result
                self._extend_trace_events(traces)
            else:
                ok = bool(result)
            state.poset_revision = target_revision
            if not ok:
                self.certificate.add("poset_assignment_violation", "assigned values violate mass poset", depth=depth)
            return ok, False

        before = {L: set(vs) for L, vs in state.domains.items()}
        result = self.poset_pruner.iterative_prune(
            self._problem_view(),
            domains=self._domains_to_lists(state.domains),
            assigned=state.assignment,
            max_iters=self.options.poset_max_iters,
            traces=self.options.keep_traces,
            depth=depth,
            trace_preview_limit=self.options.trace_preview_limit,
        )
        if isinstance(result, tuple):
            pruned, traces = result
            self._extend_trace_events(traces)
        else:
            pruned = result
        changed = self._merge_pruned_domains(
            state,
            before,
            self._lists_to_domains(pruned),
            depth=depth,
            event="poset_pruner",
            reason="partial-order domain pruning",
            emit_trace=False,
        )
        state.poset_revision = target_revision
        return (not self._any_empty_unassigned_domain(state)), changed

    def _enforce_symmetry_forward_pruning(
        self,
        state: PartialUnknownState,
        *,
        depth: int,
    ) -> Tuple[bool, bool]:
        """
        Apply lex-leader/orbit-order forward pruning.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: ``(ok, changed)``.
        :rtype: Tuple[bool, bool]
        """
        if self.symmetry is None:
            return True, False
        before = {L: set(vs) for L, vs in state.domains.items()}
        dom_lists = self._domains_to_lists(state.domains)
        self.symmetry.forward_prune_orbit_order(dom_lists, state.assignment)
        pruned = self._lists_to_domains(dom_lists)
        changed = self._merge_pruned_domains(
            state,
            before,
            pruned,
            depth=depth,
            event="symmetry_lex_prune",
            reason="orbit-order forward pruning",
        )
        return not self._any_empty_unassigned_domain(state), changed

    def _auto_assign_singletons(
        self,
        state: PartialUnknownState,
        *,
        depth: int,
    ) -> Tuple[bool, bool]:
        """
        Assign all currently singleton domains.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: ``(ok, changed)``.
        :rtype: Tuple[bool, bool]
        """
        changed = False
        progress = True
        while progress:
            progress = False
            for letter in self.problem.letters:
                letter = str(letter)
                if letter in state.assignment:
                    continue
                domain = set(state.domains.get(letter, set()))
                if not domain:
                    return False, changed
                if len(domain) == 1:
                    value = next(iter(domain))
                    if not self.options.allow_reuse and self._value_used_by_other(letter, value, state):
                        return False, changed
                    self._assign_value(state, letter, value, depth=depth, automatic=True)
                    changed = True
                    progress = True
        return True, changed

    def _merge_pruned_domains(
        self,
        state: PartialUnknownState,
        before: Mapping[str, Set[str]],
        after: Mapping[str, Set[str]],
        *,
        depth: int,
        event: str,
        reason: str,
        emit_trace: bool = True,
    ) -> bool:
        """
        Merge externally pruned domains back into the state.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param before: Domain snapshot before pruning.
        :type before: Mapping[str, Set[str]]
        :param after: Domain mapping after pruning.
        :type after: Mapping[str, Set[str]]
        :param depth: Search depth.
        :type depth: int
        :param event: Trace/certificate event name.
        :type event: str
        :param reason: Human-readable reason.
        :type reason: str
        :param emit_trace: Whether to emit a trace for changes not already
            traced by the external pruner.
        :type emit_trace: bool
        :return: Whether any domain changed.
        :rtype: bool
        """
        changed = False
        for letter in sorted(set(before) | set(after)):
            old = set(before.get(letter, set()))
            new = set(after.get(letter, set()))
            if old != new:
                state.domains[str(letter)] = set(new)
                self._touch_state(state, [str(letter)])
                changed = True
                self._domain_prune_events += 1
                if emit_trace and self.options.keep_traces:
                    trace_event = PruningTrace.domain(
                        event=event,
                        before={str(letter): sorted(old)},
                        after={str(letter): sorted(new)},
                        depth=depth,
                        assignment=state.assignment,
                        reason=reason,
                        preview_limit=self.options.trace_preview_limit,
                    )
                    self._trace_events.append(trace_event)
                    self.certificate.add_trace(trace_event, message=reason)
        return changed

    # ------------------------------------------------------------------
    # Generated-frontier queue and template generation
    # ------------------------------------------------------------------

    def _enqueue_all_frontier(self, state: PartialUnknownState) -> None:
        """
        Queue all reaction sides for possible propagation.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :return: None.
        :rtype: None
        """
        for key in sorted(self._all_frontier_keys):
            self._enqueue_frontier_key(state, key)

    def _enqueue_letter(self, state: PartialUnknownState, letter: str) -> None:
        """
        Queue all reaction sides incident to a changed letter.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param letter: Changed letter.
        :type letter: str
        :return: None.
        :rtype: None
        """
        for key in self._frontier_by_letter.get(str(letter), set()):
            self._enqueue_frontier_key(state, key)

    @staticmethod
    def _enqueue_frontier_key(
        state: PartialUnknownState,
        key: Tuple[str, str],
    ) -> None:
        """
        Add one reaction-side key to the frontier queue if not already queued.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param key: ``(reaction_string, side)`` key.
        :type key: Tuple[str, str]
        :return: None.
        :rtype: None
        """
        if key in state.queued_frontier:
            return
        state.queued_frontier.add(key)
        state.frontier_queue.append(key)

    def _process_frontier_queue(
        self,
        state: PartialUnknownState,
        *,
        depth: int,
    ) -> Tuple[bool, bool]:
        """
        Process queued complete-side template applications.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: ``(ok, changed)``.
        :rtype: Tuple[bool, bool]
        """
        if self.template_index is None or self.template_cache is None:
            state.frontier_queue.clear()
            state.queued_frontier.clear()
            return True, False

        changed = False
        while state.frontier_queue:
            rxn_key, input_side = state.frontier_queue.popleft()
            state.queued_frontier.discard((rxn_key, input_side))
            reaction = self._reaction_by_key.get(rxn_key)
            if reaction is None:
                continue
            input_letters = self._expanded_side_letters(reaction, input_side)
            if not self._side_complete(input_letters, state):
                continue
            input_values = tuple(state.assignment[L] for L in input_letters)
            app_key = (reaction.rxn_str, input_side, input_values)
            if app_key in state.applied_apps or app_key in state.rule_gaps:
                continue
            state.applied_apps.add(app_key)
            generated = self._generate_for_side(
                reaction,
                input_side,
                input_values,
                state,
                depth=depth,
            )
            if generated is None:
                return False, changed
            if generated:
                changed = True
                self._frontier_events += 1
        return True, changed

    def _generate_for_side(
        self,
        reaction: Reaction,
        input_side: str,
        input_values: Tuple[str, ...],
        state: PartialUnknownState,
        *,
        depth: int,
    ) -> Optional[bool]:
        """
        Execute compatible templates for one complete reaction side.

        :param reaction: Reaction being propagated.
        :type reaction: Reaction
        :param input_side: Complete side used as template input.
        :type input_side: str
        :param input_values: Assigned values on the input side.
        :type input_values: Tuple[str, ...]
        :param state: State to mutate.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: ``True`` if propagation changed the state, ``False`` if it was
            only a validation/check, or ``None`` for contradiction.
        :rtype: Optional[bool]
        """
        assert self.template_index is not None
        assert self.template_cache is not None

        output_side = reaction.opposite_side(input_side)
        output_letters = self._expanded_side_letters(reaction, output_side)
        entries = self.template_index.get(reaction, input_side)

        if not entries:
            if input_side == "rhs":
                return False
            if self.options.allow_rule_gaps:
                self._record_rule_gap(state, reaction, input_side, input_values, "no_compatible_template", depth=depth)
                return False
            self.certificate.add(
                "no_compatible_template",
                "no compatible template for complete side",
                depth=depth,
                reaction=reaction.rxn_str,
                side=input_side,
            )
            return None

        all_tuples: Set[Tuple[str, ...]] = set()
        support_labels: Set[str] = set()

        for template, use in entries:
            generated = self.template_cache.apply_use(template, input_values, use)
            good = {
                tuple(str(x) for x in tup)
                for tup in generated
                if len(tup) == len(output_letters)
                and self._tuple_consistent_with_repeated_letters(output_letters, tup)
            }
            if good:
                all_tuples |= good
                support_labels.add(use.label())

        if not all_tuples:
            if self.options.allow_rule_gaps:
                self._record_rule_gap(state, reaction, input_side, input_values, "template_generation_empty", depth=depth)
                return False
            self.certificate.add(
                "template_generation_empty",
                "complete side could not generate compatible outputs",
                depth=depth,
                reaction=reaction.rxn_str,
                side=input_side,
                input_values=list(input_values),
            )
            return None

        if not self.options.allow_generated:
            all_tuples = {
                tup for tup in all_tuples
                if all(value in self.pool_set for value in tup)
            }
            if not all_tuples:
                self.certificate.add(
                    "generated_disallowed",
                    "template generated only values outside the initial pool",
                    depth=depth,
                    reaction=reaction.rxn_str,
                    side=input_side,
                )
                return None

        for tup in all_tuples:
            for value in tup:
                self.formula_cache.ensure(value)

        if all(letter in state.assignment for letter in set(output_letters)):
            actual = tuple(state.assignment[letter] for letter in output_letters)
            if actual not in all_tuples:
                if self.options.allow_rule_gaps:
                    self._record_rule_gap(state, reaction, input_side, input_values, "assigned_output_not_generated", depth=depth)
                    return False
                self.certificate.add(
                    "assigned_output_not_generated",
                    "assigned opposite side is unsupported by generated tuples",
                    depth=depth,
                    reaction=reaction.rxn_str,
                    side=input_side,
                    actual=list(actual),
                    generated_preview=[list(t) for t in sorted(all_tuples)[:20]],
                )
                return None
            state.rule_support.setdefault(reaction.rxn_str, set()).update(support_labels)
            self._propagation_events += 1
            return False

        supported_by_letter: Dict[str, Set[str]] = {letter: set() for letter in set(output_letters)}
        for tup in all_tuples:
            for letter, value in zip(output_letters, tup):
                supported_by_letter[letter].add(value)

        changed = False
        for letter, supported in supported_by_letter.items():
            current = set(state.domains.get(letter, set()))
            expanded = current | supported if self.options.allow_generated else current
            new_domain = expanded & supported
            if not new_domain:
                return None
            changed = self._set_domain(
                state,
                letter,
                new_domain,
                depth=depth,
                event="template_support",
                reaction=reaction,
                reason="domain restricted to generated template support",
            ) or changed

        cname = f"{reaction.rxn_str}:{input_side}->{output_side}:{input_values}"
        if not any(c.name == cname for c in state.constraints):
            state.constraints.append(
                TupleConstraint(
                    name=cname,
                    letters=output_letters,
                    tuples=set(all_tuples),
                    provenance=f"{reaction.rxn_str} from {input_side}={input_values}",
                )
            )
            self._tuple_constraint_events += 1
            self.certificate.add(
                "tuple_constraint_added",
                "generated tuple constraint added",
                depth=depth,
                reaction=reaction.rxn_str,
                letters=list(output_letters),
                tuple_count=len(all_tuples),
            )

        state.rule_support.setdefault(reaction.rxn_str, set()).update(support_labels)
        for tup in all_tuples:
            for letter, value in zip(output_letters, tup):
                if value not in self.pool_set:
                    state.generated_by.setdefault(letter, set()).add(
                        f"{reaction.rxn_str}:{input_side}->{output_side}"
                    )
        self._propagation_events += 1
        if self.options.keep_traces:
            state.trace.append(
                f"template {reaction.rxn_str} {input_side}={input_values} -> "
                f"{output_letters} {sorted(all_tuples)}"
            )
        self.certificate.add(
            "template_propagation",
            "template propagation applied",
            depth=depth,
            reaction=reaction.rxn_str,
            side=input_side,
            input_values=list(input_values),
            output_letters=list(output_letters),
            tuple_count=len(all_tuples),
            support=sorted(support_labels),
        )
        return changed

    def _record_rule_gap(
        self,
        state: PartialUnknownState,
        reaction: Reaction,
        input_side: str,
        input_values: Tuple[str, ...],
        reason: str,
        *,
        depth: int,
    ) -> None:
        """
        Record a template/rule gap and optionally assign outputs unknown.

        :param state: State to mutate.
        :type state: PartialUnknownState
        :param reaction: Reaction where the gap occurred.
        :type reaction: Reaction
        :param input_side: Complete side that failed.
        :type input_side: str
        :param input_values: Concrete input values.
        :type input_values: Tuple[str, ...]
        :param reason: Gap reason.
        :type reason: str
        :param depth: Search depth.
        :type depth: int
        :return: None.
        :rtype: None
        """
        key = (reaction.rxn_str, input_side, input_values)
        state.rule_gaps.add(key)
        self._rule_gap_events += 1
        self.certificate.add(
            "rule_gap",
            "complete side has no available template support",
            depth=depth,
            gap_kind=reason,
            reaction=reaction.rxn_str,
            side=input_side,
            input_values=list(input_values),
        )
        if self.options.allow_partial_solutions:
            output_letters = self._expanded_side_letters(
                reaction,
                reaction.opposite_side(input_side),
            )
            for letter in set(output_letters):
                if letter not in state.assignment:
                    self._assign_value(state, letter, self.unknown_token, depth=depth, automatic=True)
                    if self.options.keep_traces:
                        state.trace.append(
                            f"unknown {letter} due to {reason} in {reaction.rxn_str}"
                        )

    # ------------------------------------------------------------------
    # Final validation and acceptance
    # ------------------------------------------------------------------

    def _final_ok(self, state: PartialUnknownState, *, depth: int) -> bool:
        """
        Validate a complete concrete assignment.

        :param state: Complete state.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :return: Whether the final assignment is accepted.
        :rtype: bool
        """
        if self._has_unknown(state.assignment):
            return False
        if self.options.require_all_pool_used:
            used = set(state.assignment.values()) & self.pool_set
            if used != self.pool_set:
                self.certificate.add(
                    "final_pool_coverage_failed",
                    "not all original pool candidates were used",
                    depth=depth,
                    missing=sorted(self.pool_set - used),
                )
                return False
        if not self.options.allow_reuse:
            values = list(state.assignment.values())
            if len(values) != len(set(values)):
                self.certificate.add("final_reuse_failed", "duplicate candidate in final assignment", depth=depth)
                return False

        if self.poset_pruner is not None and self.options.use_poset_pruning:
            result = self.poset_pruner.validate_assigned(
                self._problem_view(),
                state.assignment,
                depth=depth,
                traces=self.options.keep_traces,
            )
            if isinstance(result, tuple):
                ok, traces = result
                self._extend_trace_events(traces)
                if not ok:
                    return False
            elif not result:
                return False

        for reaction in self.problem.reactions:
            if self.options.check_formula_balance and not self._reaction_formula_balanced(reaction, state.assignment):
                self.certificate.add(
                    "final_formula_unbalanced",
                    "assigned reaction is not formula-balanced",
                    depth=depth,
                    reaction=reaction.rxn_str,
                )
                return False
            if self.constraints and not self._constraints_ok(reaction, state.assignment):
                self.certificate.add(
                    "final_constraint_failed",
                    "one or more exact constraints failed",
                    depth=depth,
                    reaction=reaction.rxn_str,
                )
                return False
            if self.template_index is not None and self.options.enforce_forward_validation:
                ok, support = self._validate_reaction_forward(reaction, state.assignment)
                if not ok:
                    self.certificate.add(
                        "final_forward_validation_failed",
                        "reaction is not supported by a forward template use",
                        depth=depth,
                        reaction=reaction.rxn_str,
                    )
                    return False
                state.rule_support.setdefault(reaction.rxn_str, set()).update(support)
        return True

    def _accept_complete_solution(
        self,
        state: PartialUnknownState,
        solutions: List[Dict[str, str]],
        traces: List[List[str]],
        rule_assignments: List[Dict[str, str]],
    ) -> None:
        """
        Store a complete solution.

        :param state: Complete accepted state.
        :type state: PartialUnknownState
        :param solutions: Solution sink.
        :type solutions: List[Dict[str, str]]
        :param traces: Trace sink.
        :type traces: List[List[str]]
        :param rule_assignments: Rule-support sink.
        :type rule_assignments: List[Dict[str, str]]
        :return: None.
        :rtype: None
        """
        sol = {str(L): state.assignment[str(L)] for L in self.problem.letters}
        key = tuple(sorted(sol.items()))
        if key in self._seen_solution_keys:
            return
        self._seen_solution_keys.add(key)
        solutions.append(sol)
        if self.options.keep_traces:
            traces.append(list(state.trace))
        rule_assignments.append(self._rule_assignment_summary(state))
        self.certificate.add("solution", "accepted complete solution", details=sol)

    def _accept_partial_solution(
        self,
        state: PartialUnknownState,
        solutions: List[Dict[str, str]],
        traces: List[List[str]],
        rule_assignments: List[Dict[str, str]],
    ) -> None:
        """
        Store a partial solution with unresolved letters set to ``unknown_token``.

        :param state: Current state.
        :type state: PartialUnknownState
        :param solutions: Solution sink.
        :type solutions: List[Dict[str, str]]
        :param traces: Trace sink.
        :type traces: List[List[str]]
        :param rule_assignments: Rule-support sink.
        :type rule_assignments: List[Dict[str, str]]
        :return: None.
        :rtype: None
        """
        sol = {
            str(L): state.assignment.get(str(L), self.unknown_token)
            for L in self.problem.letters
        }
        key = tuple(sorted(sol.items()))
        if key in self._seen_solution_keys:
            return
        self._seen_solution_keys.add(key)
        solutions.append(sol)
        self._partial_solution_events += 1
        if self.options.keep_traces:
            traces.append(list(state.trace))
        rule_assignments.append(self._rule_assignment_summary(state))
        unknowns = [L for L, value in sol.items() if value == self.unknown_token]
        self.certificate.add(
            "partial_solution",
            "accepted frontier-consistent partial solution",
            unknown_letters=unknowns,
            unknown_count=len(unknowns),
            details=sol,
        )

    # ------------------------------------------------------------------
    # Heuristics
    # ------------------------------------------------------------------

    def _candidate_letters(self, state: PartialUnknownState) -> List[str]:
        """
        Return a bounded ordered list of next variables to branch on.

        :param state: Current state.
        :type state: PartialUnknownState
        :return: Candidate letters.
        :rtype: List[str]
        """
        unassigned = [str(L) for L in self.problem.letters if str(L) not in state.assignment]
        if not unassigned:
            return []

        dom_obj = Domain.from_mapping({L: sorted(state.domains.get(L, set())) for L in self.problem.letters})
        selector = LetterSelector(self.problem, dom_obj, use_frequency=self.options.use_frequency)
        try:
            primary = selector.next_letter(set(unassigned))
        except Exception:
            primary = min(unassigned, key=lambda L: (len(state.domains.get(L, set())), L))

        def key(letter: str) -> Tuple[int, int, int, str]:
            gain = self._completion_gain(letter, state)
            constrained = self._is_constrained_letter(letter, state)
            bucket = 0 if constrained else (1 if gain > 0 else 2)
            return (bucket, len(state.domains.get(letter, set())), -gain, letter)

        ordered = [primary] + [L for L in sorted(unassigned, key=key) if L != primary]

        if self.options.branch_only_frontier_letters:
            active = [
                L for L in ordered
                if self._completion_gain(L, state) > 0
                or (
                    self.options.include_constrained_letters_in_frontier
                    and self._is_constrained_letter(L, state)
                )
            ]
            if active:
                ordered = active

        width = max(1, int(self.options.branch_variable_width))
        return ordered[:width]

    def _ordered_values(self, letter: str, state: PartialUnknownState) -> List[str]:
        """
        Return candidate values in search order for one letter.

        :param letter: Letter to branch on.
        :type letter: str
        :param state: Current state.
        :type state: PartialUnknownState
        :return: Ordered candidate values.
        :rtype: List[str]
        """
        def key(value: str) -> Tuple[int, int, str]:
            unknown = 2 if value == self.unknown_token else 0
            generated = 1 if value not in self.pool_set else 0
            support = -self._tuple_value_support(letter, value, state)
            return (unknown + generated, support, value)
        return sorted(state.domains.get(letter, set()), key=key)

    def _completion_gain(self, letter: str, state: PartialUnknownState) -> int:
        """
        Count reaction sides completed by assigning one letter.

        :param letter: Candidate letter.
        :type letter: str
        :param state: Current state.
        :type state: PartialUnknownState
        :return: Completion gain.
        :rtype: int
        """
        gain = 0
        assigned_or_this = set(state.assignment) | {letter}
        for reaction in self.problem.reactions:
            for side in ("lhs", "rhs"):
                side_letters = set(self._expanded_side_letters(reaction, side))
                if letter not in side_letters:
                    continue
                if side_letters <= assigned_or_this:
                    if self.template_index is None or self.template_index.get(reaction, side):
                        gain += 1
        return gain

    def _is_constrained_letter(self, letter: str, state: PartialUnknownState) -> bool:
        """
        Return whether a letter has useful non-initial domain information.

        :param letter: Letter to inspect.
        :type letter: str
        :param state: Current state.
        :type state: PartialUnknownState
        :return: Whether the letter is constrained/generated.
        :rtype: bool
        """
        domain = set(state.domains.get(letter, set()))
        if not domain:
            return False
        initial = set(self.pool_set)
        if self.options.allow_partial_solutions:
            initial.add(self.unknown_token)
        if domain != initial:
            return True
        if state.generated_by.get(letter):
            return True
        return False

    def _tuple_value_support(self, letter: str, value: str, state: PartialUnknownState) -> int:
        """
        Count tuple-constraint support for a letter/value pair.

        :param letter: Letter.
        :type letter: str
        :param value: Candidate value.
        :type value: str
        :param state: Current state.
        :type state: PartialUnknownState
        :return: Number of supporting tuples.
        :rtype: int
        """
        support = 0
        for constraint in state.constraints:
            for idx, cletter in enumerate(constraint.letters):
                if cletter == letter:
                    support += sum(1 for tup in constraint.tuples if tup[idx] == value)
        return support

    # ------------------------------------------------------------------
    # Small checks/helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _expanded_side_letters(reaction: Reaction, side: str) -> Tuple[str, ...]:
        """
        Expand one reaction side by stoichiometric coefficients.

        :param reaction: Reaction object.
        :type reaction: Reaction
        :param side: Side name.
        :type side: str
        :return: Expanded letters.
        :rtype: Tuple[str, ...]
        """
        return RuleSupportPruner.expanded_side_letters(reaction, side)

    @staticmethod
    def _tuple_consistent_with_repeated_letters(
        letters: Sequence[str],
        values: Sequence[str],
    ) -> bool:
        """
        Check repeated-letter tuple consistency.

        :param letters: Expanded letters.
        :type letters: Sequence[str]
        :param values: Values aligned with letters.
        :type values: Sequence[str]
        :return: Whether repeated letters have equal values.
        :rtype: bool
        """
        return RuleSupportPruner._tuple_consistent_with_repeated_letters(letters, values)

    @staticmethod
    def _domains_to_lists(domains: Mapping[str, Iterable[str]]) -> Dict[str, List[str]]:
        """
        Convert set-like domains to sorted lists.

        :param domains: Domain mapping.
        :type domains: Mapping[str, Iterable[str]]
        :return: List-valued domain mapping.
        :rtype: Dict[str, List[str]]
        """
        return {str(k): sorted(str(v) for v in values) for k, values in domains.items()}

    @staticmethod
    def _lists_to_domains(domains: Mapping[str, Iterable[str]]) -> Dict[str, Set[str]]:
        """
        Convert list-like domains to sets.

        :param domains: Domain mapping.
        :type domains: Mapping[str, Iterable[str]]
        :return: Set-valued domain mapping.
        :rtype: Dict[str, Set[str]]
        """
        return {str(k): set(str(v) for v in values) for k, values in domains.items()}

    @staticmethod
    def _domain_sizes(domains: Mapping[str, Iterable[str]]) -> Dict[str, int]:
        """
        Return domain sizes.

        :param domains: Domain mapping.
        :type domains: Mapping[str, Iterable[str]]
        :return: Domain sizes.
        :rtype: Dict[str, int]
        """
        return {str(k): len(list(values)) for k, values in domains.items()}

    def _any_empty_unassigned_domain(self, state: PartialUnknownState) -> bool:
        """
        Check whether any unassigned letter has an empty domain.

        :param state: Current state.
        :type state: PartialUnknownState
        :return: Whether an empty unassigned domain exists.
        :rtype: bool
        """
        return any(
            str(L) not in state.assignment and not state.domains.get(str(L), set())
            for L in self.problem.letters
        )

    def _is_complete(self, state: PartialUnknownState) -> bool:
        """
        Check whether all letters are assigned.

        :param state: Current state.
        :type state: PartialUnknownState
        :return: Whether all letters are assigned.
        :rtype: bool
        """
        return all(str(L) in state.assignment for L in self.problem.letters)

    def _has_unknown(self, assignment: Mapping[str, str]) -> bool:
        """
        Check whether an assignment contains ``unknown_token``.

        :param assignment: Assignment mapping.
        :type assignment: Mapping[str, str]
        :return: Whether an unknown value is present.
        :rtype: bool
        """
        return any(str(v) == self.unknown_token for v in assignment.values())

    def _side_complete(self, side_letters: Sequence[str], state: PartialUnknownState) -> bool:
        """
        Check whether a reaction side is concretely assigned.

        :param side_letters: Expanded side letters.
        :type side_letters: Sequence[str]
        :param state: Current state.
        :type state: PartialUnknownState
        :return: Whether every letter is assigned to a non-unknown value.
        :rtype: bool
        """
        return all(
            L in state.assignment and state.assignment[L] != self.unknown_token
            for L in side_letters
        )

    def _value_used_by_other(self, letter: str, value: str, state: PartialUnknownState) -> bool:
        """
        Check whether a value is already assigned to another letter.

        :param letter: Current letter.
        :type letter: str
        :param value: Candidate value.
        :type value: str
        :param state: Current state.
        :type state: PartialUnknownState
        :return: Whether another letter uses the value.
        :rtype: bool
        """
        if value == self.unknown_token:
            return False
        return any(L != letter and v == value for L, v in state.assignment.items())

    def _frontier_exhausted(self, state: PartialUnknownState) -> bool:
        """
        Return whether no unassigned letter can activate a template frontier.

        :param state: Current state.
        :type state: PartialUnknownState
        :return: Whether the frontier is exhausted.
        :rtype: bool
        """
        unassigned = [str(L) for L in self.problem.letters if str(L) not in state.assignment]
        if not unassigned:
            return False
        return all(self._completion_gain(L, state) == 0 for L in unassigned)

    def _pool_coverage_possible(self, state: PartialUnknownState) -> bool:
        """
        Check whether remaining domains can still cover all original pool values.

        :param state: Current state.
        :type state: PartialUnknownState
        :return: Whether required pool coverage remains possible.
        :rtype: bool
        """
        if not self.options.require_all_pool_used:
            return True
        used_pool = set(state.assignment.values()) & self.pool_set
        missing_pool = self.pool_set - used_pool
        unassigned = [str(L) for L in self.problem.letters if str(L) not in state.assignment]
        if len(missing_pool) > len(unassigned):
            return False
        return all(any(mol in state.domains[L] for L in unassigned) for mol in missing_pool)

    def _closed_pool_effective(self) -> bool:
        """
        Return whether closed-pool assumptions should be treated as active.

        :return: Whether the current options imply a closed pool.
        :rtype: bool
        """
        mode = self.options.closed_pool_mode
        if mode not in {"auto", "off", "on"}:
            raise ValueError("closed_pool_mode must be one of: auto, off, on")
        if mode == "on":
            return True
        if mode == "off":
            return False
        return (
            self.options.require_all_pool_used
            and not self.options.allow_generated
            and not self.options.allow_partial_solutions
        )

    def _rule_support_pruning_enabled(self) -> bool:
        """
        Return whether closed-domain rule-support pruning is enabled.

        :return: Whether to run :class:`RuleSupportPruner`.
        :rtype: bool
        """
        if not self.options.use_rule_support_pruning:
            return False
        mode = self.options.rule_support_pruning_mode
        if mode not in {"auto", "off", "domain"}:
            raise ValueError("rule_support_pruning_mode must be one of: auto, off, domain")
        if mode == "off":
            return False
        if mode == "domain":
            return self.rule_support_pruner is not None
        if self.options.allow_generated and not self._closed_pool_effective():
            return False
        return self.rule_support_pruner is not None

    def _poset_domain_pruning_enabled(self) -> bool:
        """
        Return whether domain-level partial-order pruning is enabled.

        :return: Whether poset domain pruning is active.
        :rtype: bool
        """
        return (
            self.options.use_poset_pruning
            and self.options.partial_order_mode == "domain"
            and self.poset_pruner is not None
        )

    def _reactions_for_letters(self, letters: Iterable[str]) -> List[Reaction]:
        """
        Return reactions incident to a set of dirty letters.

        :param letters: Dirty letters.
        :type letters: Iterable[str]
        :return: Incident reactions.
        :rtype: List[Reaction]
        """
        keys: Set[str] = set()
        for letter in letters:
            for rxn_key, _ in self._frontier_by_letter.get(str(letter), set()):
                keys.add(rxn_key)
        return [self._reaction_by_key[k] for k in sorted(keys) if k in self._reaction_by_key]

    def _reaction_formula_balanced(self, reaction: Reaction, assignment: Mapping[str, str]) -> bool:
        """
        Check formula balance for an assigned reaction.

        Missing/generated formula failures are treated conservatively as ``True``.

        :param reaction: Reaction to check.
        :type reaction: Reaction
        :param assignment: Assignment mapping.
        :type assignment: Mapping[str, str]
        :return: Whether the reaction is formula-balanced.
        :rtype: bool
        """
        lhs_values: List[Any] = []
        rhs_values: List[Any] = []
        for letter in self._expanded_side_letters(reaction, "lhs"):
            value = assignment.get(letter)
            if value is None or value == self.unknown_token:
                return True
            formula = self.formula_cache.ensure(value)
            if formula is None:
                return True
            lhs_values.append(formula)
        for letter in self._expanded_side_letters(reaction, "rhs"):
            value = assignment.get(letter)
            if value is None or value == self.unknown_token:
                return True
            formula = self.formula_cache.ensure(value)
            if formula is None:
                return True
            rhs_values.append(formula)
        return formulas_equal(lhs_values, rhs_values)

    def _constraints_ok(self, reaction: Reaction, assignment: Mapping[str, str]) -> bool:
        """
        Check user-provided final constraints for one reaction.

        :param reaction: Reaction to check.
        :type reaction: Reaction
        :param assignment: Complete assignment mapping.
        :type assignment: Mapping[str, str]
        :return: Whether all constraints pass.
        :rtype: bool
        """
        present = set(self._expanded_side_letters(reaction, "lhs")) | set(self._expanded_side_letters(reaction, "rhs"))
        if not all(L in assignment for L in present):
            return True
        if any(assignment[L] == self.unknown_token for L in present):
            return True

        formula_mapping: Dict[str, Any] = {}
        value_mapping: Dict[str, str] = {}
        for L in present:
            value = assignment[L]
            value_mapping[L] = value
            formula = self.formula_cache.ensure(value)
            if formula is not None:
                formula_mapping[L] = formula

        template_map = None
        for constraint in self.constraints:
            name = getattr(constraint, "name", "").lower()
            if "temp" in name:
                if not self.problem.tpool:
                    continue
                if template_map is None:
                    template_map = rxn2temp(
                        self.problem.reactions,
                        self.problem.tpool,
                        relaxed=self.options.relaxed_templates,
                    )
                if not constraint.check(reaction, value_mapping, rxn2temp=template_map):
                    return False
            else:
                if not constraint.check(reaction, formula_mapping):
                    return False
        return True

    def _validate_reaction_forward(
        self,
        reaction: Reaction,
        assignment: Mapping[str, str],
    ) -> Tuple[bool, Set[str]]:
        """
        Validate one assigned reaction in the abstract graph direction.

        :param reaction: Reaction to validate.
        :type reaction: Reaction
        :param assignment: Complete assignment.
        :type assignment: Mapping[str, str]
        :return: ``(ok, support_labels)``.
        :rtype: Tuple[bool, Set[str]]
        """
        if self.template_index is None or self.template_cache is None:
            return True, set()
        lhs_letters = self._expanded_side_letters(reaction, "lhs")
        rhs_letters = self._expanded_side_letters(reaction, "rhs")
        if not all(L in assignment for L in set(lhs_letters) | set(rhs_letters)):
            return True, set()
        lhs_values = tuple(assignment[L] for L in lhs_letters)
        rhs_values = tuple(assignment[L] for L in rhs_letters)
        support: Set[str] = set()

        for template, use in self.template_index.get(reaction, "lhs"):
            if use.direction != "forward" or use.input_side != "lhs":
                continue
            generated = self.template_cache.apply_use(template, lhs_values, use)
            if rhs_values in generated:
                support.add(use.label())
        return bool(support), support

    def _rule_assignment_summary(self, state: PartialUnknownState) -> Dict[str, str]:
        """
        Summarize rule/template support by reaction.

        :param state: Current state.
        :type state: PartialUnknownState
        :return: Reaction-to-support summary.
        :rtype: Dict[str, str]
        """
        out = {k: ",".join(sorted(v)) for k, v in state.rule_support.items()}
        if state.rule_gaps:
            out["__rule_gaps__"] = ";".join(
                f"{rxn}:{side}:{vals}" for rxn, side, vals in sorted(state.rule_gaps)
            )
        return out

    def _status_reason(
        self,
        initial_ok: bool,
        solutions: List[Dict[str, str]],
    ) -> Tuple[str, str]:
        """
        Compute final status and reason.

        :param initial_ok: Whether initial propagation succeeded.
        :type initial_ok: bool
        :param solutions: Found solutions.
        :type solutions: List[Dict[str, str]]
        :return: ``(status, reason)``.
        :rtype: Tuple[str, str]
        """
        if solutions:
            if any(self.unknown_token in sol.values() for sol in solutions):
                return "PARTIAL", "partial_solution_found"
            return "SOLVED", "solution_found"
        if self._stopped_by_state_limit:
            return "UNKNOWN", "state_limit_reached"
        if not initial_ok:
            return "UNSOLVABLE", "initial_contradiction"
        return "UNSOLVABLE", "search_exhausted"

    def _build_info(
        self,
        status: str,
        reason: str,
        solutions: List[Dict[str, str]],
        traces: List[List[str]],
        rule_assignments: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """
        Build the result info dictionary.

        :param status: Final status.
        :type status: str
        :param reason: Final reason.
        :type reason: str
        :param solutions: Found solutions.
        :type solutions: List[Dict[str, str]]
        :param traces: Human-readable traces.
        :type traces: List[List[str]]
        :param rule_assignments: Rule support summaries.
        :type rule_assignments: List[Dict[str, str]]
        :return: Result info dictionary.
        :rtype: Dict[str, Any]
        """
        return {
            "status": status,
            "reason": reason,
            "solution_count": len(solutions),
            "states_explored": self._states_explored,
            "rejected_states": self._rejected_states,
            "stopped_by_state_limit": self._stopped_by_state_limit,
            "propagation_events": self._propagation_events,
            "frontier_events": self._frontier_events,
            "domain_prune_events": self._domain_prune_events,
            "tuple_constraint_events": self._tuple_constraint_events,
            "rule_gap_events": self._rule_gap_events,
            "partial_solution_events": self._partial_solution_events,
            "template_cache_size": self.template_cache.size if self.template_cache is not None else 0,
            "template_cache_hits": self.template_cache.hits if self.template_cache is not None else 0,
            "template_cache_misses": self.template_cache.misses if self.template_cache is not None else 0,
            "formula_cache_hits": self.formula_cache.hits,
            "formula_cache_misses": self.formula_cache.misses,
            "formula_cache_failures": self.formula_cache.failures,
            "pool_size": len(self.pool_set),
            "generated_formula_count": len(self.formula_cache.generated_fpool),
            "species_count": len(self.problem.letters),
            "reaction_count": len(self.problem.reactions),
            "template_count": len(self.problem.tpool),
            "allow_generated": self.options.allow_generated,
            "allow_partial_solutions": self.options.allow_partial_solutions,
            "allow_rule_gaps": self.options.allow_rule_gaps,
            "partial_order_mode": self.options.partial_order_mode,
            "rule_support_pruning_mode": self.options.rule_support_pruning_mode,
            "closed_pool_effective": self._closed_pool_effective(),
            "traces": traces,
            "structured_traces": [t.to_dict() for t in self._trace_events],
            "rule_assignments": rule_assignments,
        }

    def _reject_state(
        self,
        reason: str,
        state: PartialUnknownState,
        *,
        depth: int,
        focus_letter: Optional[str] = None,
    ) -> None:
        """
        Record a rejected state.

        :param reason: Rejection reason.
        :type reason: str
        :param state: Rejected state.
        :type state: PartialUnknownState
        :param depth: Search depth.
        :type depth: int
        :param focus_letter: Optional branch letter.
        :type focus_letter: Optional[str]
        :return: None.
        :rtype: None
        """
        self._rejected_states += 1
        self.certificate.add(
            reason,
            "search state rejected",
            depth=depth,
            focus_letter=focus_letter,
            assignment=dict(state.assignment),
            domain_sizes=self._domain_sizes(state.domains),
        )

    def _consume_pruner_traces(self) -> None:
        """
        Move traces from :class:`DomainPruner` into solver diagnostics.

        :return: None.
        :rtype: None
        """
        if not self.options.keep_traces:
            return
        self._extend_trace_events(getattr(self.domain_pruner, "last_traces", []))

    def _extend_trace_events(self, traces: Iterable[PruningTrace]) -> None:
        """
        Store trace events and mirror them into the certificate.

        :param traces: Trace events.
        :type traces: Iterable[PruningTrace]
        :return: None.
        :rtype: None
        """
        for trace in traces:
            self._trace_events.append(trace)
            self.certificate.add_trace(trace)
