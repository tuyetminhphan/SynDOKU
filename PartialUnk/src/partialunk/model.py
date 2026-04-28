from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .chem import canonical_smiles, clean_smiles


@dataclass(frozen=True)
class ReactionSpec:
    """Abstract reaction over symbolic species letters, e.g. ``A+B>>C+D``."""

    name: str
    lhs: Tuple[str, ...]
    rhs: Tuple[str, ...]

    @classmethod
    def parse(cls, text: str, name: Optional[str] = None) -> "ReactionSpec":
        if ">>" not in text:
            raise ValueError(f"Reaction must contain '>>': {text!r}")
        lhs_text, rhs_text = text.split(">>", 1)
        lhs = tuple(x.strip() for x in lhs_text.split("+") if x.strip())
        rhs = tuple(x.strip() for x in rhs_text.split("+") if x.strip())
        if not lhs or not rhs:
            raise ValueError(f"Reaction must have non-empty sides: {text!r}")
        if name is None:
            name = f"R{abs(hash(text))}"
        return cls(name=name, lhs=lhs, rhs=rhs)

    @property
    def species(self) -> Set[str]:
        return set(self.lhs) | set(self.rhs)

    def side(self, side: str) -> Tuple[str, ...]:
        if side == "lhs":
            return self.lhs
        if side == "rhs":
            return self.rhs
        raise ValueError(f"Unknown side: {side!r}")

    def opposite_side(self, side: str) -> str:
        if side == "lhs":
            return "rhs"
        if side == "rhs":
            return "lhs"
        raise ValueError(f"Unknown side: {side!r}")

    def text(self) -> str:
        return "+".join(self.lhs) + ">>" + "+".join(self.rhs)


@dataclass(frozen=True)
class RuleSpec:
    """Concrete reaction rule.

    The string is opaque to the solver and executable by the chosen backend.
    With the RDKit backend it is interpreted as reaction SMARTS/SMIRKS.
    """

    name: str
    smirks: str

    @property
    def lhs_count(self) -> int:
        lhs = self.smirks.split(">>", 1)[0]
        return len([x for x in lhs.split(".") if x.strip()])

    @property
    def rhs_count(self) -> int:
        rhs = self.smirks.split(">>", 1)[1]
        return len([x for x in rhs.split(".") if x.strip()])


@dataclass
class TupleConstraint:
    """Allowed joint assignments for several generated letters.

    This prevents the classic edge case where `(C,D)` candidates generated
    together are incorrectly projected into independent `C` and `D` domains.
    """

    name: str
    letters: Tuple[str, ...]
    tuples: Set[Tuple[str, ...]]
    provenance: str = ""

    def filtered(self, assignment: Mapping[str, str], domains: Mapping[str, Set[str]]) -> "TupleConstraint":
        kept: Set[Tuple[str, ...]] = set()
        for tup in self.tuples:
            ok = True
            for letter, value in zip(self.letters, tup):
                assigned = assignment.get(letter)
                if assigned is not None and assigned != value:
                    ok = False
                    break
                if value not in domains.get(letter, set()):
                    ok = False
                    break
            if ok:
                kept.add(tup)
        return TupleConstraint(self.name, self.letters, kept, self.provenance)


@dataclass
class Problem:
    reactions: Tuple[ReactionSpec, ...]
    rules: Dict[str, RuleSpec]
    pool: Tuple[str, ...]
    ground_truth: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping) -> "Problem":
        reactions = tuple(ReactionSpec.parse(r, name=f"R{i+1}") for i, r in enumerate(data["reactions"]))
        rules = {name: RuleSpec(name=name, smirks=smirks) for name, smirks in data["rules"].items()}
        pool = tuple(dict.fromkeys(canonical_smiles(clean_smiles(x)) for x in data["pool"]))
        ground_truth = {
            str(k): canonical_smiles(clean_smiles(v))
            for k, v in data.get("ground_truth", {}).items()
        }
        return cls(reactions=reactions, rules=rules, pool=pool, ground_truth=ground_truth)

    @property
    def species(self) -> Tuple[str, ...]:
        seen: List[str] = []
        for r in self.reactions:
            for x in (*r.lhs, *r.rhs):
                if x not in seen:
                    seen.append(x)
        return tuple(seen)


@dataclass
class SolveOptions:
    allow_reuse: bool = False
    require_all_pool_used: bool = True
    allow_generated: bool = True
    unknown_token: str = "__UNKNOWN__"
    max_solutions: int = 20
    max_states: int = 250_000
    max_generated_tuples_per_application: int = 200
    allow_output_permutations: bool = False

    # Generated-domain search is not a static CSP: a species that is absent
    # from the initial pool may only become available after another branch
    # fires a complete-side rule.  Therefore the solver may need to try more
    # than one promising next variable instead of committing to a single
    # deterministic variable order.  This is essential for cases such as
    # F -> G+B generating water before C can be inferred from C -> E+B.
    branch_variable_width: int = 8
    branch_only_frontier_letters: bool = True
    # Frontier selection should be rule-aware.  A RHS singleton such as H in
    # G+D>>H should not be treated as useful frontier when reverse inference is
    # disabled, because assigning H cannot fire any SynReactor call.  When True,
    # completion_gain counts only sides with at least one compatible rule use.
    rule_aware_frontier: bool = True

    # In generated-mode solving, some labels become strongly constrained before
    # they become directly rule-completing.  Example: F>>G+B may narrow B to
    # {O, CC=CC}; B must then be assigned before A+B can generate C.  If True,
    # such constrained/generated-domain labels remain selectable even when
    # branch_only_frontier_letters=True.
    include_constrained_letters_in_frontier: bool = True

    # If True, a rule can be used inversely during *inference* when the
    # complete graph side is the product side.  For a directional rule pool
    # such as SynReactor templates, keep this False unless you explicitly want
    # each template to be chemically reversible during frontier expansion.
    allow_rule_reverse: bool = False

    # Final solutions should normally respect the abstract graph direction:
    # for every A+B>>C+D, the assigned lhs molecules must generate the assigned
    # rhs molecules by a forward SynReactor application of at least one rule.
    # This prevents a RHS-complete inverse inference from being accepted as if
    # it proved the forward reaction.
    enforce_forward_validation: bool = True

    # Whether to treat a separate rule whose left-side arity matches the
    # abstract product side as an explicit inverse rule for RHS-complete
    # inference. This is disabled by default because arity alone cannot prove
    # that a template is the semantic inverse of the abstract reaction; using it
    # as a hard constraint can reject correct forward assignments. Enable only
    # when your rule pool is annotated/designed so explicit inverse templates
    # are intentionally present.
    allow_separate_inverse_rules: bool = False

    auto_assign_singletons: bool = True

    # Partial / explainable incomplete mode.  This is useful when the rule pool
    # is incomplete.  Instead of proving the whole graph unsatisfiable, the
    # solver can return frontier-consistent partial assignments and label
    # unreachable/unexplained species with ``unknown_token``.
    allow_partial_solutions: bool = False
    stop_when_frontier_exhausted: bool = True
    allow_rule_gaps: bool = False
    partial_ignore_pool_coverage: bool = True

    # More efficient/pruning features
    use_partial_order: bool = True
    partial_order_epsilon: float = 1.0e-6
    # "auto": safe assignment-only checking when generated molecules are allowed,
    #         domain arc pruning when the search space is closed over the pool.
    # "safe": only reject an edge when both endpoints are concretely assigned.
    # "domain": run aggressive domain arc consistency. Use this only when domains
    #           cannot grow later through rule-generated molecules.
    partial_order_mode: str = "auto"
    check_formula_balance: bool = True
    # Domain pruning from atom-balance/Hill-formula equations.  This is much
    # cheaper than rule execution and is crucial for large closed-pool cases.
    use_formula_pruning: bool = True
    # "auto": domain pruning when generated molecules are disallowed, safe/no
    #         domain pruning when domains may grow through generated molecules.
    # "safe": no domain pruning; final/complete reactions are still balanced.
    # "domain": aggressive domain pruning. Use only when domains are closed.
    formula_pruning_mode: str = "auto"
    max_side_formula_sums: int = 200_000
    max_formula_pruning_rounds: int = 20
    prune_pool_coverage: bool = True

    # Domain-level SynReactor support pruning.  This is the main acceleration
    # for large closed-pool benchmarks: after cheap formula pruning has reduced
    # candidate domains, the solver can test all currently feasible input-side
    # tuples for a reaction and delete molecule candidates that have no actual
    # SynReactor support.  In ``auto`` mode this is enabled only when generated
    # molecules are disabled, because otherwise future generated values may not
    # be present in current domains yet.
    use_rule_support_pruning: bool = True
    rule_support_pruning_mode: str = "auto"  # auto, off, domain
    max_rule_support_domain_product: int = 2_000
    max_rule_support_events_per_round: int = 1_000
    rule_support_formula_prefilter: bool = True

    # Closed-pool mode is useful when the molecule pool is intended to contain
    # every species in the graph.  If enabled, the solver avoids generated
    # molecules and uses formula/rule-support domain pruning aggressively.
    # Values: "auto", "off", "on".
    closed_pool_mode: str = "auto"

    # Symmetry/orbit handling
    use_orbits: bool = True
    orbit_backend: str = "auto"  # auto, synkit, networkx, none
    orbit_max_count: int = 10_000
    orbit_timeout_sec: Optional[float] = 20.0
    orbit_breaking: bool = True
    # Keep default conservative: search pruning only for two-member orbits.
    # Larger orbits are still used to collapse equivalent output solutions.
    orbit_breaking_max_orbit_size: int = 2
    orbit_collapse_solutions: bool = True

    # Trace/certificate verbosity
    keep_traces: bool = False
    log_diagrams: bool = True
    max_certificate_events: int = 2_000


@dataclass
class SolveResult:
    solutions: List[Dict[str, str]]
    rule_assignments: List[Dict[str, str]] = field(default_factory=list)
    info: Dict[str, object] = field(default_factory=dict)
    traces: List[List[str]] = field(default_factory=list)
    certificate: Dict[str, object] = field(default_factory=dict)
