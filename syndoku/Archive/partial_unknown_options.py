from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PartialUnknownOptions:
    """
    Options for :class:`~syndoku.Solver.partial_unknown_solver.PartialUnknownSolver`.

    The options avoid boolean/mode duplication. Mode strings are the source of
    truth for behavior that has more than one enabled state:

    - ``template_arity_mode`` controls strict vs. intramolecular-relaxed
      template indexing.
    - ``partial_order_mode`` controls partial-order validation/pruning.
    - ``rule_support_pruning_mode`` controls closed-domain template-support
      pruning.

    :param max_solutions: Maximum number of accepted solutions.
    :type max_solutions: int
    :param max_states: Maximum number of DFS states to explore.
    :type max_states: int
    :param allow_reuse: Whether different letters may share a candidate value.
    :type allow_reuse: bool
    :param require_all_pool_used: Whether every original pool candidate must be
        used by a complete solution.
    :type require_all_pool_used: bool
    :param prune_pool_coverage: Whether impossible pool coverage should reject a
        branch early.
    :type prune_pool_coverage: bool
    :param allow_generated: Whether template-generated candidates outside the
        original pool may be added to domains.
    :type allow_generated: bool
    :param allow_partial_solutions: Whether unresolved letters may be reported
        with ``unknown_token``.
    :type allow_partial_solutions: bool
    :param allow_rule_gaps: Whether unsupported complete-side applications may
        produce unknown outputs instead of immediate contradiction.
    :type allow_rule_gaps: bool
    :param stop_when_frontier_exhausted: Whether partial mode stops when no
        remaining letter can activate a complete side.
    :type stop_when_frontier_exhausted: bool
    :param unknown_token: Token used for unresolved labels.
    :type unknown_token: str
    :param auto_assign_singletons: Whether singleton domains are assigned
        automatically during propagation.
    :type auto_assign_singletons: bool
    :param keep_traces: Whether human-readable and structured traces are stored.
    :type keep_traces: bool
    :param trace_preview_limit: Maximum removed-candidate preview size in trace
        events.
    :type trace_preview_limit: int
    :param use_domain_pruning: Whether :class:`DomainPruner` is used.
    :type use_domain_pruning: bool
    :param domain_pruning_max_iters: Initial domain-pruning fixpoint budget.
    :type domain_pruning_max_iters: int
    :param domain_pruning_incremental_max_iters: Incremental pruning budget per
        changed search revision.
    :type domain_pruning_incremental_max_iters: int
    :param formula_balance_pruning: Whether exhaustive formula-balance pruning
        is enabled inside :class:`DomainPruner`.
    :type formula_balance_pruning: bool
    :param max_formula_sums: Maximum side formula sums before conservative skip.
    :type max_formula_sums: int
    :param use_mass_pruning: Whether mass pruning is enabled in
        :class:`DomainPruner`.
    :type use_mass_pruning: bool
    :param mass_decimals: Decimal precision for quantized masses.
    :type mass_decimals: int
    :param partial_order_mode: One of ``"off"``, ``"safe"``, or ``"domain"``.
        ``"safe"`` validates assigned endpoints only; ``"domain"`` also prunes
        domains.
    :type partial_order_mode: str
    :param poset_max_iters: Maximum partial-order pruning rounds.
    :type poset_max_iters: int
    :param rule_support_pruning_mode: One of ``"auto"``, ``"off"``, or
        ``"domain"``.
    :type rule_support_pruning_mode: str
    :param closed_pool_mode: One of ``"auto"``, ``"off"``, or ``"on"``. Used
        by ``rule_support_pruning_mode="auto"``.
    :type closed_pool_mode: str
    :param max_rule_support_domain_product: Enumeration cutoff for closed-domain
        rule support pruning.
    :type max_rule_support_domain_product: int
    :param rule_support_formula_prefilter: Whether rule-support pruning should
        use a formula-balance prefilter.
    :type rule_support_formula_prefilter: bool
    :param template_arity_mode: One of ``"exact"`` or
        ``"relaxed_intramolecular"``. ``"exact"`` requires template arity to
        equal reaction arity. ``"relaxed_intramolecular"`` allows template side
        counts to be greater than or equal to reaction side counts, but the
        generated tuple must still exactly match the abstract output side.
    :type template_arity_mode: str
    :param invert_template: Whether implicit reverse execution of templates is
        allowed.
    :type invert_template: bool
    :param map_backwards: Whether explicit inverse templates may map RHS to LHS.
    :type map_backwards: bool
    :param allow_output_permutations: Whether generated output permutations are
        included by :class:`TemplateExecutionCache`.
    :type allow_output_permutations: bool
    :param max_generated_tuples_per_application: Maximum generated tuples stored
        per template application.
    :type max_generated_tuples_per_application: int
    :param enforce_forward_validation: Whether final assignments must be
        supported in the abstract forward direction.
    :type enforce_forward_validation: bool
    :param check_formula_balance: Whether final assigned reactions must be atom
        balanced by formula.
    :type check_formula_balance: bool
    :param use_symmetry_no_good: Enable SBDS no-good learning.
    :type use_symmetry_no_good: bool
    :param use_symmetry_dominance: Enable SBDD dominance pruning.
    :type use_symmetry_dominance: bool
    :param use_symmetry_lex_leader: Enable orbit-order / lex-leader pruning.
    :type use_symmetry_lex_leader: bool
    :param symmetry_require_equal_init_domains: Require equal initial domains
        before orbit-order constraints are activated.
    :type symmetry_require_equal_init_domains: bool
    :param use_frequency: Whether :class:`LetterSelector` uses frequency data.
    :type use_frequency: bool
    :param branch_variable_width: Number of candidate branch variables tried per
        state.
    :type branch_variable_width: int
    :param branch_only_frontier_letters: Whether to branch only on frontier
        letters when possible.
    :type branch_only_frontier_letters: bool
    :param include_constrained_letters_in_frontier: Whether constrained/generated
        letters are allowed in the frontier fallback.
    :type include_constrained_letters_in_frontier: bool
    :param max_certificate_events: Maximum detailed diagnostic events retained.
    :type max_certificate_events: int

    **Example**

    .. code-block:: python

        >>> opts = PartialUnknownOptions(template_arity_mode="exact")
        >>> opts.template_arity_mode
        'exact'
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

    partial_order_mode: str = "safe"
    poset_max_iters: int = 3

    rule_support_pruning_mode: str = "auto"
    closed_pool_mode: str = "auto"
    max_rule_support_domain_product: int = 20_000
    rule_support_formula_prefilter: bool = True

    template_arity_mode: str = "relaxed_intramolecular"
    invert_template: bool = True
    map_backwards: bool = False
    allow_output_permutations: bool = True
    max_generated_tuples_per_application: int = 200
    enforce_forward_validation: bool = True
    check_formula_balance: bool = True

    use_symmetry_no_good: bool = True
    use_symmetry_dominance: bool = True
    use_symmetry_lex_leader: bool = True
    symmetry_require_equal_init_domains: bool = True

    use_frequency: bool = True
    branch_variable_width: int = 2
    branch_only_frontier_letters: bool = False
    include_constrained_letters_in_frontier: bool = True

    max_certificate_events: int = 10_000

    def __post_init__(self) -> None:
        """
        Validate option modes after initialization.

        :return: None.
        :rtype: None
        :raises ValueError: If a mode option is unsupported.
        """
        if self.template_arity_mode not in {"exact", "relaxed_intramolecular"}:
            raise ValueError(
                "template_arity_mode must be one of: 'exact', "
                "'relaxed_intramolecular'"
            )
        if self.partial_order_mode not in {"off", "safe", "domain"}:
            raise ValueError("partial_order_mode must be one of: off, safe, domain")
        if self.rule_support_pruning_mode not in {"auto", "off", "domain"}:
            raise ValueError(
                "rule_support_pruning_mode must be one of: auto, off, domain"
            )
        if self.closed_pool_mode not in {"auto", "off", "on"}:
            raise ValueError("closed_pool_mode must be one of: auto, off, on")
        if self.max_solutions <= 0:
            raise ValueError("max_solutions must be positive")
        if self.max_states <= 0:
            raise ValueError("max_states must be positive")
        if self.branch_variable_width <= 0:
            raise ValueError("branch_variable_width must be positive")
