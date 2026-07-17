from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, Optional, Set, Tuple

import networkx as nx

from ..Chem.conservation_law import ConservationLaw, ConservationLawFinder
from ..Chem.formula import HillFormula
from ..Chem.pool import FormulaPool, StructurePool
from ..Chem.reaction import Reaction, ReactionNetwork
from ..PartialOrder.mass_relations import MassRelationBuilder, MassPoset


logger = logging.getLogger("syndoku.problem")


@dataclass
class Problem:
    """
    Complete finite-assignment problem.

    A problem contains:

    - abstract species letters
    - a reaction network over those letters
    - a molecular formula pool
    - an optional structure pool
    - optional template pool
    - optional symmetry orbits
    - optional mass partial order
    - optional cached conservation-law information

    Conservation-law information
    ----------------------------
    ``conservation_law`` stores compressed isomer/oligomer information inferred
    from the left nullspace. In the new design, pairwise ``Isomer`` and
    ``Oligomer`` objects are replaced by compressed ``IOGroup`` objects.

    Same-level members inside an ``IOGroup`` are isomers. Cross-level members
    are oligomer-like formula-scale relations.

    :param letters: Species labels.
    :type letters: Tuple[str, ...]
    :param reactions: Reaction network.
    :type reactions: ReactionNetwork
    :param fpool: Mapping from candidate ID to formula.
    :type fpool: Dict[str, HillFormula]
    :param spool: Mapping from candidate ID to structure/SMILES.
    :type spool: Dict[str, str]
    :param tpool: Template pool or template metadata.
    :type tpool: Dict[str, str]
    :param symmetry_orbits: Optional symmetry orbits over letters.
    :type symmetry_orbits: Tuple[FrozenSet[str], ...]
    :param mass_poset: Optional mass partial order.
    :type mass_poset: Optional[MassPoset]
    :param conservation_law: Optional cached conservation-law summary.
    :type conservation_law: Optional[ConservationLaw]
    :param allow_unknown: Whether partial-unknown mode is enabled.
    :type allow_unknown: bool
    :param unknown_token: Token used for unknown candidates.
    :type unknown_token: str
    :param infer_missing_species: Whether missing species may be inferred in
        partial-unknown workflows.
    :type infer_missing_species: bool
    """

    letters: Tuple[str, ...]
    reactions: ReactionNetwork
    fpool: Dict[str, HillFormula]
    spool: Dict[str, str]
    tpool: Dict[str, str]

    symmetry_orbits: Tuple[FrozenSet[str], ...] = field(default_factory=tuple)
    mass_poset: Optional[MassPoset] = None
    conservation_law: Optional[ConservationLaw] = None

    allow_unknown: bool = False
    unknown_token: str = "__UNKNOWN__"
    infer_missing_species: bool = True

    # ------------------------------------------------------------------
    # Symmetry detection helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_symmetry_orbits(
        rxn_strings: Iterable[str],
        *,
        letters: Iterable[str],
        include_rule: bool = False,
        node_attr_keys: Tuple[str, ...] = ("kind",),
        edge_attr_keys: Iterable[str] = ("role", "stoich"),
        integer_ids: bool = False,
        include_stoich: bool = True,
        max_depth: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> Tuple[FrozenSet[str], ...]:
        """
        Detect letter orbits using SynKit CRN automorphism analysis.

        Reaction nodes are discarded. Only non-trivial letter orbits are kept.

        :param rxn_strings: Reaction strings.
        :type rxn_strings: Iterable[str]
        :param letters: Letter labels to keep.
        :type letters: Iterable[str]
        :param include_rule: Whether to include rule labels in canonization.
        :type include_rule: bool
        :param node_attr_keys: Node attribute keys used by SynKit.
        :type node_attr_keys: Tuple[str, ...]
        :param edge_attr_keys: Edge attribute keys used by SynKit.
        :type edge_attr_keys: Iterable[str]
        :param integer_ids: Whether to use integer IDs.
        :type integer_ids: bool
        :param include_stoich: Whether to include stoichiometry.
        :type include_stoich: bool
        :param max_depth: Optional canonicalization depth limit.
        :type max_depth: Optional[int]
        :param timeout_sec: Optional timeout.
        :type timeout_sec: Optional[float]
        :return: Tuple of non-trivial letter orbits.
        :rtype: Tuple[FrozenSet[str], ...]
        """
        letters_set = set(str(letter) for letter in letters)

        try:
            try:
                # SynKit >= 2.0 canonical CRN API.
                from synkit.CRN.Structure import SynCRN
                from synkit.CRN.Symmetry import CRNCanonicalizer

                syncrn = SynCRN.from_reaction_strings(list(rxn_strings))
                canonicalizer = CRNCanonicalizer(
                    syncrn,
                    include_rule=include_rule,
                    include_stoich=include_stoich,
                )
                raw_orbits = canonicalizer.orbits(
                    timeout_sec=timeout_sec,
                )
                node_to_letter = {
                    node: str(attrs.get("label"))
                    for node, attrs in canonicalizer.G.nodes(data=True)
                    if attrs.get("kind") == "species"
                    and str(attrs.get("label")) in letters_set
                }

            except (ImportError, ModuleNotFoundError):
                # SynKit <= 1.x legacy hypergraph API.
                from synkit.CRN.Hypergraph.conversion import rxns_to_hypergraph
                from synkit.CRN.Topo.canon import CRNCanonicalizer

                hypergraph = rxns_to_hypergraph(
                    rxn_strings,
                    parse_rule_from_suffix=False,
                )
                canonicalizer = CRNCanonicalizer(
                    hypergraph,
                    include_rule=include_rule,
                    node_attr_keys=node_attr_keys,
                    edge_attr_keys=edge_attr_keys,
                    integer_ids=integer_ids,
                    include_stoich=include_stoich,
                )
                info: Dict[str, Any] = canonicalizer.summary(
                    max_depth=max_depth,
                    timeout_sec=timeout_sec,
                )
                raw_orbits = info.get("orbits", []) or []
                node_to_letter = {letter: letter for letter in letters_set}

        except Exception as exc:
            logger.warning(
                "Symmetry detection failed; returning no orbits: %r",
                exc,
            )
            return tuple()

        orbits_set: Set[FrozenSet[str]] = set()

        for orbit in raw_orbits:
            try:
                orbit_letters = {
                    node_to_letter.get(node, str(node))
                    for node in orbit
                    if node_to_letter.get(node, str(node)) in letters_set
                }
            except Exception:
                continue

            if len(orbit_letters) >= 2:
                orbits_set.add(frozenset(orbit_letters))

        def _key(orbit: FrozenSet[str]) -> Tuple[str, int, Tuple[str, ...]]:
            sorted_orbit = tuple(sorted(orbit))
            return sorted_orbit[0], len(sorted_orbit), sorted_orbit

        return tuple(sorted(orbits_set, key=_key))

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @staticmethod
    def parse(
        *,
        reactions: Iterable[str],
        letters: Optional[Iterable[str]] = None,
        spool: Optional[Iterable[str]] = None,
        fpool: Optional[Iterable[str]] = None,
        tpool: Optional[Dict[str, str]] = None,
        detect_symmetry: bool = True,
        reaction_pattern_order: str = "ascending",
        build_mass_poset: bool = False,
        build_conservation_law: bool = True,
        max_level: int = 12,
        allow_unknown: bool = False,
        unknown_token: str = "__UNKNOWN__",
        infer_missing_species: bool = True,
    ) -> "Problem":
        """
        Construct a :class:`Problem` from reaction strings and a candidate pool.

        If ``letters`` is not provided, letters are inferred from the reaction
        network. If ``letters`` is provided, every reaction-referenced letter
        must appear in it.

        ``build_conservation_law`` is optional because the nullspace can be
        computed lazily by ``DomainPruner`` or ``LetterSelector``.

        :param reactions: Iterable of reaction strings.
        :type reactions: Iterable[str]
        :param letters: Optional explicit letter labels.
        :type letters: Optional[Iterable[str]]
        :param spool: Optional iterable of SMILES strings.
        :type spool: Optional[Iterable[str]]
        :param fpool: Optional iterable of formula strings. Ignored if
            ``spool`` is provided.
        :type fpool: Optional[Iterable[str]]
        :param tpool: Optional template pool or metadata.
        :type tpool: Optional[Dict[str, str]]
        :param detect_symmetry: Whether to detect symmetry orbits.
        :type detect_symmetry: bool
        :param reaction_pattern_order: Optional reaction ordering.
            ``"ascending"`` gives one-to-one, one-to-many, many-to-many;
            ``"descending"`` reverses it; ``"none"`` preserves input order.
        :type reaction_pattern_order: str
        :param build_mass_poset: Whether to build the mass partial order.
        :type build_mass_poset: bool
        :param build_conservation_law: Whether to eagerly compute and cache the
            left-nullspace conservation law.
        :type build_conservation_law: bool
        :param max_level: Maximum IO-group level accepted by the conservation
            law finder.
        :type max_level: int
        :param allow_unknown: Whether partial-unknown mode is enabled.
        :type allow_unknown: bool
        :param unknown_token: Token used for unknown candidates.
        :type unknown_token: str
        :param infer_missing_species: Whether missing species may be inferred.
        :type infer_missing_species: bool
        :return: Parsed problem.
        :rtype: Problem
        :raises ValueError: If no valid letters are found or reactions reference
            letters outside the provided ``letters``.
        """
        logger.info("Parsing Problem instance")

        reaction_strings = tuple(str(rxn) for rxn in reactions)

        logger.debug(
            "parse options: detect_symmetry=%s build_mass_poset=%s "
            "build_conservation_law=%s letters_provided=%s spool_provided=%s "
            "fpool_provided=%s",
            detect_symmetry,
            build_mass_poset,
            build_conservation_law,
            letters is not None,
            spool is not None,
            fpool is not None,
        )

        logger.info("Parsing reaction network")
        rxns = ReactionNetwork.from_str(reaction_strings).sorted_by_pattern(
            reaction_pattern_order
        )
        reaction_strings = rxns.text()

        referenced = set(str(letter) for letter in rxns.species)

        logger.debug(
            "Parsed %d reactions referencing %d species: %s",
            len(rxns),
            len(referenced),
            sorted(referenced),
        )

        if letters is None:
            inferred_letters = tuple(sorted(referenced))

            if not inferred_letters:
                raise ValueError("No letters were referenced by the reactions.")

            logger.info(
                "No explicit letters provided; inferred %d letters",
                len(inferred_letters),
            )

        else:
            provided_seq = tuple(str(letter) for letter in letters)

            logger.debug("Validating provided letters: %s", provided_seq)

            if len(set(provided_seq)) != len(provided_seq):
                raise ValueError("`letters` contains duplicate labels.")

            missing = referenced - set(provided_seq)

            if missing:
                raise ValueError(
                    "Reactions reference unknown letters not present in `letters`: "
                    + ", ".join(sorted(missing))
                )

            keep = set(referenced) & set(provided_seq)
            inferred_letters = tuple(sorted(keep))

            if not inferred_letters:
                raise ValueError("No provided letters are referenced by reactions.")

            logger.info(
                "Using %d validated letters after filtering: %s",
                len(inferred_letters),
                inferred_letters,
            )

        if spool:
            spool_list = list(spool)

            logger.info(
                "Building structure pool from %d SMILES",
                len(spool_list),
            )

            spool_map = StructurePool.s2h(spool_list, strict=True)
            fpool_map = spool_map.to_fpool(key="smiles")

            logger.debug(
                "Structure pool built: %d structures, %d formulas",
                len(spool_map),
                len(fpool_map),
            )

        else:
            spool_map = {}

            logger.info("Building formula pool")

            if fpool is None:
                logger.warning(
                    "No spool or fpool provided; formula pool will be empty",
                )
                fpool_map = {}
            else:
                fpool_list = list(fpool)
                fpool_map = FormulaPool.parse(fpool_list)

                logger.debug(
                    "Formula pool built with %d entries",
                    len(fpool_map),
                )

        symmetry_orbits: Tuple[FrozenSet[str], ...] = tuple()

        if detect_symmetry:
            logger.info("Detecting symmetry orbits")

            symmetry_orbits = Problem._detect_symmetry_orbits(
                reaction_strings,
                letters=inferred_letters,
                include_rule=False,
                node_attr_keys=("kind",),
                edge_attr_keys=("role", "stoich"),
                integer_ids=False,
                include_stoich=True,
                max_depth=None,
                timeout_sec=None,
            )

            logger.debug(
                "Detected %d symmetry orbits: %s",
                len(symmetry_orbits),
                symmetry_orbits,
            )

        else:
            logger.info("Symmetry detection disabled")

        mass_poset: Optional[MassPoset] = None

        if build_mass_poset:
            logger.info("Building mass poset from reactions")

            try:
                relations = MassRelationBuilder.from_reactions(rxns)
                mass_poset = relations.to_poset(
                    return_graph=False,
                    use_fallback_transitive_reduction=False,
                )
                logger.debug("Mass poset constructed")

            except Exception as exc:
                logger.warning(
                    "Mass poset construction failed: %r",
                    exc,
                )
                mass_poset = None

        else:
            logger.info("Mass poset construction disabled")

        problem = Problem(
            letters=inferred_letters,
            reactions=rxns,
            fpool=fpool_map,
            spool=spool_map,
            tpool=tpool or {},
            symmetry_orbits=symmetry_orbits,
            mass_poset=mass_poset,
            conservation_law=None,
            allow_unknown=allow_unknown,
            unknown_token=str(unknown_token),
            infer_missing_species=bool(infer_missing_species),
        )

        if build_conservation_law:
            logger.info("Building conservation law from left nullspace")

            try:
                problem.conservation_law = ConservationLawFinder.from_problem(
                    problem,
                    max_level=max_level,
                )
                logger.debug(
                    "Conservation law constructed: io_groups=%d",
                    len(getattr(problem.conservation_law, "io_groups", ())),
                )

            except Exception as exc:
                logger.warning(
                    "Conservation-law construction failed: %r",
                    exc,
                )
                problem.conservation_law = None

        logger.info(
            "Problem parsed successfully: %d letters, %d reactions, " "%d pool entries",
            len(inferred_letters),
            len(rxns),
            len(fpool_map),
        )

        return problem

    # ------------------------------------------------------------------
    # Cached conservation law
    # ------------------------------------------------------------------

    def get_conservation_law(
        self,
        *,
        max_level: int = 12,
        rebuild: bool = False,
    ) -> ConservationLaw:
        """
        Return the cached conservation law, building it lazily if needed.

        :param max_level: Maximum IO-group level accepted by the conservation
            law finder.
        :type max_level: int
        :param rebuild: Whether to force recomputation.
        :type rebuild: bool
        :return: Conservation-law summary.
        :rtype: ConservationLaw
        """
        if self.conservation_law is not None and not rebuild:
            return self.conservation_law

        self.conservation_law = ConservationLawFinder.from_problem(
            self,
            max_level=max_level,
        )

        return self.conservation_law

    # ------------------------------------------------------------------
    # Domains
    # ------------------------------------------------------------------

    def domain(self) -> "Domain":
        """
        Construct a domain where each letter can take any entry from ``fpool``.

        :return: Full domain over the formula pool.
        :rtype: Domain
        """
        from ..Domain.domain import Domain

        return Domain.from_problem(self)

    def domain_from_mapping(
        self,
        mapping: Dict[str, Iterable[str]],
    ) -> "Domain":
        """
        Construct a domain from a custom mapping ``letter -> candidate IDs``.

        :param mapping: Mapping from letter to candidate IDs.
        :type mapping: Dict[str, Iterable[str]]
        :return: Domain instance.
        :rtype: Domain
        """
        from ..Domain.domain import Domain

        return Domain.from_mapping(mapping)

    # ------------------------------------------------------------------
    # Letter frequencies
    # ------------------------------------------------------------------

    def letter_frequencies(
        self,
        weight_by_coeff: bool = True,
    ) -> Dict[str, int]:
        """
        Count how often each letter appears in the reaction network.

        If ``weight_by_coeff=True``, absolute stoichiometric coefficients are
        summed. If false, only reaction incidence is counted.

        :param weight_by_coeff: Whether to weight by stoichiometric coefficient.
        :type weight_by_coeff: bool
        :return: Mapping from letter to frequency.
        :rtype: Dict[str, int]
        :raises ValueError: If the stoichiometric matrix row count is invalid.
        """
        matrix = self.reactions.stoichiometric_matrix()

        if len(matrix) != len(self.letters):
            raise ValueError(
                "Stoichiometric matrix row count does not match number of letters.",
            )

        freqs: Dict[str, int] = {}

        for i, letter in enumerate(self.letters):
            row = matrix[i]

            if weight_by_coeff:
                total = sum(abs(int(value)) for value in row)
            else:
                total = sum(1 for value in row if int(value) != 0)

            freqs[str(letter)] = int(total)

        return freqs

    # ------------------------------------------------------------------
    # Disjoint component decomposition
    # ------------------------------------------------------------------

    @staticmethod
    def _letters_in_reaction(
        rxn: Reaction,
    ) -> Set[str]:
        """
        Return all letters appearing in one reaction.

        :param rxn: Reaction object.
        :type rxn: Reaction
        :return: Set of letters.
        :rtype: Set[str]
        """
        return {str(term.letter) for term in rxn.lhs} | {
            str(term.letter) for term in rxn.rhs
        }

    def letter_cooccurrence_graph(self) -> nx.Graph:
        """
        Build the undirected letter co-occurrence graph.

        Letters are connected if they appear together in any reaction. This is
        the graph used for connected component decomposition.

        :return: Undirected co-occurrence graph.
        :rtype: nx.Graph
        """
        graph = nx.Graph()
        graph.add_nodes_from(self.letters)

        for rxn in self.reactions:
            involved = sorted(self._letters_in_reaction(rxn))

            if len(involved) <= 1:
                continue

            for i in range(len(involved)):
                for j in range(i + 1, len(involved)):
                    graph.add_edge(involved[i], involved[j])

        return graph

    def connected_letter_components(self) -> Tuple[FrozenSet[str], ...]:
        """
        Return connected components of the letter co-occurrence graph.

        :return: Connected letter components.
        :rtype: Tuple[FrozenSet[str], ...]
        """
        graph = self.letter_cooccurrence_graph()
        comps = [frozenset(component) for component in nx.connected_components(graph)]

        comps.sort(
            key=lambda component: (
                len(component),
                tuple(sorted(component)),
            )
        )

        logger.debug(
            "Problem components: %d | sizes=%s",
            len(comps),
            [len(component) for component in comps],
        )

        if logger.isEnabledFor(logging.DEBUG):
            for idx, component in enumerate(comps):
                logger.debug(
                    "  comp[%d] letters=%s",
                    idx,
                    tuple(sorted(component)),
                )

        return tuple(comps)

    def induced_subproblem(
        self,
        letters: Iterable[str],
        *,
        rebuild_mass_poset: bool = True,
        rebuild_conservation_law: bool = False,
        max_level: int = 12,
    ) -> "Problem":
        """
        Build a problem induced by a subset of letters.

        The formula pool, structure pool, and template pool are shared. Reactions
        are filtered to those fully contained in the selected letter set.

        Conservation law is not reused from the parent, because the induced
        reaction network has a different nullspace. It can be rebuilt eagerly
        with ``rebuild_conservation_law=True`` or lazily later.

        :param letters: Letters to keep.
        :type letters: Iterable[str]
        :param rebuild_mass_poset: Whether to rebuild the mass poset.
        :type rebuild_mass_poset: bool
        :param rebuild_conservation_law: Whether to rebuild conservation law.
        :type rebuild_conservation_law: bool
        :param max_level: Maximum IO-group level.
        :type max_level: int
        :return: Induced subproblem.
        :rtype: Problem
        :raises ValueError: If the letter set is empty.
        """
        letter_set = set(str(letter) for letter in letters)

        if not letter_set:
            raise ValueError("induced_subproblem: empty letter set")

        sub_rxns = ReactionNetwork.from_rxn(
            reactions=tuple(
                rxn
                for rxn in self.reactions
                if self._letters_in_reaction(rxn) <= letter_set
            )
        )

        sub_orbits = tuple(
            orbit
            for orbit in (self.symmetry_orbits or tuple())
            if set(orbit) <= letter_set
        )

        sub_poset: Optional[MassPoset] = None

        if rebuild_mass_poset and sub_rxns:
            try:
                relations = MassRelationBuilder.from_reactions(sub_rxns)
                sub_poset = relations.to_hasse()
            except Exception as exc:
                logger.warning(
                    "induced_subproblem: mass_poset rebuild failed: %r",
                    exc,
                )
                sub_poset = None

        out = Problem(
            letters=tuple(sorted(letter_set)),
            reactions=sub_rxns,
            fpool=self.fpool,
            spool=self.spool,
            tpool=self.tpool,
            symmetry_orbits=sub_orbits,
            mass_poset=sub_poset,
            conservation_law=None,
            allow_unknown=self.allow_unknown,
            unknown_token=self.unknown_token,
            infer_missing_species=self.infer_missing_species,
        )

        if rebuild_conservation_law:
            try:
                out.conservation_law = ConservationLawFinder.from_problem(
                    out,
                    max_level=max_level,
                )
            except Exception as exc:
                logger.warning(
                    "induced_subproblem: conservation-law rebuild failed: %r",
                    exc,
                )
                out.conservation_law = None

        logger.debug(
            "Built induced subproblem: |L|=%d |R|=%d |orbits|=%d",
            len(out.letters),
            len(out.reactions),
            len(out.symmetry_orbits),
        )

        return out

    def split_disjoint(
        self,
        *,
        rebuild_mass_poset: bool = True,
        rebuild_conservation_law: bool = False,
        max_level: int = 12,
    ) -> Tuple["Problem", ...]:
        """
        Split this problem into connected components.

        :param rebuild_mass_poset: Whether to rebuild mass posets in components.
        :type rebuild_mass_poset: bool
        :param rebuild_conservation_law: Whether to rebuild conservation law in
            components.
        :type rebuild_conservation_law: bool
        :param max_level: Maximum IO-group level.
        :type max_level: int
        :return: Tuple of component problems.
        :rtype: Tuple[Problem, ...]
        """
        components = self.connected_letter_components()

        if len(components) <= 1:
            return (self,)

        subs = tuple(
            self.induced_subproblem(
                component,
                rebuild_mass_poset=rebuild_mass_poset,
                rebuild_conservation_law=rebuild_conservation_law,
                max_level=max_level,
            )
            for component in components
        )

        logger.info(
            "Split Problem into %d disjoint subproblem(s)",
            len(subs),
        )

        return subs

    def with_fpool_keys(
        self,
        keys: Iterable[str],
    ) -> "Problem":
        """
        Return a view of the problem with the formula pool restricted to keys.

        This is useful for enforcing global all-different across components by
        carrying an available-pool set in an orchestrator.

        The reaction network is unchanged, so the conservation law can be reused.

        :param keys: Candidate IDs to keep.
        :type keys: Iterable[str]
        :return: Problem with restricted formula pool.
        :rtype: Problem
        """
        key_set = set(str(key) for key in keys)

        sub_fpool = {
            key: value for key, value in self.fpool.items() if str(key) in key_set
        }

        logger.debug(
            "with_fpool_keys: pool %d -> %d",
            len(self.fpool),
            len(sub_fpool),
        )

        return Problem(
            letters=self.letters,
            reactions=self.reactions,
            fpool=sub_fpool,
            spool=self.spool,
            tpool=self.tpool,
            symmetry_orbits=self.symmetry_orbits,
            mass_poset=self.mass_poset,
            conservation_law=self.conservation_law,
            allow_unknown=self.allow_unknown,
            unknown_token=self.unknown_token,
            infer_missing_species=self.infer_missing_species,
        )
