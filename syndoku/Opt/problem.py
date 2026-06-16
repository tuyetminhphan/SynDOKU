from __future__ import annotations

import logging
import networkx as nx
from dataclasses import dataclass, field
from typing import Dict, Tuple, Iterable, Optional, FrozenSet, Any, Set

from ..Chem.formula import HillFormula
from ..Chem.reaction import Reaction, ReactionNetwork
from ..Chem.pool import FormulaPool, StructurePool
from ..PartialOrder.mass_relations import MassRelationBuilder, MassPoset
from ..Chem.conservation_law import ConservationLaw, ConservationLawFinder


logger = logging.getLogger("syndoku.problem")


@dataclass
class Problem:
    """
    A complete assignment instance: letters, pool, reactions.

    :param letters: Tuple of species labels (e.g., ('A','B',...)).
    :type letters: Tuple[str, ...]
    :param fpool: Mapping from pool-name to HillFormula.
    :type fpool: Dict[str, HillFormula]
    :param reactions: Tuple of Reaction objects (each must be satisfied).
    :type reactions: Tuple[Reaction, ...]
    """

    letters: Tuple[str, ...]
    reactions: ReactionNetwork
    fpool: Dict[str, HillFormula]
    spool: Dict[str, str]
    tpool: Dict[str, Any]
    symmetry_orbits: Tuple[FrozenSet[str], ...] = field(default_factory=tuple)
    mass_poset: Optional[MassPoset] = None
    conservation_law: Optional[ConservationLaw] = None
    allow_unknown: bool = False
    unknown_token: str = "__UNKNOWN__"
    infer_missing_species: bool = True

    # Symmetry detection helpers
    # ----------------------------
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
        Detect letter-orbits using SynKit CRN automorphism analysis.
        Returns only orbits over `letters` (reaction-nodes are discarded).
        """
        letters_set = set(letters)

        try:
            # SynKit imports (based on your provided code)
            from synkit.CRN.Hypergraph.conversion import rxns_to_hypergraph
            from synkit.CRN.Topo.canon import CRNCanonicalizer
        except Exception as e:
            logger.warning("Symmetry detection disabled (cannot import synkit): %r", e)
            return tuple()

        try:
            H = rxns_to_hypergraph(rxn_strings, parse_rule_from_suffix=False)
            c = CRNCanonicalizer(
                H,
                include_rule=include_rule,
                node_attr_keys=node_attr_keys,
                edge_attr_keys=edge_attr_keys,
                integer_ids=integer_ids,
                include_stoich=include_stoich
            )
            info: Dict[str, Any] = c.summary(
                max_depth=max_depth,
                timeout_sec=timeout_sec,
            )
            raw_orbits = info.get("orbits", []) or []
        except Exception as e:
            logger.warning("Symmetry detection failed; returning no orbits: %r", e)
            return tuple()

        # Keep only letter-nodes and only non-trivial orbits (size>=2)
        orbits_set = set()
        for orb in raw_orbits:
            try:
                orb_letters = {x for x in orb if x in letters_set}
            except Exception:
                continue
            if len(orb_letters) >= 2:
                orbits_set.add(frozenset(orb_letters))

        # Deterministic ordering: by smallest letter then size then lex tuple
        def _key(o: FrozenSet[str]):
            s = tuple(sorted(o))
            return (s[0], len(s), s)

        return tuple(sorted(orbits_set, key=_key))

    @staticmethod
    def parse(
        *,
        reactions: Iterable[str],
        letters: Optional[Iterable[str]] = None,
        spool: Optional[Iterable[str]] = None,
        fpool: Optional[Iterable[str]] = None,
        tpool: Optional[Dict[str, Any]] = None,
        detect_symmetry: bool = True,
        build_mass_poset: bool = True,
        build_conservation_law: bool = True,
        allow_unknown: bool = False,
        unknown_token: str = "__UNKNOWN__",
        infer_missing_species: bool = True,
    ) -> "Problem":
        """
        Construct a Problem from pool (formula strings) and reactions (strings).
        Infers the set of letters from the reactions and returns them sorted
        alphabetically. If `letters` is provided, only letters present in both
        `letters` and the reactions will be kept (and sorted).

        :param reactions: Iterable of reaction strings parseable by Reaction.parse().
        :type reactions: Iterable[str]
        :param letters: Optional explicit tuple of species labels
                        (for validation/filtering), e.g. ('A', 'B', 'C').
        :type letters: Optional[Iterable[str]]
        :param spool: Optional iterable of SMILES strings parsed by StructurePool.s2h().
        :type spool: Optional[Iterable[str]]
        :param fpool: Optional iterable of formula strings parseable by FormulaPool.parse().
                     Ignored if `spool` is provided.
        :type fpool: Optional[Iterable[str]]
        :param tpool: Optional mapping of tag -> description (or other metadata).
        :type tpool: Optional[Dict[str, str]]
        :return: Problem instance with alphabetically sorted `letters`.
        :rtype: Problem
        :raises ValueError: if parsing yields no letters or if reactions reference
                            letters not present in the provided `letters`.
        """
        logger.info("Parsing Problem instance")
        logger.debug(
            "parse options: detect_symmetry=%s, build_mass_poset=%s, "
            "letters_provided=%s, spool_provided=%s, fpool_provided=%s",
            detect_symmetry,
            build_mass_poset,
            letters is not None,
            spool is not None,
            fpool is not None,
        )
        # parse reactions first
        logger.info("Parsing reaction network")
        rxns = ReactionNetwork.from_str(reactions)

        # gather all referenced letters (set)
        referenced = rxns.species
        logger.debug(
            "Parsed %d reactions referencing %d species: %s",
            len(rxns),
            len(referenced),
            sorted(referenced),
        )

        if letters is None:
            # infer from referenced set and sort alphabetically
            inferred_letters = referenced
            logger.info(
                "No explicit letters provided; inferred %d letters",
                len(inferred_letters),
            )
        else:
            # validate provided letters (no duplicates)
            provided_seq = tuple(letters)
            logger.debug("Validating provided letters: %s", provided_seq)

            if len(set(provided_seq)) != len(provided_seq):
                raise ValueError("`letters` contains duplicate characters.")

            # check that all referenced letters appear in provided letters
            missing = referenced - set(provided_seq)
            if missing:
                raise ValueError(
                    "Reactions reference unknown letters not present in `letters`: "
                    + ", ".join(sorted(missing))
                )

            # keep only those provided letters that are actually referenced,
            # then sort alphabetically
            keep = set(referenced) & set(provided_seq)
            inferred_letters = tuple(sorted(keep))

            if not inferred_letters:
                raise ValueError("No provided letters are referenced by the reactions.")

            logger.info(
                "Using %d validated letters after filtering: %s",
                len(inferred_letters),
                inferred_letters,
            )

        # Build pools
        if spool:
            logger.info("Building structure pool from %d SMILES", len(spool))
            spool_map = StructurePool.s2h(list(spool), strict=True)
            fpool_map = spool_map.to_fpool(key="smiles")
            logger.debug(
                "Structure pool built: %d structures, %d formulas",
                len(spool_map),
                len(fpool_map),
            )

        else:
            spool_map = {}
            logger.info("Building formula pool")
            # parse pool into Pool (expects Pool.parse to accept an iterable of strings)
            if fpool is None:
                logger.warning(
                    "No spool or fpool provided; formula pool will be empty"
                )
                fpool_map = {}
            else:
                fpool_map = FormulaPool.parse(list(fpool))
                logger.debug(
                    "Formula pool built with %d entries", len(fpool_map)
                )

        # Symmetry detection
        symmetry_orbits: Tuple[FrozenSet[str], ...] = tuple()
        if detect_symmetry:
            logger.info("Detecting symmetry orbits")
            symmetry_orbits = Problem._detect_symmetry_orbits(
                reactions,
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

        # Mass poset construction
        mass_poset: Optional[MassPoset] = None
        if build_mass_poset:
            logger.info("Building mass poset from reactions")
            rel = MassRelationBuilder.from_reactions(rxns)
            mass_poset = rel.to_poset(return_graph=False, use_fallback_transitive_reduction=False)
            logger.debug("Mass poset constructed")
        else:
            logger.info("Mass poset construction disabled")

        # Conservation law construction
        conservation_law: Optional[ConservationLaw] = None

        if build_conservation_law:
            logger.info("Building conservation law from reactions")
            conservation_law = ConservationLawFinder.find(
                reactions=rxns,
                species=tuple(inferred_letters),
            )
            logger.debug(
                "Conservation law built: %d basis vectors, %d isomers, %d oligomers",
                len(conservation_law.basis),
                len(conservation_law.isomers),
                len(conservation_law.oligomers),
            )
        else:
            logger.info("Conservation-law construction disabled")


        # Final assembly
        logger.info(
            "Problem parsed successfully: %d letters, %d reactions, %d pool entries",
            len(inferred_letters),
            len(rxns),
            len(fpool_map),
        )
        return Problem(
            letters=inferred_letters,
            reactions=rxns,
            fpool=fpool_map,
            spool=spool_map,
            tpool=tpool or {},
            symmetry_orbits=symmetry_orbits,
            mass_poset=mass_poset,
            conservation_law=conservation_law,
            allow_unknown=allow_unknown,
            unknown_token=unknown_token,
            infer_missing_species=infer_missing_species,
        )

    def domain(self) -> "Domain":
        """
        Construct a Domain where each letter can take any entry from fpool.

        :return: New Domain instance with full domain per letter.
        :rtype: Domain
        """
        from ..Domain.domain import Domain

        return Domain.from_problem(self)

    def domain_from_mapping(self, mapping: Dict[str, Tuple[str, ...]]) -> "Domain":
        """
        Construct a Domain from a custom mapping letter -> pool IDs.

        :param mapping: Mapping letter -> tuple/list of fpool keys.
        :type mapping: Dict[str, Tuple[str, ...]]
        :return: New Domain instance.
        :rtype: Domain
        """
        from ..Domain.domain import Domain

        return Domain.from_mapping(mapping)

    def letter_frequencies(self, weight_by_coeff: bool = True) -> Dict[str, int]:
        """
        Count how often each letter appears in the reaction network, based on the
        stoichiometric matrix.

        Uses `self.reactions.stoichiometric_matrix()` which is assumed to have
        shape (n_letters, n_reactions), with rows ordered as `self.letters`.

        :param weight_by_coeff: If True, sum absolute stoichiometric coefficients
            per letter (e.g., reaction `2A + B >> C` contributes 2 for A, 1 for B,
            1 for C). If False, only count in how many reactions a letter appears
            (non-zero entry) regardless of coefficient.
        :type weight_by_coeff: bool
        :return: Mapping from letter -> frequency.
        :rtype: Dict[str, int]
        """
        # Get stoichiometric matrix: rows = letters, cols = reactions
        S = self.reactions.stoichiometric_matrix()

        # Basic sanity check (optional, but useful)
        if len(S) != len(self.letters):
            raise ValueError(
                "Stoichiometric matrix row count does not match number of letters."
            )

        freqs: Dict[str, int] = {}
        for i, L in enumerate(self.letters):
            row = S[i]
            if weight_by_coeff:
                # Sum absolute coefficients where the species participates
                total = 0
                for x in row:
                    # cast to int in case N is numpy array with np.int_ / float
                    v = int(x)
                    total += abs(v)
            else:
                # Count in how many reactions this species appears at all
                total = 0
                for x in row:
                    if int(x) != 0:
                        total += 1
            freqs[L] = total

        return freqs


    # ----------------------------
    # Disjoint component decomposition
    # ----------------------------

    @staticmethod
    def _letters_in_reaction(rxn: Reaction) -> Set[str]:
        return {t.letter for t in rxn.lhs} | {t.letter for t in rxn.rhs}

    def letter_cooccurrence_graph(self) -> nx.Graph:
        """
        Undirected letter graph: connect letters that co-occur in any reaction.
        This is the right graph for connected components / disjoint subgraphs.
        """
        G = nx.Graph()
        G.add_nodes_from(self.letters)
        for rxn in self.reactions:
            involved = sorted(self._letters_in_reaction(rxn))
            if len(involved) <= 1:
                continue
            for i in range(len(involved)):
                for j in range(i + 1, len(involved)):
                    G.add_edge(involved[i], involved[j])
        return G

    def connected_letter_components(self) -> Tuple[FrozenSet[str], ...]:
        """
        Connected components of the undirected letter co-occurrence graph.
        """
        G = self.letter_cooccurrence_graph()
        comps = [frozenset(c) for c in nx.connected_components(G)]
        # deterministic order: by size then lex
        comps.sort(key=lambda c: (len(c), tuple(sorted(c))))
        logger.debug("Problem components: %d | sizes=%s", len(comps), [len(c) for c in comps])
        if logger.isEnabledFor(logging.DEBUG):
            for k, c in enumerate(comps):
                logger.debug("  comp[%d] letters=%s", k, tuple(sorted(c)))
        return tuple(comps)

    def induced_subproblem(
        self,
        letters: Iterable[str],
        *,
        rebuild_mass_poset: bool = True,
    ) -> "Problem":
        """
        Build a new Problem induced by a subset of letters.
        Keeps the same pools (fpool/spool/tpool), but filters reactions and
        recomputes mass_poset (optional). Symmetry orbits are filtered to those
        fully contained in the subset.
        """
        Lset = set(str(x) for x in letters)
        if not Lset:
            raise ValueError("induced_subproblem: empty letter set")

        # reactions fully inside this component
        sub_rxns = ReactionNetwork.from_rxn(reactions=tuple(
            rx for rx in self.reactions if self._letters_in_reaction(rx) <= Lset
        )
        )

        # filter symmetry orbits: keep orbits fully contained in this component
        sub_orbits = tuple(
            orb for orb in (self.symmetry_orbits or tuple())
            if set(orb) <= Lset
        )

        # rebuild poset on the induced reactions
        sub_poset = None
        if rebuild_mass_poset and sub_rxns:
            try:
                rel = MassRelationBuilder.from_reactions(sub_rxns)
                sub_poset = rel.to_hasse()
            except Exception as e:
                logger.warning("induced_subproblem: mass_poset rebuild failed: %r", e)
                sub_poset = None

        # rebuild conservation law on the induced reactions
        sub_law = None
        if sub_rxns:
            try:
                sub_law = ConservationLawFinder.find(
                    reactions=sub_rxns,
                    species=tuple(sorted(Lset)),
                )
            except Exception as e:
                logger.warning(
                    "induced_subproblem: conservation_law rebuild failed: %r",
                    e,
                )
                sub_law = None

        out = Problem(
            letters=tuple(sorted(Lset)),
            reactions=sub_rxns,
            fpool=self.fpool,      # shared pool; orchestrator may restrict later
            spool=self.spool,
            tpool=self.tpool,
            symmetry_orbits=sub_orbits,
            mass_poset=sub_poset,
            conservation_law=sub_law,
        )

        logger.debug(
            "Built induced subproblem: |L|=%d |R|=%d |orbits|=%d",
            len(out.letters), len(out.reactions), len(out.symmetry_orbits),
        )
        return out

    def split_disjoint(self, *, rebuild_mass_poset: bool = True) -> Tuple["Problem", ...]:
        """
        Split this Problem into connected components (disjoint letter subgraphs).
        """
        comps = self.connected_letter_components()
        if len(comps) <= 1:
            return (self,)
        subs = tuple(self.induced_subproblem(c, rebuild_mass_poset=rebuild_mass_poset) for c in comps)
        logger.info("Split Problem into %d disjoint subproblem(s)", len(subs))
        return subs

    def with_fpool_keys(self, keys: Iterable[str]) -> "Problem":
        """
        Return a view of the same Problem but with fpool restricted to `keys`.
        Useful for enforcing global all-different across components by carrying
        an 'available pool' set in an orchestrator.
        """
        kset = set(str(k) for k in keys)
        sub_fpool = {k: v for k, v in self.fpool.items() if k in kset}
        logger.debug("with_fpool_keys: pool %d -> %d", len(self.fpool), len(sub_fpool))
        return Problem(
            letters=self.letters,
            reactions=self.reactions,
            fpool=sub_fpool,
            spool=self.spool,
            tpool=self.tpool,
            symmetry_orbits=self.symmetry_orbits,
            mass_poset=self.mass_poset,
        )