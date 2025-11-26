from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
    Union,
    Sequence
)

import copy
import re
from collections import defaultdict, deque

import networkx as nx


@dataclass
class HyperEdge:
    """
    One hyperedge representing a (possibly stoichiometric) reaction:

        reactants (species -> count)  ->  products (species -> count)
    """

    id: str
    reactants: Dict[str, int] = field(default_factory=dict)
    products: Dict[str, int] = field(default_factory=dict)
    rule: str = "r"

    def __post_init__(self) -> None:
        # purge zero counts and ensure ints >= 1, species as str
        self.reactants = {
            str(s): int(c) for s, c in self.reactants.items() if int(c) > 0
        }
        self.products = {
            str(s): int(c) for s, c in self.products.items() if int(c) > 0
        }

    def species(self) -> Set[str]:
        """
        Return all species participating in this edge.

        :returns: Set of species labels occurring as reactants or products.
        :rtype: Set[str]
        """
        return set(self.reactants.keys()) | set(self.products.keys())

    def is_trivial(self) -> bool:
        """
        Check if the reaction is stoichiometrically trivial.

        A reaction is trivial if the reactant and product multisets are identical.

        :returns: ``True`` if reactants equal products as multisets, else ``False``.
        :rtype: bool
        """
        return self.reactants == self.products

    def copy(self) -> HyperEdge:
        """
        Deep copy of the hyperedge.

        :returns: A deep-copied ``HyperEdge``.
        :rtype: HyperEdge
        """
        return copy.deepcopy(self)

    def __repr__(self) -> str:
        def fmt(side: Dict[str, int]) -> str:
            if not side:
                return "∅"
            parts = []
            for s in sorted(side.keys()):
                c = side[s]
                parts.append(f"{s}" if c == 1 else f"{c} {s}")
            return " + ".join(parts)

        r = fmt(self.reactants)
        p = fmt(self.products)
        return f"{self.id}: {r} >> {p}  (rule={self.rule})"


class DiHyperGraph:
    """
    Directed hypergraph where edges map many reactants -> many products.

    Species are identified by string keys; edge ids are strings.
    """

    def __init__(self) -> None:
        self.species: Set[str] = set()
        self.edges: Dict[str, HyperEdge] = {}  # id -> HyperEdge

        # per-rule counters used to produce readable ids like "r_1", "mechA_2"
        self._rule_counters: Dict[str, int] = defaultdict(int)

        # quick indices: species -> set of in/out edge ids
        self.species_to_in_edges: Dict[str, Set[str]] = defaultdict(set)
        self.species_to_out_edges: Dict[str, Set[str]] = defaultdict(set)

    # ------------------------------------------------------------------
    # Utilities / normalization
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_side(side: Iterable[str] | Mapping[str, int]) -> Dict[str, int]:
        """
        Normalize a reactant/product side to a stoichiometric dict.

        Accepts
        -------
        - iterable of species strings: ["A","B","A"]  -> {"A":2,"B":1}
        - iterable/set of unique species -> {"A":1,"B":1}
        - mapping species->count -> copy validated.

        :param side: Either a mapping ``species -> count`` or an iterable of species
                     (multiplicity counted).
        :type side: Iterable[str] | Mapping[str, int]
        :returns: Validated stoichiometric mapping with positive integer counts.
        :rtype: Dict[str, int]
        """
        if isinstance(side, Mapping):
            return {str(k): int(v) for k, v in side.items() if int(v) > 0}
        out: Dict[str, int] = {}
        for item in side:
            s = str(item).strip()
            if not s:
                continue
            out[s] = out.get(s, 0) + 1
        return out

    @staticmethod
    def _split_side_text(side: str) -> Dict[str, int]:
        """
        Parse a textual side into a stoichiometric dict.

        Supports forms like ``'2A+B'``, ``'2 A + B'``, ``'2*A+B'``, ``'10Fe+2Cl2'``.
        Counts must be nonnegative integers.

        :param side: Textual representation of one side of a reaction.
        :type side: str
        :returns: Stoichiometric mapping ``species -> count``.
        :rtype: Dict[str, int]
        """
        side = side.strip()
        if side == "" or side == "∅":
            return {}

        parts = [p.strip() for p in side.split("+") if p.strip()]
        out: Dict[str, int] = {}

        for part in parts:
            part = part.strip()
            if not part:
                continue

            # Normalize "2*A" -> "2 A"
            part_norm = part.replace("*", " ")
            tokens = part_norm.split()

            if len(tokens) == 1:
                token = tokens[0]

                # Case 1: pattern like "2A", "10Fe", "3Cl2"
                m = re.match(r"^(\d+)([A-Za-z].*)$", token)
                if m:
                    count = int(m.group(1))
                    sp = m.group(2)
                    out[sp] = out.get(sp, 0) + max(1, count)
                    continue

                # Case 2: bare species "A"
                out[token] = out.get(token, 0) + 1
            else:
                # Case 3: tokens like ["2","A"], ["3","Fe"], etc.
                try:
                    count = int(tokens[0])
                    sp = " ".join(tokens[1:])
                    out[sp] = out.get(sp, 0) + max(1, count)
                except ValueError:
                    # Fallback: treat the whole chunk as one species label
                    sp = " ".join(tokens)
                    out[sp] = out.get(sp, 0) + 1

        return out

    # ------------------------------------------------------------------
    # ID generation
    # ------------------------------------------------------------------
    def _next_edge_id_for_rule(self, rule: str) -> str:
        """
        Produce a unique edge id using the rule as prefix.

        Example: rule ``'r'`` → ``'r_1'``, ``'r_2'``, ...

        :param rule: Rule label/prefix used for id generation.
        :type rule: str
        :returns: Generated unique edge id.
        :rtype: str
        """
        cnt = self._rule_counters.get(rule, 0) + 1
        self._rule_counters[rule] = cnt
        return f"{rule}_{cnt}"

    # ------------------------------------------------------------------
    # Parsing / adding / removing
    # ------------------------------------------------------------------
    def add_rxn(
        self,
        reactant_side: Iterable[str] | Mapping[str, int],
        product_side: Iterable[str] | Mapping[str, int],
        rule: Optional[str] = None,
        edge_id: Optional[str] = None,
    ) -> HyperEdge:
        """
        Add a hyperedge from ``reactant_side`` to ``product_side``.

        :param reactant_side: Reactant side as mapping or iterable of species.
        :type reactant_side: Iterable[str] | Mapping[str, int]
        :param product_side: Product side as mapping or iterable of species.
        :type product_side: Iterable[str] | Mapping[str, int]
        :param rule: Rule label to attach; defaults to ``"r"`` if ``None``.
        :type rule: Optional[str]
        :param edge_id: Explicit edge id; if ``None``, an id is generated from ``rule``.
        :type edge_id: Optional[str]
        :returns: The created hyperedge.
        :rtype: HyperEdge
        :raises KeyError: If ``edge_id`` already exists.
        :raises ValueError: If both sides are empty.
        """
        rule = rule if rule is not None else "r"

        if edge_id is None:
            edge_id = self._next_edge_id_for_rule(rule)
        else:
            if edge_id in self.edges:
                raise KeyError(f"Edge id {edge_id!r} already exists")

        r_dict = self._normalize_side(reactant_side)
        p_dict = self._normalize_side(product_side)
        if not r_dict and not p_dict:
            raise ValueError("Reaction must have at least one reactant or product")

        e = HyperEdge(id=edge_id, reactants=r_dict, products=p_dict, rule=rule)
        self.edges[edge_id] = e

        # register species and indices
        for s in e.species():
            self.species.add(s)
            _ = self.species_to_in_edges[s]   # create key
            _ = self.species_to_out_edges[s]

        for s in e.reactants.keys():
            self.species_to_out_edges[s].add(edge_id)
        for s in e.products.keys():
            self.species_to_in_edges[s].add(edge_id)
        return e

    def add_rxn_from_str(
        self,
        reaction: str,
        rule: Optional[str] = None,
        *,
        parse_rule_from_suffix: bool = True,
    ) -> HyperEdge:
        """
        Parse a reaction string into a hyperedge and add it to the graph.

        The function accepts strings like ``"A+B>>C"`` and optionally parses a
        trailing meta section of the form ``" | rule=R1"`` when
        ``parse_rule_from_suffix`` is enabled. If both an explicit ``rule`` is
        provided and a suffix is present, the explicit rule is used (the suffix is
        ignored). To allow the suffix to take precedence, call with
        ``rule=None`` and leave ``parse_rule_from_suffix=True``.

        :param reaction: Reaction string in ``LHS>>RHS`` format, optionally followed
                        by a meta suffix like ``" | rule=Rk"``.
        :type reaction: str
        :param rule: Explicit rule label to attach to the created hyperedge. If
                    ``None`` and ``parse_rule_from_suffix`` is ``True``, the rule
                    is read from the suffix if present; otherwise the caller's
                    default applies upstream.
        :type rule: Optional[str]
        :param parse_rule_from_suffix: If ``True``, parse a trailing
                                    ``" | rule=..."`` suffix from ``reaction``
                                    when ``rule`` is not provided.
        :type parse_rule_from_suffix: bool, keyword-only
        :returns: The newly created hyperedge.
        :rtype: HyperEdge
        :raises ValueError: If the reaction string does not contain the ``">>"`` separator.
        """
        rule_local = rule
        core = reaction

        if parse_rule_from_suffix and "|" in reaction:
            core, meta = reaction.split("|", 1)
            meta = meta.strip()
            m = re.search(r"rule\s*=\s*([^\s]+)", meta)
            if m and rule_local is None:
                rule_local = m.group(1)

        core = core.strip()
        if ">>" not in core:
            raise ValueError(f"Invalid reaction format (missing '>>'): {reaction!r}")
        left, right = core.split(">>", 1)
        reactants = self._split_side_text(left)
        products = self._split_side_text(right)
        return self.add_rxn(reactants, products, rule=rule_local)

    def from_rxns(
        self,
        reactions: Union[
            Iterable[str],
            Iterable[Tuple[str, Optional[str]]],
            Mapping[str, Optional[str]],
        ],
        *,
        default_rule: str = "r",
        parse_rule_from_suffix: bool = True,
        rules: Optional[Sequence[Optional[str]]] = None,
        prefer_suffix: bool = False,
    ) -> "DiHyperGraph":
        """
        Build a graph from reaction strings with flexible rule sources.

        Supports two complementary ways to supply reaction rules:
        (1) inline suffix in the reaction string (e.g., ``"A+B>>C | rule=R1"``),
        (2) external rule specification via tuples, a mapping, or a parallel
        ``rules`` list. If both an external rule and a suffix rule are present
        for the same reaction, precedence is controlled by ``prefer_suffix``.

        :param reactions: Input reactions. Accepted forms:
                        - ``Iterable[str]`` (e.g., ``["A+B>>C", "C>>D | rule=R2"]``).
                            If ``rules`` is provided, it is zipped with the strings
                            as explicit per-line rules.
                        - ``Iterable[Tuple[str, Optional[str]]]`` (e.g.,
                            ``[("A+B>>C","R1"), ("C>>D", None)]``).
                        - ``Mapping[str, Optional[str]]`` (e.g.,
                            ``{"A+B>>C": "R1", "C>>D": None}``).
        :type reactions: Union[Iterable[str], Iterable[Tuple[str, Optional[str]]], Mapping[str, Optional[str]]]
        :param default_rule: Rule used when neither an explicit rule nor a suffix
                            rule is provided.
        :type default_rule: str, keyword-only
        :param parse_rule_from_suffix: If ``True``, parse ``" | rule=..."`` suffixes
                                    from reaction strings (effective when a per-line
                                    explicit rule is not taking precedence).
        :type parse_rule_from_suffix: bool, keyword-only
        :param rules: Parallel rules for ``Iterable[str]`` input. Length must match
                    the number of reaction strings.
        :type rules: Optional[Sequence[Optional[str]]], keyword-only
        :param prefer_suffix: Conflict policy when both explicit and suffix rules are
                            present. If ``False`` (default), the explicit rule takes
                            precedence; if ``True``, the suffix rule takes precedence.
        :type prefer_suffix: bool, keyword-only
        :returns: A new graph instance populated with the given reactions.
        :rtype: DiHyperGraph
        :raises ValueError: If a reaction string lacks the ``">>"`` separator, or if a
                            parallel ``rules`` sequence length does not match the number
                            of reactions.
        :notes: When explicit rule wins (``prefer_suffix=False``), the call to
                :meth:`add_rxn_from_str` disables suffix parsing to avoid accidental
                override. When suffix is preferred (``prefer_suffix=True``), the method
                first attempts to parse the suffix; if none is found, it falls back to
                the explicit rule (or ``default_rule`` when no explicit rule is provided).
        """

        # Normalize 'reactions' into iterable of (line, explicit_rule)
        if isinstance(reactions, Mapping):
            items: Iterable[Tuple[str, Optional[str]]] = reactions.items()
        else:
            if rules is not None:
                rxn_list = list(reactions)
                if len(rxn_list) != len(rules):
                    raise ValueError(
                        f"'rules' length ({len(rules)}) does not match number of "
                        f"reactions ({len(rxn_list)})."
                    )
                items = ((line, rules[i]) for i, line in enumerate(rxn_list))
            else:
                def _iter_items() -> Iterable[Tuple[str, Optional[str]]]:
                    for rec in reactions:
                        if isinstance(rec, tuple) and len(rec) >= 2:
                            yield (str(rec[0]), rec[1])
                        else:
                            yield (str(rec), None)
                items = _iter_items()

        for line, explicit_rule in items:
            if explicit_rule is not None:
                if prefer_suffix and parse_rule_from_suffix:
                    # Prefer suffix if present; else use explicit
                    if re.search(r"\|\s*rule\s*=\s*[^\s]+", line):
                        self.add_rxn_from_str(line, rule=None, parse_rule_from_suffix=True)
                    else:
                        self.add_rxn_from_str(line, rule=explicit_rule, parse_rule_from_suffix=False)
                else:
                    # Explicit wins; avoid suffix override
                    self.add_rxn_from_str(line, rule=explicit_rule, parse_rule_from_suffix=False)
            else:
                # No explicit rule: allow suffix, else default_rule
                self.add_rxn_from_str(
                    line,
                    rule=default_rule,
                    parse_rule_from_suffix=parse_rule_from_suffix,
                )

        return self

    def remove_rxn(self, edge_id: str) -> None:
        """Remove a hyperedge and update indices. Raises KeyError if missing."""
        if edge_id not in self.edges:
            raise KeyError(edge_id)
        e = self.edges.pop(edge_id)
        for s in list(e.reactants.keys()):
            self.species_to_out_edges[s].discard(edge_id)
            if not self.species_to_in_edges[s] and not self.species_to_out_edges[s]:
                self.species.discard(s)
                self.species_to_in_edges.pop(s, None)
                self.species_to_out_edges.pop(s, None)
        for s in list(e.products.keys()):
            self.species_to_in_edges[s].discard(edge_id)
            if not self.species_to_in_edges[s] and not self.species_to_out_edges[s]:
                self.species.discard(s)
                self.species_to_in_edges.pop(s, None)
                self.species_to_out_edges.pop(s, None)

    def remove_species(self, species: str, prune_orphans: bool = True) -> None:
        """
        Remove a species from the hypergraph. This removes the species from all
        reactions (reducing stoichiometry). If a reaction becomes empty on both sides,
        it will be removed. If prune_orphans True, also removes species that become orphaned.
        """
        if species not in self.species:
            raise KeyError(species)
        to_remove_edges = set()
        for eid in list(self.species_to_in_edges.get(species, [])):
            e = self.edges[eid]
            e.products.pop(species, None)
            self.species_to_in_edges[species].discard(eid)
            if not e.reactants and not e.products:
                to_remove_edges.add(eid)
        for eid in list(self.species_to_out_edges.get(species, [])):
            e = self.edges[eid]
            e.reactants.pop(species, None)
            self.species_to_out_edges[species].discard(eid)
            if not e.reactants and not e.products:
                to_remove_edges.add(eid)
        for eid in to_remove_edges:
            self.remove_reaction(eid)
        if prune_orphans:
            if (
                not self.species_to_in_edges.get(species)
                and not self.species_to_out_edges.get(species)
            ):
                self.species.discard(species)
                self.species_to_in_edges.pop(species, None)
                self.species_to_out_edges.pop(species, None)

    # ------------------------------------------------------------------
    # Query / utility
    # ------------------------------------------------------------------
    def get_edge(self, edge_id: str) -> HyperEdge:
        return self.edges[edge_id]

    def species_list(self) -> List[str]:
        return sorted(self.species)

    def edge_list(self) -> List[HyperEdge]:
        return list(self.edges.values())

    def __len__(self) -> int:
        return len(self.edges)

    def __contains__(self, item: str) -> bool:
        return item in self.species or item in self.edges

    def __iter__(self) -> Iterator[HyperEdge]:
        return iter(self.edge_list())

    def copy(self) -> DiHyperGraph:
        return copy.deepcopy(self)

    def merge(self, other: Any, prefix_edges: bool = True) -> None:
        """
        Merge another hypergraph-like object into this one.

        Requires that `other` exposes edge_list() and its edges have
        `id`, `rule`, `reactants`, `products`.
        """
        if not hasattr(other, "edge_list"):
            raise TypeError("other must expose edge_list() for merge")

        for e in other.edge_list():  # type: ignore[attr-defined]
            new_id = getattr(e, "id", None)
            rule = getattr(e, "rule", "r")
            if prefix_edges or new_id is None or new_id in self.edges:
                new_id = self._next_edge_id_for_rule(rule)
            self.add_reaction(e.reactants, e.products, rule=rule, edge_id=new_id)

    # ------------------------------------------------------------------
    # Graph exports
    # ------------------------------------------------------------------
    def to_bipartite(
        self,
        *,
        species_prefix: str = "S:",
        reaction_prefix: str = "R:",
        bipartite_values: Tuple[int, int] = (0, 1),
        include_stoich: bool = True,
        include_role: bool = True,
        include_isolated_species: bool = True,
        integer_ids: bool = True,
        include_species_attr: bool = False,
        include_edge_id_attr: bool = False,
    ) -> nx.DiGraph:
        """
        Export as bipartite NetworkX directed graph.

        Node-ID modes
        -------------
        - integer_ids = True (default):
            species nodes:  1..N
            reaction nodes: N+1..N+M
            species nodes have 'label' (display name); include 'species' attribute only
                if include_species_attr=True.
            reaction nodes have 'label' (rule) and 'rule'; include 'edge_id'
                only if include_edge_id_attr=True.
        - integer_ids = False:
            species nodes:  f"{species_prefix}{name}"
            reaction nodes: f"{reaction_prefix}{edge_id}"
            (same attr behavior controlled by include_species_attr/include_edge_id_attr)
        """
        G = nx.DiGraph()
        species_val, reaction_val = bipartite_values

        # which species to include
        if include_isolated_species:
            species_iter = sorted(self.species)
        else:
            species_iter = sorted(
                {
                    s
                    for s in self.species
                    if (self.species_to_in_edges.get(s) or self.species_to_out_edges.get(s))
                }
            )

        def make_sp_attrs(s: str) -> Dict[str, Any]:
            attrs: Dict[str, Any] = {"bipartite": species_val, "label": s, "kind": "species"}
            if include_species_attr:
                attrs["species"] = s
            return attrs

        def make_rxn_attrs(eid: str, rule: str) -> Dict[str, Any]:
            attrs: Dict[str, Any] = {"bipartite": reaction_val, "label": rule, "kind": "reaction"}
            if include_edge_id_attr:
                attrs["edge_id"] = eid
            return attrs

        def make_e_attrs(role: Optional[str], stoich: Optional[int]) -> Dict[str, Any]:
            attrs: Dict[str, Any] = {}
            if include_stoich and stoich is not None:
                attrs["stoich"] = int(stoich)
            if include_role and role is not None:
                attrs["role"] = role
            return attrs


        species_map: Dict[str, Any] = {}
        next_id = 1

        def add_sp_node(s: str) -> Any:
            nonlocal next_id
            if s in species_map:
                return species_map[s]
            if integer_ids:
                nid = next_id
                next_id += 1
            else:
                nid = f"{species_prefix}{s}"
            species_map[s] = nid
            if not G.has_node(nid):
                G.add_node(nid, **make_sp_attrs(s))
            return nid

        def add_rxn_node(eid: str, rule: str) -> Any:
            nonlocal next_id
            if integer_ids:
                nid = next_id
                next_id += 1
            else:
                nid = f"{reaction_prefix}{eid}"
            G.add_node(nid, **make_rxn_attrs(eid, rule))
            return nid

        # --- create initial species nodes --------------------------------------
        for s in species_iter:
            add_sp_node(s)

        # --- reactions + incidence edges ---------------------------------------
        for eid, e in sorted(self.edges.items()):
            rnode = add_rxn_node(eid, e.rule)

            # reactant arcs: species -> reaction
            for s, c in e.reactants.items():
                u = add_sp_node(s)
                G.add_edge(u, rnode, **make_e_attrs("reactant", c))

            # product arcs: reaction -> species
            for s, c in e.products.items():
                v = add_sp_node(s)
                G.add_edge(rnode, v, **make_e_attrs("product", c))

        return G

    def to_species_graph(self) -> nx.DiGraph:
        """
        Collapse hyperedges to a directed species->species graph:

        For each hyperedge, create edges from each reactant to each product with attrs:
        - via:   set of edge ids
        - rules: set of rule names
        - min_stoich: min stoichiometric multiplicity
        """
        G = nx.DiGraph()
        for s in self.species:
            G.add_node(s, label=s, kind="species")
        for eid, e in self.edges.items():
            for r, rc in e.reactants.items():
                for p, pc in e.products.items():
                    if G.has_edge(r, p):
                        data = G[r][p]
                        data["via"].add(eid)
                        data["rules"].add(e.rule)
                        data["min_stoich"] = min(
                            data["min_stoich"], min(rc, pc)
                        )
                    else:
                        G.add_edge(
                            r,
                            p,
                            via={eid},
                            rules={e.rule},
                            min_stoich=min(rc, pc),
                        )
        return G

    # ------------------------------------------------------------------
    # Incidence / stoichiometry
    # ------------------------------------------------------------------
    def incidence_matrix(self) -> Tuple[List[str], List[str], Dict[Tuple[str, str], int]]:
        """
        Sparse stoichiometric matrix as (species, edges, mapping).

        mapping[(s, eid)] = signed count (negative for reactants, positive for products).
        """
        species_order = self.species_list()
        edge_order = sorted(self.edges.keys())
        mapping: Dict[Tuple[str, str], int] = {}
        for eid in edge_order:
            e = self.edges[eid]
            for s, c in e.reactants.items():
                mapping[(s, eid)] = mapping.get((s, eid), 0) - int(c)
            for s, c in e.products.items():
                mapping[(s, eid)] = mapping.get((s, eid), 0) + int(c)
        return species_order, edge_order, mapping

    # ------------------------------------------------------------------
    # Traversal / path finding
    # ------------------------------------------------------------------
    def neighbors(self, species: str) -> Set[str]:
        """
        Species reachable from `species` via one reaction step
        (reactant -> product).
        """
        if species not in self.species:
            raise KeyError(species)
        out: Set[str] = set()
        for eid in self.species_to_out_edges.get(species, ()):
            e = self.edges[eid]
            out.update(e.products.keys())
        return out

    def paths(
        self,
        source: str,
        target: str,
        max_hops: int = 4,
        max_paths: Optional[int] = None,
    ) -> List[List[str]]:
        """
        Simple species-to-species paths up to `max_hops`.
        """
        if source not in self.species or target not in self.species:
            raise KeyError("source/target not in hypergraph")
        paths: List[List[str]] = []
        q = deque([[source]])
        while q:
            path = q.popleft()
            if len(path) - 1 > max_hops:
                continue
            last = path[-1]
            if last == target:
                paths.append(path)
                if max_paths is not None and len(paths) >= max_paths:
                    break
                continue
            for nbr in sorted(self.neighbors(last)):
                if nbr in path:
                    continue
                q.append(path + [nbr])
        return paths

    # ------------------------------------------------------------------
    # Pretty-print helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _format_side(side: Dict[str, int]) -> str:
        if not side:
            return "∅"
        parts = []
        for s in sorted(side.keys()):
            c = side[s]
            parts.append(f"{c} {s}" if c != 1 else s)
        return " + ".join(parts)

    def species_summary(
        self, species: Optional[Iterable[str]] = None
    ) -> List[Tuple[str, List[str], List[str]]]:
        species_iter = species if species is not None else sorted(self.species)
        out = []
        for s in species_iter:
            ins = sorted(self.species_to_in_edges.get(s, []))
            outs = sorted(self.species_to_out_edges.get(s, []))
            out.append((s, ins, outs))
        return out

    def print_species(
        self,
        species: Optional[Iterable[str]] = None,
        show_counts: bool = True,
    ) -> None:
        rows = self.species_summary(species=species)
        if not rows:
            print("No species.")
            return
        longest = max((len(s) for s, _, _ in rows), default=7)
        header = f"{'Species'.ljust(longest)}   In-edges          Out-edges"
        print(header)
        print("-" * len(header))
        for s, ins, outs in rows:
            ins_str = ", ".join(ins) if ins else "—"
            outs_str = ", ".join(outs) if outs else "—"
            if show_counts:
                ic = len(ins)
                oc = len(outs)
                print(
                    f"{s.ljust(longest)}        "
                    f"[{ic:2d}] {ins_str:<10}   "
                    f"[{oc:2d}] {outs_str}"
                )
            else:
                print(f"{s.ljust(longest)}        {ins_str:<10}   {outs_str}")

    def edge_summary(
        self, edge_ids: Optional[Iterable[str]] = None
    ) -> List[Tuple[str, str, Dict[str, int], Dict[str, int]]]:
        ids = list(edge_ids) if edge_ids is not None else sorted(self.edges.keys())
        out = []
        for eid in ids:
            e = self.edges[eid]
            out.append((eid, e.rule, dict(e.reactants), dict(e.products)))
        return out

    def print_edges(
        self,
        edge_ids: Optional[Iterable[str]] = None,
        show_stoich: bool = True,
    ) -> None:
        rows = self.edge_summary(edge_ids)
        if not rows:
            print("No edges.")
            return
        print("Edge id   Rule   Reactants -> Products")
        print("-" * 60)
        for eid, rule, reactants, products in rows:
            if show_stoich:
                left = self._format_side(reactants)
                right = self._format_side(products)
            else:
                left = ", ".join(sorted(reactants.keys()) or ["∅"])
                right = ", ".join(sorted(products.keys()) or ["∅"])
            print(f"{eid:<8}  {rule:<6}  {left}  ->  {right}")

    def print_attrs(
        self,
        *,
        species_prefix: str = "S:",
        reaction_prefix: str = "R:",
        include_nodes: bool = True,
        include_edges: bool = True,
        max_rows: Optional[int] = 50,
        integer_ids: bool = True,
        include_species_attr: bool = False,
        include_edge_id_attr: bool = False,
    ) -> None:
        """
        Print NetworkX bipartite nodes/edges with attributes.
        """
        G = self.to_bipartite(
            species_prefix=species_prefix,
            reaction_prefix=reaction_prefix,
            integer_ids=integer_ids,
            include_species_attr=include_species_attr,
            include_edge_id_attr=include_edge_id_attr,
        )
        if include_nodes:
            print("Nodes:")
            print("-" * 40)
            for i, (n, attrs) in enumerate(G.nodes(data=True)):
                if max_rows is not None and i >= max_rows:
                    print(f"... ({len(G.nodes()) - max_rows} more)")
                    break
                print(f"{n}: {attrs}")
            print()
        if include_edges:
            print("Edges:")
            print("-" * 40)
            for i, (u, v, attrs) in enumerate(G.edges(data=True)):
                if max_rows is not None and i >= max_rows:
                    print(f"... ({len(G.edges()) - max_rows} more)")
                    break
                print(f"{u} -> {v}: {attrs}")
            print()

    def __repr__(self) -> str:
        lines = ["DiHyperGraph:"]
        for e in self.edge_list():
            lines.append("  " + repr(e))
        lines.append("Species: " + ", ".join(sorted(self.species)))
        return "\n".join(lines)


# -------------------------------------------------------------------------
# Helpers to build NetworkX graphs from CRN
# -------------------------------------------------------------------------
def _species_graph(hg: DiHyperGraph) -> nx.DiGraph:
    """
    Species-collapsed graph with 'label'/'kind' attributes.
    """
    Gs = hg.to_species_reaction_graph()
    for n in list(Gs.nodes()):
        Gs.nodes[n]["label"] = str(n)
        Gs.nodes[n]["kind"] = Gs.nodes[n].get("kind", "species")
    return Gs


def _bip_graph(
    hg: DiHyperGraph,
    integer_ids: bool = True,
    include_stoich: bool = True,
) -> nx.DiGraph:
    """
    Bipartite graph with 'label'/'kind' attributes.
    """
    G = hg.to_networkx_bipartite(
        integer_ids=integer_ids,
        include_stoich=include_stoich,
    )
    for n, d in G.nodes(data=True):
        if "label" not in d:
            G.nodes[n]["label"] = str(n)
        if "kind" not in d:
            if "bipartite" in d:
                G.nodes[n]["kind"] = "reaction" if d.get("bipartite") == 1 else "species"
            else:
                G.nodes[n]["kind"] = d.get("kind", "unknown")
    return G