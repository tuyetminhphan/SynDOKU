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
    Protocol,
    Set,
    Tuple,
)

import copy
import os
import re
import time
from collections import defaultdict, deque

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.isomorphism import DiGraphMatcher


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
        """All species participating in this edge."""
        return set(self.reactants.keys()) | set(self.products.keys())

    def is_trivial(self) -> bool:
        """True if reactants and products are the same multiset."""
        return self.reactants == self.products

    def copy(self) -> HyperEdge:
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


class HyperGraph(CRN):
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
        - mapping species->count -> copy validated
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
        Parse text like '2A+B', '2 A + B', '2*A+B', 'A+B', '10Fe+2Cl2'
        into a stoichiometric dict.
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
        """Produce a unique edge id using the rule as prefix (e.g. 'r_1')."""
        cnt = self._rule_counters.get(rule, 0) + 1
        self._rule_counters[rule] = cnt
        return f"{rule}_{cnt}"

    # ------------------------------------------------------------------
    # Parsing / adding / removing
    # ------------------------------------------------------------------
    def add_reaction(
        self,
        reactant_side: Iterable[str] | Mapping[str, int],
        product_side: Iterable[str] | Mapping[str, int],
        rule: Optional[str] = None,
        edge_id: Optional[str] = None,
    ) -> HyperEdge:
        """
        Add a hyperedge from reactant_side -> product_side.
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
            _ = self.species_to_in_edges[s]
            _ = self.species_to_out_edges[s]

        for s in e.reactants.keys():
            self.species_to_out_edges[s].add(edge_id)
        for s in e.products.keys():
            self.species_to_in_edges[s].add(edge_id)
        return e

    def add_reaction_from_string(
        self,
        line: str,
        rule: Optional[str] = None,
        *,
        parse_rule_from_suffix: bool = True,
    ) -> HyperEdge:
        """
        Parse a line like "2A+B>>C" or "A+B>>C | rule=R1" into an HyperEdge.
        """
        rule_local = rule

        core = line
        if parse_rule_from_suffix and "|" in line:
            core, meta = line.split("|", 1)
            meta = meta.strip()
            m = re.search(r"rule\s*=\s*([^\s]+)", meta)
            if m and rule_local is None:
                rule_local = m.group(1)

        core = core.strip()
        if ">>" not in core:
            raise ValueError(f"Invalid reaction format (missing '>>'): {line!r}")
        left, right = core.split(">>", 1)
        reactants = self._split_side_text(left)
        products = self._split_side_text(right)
        return self.add_reaction(reactants, products, rule=rule_local)

    @classmethod
    def from_strings(
        cls,
        reactions: Iterable[str],
        *,
        default_rule: str = "r",
    ) -> HyperGraph:
        """
        Construct a HyperGraph from a list of reaction strings.
        """
        hg = cls()
        for line in reactions:
            hg.add_reaction_from_string(line, rule=default_rule)
        return hg

    def remove_reaction(self, edge_id: str) -> None:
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
        Remove a species from the hypergraph, optionally pruning orphan species.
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

    def copy(self) -> HyperGraph:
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

        if integer_ids:
            species_map: Dict[str, int] = {}
            node_counter = 1

            # species nodes
            for s in species_iter:
                nid = node_counter
                node_counter += 1
                species_map[s] = nid
                attrs: Dict[str, Any] = {
                    "bipartite": species_val,
                    "label": s,
                    "kind": "species",
                }
                if include_species_attr:
                    attrs["species"] = s
                G.add_node(nid, **attrs)

            # reaction nodes
            for eid, e in sorted(self.edges.items()):
                rnode = node_counter
                node_counter += 1
                rule = e.rule
                attrs = {
                    "bipartite": reaction_val,
                    "label": rule,
                    "rule": rule,
                    "kind": "reaction",
                }
                if include_edge_id_attr:
                    attrs["edge_id"] = eid
                G.add_node(rnode, **attrs)

                # reactants: species -> reaction
                for s, c in e.reactants.items():
                    if s not in species_map:
                        nid = node_counter
                        node_counter += 1
                        species_map[s] = nid
                        s_attrs: Dict[str, Any] = {
                            "bipartite": species_val,
                            "label": s,
                            "kind": "species",
                        }
                        if include_species_attr:
                            s_attrs["species"] = s
                        G.add_node(nid, **s_attrs)
                    edge_attrs: Dict[str, Any] = {}
                    if include_stoich:
                        edge_attrs["stoich"] = int(c)
                    if include_role:
                        edge_attrs["role"] = "reactant"
                    G.add_edge(species_map[s], rnode, **edge_attrs)

                # products: reaction -> species
                for s, c in e.products.items():
                    if s not in species_map:
                        nid = node_counter
                        node_counter += 1
                        species_map[s] = nid
                        s_attrs = {
                            "bipartite": species_val,
                            "label": s,
                            "kind": "species",
                        }
                        if include_species_attr:
                            s_attrs["species"] = s
                        G.add_node(nid, **s_attrs)
                    edge_attrs = {}
                    if include_stoich:
                        edge_attrs["stoich"] = int(c)
                    if include_role:
                        edge_attrs["role"] = "product"
                    G.add_edge(rnode, species_map[s], **edge_attrs)

        else:
            # string-based IDs
            for s in species_iter:
                attrs = {
                    "bipartite": species_val,
                    "label": s,
                    "kind": "species",
                }
                if include_species_attr:
                    attrs["species"] = s
                G.add_node(f"{species_prefix}{s}", **attrs)

            for eid, e in self.edges.items():
                rnode = f"{reaction_prefix}{eid}"
                rule = e.rule
                attrs = {
                    "bipartite": reaction_val,
                    "label": rule,
                    "rule": rule,
                    "kind": "reaction",
                }
                if include_edge_id_attr:
                    attrs["edge_id"] = eid
                G.add_node(rnode, **attrs)

                # reactants: species -> reaction
                for s, c in e.reactants.items():
                    edge_attrs: Dict[str, Any] = {}
                    if include_stoich:
                        edge_attrs["stoich"] = int(c)
                    if include_role:
                        edge_attrs["role"] = "reactant"
                    G.add_edge(f"{species_prefix}{s}", rnode, **edge_attrs)

                # products: reaction -> species
                for s, c in e.products.items():
                    edge_attrs = {}
                    if include_stoich:
                        edge_attrs["stoich"] = int(c)
                    if include_role:
                        edge_attrs["role"] = "product"
                    G.add_edge(rnode, f"{species_prefix}{s}", **edge_attrs)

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
    def _formatt_side(side: Dict[str, int]) -> str:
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
        header = f"{'Species'.ljust(longest)}   In-edges        Out-edges"
        print(header)
        print("-" * len(header))
        for s, ins, outs in rows:
            ins_str = ", ".join(ins) if ins else "—"
            outs_str = ", ".join(outs) if outs else "—"
            if show_counts:
                ic = len(ins)
                oc = len(outs)
                print(
                    f"{s.ljust(longest)}   "
                    f"[{ic:2d}] {ins_str:<30}   "
                    f"[{oc:2d}] {outs_str}"
                )
            else:
                print(f"{s.ljust(longest)}   {ins_str:<30}   {outs_str}")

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

    def print_nx(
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
        G = self.to_networkx_bipartite(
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
        lines = ["HyperGraph:"]
        for e in self.edge_list():
            lines.append("  " + repr(e))
        lines.append("Species: " + ", ".join(sorted(self.species)))
        return "\n".join(lines)


# -------------------------------------------------------------------------
# Helpers to build NetworkX graphs from CRN
# -------------------------------------------------------------------------
def _species_graph(hg: CRN) -> nx.DiGraph:
    """
    Species-collapsed graph with 'label'/'kind' attributes.
    """
    Gs = hg.to_species_reaction_graph()
    for n in list(Gs.nodes()):
        Gs.nodes[n]["label"] = str(n)
        Gs.nodes[n]["kind"] = Gs.nodes[n].get("kind", "species")
    return Gs


def _bip_graph(
    hg: CRN,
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