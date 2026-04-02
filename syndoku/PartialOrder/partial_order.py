from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple
from collections import defaultdict

import networkx as nx

from syndoku.Domain.mass_index import (
    MassIndex,
    build_mass_index,
    compute_candidate_masses,
    keep_between,
    keep_geq,
    keep_in_set,
    keep_leq,
    mass_min_max,
)


@dataclass(frozen=True)
class MassPoset:
    """
    Collapsed poset.

    - eq_classes: list of sets of letters
    - rep_of: letter -> representative
    - lt_edges: minimal LT edges among reps
    - scale_edges: (rep_u, rep_v, ratio) for m(v)=ratio*m(u)
    - swap_constraints: list of (A,B,C,D) reps for A+B == C+D
    """

    eq_classes: List[Set[str]]
    rep_of: Dict[str, str]
    lt_edges: Set[Tuple[str, str]]
    scale_edges: List[Tuple[str, str, Fraction]]
    swap_constraints: List[Tuple[str, str, str, str]]

    @staticmethod
    def _topological_levels(G: nx.DiGraph) -> Dict[str, int]:
        if not G.nodes:
            return {}

        if nx.is_directed_acyclic_graph(G):
            order = list(nx.topological_sort(G))
            level: Dict[str, int] = {u: 0 for u in order}
            for u in order:
                for v in G.successors(u):
                    level[v] = max(level[v], level[u] + 1)
            return level

        cG = nx.condensation(G)
        c_order = list(nx.topological_sort(cG))
        c_level: Dict[int, int] = {c: 0 for c in c_order}
        for c in c_order:
            for d in cG.successors(c):
                c_level[d] = max(c_level[d], c_level[c] + 1)

        comp_of: Dict[str, int] = {}
        members = cG.graph["mapping"]
        for node, comp in members.items():
            comp_of[node] = comp

        return {node: c_level[comp_of[node]] for node in G.nodes()}

    def to_digraph(self) -> nx.DiGraph:
        G = nx.DiGraph()
        reps = sorted(set(self.rep_of.values()))
        for r in reps:
            G.add_node(r)
        for u, v in sorted(self.lt_edges):
            G.add_edge(u, v, kind="lt")
        return G

    def to_hasse_digraph(self) -> nx.DiGraph:
        return self.to_digraph()

    def draw_hasse(
        self,
        *,
        ax: Any = None,
        with_labels: bool = True,
        show_eq_classes: bool = True,
        layout: str = "multipartite",
        node_size: int = 1800,
        font_size: int = 10,
    ) -> Any:
        import matplotlib.pyplot as plt

        G = self.to_hasse_digraph()

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 6))

        if layout == "multipartite":
            level_map = self._topological_levels(G)
            H = G.copy()
            for node, level in level_map.items():
                H.nodes[node]["subset"] = level
            pos = nx.multipartite_layout(H, subset_key="subset")
        elif layout == "shell":
            pos = nx.shell_layout(G)
        else:
            pos = nx.spring_layout(G, seed=42)

        if show_eq_classes:
            rep_to_members: Dict[str, List[str]] = defaultdict(list)
            for letter, rep in self.rep_of.items():
                rep_to_members[rep].append(letter)
            labels = {
                rep: f"{rep}\n{{{', '.join(sorted(rep_to_members[rep]))}}}"
                for rep in G.nodes()
            }
        else:
            labels = {rep: rep for rep in G.nodes()}

        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_size)
        nx.draw_networkx_edges(G, pos, ax=ax, arrows=True)
        if with_labels:
            nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=font_size)

        ax.set_axis_off()
        return ax


class PartialOrderPruner:
    """
    Prune domains using MassPoset constraints.
    """

    def __init__(self, poset: MassPoset, *, mass_decimals: int = 2) -> None:
        self.poset = poset
        self.mass_scale = int(10 ** int(mass_decimals))

        rep_to_members: Dict[str, Set[str]] = defaultdict(set)
        for L, rep in poset.rep_of.items():
            rep_to_members[rep].add(L)
        self.rep_to_members = dict(rep_to_members)

        G = poset.to_digraph()
        self._lt_desc: Dict[str, Set[str]] = {
            u: set(nx.descendants(G, u)) for u in G.nodes()
        }

    @staticmethod
    def _strict_ub(max_mass: Optional[int]) -> Optional[int]:
        if max_mass is None:
            return None
        return int(max_mass) - 1

    @staticmethod
    def _strict_lb(min_mass: Optional[int]) -> Optional[int]:
        if min_mass is None:
            return None
        return int(min_mass) + 1

    @staticmethod
    def _ceil_div(a: int, b: int) -> int:
        return (a + b - 1) // b

    def _rep(self, L: str) -> str:
        return self.poset.rep_of.get(L, L)

    def _known_lt_rep(self, u_rep: str, v_rep: str) -> bool:
        return v_rep in self._lt_desc.get(u_rep, set())

    def _known_gt(
        self,
        U: str,
        V: str,
        mass_index: Dict[str, MassIndex],
    ) -> bool:
        u_rep = self._rep(U)
        v_rep = self._rep(V)

        if self._known_lt_rep(v_rep, u_rep):
            return True

        u_min, u_max = mass_min_max(mass_index[U].masses)
        v_min, v_max = mass_min_max(mass_index[V].masses)
        if u_min is None or v_max is None:
            return False
        return int(u_min) > int(v_max)

    def _enforce_lt(
        self,
        U: str,
        V: str,
        working: Dict[str, List[str]],
        assigned: Dict[str, str],
        mass_index: Dict[str, MassIndex],
    ) -> bool:
        if U not in working or V not in working:
            return False
        if U in assigned or V in assigned:
            return False

        u_entry = mass_index[U]
        v_entry = mass_index[V]
        u_min, u_max = mass_min_max(u_entry.masses)
        v_min, v_max = mass_min_max(v_entry.masses)
        if u_min is None or v_min is None:
            return False

        changed = False
        ub_u = self._strict_ub(v_max)
        lb_v = self._strict_lb(u_min)

        if ub_u is not None:
            kept_U = keep_leq(u_entry, ub_u)
            if len(kept_U) < len(working[U]):
                working[U] = kept_U
                changed = True

        if lb_v is not None:
            kept_V = keep_geq(v_entry, lb_v)
            if len(kept_V) < len(working[V]):
                working[V] = kept_V
                changed = True

        return changed

    def iterative_prune(
        self,
        problem: Any,
        domains: Dict[str, List[str]],
        assigned: Optional[Mapping[str, str]] = None,
        max_iters: int = 5,
    ) -> Dict[str, List[str]]:
        working = {k: list(v) for k, v in domains.items()}
        assigned = dict(assigned or {})
        for L, v in assigned.items():
            working[L] = [v]

        candidate_mass = compute_candidate_masses(
            problem.fpool, mass_scale=self.mass_scale
        )

        changed = True
        it = 0
        while changed and it < max_iters:
            it += 1
            changed = False
            mass_index = build_mass_index(working, candidate_mass)

            for cls in self.poset.eq_classes:
                letters = [L for L in cls if L in working and L not in assigned]
                if len(letters) <= 1:
                    continue

                known_sets: List[Set[int]] = []
                ok = True
                for L in letters:
                    entry = mass_index[L]
                    if not entry.masses:
                        ok = False
                        break
                    known_sets.append(set(int(m) for m in entry.masses))
                if not ok:
                    continue

                common = set.intersection(*known_sets) if known_sets else set()
                if not common:
                    for L in letters:
                        working[L] = []
                    changed = True
                    continue

                for L in letters:
                    before = len(working[L])
                    kept = keep_in_set(mass_index[L], common)
                    if len(kept) < before:
                        working[L] = kept
                        changed = True

            for u_rep, v_rep, ratio in self.poset.scale_edges:
                p = int(ratio.numerator)
                q = int(ratio.denominator)
                if p <= 0 or q <= 0:
                    continue

                U_members = sorted(self.rep_to_members.get(u_rep, {u_rep}))
                V_members = sorted(self.rep_to_members.get(v_rep, {v_rep}))

                for U in U_members:
                    for V in V_members:
                        if U not in working or V not in working:
                            continue
                        if U in assigned or V in assigned:
                            continue

                        u_entry = mass_index[U]
                        v_entry = mass_index[V]
                        u_min, u_max = mass_min_max(u_entry.masses)
                        v_min, v_max = mass_min_max(v_entry.masses)
                        if u_min is None or v_min is None:
                            continue

                        v_lo = self._ceil_div(p * int(u_min), q)
                        v_hi = (p * int(u_max)) // q
                        kept_V = keep_between(v_entry, v_lo, v_hi)
                        if len(kept_V) < len(working[V]):
                            working[V] = kept_V
                            changed = True

                        u_lo = self._ceil_div(q * int(v_min), p)
                        u_hi = (q * int(v_max)) // p
                        kept_U = keep_between(u_entry, u_lo, u_hi)
                        if len(kept_U) < len(working[U]):
                            working[U] = kept_U
                            changed = True

            for u_rep, v_rep in self.poset.lt_edges:
                U_members = sorted(self.rep_to_members.get(u_rep, {u_rep}))
                V_members = sorted(self.rep_to_members.get(v_rep, {v_rep}))

                for U in U_members:
                    for V in V_members:
                        if self._enforce_lt(U, V, working, assigned, mass_index):
                            changed = True

            for a_rep, b_rep, c_rep, d_rep in self.poset.swap_constraints:
                A_members = sorted(self.rep_to_members.get(a_rep, {a_rep}))
                B_members = sorted(self.rep_to_members.get(b_rep, {b_rep}))
                C_members = sorted(self.rep_to_members.get(c_rep, {c_rep}))
                D_members = sorted(self.rep_to_members.get(d_rep, {d_rep}))

                for A in A_members:
                    for B in B_members:
                        for C in C_members:
                            for D in D_members:
                                if (
                                    A not in working
                                    or B not in working
                                    or C not in working
                                    or D not in working
                                ):
                                    continue

                                if self._known_gt(A, C, mass_index):
                                    if self._enforce_lt(B, D, working, assigned, mass_index):
                                        changed = True

                                if self._known_gt(A, D, mass_index):
                                    if self._enforce_lt(B, C, working, assigned, mass_index):
                                        changed = True

                                if self._known_gt(B, C, mass_index):
                                    if self._enforce_lt(A, D, working, assigned, mass_index):
                                        changed = True

                                if self._known_gt(B, D, mass_index):
                                    if self._enforce_lt(A, C, working, assigned, mass_index):
                                        changed = True

            for L, v in assigned.items():
                working[L] = [v]

        return working