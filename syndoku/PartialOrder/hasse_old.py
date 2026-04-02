from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from collections import Counter, defaultdict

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


class MassEdgeType(str, Enum):
    EQ = "eq"  # m(a) == m(b)
    SCALE = "scale"  # m(dst) == ratio * m(src)
    LT = "lt"  # m(src) < m(dst)


@dataclass(frozen=True)
class MassRelationEdge:
    src: str
    dst: str
    kind: MassEdgeType
    ratio: Optional[Fraction] = None  # only for SCALE


def _collapse_terms(terms: Iterable[Any]) -> Dict[str, int]:
    d: Dict[str, int] = Counter()
    for t in terms:
        d[str(t.letter)] += int(t.coeff)
    return dict(d)


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent: Dict[str, str] = {x: x for x in items}
        self.rank: Dict[str, int] = {x: 0 for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


class MassRelationGraph:
    """
    Build mass relations (eq / scale / lt) from reactions.

    - EQ: a*A -> a*B  (same coeff)
    - SCALE: a*A -> b*B (single-to-single, coeff differs), ratio = a/b for m(B)=ratio*m(A)
            also n*X -> Y is ratio=n
    - LT: safe strict inequalities from "sum" structure when a single term has coeff 1:
          - If RHS is (Y,1): then Y > X for each X on LHS whenever LHS is not exactly (X,1) alone.
          - Symmetric for LHS single term (X,1).
      Additionally, SCALE with ratio>1 implies LT.
    """

    def __init__(self, letters: Iterable[str]) -> None:
        self.letters: Set[str] = set(str(x) for x in letters)
        self.edges: List[MassRelationEdge] = []

    def add_edge(self, e: MassRelationEdge) -> None:
        if e.src in self.letters and e.dst in self.letters:
            self.edges.append(e)

    @classmethod
    def from_reactions(cls, reactions: Sequence[Any]) -> "MassRelationGraph":
        letters: Set[str] = set()
        for rx in reactions:
            for t in (*rx.lhs, *rx.rhs):
                letters.add(str(t.letter))

        g = cls(letters)

        for rx in reactions:
            lhs = _collapse_terms(rx.lhs)
            rhs = _collapse_terms(rx.rhs)

            # single-to-single -> eq or scale
            if len(lhs) == 1 and len(rhs) == 1:
                (aL, cL) = next(iter(lhs.items()))
                (aR, cR) = next(iter(rhs.items()))
                cL = int(cL)
                cR = int(cR)

                if cL == cR:
                    g.add_edge(MassRelationEdge(aL, aR, MassEdgeType.EQ))
                    g.add_edge(MassRelationEdge(aR, aL, MassEdgeType.EQ))
                else:
                    # cL*m(aL) = cR*m(aR) => m(aR) = (cL/cR)*m(aL)
                    ratio = Fraction(cL, cR)
                    g.add_edge(
                        MassRelationEdge(aL, aR, MassEdgeType.SCALE, ratio=ratio)
                    )
                    g.add_edge(
                        MassRelationEdge(
                            aR, aL, MassEdgeType.SCALE, ratio=Fraction(cR, cL)
                        )
                    )

                    # safe strict inequality if ratio != 1 and masses positive
                    if ratio > 1:
                        g.add_edge(MassRelationEdge(aL, aR, MassEdgeType.LT))
                    elif ratio < 1:
                        g.add_edge(MassRelationEdge(aR, aL, MassEdgeType.LT))

            # safe LT inference from "single term coeff 1" vs "sum"
            # RHS single (Y,1)
            if len(rhs) == 1:
                (Y, cY) = next(iter(rhs.items()))
                if int(cY) == 1:
                    for X, cX in lhs.items():
                        if X == Y:
                            continue
                        # if LHS is not exactly (X,1) alone, then Y > X
                        if len(lhs) > 1 or int(cX) > 1:
                            g.add_edge(MassRelationEdge(X, Y, MassEdgeType.LT))

            # LHS single (X,1)
            if len(lhs) == 1:
                (X, cX) = next(iter(lhs.items()))
                if int(cX) == 1:
                    for Y, cY in rhs.items():
                        if Y == X:
                            continue
                        if len(rhs) > 1 or int(cY) > 1:
                            g.add_edge(MassRelationEdge(Y, X, MassEdgeType.LT))

        return g

    def to_hasse(self) -> "MassPoset":
        """
        Collapse EQ classes and compute a minimal LT edge set via transitive reduction.
        SCALE edges are retained (mapped to representatives) as additional constraints.
        """
        uf = _UnionFind(self.letters)

        # union eq edges
        for e in self.edges:
            if e.kind == MassEdgeType.EQ:
                uf.union(e.src, e.dst)

        # build classes
        buckets: Dict[str, Set[str]] = defaultdict(set)
        for v in sorted(self.letters):
            buckets[uf.find(v)].add(v)

        # representative = smallest label (stable)
        reps = {root: sorted(members)[0] for root, members in buckets.items()}
        rep_of: Dict[str, str] = {}
        for root, members in buckets.items():
            rep = reps[root]
            for v in members:
                rep_of[v] = rep

        eq_classes = [
            set(members)
            for _, members in sorted(buckets.items(), key=lambda kv: reps[kv[0]])
        ]

        # collect lt edges among reps
        lt_edges: Set[Tuple[str, str]] = set()
        scale_edges: List[Tuple[str, str, Fraction]] = []

        for e in self.edges:
            u = rep_of.get(e.src, e.src)
            v = rep_of.get(e.dst, e.dst)
            if u == v:
                continue

            if e.kind == MassEdgeType.LT:
                lt_edges.add((u, v))
            elif e.kind == MassEdgeType.SCALE and e.ratio is not None:
                scale_edges.append((u, v, e.ratio))

        # build DAG
        G = nx.DiGraph()
        for rep in sorted(set(rep_of.values())):
            G.add_node(rep)
        for u, v in lt_edges:
            if u != v:
                G.add_edge(u, v)

        # ensure DAG (if cycles exist, reduction is undefined; keep raw edges)
        minimal_lt: Set[Tuple[str, str]] = set()
        if nx.is_directed_acyclic_graph(G):
            try:
                TR = nx.algorithms.dag.transitive_reduction(G)  # type: ignore[attr-defined]
                minimal_lt = set(TR.edges())
            except Exception:
                # fallback: remove (u,v) if there exists an alternative path u->v
                minimal_lt = _fallback_transitive_reduction(G)
        else:
            minimal_lt = set(G.edges())

        return MassPoset(
            eq_classes=eq_classes,
            rep_of=rep_of,
            lt_edges=minimal_lt,
            scale_edges=scale_edges,
        )


def _fallback_transitive_reduction(G: nx.DiGraph) -> Set[Tuple[str, str]]:
    edges = set(G.edges())
    keep: Set[Tuple[str, str]] = set()

    # precompute reachability via DFS per source
    succ = {u: list(G.successors(u)) for u in G.nodes()}
    for u, v in edges:
        # temporarily "remove" (u,v) by checking if v reachable from u without using that edge
        seen = set()
        stack = [w for w in succ[u] if w != v]
        found = False
        while stack:
            x = stack.pop()
            if x == v:
                found = True
                break
            if x in seen:
                continue
            seen.add(x)
            stack.extend(succ.get(x, []))
        if not found:
            keep.add((u, v))
    return keep


@dataclass(frozen=True)
class MassPoset:
    """
    Collapsed poset (for drawing + pruning).

    - eq_classes: list of sets of letters
    - rep_of: letter -> representative label
    - lt_edges: minimal edges among reps (Hasse edges)
    - scale_edges: (rep_u, rep_v, ratio) for m(v)=ratio*m(u)
    """

    eq_classes: List[Set[str]]
    rep_of: Dict[str, str]
    lt_edges: Set[Tuple[str, str]]
    scale_edges: List[Tuple[str, str, Fraction]]

    def to_digraph(self) -> nx.DiGraph:
        G = nx.DiGraph()
        reps = sorted(set(self.rep_of.values()))
        for r in reps:
            G.add_node(r)
        for u, v in sorted(self.lt_edges):
            G.add_edge(u, v, kind="lt")
        return G


class PartialOrderPruner:
    """
    Prune domains using MassPoset constraints:
      - EQ classes: intersect feasible mass sets
      - SCALE edges: interval propagation via ratios
      - LT edges: interval pruning using min/max bounds (strict)

    Uses shared mass index utilities in syndoku/Opt/mass_index.py.
    """

    def __init__(self, poset: MassPoset, *, mass_decimals: int = 2) -> None:
        self.poset = poset
        self.mass_scale = int(10 ** int(mass_decimals))

        # rep -> members
        rep_to_members: Dict[str, Set[str]] = defaultdict(set)
        for L, rep in poset.rep_of.items():
            rep_to_members[rep].add(L)
        self.rep_to_members = dict(rep_to_members)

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

            # (1) EQ classes: intersect known mass sets
            for cls in self.poset.eq_classes:
                letters = [L for L in cls if L in working and L not in assigned]
                if len(letters) <= 1:
                    continue

                # compute intersection of known mass values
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
                    # no common known mass -> wipe-out those domains (signals contradiction upstream)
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

            # (2) SCALE edges: bound propagation
            for u_rep, v_rep, ratio in self.poset.scale_edges:
                # m(v) = ratio * m(u) where ratio = p/q
                p = int(ratio.numerator)
                q = int(ratio.denominator)
                if p <= 0 or q <= 0:
                    continue

                # apply to every member pair across the eq-classes of reps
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

                        # prune V using U bounds: v in [ceil(p*u_min/q), floor(p*u_max/q)]
                        v_lo = self._ceil_div(p * int(u_min), q)
                        v_hi = (p * int(u_max)) // q
                        kept_V = keep_between(v_entry, v_lo, v_hi)
                        if len(kept_V) < len(working[V]):
                            working[V] = kept_V
                            changed = True

                        # prune U using V bounds: u in [ceil(q*v_min/p), floor(q*v_max/p)]
                        u_lo = self._ceil_div(q * int(v_min), p)
                        u_hi = (q * int(v_max)) // p
                        kept_U = keep_between(u_entry, u_lo, u_hi)
                        if len(kept_U) < len(working[U]):
                            working[U] = kept_U
                            changed = True

            # (3) LT edges: strict interval pruning via min/max
            for u_rep, v_rep in self.poset.lt_edges:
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

                        # U < V  => U <= max(V)-eps,  V >= min(U)+eps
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

            # keep assigned singleton invariant
            for L, v in assigned.items():
                working[L] = [v]

        return working
