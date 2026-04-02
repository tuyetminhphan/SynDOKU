from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
from collections import Counter, defaultdict

from .partial_order import MassPoset

import networkx as nx


class MassEdgeType(str, Enum):
    EQ = "eq"
    SCALE = "scale"
    LT = "lt"


@dataclass(frozen=True)
class MassRelationEdge:
    src: str
    dst: str
    kind: MassEdgeType
    ratio: Optional[Fraction] = None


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
    """

    def __init__(self, letters: Iterable[str]) -> None:
        self.letters: Set[str] = set(str(x) for x in letters)
        self.edges: List[MassRelationEdge] = []
        self.swap_constraints: List[Tuple[str, str, str, str]] = []

    @staticmethod
    def _collapse_terms(terms: Iterable[Any]) -> Dict[str, int]:
        d: Dict[str, int] = Counter()
        for t in terms:
            d[str(t.letter)] += int(t.coeff)
        return dict(d)

    @staticmethod
    def _fallback_transitive_reduction(G: nx.DiGraph) -> Set[Tuple[str, str]]:
        edges = set(G.edges())
        keep: Set[Tuple[str, str]] = set()

        succ = {u: list(G.successors(u)) for u in G.nodes()}
        for u, v in edges:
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

    @staticmethod
    def _descendants_map(G: nx.DiGraph) -> Dict[str, Set[str]]:
        return {u: set(nx.descendants(G, u)) for u in G.nodes()}

    @classmethod
    def _augment_lt_from_swap_constraints(
        cls,
        reps: Iterable[str],
        lt_edges: Set[Tuple[str, str]],
        swap_constraints: Sequence[Tuple[str, str, str, str]],
    ) -> Set[Tuple[str, str]]:
        """
        Infer additional LT edges from 2+2 swap constraints.

        For A + B == C + D, infer:
          - if A > C then B < D
          - if A > D then B < C
          - if B > C then A < D
          - if B > D then A < C
        """
        G = nx.DiGraph()
        for r in sorted(set(reps)):
            G.add_node(r)
        for u, v in lt_edges:
            if u != v:
                G.add_edge(u, v)

        changed = True
        while changed:
            changed = False
            desc = cls._descendants_map(G)

            for A, B, C, D in swap_constraints:
                rules = [
                    ((C, A), (B, D)),  # A > C => B < D
                    ((D, A), (B, C)),  # A > D => B < C
                    ((C, B), (A, D)),  # B > C => A < D
                    ((D, B), (A, C)),  # B > D => A < C
                ]

                for (lt_u, lt_v), (inf_u, inf_v) in rules:
                    known = lt_v in desc.get(lt_u, set())
                    if not known:
                        continue
                    if inf_u == inf_v:
                        continue
                    if not G.has_edge(inf_u, inf_v):
                        G.add_edge(inf_u, inf_v)
                        changed = True

        return set(G.edges())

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
            lhs = g._collapse_terms(rx.lhs)
            rhs = g._collapse_terms(rx.rhs)

            if len(lhs) == 2 and len(rhs) == 2:
                lhs_items = list(lhs.items())
                rhs_items = list(rhs.items())
                if all(int(c) == 1 for _, c in lhs_items) and all(
                    int(c) == 1 for _, c in rhs_items
                ):
                    A, _ = lhs_items[0]
                    B, _ = lhs_items[1]
                    C, _ = rhs_items[0]
                    D, _ = rhs_items[1]
                    g.swap_constraints.append((A, B, C, D))

            if len(lhs) == 1 and len(rhs) == 1:
                (aL, cL) = next(iter(lhs.items()))
                (aR, cR) = next(iter(rhs.items()))
                cL = int(cL)
                cR = int(cR)

                if cL == cR:
                    g.add_edge(MassRelationEdge(aL, aR, MassEdgeType.EQ))
                    g.add_edge(MassRelationEdge(aR, aL, MassEdgeType.EQ))
                else:
                    ratio = Fraction(cL, cR)
                    g.add_edge(MassRelationEdge(aL, aR, MassEdgeType.SCALE, ratio=ratio))
                    g.add_edge(
                        MassRelationEdge(
                            aR,
                            aL,
                            MassEdgeType.SCALE,
                            ratio=Fraction(cR, cL),
                        )
                    )

                    if ratio > 1:
                        g.add_edge(MassRelationEdge(aL, aR, MassEdgeType.LT))
                    elif ratio < 1:
                        g.add_edge(MassRelationEdge(aR, aL, MassEdgeType.LT))

            if len(rhs) == 1:
                (Y, cY) = next(iter(rhs.items()))
                if int(cY) == 1:
                    for X, cX in lhs.items():
                        if X == Y:
                            continue
                        if len(lhs) > 1 or int(cX) > 1:
                            g.add_edge(MassRelationEdge(X, Y, MassEdgeType.LT))

            if len(lhs) == 1:
                (X, cX) = next(iter(lhs.items()))
                if int(cX) == 1:
                    for Y, cY in rhs.items():
                        if Y == X:
                            continue
                        if len(rhs) > 1 or int(cY) > 1:
                            g.add_edge(MassRelationEdge(Y, X, MassEdgeType.LT))

        return g

    def to_hasse(
        self,
        *,
        return_graph: bool = False,
        use_fallback_transitive_reduction: bool = False,
    ) -> Union[MassPoset, Tuple[MassPoset, nx.DiGraph]]:
        """
        Collapse EQ classes and compute a minimal LT edge set.

        Parameters
        ----------
        return_graph:
            If ``True``, also return the reduced LT graph.
        use_fallback_transitive_reduction:
            If ``True``, use the internal fallback transitive reduction when
            NetworkX transitive reduction is unavailable or fails.

        Returns
        -------
        MassPoset or Tuple[MassPoset, nx.DiGraph]
            The collapsed poset, and optionally its reduced LT graph.
        """
        uf = _UnionFind(self.letters)

        for e in self.edges:
            if e.kind == MassEdgeType.EQ:
                uf.union(e.src, e.dst)
            elif e.kind == MassEdgeType.SCALE and e.ratio is not None and e.ratio == 1:
                uf.union(e.src, e.dst)

        buckets: Dict[str, Set[str]] = defaultdict(set)
        for v in sorted(self.letters):
            buckets[uf.find(v)].add(v)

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
                ratio = e.ratio
                scale_edges.append((u, v, ratio))

                if ratio > 1:
                    lt_edges.add((u, v))
                elif ratio < 1:
                    lt_edges.add((v, u))

        swap_set: Set[Tuple[str, str, str, str]] = set()
        for A, B, C, D in self.swap_constraints:
            a = rep_of.get(A, A)
            b = rep_of.get(B, B)
            c = rep_of.get(C, C)
            d = rep_of.get(D, D)
            swap_set.add((a, b, c, d))
        swap_constraints = sorted(swap_set)

        rep_nodes = sorted(set(rep_of.values()))
        lt_edges = self._augment_lt_from_swap_constraints(
            rep_nodes,
            lt_edges,
            swap_constraints,
        )

        G = nx.DiGraph()
        for rep in rep_nodes:
            G.add_node(rep)
        for u, v in lt_edges:
            if u != v:
                G.add_edge(u, v)

        if nx.is_directed_acyclic_graph(G):
            try:
                TR = nx.algorithms.dag.transitive_reduction(G)  # type: ignore[attr-defined]
                minimal_lt = set(TR.edges())
                out_graph = TR.copy()
            except Exception:
                if use_fallback_transitive_reduction:
                    minimal_lt = self._fallback_transitive_reduction(G)
                    out_graph = nx.DiGraph()
                    out_graph.add_nodes_from(G.nodes())
                    out_graph.add_edges_from(sorted(minimal_lt))
                else:
                    minimal_lt = set(G.edges())
                    out_graph = G.copy()
        else:
            minimal_lt = set(G.edges())
            out_graph = G.copy()

        poset = MassPoset(
            eq_classes=eq_classes,
            rep_of=rep_of,
            lt_edges=minimal_lt,
            scale_edges=scale_edges,
            swap_constraints=swap_constraints,
        )

        if return_graph:
            return poset, out_graph
        return poset