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
from .hypergraph import CRNHyperGraph


def _node_match(keys: Iterable[str]):
    keys = tuple(keys)

    def match(a1: Dict[str, Any], a2: Dict[str, Any]) -> bool:
        for k in keys:
            if a1.get(k) != a2.get(k):
                return False
        return True

    return match


def _should_stop(
    start: float,
    timeout_sec: Optional[float],
    *,
    count: Optional[int] = None,
    max_count: Optional[int] = None,
) -> bool:

    if timeout_sec is not None and (time.time() - start) > timeout_sec:
        return True
    if max_count is not None and count is not None and count >= max_count:
        return True
    return False


class _CRNBase:
    """
    Base class providing graph construction from a CRN-like object.
    """

    def __init__(
        self,
        hg: CRNHyperGraph,
        *,
        include_rule: bool = False,
        integer_ids: bool = True,
        include_stoich: bool = True,
    ) -> None:
        self.hg = hg
        self.include_rule = bool(include_rule)
        self.integer_ids = bool(integer_ids)
        self.include_stoich = bool(include_stoich)

        self._G: Optional[nx.DiGraph] = None
        self._graph_type: Optional[str] = None

    def _build_graph(self) -> None:
        if self._G is not None:
            return
        if self.include_rule:
            self._G = self.hg.to_bipartite(
                integer_ids=self.integer_ids,
                include_stoich=self.include_stoich,
            )
            self._graph_type = "bipartite"
        else:
            self._G = self.hg.to_species_graph()
            self._graph_type = "species"

    @property
    def G(self) -> nx.DiGraph:
        self._build_graph()
        assert self._G is not None
        return self._G

    @property
    def graph_type(self) -> str:
        self._build_graph()
        assert self._graph_type is not None
        return self._graph_type


class CRNAutomorphism(_CRNBase):

    def __init__(
        self,
        hg: CRNHyperGraph,
        *,
        include_rule: bool = False,
        node_attr_keys: Iterable[str] = ("kind", "label"),
        integer_ids: bool = True,
        include_stoich: bool = True,
    ) -> None:
        super().__init__(
            hg,
            include_rule=include_rule,
            integer_ids=integer_ids,
            include_stoich=include_stoich,
        )
        self.node_attr_keys = tuple(node_attr_keys)
        self._matcher = _node_match(self.node_attr_keys)

    def __repr__(self) -> str:
        return (
            f"CRNAutomorphism(include_rule={self.include_rule}, "
            f"node_attr_keys={self.node_attr_keys}, "
            f"graph_type={getattr(self, '_graph_type', None)})"
        )

    def _graph_matcher(self) -> DiGraphMatcher:
        G = self.G
        return DiGraphMatcher(G, G, node_match=self._matcher)

    def iter(
        self,
        *,
        max_count: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ):
        """Lazy generator of automorphism mappings."""
        GM = self._graph_matcher()
        start = time.time()
        yielded = 0

        for m in GM.isomorphisms_iter():
            yield dict(m)
            yielded += 1
            if _should_stop(start, timeout_sec, count=yielded, max_count=max_count):
                break

    def has_nontrivial_automorphism(
        self,
        *,
        timeout_sec: Optional[float] = 5.0,
    ) -> bool:
        """
        Quickly test if there exists a non-identity automorphism.

        Returns True as soon as a mapping != identity is found (or
        False if timeout is reached without such a mapping).
        """
        GM = self._graph_matcher()
        start = time.time()

        for m in GM.isomorphisms_iter():
            if _should_stop(start, timeout_sec):
                return False

            if any(node != mapped for node, mapped in m.items()):
                return True

        return False

    def summary(
        self,
        *,
        max_count: int = 100,
        timeout_sec: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Count and sample automorphisms (VF2).
        """
        GM = self._graph_matcher()
        start = time.time()
        count = 0
        samples: List[Dict[Any, Any]] = []
        stopped = False

        try:
            for m in GM.isomorphisms_iter():
                count += 1
                if len(samples) < max_count:
                    samples.append(dict(m))

                elapsed = time.time() - start
                if _should_stop(start, timeout_sec, count=count, max_count=max_count):
                    stopped = True
                    break

        except Exception:
            stopped = True

        elapsed = time.time() - start
        return {
            "graph_type": self.graph_type,
            "node_attr_keys": self.node_attr_keys,
            "automorphism_count": count,
            "sample_mappings": samples,
            "elapsed_seconds": elapsed,
            "stopped_early": stopped,
        }

    def orbits(
        self,
        *,
        max_count: int = 1000,
        timeout_sec: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Approximate node orbits from sampled automorphisms.
        """
        GM = self._graph_matcher()
        G = self.G
        nodes = list(G.nodes())

        # Union–find structure
        parent: Dict[Any, Any] = {n: n for n in nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx == ry:
                return
            parent[ry] = rx

        start = time.time()
        used = 0
        stopped = False

        try:
            for m in GM.isomorphisms_iter():
                used += 1
                for src, dst in m.items():
                    union(src, dst)

                if _should_stop(start, timeout_sec, count=used, max_count=max_count):
                    stopped = True
                    break

        except Exception:
            stopped = True

        buckets: Dict[Any, Set[Any]] = {}
        for n in nodes:
            r = find(n)
            buckets.setdefault(r, set()).add(n)

        orbits = list(buckets.values())
        elapsed = time.time() - start

        return {
            "graph_type": self.graph_type,
            "node_attr_keys": self.node_attr_keys,
            "orbits": orbits,
            "mapping_count_used": used,
            "elapsed_seconds": elapsed,
            "stopped_early": stopped,
        }


# -------------------------------------------------------------------------
# Canon: Nauty-style canonicalization
# -------------------------------------------------------------------------
class CRNCanonicaliser(_CRNBase):
    """
    Nauty-style canonicalization + exact automorphisms.
    """

    def __init__(
        self,
        hg: CRNHyperGraph,
        *,
        include_rule: bool = False,
        node_attr_keys: Iterable[str] = ("kind", "label"),
        edge_attr_keys: Iterable[str] = ("role", "stoich"),
        integer_ids: bool = True,
        include_stoich: bool = True,
    ) -> None:
        super().__init__(
            hg,
            include_rule=include_rule,
            integer_ids=integer_ids,
            include_stoich=include_stoich,
        )
        self.node_attr_keys: Tuple[str, ...] = tuple(node_attr_keys)
        self.edge_attr_keys: Tuple[str, ...] = tuple(edge_attr_keys)

    def __repr__(self) -> str:
        return (
            f"Canon(include_rule={self.include_rule}, "
            f"node_attr_keys={self.node_attr_keys}, "
            f"edge_attr_keys={self.edge_attr_keys}, "
            f"graph_type={getattr(self, '_graph_type', None)})"
        )

    @staticmethod
    def _freeze(x: Any) -> Any:
        if isinstance(x, list):
            return tuple(Canon._freeze(v) for v in x)
        if isinstance(x, dict):
            return frozenset((k, Canon._freeze(v)) for k, v in sorted(x.items()))
        return x

    def _init_part(self, G: nx.Graph) -> List[List[Any]]:
        if not self.node_attr_keys:
            return [sorted(G.nodes())]
        buckets: Dict[Tuple[Any, ...], List[Any]] = {}
        for v in G.nodes():
            key = tuple(
                self._freeze(G.nodes[v].get(a, None)) for a in self.node_attr_keys
            )
            buckets.setdefault(key, []).append(v)
        return [
            sorted(nodes) for _, nodes in sorted(buckets.items(), key=lambda kv: kv[0])
        ]

    def _sig(
        self,
        G: nx.DiGraph,
        v: Any,
        part: List[List[Any]],
    ) -> Tuple[Any, ...]:
        node_attrs = tuple(
            self._freeze(G.nodes[v].get(a, None)) for a in self.node_attr_keys
        )

        if G.is_directed():
            degree = (G.in_degree(v), G.out_degree(v))
            nbrs = set(G.predecessors(v)) | set(G.successors(v))
        else:
            d = G.degree[v]
            degree = (d, d)
            nbrs = set(G.neighbors(v))

        counts: List[int] = []
        for cell in part:
            counts.append(sum(1 for n in nbrs if n in cell))
        counts_t = tuple(counts)

        edge_mult: List[Tuple[Any, ...]] = []
        for nbr in G.successors(v) if G.is_directed() else G.neighbors(v):
            attrs = G[v][nbr]
            vals: List[Any] = []
            for a in self.edge_attr_keys:
                val = attrs.get(a, None)
                if a == "order" and isinstance(val, tuple):
                    val = tuple(sorted(round(float(x), 3) for x in val))
                vals.append(self._freeze(val))
            edge_mult.append(tuple(vals))
        edge_mult_t = tuple(sorted(edge_mult))

        return (node_attrs, degree, counts_t, edge_mult_t)

    def _refine(self, G: nx.DiGraph, part: List[List[Any]]) -> List[List[Any]]:
        changed = True
        cache: Dict[Any, Tuple[Any, ...]] = {}
        while changed:
            changed = False
            new_part: List[List[Any]] = []
            for cell in part:
                if len(cell) <= 1:
                    new_part.append(cell)
                    continue
                sigs: Dict[Tuple[Any, ...], List[Any]] = {}
                for v in cell:
                    if v not in cache:
                        cache[v] = self._sig(G, v, part)
                    s = cache[v]
                    sigs.setdefault(s, []).append(v)
                if len(sigs) > 1:
                    changed = True
                    for s in sorted(sigs.keys()):
                        new_part.append(sorted(sigs[s]))
                else:
                    new_part.append(cell)
            part = new_part
        return part

    def _label(self, G: nx.DiGraph, perm: List[Any]) -> str:
        node_seg = "|".join(
            ":".join(
                str(self._freeze(G.nodes[v].get(a, ""))) for a in self.node_attr_keys
            )
            for v in perm
        )
        n = len(perm)
        edge_bits: List[str] = []
        for i in range(n):
            vi = perm[i]
            for j in range(n):
                if i == j:
                    continue
                vj = perm[j]
                if G.has_edge(vi, vj):
                    attrs = G[vi][vj]
                    frozen = tuple(
                        self._freeze(attrs.get(a, "")) for a in self.edge_attr_keys
                    )
                    edge_bits.append("1:" + ":".join(str(x) for x in frozen))
                else:
                    edge_bits.append("0:" + ":".join("" for _ in self.edge_attr_keys))
        edge_seg = "|".join(edge_bits)
        return node_seg + "||" + edge_seg

    def _partial_label(self, G: nx.DiGraph, prefix: List[Any]) -> str:
        node_seg = "|".join(
            ":".join(
                str(self._freeze(G.nodes[v].get(a, ""))) for a in self.node_attr_keys
            )
            for v in prefix
        )
        return node_seg + "{" * 1000

    def _search(
        self,
        G: nx.DiGraph,
        part: List[List[Any]],
        prefix: List[Any],
        best: Dict[str, Optional[str]],
        perms: List[List[Any]],
        *,
        depth: int,
        max_depth: Optional[int],
        start: float,
        timeout_sec: Optional[float],
    ) -> bool:
        if timeout_sec is not None and (time.time() - start) > timeout_sec:
            return True
        if max_depth is not None and depth > max_depth:
            return True

        part = self._refine(G, part)

        if all(len(c) == 1 for c in part):
            perm = prefix + [v for c in part for v in c]
            lab = self._label(G, perm)
            if best["label"] is None or lab < best["label"]:
                best["label"], best["perm"] = lab, perm
                perms.clear()
                perms.append(perm)
            elif lab == best["label"]:
                perms.append(perm)
            return False

        idx = next(i for i, c in enumerate(part) if len(c) > 1)
        cell = part[idx]
        cell_sorted = sorted(cell)

        for v in cell_sorted:
            rest = [w for w in cell if w != v]
            new_part = (
                part[:idx] + [[v]] + ([sorted(rest)] if rest else []) + part[idx + 1 :]
            )
            pref = prefix + [v]
            p_lab = self._partial_label(G, pref)
            if best["label"] is not None and p_lab > best["label"]:
                continue
            if self._search(
                G,
                new_part,
                pref,
                best,
                perms,
                depth=depth + 1,
                max_depth=max_depth,
                start=start,
                timeout_sec=timeout_sec,
            ):
                return True
        return False

    @staticmethod
    def _orbits_from_perms(perms: List[List[Any]]) -> List[Set[Any]]:
        if not perms:
            return []
        orbit_map: Dict[Any, int] = {}
        orbits: List[Set[Any]] = []

        def merge(i: int, j: int):
            if i == j:
                return
            o1 = orbits[i]
            o2 = orbits[j]
            if len(o1) < len(o2):
                i, j = j, i
                o1, o2 = o2, o1
            o1.update(o2)
            orbits[j] = set()
            for v in o2:
                orbit_map[v] = i

        first = perms[0]
        for idx, v in enumerate(first):
            orbit_map[v] = idx
            orbits.append({v})

        for p in perms[1:]:
            for idx, v in enumerate(p):
                merge(idx, orbit_map[v])

        return [o for o in orbits if o]

    @staticmethod
    def _maps_from_perms(
        ref: List[Any], perms: List[List[Any]]
    ) -> List[Dict[Any, Any]]:
        maps: List[Dict[Any, Any]] = []
        n = len(ref)
        for p in perms:
            if len(p) != n:
                continue
            m = {ref[i]: p[i] for i in range(n)}
            maps.append(m)
        return maps

    def _canon(
        self,
        *,
        max_depth: Optional[int],
        timeout_sec: Optional[float],
    ) -> Tuple[
        nx.DiGraph,
        List[Any],
        List[List[Any]],
        List[Set[Any]],
        List[Dict[Any, Any]],
        bool,
    ]:
        G = self.G
        best: Dict[str, Optional[str]] = {"label": None, "perm": None}
        perms: List[List[Any]] = []

        part = self._init_part(G)
        start = time.time()
        early = self._search(
            G,
            part,
            [],
            best,
            perms,
            depth=0,
            max_depth=max_depth,
            start=start,
            timeout_sec=timeout_sec,
        )

        perm = best["perm"]
        if perm is None:
            raise RuntimeError(
                f"Canonical form not found; early stop (max_depth={max_depth}, timeout_sec={timeout_sec})"
            )

        mapping = {v: i + 1 for i, v in enumerate(perm)}
        G_can = nx.relabel_nodes(G, mapping, copy=True)

        orbits = self._orbits_from_perms(perms)
        maps = self._maps_from_perms(perm, perms)
        return G_can, perm, perms, orbits, maps, early

    def graph(
        self,
        *,
        max_depth: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> nx.DiGraph:
        """Canonical relabeled graph."""
        G_can, _, _, _, _, _ = self._canon(max_depth=max_depth, timeout_sec=timeout_sec)
        return G_can

    def nontrivial(
        self,
        *,
        max_depth: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> bool:
        """True if more than one minimal-label permutation exists."""
        _, _, perms, _, _, _ = self._canon(max_depth=max_depth, timeout_sec=timeout_sec)
        return len(perms) > 1

    def summary(
        self,
        *,
        max_depth: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        G_can, perm, perms, orbits, maps, early = self._canon(
            max_depth=max_depth,
            timeout_sec=timeout_sec,
        )
        _ = G_can  # not used in summary for now
        return {
            "graph_type": self.graph_type,
            "node_attr_keys": self.node_attr_keys,
            "edge_attr_keys": self.edge_attr_keys,
            "automorphism_count": len(perms),
            "sample_permutations": perms,
            "mappings": maps,
            "orbits": orbits,
            "early_stop": early,
        }

    def orbits(
        self,
        *,
        max_depth: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> List[Set[Any]]:
        _, _, _, orbits, _, _ = self._canon(
            max_depth=max_depth,
            timeout_sec=timeout_sec,
        )
        return orbits


# -------------------------------------------------------------------------
# Functional convenience API (short names)
# -------------------------------------------------------------------------


def aut_info(
    hg: CRNHyperGraph,
    *,
    include_rule: bool = False,
    node_attr_keys: Iterable[str] = ("kind", "label"),
    integer_ids: bool = True,
    include_stoich: bool = True,
    max_count: Optional[int] = 5000,
    timeout_sec: Optional[float] = 10.0,
    include_orbits: bool = True,
) -> Dict[str, Any]:
    """
    Convenience wrapper around Aut.summary() (+ orbits).
    """
    a = Aut(
        hg,
        include_rule=include_rule,
        node_attr_keys=node_attr_keys,
        integer_ids=integer_ids,
        include_stoich=include_stoich,
    )
    if max_count is None:
        max_count = 10_000_000
    if timeout_sec is None:
        timeout_sec = 1e9

    info = a.summary(max_count=max_count, timeout_sec=timeout_sec)
    if include_orbits:
        orbit_info = a.orbits(max_count=max_count, timeout_sec=timeout_sec)
        info["orbits"] = orbit_info["orbits"]
        info["orbit_mapping_count"] = orbit_info["mapping_count_used"]
        info["orbit_stopped_early"] = orbit_info["stopped_early"]
    return info


def canon(
    hg: CRNHyperGraph,
    *,
    include_rule: bool = False,
    node_attr_keys: Iterable[str] = ("kind", "label"),
    edge_attr_keys: Iterable[str] = ("role", "stoich"),
    integer_ids: bool = True,
    include_stoich: bool = True,
    max_depth: Optional[int] = None,
    timeout_sec: Optional[float] = None,
) -> Canon:
    """
    Run canonicalization and return a Canon instance.
    """
    c = Canon(
        hg,
        include_rule=include_rule,
        node_attr_keys=node_attr_keys,
        edge_attr_keys=edge_attr_keys,
        integer_ids=integer_ids,
        include_stoich=include_stoich,
    )
    _ = c.summary(max_depth=max_depth, timeout_sec=timeout_sec)
    return c
