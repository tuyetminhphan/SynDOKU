from __future__ import annotations

import logging
import statistics as stats
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from collections import Counter, defaultdict

import networkx as nx

from .problem import Problem
from ..Chem.pattern import PatternDetector, IsomerPattern, OligomerPattern

logger = logging.getLogger("syndoku.network_analyzer")


# ---------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------


def _gini(values: Sequence[float]) -> float:
    """
    Compute the Gini coefficient for a non-negative sequence.

    :param values: Non-negative values (e.g., degrees, frequencies).
    :type values: Sequence[float]
    :return: Gini coefficient in [0, 1], where 0 is perfectly uniform.
    :rtype: float
    """
    vals = [float(v) for v in values if float(v) >= 0.0]
    if not vals:
        return 0.0
    vals.sort()
    n = len(vals)
    s = sum(vals)
    if s == 0.0:
        return 0.0
    cum = 0.0
    for i, v in enumerate(vals, start=1):
        cum += i * v
    return (2.0 * cum) / (n * s) - (n + 1.0) / n


def _fmt_set(s: Iterable[str], limit: int = 12) -> str:
    """
    Pretty-print a set-like iterable of strings with truncation.

    :param s: Iterable of strings.
    :type s: Iterable[str]
    :param limit: Maximum number of items to show before truncation.
    :type limit: int
    :return: Formatted string.
    :rtype: str
    """
    xs = sorted(set(s))
    if len(xs) <= limit:
        return "{" + ", ".join(xs) + "}"
    return "{" + ", ".join(xs[:limit]) + f", ... (+{len(xs)-limit})" + "}"


def _safe_mean(x: Sequence[float]) -> float:
    """
    Safe mean; returns 0.0 for empty input.

    :param x: Numeric sequence.
    :type x: Sequence[float]
    :return: Mean (or 0.0 if empty).
    :rtype: float
    """
    return float(stats.mean(x)) if x else 0.0


def _safe_stdev(x: Sequence[float]) -> float:
    """
    Safe population standard deviation; returns 0.0 for size < 2.

    :param x: Numeric sequence.
    :type x: Sequence[float]
    :return: Population standard deviation (or 0.0).
    :rtype: float
    """
    return float(stats.pstdev(x)) if len(x) >= 2 else 0.0


# ---------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------


class ReactionNetworkAnalyzer:
    """
    Analyze a SynDOKU reaction network (a :class:`~syndoku.Opt.problem.Problem`) and
    recommend which heuristics are likely to work best for that network.

    The analysis mirrors the same signals used in the letter selection strategies:

    - disjoint components
    - articulation points / cut vertices
    - inflow/outflow shortest-path focus
    - SCC / cycle breaker / pseudo inflow-outflow (netflow)
    - reaction-local completion potential
    - isomer/oligomer pattern density
    - hub/frequency structure (degree inequality)

    Additionally, it reports and scores:

    - symmetry orbits (:attr:`Problem.symmetry_orbits`)
    - mass poset (:attr:`Problem.mass_poset`)

    :param problem: SynDOKU problem object.
    :type problem: Problem
    :param max_path_sources: Limit inflows considered for shortest-path statistics (guardrail).
    :type max_path_sources: int
    :param max_path_targets: Limit outflows considered for shortest-path statistics (guardrail).
    :type max_path_targets: int
    :param compute_articulation_strength: If True, compute a simple "strength" proxy for cut vertices.
    :type compute_articulation_strength: bool
    :param shortest_pairs_cap: Maximum number of (dist, inflow, outflow) entries stored in ``paths['shortest_pairs']``.
    :type shortest_pairs_cap: int
    """

    def __init__(
        self,
        problem: Problem,
        *,
        max_path_sources: int = 50,
        max_path_targets: int = 50,
        compute_articulation_strength: bool = True,
        shortest_pairs_cap: int = 50,
    ) -> None:
        self.problem = problem
        self.max_path_sources = int(max_path_sources)
        self.max_path_targets = int(max_path_targets)
        self.compute_articulation_strength = bool(compute_articulation_strength)
        self.shortest_pairs_cap = int(shortest_pairs_cap)

        self.letters: List[str] = list(problem.letters)
        self.reactions = list(problem.reactions)

        self.Gu: nx.Graph = nx.Graph()  # undirected co-occurrence
        self.Gd: nx.DiGraph = nx.DiGraph()  # directed flow

        self.rx_letters: List[Set[str]] = []
        self.incident: Dict[str, List[int]] = defaultdict(list)

        self.n_isomer: int = 0
        self.n_oligomer: int = 0
        self.pattern_letters: Counter[str] = Counter()

        self._build_graphs()

    # --------------------- graph construction ---------------------

    @staticmethod
    def _letters_in_reaction(rx: Any) -> Set[str]:
        """
        Extract involved letters from a Reaction-like object exposing ``.lhs`` and ``.rhs``.

        :param rx: Reaction-like object.
        :type rx: Any
        :return: Set of letter identifiers involved in the reaction.
        :rtype: Set[str]
        """
        return {t.letter for t in rx.lhs} | {t.letter for t in rx.rhs}

    def _build_graphs(self) -> None:
        """
        Build the undirected and directed letter graphs, incidence indexes, and
        pattern counters.

        - ``Gu``: undirected co-occurrence graph (letters connected if they appear together in a reaction)
        - ``Gd``: directed flow graph (reactant-letter -> product-letter)
        """
        self.Gu.add_nodes_from(self.letters)
        self.Gd.add_nodes_from(self.letters)

        for i, rx in enumerate(self.reactions):
            involved = self._letters_in_reaction(rx)
            self.rx_letters.append(involved)
            for L in involved:
                self.incident[L].append(i)

            # undirected clique projection
            inv = sorted(involved)
            for a in range(len(inv)):
                for b in range(a + 1, len(inv)):
                    self.Gu.add_edge(inv[a], inv[b])

            # directed reactant->product edges
            lhs = sorted({t.letter for t in rx.lhs})
            rhs = sorted({t.letter for t in rx.rhs})
            for u in lhs:
                for v in rhs:
                    if u != v:
                        self.Gd.add_edge(u, v)

            # pattern detection
            pat = PatternDetector.detect(rx)
            if isinstance(pat, IsomerPattern):
                self.n_isomer += 1
                self.pattern_letters[pat.a] += 1
                self.pattern_letters[pat.b] += 1
            elif isinstance(pat, OligomerPattern):
                self.n_oligomer += 1
                self.pattern_letters[pat.monomer] += 1
                self.pattern_letters[pat.product] += 1

        logger.debug(
            "Analyzer graphs built: |L|=%d |R|=%d GuE=%d GdE=%d isomer=%d oligomer=%d",
            len(self.letters),
            len(self.reactions),
            self.Gu.number_of_edges(),
            self.Gd.number_of_edges(),
            self.n_isomer,
            self.n_oligomer,
        )

    # --------------------- structural metrics ---------------------

    def connected_components(self) -> List[Set[str]]:
        """
        Connected components of ``Gu`` (undirected co-occurrence graph).

        :return: List of components, each a set of letters; sorted by size then lex.
        :rtype: List[Set[str]]
        """
        comps = [set(c) for c in nx.connected_components(self.Gu)]
        comps.sort(key=lambda c: (len(c), tuple(sorted(c))))
        return comps

    def undirected_cycle_metrics(self) -> Dict[str, Any]:
        """
        Compute undirected "cycle-ness" proxies for ``Gu``.

        Uses the cyclomatic number::

            cyclomatic = m - n + c

        where ``m`` is edges, ``n`` is nodes, and ``c`` is the number of
        connected components.

        :return: Dict with keys ``n, m, components, cyclomatic, density``.
        :rtype: Dict[str, Any]
        """
        n = self.Gu.number_of_nodes()
        m = self.Gu.number_of_edges()
        c = nx.number_connected_components(self.Gu) if n else 0
        cyclomatic = max(0, m - n + c)
        density = (2 * m / (n * (n - 1))) if n >= 2 else 0.0
        return {
            "n": n,
            "m": m,
            "components": c,
            "cyclomatic": cyclomatic,
            "density": density,
        }

    def articulation(self) -> Dict[str, Any]:
        """
        Articulation point analysis on ``Gu``.

        If ``compute_articulation_strength=True``, also compute a strength proxy:
        number of *additional* connected components created by removing the node.

        :return: Dict with keys ``points, count, strength, max_strength``.
        :rtype: Dict[str, Any]
        """
        arts = (
            list(nx.articulation_points(self.Gu))
            if self.Gu.number_of_nodes() >= 2
            else []
        )
        arts = sorted(arts)
        out: Dict[str, Any] = {"points": arts, "count": len(arts)}

        if not self.compute_articulation_strength or not arts:
            out["strength"] = {}
            out["max_strength"] = 0
            return out

        base_c = nx.number_connected_components(self.Gu)
        strength: Dict[str, int] = {}
        for v in arts:
            G2 = self.Gu.copy()
            if v in G2:
                G2.remove_node(v)
                strength[v] = max(0, nx.number_connected_components(G2) - base_c)

        out["strength"] = strength
        out["max_strength"] = max(strength.values()) if strength else 0
        return out

    # --------------------- directed / flow metrics ---------------------

    def flow_endpoints(self) -> Dict[str, Any]:
        """
        Identify true inflows/outflows on directed flow graph ``Gd``.

        Inflow:  indeg=0 and outdeg>0
        Outflow: outdeg=0 and indeg>0

        Also returns per-letter netflow (outdeg - indeg).

        :return: Dict with keys ``inflows, outflows, n_inflows, n_outflows, netflow, netflow_max, netflow_min``.
        :rtype: Dict[str, Any]
        """
        inflows = [
            v
            for v in self.Gd.nodes()
            if self.Gd.in_degree(v) == 0 and self.Gd.out_degree(v) > 0
        ]
        outflows = [
            v
            for v in self.Gd.nodes()
            if self.Gd.out_degree(v) == 0 and self.Gd.in_degree(v) > 0
        ]
        netflow = {
            v: int(self.Gd.out_degree(v)) - int(self.Gd.in_degree(v))
            for v in self.Gd.nodes()
        }
        return {
            "inflows": sorted(inflows),
            "outflows": sorted(outflows),
            "n_inflows": len(inflows),
            "n_outflows": len(outflows),
            "netflow": netflow,
            "netflow_max": (
                max(netflow.items(), key=lambda x: (x[1], x[0])) if netflow else None
            ),
            "netflow_min": (
                min(netflow.items(), key=lambda x: (x[1], x[0])) if netflow else None
            ),
        }

    def scc_metrics(self) -> Dict[str, Any]:
        """
        Strongly connected component summary for ``Gd``.

        :return: Dict with SCC counts and largest SCC size/ratio.
        :rtype: Dict[str, Any]
        """
        sccs = [set(s) for s in nx.strongly_connected_components(self.Gd)]
        sccs.sort(key=lambda S: (-len(S), tuple(sorted(S))))
        largest = sccs[0] if sccs else set()
        n = len(self.letters) if self.letters else 1
        nontrivial = [S for S in sccs if len(S) >= 2]
        return {
            "n_scc": len(sccs),
            "n_nontrivial_scc": len(nontrivial),
            "largest_scc_size": len(largest),
            "largest_scc_ratio": len(largest) / n,
            "largest_scc": sorted(largest)[:30],
        }

    def inflow_outflow_path_stats(self) -> Dict[str, Any]:
        """
        Compute shortest-path statistics from each *inflow* to each *outflow*.

        Distances are hop-counts (number of directed edges) on the letter-level
        flow graph ``Gd``.

        **Output format**:
        - ``distances`` is a nested dict: ``distances[inflow][outflow] = distance``
          for reachable pairs only.
        - ``min_pair`` and ``min_dist`` identify the best (shortest) reachable pair.
        - ``min_path`` is the actual shortest path (list of letters) for ``min_pair``.

        :return: Dict with keys:
                 ``available``, ``reason``, ``n_pairs_checked``,
                 ``reachable_pairs``, ``distances``,
                 ``min_pair``, ``min_dist``, ``min_path``, ``mean_dist``,
                 ``stdev_dist``, ``reachability_ratio``, ``shortest_pairs``.
        :rtype: Dict[str, Any]
        """
        ep = self.flow_endpoints()
        inflows: List[str] = list(ep["inflows"][: self.max_path_sources])
        outflows: List[str] = list(ep["outflows"][: self.max_path_targets])

        if not inflows or not outflows:
            return {
                "available": False,
                "reason": "no true inflows/outflows",
                "n_pairs_checked": 0,
                "reachable_pairs": 0,
                "distances": {},
                "min_pair": None,
                "min_dist": None,
                "min_path": None,
                "mean_dist": None,
                "stdev_dist": None,
                "reachability_ratio": 0.0,
                "shortest_pairs": [],
            }

        distances: Dict[str, Dict[str, int]] = {}
        dist_list: List[int] = []
        flat: List[Tuple[int, str, str]] = []

        min_pair: Optional[Tuple[str, str]] = None
        min_dist: Optional[int] = None

        pairs = 0
        reachable = 0

        for s in inflows:
            lens = nx.single_source_shortest_path_length(self.Gd, s)
            row: Dict[str, int] = {}
            for t in outflows:
                pairs += 1
                d = lens.get(t)
                if d is None:
                    continue

                d_int = int(d)
                row[str(t)] = d_int
                dist_list.append(d_int)
                flat.append((d_int, str(s), str(t)))
                reachable += 1

                if (
                    (min_dist is None)
                    or (d_int < min_dist)
                    or (
                        d_int == min_dist
                        and (str(s), str(t)) < (min_pair or ("~", "~"))
                    )
                ):
                    min_dist = d_int
                    min_pair = (str(s), str(t))

            if row:
                distances[str(s)] = row

        mean_dist: Optional[float] = float(stats.mean(dist_list)) if dist_list else None
        if len(dist_list) >= 2:
            stdev_dist: Optional[float] = float(stats.pstdev(dist_list))
        else:
            stdev_dist = 0.0 if dist_list else None

        min_path: Optional[List[str]] = None
        if min_pair is not None:
            s0, t0 = min_pair
            try:
                min_path = [str(x) for x in nx.shortest_path(self.Gd, s0, t0)]
            except nx.NetworkXNoPath:
                min_path = None

        flat.sort(key=lambda x: (x[0], x[1], x[2]))
        shortest_pairs = flat[: max(0, self.shortest_pairs_cap)]

        return {
            "available": True,
            "n_pairs_checked": pairs,
            "reachable_pairs": reachable,
            "distances": distances,
            "min_pair": min_pair,
            "min_dist": min_dist,
            "min_path": min_path,
            "mean_dist": mean_dist,
            "stdev_dist": stdev_dist,
            "reachability_ratio": (reachable / pairs) if pairs else 0.0,
            "shortest_pairs": shortest_pairs,
        }

    # --------------------- reaction-local metrics ---------------------

    def reaction_size_stats(self) -> Dict[str, Any]:
        """
        Reaction arity statistics (#distinct letters per reaction).

        :return: Dict containing histogram and fractions for arity<=2 and arity<=3.
        :rtype: Dict[str, Any]
        """
        sizes = [len(s) for s in self.rx_letters]
        if not sizes:
            return {"count": 0, "sizes": [], "mean": 0.0}
        return {
            "count": len(sizes),
            "min": min(sizes),
            "max": max(sizes),
            "mean": _safe_mean([float(x) for x in sizes]),
            "stdev": _safe_stdev([float(x) for x in sizes]),
            "size_hist": dict(Counter(sizes)),
            "frac_size_2": sum(1 for x in sizes if x <= 2) / len(sizes),
            "frac_size_le_3": sum(1 for x in sizes if x <= 3) / len(sizes),
        }

    def completion_gain_potential(self) -> Dict[str, Any]:
        """
        Approximate completion-gain potential at the start of search.

        Letters that participate in small reactions (arity==2 or arity<=3) are
        more likely to make reactions checkable quickly.

        :return: Dict containing top letters by arity==2 and arity<=3 incidence.
        :rtype: Dict[str, Any]
        """
        size2 = Counter()
        size3 = Counter()
        for involved in self.rx_letters:
            k = len(involved)
            if k == 2:
                for L in involved:
                    size2[L] += 1
            if k <= 3:
                for L in involved:
                    size3[L] += 1
        return {
            "top_size2_letters": size2.most_common(10),
            "top_size<=3_letters": size3.most_common(10),
            "mean_size2_per_letter": _safe_mean([float(x) for x in size2.values()]),
            "mean_size<=3_per_letter": _safe_mean([float(x) for x in size3.values()]),
        }

    def degree_stats(self) -> Dict[str, Any]:
        """
        Degree distribution summaries and inequality (Gini).

        - undirected degrees from ``Gu`` (co-occurrence)
        - directed degrees from ``Gd`` (in+out)

        :return: Dict containing mean/stdev and Gini for both degree types.
        :rtype: Dict[str, Any]
        """
        deg_u = [float(self.Gu.degree(v)) for v in self.Gu.nodes()]
        deg_d = [
            float(self.Gd.in_degree(v) + self.Gd.out_degree(v)) for v in self.Gd.nodes()
        ]
        return {
            "undeg_mean": _safe_mean(deg_u),
            "undeg_stdev": _safe_stdev(deg_u),
            "undeg_gini": _gini(deg_u),
            "ddeg_mean": _safe_mean(deg_d),
            "ddeg_stdev": _safe_stdev(deg_d),
            "ddeg_gini": _gini(deg_d),
        }

    def pattern_stats(self) -> Dict[str, Any]:
        """
        Isomer/oligomer pattern density statistics.

        :return: Dict containing counts, fraction of reactions that match, and top letters.
        :rtype: Dict[str, Any]
        """
        nR = max(1, len(self.reactions))
        return {
            "n_isomer": self.n_isomer,
            "n_oligomer": self.n_oligomer,
            "pattern_rxn_frac": (self.n_isomer + self.n_oligomer) / nR,
            "top_pattern_letters": self.pattern_letters.most_common(10),
        }

    # --------------------- orbits / poset (from Problem) ---------------------

    def orbit_stats(self) -> Dict[str, Any]:
        """
        Analyze :attr:`~syndoku.Opt.problem.Problem.symmetry_orbits`.

        :return: Dict containing orbit count, size distribution, and coverage ratio.
        :rtype: Dict[str, Any]
        """
        orbits = getattr(self.problem, "symmetry_orbits", None) or tuple()
        orbits_list: List[Tuple[str, ...]] = [tuple(o) for o in orbits if o]
        orbits_list = [tuple(sorted(map(str, o))) for o in orbits_list]
        orbits_list.sort(key=lambda o: (-len(o), o))

        orbit_sizes = [len(o) for o in orbits_list]
        covered: Set[str] = set()
        for o in orbits_list:
            covered.update(o)

        nL = max(1, len(self.letters))
        return {
            "available": bool(orbits_list),
            "n_orbits": len(orbits_list),
            "orbit_sizes": orbit_sizes,
            "max_orbit_size": max(orbit_sizes) if orbit_sizes else 0,
            "mean_orbit_size": (
                _safe_mean([float(x) for x in orbit_sizes]) if orbit_sizes else 0.0
            ),
            "covered_letters": sorted(covered)[:50],
            "covered_count": len(covered),
            "covered_ratio": len(covered) / nL,
            "top_orbits": [list(o) for o in orbits_list[:5]],
        }

    def poset_stats(self) -> Dict[str, Any]:
        """
        Analyze :attr:`~syndoku.Opt.problem.Problem.mass_poset` if present.

        The analyzer only assumes (if available) the attributes used by the solver:
        ``lt_edges`` and ``eq_classes``.

        :return: Dict containing lt/eq statistics or ``{'available': False}``.
        :rtype: Dict[str, Any]
        """
        P = getattr(self.problem, "mass_poset", None)
        if P is None:
            return {"available": False}

        lt_edges = getattr(P, "lt_edges", None)
        eq_classes = getattr(P, "eq_classes", None)

        n_lt = len(lt_edges) if lt_edges is not None else None
        n_eq = len(eq_classes) if eq_classes is not None else None

        nL = max(1, len(self.letters))
        lt_per_letter = (float(n_lt) / nL) if isinstance(n_lt, int) else None

        eq_sizes: Optional[List[int]] = None
        if eq_classes is not None:
            try:
                eq_sizes = [len(c) for c in eq_classes]
            except Exception:
                eq_sizes = None

        return {
            "available": True,
            "n_lt_edges": n_lt,
            "n_eq_classes": n_eq,
            "lt_edges_per_letter": lt_per_letter,
            "eq_class_sizes": eq_sizes,
            "max_eq_class": max(eq_sizes) if eq_sizes else 0,
            "mean_eq_class": (
                _safe_mean([float(x) for x in eq_sizes]) if eq_sizes else 0.0
            ),
        }

    # --------------------- full summary ---------------------

    def summary(self) -> Dict[str, Any]:
        """
        Compute a full summary dict for the network.

        :return: Summary dictionary.
        :rtype: Dict[str, Any]
        """
        comps = self.connected_components()
        return {
            "basic": {
                "n_letters": len(self.letters),
                "n_reactions": len(self.reactions),
            },
            "components": {
                "n": len(comps),
                "sizes": [len(c) for c in comps],
                "components": [sorted(c) for c in comps[:5]],
            },
            "reaction_sizes": self.reaction_size_stats(),
            "completion_gain_potential": self.completion_gain_potential(),
            "degree": self.degree_stats(),
            "patterns": self.pattern_stats(),
            "orbits": self.orbit_stats(),
            "poset": self.poset_stats(),
            "undirected_cycles": self.undirected_cycle_metrics(),
            "articulation": self.articulation(),
            "flow": self.flow_endpoints(),
            "paths": self.inflow_outflow_path_stats(),
            "scc": self.scc_metrics(),
        }

    # --------------------- recommendations ---------------------

    def recommend(self) -> List[Dict[str, Any]]:
        """
        Return a ranked list of strategy recommendations for this network using a
        rule-list (no weighted linear combination).

        Output items are plain dicts:
        {
            "name": str,
            "triggered": bool,
            "strength": Tuple[float, ...],
            "rationale": str,
        }

        Ranking policy:
        1) triggered strategies first
        2) then fixed rule order (order of add())
        3) then descending raw strength tuple (counts/ratios only)
        4) then name

        :return: List of recommendation dicts (triggered first).
        :rtype: List[Dict[str, Any]]
        """
        S = self.summary()

        nL = int(S["basic"]["n_letters"] or 1)

        comps_n = int(S["components"]["n"])
        cyclomatic = int(S["undirected_cycles"]["cyclomatic"])

        art_count = int(S["articulation"]["count"])
        art_max_strength = int(S["articulation"].get("max_strength", 0) or 0)
        art_frac = float(art_count) / float(nL) if nL else 0.0

        n_in = int(S["flow"]["n_inflows"])
        n_out = int(S["flow"]["n_outflows"])
        endpoints_exist = n_in > 0 and n_out > 0
        endpoints_ratio = float(n_in + n_out) / float(nL) if nL else 0.0

        largest_scc_ratio = float(S["scc"]["largest_scc_ratio"])
        n_nontriv_scc = int(S["scc"]["n_nontrivial_scc"])

        frac_small2 = float(S["reaction_sizes"].get("frac_size_2", 0.0))
        frac_small3 = float(S["reaction_sizes"].get("frac_size_le_3", 0.0))

        pat = S["patterns"]
        pat_frac = float(pat["pattern_rxn_frac"])
        pat_count = int(pat["n_isomer"] + pat["n_oligomer"])

        undeg_gini = float(S["degree"]["undeg_gini"])

        orb = S["orbits"]
        orb_available = bool(orb.get("available"))
        orb_covered_ratio = (
            float(orb.get("covered_ratio", 0.0)) if orb_available else 0.0
        )
        orb_max_size = int(orb.get("max_orbit_size", 0)) if orb_available else 0
        orb_n = int(orb.get("n_orbits", 0)) if orb_available else 0

        pos = S["poset"]
        pos_available = bool(pos.get("available"))
        lt_per = pos.get("lt_edges_per_letter", None)
        lt_per_val = float(lt_per) if isinstance(lt_per, float) else None
        n_lt = pos.get("n_lt_edges", None)
        n_eq = pos.get("n_eq_classes", None)
        max_eq = int(pos.get("max_eq_class", 0) or 0)

        recs_meta: List[Tuple[bool, int, Tuple[float, ...], str, Dict[str, Any]]] = []
        order = 0

        def add(
            name: str,
            triggered: bool,
            strength: Tuple[float, ...],
            rationale_on: str,
            rationale_off: str,
        ) -> None:
            """
            Append a rule-list recommendation entry.

            :param name: Strategy name.
            :type name: str
            :param triggered: Whether the rule fires.
            :type triggered: bool
            :param strength: Raw counts/ratios used only for tie-break ordering.
            :type strength: Tuple[float, ...]
            :param rationale_on: Rationale if triggered.
            :type rationale_on: str
            :param rationale_off: Rationale if not triggered.
            :type rationale_off: str
            :return: None
            :rtype: None
            """
            nonlocal order
            rationale = rationale_on if triggered else rationale_off
            item: Dict[str, Any] = {
                "name": name,
                "triggered": triggered,
                "strength": strength,
                "rationale": rationale,
            }
            recs_meta.append((triggered, order, strength, name, item))
            order += 1

        # ------------------------------------------------------------------
        # Rule list (precedence = order of add())
        # ------------------------------------------------------------------

        add(
            "Decompose disjoint components (Problem.split_disjoint)",
            triggered=(comps_n > 1),
            strength=(float(comps_n),),
            rationale_on=f"Network has {comps_n} disconnected letter components; solve independently with pool-carrying DFS.",
            rationale_off="Single connected component; decomposition provides no benefit.",
        )

        add(
            "Articulation-first (cut-vertex / separator letters)",
            triggered=(art_count > 0),
            strength=(float(art_max_strength), art_frac, float(art_count)),
            rationale_on=f"Articulation points={art_count} ({art_frac:.1%}); max split strength≈{art_max_strength}.",
            rationale_off="No articulation points detected in undirected co-occurrence graph.",
        )

        add(
            "Inflow→outflow shortest-path focus",
            triggered=(endpoints_exist and largest_scc_ratio < 0.85),
            strength=(endpoints_ratio, 1.0 - largest_scc_ratio),
            rationale_on=(
                f"True endpoints exist (in={n_in}, out={n_out}); "
                f"largest SCC ratio={largest_scc_ratio:.2f} suggests path focus can guide early search."
            ),
            rationale_off=(
                f"Endpoints missing or SCC dominates (in={n_in}, out={n_out}, "
                f"largest SCC ratio={largest_scc_ratio:.2f}); path heuristic unlikely to guide early search."
            ),
        )

        add(
            "SCC boundary / cycle-breaker + pseudo inflow/outflow (netflow)",
            triggered=(n_nontriv_scc > 0 or cyclomatic > 0),
            strength=(largest_scc_ratio, float(n_nontriv_scc), float(cyclomatic)),
            rationale_on=(
                f"Cycles present (largest SCC ratio={largest_scc_ratio:.2f}, "
                f"nontrivial SCCs={n_nontriv_scc}, cyclomatic={cyclomatic}); cycle-aware ordering is beneficial."
            ),
            rationale_off="Little evidence of cycles (no nontrivial SCCs and cyclomatic≈0); cycle-breaker less critical.",
        )

        add(
            "Completion-gain (finish small reactions early)",
            triggered=(frac_small3 >= 0.35 or frac_small2 >= 0.20),
            strength=(frac_small3, frac_small2),
            rationale_on=(
                f"Small reactions are common: size≤2={frac_small2:.1%}, size≤3={frac_small3:.1%}; "
                f"finishing them early increases checkability."
            ),
            rationale_off=f"Small reactions are scarce: size≤2={frac_small2:.1%}, size≤3={frac_small3:.1%}.",
        )

        add(
            "Pattern-priority (isomer / oligomer first)",
            triggered=(pat_frac >= 0.10),
            strength=(pat_frac, float(pat_count)),
            rationale_on=f"Pattern density is notable (pattern_rxn_frac={pat_frac:.1%}); prioritize motif-constrained letters.",
            rationale_off=f"Pattern density is low (pattern_rxn_frac={pat_frac:.1%}).",
        )

        add(
            "Frequency / hub-first tie-break",
            triggered=(undeg_gini >= 0.35),
            strength=(undeg_gini,),
            rationale_on=f"Undirected degree inequality is high (Gini={undeg_gini:.2f}); hub-aware tie-breaks can reduce branching.",
            rationale_off=f"Degree inequality is modest (Gini={undeg_gini:.2f}).",
        )

        add(
            "Symmetry breaking (lex-leader / SBDS / SBDD)",
            triggered=(
                orb_available and (orb_covered_ratio >= 0.30 or orb_max_size >= 3)
            ),
            strength=(orb_covered_ratio, float(orb_max_size), float(orb_n)),
            rationale_on=(
                f"Symmetry is nontrivial (orbits={orb_n}, covered={orb_covered_ratio:.1%}, max orbit={orb_max_size}); "
                f"symmetry breaking can prune equivalents."
            ),
            rationale_off=(
                "No symmetry orbits provided (or empty); symmetry pruning unlikely to help."
                if not orb_available
                else f"Symmetry exists but appears mild (covered={orb_covered_ratio:.1%}, max orbit={orb_max_size})."
            ),
        )

        add(
            "Mass poset pruning (Hasse/partial order propagation)",
            triggered=(
                pos_available
                and ((lt_per_val is not None and lt_per_val >= 0.50) or max_eq >= 3)
            ),
            strength=(
                float(lt_per_val or 0.0),
                float(max_eq),
                float(n_lt or 0),
                float(n_eq or 0),
            ),
            rationale_on=(
                f"Mass poset structure is substantial (lt/letter={lt_per_val}, max_eq_class={max_eq}); "
                f"partial-order propagation can prune domains."
            ),
            rationale_off=(
                "No mass_poset on Problem; poset pruning not applicable."
                if not pos_available
                else f"Mass poset present but appears mild (lt/letter={lt_per_val}, max_eq_class={max_eq})."
            ),
        )

        # Triggered first, then rule order, then (optional) strength desc, then name
        recs_meta.sort(
            key=lambda x: (
                not x[0],  # False (triggered) first
                x[1],  # rule order
                tuple(-v for v in x[2]),  # raw strength (desc) tie-break
                x[3],  # name
            )
        )
        return [item for _, _, _, _, item in recs_meta]

    # --------------------- report ---------------------

    def report(self, top_k: int = 10) -> str:
        """
        Render a detailed human-readable report.

        :param top_k: How many recommendations and shortest inflow->outflow pairs to show.
        :type top_k: int
        :return: Multi-line report suitable for printing.
        :rtype: str
        """
        S = self.summary()
        R = self.recommend()

        lines: List[str] = []
        lines.append("ReactionNetworkAnalyzer report")
        lines.append(f"  |L|={S['basic']['n_letters']} |R|={S['basic']['n_reactions']}")
        lines.append("")

        comps = S["components"]
        lines.append("[Structure]")
        lines.append(
            f"- Connected components (undirected): n={comps['n']} sizes={comps['sizes']}"
        )
        if comps["n"] > 1:
            lines.append(f"  first components (up to 5): {comps['components']}")

        cyc = S["undirected_cycles"]
        lines.append(
            f"- Cycle-ness (undirected): cyclomatic={cyc['cyclomatic']} density={cyc['density']:.3f} "
            f"(number_of_edges={cyc['m']}, number_of_nodes={cyc['n']}, n_connected_components={cyc['components']})"
        )

        art = S["articulation"]
        lines.append(
            f"- Articulation points: count={art['count']} max_strength={art.get('max_strength', 0)}"
        )
        if art["count"]:
            lines.append(f"  points (up to 20): {art['points'][:20]}")
            if art.get("strength"):
                top_arts = sorted(art["strength"].items(), key=lambda x: (-x[1], x[0]))[
                    : min(10, len(art["strength"]))
                ]
                lines.append(f"  strongest cut letters (top 10): {top_arts}")

        lines.append("")

        lines.append("[Reaction-local structure]")
        rs = S["reaction_sizes"]
        lines.append(
            f"- Reaction arity hist={rs.get('size_hist', {})}; "
            f"frac(size=2)={rs.get('frac_size_2', 0.0):.1%}; "
            f"frac(size≤3)={rs.get('frac_size_le_3', 0.0):.1%}"
        )

        gain = S["completion_gain_potential"]
        if gain["top_size2_letters"]:
            lines.append(
                f"- Completion hotspots (size=2) top10: {gain['top_size2_letters']}"
            )
        if gain["top_size<=3_letters"]:
            lines.append(
                f"- Completion hotspots (size≤3) top10: {gain['top_size<=3_letters']}"
            )

        pat = S["patterns"]
        lines.append(
            f"- Patterns: isomer={pat['n_isomer']}; oligomer={pat['n_oligomer']}; "
            f"pattern_rxn_frac={pat['pattern_rxn_frac']:.1%}"
        )
        if pat["top_pattern_letters"]:
            lines.append(f"  top pattern letters: {pat['top_pattern_letters']}")

        deg = S["degree"]
        lines.append(
            f"- Degree inequality: undeg_gini={deg['undeg_gini']:.2f}; ddeg_gini={deg['ddeg_gini']:.2f}"
        )

        lines.append("")

        lines.append("[Symmetry / Poset]")
        orb = S["orbits"]
        if orb.get("available"):
            lines.append(
                f"- Symmetry orbits: n={orb['n_orbits']}; covered={orb['covered_ratio']:.1%}; "
                f"max_orbit={orb['max_orbit_size']}; orbit_sizes(top10)={orb['orbit_sizes'][:10]}"
            )
            lines.append(f"  top orbits (up to 5): {orb['top_orbits']}")
        else:
            lines.append("- Symmetry orbits: none/empty")

        pos = S["poset"]
        if pos.get("available"):
            lines.append(
                f"- Mass poset: lt_edges={pos.get('n_lt_edges')}; eq_classes={pos.get('n_eq_classes')}; "
                f"lt/letter={pos.get('lt_edges_per_letter')}; max_eq_class={pos.get('max_eq_class')}"
            )
            if pos.get("eq_class_sizes"):
                lines.append(f"  eq_class_sizes(top10)={pos['eq_class_sizes'][:10]}")
        else:
            lines.append("- Mass poset: not present")

        lines.append("")

        flow = S["flow"]
        lines.append("[Flow / Cycles]")
        lines.append(
            f"- True endpoints: inflows={flow['n_inflows']}; outflows={flow['n_outflows']}"
        )
        if flow["n_inflows"]:
            lines.append(f"  inflows (up to 20): {flow['inflows'][:20]}")
        if flow["n_outflows"]:
            lines.append(f"  outflows (up to 20): {flow['outflows'][:20]}")

        paths = S["paths"]
        if paths["available"]:
            lines.append(
                f"- Inflow→outflow shortest paths: reachable={paths['reachable_pairs']}/{paths['n_pairs_checked']} "
                f"({paths['reachability_ratio']:.1%})"
            )
            if paths["min_pair"] is not None:
                lines.append(
                    f"  min distance: {paths['min_dist']} via pair {paths['min_pair']}"
                )
                if paths.get("min_path") is not None:
                    lines.append(f"  min path: {paths['min_path']}")
            lines.append(
                f"  mean distance: {paths['mean_dist']:.2f}"
                if paths["mean_dist"] is not None
                else "  mean distance: NA"
            )
            lines.append(
                f"  stdev distance: {paths['stdev_dist']:.2f}"
                if paths["stdev_dist"] is not None
                else "  stdev distance: NA"
            )

            sp = paths.get("shortest_pairs", [])
            if sp:
                lines.append(f"  shortest pairs (top {min(top_k, len(sp))}):")
                for d, s, t in sp[: min(top_k, len(sp))]:
                    lines.append(f"    - {s} -> {t} : {d}")
        else:
            lines.append(
                f"- Inflow→outflow shortest paths: unavailable ({paths.get('reason')})"
            )
            nfmax = flow.get("netflow_max")
            nfmin = flow.get("netflow_min")
            if nfmax and nfmin:
                lines.append(f"  pseudo endpoints via netflow: max={nfmax} min={nfmin}")

        scc = S["scc"]
        lines.append(
            f"- SCC: nontrivial={scc['n_nontrivial_scc']}; largest_size={scc['largest_scc_size']}; "
            f"largest_ratio={scc['largest_scc_ratio']:.2f}"
        )
        if scc["largest_scc_size"] >= 2:
            lines.append(f"  largest SCC (up to 30 letters): {scc['largest_scc']}")

        lines.append("")

        lines.append("[Recommendations]")
        lines.append(f"Top {min(top_k, len(R))} strategies:")
        for rec in R[: min(top_k, len(R))]:
            flag = "YES" if rec.get("triggered") else "no"
            lines.append(
                f"  - {rec.get('name')}: triggered={flag} | {rec.get('rationale')}"
            )

        return "\n".join(lines)
