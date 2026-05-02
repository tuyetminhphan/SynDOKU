from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union, Mapping
from collections import Counter, defaultdict

import networkx as nx


class MassEdgeType(str, Enum):
    """
    Mass-relation edge type.

    ``LT`` is stored as ``src < dst``.

    **Example**

    .. code-block:: python

        >>> MassEdgeType.LT.value
        'lt'

    """

    SCALE = "scale"
    LT = "lt"


@dataclass(frozen=True)
class MassRelationEdge:
    """
    Raw mass relation inferred from reactions.

    :param src: Source letter.
    :type src: str
    :param dst: Destination letter.
    :type dst: str
    :param kind: Relation kind.
    :type kind: MassEdgeType
    :param ratio: Ratio for scale edges. For ``SCALE``, this means
        ``m(dst) = ratio * m(src)``.
    :type ratio: Optional[Fraction]
    :param reaction: Optional source reaction string.
    :type reaction: Optional[str]
    :param reason: Optional human-readable inference reason.
    :type reason: Optional[str]
    """

    src: str
    dst: str
    kind: MassEdgeType
    ratio: Optional[Fraction] = None
    reaction: Optional[str] = None
    reason: Optional[str] = None


@dataclass(frozen=True)
class MassPoset:
    """
    Compiled mass poset used by the partial-order pruner.

    ``lt_edges`` stores all inferred strict inequalities as ``src < dst``.
    This includes:

    - direct LT relations
    - scale-implied LT relations
    - swap-inferred LT relations


    :param lt_edges: All inferred LT edges among representatives.
    :type lt_edges: Set[Tuple[str, str]]
    :param scale_edges: Scale edges ``(u, v, ratio)`` for
        ``m(v) = ratio * m(u)``.
    :type scale_edges: List[Tuple[str, str, Fraction]]
    :param swap_constraints: Representative-level ``A+B == C+D`` constraints.
    :type swap_constraints: List[Tuple[str, str, str, str]]
    :param lt_edge_reasons: Reasons for LT edges.
    :type lt_edge_reasons: Dict[Tuple[str, str], List[str]]
    :param scale_edge_reasons: Reasons for SCALE edges.
    :type scale_edge_reasons: Dict[Tuple[str, str, str], List[str]]

    **Example**

    .. code-block:: python

        >>> poset = MassPoset.from_reactions(network.reactions)
        >>> pruner = PartialOrderPruner(poset)
        >>> pruned = pruner.iterative_prune(problem, domains)

    """

    lt_edges: Set[Tuple[str, str]]
    scale_edges: List[Tuple[str, str, Fraction]]
    swap_constraints: List[Tuple[str, str, str, str]]

    @classmethod
    def from_reactions(
        cls,
        reactions: Sequence[Any],
        *,
        return_graph: bool = False,
        use_fallback_transitive_reduction: bool = False,
    ) -> Union["MassPoset", Tuple["MassPoset", nx.DiGraph]]:
        """
        Build a :class:`MassPoset` directly from reactions.

        :param reactions: Reaction objects with ``lhs`` and ``rhs`` terms.
        :type reactions: Sequence[Any]
        :param return_graph: If ``True``, also return a reduced Hasse-style
            graph for visualization.
        :type return_graph: bool
        :param use_fallback_transitive_reduction: If ``True``, use fallback
            transitive reduction when NetworkX transitive reduction fails.
        :type use_fallback_transitive_reduction: bool
        :return: Mass poset, optionally with a reduced Hasse-style graph.
        :rtype: Union[MassPoset, Tuple[MassPoset, nx.DiGraph]]
        """
        builder = MassRelationBuilder.from_reactions(reactions)
        return builder.to_poset(
            return_graph=return_graph,
            use_fallback_transitive_reduction=use_fallback_transitive_reduction,
        )

    @staticmethod
    def _nodes_from_constraints(
        lt_edges: Iterable[Tuple[str, str]],
        scale_edges: Iterable[Tuple[str, str, Fraction]],
        swap_constraints: Iterable[Tuple[str, str, str, str]],
    ) -> Set[str]:
        """
        Collect all nodes mentioned by poset constraints.

        :param lt_edges: LT edges.
        :type lt_edges: Iterable[Tuple[str, str]]
        :param scale_edges: Scale edges.
        :type scale_edges: Iterable[Tuple[str, str, Fraction]]
        :param swap_constraints: Swap constraints.
        :type swap_constraints: Iterable[Tuple[str, str, str, str]]
        :return: Node set.
        :rtype: Set[str]
        """
        nodes: Set[str] = set()

        for u, v in lt_edges:
            nodes.add(str(u))
            nodes.add(str(v))

        for u, v, _ in scale_edges:
            nodes.add(str(u))
            nodes.add(str(v))

        for A, B, C, D in swap_constraints:
            nodes.update((str(A), str(B), str(C), str(D)))

        return nodes

    @staticmethod
    def _topological_levels(G: nx.DiGraph) -> Dict[str, int]:
        """
        Compute topological levels for a directed graph.

        :param G: Directed graph.
        :type G: nx.DiGraph
        :return: Mapping from node to drawing level.
        :rtype: Dict[str, int]
        """
        if not G.nodes:
            return {}

        if nx.is_directed_acyclic_graph(G):
            order = list(nx.topological_sort(G))
            level: Dict[str, int] = {str(u): 0 for u in order}

            for u in order:
                for v in G.successors(u):
                    level[str(v)] = max(level[str(v)], level[str(u)] + 1)

            return level

        cG = nx.condensation(G)
        c_order = list(nx.topological_sort(cG))
        c_level: Dict[int, int] = {int(c): 0 for c in c_order}

        for c in c_order:
            for d in cG.successors(c):
                c_level[int(d)] = max(c_level[int(d)], c_level[int(c)] + 1)

        comp_of: Dict[str, int] = {}
        members = cG.graph["mapping"]

        for node, comp in members.items():
            comp_of[str(node)] = int(comp)

        return {str(node): c_level[comp_of[str(node)]] for node in G.nodes()}

    @staticmethod
    def _fallback_transitive_reduction(G: nx.DiGraph) -> Set[Tuple[str, str]]:
        """
        Compute a fallback transitive reduction.

        :param G: Directed graph.
        :type G: nx.DiGraph
        :return: Reduced edge set.
        :rtype: Set[Tuple[str, str]]
        """
        edges = set(G.edges())
        keep: Set[Tuple[str, str]] = set()
        succ = {u: list(G.successors(u)) for u in G.nodes()}

        for u, v in edges:
            seen: Set[str] = set()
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

    def nodes(self) -> Set[str]:
        """
        Return all letters mentioned by the stored constraints.

        :return: Node set.
        :rtype: Set[str]
        """
        return self._nodes_from_constraints(
            self.lt_edges,
            self.scale_edges,
            self.swap_constraints,
        )

    def to_digraph(self) -> nx.DiGraph:
        """
        Convert all inferred LT edges to a directed graph.

        :return: Directed graph containing all constraint nodes and LT edges.
        :rtype: nx.DiGraph
        """
        G = nx.DiGraph()

        for letter in sorted(self.nodes()):
            G.add_node(letter)

        for u, v in sorted(self.lt_edges):
            G.add_edge(u, v, kind="lt")

        return G

    def to_hasse_digraph(self) -> nx.DiGraph:
        """
        Return a reduced Hasse-style graph for visualization.

        ``MassPoset.lt_edges`` itself still keeps all inferred LT edges. This
        method only reduces the graph for drawing.

        :return: Reduced Hasse-style directed graph when acyclic.
        :rtype: nx.DiGraph
        """
        G = self.to_digraph()

        if not nx.is_directed_acyclic_graph(G):
            return G

        try:
            return nx.algorithms.dag.transitive_reduction(G)  # type: ignore[attr-defined]
        except Exception:
            H = nx.DiGraph()
            H.add_nodes_from(G.nodes())
            H.add_edges_from(sorted(self._fallback_transitive_reduction(G)))
            return H

    def to_ascii(self) -> str:
        """
        Build a human-readable text diagram.

        :return: Human-readable poset summary.
        :rtype: str
        """
        lines: List[str] = ["Mass partial order:"]

        if self.lt_edges:
            lines.append("LT edges:")
            for u, v in sorted(self.lt_edges):
                lines.append(f"  {u} < {v}")
        else:
            lines.append("LT edges:")
            lines.append("  (no inferred LT edges)")

        if self.scale_edges:
            lines.append("SCALE edges:")
            for u, v, ratio in self.scale_edges:
                lines.append(f"  m({v}) = {ratio} * m({u})")

        if self.swap_constraints:
            lines.append("Swap constraints:")
            for A, B, C, D in self.swap_constraints:
                lines.append(f"  {A} + {B} == {C} + {D}")

        return "\n".join(lines)

    def to_human_readable(self) -> str:
        """
        Alias for :meth:`to_ascii`.

        :return: Human-readable poset summary.
        :rtype: str
        """
        return self.to_ascii()

    def to_mermaid(self) -> str:
        """
        Build a Mermaid flowchart for all inferred LT and SCALE edges.

        :return: Mermaid diagram.
        :rtype: str
        """
        letters = sorted(self.nodes())

        if not letters:
            return "flowchart TD\n  empty[No inferred partial-order edges]"

        node_ids = {letter: f"N{i}" for i, letter in enumerate(letters, 1)}

        lines = ["flowchart TD"]

        for letter in letters:
            label = letter.replace('"', '\\"')
            lines.append(f'  {node_ids[letter]}["{label}"]')

        if not self.lt_edges and not self.scale_edges:
            lines.append("  empty[No inferred edges]")

        for u, v in sorted(self.lt_edges):
            if u in node_ids and v in node_ids:
                lines.append(f"  {node_ids[u]} -->|<| {node_ids[v]}")

        for u, v, ratio in self.scale_edges:
            if u in node_ids and v in node_ids:
                label = f"scale {ratio}".replace('"', '\\"')
                lines.append(f'  {node_ids[u]} -->|"{label}"| {node_ids[v]}')

        return "\n".join(lines)

    def to_dict(self) -> Dict[str, object]:
        """
        Convert the poset to a JSON-friendly dictionary.

        :return: Serializable poset summary.
        :rtype: Dict[str, object]
        """
        return {
            "lt_edges": [list(edge) for edge in sorted(self.lt_edges)],
            "scale_edges": [
                [u, v, str(ratio)]
                for u, v, ratio in self.scale_edges
            ],
            "swap_constraints": [
                list(item)
                for item in self.swap_constraints
            ],
            "ascii": self.to_ascii(),
            "mermaid": self.to_mermaid(),
        }

    def draw_hasse(
        self,
        *,
        ax: Any = None,
        with_labels: bool = True,
        layout: str = "multipartite",
        node_size: int = 1800,
        font_size: int = 10,
    ) -> Any:
        """
        Draw a reduced Hasse-style diagram with NetworkX.

        :param ax: Optional Matplotlib axis.
        :type ax: Any
        :param with_labels: Whether to draw node labels.
        :type with_labels: bool
        :param layout: Layout name: ``"multipartite"``, ``"shell"``, or
            ``"spring"``.
        :type layout: str
        :param node_size: Node size.
        :type node_size: int
        :param font_size: Font size.
        :type font_size: int
        :return: Matplotlib axis.
        :rtype: Any
        """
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

        labels = {node: node for node in G.nodes()}

        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_size)
        nx.draw_networkx_edges(G, pos, ax=ax, arrows=True)

        if with_labels:
            nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=font_size)

        ax.set_axis_off()
        return ax


class MassRelationBuilder:
    """
    Build mass relations from reactions.

    The inference first collapses repeated terms on each side, then cancels
    common species across both sides.

    It then infers:

    - ``SCALE`` from residual single-to-single reactions with different
      coefficients
    - ``LT`` from safe single-vs-sum patterns
    - swap constraints from residual ``A+B == C+D`` reactions

    Equal-coefficient single-to-single reactions intentionally infer nothing
    here. Equal-mass/isomeric handling is expected to be done through symmetry
    orbits elsewhere.

    ``LT`` is stored as ``src < dst``.

    :param letters: Reaction letters.
    :type letters: Iterable[str]
    """

    def __init__(self, letters: Iterable[str]) -> None:
        self.letters: Set[str] = set(str(x) for x in letters)
        self.edges: List[MassRelationEdge] = []
        self.swap_constraints: List[Tuple[str, str, str, str]] = []

    @staticmethod
    def _reaction_to_str(reaction: Any) -> str:
        """
        Convert a reaction-like object to string.

        :param reaction: Reaction-like object.
        :type reaction: Any
        :return: Reaction string.
        :rtype: str
        """
        if hasattr(reaction, "rxn_str"):
            return str(getattr(reaction, "rxn_str"))

        if hasattr(reaction, "text") and callable(getattr(reaction, "text")):
            try:
                return str(reaction.text())
            except TypeError:
                pass

        return str(reaction)

    @staticmethod
    def _collapse_terms(terms: Iterable[Any]) -> Dict[str, int]:
        """
        Collapse reaction terms into letter coefficients.

        :param terms: Reaction terms with ``letter`` and ``coeff`` attributes.
        :type terms: Iterable[Any]
        :return: Coefficient map.
        :rtype: Dict[str, int]
        """
        d: Counter[str] = Counter()

        for t in terms:
            d[str(t.letter)] += int(t.coeff)

        return {
            letter: coeff
            for letter, coeff in d.items()
            if coeff != 0
        }

    @staticmethod
    def _cancel_counts(
        lhs: Mapping[str, int],
        rhs: Mapping[str, int],
    ) -> Tuple[Dict[str, int], Dict[str, int]]:
        """
        Cancel common species across reaction sides.

        :param lhs: Left-side coefficient map.
        :type lhs: Mapping[str, int]
        :param rhs: Right-side coefficient map.
        :type rhs: Mapping[str, int]
        :return: Cancelled left and right coefficient maps.
        :rtype: Tuple[Dict[str, int], Dict[str, int]]
        """
        lcnt: Counter[str] = Counter({str(k): int(v) for k, v in lhs.items()})
        rcnt: Counter[str] = Counter({str(k): int(v) for k, v in rhs.items()})

        for x in sorted(set(lcnt) & set(rcnt)):
            k = min(lcnt[x], rcnt[x])
            lcnt[x] -= k
            rcnt[x] -= k

            if lcnt[x] <= 0:
                del lcnt[x]

            if rcnt[x] <= 0:
                del rcnt[x]

        return dict(lcnt), dict(rcnt)

    @staticmethod
    def _side_to_text(side: Mapping[str, int]) -> str:
        """
        Render a coefficient map as compact text.

        :param side: Coefficient map.
        :type side: Mapping[str, int]
        :return: Text representation.
        :rtype: str
        """
        if not side:
            return "∅"

        parts: List[str] = []

        for letter, coeff in sorted(side.items()):
            if int(coeff) == 1:
                parts.append(str(letter))
            else:
                parts.append(f"{coeff}{letter}")

        return " + ".join(parts)

    @staticmethod
    def _fallback_transitive_reduction(G: nx.DiGraph) -> Set[Tuple[str, str]]:
        """
        Compute a fallback transitive reduction.

        :param G: Directed graph.
        :type G: nx.DiGraph
        :return: Reduced edge set.
        :rtype: Set[Tuple[str, str]]
        """
        edges = set(G.edges())
        keep: Set[Tuple[str, str]] = set()
        succ = {u: list(G.successors(u)) for u in G.nodes()}

        for u, v in edges:
            seen: Set[str] = set()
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
        """
        Compute descendants for every graph node.

        :param G: Directed graph.
        :type G: nx.DiGraph
        :return: Descendants by node.
        :rtype: Dict[str, Set[str]]
        """
        return {
            str(u): set(str(v) for v in nx.descendants(G, u))
            for u in G.nodes()
        }

    @classmethod
    def _augment_lt_from_swap_constraints(
        cls,
        letters: Iterable[str],
        lt_edges: Set[Tuple[str, str]],
        swap_constraints: Sequence[Tuple[str, str, str, str]],
    ) -> Set[Tuple[str, str]]:
        """
        Infer additional LT edges from 2+2 swap constraints.

        For ``A + B == C + D``, this handles both directions of each
        cross-side comparison:

        - ``A > C`` means ``C < A`` and implies ``B < D``
        - ``A < C`` means ``A < C`` and implies ``D < B``
        - ``A > D`` means ``D < A`` and implies ``B < C``
        - ``A < D`` means ``A < D`` and implies ``C < B``
        - ``B > C`` means ``C < B`` and implies ``A < D``
        - ``B < C`` means ``B < C`` and implies ``D < A``
        - ``B > D`` means ``D < B`` and implies ``A < C``
        - ``B < D`` means ``B < D`` and implies ``C < A``

        This fixes the case where ``B < C`` in ``A+B == C+D`` should infer
        ``D < A``.

        :param letters: Graph letters.
        :type letters: Iterable[str]
        :param lt_edges: Current LT edges.
        :type lt_edges: Set[Tuple[str, str]]
        :param swap_constraints: Swap constraints.
        :type swap_constraints: Sequence[Tuple[str, str, str, str]]
        :return: Augmented LT edges.
        :rtype: Set[Tuple[str, str]]
        """
        G = nx.DiGraph()

        for letter in sorted(set(letters)):
            G.add_node(letter)

        for u, v in lt_edges:
            if u != v:
                G.add_edge(u, v)

        changed = True

        while changed:
            changed = False
            desc = cls._descendants_map(G)

            for A, B, C, D in swap_constraints:
                rules = [
                    # A > C, i.e. C < A, implies B < D
                    ((C, A), (B, D)),
                    # A < C implies D < B
                    ((A, C), (D, B)),
                    # A > D, i.e. D < A, implies B < C
                    ((D, A), (B, C)),
                    # A < D implies C < B
                    ((A, D), (C, B)),
                    # B > C, i.e. C < B, implies A < D
                    ((C, B), (A, D)),
                    # B < C implies D < A
                    ((B, C), (D, A)),
                    # B > D, i.e. D < B, implies A < C
                    ((D, B), (A, C)),
                    # B < D implies C < A
                    ((B, D), (C, A)),
                ]

                for (known_u, known_v), (infer_u, infer_v) in rules:
                    known = known_v in desc.get(known_u, set())

                    if not known:
                        continue

                    if infer_u == infer_v:
                        continue

                    if not G.has_edge(infer_u, infer_v):
                        G.add_edge(infer_u, infer_v)
                        changed = True

        return set(G.edges())

    def add_edge(self, e: MassRelationEdge) -> None:
        """
        Add a relation edge if both endpoints belong to this builder.

        :param e: Mass relation edge.
        :type e: MassRelationEdge
        """
        if e.src in self.letters and e.dst in self.letters:
            self.edges.append(e)

    @classmethod
    def from_reactions(cls, reactions: Sequence[Any]) -> "MassRelationBuilder":
        """
        Build mass relations from reactions.

        Common species are cancelled before relation inference.

        Equal-coefficient residual single-to-single reactions are ignored here.

        :param reactions: Reaction objects with ``lhs`` and ``rhs`` terms.
        :type reactions: Sequence[Any]
        :return: Mass relation builder.
        :rtype: MassRelationBuilder
        """
        letters: Set[str] = set()

        for rx in reactions:
            for t in (*rx.lhs, *rx.rhs):
                letters.add(str(t.letter))

        builder = cls(letters)

        for rx in reactions:
            rxn_text = cls._reaction_to_str(rx)

            lhs_raw = cls._collapse_terms(rx.lhs)
            rhs_raw = cls._collapse_terms(rx.rhs)
            lhs, rhs = cls._cancel_counts(lhs_raw, rhs_raw)

            cancelled_text = (
                f"{cls._side_to_text(lhs)} == {cls._side_to_text(rhs)}"
            )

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
                    builder.swap_constraints.append((A, B, C, D))

            if len(lhs) == 1 and len(rhs) == 1:
                (aL, cL) = next(iter(lhs.items()))
                (aR, cR) = next(iter(rhs.items()))
                cL = int(cL)
                cR = int(cR)

                if cL != cR:
                    ratio = Fraction(cL, cR)
                    reason = (
                        f"residual single-to-single scale after cancellation: "
                        f"{cancelled_text}; m({aR}) = {ratio} * m({aL})"
                    )

                    builder.add_edge(
                        MassRelationEdge(
                            aL,
                            aR,
                            MassEdgeType.SCALE,
                            ratio=ratio,
                            reaction=rxn_text,
                            reason=reason,
                        )
                    )
                    builder.add_edge(
                        MassRelationEdge(
                            aR,
                            aL,
                            MassEdgeType.SCALE,
                            ratio=Fraction(cR, cL),
                            reaction=rxn_text,
                            reason=reason,
                        )
                    )

                    if ratio > 1:
                        builder.add_edge(
                            MassRelationEdge(
                                aL,
                                aR,
                                MassEdgeType.LT,
                                reaction=rxn_text,
                                reason=(
                                    f"scale ratio > 1 after cancellation: "
                                    f"m({aR}) = {ratio} * m({aL}), so {aL} < {aR}"
                                ),
                            )
                        )
                    elif ratio < 1:
                        builder.add_edge(
                            MassRelationEdge(
                                aR,
                                aL,
                                MassEdgeType.LT,
                                reaction=rxn_text,
                                reason=(
                                    f"scale ratio < 1 after cancellation: "
                                    f"m({aR}) = {ratio} * m({aL}), so {aR} < {aL}"
                                ),
                            )
                        )

            if len(rhs) == 1:
                (Y, cY) = next(iter(rhs.items()))

                if int(cY) == 1:
                    for X, cX in lhs.items():
                        if X == Y:
                            continue

                        if len(lhs) > 1 or int(cX) > 1:
                            builder.add_edge(
                                MassRelationEdge(
                                    X,
                                    Y,
                                    MassEdgeType.LT,
                                    reaction=rxn_text,
                                    reason=(
                                        f"{Y} is the single residual RHS after "
                                        f"cancellation: {cancelled_text}; "
                                        f"therefore {X} < {Y}"
                                    ),
                                )
                            )

            if len(lhs) == 1:
                (X, cX) = next(iter(lhs.items()))

                if int(cX) == 1:
                    for Y, cY in rhs.items():
                        if Y == X:
                            continue

                        if len(rhs) > 1 or int(cY) > 1:
                            builder.add_edge(
                                MassRelationEdge(
                                    Y,
                                    X,
                                    MassEdgeType.LT,
                                    reaction=rxn_text,
                                    reason=(
                                        f"{X} is the single residual LHS after "
                                        f"cancellation: {cancelled_text}; "
                                        f"therefore {Y} < {X}"
                                    ),
                                )
                            )

        return builder

    def to_poset(
        self,
        *,
        return_graph: bool = False,
        use_fallback_transitive_reduction: bool = False,
    ) -> Union[MassPoset, Tuple[MassPoset, nx.DiGraph]]:
        """
        Compile inferred mass relations into a :class:`MassPoset`.

        Important behavior:

        - No EQ classes are built.
        - No representative map is built.
        - ``MassPoset.lt_edges`` stores all inferred LT edges.
        - Swap-inferred LT edges are included in ``MassPoset.lt_edges``.
        - ``return_graph=True`` returns a reduced Hasse-style graph separately.

        :param return_graph: If ``True``, return the reduced graph too.
        :type return_graph: bool
        :param use_fallback_transitive_reduction: If ``True``, use fallback
            transitive reduction when NetworkX transitive reduction fails.
        :type use_fallback_transitive_reduction: bool
        :return: Mass poset, optionally with the reduced graph.
        :rtype: Union[MassPoset, Tuple[MassPoset, nx.DiGraph]]
        """
        lt_edges: Set[Tuple[str, str]] = set()

        scale_edges: List[Tuple[str, str, Fraction]] = []
        seen_scale: Set[Tuple[str, str, Fraction]] = set()

        for e in self.edges:
            u = e.src
            v = e.dst

            if u == v:
                continue

            if e.kind == MassEdgeType.LT:
                lt_edges.add((u, v))

            elif e.kind == MassEdgeType.SCALE and e.ratio is not None:
                ratio = e.ratio
                scale_key = (u, v, ratio)

                if scale_key not in seen_scale:
                    seen_scale.add(scale_key)
                    scale_edges.append(scale_key)

                if ratio > 1:
                    lt_edges.add((u, v))
                elif ratio < 1:
                    lt_edges.add((v, u))

        swap_constraints = sorted(set(self.swap_constraints))

        augmented_lt_edges = self._augment_lt_from_swap_constraints(
            self.letters,
            lt_edges,
            swap_constraints,
        )

        augmented_lt_edges = {
            (u, v)
            for u, v in augmented_lt_edges
            if u != v
        }

        G = nx.DiGraph()

        for letter in sorted(self.letters):
            G.add_node(letter)

        for u, v in augmented_lt_edges:
            G.add_edge(u, v)

        if nx.is_directed_acyclic_graph(G):
            try:
                TR = nx.algorithms.dag.transitive_reduction(G)  # type: ignore[attr-defined]
                out_graph = TR.copy()
            except Exception:
                if use_fallback_transitive_reduction:
                    reduced_lt = self._fallback_transitive_reduction(G)
                    out_graph = nx.DiGraph()
                    out_graph.add_nodes_from(G.nodes())
                    out_graph.add_edges_from(sorted(reduced_lt))
                else:
                    out_graph = G.copy()
        else:
            out_graph = G.copy()

        poset = MassPoset(
            lt_edges=augmented_lt_edges,
            scale_edges=scale_edges,
            swap_constraints=swap_constraints,
        )

        if return_graph:
            return poset, out_graph

        return poset

    def to_hasse(
        self,
        *,
        return_graph: bool = False,
        use_fallback_transitive_reduction: bool = False,
    ) -> Union[MassPoset, Tuple[MassPoset, nx.DiGraph]]:
        """
        Backward-compatible alias for :meth:`to_poset`.

        :param return_graph: If ``True``, return the reduced graph too.
        :type return_graph: bool
        :param use_fallback_transitive_reduction: If ``True``, use fallback
            transitive reduction when NetworkX transitive reduction fails.
        :type use_fallback_transitive_reduction: bool
        :return: Mass poset, optionally with the reduced graph.
        :rtype: Union[MassPoset, Tuple[MassPoset, nx.DiGraph]]
        """
        return self.to_poset(
            return_graph=return_graph,
            use_fallback_transitive_reduction=use_fallback_transitive_reduction,
        )

    def to_ascii(self) -> str:
        """
        Build a human-readable raw relation diagram.

        :return: Raw relation summary.
        :rtype: str
        """
        if not self.edges and not self.swap_constraints:
            return "Raw mass relations:\n  (no inferred mass relations)"

        lines: List[str] = ["Raw mass relations:"]

        for e in self.edges:
            if e.kind == MassEdgeType.LT:
                rel = "<"
            else:
                rel = f"-scale {e.ratio}->"

            reason = f"    [{e.reason}]" if e.reason else ""
            lines.append(f"  {e.src} {rel} {e.dst}{reason}")

        if self.swap_constraints:
            lines.append("Swap constraints:")
            for A, B, C, D in self.swap_constraints:
                lines.append(f"  {A} + {B} == {C} + {D}")

        return "\n".join(lines)

    def to_human_readable(self) -> str:
        """
        Alias for :meth:`to_ascii`.

        :return: Raw relation summary.
        :rtype: str
        """
        return self.to_ascii()

    def to_mermaid(self) -> str:
        """
        Build a Mermaid flowchart for raw relations.

        :return: Mermaid diagram.
        :rtype: str
        """
        if not self.letters:
            return "flowchart TD\n  empty[No inferred mass relations]"

        letters = sorted(self.letters)
        node_ids = {letter: f"N{i}" for i, letter in enumerate(letters, 1)}

        lines = ["flowchart TD"]

        for letter in letters:
            label = letter.replace('"', '\\"')
            lines.append(f'  {node_ids[letter]}["{label}"]')

        if not self.edges:
            lines.append("  empty[No inferred edges]")

        for e in self.edges:
            if e.src not in node_ids or e.dst not in node_ids:
                continue

            if e.kind == MassEdgeType.LT:
                label = "<"
            else:
                label = f"scale {e.ratio}"

            label = label.replace('"', '\\"')
            lines.append(f'  {node_ids[e.src]} -->|"{label}"| {node_ids[e.dst]}')

        return "\n".join(lines)

    def to_dict(self) -> Dict[str, object]:
        """
        Convert raw relations to a JSON-friendly dictionary.

        :return: Serializable raw relation summary.
        :rtype: Dict[str, object]
        """
        return {
            "letters": sorted(self.letters),
            "edge_count": len(self.edges),
            "edges": [
                {
                    "src": e.src,
                    "dst": e.dst,
                    "kind": e.kind.value,
                    "ratio": str(e.ratio) if e.ratio is not None else None,
                    "reaction": e.reaction,
                    "reason": e.reason,
                }
                for e in self.edges
            ],
            "swap_constraints": [
                list(item)
                for item in self.swap_constraints
            ],
            "ascii": self.to_ascii(),
            "mermaid": self.to_mermaid(),
        }