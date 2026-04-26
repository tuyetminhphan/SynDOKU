from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from .chem import exact_mass
from .model import Problem, ReactionSpec

logger = logging.getLogger("partialunk.partial_order")


@dataclass(frozen=True)
class OrderEdge:
    greater: str
    smaller: str
    reaction: str
    reason: str


@dataclass
class PartialOrderGraph:
    """Mass-based partial order inferred from reaction-side cardinality.

    This is deliberately conservative. After cancelling species that appear on
    both sides, it only adds edges when one residual side contains exactly one
    species. For example:

    C >> E + B  implies  C > E and C > B
    G + D >> H  implies  H > G and H > D

    For A+B>>C+D, no individual order is inferred.
    """

    edges: Tuple[OrderEdge, ...]

    @classmethod
    def from_problem(cls, problem: Problem) -> "PartialOrderGraph":
        edges: List[OrderEdge] = []
        for reaction in problem.reactions:
            edges.extend(cls._edges_from_reaction(reaction))
        # Unique while preserving order
        seen = set()
        unique: List[OrderEdge] = []
        for e in edges:
            key = (e.greater, e.smaller, e.reaction)
            if key not in seen and e.greater != e.smaller:
                seen.add(key)
                unique.append(e)
        return cls(tuple(unique))

    @staticmethod
    def _cancel_sides(lhs: Sequence[str], rhs: Sequence[str]) -> Tuple[List[str], List[str]]:
        lcnt = Counter(lhs)
        rcnt = Counter(rhs)
        for x in list(set(lcnt) & set(rcnt)):
            k = min(lcnt[x], rcnt[x])
            lcnt[x] -= k
            rcnt[x] -= k
            if lcnt[x] <= 0:
                del lcnt[x]
            if rcnt[x] <= 0:
                del rcnt[x]
        return list(lcnt.elements()), list(rcnt.elements())

    @classmethod
    def _edges_from_reaction(cls, reaction: ReactionSpec) -> List[OrderEdge]:
        lhs, rhs = cls._cancel_sides(reaction.lhs, reaction.rhs)
        edges: List[OrderEdge] = []
        # Single-species to single-species reactions are often isomerizations
        # or tautomerizations (same mass/formula), so they should not imply a
        # strict mass order.  Only infer > when a single residual species is
        # balanced against two or more residual species.
        if len(lhs) == 1 and len(rhs) > 1:
            g = lhs[0]
            for s in rhs:
                edges.append(OrderEdge(g, s, reaction.name, f"{g} is the single residual lhs in {reaction.text()}"))
        if len(rhs) == 1 and len(lhs) > 1:
            g = rhs[0]
            for s in lhs:
                edges.append(OrderEdge(g, s, reaction.name, f"{g} is the single residual rhs in {reaction.text()}"))
        return edges

    def degree(self, letter: str) -> int:
        return sum(letter in (e.greater, e.smaller) for e in self.edges)

    def to_dict(self) -> Dict[str, object]:
        return {
            "edge_count": len(self.edges),
            "edges": [
                {"greater": e.greater, "smaller": e.smaller, "reaction": e.reaction, "reason": e.reason}
                for e in self.edges
            ],
            "ascii": self.to_ascii(),
            "mermaid": self.to_mermaid(),
        }

    def to_ascii(self) -> str:
        """Human-readable diagram of inferred mass-order edges."""
        if not self.edges:
            return "(no inferred partial-order edges)"
        lines = ["Inferred mass partial order:"]
        for e in self.edges:
            lines.append(f"  {e.greater} > {e.smaller}    [{e.reaction}: {e.reason}]")
        return "\n".join(lines)

    def to_mermaid(self) -> str:
        """Mermaid diagram for notebooks/markdown logs."""
        if not self.edges:
            return "flowchart TD\n  empty[No inferred partial-order edges]"
        lines = ["flowchart TD"]
        for i, e in enumerate(self.edges, 1):
            lines.append(f"  {e.greater} -->|>| {e.smaller}")
            lines.append(f"  classDef edge{i} fill:#fff,stroke:#333;")
        return "\n".join(lines)


class PartialOrderPruner:
    """Arc-consistency pruner for the inferred mass partial order."""

    def __init__(self, graph: PartialOrderGraph, epsilon: float = 1.0e-6):
        self.graph = graph
        self.epsilon = epsilon


    def validate_assigned(self, assignment: Mapping[str, str]) -> Tuple[bool, List[Dict[str, object]]]:
        """Validate partial-order edges against concrete assigned endpoints only.

        This mode is safe when ``allow_generated=True`` because unassigned
        domains may later grow through rule-generated molecules. Aggressive
        arc-consistency over current domains can otherwise delete a pool
        molecule merely because its future generated support is not present yet.
        """
        events: List[Dict[str, object]] = []
        for edge in self.graph.edges:
            if edge.greater not in assignment or edge.smaller not in assignment:
                continue
            gv = assignment[edge.greater]
            sv = assignment[edge.smaller]
            if not (exact_mass(gv) > exact_mass(sv) + self.epsilon):
                events.append(
                    {
                        "edge": (edge.greater, edge.smaller),
                        "reaction": edge.reaction,
                        "reason": edge.reason,
                        "greater_value": gv,
                        "smaller_value": sv,
                        "greater_mass": exact_mass(gv),
                        "smaller_mass": exact_mass(sv),
                    }
                )
                return False, events
        return True, events

    def prune(self, domains: Dict[str, Set[str]]) -> Tuple[bool, bool, List[Dict[str, object]]]:
        changed = False
        events: List[Dict[str, object]] = []

        for edge in self.graph.edges:
            if edge.greater not in domains or edge.smaller not in domains:
                continue
            gd = domains[edge.greater]
            sd = domains[edge.smaller]

            g_supported = {
                gv for gv in gd
                if any(exact_mass(gv) > exact_mass(sv) + self.epsilon for sv in sd)
            }
            s_supported = {
                sv for sv in sd
                if any(exact_mass(gv) > exact_mass(sv) + self.epsilon for gv in gd)
            }

            if not g_supported or not s_supported:
                events.append(
                    {
                        "edge": (edge.greater, edge.smaller),
                        "reaction": edge.reaction,
                        "reason": edge.reason,
                        "greater_before": len(gd),
                        "smaller_before": len(sd),
                        "greater_after": len(g_supported),
                        "smaller_after": len(s_supported),
                    }
                )
                return False, changed, events

            if g_supported != gd:
                events.append(
                    {
                        "edge": (edge.greater, edge.smaller),
                        "reaction": edge.reaction,
                        "letter": edge.greater,
                        "removed": sorted(gd - g_supported),
                        "reason": edge.reason,
                    }
                )
                domains[edge.greater] = g_supported
                changed = True
            if s_supported != sd:
                events.append(
                    {
                        "edge": (edge.greater, edge.smaller),
                        "reaction": edge.reaction,
                        "letter": edge.smaller,
                        "removed": sorted(sd - s_supported),
                        "reason": edge.reason,
                    }
                )
                domains[edge.smaller] = s_supported
                changed = True

        return True, changed, events
