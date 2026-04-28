from __future__ import annotations

"""Species orbit utilities for PartialUnk.

The preferred implementation uses SynKit's CRN canonicalization/orbit engine
when SynKit is available.  A small NetworkX fallback is provided so the
standalone repository remains runnable in notebooks and tests.

The solver uses these orbits in two ways:

1. output collapse: equivalent complete solutions are reported once;
2. optional search symmetry breaking: for two-member species orbits the solver
   enforces a deterministic lexical order on assigned molecule labels.

Why only two-member orbits by default?
-------------------------------------
An orbit tells us which nodes can be mapped to each other, but it does not
describe the full automorphism group.  For an orbit of size two, the non-trivial
automorphism necessarily swaps the two members, so a pairwise lexical breaker is
safe.  For larger orbits, full lex-leader symmetry breaking requires generators
or explicit automorphism permutations.  PartialUnk therefore collapses larger
orbits at output time but does not prune them during search unless the user
explicitly increases ``orbit_breaking_max_orbit_size``.
"""

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .model import Problem

logger = logging.getLogger("partialunk.symmetry")


def _species_names_from_reactions(reaction_strings: Iterable[str]) -> Set[str]:
    species_names: Set[str] = set()
    for rxn in reaction_strings:
        lhs, rhs = rxn.split(">>", 1)
        for side in (lhs, rhs):
            for token in side.split("+"):
                token = token.strip()
                if token:
                    species_names.add(token)
    return species_names


def _clean_label(label: Any) -> str:
    """Convert labels such as ``species:AE`` or ``('species','AE')`` to ``AE``."""
    if isinstance(label, tuple) and len(label) >= 2:
        if str(label[0]).lower() in {"species", "compound", "molecule"}:
            return str(label[1])

    label = str(label)
    for prefix in ("species:", "compound:", "molecule:"):
        if label.lower().startswith(prefix):
            return label.split(":", 1)[1]
    return label


def _is_rule_label(label: Any) -> bool:
    label = str(label)
    return ">>" in label or "->" in label


def species_orbit_synkit(
    reaction_strings: Iterable[str],
    *,
    max_count: int = 10000,
    timeout_sec: Optional[float] = 20.0,
    include_singletons: bool = True,
    config: Optional[Any] = None,
) -> List[Set[str]]:
    """Compute exact species automorphism orbits through SynKit.

    This function mirrors the SynKit-based helper you provided.  It is kept in
    a separate function so importing PartialUnk does not require SynKit.
    """
    from synkit.CRN.Structure import SynCRN
    from synkit.CRN.Symmetry.canon import CRNCanonicalizer
    from synkit.CRN.Symmetry._common import SymmetryConfig

    reaction_strings = list(reaction_strings)
    syn = SynCRN.from_reaction_strings(reaction_strings)
    canon_obj = CRNCanonicalizer(
        syn,
        config=config or SymmetryConfig.topological(),
    )

    raw_orbits = canon_obj.orbits(
        max_count=max_count,
        timeout_sec=timeout_sec,
    )

    species_names = _species_names_from_reactions(reaction_strings)

    def get_engine_label_map() -> Dict[Any, Any]:
        engine = canon_obj.engine
        for attr in (
            "label_map",
            "node_label_map",
            "node_to_label",
            "node_to_original",
            "original_node_map",
            "_label_map",
            "_node_label_map",
            "_node_to_original",
        ):
            mapping = getattr(engine, attr, None)
            if isinstance(mapping, dict):
                return mapping
        return {}

    engine_label_map = get_engine_label_map()

    node_to_species: Dict[Any, str] = {}
    for node, data in canon_obj.G.nodes(data=True):
        candidate_labels: List[Any] = []

        if node in engine_label_map:
            candidate_labels.append(engine_label_map[node])

        for key in (
            "original_label",
            "original_node",
            "source_label",
            "source_node",
            "label",
            "name",
            "symbol",
            "smiles",
        ):
            if key in data:
                candidate_labels.append(data[key])

        candidate_labels.append(node)

        for label in candidate_labels:
            cleaned = _clean_label(label)
            if cleaned in species_names and not _is_rule_label(cleaned):
                node_to_species[node] = cleaned
                break

    species_orbits: List[Set[str]] = []
    for orbit in raw_orbits:
        labeled_orbit = {node_to_species[node] for node in orbit if node in node_to_species}
        if not include_singletons and len(labeled_orbit) <= 1:
            continue
        if labeled_orbit:
            species_orbits.append(labeled_orbit)

    return species_orbits


def species_orbit_networkx(
    reaction_strings: Iterable[str],
    *,
    max_count: int = 10000,
    timeout_sec: Optional[float] = 20.0,
    include_singletons: bool = True,
) -> List[Set[str]]:
    """Compute species orbits with a small NetworkX colored-graph fallback."""
    import networkx as nx
    from networkx.algorithms import isomorphism as iso

    reaction_strings = list(reaction_strings)
    species_names = _species_names_from_reactions(reaction_strings)

    G = nx.Graph()
    for s in species_names:
        G.add_node(("species", s), kind="species")

    for idx, rxn in enumerate(reaction_strings):
        lhs, rhs = rxn.split(">>", 1)
        lhs_tokens = tuple(x.strip() for x in lhs.split("+") if x.strip())
        rhs_tokens = tuple(x.strip() for x in rhs.split("+") if x.strip())
        rnode = ("reaction", idx)
        # Keep arity as node color to avoid swapping reactions with different
        # side sizes when edge-role information alone is insufficient.
        G.add_node(rnode, kind=f"reaction:{len(lhs_tokens)}>{len(rhs_tokens)}")
        for s in lhs_tokens:
            G.add_edge(("species", s), rnode, role="lhs")
        for s in rhs_tokens:
            G.add_edge(("species", s), rnode, role="rhs")

    node_match = iso.categorical_node_match("kind", "")
    edge_match = iso.categorical_edge_match("role", "")
    matcher = iso.GraphMatcher(G, G, node_match=node_match, edge_match=edge_match)

    species_nodes = [("species", s) for s in species_names]
    orbit_map: Dict[Tuple[str, str], Set[Tuple[str, str]]] = {n: {n} for n in species_nodes}

    start = time.monotonic()
    count = 0
    timed_out = False

    for mapping in matcher.isomorphisms_iter():
        count += 1
        for node in species_nodes:
            image = mapping.get(node)
            if image in orbit_map:
                orbit_map[node].add(image)
        if count >= max_count:
            break
        if timeout_sec is not None and (time.monotonic() - start) >= timeout_sec:
            timed_out = True
            break

    if timed_out:
        logger.warning("NetworkX orbit enumeration timed out after %.2fs", time.monotonic() - start)
    elif count >= max_count:
        logger.warning("NetworkX orbit enumeration stopped at max_count=%d", max_count)

    # Merge connected orbit-map sets into true orbit classes.
    seen: Set[Tuple[str, str]] = set()
    orbits: List[Set[str]] = []

    for node in species_nodes:
        if node in seen:
            continue
        stack = [node]
        comp: Set[Tuple[str, str]] = set()
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp.add(u)
            for v in orbit_map.get(u, {u}):
                if v not in comp:
                    stack.append(v)
            # Symmetric closure
            for w, imgs in orbit_map.items():
                if u in imgs and w not in comp:
                    stack.append(w)
        seen |= comp
        labeled = {n[1] for n in comp if n[0] == "species"}
        if labeled and (include_singletons or len(labeled) > 1):
            orbits.append(labeled)

    # Stable output: large/nontrivial classes first, then lexical.
    return sorted(orbits, key=lambda o: (-len(o), tuple(sorted(o))))


def species_orbit(
    reaction_strings: Iterable[str],
    *,
    max_count: int = 10000,
    timeout_sec: Optional[float] = 20.0,
    include_singletons: bool = True,
    backend: str = "auto",
    config: Optional[Any] = None,
) -> List[Set[str]]:
    """Compute species orbit classes.

    Parameters
    ----------
    backend:
        ``"auto"`` tries SynKit first, then NetworkX, then singleton orbits.
        ``"synkit"`` requires SynKit.
        ``"networkx"`` requires NetworkX.
        ``"none"`` returns singleton orbits.
    """
    reaction_strings = list(reaction_strings)
    species_names = sorted(_species_names_from_reactions(reaction_strings))

    if backend == "none":
        return [{s} for s in species_names] if include_singletons else []

    errors: List[str] = []

    if backend in {"auto", "synkit"}:
        try:
            orbits = species_orbit_synkit(
                reaction_strings,
                max_count=max_count,
                timeout_sec=timeout_sec,
                include_singletons=include_singletons,
                config=config,
            )
            logger.info("species orbits computed with SynKit: %d classes", len(orbits))
            return orbits
        except Exception as exc:
            errors.append(f"synkit: {type(exc).__name__}: {exc}")
            if backend == "synkit":
                raise
            logger.debug("SynKit orbit computation unavailable: %s", exc)

    if backend in {"auto", "networkx"}:
        try:
            orbits = species_orbit_networkx(
                reaction_strings,
                max_count=max_count,
                timeout_sec=timeout_sec,
                include_singletons=include_singletons,
            )
            logger.info("species orbits computed with NetworkX: %d classes", len(orbits))
            return orbits
        except Exception as exc:
            errors.append(f"networkx: {type(exc).__name__}: {exc}")
            if backend == "networkx":
                raise
            logger.debug("NetworkX orbit computation unavailable: %s", exc)

    logger.warning("falling back to singleton species orbits; errors=%s", errors)
    return [{s} for s in species_names] if include_singletons else []


@dataclass(frozen=True)
class SpeciesOrbitSystem:
    """Stable representation of species orbit classes."""

    orbits: Tuple[Tuple[str, ...], ...]
    method: str = "unknown"
    enabled: bool = True

    @classmethod
    def from_problem(
        cls,
        problem: Problem,
        *,
        backend: str = "auto",
        max_count: int = 10000,
        timeout_sec: Optional[float] = 20.0,
        include_singletons: bool = True,
    ) -> "SpeciesOrbitSystem":
        if backend == "none":
            return cls.singleton(problem.species, method="disabled", include_singletons=include_singletons)

        reaction_strings = [r.text() for r in problem.reactions]
        raw = species_orbit(
            reaction_strings,
            max_count=max_count,
            timeout_sec=timeout_sec,
            include_singletons=include_singletons,
            backend=backend,
        )

        covered: Set[str] = set()
        normalized: List[Tuple[str, ...]] = []
        for orbit in raw:
            cleaned = tuple(sorted(set(orbit) & set(problem.species)))
            if not cleaned:
                continue
            normalized.append(cleaned)
            covered.update(cleaned)

        if include_singletons:
            for s in problem.species:
                if s not in covered:
                    normalized.append((s,))

        # Stable order in the same general order as Problem.species.
        species_rank = {s: i for i, s in enumerate(problem.species)}
        normalized = sorted(
            set(normalized),
            key=lambda o: (min(species_rank.get(x, 10**9) for x in o), len(o), o),
        )

        return cls(tuple(normalized), method=backend, enabled=True)

    @classmethod
    def singleton(
        cls,
        species: Sequence[str],
        *,
        method: str = "singleton",
        include_singletons: bool = True,
    ) -> "SpeciesOrbitSystem":
        orbits = tuple((s,) for s in species) if include_singletons else tuple()
        return cls(orbits, method=method, enabled=False)

    @property
    def nontrivial_orbits(self) -> Tuple[Tuple[str, ...], ...]:
        return tuple(o for o in self.orbits if len(o) > 1)

    def orbit_of(self, letter: str) -> Tuple[str, ...]:
        for orbit in self.orbits:
            if letter in orbit:
                return orbit
        return (letter,)

    def representative(self, letter: str) -> str:
        return self.orbit_of(letter)[0]

    def previous_in_orbit(self, letter: str, max_orbit_size: int = 2) -> Optional[str]:
        orbit = self.orbit_of(letter)
        if len(orbit) <= 1 or len(orbit) > max_orbit_size:
            return None
        idx = orbit.index(letter)
        if idx == 0:
            return None
        return orbit[idx - 1]

    def next_in_orbit(self, letter: str, max_orbit_size: int = 2) -> Optional[str]:
        orbit = self.orbit_of(letter)
        if len(orbit) <= 1 or len(orbit) > max_orbit_size:
            return None
        idx = orbit.index(letter)
        if idx + 1 >= len(orbit):
            return None
        return orbit[idx + 1]

    def breaker_pairs(self, max_orbit_size: int = 2) -> Tuple[Tuple[str, str], ...]:
        pairs: List[Tuple[str, str]] = []
        for orbit in self.orbits:
            if 1 < len(orbit) <= max_orbit_size:
                pairs.extend((orbit[i], orbit[i + 1]) for i in range(len(orbit) - 1))
        return tuple(pairs)

    def canonical_solution_key(self, solution: Mapping[str, str]) -> Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...]:
        """Canonical key under independent value sorting within each orbit."""
        parts: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = []
        covered: Set[str] = set()
        for orbit in self.orbits:
            vals = tuple(sorted(solution[x] for x in orbit if x in solution))
            parts.append((orbit, vals))
            covered.update(orbit)
        for letter in sorted(set(solution) - covered):
            parts.append(((letter,), (solution[letter],)))
        return tuple(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "method": self.method,
            "orbit_count": len(self.orbits),
            "nontrivial_orbit_count": len(self.nontrivial_orbits),
            "orbits": [list(o) for o in self.orbits],
            "nontrivial_orbits": [list(o) for o in self.nontrivial_orbits],
        }

    def to_ascii(self) -> str:
        if not self.orbits:
            return "(no species orbit information)"
        lines = ["Species orbit classes:"]
        for i, orbit in enumerate(self.orbits, 1):
            marker = "*" if len(orbit) > 1 else " "
            lines.append(f"  {marker} O{i}: {{{', '.join(orbit)}}}")
        return "\n".join(lines)
