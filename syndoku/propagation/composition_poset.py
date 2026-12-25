"""Partial-order indexes for elemental-composition propagation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import networkx as nx


Vector = Tuple[int, ...]


def _strict_subset(left: Vector, right: Vector) -> bool:
    """Return whether ``left`` is a strict componentwise subset of ``right``."""
    return left != right and all(a <= b for a, b in zip(left, right))


@dataclass
class CompositionPoset:
    """Precomputed composition-subset order for a candidate molecule pool.

    Nodes are unique atomic-composition vectors.  Consequently, structural
    isomers occupy one node and are expanded back to candidate identifiers only
    when a domain is filtered.  ``dag_edges`` stores the Hasse diagram, while
    predecessor and successor masks store its transitive closure for pruning.
    """

    element_order: Tuple[str, ...]
    vectors: Tuple[Vector, ...]
    candidate_to_node: Dict[str, int]
    node_to_candidates: Tuple[Tuple[str, ...], ...]
    exact_node: Dict[Vector, int]
    dag_edges: Tuple[Tuple[int, int], ...]
    predecessor_masks: Tuple[int, ...]
    successor_masks: Tuple[int, ...]
    _below_cache: Dict[Tuple[int, Vector], int] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        formula_counts: Mapping[str, Mapping[str, int]],
        element_order: Sequence[str],
    ) -> "CompositionPoset":
        """
        Build a partial order over candidate elemental compositions.

        :param formula_counts: Element counts keyed by candidate identifier.
        :param element_order: Element order used to build composition vectors.
        :return: Composition nodes and their partial-order relationships.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.propagation.composition_poset import CompositionPoset
            >>> poset = CompositionPoset.build(
            ...     {"H2": {"H": 2}, "H4": {"H": 4}},
            ...     element_order=("H",),
            ... )
            >>> poset.dag_edges
            ((0, 1),)
        """
        elements = tuple(str(x) for x in element_order)
        by_vector: Dict[Vector, List[str]] = {}

        for candidate, counts in formula_counts.items():
            vector = tuple(int(counts.get(element, 0)) for element in elements)
            by_vector.setdefault(vector, []).append(str(candidate))

        vectors = tuple(sorted(by_vector))
        exact_node = {vector: idx for idx, vector in enumerate(vectors)}
        node_to_candidates = tuple(
            tuple(sorted(by_vector[vector])) for vector in vectors
        )
        candidate_to_node = {
            candidate: node
            for node, candidates in enumerate(node_to_candidates)
            for candidate in candidates
        }

        full = nx.DiGraph()
        full.add_nodes_from(range(len(vectors)))

        predecessor_masks = [0] * len(vectors)
        successor_masks = [0] * len(vectors)

        for lower, lower_vector in enumerate(vectors):
            for upper, upper_vector in enumerate(vectors):
                if _strict_subset(lower_vector, upper_vector):
                    full.add_edge(lower, upper)
                    successor_masks[lower] |= 1 << upper
                    predecessor_masks[upper] |= 1 << lower

        reduced = nx.algorithms.dag.transitive_reduction(full)

        return cls(
            element_order=elements,
            vectors=vectors,
            candidate_to_node=candidate_to_node,
            node_to_candidates=node_to_candidates,
            exact_node=exact_node,
            dag_edges=tuple(sorted((int(u), int(v)) for u, v in reduced.edges())),
            predecessor_masks=tuple(predecessor_masks),
            successor_masks=tuple(successor_masks),
        )

    @property
    def all_nodes_mask(self) -> int:
        """
        Return the bit mask containing every composition node.

        :return: The bit mask containing every composition node.

        **Example**

        .. code-block:: python

            poset = CompositionPoset.build(
                {"H2": {"H": 2}, "H4": {"H": 4}}, element_order=("H",)
            )
            mask = poset.all_nodes_mask
        """
        return (1 << len(self.vectors)) - 1

    def vector_from_counts(self, counts: Mapping[str, int]) -> Vector:
        """
        Pack element counts into the configured element order.

        :param counts: Atom counts keyed by element symbol.
        :return: Composition tuple in the configured element order.

        **Example**

        .. code-block:: python

            vector = poset.vector_from_counts({"H": 2})
        """
        return tuple(int(counts.get(element, 0)) for element in self.element_order)

    def nodes_for_candidates(self, candidates: Iterable[str]) -> int:
        """
        Return the node mask for the given candidate identifiers.

        :param candidates: Candidate identifiers to inspect.
        :return: The node mask for the given candidate identifiers.

        **Example**

        .. code-block:: python

            nodes = poset.nodes_for_candidates(["H2"])
        """
        mask = 0
        for candidate in candidates:
            node = self.candidate_to_node.get(str(candidate))
            if node is not None:
                mask |= 1 << node
        return mask

    def candidates_in_nodes(self, candidates: Iterable[str], nodes: int) -> List[str]:
        """
        Keep candidates that belong to one of the selected nodes.

        :param candidates: Candidate identifiers to inspect.
        :param nodes: Bit mask identifying composition nodes.
        :return: Candidates represented by the requested nodes.

        **Example**

        .. code-block:: python

            nodes = poset.nodes_for_candidates(["H4"])
            candidates = poset.candidates_in_nodes(["H2", "H4"], nodes)
        """
        return [
            str(candidate)
            for candidate in candidates
            if (
                (node := self.candidate_to_node.get(str(candidate))) is not None
                and nodes & (1 << node)
            )
        ]

    @staticmethod
    def _union_masks(nodes: int, masks: Sequence[int]) -> int:
        result = 0
        remaining = int(nodes)
        while remaining:
            bit = remaining & -remaining
            result |= int(masks[bit.bit_length() - 1])
            remaining ^= bit
        return result

    def predecessors_of(self, nodes: int) -> int:
        """
        Find compositions dominated by the selected nodes.

        :param nodes: Bit mask identifying composition nodes.
        :return: Bit mask of nodes dominated by the selected compositions.

        **Example**

        .. code-block:: python

            nodes = poset.nodes_for_candidates(["H4"])
            smaller = poset.predecessors_of(nodes)
        """
        return self._union_masks(nodes, self.predecessor_masks)

    def successors_of(self, nodes: int) -> int:
        """
        Find compositions that dominate the selected nodes.

        :param nodes: Bit mask identifying composition nodes.
        :return: Bit mask of nodes that dominate the selected compositions.

        **Example**

        .. code-block:: python

            nodes = poset.nodes_for_candidates(["H2"])
            larger = poset.successors_of(nodes)
        """
        return self._union_masks(nodes, self.successor_masks)

    def nodes_strictly_below(
        self, counts: Mapping[str, int], coefficient: int = 1
    ) -> int:
        """
        Return candidate nodes whose scaled vector is strictly below ``counts``.

        :param counts: Atom counts keyed by element symbol.
        :param coefficient: Stoichiometric coefficient used to scale candidate compositions.
        :return: Candidate nodes whose scaled vector is strictly below ``counts``.

        **Example**

        .. code-block:: python

            nodes = poset.nodes_strictly_below({"H": 4})
        """
        target = self.vector_from_counts(counts)
        coeff = int(coefficient)
        cache_key = (coeff, target)
        cached = self._below_cache.get(cache_key)
        if cached is not None:
            return cached

        if coeff == 1 and target in self.exact_node:
            result = self.predecessor_masks[self.exact_node[target]]
        else:
            result = 0
            for node, vector in enumerate(self.vectors):
                scaled = tuple(coeff * value for value in vector)
                if _strict_subset(scaled, target):
                    result |= 1 << node

        self._below_cache[cache_key] = result
        return result


class CompositionPosetPruner:
    """Apply compositional pruning to partial and general reactions.

    The specialized subset-DAG rules handle single-complex, semi-assigned, and
    almost-assigned reactions.  A general bounds-consistency pass additionally
    handles reactions with several unresolved entities on both sides without
    enumerating complete formula sums.
    """

    def __init__(
        self, poset: CompositionPoset, *, unknown_token: str = "__UNKNOWN__"
    ) -> None:
        self.poset = poset
        self.unknown_token = str(unknown_token)
        self._reaction_terms_cache: Dict[
            Any,
            Tuple[Dict[str, int], Dict[str, int]],
        ] = {}

    @staticmethod
    def _collapse(terms: Iterable[Any]) -> Dict[str, int]:
        result: Dict[str, int] = Counter()
        for term in terms:
            result[str(term.entity_label)] += int(term.coeff)
        return dict(result)

    @classmethod
    def _cancel_sides(
        cls,
        reaction: Any,
    ) -> Tuple[Dict[str, int], Dict[str, int]]:
        lhs = cls._collapse(reaction.lhs)
        rhs = cls._collapse(reaction.rhs)
        for entity_label in set(lhs) & set(rhs):
            common = min(lhs[entity_label], rhs[entity_label])
            lhs[entity_label] -= common
            rhs[entity_label] -= common
            if lhs[entity_label] == 0:
                del lhs[entity_label]
            if rhs[entity_label] == 0:
                del rhs[entity_label]
        return lhs, rhs

    @staticmethod
    def _add_scaled(
        total: List[int],
        vector: Vector,
        coefficient: int,
    ) -> None:
        for idx, value in enumerate(vector):
            total[idx] += int(coefficient) * int(value)

    def _assigned_sum(
        self,
        terms: Mapping[str, int],
        assigned: Mapping[str, str],
    ) -> Optional[Vector]:
        total = [0] * len(self.poset.element_order)
        for entity_label, coefficient in terms.items():
            if entity_label not in assigned:
                continue
            node = self.poset.candidate_to_node.get(str(assigned[entity_label]))
            if node is None:
                return None
            self._add_scaled(total, self.poset.vectors[node], coefficient)
        return tuple(total)

    @staticmethod
    def _subtract(left: Vector, right: Vector) -> Vector:
        return tuple(a - b for a, b in zip(left, right))

    def prune(  # noqa: C901
        self,
        reaction: Any,
        *,
        working: Mapping[str, Sequence[str]],
        assigned: Mapping[str, str],
    ) -> Tuple[Dict[str, List[str]], bool]:
        """
        Propagate composition bounds through a single reaction.

        :param reaction: Reaction to process.
        :param working: Current candidate domains for the reaction.
        :param assigned: Current assignment of candidate IDs to abstract entity labels.
        :return: Updated domains and a flag indicating a contradiction.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.chem.reaction import Reaction
            >>> from syndoku.propagation.composition_poset import CompositionPoset
            >>> from syndoku.propagation.composition_poset import CompositionPosetPruner
            >>> poset = CompositionPoset.build({"H2": {"H": 2}, "H4": {"H": 4}}, ("H",))
            >>> pruner = CompositionPosetPruner(poset)
            >>> reaction = Reaction.parse("2A>>B")
            >>> working = {"A": ["H2"], "B": ["H2", "H4"]}
            >>> pruner.prune(reaction, working=working, assigned={"A": "H2"})
            ({'B': ['H4']}, False)
        """
        cached_terms = self._reaction_terms_cache.get(reaction)
        if cached_terms is None:
            cached_terms = self._cancel_sides(reaction)
            self._reaction_terms_cache[reaction] = cached_terms

        lhs, rhs = cached_terms
        if not lhs or not rhs:
            return {}, False

        all_entity_labels = set(lhs) | set(rhs)
        assigned_known = {
            str(entity_label): str(candidate)
            for entity_label, candidate in assigned.items()
            if (str(entity_label) in all_entity_labels and str(candidate) != self.unknown_token)
        }
        current = {label: list(working.get(label, ())) for label in all_entity_labels}
        updates: Dict[str, List[str]] = {}
        bounds_cache: Dict[str, Optional[Tuple[Vector, Vector]]] = {}

        def apply_nodes(entity_label: str, allowed_nodes: int) -> bool:
            old = current.get(entity_label, [])
            if self.unknown_token in old:
                # An unconstrained generated molecule may provide support.
                return False
            new = self.poset.candidates_in_nodes(old, allowed_nodes)
            if len(new) < len(old):
                current[entity_label] = new
                updates[entity_label] = new
                bounds_cache.pop(str(entity_label), None)
                return True
            return False

        # Rule 1: an almost-assigned reaction determines the final formula.
        unresolved = sorted(all_entity_labels - set(assigned_known))
        if len(unresolved) == 1:
            missing = unresolved[0]
            lhs_sum = self._assigned_sum(lhs, assigned_known)
            rhs_sum = self._assigned_sum(rhs, assigned_known)
            if lhs_sum is not None and rhs_sum is not None:
                if missing in lhs:
                    residual = self._subtract(rhs_sum, lhs_sum)
                    coefficient = lhs[missing]
                else:
                    residual = self._subtract(lhs_sum, rhs_sum)
                    coefficient = rhs[missing]

                if any(value < 0 for value in residual) or any(
                    value % coefficient for value in residual
                ):
                    return updates, True

                target = tuple(value // coefficient for value in residual)
                node = self.poset.exact_node.get(target)
                allowed = 0 if node is None else 1 << node
                apply_nodes(missing, allowed)
                return updates, not current.get(missing, [])

        # Rule 2: a fully assigned complex bounds every remaining contribution
        # on the other complex by the residual composition.
        for fixed, open_side in ((lhs, rhs), (rhs, lhs)):
            if not fixed or not all(entity_label in assigned_known for entity_label in fixed):
                continue
            open_unresolved = [
                entity_label for entity_label in open_side if entity_label not in assigned_known
            ]
            if len(open_unresolved) < 2:
                continue
            fixed_sum = self._assigned_sum(fixed, assigned_known)
            open_known_sum = self._assigned_sum(open_side, assigned_known)
            if fixed_sum is None or open_known_sum is None:
                continue
            residual = self._subtract(fixed_sum, open_known_sum)
            if any(value < 0 for value in residual):
                return updates, True
            residual_counts = dict(zip(self.poset.element_order, residual))
            for entity_label in open_unresolved:
                allowed = self.poset.nodes_strictly_below(
                    residual_counts,
                    coefficient=open_side[entity_label],
                )
                apply_nodes(entity_label, allowed)
                if not current.get(entity_label, []):
                    return updates, True

        # Rule 3, strengthened to arc consistency: for a unit-coefficient
        # single-entities complex, every molecule on the many side is a strict
        # composition subset of the molecule on the single side.
        for whole_side, part_side in ((lhs, rhs), (rhs, lhs)):
            if len(whole_side) != 1 or sum(part_side.values()) < 2:
                continue
            whole, whole_coefficient = next(iter(whole_side.items()))
            if whole_coefficient != 1:
                continue

            whole_values = current.get(whole, [])
            whole_has_unknown = self.unknown_token in whole_values
            whole_nodes = self.poset.nodes_for_candidates(whole_values)

            if not whole_has_unknown:
                allowed_parts = self.poset.predecessors_of(whole_nodes)
                for part in part_side:
                    apply_nodes(part, allowed_parts)
                    if not current.get(part, []):
                        return updates, True

            allowed_whole = self.poset.all_nodes_mask
            for part in part_side:
                part_values = current.get(part, [])
                if self.unknown_token in part_values:
                    continue
                part_nodes = self.poset.nodes_for_candidates(part_values)
                allowed_whole &= self.poset.successors_of(part_nodes)
            apply_nodes(whole, allowed_whole)
            if not current.get(whole, []):
                return updates, True

        # Rule 4: transfer strict composition relations across a 2+2 balance.
        #
        # In A + B = C + D, A > C implies B < D (and symmetrically for
        # every cross-side pairing). A relation is considered known when every
        # composition still present in the lower domain is a strict subset of
        # every composition in the upper domain. Singleton assigned domains
        # are the common case.
        def guaranteed_strict_subset(lower: str, upper: str) -> bool:
            lower_values = current.get(lower, [])
            upper_values = current.get(upper, [])
            if (
                not lower_values
                or not upper_values
                or self.unknown_token in lower_values
                or self.unknown_token in upper_values
            ):
                return False

            lower_nodes = self.poset.nodes_for_candidates(lower_values)
            upper_nodes = self.poset.nodes_for_candidates(upper_values)
            if not lower_nodes or not upper_nodes:
                return False

            common_successors = self.poset.all_nodes_mask
            remaining = lower_nodes
            while remaining:
                bit = remaining & -remaining
                node = bit.bit_length() - 1
                common_successors &= self.poset.successor_masks[node]
                remaining ^= bit

            return (upper_nodes & ~common_successors) == 0

        def enforce_strict_subset(lower: str, upper: str) -> bool:
            lower_values = current.get(lower, [])
            upper_values = current.get(upper, [])
            if (
                not lower_values
                or not upper_values
                or self.unknown_token in lower_values
                or self.unknown_token in upper_values
            ):
                return False

            upper_nodes = self.poset.nodes_for_candidates(upper_values)
            apply_nodes(lower, self.poset.predecessors_of(upper_nodes))
            if not current.get(lower, []):
                return True

            lower_nodes = self.poset.nodes_for_candidates(current[lower])
            apply_nodes(upper, self.poset.successors_of(lower_nodes))
            return not current.get(upper, [])

        if (
            len(lhs) == 2
            and len(rhs) == 2
            and all(coefficient == 1 for coefficient in (*lhs.values(), *rhs.values()))
        ):
            lhs_entity_labels = tuple(lhs)
            rhs_entity_labels = tuple(rhs)

            for lhs_idx, left in enumerate(lhs_entity_labels):
                other_left = lhs_entity_labels[1 - lhs_idx]
                for rhs_idx, right in enumerate(rhs_entity_labels):
                    other_right = rhs_entity_labels[1 - rhs_idx]

                    if guaranteed_strict_subset(right, left):
                        if enforce_strict_subset(other_left, other_right):
                            return updates, True

                    if guaranteed_strict_subset(left, right):
                        if enforce_strict_subset(other_right, other_left):
                            return updates, True

        # Rule 5: general element-wise bounds consistency.
        #
        # For every candidate of every entity, fix that candidate and compute
        # the minimum/maximum possible atom count for each element on its side.
        # If any element interval is disjoint from the opposite-side interval,
        # the candidate cannot participate in an atom-balanced assignment.
        #
        # Element intervals deliberately ignore correlations between elements,
        # so this is a sound necessary condition rather than exhaustive formula
        # enumeration. Unknown or non-pool values disable the affected check.
        def domain_bounds(entity_label: str) -> Optional[Tuple[Vector, Vector]]:
            if entity_label in bounds_cache:
                return bounds_cache[entity_label]

            values = current.get(str(entity_label), [])
            if not values or self.unknown_token in values:
                bounds_cache[entity_label] = None
                return None

            candidate_nodes = self.poset.nodes_for_candidates(values)
            if not candidate_nodes or any(
                str(candidate) not in self.poset.candidate_to_node
                for candidate in values
            ):
                bounds_cache[entity_label] = None
                return None

            first_bit = candidate_nodes & -candidate_nodes
            first_node = first_bit.bit_length() - 1
            lower = list(self.poset.vectors[first_node])
            upper = list(lower)
            remaining = candidate_nodes ^ first_bit

            while remaining:
                bit = remaining & -remaining
                vector = self.poset.vectors[bit.bit_length() - 1]

                for idx, atom_count in enumerate(vector):
                    if atom_count < lower[idx]:
                        lower[idx] = atom_count
                    if atom_count > upper[idx]:
                        upper[idx] = atom_count

                remaining ^= bit

            bounds = tuple(lower), tuple(upper)
            bounds_cache[entity_label] = bounds
            return bounds

        def side_bounds(
            terms: Mapping[str, int],
        ) -> Optional[Tuple[List[int], List[int]]]:
            lower = [0] * len(self.poset.element_order)
            upper = [0] * len(self.poset.element_order)

            for entity_label, coefficient in terms.items():
                bounds = domain_bounds(str(entity_label))
                if bounds is None:
                    return None

                minimum, maximum = bounds
                self._add_scaled(lower, minimum, coefficient)
                self._add_scaled(upper, maximum, coefficient)

            return lower, upper

        for own_side, opposite_side in ((lhs, rhs), (rhs, lhs)):
            own_bounds = side_bounds(own_side)
            opposite_bounds = side_bounds(opposite_side)
            if own_bounds is None or opposite_bounds is None:
                continue

            own_lower, own_upper = own_bounds
            opposite_lower, opposite_upper = opposite_bounds

            for entity_label, coefficient in own_side.items():
                values = current.get(entity_label, [])
                if not values or self.unknown_token in values:
                    continue

                old_bounds = domain_bounds(entity_label)
                if old_bounds is None:
                    continue
                old_minimum, old_maximum = old_bounds

                own_other_lower = [
                    own_lower[idx] - coefficient * old_minimum[idx]
                    for idx in range(len(self.poset.element_order))
                ]
                own_other_upper = [
                    own_upper[idx] - coefficient * old_maximum[idx]
                    for idx in range(len(self.poset.element_order))
                ]

                candidate_nodes = self.poset.nodes_for_candidates(values)
                if not candidate_nodes or any(
                    str(candidate) not in self.poset.candidate_to_node
                    for candidate in values
                ):
                    continue

                allowed_nodes = 0
                remaining = candidate_nodes
                while remaining:
                    bit = remaining & -remaining
                    node = bit.bit_length() - 1
                    vector = self.poset.vectors[node]
                    supported = True

                    for idx, atom_count in enumerate(vector):
                        candidate_count = coefficient * atom_count
                        minimum = own_other_lower[idx] + candidate_count
                        maximum = own_other_upper[idx] + candidate_count

                        if (
                            maximum < opposite_lower[idx]
                            or opposite_upper[idx] < minimum
                        ):
                            supported = False
                            break

                    if supported:
                        allowed_nodes |= 1 << node

                    remaining ^= bit

                apply_nodes(entity_label, allowed_nodes)
                if not current.get(entity_label, []):
                    return updates, True

                new_bounds = domain_bounds(entity_label)
                if new_bounds is not None and new_bounds != old_bounds:
                    new_minimum, new_maximum = new_bounds
                    for idx in range(len(self.poset.element_order)):
                        own_lower[idx] += coefficient * (
                            new_minimum[idx] - old_minimum[idx]
                        )
                        own_upper[idx] += coefficient * (
                            new_maximum[idx] - old_maximum[idx]
                        )

        return updates, False
