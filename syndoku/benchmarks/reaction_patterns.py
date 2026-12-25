"""Reaction-pattern utilities built on :mod:`syndoku.chem.reaction`.

Pattern classification is intentionally delegated to ``Reaction.pattern``
and sorting to ``ReactionNetwork.sorted_by_pattern``. This module only adds
ratio allocation, input normalization, analysis, and quota tracking.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence
from syndoku.chem.reaction import Reaction, ReactionNetwork


REACTION_PATTERN_ORDER: tuple[str, ...] = (
    "one_to_one",
    "one_to_many",
    "many_to_many",
)


def classify_reaction_pattern(
    reaction: str | Reaction,
) -> str:
    """
    Return the coarse pattern defined by :attr:`Reaction.pattern`.

    :param reaction: Reaction to process.
    :return: The coarse pattern defined by :attr:`Reaction.pattern`.

    **Example**

    .. code-block:: python

        pattern = classify_reaction_pattern("2A>>B")
    """
    parsed = reaction if isinstance(reaction, Reaction) else Reaction.parse(reaction)
    return parsed.pattern


def reaction_pattern_rank(
    reaction: str | Reaction,
) -> int:
    """
    Return the ascending pattern rank defined by ``Reaction``.

    :param reaction: Reaction to process.
    :return: The ascending pattern rank defined by ``Reaction``.

    **Example**

    .. code-block:: python

        rank = reaction_pattern_rank("A+B>>C")
    """
    parsed = reaction if isinstance(reaction, Reaction) else Reaction.parse(reaction)
    return parsed.pattern_rank


def sort_reactions_by_pattern(
    reactions: Iterable[str | Reaction],
    order: str = "ascending",
) -> tuple[str | Reaction, ...]:
    """
    Sort strings or ``Reaction`` objects through ``ReactionNetwork``.
    The returned item type matches the input type when all supplied values
    have the same type.

    :param reactions: Reactions to process.
    :param order: Ordering policy for the result.
    :return: Reactions in the requested pattern order.

    **Example**

    .. code-block:: python

        sort_reactions_by_pattern(["A+B>>C", "A>>B"])
    """
    values = tuple(reactions)
    if not values:
        return tuple()

    all_objects = all(isinstance(value, Reaction) for value in values)
    all_strings = all(isinstance(value, str) for value in values)

    if not (all_objects or all_strings):
        raise TypeError("reactions must contain only strings or only Reaction objects")

    network = (
        ReactionNetwork.from_rxn(values)
        if all_objects
        else ReactionNetwork.from_str(values)
    )
    sorted_network = network.sorted_by_pattern(order)

    if all_objects:
        return tuple(sorted_network.reactions)
    return tuple(sorted_network.text())


def normalize_pattern_ratios(
    ratios: Sequence[float] | Mapping[str, float],
) -> dict[str, float]:
    """
    Normalize ``(1, 1, 2)`` or a pattern-name mapping.

    :param ratios: Relative target frequencies for the supported reaction patterns.
    :return: Normalized fractions keyed by pattern name.

    **Example**

    .. code-block:: python

        ratios = normalize_pattern_ratios((1, 1, 2))
    """
    if isinstance(ratios, Mapping):
        normalized = {
            name: float(ratios.get(name, 0.0)) for name in REACTION_PATTERN_ORDER
        }
    else:
        values = tuple(float(value) for value in ratios)
        if len(values) != len(REACTION_PATTERN_ORDER):
            raise ValueError(
                "Pattern ratios must contain exactly three values in the "
                "order (one_to_one, one_to_many, many_to_many)."
            )
        normalized = dict(zip(REACTION_PATTERN_ORDER, values))

    if any(value < 0 for value in normalized.values()):
        raise ValueError("Pattern ratios cannot be negative.")
    if sum(normalized.values()) <= 0:
        raise ValueError("At least one pattern ratio must be positive.")

    return normalized


def pattern_target_counts(
    total_reactions: int,
    ratios: Sequence[float] | Mapping[str, float],
) -> dict[str, int]:
    """
    Convert a ratio to integer counts using largest remainders.

    :param total_reactions: Target total number of reactions.
    :param ratios: Relative target frequencies for the supported reaction patterns.
    :return: Integer reaction counts keyed by pattern.

    **Example**

    .. code-block:: python

        targets = pattern_target_counts(8, (1, 1, 2))
    """
    total_reactions = int(total_reactions)
    if total_reactions < 0:
        raise ValueError("total_reactions cannot be negative")

    normalized = normalize_pattern_ratios(ratios)
    total_weight = sum(normalized.values())

    raw = {
        name: total_reactions * normalized[name] / total_weight
        for name in REACTION_PATTERN_ORDER
    }
    counts = {name: int(raw[name]) for name in REACTION_PATTERN_ORDER}

    remaining = total_reactions - sum(counts.values())
    remainder_order = sorted(
        REACTION_PATTERN_ORDER,
        key=lambda name: (
            -(raw[name] - counts[name]),
            REACTION_PATTERN_ORDER.index(name),
        ),
    )

    for name in remainder_order[:remaining]:
        counts[name] += 1

    return counts


def _extract_reaction_strings(  # noqa: C901
    source: Any,
    *,
    example_index: int | None = None,
) -> tuple[str, ...]:
    """Normalize reaction-list, network, example, or benchmark input."""
    if isinstance(source, ReactionNetwork):
        return source.text()

    if isinstance(source, Mapping):
        if "examples" in source:
            examples = source.get("examples") or []

            if example_index is not None:
                if example_index < 0 or example_index >= len(examples):
                    raise IndexError(
                        f"example_index={example_index} is outside "
                        f"0..{len(examples) - 1}"
                    )
                return _extract_reaction_strings(
                    examples[example_index],
                    example_index=None,
                )

            output: list[str] = []
            for example in examples:
                output.extend(
                    _extract_reaction_strings(
                        example,
                        example_index=None,
                    )
                )
            return tuple(output)

        if "network" in source:
            network = source.get("network") or {}
            return _extract_reaction_strings(
                network.get("reactions") or (),
                example_index=None,
            )

        raise ValueError("Mapping input must contain 'network' or 'examples'.")

    if hasattr(source, "reactions") and not isinstance(source, (str, bytes)):
        return _extract_reaction_strings(
            getattr(source, "reactions"),
            example_index=example_index,
        )

    if isinstance(source, (str, bytes)):
        raise TypeError("Pass an iterable of reaction strings, not one bare string.")

    output: list[str] = []
    for item in source:
        if isinstance(item, Reaction):
            output.append(item.text())
        elif isinstance(item, str):
            output.append(item)
        elif hasattr(item, "text") and callable(item.text):
            output.append(str(item.text()))
        else:
            raise TypeError("Unsupported reaction item: " f"{type(item).__name__}")
    return tuple(output)


@dataclass(frozen=True)
class PatternAnalysis:
    """Summarize reaction-pattern counts, fractions, and arities."""

    n_reactions: int
    counts: dict[str, int]
    fractions: dict[str, float]
    normalized_ratio: dict[str, float]
    distinct_arity_counts: dict[str, int]
    stoichiometric_arity_counts: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        """
        Convert the pattern counts and arities into a serializable mapping.

        :return: Reaction pattern and arity statistics in a plain mapping.

        **Example**

        .. code-block:: python

            analysis = analyse_reaction_patterns(["A>>B", "A+B>>C"])
            analysis.to_dict()
        """
        return {
            "n_reactions": self.n_reactions,
            "counts": dict(self.counts),
            "fractions": dict(self.fractions),
            "normalized_ratio": dict(self.normalized_ratio),
            "distinct_arity_counts": dict(self.distinct_arity_counts),
            "stoichiometric_arity_counts": dict(self.stoichiometric_arity_counts),
        }


def analyse_reaction_patterns(
    source: Any,
    *,
    example_index: int | None = None,
) -> PatternAnalysis:
    """
    Analyze reactions or a SynDOKU example/benchmark.
    Classification and both arity definitions are read directly from the
    canonical ``Reaction`` class.

    :param source: Input network, reaction list, or benchmark data to analyze.
    :param example_index: Zero-based index of the example in a benchmark file.
    :return: Reaction counts, fractions, and arity profiles.

    **Example**

    .. code-block:: python

        analyse_reaction_patterns(["A>>B", "B>>C"])
    """
    reaction_strings = _extract_reaction_strings(
        source,
        example_index=example_index,
    )
    network = ReactionNetwork.from_str(reaction_strings)

    pattern_counts = Counter(reaction.pattern for reaction in network)
    distinct_arity_counts = Counter(
        f"{reaction.distinct_arity[0]}-to-{reaction.distinct_arity[1]}"
        for reaction in network
    )
    stoichiometric_arity_counts = Counter(
        f"{reaction.arity[0]}-to-{reaction.arity[1]}" for reaction in network
    )

    total = len(network)
    counts = {name: int(pattern_counts[name]) for name in REACTION_PATTERN_ORDER}
    fractions = {
        name: (counts[name] / total if total else 0.0)
        for name in REACTION_PATTERN_ORDER
    }

    positive = [count for count in counts.values() if count > 0]
    denominator = min(positive) if positive else 1
    normalized_ratio = {
        name: counts[name] / denominator for name in REACTION_PATTERN_ORDER
    }

    return PatternAnalysis(
        n_reactions=total,
        counts=counts,
        fractions=fractions,
        normalized_ratio=normalized_ratio,
        distinct_arity_counts=dict(sorted(distinct_arity_counts.items())),
        stoichiometric_arity_counts=dict(sorted(stoichiometric_arity_counts.items())),
    )


@dataclass
class ReactionPatternController:
    """Track exact final pattern quotas during network construction."""

    target_counts: dict[str, int]
    current_counts: Counter[str]

    @classmethod
    def create(
        cls,
        total_reactions: int,
        ratios: Sequence[float] | Mapping[str, float],
        existing_reactions: Any = (),
    ) -> "ReactionPatternController":
        """
        Create a pattern controller with targets and initial reaction counts.

        :param total_reactions: Target total number of reactions.
        :param ratios: Relative target frequencies for the supported reaction patterns.
        :param existing_reactions: Reactions already counted toward the pattern targets.
        :return: Controller initialized with targets and any existing reactions.

        **Example**

        .. code-block:: python

            controller = ReactionPatternController.create(total_reactions=8, ratios=(1, 1, 2))
        """
        targets = pattern_target_counts(total_reactions, ratios)
        strings = _extract_reaction_strings(existing_reactions)
        current = Counter(Reaction.parse(reaction).pattern for reaction in strings)
        return cls(target_counts=targets, current_counts=current)

    def remaining(self, pattern: str) -> int:
        """
        Return how many more reactions of this pattern are needed.

        :param pattern: Reaction pattern to inspect.
        :return: How many more reactions of this pattern are needed.

        **Example**

        .. code-block:: python

            controller.remaining("one_to_one")
        """
        return max(
            0,
            self.target_counts[pattern] - self.current_counts[pattern],
        )

    def deficit_fraction(self, pattern: str) -> float:
        """
        Return the share of the pattern target still unfilled.

        :param pattern: Reaction pattern to inspect.
        :return: The share of the pattern target still unfilled.

        **Example**

        .. code-block:: python

            controller.deficit_fraction("one_to_one")
        """
        target = self.target_counts[pattern]
        return self.remaining(pattern) / target if target else 0.0

    def can_accept(
        self,
        reaction: str | Reaction,
        *,
        strict: bool = True,
    ) -> bool:
        """
        Check whether a reaction fits the pattern quota.

        :param reaction: Reaction to process.
        :param strict: Whether a filled quota prevents accepting the reaction.
        :return: Whether the reaction is permitted by the pattern limits.

        **Example**

        .. code-block:: python

            accepted = controller.can_accept("A>>B", strict=True)
        """
        if not strict:
            return True
        pattern = classify_reaction_pattern(reaction)
        return self.current_counts[pattern] < self.target_counts[pattern]

    def score(self, reaction: str | Reaction) -> float:
        """
        Return the current deficit fraction for the reaction pattern.

        :param reaction: Reaction to process.
        :return: The current deficit fraction for the reaction pattern.

        **Example**

        .. code-block:: python

            priority = controller.score("A>>B")
        """
        pattern = classify_reaction_pattern(reaction)
        if self.target_counts[pattern] <= 0:
            return float("-inf")
        return self.deficit_fraction(pattern)

    def add(self, reaction: str | Reaction) -> None:
        """
        Record a reaction against its pattern quota.

        :param reaction: Reaction to process.

        **Example**

        .. code-block:: python

            controller.add("A>>B")
        """
        self.current_counts[classify_reaction_pattern(reaction)] += 1

    def complete(self) -> bool:
        """
        Check whether all pattern targets have been met.

        :return: Whether the pattern targets have been met.

        **Example**

        .. code-block:: python

            controller.complete()
        """
        return all(
            self.current_counts[name] >= self.target_counts[name]
            for name in REACTION_PATTERN_ORDER
        )

    def summary(self) -> dict[str, dict[str, int]]:
        """
        Return target, current, and remaining counts for every pattern.

        :return: Target, current, and remaining counts for every pattern.

        **Example**

        .. code-block:: python

            controller.summary()
        """
        return {
            name: {
                "target": self.target_counts[name],
                "current": self.current_counts[name],
                "remaining": self.remaining(name),
            }
            for name in REACTION_PATTERN_ORDER
        }
