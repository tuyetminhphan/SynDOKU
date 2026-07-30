"""Reaction-rule library for realizability problems."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from ..chem.template import Template, _template_from_tpool_item


@dataclass(frozen=True, slots=True)
class RuleLibrary(Mapping[str, Template]):
    """Immutable library of allowed graph-transformation rules."""

    entries: tuple[tuple[str, Template], ...]
    _by_id: Mapping[str, Template] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        normalized: dict[str, Template] = {}
        for rule_id, rule in self.entries:
            identifier = str(rule_id)
            if identifier in normalized:
                raise ValueError(f"Duplicate reaction-rule ID: {identifier!r}")
            normalized[identifier] = rule

        object.__setattr__(self, "entries", tuple(normalized.items()))
        object.__setattr__(self, "_by_id", MappingProxyType(normalized))

    @classmethod
    def empty(cls) -> "RuleLibrary":
        return cls(tuple())

    @classmethod
    def from_mapping(cls, rules: Mapping[str, Any]) -> "RuleLibrary":
        return cls(
            tuple(
                (
                    str(rule_id),
                    _template_from_tpool_item(str(rule_id), value),
                )
                for rule_id, value in rules.items()
            )
        )

    def __getitem__(self, rule_id: str) -> Template:
        return self._by_id[str(rule_id)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._by_id)

    def __len__(self) -> int:
        return len(self._by_id)


__all__ = ["RuleLibrary"]
