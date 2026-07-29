"""Versioned JSON serialization for :class:`~syndoku.models.problem.Problem`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

import networkx as nx
from networkx.readwrite import json_graph

from ..chem.formula import parse_hill
from .molecule import MoleculeCandidate, MoleculeLibrary
from .problem import Problem
from .problem_builder import ProblemBuilder
from .rule import RuleLibrary

_RC_FORMAT = "networkx.node_link"


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _decode_rules(rules: Mapping[str, Any]) -> dict[str, Any]:
    decoded: dict[str, Any] = {}
    for rule_id, value in rules.items():
        if isinstance(value, Mapping):
            record = dict(value)
            reaction_center = record.get("rc")
            if isinstance(reaction_center, Mapping):
                if reaction_center.get("__format__") == _RC_FORMAT:
                    reaction_center = json_graph.node_link_graph(
                        reaction_center["data"],
                        edges="links",
                    )
                elif "nodes" in reaction_center:
                    edge_key = "links" if "links" in reaction_center else "edges"
                    reaction_center = json_graph.node_link_graph(
                        reaction_center,
                        edges=edge_key,
                    )
                record["rc"] = reaction_center
            decoded[str(rule_id)] = record
        else:
            decoded[str(rule_id)] = value
    return decoded


def _encode_reaction_center(graph: Optional[nx.Graph]) -> Any:
    if graph is None:
        return None
    return {
        "__format__": _RC_FORMAT,
        "data": _json_safe(json_graph.node_link_data(graph, edges="links")),
    }


class ProblemJSON:
    """Read and write the versioned scientific problem schema."""

    SCHEMA_VERSION = 2

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        example_id: Optional[str] = None,
        reaction_pattern_order: str = "ascending",
    ) -> tuple[Problem, Optional[dict[str, str]]]:
        with Path(path).open("r", encoding="utf-8") as stream:
            data = json.load(stream)

        example = cls._select_example(data, example_id)
        if int(example.get("schema_version", data.get("schema_version", 1))) >= 2:
            problem = cls._load_v2(example, reaction_pattern_order)
        else:
            problem = cls._load_legacy(example, reaction_pattern_order)

        ground_truth = example.get("ground_truth")
        return problem, ground_truth

    @staticmethod
    def _select_example(
        data: Mapping[str, Any],
        example_id: Optional[str],
    ) -> Mapping[str, Any]:
        examples = data.get("examples")
        if examples is None:
            return data
        if example_id is None:
            if len(examples) != 1:
                raise ValueError("JSON contains multiple examples; provide example_id.")
            return examples[0]
        matches = [example for example in examples if example.get("id") == example_id]
        if not matches:
            raise KeyError(f"example_id {example_id!r} not found.")
        return matches[0]

    @classmethod
    def _load_v2(
        cls,
        example: Mapping[str, Any],
        reaction_pattern_order: str,
    ) -> Problem:
        network_data = example.get("network") or {}
        reactions = network_data.get("reactions", example.get("reactions"))
        if reactions is None:
            raise ValueError("JSON problem is missing `network.reactions`.")

        candidates = []
        for record in example.get("molecules") or []:
            candidate_id = record.get("id")
            formula = record.get("formula")
            if candidate_id is None or formula is None:
                raise ValueError("Each molecule requires `id` and `formula`.")
            candidates.append(
                MoleculeCandidate(
                    id=str(candidate_id),
                    formula=parse_hill(str(formula)),
                    smiles=record.get("smiles"),
                )
            )

        raw_rules = {
            str(record["id"]): {
                "id": str(record["id"]),
                "rule": record.get("rule"),
                "rc": record.get("rc"),
            }
            for record in example.get("rules") or []
        }
        decoded_rules = _decode_rules(raw_rules)

        from ..chem.reaction import ReactionNetwork

        network = ReactionNetwork.from_str(reactions).sorted_by_pattern(
            reaction_pattern_order
        )
        return Problem(
            network=network,
            molecules=MoleculeLibrary(tuple(candidates)),
            rules=(
                RuleLibrary.from_mapping(decoded_rules)
                if decoded_rules
                else RuleLibrary.empty()
            ),
        )

    @staticmethod
    def _load_legacy(
        example: Mapping[str, Any],
        reaction_pattern_order: str,
    ) -> Problem:
        def read(scientific_name: str, legacy_name: str) -> Any:
            if scientific_name in example:
                return example[scientific_name]
            return example.get(legacy_name)

        reactions = example.get("reactions")
        if reactions is None:
            raise ValueError("JSON example is missing required field 'reactions'.")

        return ProblemBuilder.from_strings(
            reactions=reactions,
            entities=read("entities", "letters")
            or example.get("abstract_entities"),
            molecular_formulas=read("molecular_formulas", "fpool"),
            molecular_structures=read("molecular_structures", "spool"),
            rules=_decode_rules(read("rules", "tpool") or {}),
            reaction_pattern_order=reaction_pattern_order,
        )

    @classmethod
    def dump(
        cls,
        problem: Problem,
        path: str | Path,
        *,
        ground_truth: Optional[Mapping[str, str]] = None,
    ) -> None:
        rules = []
        for rule_id, rule in problem.rules.items():
            rules.append(
                {
                    "id": rule_id,
                    "rule": rule.rule,
                    "rc": _encode_reaction_center(rule.rc),
                }
            )

        data: dict[str, Any] = {
            "schema_version": cls.SCHEMA_VERSION,
            "network": {"reactions": list(problem.network.text())},
            "molecules": [
                {
                    "id": candidate.id,
                    "formula": candidate.formula.to_hill(),
                    **(
                        {"smiles": candidate.smiles}
                        if candidate.smiles is not None
                        else {}
                    ),
                }
                for candidate in problem.molecules.candidates
            ],
            "rules": rules,
        }
        if ground_truth is not None:
            data["ground_truth"] = {
                str(entity): str(candidate)
                for entity, candidate in ground_truth.items()
            }

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")


__all__ = ["ProblemJSON"]
