"""JSON serialization for :class:`~syndoku.models.problem.Problem`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

import networkx as nx
from networkx.readwrite import json_graph

from ..chem.formula import parse_hill
from .molecule import MoleculeCandidate, MoleculeLibrary
from .problem import Problem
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


def decode_rule_records(records: Any) -> dict[str, Any]:
    """Convert public JSON rule records to the internal identifier mapping."""
    if records is None:
        return {}
    if not isinstance(records, list):
        raise TypeError("`rules` must be a JSON array.")

    raw_rules: dict[str, Any] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("Each rule must be a JSON object.")
        rule_id = record.get("id")
        if rule_id is None:
            raise ValueError("Each rule requires `id`.")
        identifier = str(rule_id)
        if identifier in raw_rules:
            raise ValueError(f"Duplicate reaction-rule ID: {identifier!r}")
        raw_rules[identifier] = dict(record)
    return _decode_rules(raw_rules)


def _encode_reaction_center(graph: Optional[nx.Graph]) -> Any:
    if graph is None:
        return None
    return {
        "__format__": _RC_FORMAT,
        "data": _json_safe(json_graph.node_link_data(graph, edges="links")),
    }


class ProblemJSON:
    """Read and write the problem schema.

    Molecules may be full records, records containing only ``smiles`` or
    ``formula``, a plain list of SMILES strings, or a plain list of molecular
    formula strings. SMILES-only inputs have their formulas derived
    automatically. Records without an ``id`` use their SMILES or formula as
    the candidate identifier.
    """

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
        return cls.from_dict(
            data,
            example_id=example_id,
            reaction_pattern_order=reaction_pattern_order,
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        example_id: Optional[str] = None,
        reaction_pattern_order: str = "ascending",
    ) -> tuple[Problem, Optional[dict[str, str]]]:
        """Build a problem from an already-decoded JSON mapping."""
        example = cls._select_example(data, example_id)
        problem = cls._load(example, reaction_pattern_order)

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
    def _load(
        cls,
        example: Mapping[str, Any],
        reaction_pattern_order: str,
    ) -> Problem:
        network_data = example.get("network") or {}
        reactions = network_data.get("reactions")
        if reactions is None:
            raise ValueError("JSON problem is missing `network.reactions`.")

        molecules = cls._decode_molecules(example.get("molecules") or [])

        decoded_rules = decode_rule_records(example.get("rules") or [])

        from ..chem.reaction import ReactionNetwork

        network = ReactionNetwork.from_str(reactions).sorted_by_pattern(
            reaction_pattern_order
        )
        return Problem(
            network=network,
            molecules=molecules,
            rules=(
                RuleLibrary.from_mapping(decoded_rules)
                if decoded_rules
                else RuleLibrary.empty()
            ),
        )

    @staticmethod
    def _decode_molecules(records: Any) -> MoleculeLibrary:
        if not isinstance(records, list):
            raise TypeError("`molecules` must be a JSON array.")
        if not records:
            return MoleculeLibrary.empty()

        if all(isinstance(record, str) for record in records):
            return ProblemJSON._decode_molecule_strings(records)

        candidates = tuple(
            ProblemJSON._decode_molecule_record(record) for record in records
        )
        return MoleculeLibrary(candidates)

    @staticmethod
    def _decode_molecule_strings(records: list[str]) -> MoleculeLibrary:
        values = [str(record) for record in records]
        try:
            return MoleculeLibrary.from_smiles(values, strict=True)
        except (TypeError, ValueError):
            try:
                return MoleculeLibrary.from_formulas(values)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "String molecule entries must all be valid SMILES or all "
                    "be valid molecular formulas."
                ) from exc

    @staticmethod
    def _decode_molecule_record(record: Any) -> MoleculeCandidate:
        if not isinstance(record, Mapping):
            raise TypeError("Each molecule must be a string or a JSON object.")

        formula = record.get("formula")
        smiles = record.get("smiles")
        if formula is None and smiles is None:
            raise ValueError("Each molecule requires `formula` or `smiles`.")

        if formula is None:
            derived = MoleculeLibrary.from_smiles([str(smiles)], strict=True)
            candidate = derived.candidates[0]
            formula_value = candidate.formula
            smiles_value = candidate.smiles
        else:
            formula_value = parse_hill(str(formula))
            smiles_value = str(smiles) if smiles is not None else None

        candidate_id = record.get("id")
        if candidate_id is None:
            candidate_id = smiles_value if smiles_value is not None else str(formula)

        return MoleculeCandidate(
            id=str(candidate_id),
            formula=formula_value,
            smiles=smiles_value,
        )

    @classmethod
    def to_dict(
        cls,
        problem: Problem,
        *,
        ground_truth: Optional[Mapping[str, str]] = None,
    ) -> dict[str, Any]:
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
        return data

    @classmethod
    def dump(
        cls,
        problem: Problem,
        path: str | Path,
        *,
        ground_truth: Optional[Mapping[str, str]] = None,
    ) -> None:
        data = cls.to_dict(problem, ground_truth=ground_truth)

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")


__all__ = ["ProblemJSON", "decode_rule_records"]
