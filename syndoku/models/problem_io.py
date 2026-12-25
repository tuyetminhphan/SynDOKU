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
    """
    Convert public JSON rule records to the internal identifier mapping.

    :param records: Serialized reaction-rule records.
    :return: Rule definitions keyed by their identifiers.

    **Example**

    .. code-block:: pycon

        >>> from syndoku.models.problem_io import decode_rule_records
        >>> rules = decode_rule_records([{"id": "T1", "rule": "[C:1]>>[C:1]"}])
        >>> rules["T1"]["rule"]
        '[C:1]>>[C:1]'
    """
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


def _encode_reaction_center(graph: Optional[nx.Graph]) -> dict[str, Any] | None:
    if graph is None:
        return None
    return {
        "__format__": _RC_FORMAT,
        "data": _json_safe(json_graph.node_link_data(graph, edges="links")),
    }


def _decode_fixed_assignment(value: Any) -> dict[str, str]:
    """
    Read fixed entity assignments from a JSON object.

    :param value: Decoded field value, or ``None`` when omitted.
    :return: Entity labels mapped to candidate IDs.
    :raises TypeError: If the value is not a mapping of strings to strings.

    **Example**

    .. code-block:: pycon

        >>> _decode_fixed_assignment({"A": "m1"})
        {'A': 'm1'}
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping) or any(
        not isinstance(entity_label, str) or not isinstance(candidate, str)
        for entity_label, candidate in value.items()
    ):
        raise TypeError(
            "`fixed_assignment` must map entity labels to candidate ID strings."
        )
    return dict(value)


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
        """
        Read a problem and its optional ground-truth assignment from JSON.

        Use :meth:`load_with_fixed_assignment` to also read fixed assignments.

        :param path: Path to the JSON file containing the problem or example collection.
        :param example_id: Value of the example's ``id`` field. Required when the
            file contains multiple examples.
        :param reaction_pattern_order: Group reactions by pattern in
            ``"ascending"`` or ``"descending"`` order, or use ``"none"`` to keep input order.
        :return: The parsed problem and optional ground-truth assignment.

        **Example**

        .. code-block:: pycon

            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from syndoku.models import ProblemBuilder
            >>> from syndoku.models.problem_io import ProblemJSON
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "problem.json"
            ...     ProblemJSON.dump(problem, path, ground_truth={"A": "H2", "B": "H4"})
            ...     loaded, ground_truth = ProblemJSON.load(path)
            ...
            >>> loaded.entities, ground_truth
            (('A', 'B'), {'A': 'H2', 'B': 'H4'})
        """
        problem, ground_truth, _ = cls.load_with_fixed_assignment(
            path,
            example_id=example_id,
            reaction_pattern_order=reaction_pattern_order,
        )
        return problem, ground_truth

    @classmethod
    def load_with_fixed_assignment(
        cls,
        path: str | Path,
        *,
        example_id: Optional[str] = None,
        reaction_pattern_order: str = "ascending",
    ) -> tuple[Problem, Optional[dict[str, str]], dict[str, str]]:
        """
        Read a problem, ground truth, and fixed assignment from JSON.

        :param path: Path to the JSON problem file.
        :param example_id: Value of the example's ``id`` field. Required when the
            file contains multiple examples.
        :param reaction_pattern_order: Group reactions by pattern in
            ``"ascending"`` or ``"descending"`` order, or use ``"none"`` to keep input order.
        :return: The problem, optional ground truth, and fixed assignments.

        **Example**

        .. code-block:: pycon

            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from syndoku.models import ProblemBuilder
            >>> from syndoku.models.problem_io import ProblemJSON
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "problem.json"
            ...     ProblemJSON.dump(problem, path, fixed_assignment={"A": "H2"})
            ...     loaded, _, fixed = ProblemJSON.load_with_fixed_assignment(path)
            ...
            >>> loaded.entities, fixed
            (('A', 'B'), {'A': 'H2'})
        """
        with Path(path).open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        return cls.from_dict_with_fixed_assignment(
            data, example_id=example_id, reaction_pattern_order=reaction_pattern_order
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        example_id: Optional[str] = None,
        reaction_pattern_order: str = "ascending",
    ) -> tuple[Problem, Optional[dict[str, str]]]:
        """
        Build a problem from an already-decoded JSON mapping.

        Use :meth:`from_dict_with_fixed_assignment` to also read fixed assignments.

        :param data: Dictionary from a decoded JSON object. Use
            ``network.reactions`` and ``molecules`` for a single problem, or an
            ``examples`` list for a collection.
        :param example_id: Value of the selected example's ``id`` field. Required
            when ``data`` contains multiple examples.
        :param reaction_pattern_order: Group reactions by pattern in
            ``"ascending"`` or ``"descending"`` order, or use ``"none"`` to keep input order.
        :return: The parsed problem and optional ground-truth assignment.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.problem_io import ProblemJSON
            >>> payload = {
            ...     "network": {"reactions": ["2A>>B"]},
            ...     "molecules": ["H2", "H4"],
            ... }
            >>> problem, ground_truth = ProblemJSON.from_dict(payload)
            >>> problem.entities, ground_truth
            (('A', 'B'), None)
        """
        problem, ground_truth, _ = cls.from_dict_with_fixed_assignment(
            data, example_id=example_id, reaction_pattern_order=reaction_pattern_order
        )
        return problem, ground_truth

    @classmethod
    def from_dict_with_fixed_assignment(
        cls,
        data: Mapping[str, Any],
        *,
        example_id: Optional[str] = None,
        reaction_pattern_order: str = "ascending",
    ) -> tuple[Problem, Optional[dict[str, str]], dict[str, str]]:
        """
        Read a problem and its assignments from an already-decoded mapping.

        :param data: Decoded problem dictionary or dictionary with an
            ``examples`` list. A problem can include a ``ground_truth`` mapping
            and a separate ``fixed_assignment`` mapping.
        :param example_id: Value of the selected example's ``id`` field. Required
            when ``data`` contains multiple examples.
        :param reaction_pattern_order: Group reactions by pattern in
            ``"ascending"`` or ``"descending"`` order, or use ``"none"`` to keep input order.
        :return: The problem, optional ground truth, and fixed assignments.
            The fixed-assignment dictionary is empty when omitted from the input.

        **Example**

        .. code-block:: pycon

            >>> payload = {
            ...     "network": {"reactions": ["2A>>B"]},
            ...     "molecules": ["H2", "H4"],
            ...     "fixed_assignment": {"A": "H2"},
            ... }
            >>> problem, ground_truth, fixed = ProblemJSON.from_dict_with_fixed_assignment(payload)
            >>> fixed
            {'A': 'H2'}
        """
        if not isinstance(data, Mapping):
            raise TypeError("The JSON problem must be an object.")
        example = cls._select_example(data, example_id)
        return (
            cls._load(example, reaction_pattern_order),
            example.get("ground_truth"),
            _decode_fixed_assignment(example.get("fixed_assignment")),
        )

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
        fixed_assignment: Optional[Mapping[str, str]] = None,
    ) -> dict[str, Any]:
        """
        Serialize a problem and optional assignments to the public JSON schema.

        :param problem: Reaction network and candidate libraries to use.
        :param ground_truth: Known assignment keyed by abstract entity label.
        :param fixed_assignment: Entity labels mapped to candidate IDs to hold fixed.
        :return: JSON-ready problem payload.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import ProblemBuilder
            >>> from syndoku.models.problem_io import ProblemJSON
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> payload = ProblemJSON.to_dict(problem, ground_truth={"A": "H2", "B": "H4"})
            >>> payload["ground_truth"]
            {'A': 'H2', 'B': 'H4'}
        """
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
        if fixed_assignment is not None:
            data["fixed_assignment"] = _decode_fixed_assignment(fixed_assignment)
        return data

    @classmethod
    def dump(
        cls,
        problem: Problem,
        path: str | Path,
        *,
        ground_truth: Optional[Mapping[str, str]] = None,
        fixed_assignment: Optional[Mapping[str, str]] = None,
    ) -> None:
        """
        Write a problem and optional assignments to a JSON file.

        :param problem: Reaction network and candidate libraries to use.
        :param path: Filesystem path for the input or output file.
        :param ground_truth: Known assignment keyed by abstract entity label.
        :param fixed_assignment: Entity labels mapped to candidate IDs to hold fixed.

        **Example**

        .. code-block:: pycon

            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from syndoku.models import ProblemBuilder
            >>> from syndoku.models.problem_io import ProblemJSON
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "problem.json"
            ...     ProblemJSON.dump(problem, path)
            ...     loaded, _ = ProblemJSON.load(path)
            ...
            >>> loaded.entities
            ('A', 'B')
        """
        data = cls.to_dict(
            problem, ground_truth=ground_truth, fixed_assignment=fixed_assignment
        )

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")


__all__ = ["ProblemJSON", "decode_rule_records"]
