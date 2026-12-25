"""Reaction-center encoding and benchmark serialization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import networkx as nx
from networkx.readwrite import json_graph
from synkit.IO import its_to_rsmi


RC_FORMAT = "networkx.node_link"


def _json_safe(value: Any) -> Any:
    """
    Convert common Python objects into JSON-safe values.
    """
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]

    return str(value)


def rc_to_json(rc: Optional[nx.Graph]) -> Optional[Dict[str, Any]]:
    """
    Encode a NetworkX reaction-center graph for JSON saving.

    :param rc: Reaction-center graph to serialize.
    :return: JSON-compatible node-link data, or ``None`` for a missing graph.

    **Example**

    .. code-block:: python

        import networkx as nx
        graph = nx.path_graph(2)
        payload = rc_to_json(graph)
    """
    if rc is None:
        return None

    if not isinstance(rc, nx.Graph):
        raise TypeError(f"Expected rc to be nx.Graph, got {type(rc)}")

    return {
        "__format__": RC_FORMAT,
        "data": _json_safe(json_graph.node_link_data(rc, edges="links")),
    }


def rc_from_json(value: Any) -> Optional[nx.Graph]:
    """
    Decode a JSON-saved reaction-center graph.

    Supports:

    - None
    - live nx.Graph
    - wrapped node-link JSON: {"__format__": ..., "data": ...}
    - raw node-link JSON using "links"
    - raw node-link JSON using "edges"

    :param value: Value to convert or inspect.
    :return: Decoded reaction-center graph, or ``None`` for absent input.

    **Example**

    .. code-block:: python

        import networkx as nx
        payload = rc_to_json(nx.path_graph(2))
        graph = rc_from_json(payload)
    """
    if value is None:
        return None

    if isinstance(value, nx.Graph):
        return value

    if not isinstance(value, Mapping):
        raise TypeError(f"Expected encoded rc mapping, got {type(value)}")

    if value.get("__format__") == RC_FORMAT:
        return json_graph.node_link_graph(value["data"], edges="links")

    if "nodes" in value and "links" in value:
        return json_graph.node_link_graph(value, edges="links")

    if "nodes" in value and "edges" in value:
        return json_graph.node_link_graph(value, edges="edges")

    raise ValueError("Cannot decode rc graph")


def records_to_tpool(
    records: Iterable[Mapping[str, Any]],
    *,
    encode_rc: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Convert reaction-template records into one template per class.

    The first record seen for each class is kept.

    Output format:

    .. code-block:: python

        {
            "class:0": {
                "id": "class:0",
                "rule": "...",
                "rc": ...
            }
        }

    :param records: Records containing ``class``, optional ``rule``, and optional ``rc``.
    :param encode_rc: If True, encode rc for JSON saving. If False, keep rc as
        live NetworkX graph.
    :return: Class-level template pool.
    """
    tpool: Dict[str, Dict[str, Any]] = {}

    for record in records:
        cls_value = record.get("class")
        if cls_value is None:
            raise ValueError("Each record must contain a 'class' field")

        tid = f"class:{cls_value}"

        # Keep exactly one template per class.
        if tid in tpool:
            continue

        rc = record.get("rc")
        rule = record.get("rule")

        # If rule is missing but rc exists, generate rule for arity parsing.
        # The rc is still stored and preferred for SynReactor execution.
        if rule is None and rc is not None:
            rule = its_to_rsmi(rc)

        tpool[tid] = {
            "id": tid,
            "rule": None if rule is None else str(rule),
            "rc": rc_to_json(rc) if encode_rc else rc,
        }

    return tpool


def decode_tpool_from_json(tpool: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """
    Decode a JSON-loaded tpool.

    Supports both old and new formats:

    Old format
    ----------

    .. code-block:: python

        {
            "M00001:R00200": "[C:1]>>[C:1]"
        }

    New format
    ----------

    .. code-block:: python

        {
            "class:0": {
                "id": "class:0",
                "rule": "[C:1]>>[C:1]",
                "rc": {
                    "__format__": "networkx.node_link",
                    "data": {...}
                }
            }
        }

    :param tpool: Loaded template pool.
    :return: Template pool with any encoded ``rc`` restored to NetworkX graphs.
    """
    if not tpool:
        return {}

    out: Dict[str, Any] = {}

    for tid, value in tpool.items():
        tid = str(tid)

        # Old format: tid -> rule string
        if isinstance(value, str):
            out[tid] = value
            continue

        # New format: tid -> record dict
        if isinstance(value, Mapping):
            record = dict(value)
            record.setdefault("id", tid)

            if "rc" in record:
                record["rc"] = rc_from_json(record["rc"])

            out[tid] = record
            continue

        # Already-decoded objects, Template objects, etc.
        out[tid] = value

    return out


def save_abstract_network(
    abstract_network: Mapping[str, Any],
    path: str | Path,
) -> None:
    """
    Save an abstract network JSON file.

    Assumes each example uses the public ``network``/``molecules``/``rules``
    problem schema.

    :param abstract_network: Abstract network payload to serialize.
    :param path: Filesystem path for the input or output file.

    **Example**

    .. code-block:: python

        save_abstract_network(abstract_network, "problem.json")
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(abstract_network, f, indent=2, ensure_ascii=False)


def load_abstract_network(
    path: str | Path,
) -> Dict[str, Any]:
    """
    Load an abstract network JSON file.

    :param path: Filesystem path for the input or output file.
    :return: Decoded abstract-network payload.

    **Example**

    .. code-block:: python

        load_abstract_network("problem.json")
    """
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    return obj


def problem_from_abstract_file(
    path: str | Path,
    *,
    example_index: int = 0,
    detect_symmetry: bool = True,
) -> Any:
    """
    Load an abstract network file and build a Problem from one example.

    :param path: Filesystem path for the input or output file.
    :param example_index: Zero-based index of the example in a benchmark file.
    :param detect_symmetry: Whether to compute symmetry information.
    :return: Problem constructed from the selected example.

    **Example**

    .. code-block:: python

        problem_from_abstract_file("problem.json")
    """
    from syndoku.models.problem_io import ProblemJSON

    obj = load_abstract_network(path)
    examples = obj.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("Expected a non-empty `examples` array.")
    if example_index < 0 or example_index >= len(examples):
        raise IndexError(f"example_index={example_index} is out of range.")

    _ = detect_symmetry
    problem, _ = ProblemJSON.from_dict(examples[example_index])
    return problem
