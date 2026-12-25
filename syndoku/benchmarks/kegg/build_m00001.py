"""Build the KEGG M00001 benchmark dataset."""

from __future__ import annotations

import argparse
import copy
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any, Mapping

import networkx as nx
from synkit.IO import its_to_rsmi, rsmi_to_its

from syndoku.benchmarks.kegg.query.kegg_extract import KEGGExtractor
from syndoku.benchmarks.kegg.query.kegg_impute import KEGGImputer
from syndoku.benchmarks.make_abs import abstract_reactions
from syndoku.benchmarks.rc_utils import records_to_tpool, save_abstract_network
from syndoku.models.problem_io import decode_rule_records


MODULE_ID = "M00001"
DEFAULT_ABS_PATH = Path("data/kegg_M00001/M00001_abs.json")
DEFAULT_RC_PATH = Path("data/kegg_M00001/M00001_abs_rc.json")
ITS_FORMAT = "typesGH"

# These are the M00001-relevant corrections recovered from the original KEGG
# preparation notebook. R02189 introduces C99999, and R07159 needs the two
# ferredoxin structures.
M00001_FIXES = [
    {
        "id": "R02189",
        "reaction": "C00404 + C00267 <=> C99999 + C00668",
    },
    {
        "id": "C99999",
        "name": "Polyphosphate fragment",
        "smiles": "O=P(O)(O)OP(=O)(O)O",
    },
    {
        "id": "C00138",
        "name": "Reduced ferredoxin",
        "smiles": "S1[Fe]S[Fe+]1",
    },
    {
        "id": "C00139",
        "name": "Oxidized ferredoxin",
        "smiles": "S1[Fe+]S[Fe+]1",
    },
]

# Graphormer does not reliably choose the chemically intended Fe correspondence
# between the two symmetric [2Fe-2S] clusters. This is the manually curated
# R07159 atom map. Fe atoms 24 and 28 are the two Fe+ -> Fe charge changes;
# Fe atoms 22 and 26 retain charge +1.
R07159_MANUAL_RULE = (
    "[Fe+:24]1[S:23][Fe+:22][S:21]1."
    "[Fe+:26]1[S:25][Fe+:28][S:27]1."
    "[H:18][O:19][H:20]."
    "[H:9][C:8]([H:10])([O:11][P:12]([O:16][H:17])([O:14][H:15])=[O:13])"
    "[C@@:3]([O:2][H:1])([C:5](=[O:7])[H:6])[H:4]"
    ">>"
    "[H+:18].[H+:6]."
    "[H:15][O:14][P:12]([O:16][H:17])(=[O:13])[O:11][C:8]([H:9])([H:10])"
    "[C@:3]([H:4])([C:5](=[O:7])[O:19][H:20])[O:2][H:1]."
    "[S:21]1[Fe+:22][S:23][Fe:24]1."
    "[S:25]1[Fe+:26][S:27][Fe:28]1"
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _module_from_input(data: Mapping[str, Any]) -> dict[str, Any]:
    """Accept either a module block or a pathway block containing M00001."""
    by_module = data.get("by_module")
    if isinstance(by_module, Mapping):
        module = by_module.get(MODULE_ID)
        if not isinstance(module, Mapping):
            raise KeyError(f"Input JSON does not contain by_module.{MODULE_ID}")
        return copy.deepcopy(dict(module))

    if data.get("module_id") not in (None, MODULE_ID):
        raise ValueError(f"Expected module {MODULE_ID}, got {data.get('module_id')!r}")
    return copy.deepcopy(dict(data))


def _map_all_reactions(
    module_data: dict[str, Any],
    extractor: KEGGExtractor,
) -> None:
    """Run Graphormer on every usable reaction, then apply the Fe override."""
    reactions = module_data.get("reactions", [])
    smiles_by_id = {
        reaction["id"]: reaction["smiles"]
        for reaction in reactions
        if reaction.get("id") and reaction.get("smiles")
    }
    mapped_by_id = extractor.atom_map_reactions(smiles_by_id, explicit_h=True)

    failed: list[str] = []
    for reaction in reactions:
        reaction_id = reaction.get("id")
        if reaction_id not in smiles_by_id:
            continue
        rule = mapped_by_id.get(reaction_id)
        if rule is None:
            failed.append(str(reaction_id))
        else:
            reaction["rule"] = rule

    if failed:
        raise RuntimeError(
            "Graphormer failed to atom-map reaction(s): " + ", ".join(failed)
        )

    r07159 = next(
        (reaction for reaction in reactions if reaction.get("id") == "R07159"),
        None,
    )
    if r07159 is None:
        raise KeyError("M00001 does not contain reaction R07159")
    r07159["rule"] = R07159_MANUAL_RULE


def build_abs(
    output_path: Path = DEFAULT_ABS_PATH,
    *,
    input_path: Path | None = None,
) -> dict[str, Any]:
    """
    Fetch or load M00001, apply its imputations, map it, and abstract it.

    ``input_path`` may point to either a raw module JSON or a pathway JSON with
    ``by_module.M00001``. When omitted, the module is fetched from KEGG.

    :param output_path: Destination path for the generated file.
    :param input_path: Path to the input file.
    :return: Abstracted and atom-mapped M00001 data written to the destination.

    **Example**

    .. code-block:: python

        payload = build_abs(output_path=Path("m00001_abstract.json"))
    """
    extractor = KEGGExtractor(make_hydrogens_explicit=True)
    if input_path is None:
        module_data = extractor.build_module_json(
            MODULE_ID,
            with_compounds=True,
            with_atom_maps=False,
        )
    else:
        module_data = _module_from_input(_read_json(input_path))

    module_data = KEGGImputer(extractor=extractor).impute_module(
        module_data,
        fixes=M00001_FIXES,
    )
    _map_all_reactions(module_data, extractor)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    abstract_reactions(
        data={"by_module": {MODULE_ID: module_data}},
        clean_and_dedup=True,
        reaction_pattern_order="ascending",
        prefix_module_in_rid=True,
        canonicalize=True,
        save_as=str(output_path),
    )
    return _read_json(output_path)


def _reaction_center_with_charge_changes(rule: str) -> nx.Graph:
    """
    Extract the reaction center and retain isolated charge-changing atoms.

    SynKit's edge-defined core does not include an atom when only its formal
    charge changes. R07159 therefore needs its two reduced Fe atoms copied from
    the full ITS into the reaction-center graph.
    """
    full_its = rsmi_to_its(rule, core=False, format=ITS_FORMAT)
    reaction_center = rsmi_to_its(rule, core=True, format=ITS_FORMAT)

    for node, attributes in full_its.nodes(data=True):
        types_gh = attributes.get(ITS_FORMAT)
        if (
            node in reaction_center
            or not isinstance(types_gh, (list, tuple))
            or len(types_gh) != 2
            or types_gh[0][3] == types_gh[1][3]
        ):
            continue

        reaction_center.add_node(
            node,
            element=attributes["element"],
            charge=attributes["charge"],
            typesGH=types_gh,
            atom_map=attributes["atom_map"],
        )

    # Preserve unchanged bonds between atoms already selected for the core.
    # This makes transferred-H centers connected and matches the historical
    # SynKit core representation used by the checked-in benchmark.
    for source, target, attributes in full_its.edges(data=True):
        if (
            source in reaction_center
            and target in reaction_center
            and not reaction_center.has_edge(source, target)
        ):
            reaction_center.add_edge(source, target, **attributes)

    return reaction_center


def _cluster_reaction_centers(graphs: list[nx.Graph]) -> list[int | None]:
    """Cluster reaction centers using the optional SynTemp dependency."""
    from syntemp.SynRule.rc_cluster import RCCluster

    return RCCluster(
        node_label_names=["element", "charge"],
        node_label_default=["*", 0],
        edge_attribute="order",
    ).fit_graphs(graphs, attribute=None)


def build_rc(
    abs_path: Path = DEFAULT_ABS_PATH,
    output_path: Path = DEFAULT_RC_PATH,
) -> dict[str, Any]:
    """
    Convert the mapped template pool to clustered typesGH RC graphs.

    :param abs_path: Path to the abstract network JSON.
    :param output_path: Destination path for the generated file.
    :return: M00001 data with the clustered reaction-center template pool.

    **Example**

    .. code-block:: python

        payload = build_rc(
            abs_path=Path("m00001_abstract.json"),
            output_path=Path("m00001_rc.json"),
        )
    """
    source = _read_json(abs_path)
    if not source.get("examples"):
        raise ValueError(f"No examples found in {abs_path}")

    source_rules = decode_rule_records(source["examples"][0].get("rules") or [])
    records: list[dict[str, Any]] = []
    graphs: list[nx.Graph] = []

    for reaction_id, rule_record in source_rules.items():
        rule = (
            rule_record.get("rule") if isinstance(rule_record, Mapping) else rule_record
        )
        if not isinstance(rule, str) or not rule:
            raise ValueError(f"Missing mapped rule for {reaction_id}")
        reaction_center = _reaction_center_with_charge_changes(rule)
        graphs.append(reaction_center)
        records.append(
            {
                "original_id": reaction_id,
                "rc": reaction_center,
                "rule": its_to_rsmi(reaction_center, format=ITS_FORMAT),
            }
        )

    classes = _cluster_reaction_centers(graphs)
    for record, class_id in zip(records, classes):
        record["class"] = class_id

    class_metadata: dict[str, dict[str, Any]] = {}
    for record in records:
        class_key = f"class:{record['class']}"
        class_info = class_metadata.setdefault(
            class_key,
            {
                "original_id": record["original_id"],
                "member_ids": [],
            },
        )
        class_info["member_ids"].append(record["original_id"])

    result = copy.deepcopy(source)
    result["meta"]["name"] = str(output_path)
    result["meta"].update(
        {
            "tpool_representation": "reaction_center_graph_typesGH",
            "clustering": {
                "library": "syntemp",
                "version": version("syntemp"),
                "algorithm": "syntemp.SynRule.rc_cluster.RCCluster",
                "node_labels": ["element", "charge"],
                "edge_attribute": "order",
                "charge_change_nodes": True,
                "representative": "first source reaction in class",
                "source_tpool": str(abs_path),
                "source_template_count": len(records),
                "class_count": len(class_metadata),
                "classes": class_metadata,
            },
            "its_format": ITS_FORMAT,
        }
    )
    clustered_tpool = records_to_tpool(
        records,
        encode_rc=True,
    )
    for class_key, template in clustered_tpool.items():
        template["original_id"] = class_metadata[class_key]["original_id"]
        template["format"] = ITS_FORMAT
        template["rc"]["its_format"] = ITS_FORMAT
    result["examples"][0]["rules"] = [
        {"id": class_key, **template} for class_key, template in clustered_tpool.items()
    ]
    save_abstract_network(result, output_path)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build M00001_abs.json and M00001_abs_rc.json."
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Optional raw module/pathway JSON; omit to fetch M00001 from KEGG.",
    )
    parser.add_argument("--abs-output", type=Path, default=DEFAULT_ABS_PATH)
    parser.add_argument("--rc-output", type=Path, default=DEFAULT_RC_PATH)
    parser.add_argument(
        "--rc-only",
        action="store_true",
        help="Reuse --abs-output and only rebuild the RC file.",
    )
    return parser.parse_args()


def main() -> None:
    """
    Run this benchmark command.

    **Example**

    .. code-block:: console

        $ python -m syndoku.benchmarks.kegg.build_m00001 --help
    """
    args = _parse_args()
    if not args.rc_only:
        build_abs(args.abs_output, input_path=args.input)
        print(f"Wrote {args.abs_output}")

    rc_data = build_rc(args.abs_output, args.rc_output)
    class_count = rc_data["meta"]["clustering"]["class_count"]
    print(f"Wrote {args.rc_output} ({class_count} RC classes)")


if __name__ == "__main__":
    main()
