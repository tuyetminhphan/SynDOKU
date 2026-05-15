
from pathlib import Path
from mod import *

RULE_DIR = Path("Data/NOG/rules")

max_carbons = 8
num_iterations = 1

SEED_SMILES = {
    "Pi":   "O=P(O)(O)O",
    "AcP":  "CC(=O)OP(=O)(O)O",
    "G3P":  "O=CC(O)COP(=O)(O)O",
    "DHAP": "OCC(=O)COP(=O)(O)O",
    "E4P":  "O=CC(O)C(O)COP(=O)(O)O",
    "R5P":  "O=CC(O)C(O)C(O)COP(=O)(O)O",
    "Ru5P": "OCC(=O)C(O)C(O)COP(=O)(O)O",
    "F6P":  "OCC(=O)C(O)C(O)C(O)COP(=O)(O)O",
    "S7P":  "OCC(=O)C(O)C(O)C(O)C(O)COP(=O)(O)O",
    "FBP":  "O=P(O)(O)OCC(=O)C(O)C(O)C(O)COP(=O)(O)O",
    "H2O":  "O",
}

def safe_graph_from_smiles(smiles, name):
    try:
        return Graph.fromSMILES(smiles, name=name, add=False)
    except TypeError:
        return smiles(smiles, name=name)

def load_rule(path, name):
    text = Path(path).read_text()
    try:
        return Rule.fromGMLString(text, name=name, add=False)
    except TypeError:
        return Rule.fromGMLString(text, name=name)

seed_graphs = {
    name: Graph.fromSMILES(smi, name=name, add=False)
    for name, smi in SEED_SMILES.items()
}

RULE_SPECS = [
    ("AL",   "AL.gml"),
    ("AlKe", "AlKe.gml"),
    ("KeAl", "KeAl.gml"),
    ("PHL",  "PHL.gml"),
    ("PK",   "PK.gml"),
    ("TAL",  "TAL.gml"),
    ("TKL",  "TKL.gml"),
]

rules = [
    load_rule(RULE_DIR / file_name, rule_name)
    for rule_name, file_name in RULE_SPECS
]

active_seeds = list(seed_graphs.values())

strat = (
    addSubset(active_seeds)
    >> rightPredicate[
        lambda derivation: all(
            g.vLabelCount("C") <= max_carbons
            for g in derivation.right
        )
    ](
        repeat[num_iterations](rules)
    )
)

dg = DG(graphDatabase=active_seeds)
dg.build().execute(strat)

print("Generated DG")
print("vertices:", len(list(dg.vertices)))
print("edges:", len(list(dg.edges)))

p = DGPrinter()

gp = GraphPrinter()
gp.setMolDefault()
gp.collapseHydrogens = True
p.graphPrinter = gp

# Label vertices by molecule name when available
try:
    p.pushVertexLabel(lambda v: v.graph.name)
except Exception:
    p.pushVertexLabel(lambda g, dg: g.name)

dg.print(p)

# Also print individual rules
for r in rules:
    r.print()

print("Printed DG and rules. Check summary/summary.pdf")
