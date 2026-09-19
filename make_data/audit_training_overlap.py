"""Read-only audit of target filtering and benchmark molecule overlap.

Run with the environment used for training (RDKit and ijson installed), e.g.::

    python make_data/audit_training_overlap.py --output /tmp/sme_overlap.json

Only complete molecules in <start_smiles> tags are counted; fragment strings
with dummy atoms are excluded. Scaffold matches are descriptive, not proof of
label leakage. Target text matches cannot recover ChEMBL IDs lost during SFT.
"""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import pickle
import re
import sqlite3

import ijson
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
SMILES_TAG = re.compile(r"<start_smiles>(.*?)<end_smiles>", re.DOTALL)
TARGETS = {
    "drd2": ["D(2) dopamine receptor", "Dopamine D2 receptor", "Dopamine receptor D2", "DRD2"],
    "jnk3": ["Mitogen-activated protein kinase 10", "c-Jun N-terminal kinase 3", "JNK3", "MAPK10"],
    "gsk3b": ["Glycogen synthase kinase-3 beta", "Glycogen synthase kinase 3 beta",
              "GSK3B", "GSK3-beta", "GSK-3 beta"],
    "parp1": ["Poly [ADP-ribose] polymerase 1", "PARP1"],
    "fa7": ["Coagulation factor VII", "FA7", "Factor VIIa"],
    "5ht1b": ["5-hydroxytryptamine receptor 1B", "5-HT1B", "HTR1B"],
    "braf": ["Serine/threonine-protein kinase B-raf", "BRAF"],
    "jak2": ["Tyrosine-protein kinase JAK2", "JAK2"],
}
PRIMARY_CHEMBL_IDS = {
    "drd2": "CHEMBL217", "jnk3": "CHEMBL2637", "gsk3b": "CHEMBL262",
    "parp1": "CHEMBL3105", "fa7": "CHEMBL3991", "5ht1b": "CHEMBL1898",
    "braf": "CHEMBL5145", "jak2": "CHEMBL2971",
}
# The first three correspond to PMO bioactivity tasks; all eight are audited
# independently of whether a particular model was evaluated on that target.
DEFAULT_FILES = ["stage1_final_train.json", "stage2_fianl_train.json"]


@lru_cache(maxsize=100000)
def molecule_keys(smi):
    """Return stereo-sensitive and stereo-insensitive parent keys and scaffold."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None or any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        return None
    fragments = Chem.GetMolFrags(mol, asMols=True)
    parent = max(fragments, key=lambda frag: frag.GetNumHeavyAtoms())
    stereo = Chem.MolToSmiles(parent, isomericSmiles=True)
    plain = Chem.MolToSmiles(parent, isomericSmiles=False)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=parent, includeChirality=False)
    return stereo, plain, scaffold


def references(path):
    result = {}
    with path.open(newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            keys = molecule_keys(row["smiles"])
            if keys is None:
                raise ValueError(f"Invalid reference SMILES on row {index + 2}")
            result[f'{row["target"]}:{index}'] = {"smiles": row["smiles"], "keys": keys}
    return result


def pmo_references(path):
    """Read literal rediscovery/similarity target SMILES from installed TDC."""
    tree = ast.parse(path.read_text())
    result = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if not isinstance(call.func, ast.Name) or call.func.id not in {
            "rediscovery_meta", "similarity_meta"
        }:
            continue
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        smi_node = next((kw.value for kw in call.keywords if kw.arg == "target_smiles"), None)
        if not isinstance(smi_node, ast.Constant) or not isinstance(smi_node.value, str):
            continue
        keys = molecule_keys(smi_node.value)
        if keys is None:
            raise ValueError(f"Invalid PMO target in {path}: {node.targets[0].id}")
        result[f"pmo:{node.targets[0].id}"] = {"smiles": smi_node.value, "keys": keys}
    return result


def has_alias(text, aliases):
    return any(re.search(r"(?<![\w])" + re.escape(alias) + r"(?![\w])",
                         text, flags=re.IGNORECASE) for alias in aliases)


def target_catalog(db_path, descriptions):
    """Candidate mapping by name; must be curated against assay biology."""
    from build_stage2_chembl_opt_data import filter as legacy_filter

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    rows = conn.execute(
        "SELECT tid, chembl_id, pref_name, target_type, organism FROM target_dictionary"
    )
    result = defaultdict(list)
    for tid, chembl_id, name, kind, organism in rows:
        for target, aliases in TARGETS.items():
            if has_alias(name, aliases):
                desc = descriptions.get(str(tid), {}).get("description", "")
                primary = chembl_id == PRIMARY_CHEMBL_IDS[target]
                synonyms = []
                if primary:
                    synonyms = [dict(name=synonym, type=syn_type) for synonym, syn_type in
                                conn.execute(
                                    "SELECT DISTINCT cs.component_synonym, cs.syn_type "
                                    "FROM target_components tc JOIN component_synonyms cs "
                                    "ON tc.component_id=cs.component_id WHERE tc.tid=? "
                                    "AND cs.syn_type != 'EC_NUMBER' ORDER BY cs.syn_type, cs.component_synonym",
                                    (tid,))]
                result[target].append({
                    "tid": tid, "chembl_id": chembl_id, "name": name,
                    "type": kind, "organism": organism,
                    "primary_human_target": primary, "component_synonyms": synonyms,
                    "legacy_filter_matches": legacy_filter(desc),
                })
    conn.close()
    return dict(result)


def audit_file(path, refs):
    summary = {"rows": 0, "task_counts": Counter(), "text_hits": Counter(),
               "molecules": 0, "invalid_or_fragments": 0,
               "exact_stereo": Counter(), "exact_no_stereo": Counter(),
               "scaffold": Counter(), "examples": defaultdict(list)}
    ref_by_stereo = defaultdict(list)
    ref_by_plain = defaultdict(list)
    ref_by_scaffold = defaultdict(list)
    for label, ref in refs.items():
        stereo, plain, scaffold = ref["keys"]
        ref_by_stereo[stereo].append(label)
        ref_by_plain[plain].append(label)
        if scaffold:
            ref_by_scaffold[scaffold].append(label)
    with path.open("rb") as handle:
        for row_number, row in enumerate(ijson.items(handle, "item"), 1):
            summary["rows"] += 1
            task = row.get("task", "unknown")
            summary["task_counts"][task] += 1
            for field in ("instruction", "input", "output"):
                text = row.get(field, "")
                if not isinstance(text, str):
                    continue
                # These are text-only hits; a target ID cannot be inferred from them.
                if field != "output":
                    for target, aliases in TARGETS.items():
                        if has_alias(text, aliases):
                            summary["text_hits"][target] += 1
                for smi in SMILES_TAG.findall(text):
                    keys = molecule_keys(smi)
                    if keys is None:
                        summary["invalid_or_fragments"] += 1
                        continue
                    summary["molecules"] += 1
                    stereo, plain, scaffold = keys
                    for category, labels in (
                        ("exact_stereo", ref_by_stereo.get(stereo, ())),
                        ("exact_no_stereo", ref_by_plain.get(plain, ())),
                        ("scaffold", ref_by_scaffold.get(scaffold, ())),
                    ):
                        for label in labels:
                            summary[category][label] += 1
                            examples = summary["examples"][label]
                            if len(examples) < 5:
                                examples.append({"row": row_number, "task": task,
                                                 "field": field, "match": category,
                                                 "smiles": smi})
            if row_number % 100000 == 0:
                print(f"{path.name}: {row_number} rows", flush=True)
    return summary


def audit_mmp_source(path, catalog, refs):
    """Count retained ID-labeled MMP records before SFT sampling."""
    ids = {entry["tid"]: (target, entry)
           for target, entries in catalog.items() for entry in entries}
    with path.open("rb") as handle:
        pairs = pickle.load(handle)
    result = {"total_pairs": len(pairs), "targets": defaultdict(lambda: {
        "pairs": 0, "compounds": set(), "primary_pairs": 0,
        "legacy_filter_missed_pairs": 0})}
    for pair in pairs:
        info = ids.get(pair["tid"])
        if info is None:
            continue
        target, entry = info
        stats = result["targets"][target]
        stats["pairs"] += 1
        stats["compounds"].update((pair["smi_a"], pair["smi_b"]))
        stats["primary_pairs"] += entry["primary_human_target"]
        stats["legacy_filter_missed_pairs"] += not entry["legacy_filter_matches"]
    ref_plain = defaultdict(list)
    ref_scaffold = defaultdict(list)
    for label, ref in refs.items():
        ref_plain[ref["keys"][1]].append(label)
        if ref["keys"][2]:
            ref_scaffold[ref["keys"][2]].append(label)
    for stats in result["targets"].values():
        compounds = stats.pop("compounds")
        stats["unique_raw_smiles"] = len(compounds)
        exact, scaffold = Counter(), Counter()
        for smi in compounds:
            keys = molecule_keys(smi)
            if keys is None:
                continue
            for label in ref_plain.get(keys[1], ()):
                exact[label] += 1
            for label in ref_scaffold.get(keys[2], ()):
                scaffold[label] += 1
        stats["reference_exact_no_stereo"] = exact
        stats["reference_scaffold"] = scaffold
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+",
                        default=[ROOT / "sme_data" / name for name in DEFAULT_FILES])
    parser.add_argument("--db", type=Path, default=ROOT / "chembl_36/chembl_36_sqlite/chembl_36.db")
    parser.add_argument("--descriptions", type=Path,
                        default=ROOT / "sme_data/chembl_target_descriptions.json")
    parser.add_argument("--actives", type=Path, default=ROOT / "eval_lead/docking/actives.csv")
    parser.add_argument("--pmo-source", type=Path,
                        help="Installed TDC oracle.py; read literal rediscovery/similarity targets")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-only", action="store_true",
                        help="Audit ID-labeled ChEMBL MMP source instead of final SFT files")
    parser.add_argument("--mmp", type=Path, default=ROOT / "sme_data/chembl_mmp_data.pkl")
    parser.add_argument("--reuse-training-report", type=Path,
                        help="Retain an earlier long-running scan and refresh its target catalog")
    args = parser.parse_args()
    with args.descriptions.open() as handle:
        descriptions = json.load(handle)
    refs = references(args.actives)
    if args.pmo_source:
        refs.update(pmo_references(args.pmo_source))
    limitations = ["ChEMBL IDs are not retained in final training JSON",
                   "Text alias hits are not definitive target assignments",
                   "PMO bioactivity oracle training data and non-literal MPO targets are not compared"]
    if not args.pmo_source:
        limitations.append("Only docking seeds are used for structure overlap")
    report = {"limitations": limitations,
              "targets": target_catalog(args.db, descriptions),
              "references": {k: {"smiles": v["smiles"]} for k, v in refs.items()},
              "training": {}}
    if args.reuse_training_report:
        with args.reuse_training_report.open() as handle:
            prior = json.load(handle)
        report["training"] = prior["training"]
    elif args.source_only:
        print(f"Auditing ID-labeled source {args.mmp}", flush=True)
        report["mmp_source"] = audit_mmp_source(args.mmp, report["targets"], refs)
    else:
        for path in args.train:
            if not path.is_file():
                raise FileNotFoundError(path)
            print(f"Auditing {path}", flush=True)
            report["training"][str(path)] = audit_file(path, refs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        json.dump(report, handle, indent=2)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
