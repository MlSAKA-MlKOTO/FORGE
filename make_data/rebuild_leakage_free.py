"""Rebuild stage 1/2 training data with target-ID and molecule holdouts.

Run from the repository root with the SME environment (RDKit, ijson, PyYAML)::

    python make_data/rebuild_leakage_free.py manifest
    python make_data/rebuild_leakage_free.py mmp
    python make_data/rebuild_leakage_free.py build
    python make_data/rebuild_leakage_free.py assemble
    python make_data/rebuild_leakage_free.py verify

Every output lives in a new directory; no source data or checkpoint is changed.
The manifest is frozen before any filtering, so all stages use identical rules.
"""

import argparse
import ast
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import sqlite3
import subprocess
import sys

import ijson
from rdkit import Chem, RDLogger

from audit_training_overlap import SMILES_TAG, ROOT, PRIMARY_CHEMBL_IDS, target_catalog

RDLogger.DisableLog("rdApp.*")
DATA = ROOT / "sme_data"
DEFAULT_OUTPUT = DATA / "leakage_free_v4"
ORACLE_SOURCE = Path(sys.executable).resolve().parents[1] / "lib" / (
    f"python{sys.version_info.major}.{sys.version_info.minor}"
) / "site-packages/tdc/chem_utils/oracle/oracle.py"
TEST_INPUTS = (
    DATA / "single_opt_test2.json",
    DATA / "test_drd_qed.json",
    DATA / "test_chemcot_frag.json",
)
# Some selectivity groups do not expose target_components in ChEMBL 36.
REQUIRED_IDS = {"drd2": {72, 104754, 105041}, "jnk3": {11408},
                "gsk3b": {10197}, "parp1": {11663}, "fa7": {12000},
                "5ht1b": {106}, "braf": {100126}, "jak2": {10938}}
TEXT_FIELDS = ("instruction", "input", "output")


@lru_cache(maxsize=500000)
def structure_key(smiles):
    """Canonical largest fragment without stereochemistry (also catches stereoisomers)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        return None
    parent = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms())
    return Chem.MolToSmiles(parent, isomericSmiles=False)


def row_molecules(row):
    for field in TEXT_FIELDS:
        value = row.get(field, "")
        if isinstance(value, str):
            yield from SMILES_TAG.findall(value)
    for field in ("smiles", "src_smi", "tgt_smi"):
        value = row.get(field)
        if isinstance(value, str) and value:
            yield value


def oracle_molecules(path):
    """Parse literal TDC benchmark structures without importing its oracle models."""
    tree = ast.parse(path.read_text())
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                continue
            if isinstance(value, str):
                constants[node.targets[0].id] = value
    molecules = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            call = node.value
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                continue
            if call.func.id not in ("rediscovery_meta", "similarity_meta", "median_meta"):
                continue
            for kw in call.keywords:
                if kw.arg not in ("target_smiles", "target_smiles_1", "target_smiles_2"):
                    continue
                value = kw.value.value if isinstance(kw.value, ast.Constant) else (
                    constants.get(kw.value.id) if isinstance(kw.value, ast.Name) else None)
                if isinstance(value, str):
                    molecules[f"pmo:{node.targets[0].id}:{kw.arg}"] = value
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.endswith("_mpo"):
            for inner in ast.walk(node):
                if not isinstance(inner, ast.Assign):
                    continue
                for target in inner.targets:
                    if not isinstance(target, ast.Name) or not target.id.endswith("_smiles"):
                        continue
                    try:
                        value = ast.literal_eval(inner.value)
                    except (ValueError, TypeError, SyntaxError):
                        continue
                    if isinstance(value, str):
                        molecules[f"pmo:{node.name}:{target.id}"] = value
    if not any("celecoxib" in name for name in molecules):
        raise ValueError(f"TDC oracle source did not contain expected benchmark references: {path}")
    return molecules


def make_manifest(output, db_path, descriptions_path, oracle_path):
    with descriptions_path.open() as handle:
        catalog = target_catalog(db_path, json.load(handle))
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    excluded = {}
    for target, entries in catalog.items():
        primary = next(e for e in entries if e["chembl_id"] == PRIMARY_CHEMBL_IDS[target])
        primary_name = primary["name"].casefold()
        included = {}
        for entry in entries:
            if (entry["type"] != "SINGLE PROTEIN" or
                    entry["name"].casefold() == primary_name or
                    entry["name"].casefold().startswith(primary_name + " splice variant")):
                included[entry["tid"]] = {k: entry[k] for k in
                                          ("tid", "chembl_id", "name", "type", "organism")}
                included[entry["tid"]]["matched_by"] = "target_name"
        genes = [s["name"] for s in primary["component_synonyms"] if s["type"] == "GENE_SYMBOL"]
        if not genes:
            raise ValueError(f"Primary target has no gene symbol: {target}")
        for gene in genes:
            rows = conn.execute(
                "SELECT DISTINCT td.tid, td.chembl_id, td.pref_name, td.target_type, td.organism "
                "FROM target_dictionary td JOIN target_components tc ON tc.tid=td.tid "
                "JOIN component_synonyms cs ON cs.component_id=tc.component_id "
                "WHERE cs.syn_type='GENE_SYMBOL' AND cs.component_synonym=?", (gene,))
            for tid, chembl_id, name, kind, organism in rows:
                included[tid] = {"tid": tid, "chembl_id": chembl_id, "name": name,
                                 "type": kind, "organism": organism,
                                 "matched_by": f"component_gene_symbol:{gene}"}
        excluded[target] = sorted(included.values(), key=lambda e: e["tid"])
        if primary["tid"] not in included:
            raise ValueError(f"Missing primary target {target}")
        if not REQUIRED_IDS[target].issubset(included):
            raise ValueError(f"Missing known related IDs for {target}: {REQUIRED_IDS[target] - included.keys()}")
    conn.close()
    refs = {}
    with (ROOT / "eval_lead/docking/actives.csv").open(newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            refs[f'docking:{row["target"]}:{index}'] = row["smiles"]
    refs.update(oracle_molecules(oracle_path))
    ref_sources = {"docking": "eval_lead/docking/actives.csv",
                   "pmo": str(oracle_path), "downstream_fixed_tests": [str(p) for p in TEST_INPUTS],
                   "explicitly_not_held_out": [str(DATA / "stage1_final_test.json")]}
    by_key = {}
    for label, smiles in refs.items():
        key = structure_key(smiles)
        if key is None:
            raise ValueError(f"Invalid benchmark molecule {label}: {smiles}")
        by_key.setdefault(key, []).append(label)
    test_counts = {}
    for test_path in TEST_INPUTS:
        count = 0
        with test_path.open("rb") as handle:
            for row in ijson.items(handle, "item"):
                for smiles in row_molecules(row):
                    key = structure_key(smiles)
                    if key is not None:
                        by_key.setdefault(key, [])
                        count += 1
        test_counts[str(test_path)] = count
    manifest = {
        "policy": "target_id_and_exact_parent_no_stereo; no scaffold exclusion",
        "target_ids": excluded,
        "reference_sources": ref_sources,
        "named_references": refs,
        "fixed_test_molecule_occurrences": test_counts,
        "exact_structure_keys": sorted(by_key),
        "database": str(db_path),
        "oracle_sha256": hashlib.sha256(oracle_path.read_bytes()).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "exclusion_manifest.json"
    with path.open("x") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Manifest: {len(by_key)} structures, {sum(map(len, excluded.values()))} target IDs -> {path}", flush=True)


def load_manifest(output):
    with (output / "exclusion_manifest.json").open() as handle:
        manifest = json.load(handle)
    ids = {e["tid"] for entries in manifest["target_ids"].values() for e in entries}
    keys = set(manifest["exact_structure_keys"])
    return manifest, ids, keys


def filter_mmp(output):
    _, ids, keys = load_manifest(output)
    source = DATA / "chembl_mmp_data.pkl"
    with source.open("rb") as handle:
        pairs = pickle.load(handle)
    reasons = Counter()
    kept = []
    for index, pair in enumerate(pairs, 1):
        if pair["tid"] in ids:
            reasons["target_id"] += 1
        elif any(structure_key(pair[name]) in keys for name in ("smi_a", "smi_b")):
            reasons["exact_structure"] += 1
        else:
            kept.append(pair)
        if index % 5_000_000 == 0:
            print(f"MMP: {index:,}/{len(pairs):,}", flush=True)
    path = output / "chembl_mmp_data.pkl"
    with path.open("xb") as handle:
        pickle.dump(kept, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (output / "mmp_filter_counts.json").open("x") as handle:
        json.dump({"input_pairs": len(pairs), "retained_pairs": len(kept),
                   "removed_by_priority": dict(reasons)}, handle, indent=2)
    print(f"MMP: kept {len(kept):,}/{len(pairs):,} -> {path}", flush=True)


def run_builder(script, *args):
    subprocess.run([sys.executable, script, *map(str, args)],
                   cwd=ROOT / "make_data", check=True)


def build_sources(output):
    mmp = output / "chembl_mmp_data.pkl"
    if not mmp.is_file():
        raise FileNotFoundError(mmp)
    desc = DATA / "chembl_target_descriptions.json"
    specs = (
        ("build_stage1_icl_data.py", "stage1_icl_train.json",
         ("--mmp_data", mmp, "--target_descs", desc, "--rdkit_raw",
          DATA / "rdkit_fragment_attributions_raw.pkl", "--seed", 42)),
        ("build_stage2_chembl_opt_data.py", "stage2_chembl_opt_train.json",
         ("--mmp_path", mmp, "--desc_path", desc)),
        ("build_stage2_chembl_opt_shufflefrag_data.py", "stage2_chembl_opt_shufflefrag_train.json",
         ("--mmp_path", mmp, "--desc_path", desc)),
    )
    for script, expected, args in specs:
        if (output / expected).exists():
            raise FileExistsError(f"Refusing to overwrite {output / expected}")
        print(f"Building {expected} from filtered MMP", flush=True)
        run_builder(script, *args, "--output_dir", output)


def row_excluded(row, keys):
    return any((key := structure_key(smi)) is not None and key in keys
               for smi in row_molecules(row))


def write_filtered_json(inputs, dest, keys):
    """Filter every input, output and ICL demonstration before final mixing."""
    total = kept = 0
    rejected = Counter()
    with dest.open("x") as handle:
        handle.write("[")
        for path, repeats in inputs:
            with path.open("rb") as source:
                for row in ijson.items(source, "item"):
                    total += 1
                    if row_excluded(row, keys):
                        rejected[row.get("task", "unknown")] += repeats
                        continue
                    encoded = json.dumps(row, ensure_ascii=True)
                    for _ in range(repeats):
                        if kept:
                            handle.write(",")
                        handle.write(encoded)
                        kept += 1
                    if total % 100_000 == 0:
                        print(f"{dest.name}: {total:,} source rows", flush=True)
        handle.write("]")
    return {"input_rows": total, "retained_rows_with_repeats": kept,
            "removed_by_task_with_repeats": dict(rejected)}


def assemble(output):
    _, _, keys = load_manifest(output)
    stage1_raw = output / "stage1_final_train.json"
    if stage1_raw.exists():
        raise FileExistsError(f"Refusing to overwrite {stage1_raw}")
    run_builder("build_stage1_all.py", "--gnn_data", DATA / "stage1_all_train.json",
                "--rdkit_data", DATA / "stage1_rdkit_train.json",
                "--icl_data", output / "stage1_icl_train.json",
                "--mol_instruct", DATA / "Molecule-oriented_Instructions/description_guided_molecule_design_smiles.json",
                "--gnn_test", DATA / "stage1_all_test.json",
                "--rdkit_test", DATA / "stage1_rdkit_test.json",
                "--icl_test", output / "stage1_icl_test.json",
                "--output_dir", output, "--seed", 42)
    jobs = {
        "stage1_clean_train.json": [(stage1_raw, 1)],
        "stage2_clean_train.json": [(output / "stage2_chembl_opt_train.json", 1),
                                    (DATA / "stage2_pmo_sme_opt_train.json", 2)],
        "stage2_shufflefrag_clean_train.json": [(output / "stage2_chembl_opt_shufflefrag_train.json", 1),
                                                (DATA / "stage2_pmo_sme_opt_shufflefrag_train.json", 2)],
        "stage2_sme_multiturn_clean_train.json": [(DATA / "stage2_sme_multiturn_train.json", 1)],
        "drd_qed_frag_clean_train.json": [(DATA / "train_drd_qed_frag.json", 1)],
        "drd_qed_e2e_clean_train.json": [(DATA / "train_drd_qed_e2e.json", 1)],
    }
    counts = {}
    for name, inputs in jobs.items():
        counts[name] = write_filtered_json(inputs, output / name, keys)
    with (output / "final_filter_counts.json").open("x") as handle:
        json.dump(counts, handle, indent=2)


def verify(output):
    manifest, excluded_ids, keys = load_manifest(output)
    with (output / "chembl_mmp_data.pkl").open("rb") as handle:
        pairs = pickle.load(handle)
    bad_ids = sum(p["tid"] in excluded_ids for p in pairs)
    bad_pairs = sum(any(structure_key(p[field]) in keys for field in ("smi_a", "smi_b"))
                    for p in pairs)
    results = {"mmp_target_id_hits": bad_ids, "mmp_exact_hits": bad_pairs,
               "manifest_structure_count": len(manifest["exact_structure_keys"])}
    for name in ("stage1_clean_train.json", "stage2_clean_train.json",
                 "stage2_shufflefrag_clean_train.json", "stage2_sme_multiturn_clean_train.json",
                 "drd_qed_frag_clean_train.json", "drd_qed_e2e_clean_train.json"):
        rows = hits = 0
        with (output / name).open("rb") as handle:
            for row in ijson.items(handle, "item"):
                rows += 1
                hits += row_excluded(row, keys)
        results[name] = {"rows": rows, "exact_hits": hits}
        print(f"Verified {name}: {rows:,} rows, {hits} exact matches", flush=True)
    with (output / "verification.json").open("x") as handle:
        json.dump(results, handle, indent=2)
    if bad_ids or bad_pairs or any(v["exact_hits"] for v in results.values() if isinstance(v, dict)):
        raise RuntimeError(f"Verification found leakage: {results}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("manifest", "mmp", "build", "assemble", "verify"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--oracle-source", type=Path, default=ORACLE_SOURCE)
    parser.add_argument("--db", type=Path, default=ROOT / "chembl_36/chembl_36_sqlite/chembl_36.db")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == DATA.resolve() or output == ROOT.resolve():
        parser.error("Output must be a separate new directory")
    if args.step == "manifest":
        make_manifest(output, args.db, DATA / "chembl_target_descriptions.json", args.oracle_source)
    else:
        if not (output / "exclusion_manifest.json").is_file():
            parser.error("Generate the manifest first")
        {"mmp": filter_mmp, "build": build_sources,
         "assemble": assemble, "verify": verify}[args.step](output)


if __name__ == "__main__":
    main()
