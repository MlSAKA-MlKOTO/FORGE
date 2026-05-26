"""
Build Qwen ChatML training data from SME trajectories.

Same data & processing as make_stage1.5_data.ipynb, but outputs Qwen natural
language format (via generate_qwen_data) instead of ChemLactica special tags.

Output example:
  input:  "Properties:\nTPSA: 62.40\nSA Score: 4.19\n\nSimilar molecules:\n\"mol_A\" (similarity: 0.78)"
  output: "Modification: *F >> *N1CC1\nResult: \"...\""

Usage:
  python build_sme_qwen_data.py [--sme_data_dir ../sme_data] [--output ../sme_data/pmo_pretrain_qwen.json]
"""

import os
import sys
import re
import random
import pickle as pkl
import argparse
from collections import defaultdict
from multiprocessing import Pool as MPPool

import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, QED, AllChem, RDConfig

sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
from sascorer import calculateScore

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from text_format_utils import generate_qwen_data


# ── Config (same as make_stage1.5_data.ipynb) ────────────────────────────────

SME_PROPERTIES = [
    # All scores transformed so higher = better (aligned with PMO convention)
    ('ESOL',         'higher', lambda x: x),
    ('BBBP',         'higher', lambda x: x),
    ('hERG',         'lower',  lambda x: 1 - x),        # flip
    ('lipop',        'higher', lambda x: x),
    ('Mutagenicity', 'lower',  lambda x: 1 - x),        # flip
]


# ── Helpers (copied from notebook) ───────────────────────────────────────────

def remove_isotope_and_brackets_safely(match):
    content = match.group(1)
    organic_subset = {'B', 'C', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I'}
    if content in organic_subset:
        return content
    return f'[{content}]'


def compute_similarity(smiles1, smiles2):
    mol1 = Chem.MolFromSmiles(smiles1)
    mol2 = Chem.MolFromSmiles(smiles2)
    fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2)
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def calculate_molecular_properties(smiles_string):
    mol = Chem.MolFromSmiles(smiles_string)
    if mol is None:
        return None
    return {
        "QED":    QED.qed(mol),
        "SAS":    calculateScore(mol),
        "WEIGHT": Descriptors.MolWt(mol),
        "CLOGP":  Descriptors.MolLogP(mol),
        "TPSA":   Descriptors.TPSA(mol),
    }


# Global variables set per-property before multiprocessing
_current_property = None
_current_transform = None


def process_data(data):
    """Extract per-step records from one trajectory (same logic as notebook)."""
    prop = _current_property
    transform = _current_transform
    datas = []
    f = pd.DataFrame(data)
    for i in range(len(f) - 1):
        try:
            src_val = float(transform(f['input_value'][i]))
            tgt_val = float(transform(f['input_value'][i + 1]))

            # Only keep pairs where target is strictly better
            if tgt_val <= src_val:
                continue

            modification = ' >> '.join(f['sub_change'][i][0].split('->'))
            smiles = re.sub(
                r'\[\d+(.*?)\]', remove_isotope_and_brackets_safely,
                f['input'][i + 1],
            )
            lite_properties = calculate_molecular_properties(smiles)
            if lite_properties is None or lite_properties['QED'] < 0.5:
                continue
            result = {
                "SMILES": smiles,
                "related": [
                    {"SMILES": s, "similarity": compute_similarity(smiles, s)}
                    for s in f['input'] if s != smiles
                ],
                "experimental": [
                    {"PROPERTY_NAME": prop,
                     "PROPERTY_VALUE": '%.2f' % tgt_val}
                ],
                "MODIFY": modification,
            }
            result.update(lite_properties)
            datas.append(result)
        except Exception:
            pass
    return datas


def random_drop(r):
    """Randomly drop properties (same as notebook)."""
    rr = r.copy()
    for key in ["QED", "SAS", "WEIGHT", "CLOGP", "TPSA", "experimental", "related"]:
        if key in rr and random.random() > 0.5:
            del rr[key]
    return rr


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sme_data_dir", default="../sme_data")
    p.add_argument("--output", default="../sme_data/pmo_pretrain_qwen.json")
    p.add_argument("--max_per_modify", type=int, default=5)
    p.add_argument("--n_workers", type=int, default=23)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    global _current_property, _current_transform

    # Step 1: extract per-step records from all trajectories
    print("=== Extracting records from SME trajectories ===")
    results = []
    for prop_name, mode, transform in SME_PROPERTIES:
        pkl_path = os.path.join(args.sme_data_dir,
                                f'results_{prop_name}_{mode}_minmax.pickle')
        if not os.path.exists(pkl_path):
            print(f"  WARNING: {pkl_path} not found, skipping")
            continue

        data = pkl.load(open(pkl_path, 'rb'))
        print(f"  {prop_name} ({mode}): {len(data)} trajectories")

        _current_property = prop_name
        _current_transform = transform
        with MPPool(args.n_workers) as pool:
            res = pool.map(process_data, data)
        for r in res:
            results.extend(r)

    print(f"  Total records: {len(results)}")

    # Step 2: shuffle & deduplicate by modification pattern
    random.shuffle(results)
    modifies = defaultdict(int)
    filtered_results = []
    for r in results:
        if modifies[r['MODIFY']] >= args.max_per_modify:
            continue
        modifies[r['MODIFY']] += 1
        filtered_results.append(r)
    print(f"  After dedup (max {args.max_per_modify}/modify): {len(filtered_results)}")

    # Step 3: format as Qwen ChatML
    print("=== Formatting as Qwen data ===")
    rng = np.random.default_rng(seed=args.seed)
    train_data = []
    for r in filtered_results:
        rr = random_drop(r)
        sample = generate_qwen_data(rr, rng)
        train_data.append(sample)

    print(f"  Final samples: {len(train_data)}")

    # Step 4: save
    import json
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(train_data, f)
    print(f"  Saved: {args.output}")

    # Show examples
    print("\n=== Examples ===")
    for i in range(min(3, len(train_data))):
        s = train_data[i]
        print(f"\n--- Example {i} ---")
        print(f"INPUT:\n{s['input']}")
        print(f"OUTPUT:\n{s['output']}")


if __name__ == "__main__":
    main()
