"""
ChEMBL MMPA Pipeline: Extract Matched Molecular Pairs from ChEMBL 36
and target text descriptions for ICL training data.

Changes from v1:
- Support maxCuts=1,2 for richer fragment transformations
- Remove SINGLE PROTEIN restriction: include PROTEIN COMPLEX, CELL-LINE, ORGANISM, etc.
- Use censored data (> / <) to construct inactive/bound pairs as negative samples
- Confidence threshold lowered to 4 for broader coverage

Usage:
    python extract_chembl_mmp.py [--db_path ...] [--min_compounds 20] [--n_cores 24]
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'amlt_task'))

import sqlite3
import pickle as pkl
import json
import argparse
import math
import re
from collections import defaultdict
from multiprocessing import cpu_count

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMMPA, DataStructs, AllChem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from joblib import Parallel, delayed
from tqdm import tqdm

# Target types to include (exclude noise: NON-MOLECULAR, NUCLEIC-ACID, TISSUE, etc.)
VALID_TARGET_TYPES = (
    'SINGLE PROTEIN',               # 8151 targets, 3.3M activities (core)
    'CELL-LINE',                     # 1690 targets, 555K (cytotoxicity IC50, e.g. MCF7, A549)
    'ORGANISM',                      # 520 targets, 266K (antimicrobial/antiviral, e.g. P.falciparum, HIV)
    'PROTEIN COMPLEX',               # 468 targets, 92K
    'PROTEIN FAMILY',                # 270 targets, 48K
    'PROTEIN-PROTEIN INTERACTION',   # 206 targets, 60K
    'PROTEIN COMPLEX GROUP',         # 43 targets, 16K
    'SELECTIVITY GROUP',             # 30 targets, 905
    'CHIMERIC PROTEIN',              # 22 targets, 1.6K
)


# ---------------------------------------------------------------------------
# Step 1: SQL extraction
# ---------------------------------------------------------------------------
def extract_activities(db_path, min_compounds_per_tid=20, min_confidence=4):
    """Extract activities with pChEMBL values. Includes exact (=) and censored (>, <) data."""
    print("Extracting activities from ChEMBL...")
    db = sqlite3.connect(db_path)

    target_types_sql = ','.join(f"'{t}'" for t in VALID_TARGET_TYPES)

    # --- Exact measurements (relation = '=') ---
    query_exact = f"""
    SELECT
        cs.canonical_smiles,
        act.pchembl_value,
        act.standard_relation,
        act.standard_type,
        act.assay_id,
        a.tid,
        td.pref_name AS target_name,
        td.target_type,
        td.organism
    FROM activities act
    JOIN compound_structures cs ON act.molregno = cs.molregno
    JOIN assays a ON act.assay_id = a.assay_id
    JOIN target_dictionary td ON a.tid = td.tid
    WHERE act.pchembl_value IS NOT NULL
      AND act.standard_relation = '='
      AND a.confidence_score >= {min_confidence}
      AND td.target_type IN ({target_types_sql})
      AND cs.canonical_smiles IS NOT NULL
    """
    df_exact = pd.read_sql_query(query_exact, db)
    df_exact['data_type'] = 'exact'
    print(f"  Exact activities: {len(df_exact)}")

    # --- Censored measurements (inactive compounds with IC50/Ki > threshold) ---
    # Convert standard_value (nM) to pChEMBL: pChEMBL = 9 - log10(value_nM)
    query_inactive = f"""
    SELECT
        cs.canonical_smiles,
        act.standard_value,
        act.standard_relation,
        act.standard_type,
        act.assay_id,
        a.tid,
        td.pref_name AS target_name,
        td.target_type,
        td.organism
    FROM activities act
    JOIN compound_structures cs ON act.molregno = cs.molregno
    JOIN assays a ON act.assay_id = a.assay_id
    JOIN target_dictionary td ON a.tid = td.tid
    WHERE act.standard_value IS NOT NULL
      AND act.standard_relation = '>'
      AND act.standard_value >= 10000
      AND act.standard_type IN ('IC50', 'Ki', 'EC50', 'Kd')
      AND act.standard_units = 'nM'
      AND a.confidence_score >= {min_confidence}
      AND td.target_type IN ({target_types_sql})
      AND cs.canonical_smiles IS NOT NULL
    """
    df_inactive = pd.read_sql_query(query_inactive, db)
    # Convert to pChEMBL scale (upper bound since actual activity is even worse)
    df_inactive['pchembl_value'] = df_inactive['standard_value'].apply(
        lambda x: 9 - math.log10(max(x, 1))
    )
    df_inactive['data_type'] = 'inactive_bound'  # pChEMBL is an upper bound
    print(f"  Inactive censored (>10μM): {len(df_inactive)}")

    # --- Active censored (IC50 < threshold, i.e., very potent) ---
    query_active = f"""
    SELECT
        cs.canonical_smiles,
        act.standard_value,
        act.standard_relation,
        act.standard_type,
        act.assay_id,
        a.tid,
        td.pref_name AS target_name,
        td.target_type,
        td.organism
    FROM activities act
    JOIN compound_structures cs ON act.molregno = cs.molregno
    JOIN assays a ON act.assay_id = a.assay_id
    JOIN target_dictionary td ON a.tid = td.tid
    WHERE act.standard_value IS NOT NULL
      AND act.standard_relation = '<'
      AND act.standard_value <= 100
      AND act.standard_type IN ('IC50', 'Ki', 'EC50', 'Kd')
      AND act.standard_units = 'nM'
      AND a.confidence_score >= {min_confidence}
      AND td.target_type IN ({target_types_sql})
      AND cs.canonical_smiles IS NOT NULL
    """
    df_active = pd.read_sql_query(query_active, db)
    df_active['pchembl_value'] = df_active['standard_value'].apply(
        lambda x: 9 - math.log10(max(x, 0.001))
    )
    df_active['data_type'] = 'active_bound'  # pChEMBL is a lower bound
    print(f"  Active censored (<100nM): {len(df_active)}")

    db.close()

    # Combine all
    cols = ['canonical_smiles', 'pchembl_value', 'standard_relation', 'standard_type',
            'assay_id', 'tid', 'target_name', 'target_type', 'organism', 'data_type']
    df = pd.concat([df_exact[cols], df_inactive[cols], df_active[cols]], ignore_index=True)

    # Filter targets with enough compounds
    tid_counts = df.groupby('tid')['canonical_smiles'].nunique()
    valid_tids = tid_counts[tid_counts >= min_compounds_per_tid].index
    df = df[df['tid'].isin(valid_tids)]
    print(f"\n  Combined activities: {len(df)}")
    print(f"  Unique targets: {df['tid'].nunique()}")
    print(f"  Target type breakdown:")
    for tt, count in df.groupby('target_type')['tid'].nunique().items():
        print(f"    {tt}: {count} targets")

    return df


def extract_target_descriptions(db_path):
    """Extract rich text descriptions for ALL target types (not just single protein)."""
    print("Extracting target descriptions...")
    db = sqlite3.connect(db_path)

    target_types_sql = ','.join(f"'{t}'" for t in VALID_TARGET_TYPES)

    # Target basic info + optional protein classification
    query_targets = f"""
    SELECT DISTINCT
        td.tid,
        td.pref_name AS target_name,
        td.target_type,
        td.organism,
        pc.pref_name AS protein_family,
        pc.protein_class_desc AS protein_class_path
    FROM target_dictionary td
    LEFT JOIN target_components tc ON td.tid = tc.tid
    LEFT JOIN component_class cc ON tc.component_id = cc.component_id
    LEFT JOIN protein_classification pc ON cc.protein_class_id = pc.protein_class_id
    WHERE td.target_type IN ({target_types_sql})
    """
    df_targets = pd.read_sql_query(query_targets, db)

    # Drug mechanisms
    query_mech = """
    SELECT DISTINCT dm.tid, dm.mechanism_of_action
    FROM drug_mechanism dm WHERE dm.tid IS NOT NULL
    """
    df_mech = pd.read_sql_query(query_mech, db)

    # Drug indications
    query_ind = """
    SELECT DISTINCT a.tid, di.mesh_heading
    FROM drug_indication di
    JOIN compound_records cr ON di.record_id = cr.record_id
    JOIN activities act ON cr.molregno = act.molregno
    JOIN assays a ON act.assay_id = a.assay_id
    WHERE a.tid IS NOT NULL AND di.mesh_heading IS NOT NULL
    LIMIT 200000
    """
    try:
        df_ind = pd.read_sql_query(query_ind, db)
    except Exception:
        df_ind = pd.DataFrame(columns=['tid', 'mesh_heading'])

    db.close()

    # Build description dict
    descriptions = {}
    for tid, group in df_targets.groupby('tid'):
        row = group.iloc[0]
        desc_parts = [f"Target: {row['target_name']}"]

        if pd.notna(row.get('target_type')):
            desc_parts.append(f"Type: {row['target_type']}")
        if pd.notna(row.get('organism')):
            desc_parts.append(f"Organism: {row['organism']}")

        families = group['protein_family'].dropna().unique().tolist()
        if families:
            desc_parts.append(f"Protein family: {', '.join(families[:3])}")

        class_paths = group['protein_class_path'].dropna().unique().tolist()
        if class_paths:
            desc_parts.append(f"Classification: {class_paths[0]}")

        tid_mechs = df_mech[df_mech['tid'] == tid]
        if len(tid_mechs) > 0:
            mechs = tid_mechs['mechanism_of_action'].dropna().unique().tolist()
            if mechs:
                desc_parts.append(f"Known mechanisms: {'; '.join(mechs[:3])}")

        tid_inds = df_ind[df_ind['tid'] == tid]
        if len(tid_inds) > 0:
            inds = tid_inds['mesh_heading'].unique().tolist()[:5]
            if inds:
                desc_parts.append(f"Associated diseases: {', '.join(inds)}")

        descriptions[int(tid)] = {
            'target_name': row['target_name'],
            'target_type': row.get('target_type', ''),
            'organism': row.get('organism', ''),
            'description': '. '.join(desc_parts),
            'protein_families': families,
        }

    print(f"  Built descriptions for {len(descriptions)} targets")
    return descriptions


# ---------------------------------------------------------------------------
# Step 2: MMPA extraction
# ---------------------------------------------------------------------------
def _normalize_dummy(smi):
    """Convert rdMMPA dummy tokens [*:1] → [1*] to match existing training data format."""
    return re.sub(r'\[\*:(\d+)\]', r'[\1*]', smi)


def fragment_molecule(smi, max_cuts=2):
    """Fragment a molecule using rdMMPA with maxCuts=1 and optionally maxCuts=2.

    maxCuts=1: (core_empty, "fragA.fragB") - single bond cut, two pieces
    maxCuts=2: (core_smiles, "fragA.fragB") - two bond cuts, core + two variable parts
    """
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() > 70 or mol.GetNumAtoms() < 5:
            return None
        results = []

        for n_cuts in range(1, max_cuts + 1):
            cuts = rdMMPA.FragmentMol(mol, maxCuts=n_cuts, resultsAsMols=False)
            for core, chains in cuts:
                if not chains:
                    continue
                parts = chains.split('.')

                if n_cuts == 1 and len(parts) == 2:
                    # Single cut: larger part = context, smaller = variable
                    p0 = Chem.MolFromSmiles(parts[0])
                    p1 = Chem.MolFromSmiles(parts[1])
                    if p0 is None or p1 is None:
                        continue
                    if p0.GetNumAtoms() >= p1.GetNumAtoms():
                        context, variable = parts[0], parts[1]
                    else:
                        context, variable = parts[1], parts[0]
                    results.append((_normalize_dummy(context),
                                     _normalize_dummy(variable), smi, 1))

                elif n_cuts == 2 and core and len(parts) == 2:
                    # Double cut: core is the shared scaffold, each part is a variable
                    # Store both fragments as a combined variable key
                    # For MMP matching: same core + different (fragA OR fragB)
                    for part in parts:
                        p = Chem.MolFromSmiles(part)
                        if p is None or p.GetNumAtoms() > 15:
                            continue
                        results.append((_normalize_dummy(core),
                                         _normalize_dummy(part), smi, 2))

        return results if results else None
    except Exception:
        return None


def build_mmp_pairs(df, n_cores=24, min_delta=0.3, max_cuts=2):
    """Build MMP pairs from activities dataframe. Supports censored data for negative pairs."""
    print("Fragmenting molecules...")

    unique_smiles = df['canonical_smiles'].unique().tolist()
    print(f"  Unique molecules: {len(unique_smiles)}")

    frag_results = Parallel(n_jobs=n_cores, backend='loky')(
        delayed(fragment_molecule)(smi, max_cuts) for smi in tqdm(unique_smiles, desc="Fragmenting")
    )

    # Build context → [(variable_fragment, smiles, n_cuts)] mapping
    core_to_frags = defaultdict(list)
    for result in frag_results:
        if result is None:
            continue
        for context, variable, smi, n_cuts in result:
            core_to_frags[context].append((variable, smi, n_cuts))

    print(f"  Unique contexts: {len(core_to_frags)}")
    core_to_frags = {k: v for k, v in core_to_frags.items() if len(v) >= 2}
    print(f"  Contexts with >=2 molecules: {len(core_to_frags)}")

    # Build SMILES → {tid: (pchembl, data_type)} mapping
    # For exact: use mean pchembl
    # For censored: use the bound value + mark as bound
    smi_tid_map = defaultdict(dict)  # smi -> {tid: {'value': float, 'type': str}}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Building lookup"):
        smi = row['canonical_smiles']
        tid = int(row['tid'])
        data_type = row['data_type']
        pchembl = float(row['pchembl_value'])

        if tid not in smi_tid_map[smi]:
            smi_tid_map[smi][tid] = {'value': pchembl, 'type': data_type}
        else:
            existing = smi_tid_map[smi][tid]
            if existing['type'] == 'exact' and data_type == 'exact':
                # Average exact values
                existing['value'] = (existing['value'] + pchembl) / 2
            elif data_type == 'exact':
                # Exact overrides bound
                smi_tid_map[smi][tid] = {'value': pchembl, 'type': 'exact'}
            # Otherwise keep existing (prefer exact)

    # Find MMP pairs
    print("Building MMP pairs...")
    mmp_pairs = []
    for context, frag_list in tqdm(core_to_frags.items(), desc="Pairing"):
        if len(frag_list) > 200:
            frag_list = frag_list[:200]
        for i in range(len(frag_list)):
            for j in range(i + 1, len(frag_list)):
                var_a, smi_a, cuts_a = frag_list[i]
                var_b, smi_b, cuts_b = frag_list[j]
                if smi_a == smi_b or var_a == var_b:
                    continue

                tids_a = smi_tid_map.get(smi_a, {})
                tids_b = smi_tid_map.get(smi_b, {})
                shared_tids = set(tids_a.keys()) & set(tids_b.keys())

                for tid in shared_tids:
                    info_a = tids_a[tid]
                    info_b = tids_b[tid]
                    delta = info_b['value'] - info_a['value']

                    # Determine pair type and whether delta is reliable
                    type_a, type_b = info_a['type'], info_b['type']

                    if type_a == 'exact' and type_b == 'exact':
                        # Both exact: standard MMP pair
                        if abs(delta) < min_delta:
                            continue
                        pair_type = 'exact'
                    elif type_a == 'exact' and type_b == 'inactive_bound':
                        # A is active, B is confirmed inactive (IC50 > 10μM)
                        # delta is negative (B worse than A), and true delta is even more negative
                        if info_a['value'] - info_b['value'] < 1.0:
                            continue  # need big gap for confident negative
                        pair_type = 'negative'
                        delta = info_b['value'] - info_a['value']  # negative
                    elif type_a == 'inactive_bound' and type_b == 'exact':
                        # Reverse: A is inactive, B is active
                        if info_b['value'] - info_a['value'] < 1.0:
                            continue
                        pair_type = 'negative'
                        delta = info_b['value'] - info_a['value']  # positive
                    elif type_a == 'exact' and type_b == 'active_bound':
                        # B is very potent (IC50 < 100nM), A is exact
                        if info_b['value'] - info_a['value'] < 0.5:
                            continue
                        pair_type = 'positive_bound'
                        delta = info_b['value'] - info_a['value']
                    elif type_a == 'active_bound' and type_b == 'exact':
                        if info_a['value'] - info_b['value'] < 0.5:
                            continue
                        pair_type = 'positive_bound'
                        delta = info_b['value'] - info_a['value']
                    else:
                        # Both censored: skip (unreliable)
                        continue

                    mmp_pairs.append({
                        'context': context,
                        'frag_a': var_a,
                        'frag_b': var_b,
                        'smi_a': smi_a,
                        'smi_b': smi_b,
                        'tid': tid,
                        'pchembl_a': info_a['value'],
                        'pchembl_b': info_b['value'],
                        'delta_pchembl': delta,
                        'pair_type': pair_type,
                        'n_cuts': max(cuts_a, cuts_b),
                    })

    # Stats
    type_counts = defaultdict(int)
    cuts_counts = defaultdict(int)
    for p in mmp_pairs:
        type_counts[p['pair_type']] += 1
        cuts_counts[p['n_cuts']] += 1

    print(f"  Total MMP pairs: {len(mmp_pairs)}")
    print(f"  Unique targets: {len(set(p['tid'] for p in mmp_pairs))}")
    print(f"  Pair types: {dict(type_counts)}")
    print(f"  Cut counts: {dict(cuts_counts)}")
    return mmp_pairs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--db_path',
                        default='../chembl_36/chembl_36_sqlite/chembl_36.db')
    parser.add_argument('--output_dir', default='../sme_data')
    parser.add_argument('--min_compounds', type=int, default=20,
                        help='Min compounds per target to include')
    parser.add_argument('--min_delta', type=float, default=0.3,
                        help='Min |ΔpChEMBL| for exact MMP pairs')
    parser.add_argument('--min_confidence', type=int, default=4,
                        help='Min assay confidence score')
    parser.add_argument('--max_cuts', type=int, default=1,
                        help='Max bond cuts for MMPA (1 or 2)')
    parser.add_argument('--n_cores', type=int, default=min(24, cpu_count()))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Step 1: Extract activities (exact + censored)
    df = extract_activities(args.db_path, args.min_compounds, args.min_confidence)

    # Step 2: Extract target descriptions (all types)
    target_descs = extract_target_descriptions(args.db_path)

    desc_path = os.path.join(args.output_dir, 'chembl_target_descriptions.json')
    json.dump(target_descs, open(desc_path, 'w'), ensure_ascii=False, indent=2)
    print(f"Saved target descriptions to {desc_path}")

    # Step 3: Build MMP pairs
    mmp_pairs = build_mmp_pairs(df, n_cores=args.n_cores, min_delta=args.min_delta,
                                 max_cuts=args.max_cuts)

    mmp_path = os.path.join(args.output_dir, 'chembl_mmp_data.pkl')
    pkl.dump(mmp_pairs, open(mmp_path, 'wb'))
    print(f"Saved {len(mmp_pairs)} MMP pairs to {mmp_path}")

    # Summary
    tids = set(p['tid'] for p in mmp_pairs)
    print(f"\nSummary:")
    print(f"  Total MMP pairs: {len(mmp_pairs)}")
    print(f"  Unique targets: {len(tids)}")
    print(f"  Targets with descriptions: {len(set(tids) & set(target_descs.keys()))}")

    from collections import Counter
    tid_counts = Counter(p['tid'] for p in mmp_pairs)
    print(f"\n  Top 10 targets by MMP pair count:")
    for tid, count in tid_counts.most_common(10):
        name = target_descs.get(tid, {}).get('target_name', 'Unknown')
        ttype = target_descs.get(tid, {}).get('target_type', '')
        print(f"    [{ttype}] {name}: {count} pairs")


if __name__ == '__main__':
    main()