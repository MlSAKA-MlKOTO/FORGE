"""
Compare ECFP radius (1,2,3,4) for fragment decoupling.

Uses existing SME detection data. Re-extracts environments at different radii
on-the-fly, then compares variance reduction.
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import pickle as pkl
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from rdkit import Chem
from collections import defaultdict

RESULTS_DIR = Path('./results')
RESULTS_DIR.mkdir(exist_ok=True)
PREPROCESS_DIR = Path('../sme_data/preprocess')


def find_env(mol, atom_ids, radius=2):
    """
    Extract environment around fragment connection points at given radius.

    radius=1: immediate neighbors only
    radius=2: neighbors + their neighbors (original ECFP2)
    radius=3: one more hop
    radius=4: two more hops
    """
    atom_ids = set(atom_ids)
    if not atom_ids:
        return None

    # Find boundary atoms (neighbors of fragment that are outside fragment)
    boundary = set()
    for idx in atom_ids:
        for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
            if nb.GetIdx() not in atom_ids:
                boundary.add(nb.GetIdx())

    if not boundary:
        return None

    # BFS outward from boundary for (radius-1) more hops
    visited = set(boundary)
    frontier = set(boundary)
    for _ in range(radius - 1):
        next_frontier = set()
        for idx in frontier:
            for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
                nid = nb.GetIdx()
                if nid not in atom_ids and nid not in visited:
                    visited.add(nid)
                    next_frontier.add(nid)
        frontier = next_frontier

    # Build SMARTS from visited atoms
    if not visited:
        return None

    # Collect bonds between visited atoms
    bond_ids = set()
    single_atoms = []
    for idx in visited:
        atom = mol.GetAtomWithIdx(idx)
        bonds = atom.GetBonds()
        if len(bonds) == 0:
            single_atoms.append(atom.GetAtomicNum())
            continue
        has_internal_bond = False
        for bond in bonds:
            b, e = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if b in visited and e in visited:
                bond_ids.add(bond.GetIdx())
                has_internal_bond = True
        if not has_internal_bond:
            single_atoms.append(atom.GetAtomicNum())

    if not bond_ids and not single_atoms:
        # All single disconnected atoms
        return ".".join(f"[#{a}]" for a in sorted(single_atoms))

    try:
        submol = Chem.PathToSubmol(mol, list(bond_ids), useQuery=True)
        submol = Chem.RWMol(submol)
        for anum in single_atoms:
            submol.AddAtom(Chem.Atom(anum))
        return Chem.MolToSmarts(submol)
    except:
        return None


def compute_decoupling_for_radius(processed_data, preds, records, radius, prop_name):
    """
    Re-extract environments at given radius, then compute decoupling metrics.
    """
    # Re-extract environments
    env_map = {}  # (full_smi, mask_idx_tuple) -> env_smarts
    mol_cache = {}

    for rec in records:
        smi = rec['full_smi']
        mask_key = tuple(sorted(rec['mask_atoms']))
        key = (smi, mask_key)

        if key in env_map:
            continue

        if smi not in mol_cache:
            mol_cache[smi] = Chem.MolFromSmiles(smi)
        mol = mol_cache[smi]
        if mol is None:
            env_map[key] = None
            continue

        env_map[key] = find_env(mol, mask_key, radius=radius)

    # Build attribution df with new environments
    rows = []
    for rec in records:
        smi = rec['full_smi']
        mask_key = tuple(sorted(rec['mask_atoms']))
        env = env_map.get((smi, mask_key))

        a = float(preds[rec['full_idx']]) - float(preds[rec['masked_idx']])
        rows.append({
            'smiles': smi,
            'sub_smi': rec['sub_smi'],
            'env': env,
            'attri_mean': a,
            'sub_connect_num': rec['sub_smi'].count('*') if rec['sub_smi'] else 0,
        })

    df = pd.DataFrame(rows)
    df = df[df['env'].notna() & (df['sub_connect_num'] <= 2)].copy()

    if len(df) == 0:
        return pd.DataFrame()

    # Compute decoupling
    top_frags = df['sub_smi'].value_counts().head(30).index
    results = []

    for frag in top_frags:
        fd = df[df['sub_smi'] == frag]
        if len(fd) < 5:
            continue
        orig_std = fd['attri_mean'].std()
        grp = fd.groupby('env')['attri_mean'].apply(list)
        grp = grp[grp.apply(len) >= 5]
        if len(grp) < 2:
            continue

        stds = [np.std(v) for v in grp]
        sizes = [len(v) for v in grp]
        w_std = np.average(stds, weights=sizes)
        vr = (1 - w_std / orig_std) * 100 if orig_std > 0 else 0

        results.append({
            'radius': radius,
            'property': prop_name,
            'fragment': frag,
            'n_molecules': len(fd),
            'n_groups': len(grp),
            'n_unique_envs': df[df['sub_smi'] == frag]['env'].nunique(),
            'original_std': orig_std,
            'grouped_std': w_std,
            'variance_reduction': vr,
        })

    return pd.DataFrame(results)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+',
                        default=['ESOL', 'Lipophilicity', 'BBBP', 'BACE', 'FreeSolv', 'ClinTox'])
    parser.add_argument('--radii', nargs='+', type=int, default=[1, 2, 3, 4])
    parser.add_argument('--max-mol', type=int, default=500)
    parser.add_argument('--num-files', type=int, default=1)
    args = parser.parse_args()

    print("="*80)
    print(f"ECFP Radius Comparison: {args.radii}")
    print(f"Datasets: {args.datasets}")
    print("="*80)

    # Load preprocessed data and collect SMILES (same as before)
    from run_unimol_experiment import load_preprocessed, collect_smiles_and_records, batch_predict

    processed = load_preprocessed(num_files=args.num_files)
    smi_list, records = collect_smiles_and_records(processed, max_mol=args.max_mol)

    all_results = []

    for prop in args.datasets:
        model_dir = f'./models/{prop}'
        if not Path(model_dir, 'config.yaml').exists():
            print(f"\n[{prop}] No model, skipping.")
            continue

        print(f"\n{'='*80}")
        print(f"[{prop}] Predicting...")
        preds = batch_predict(model_dir, smi_list)
        if len(preds) != len(smi_list):
            print(f"  Prediction mismatch, skipping.")
            continue

        for r in args.radii:
            print(f"  Radius {r}...", end=" ")
            dec = compute_decoupling_for_radius(processed[:args.max_mol], preds, records, r, prop)
            if len(dec) > 0:
                all_results.append(dec)
                vr = dec['variance_reduction'].mean()
                ng = dec['n_groups'].mean()
                ne = dec['n_unique_envs'].mean()
                print(f"var_red={vr:.1f}%  avg_groups={ng:.0f}  avg_envs={ne:.0f}  frags={len(dec)}")
            else:
                print("no valid data")

    if not all_results:
        print("\nNo results.")
        return

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(RESULTS_DIR / 'ecfp_radius_comparison.csv', index=False)

    # Summary table
    print(f"\n{'='*80}")
    print("SUMMARY: Mean Variance Reduction by Radius and Property")
    print(f"{'='*80}")

    pivot = combined.groupby(['property', 'radius'])['variance_reduction'].mean().unstack()
    print(pivot.round(2).to_string())

    print(f"\n{'='*80}")
    print("Overall by Radius")
    print(f"{'='*80}")
    for r in sorted(combined['radius'].unique()):
        rd = combined[combined['radius'] == r]
        vr = rd['variance_reduction'].mean()
        ng = rd['n_groups'].mean()
        print(f"  Radius {r}: var_red={vr:.2f}%  avg_groups={ng:.1f}")

    best_r = combined.groupby('radius')['variance_reduction'].mean().idxmax()
    print(f"\n  Best radius: {best_r}")
    print("="*80)


if __name__ == '__main__':
    main()
