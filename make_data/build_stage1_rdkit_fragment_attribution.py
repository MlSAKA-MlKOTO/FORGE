"""
RDKit Fragment Attribution: compute per-fragment property contributions
using two methods (replace-with-H and delete-with-cap) for 12 RDKit properties.
Uses per-atom attribution (Δ/n_atoms) to avoid size bias.

Usage:
    python rdkit_fragment_attribution.py [--n_samples_per_prop 50000] [--n_cores 24]
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'amlt_task'))

import random
import json
import pickle as pkl
import argparse
from collections import defaultdict
from multiprocessing import cpu_count
from functools import partial

from joblib import Parallel, delayed

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, RDConfig, AllChem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.append('../smep')
from my_build_data import decompose_murcko, decompose_brics, decompose_efg

# SA Score (from RDKit Contrib)
sa_score_path = os.path.join(RDConfig.RDContribDir, 'SA_Score')
sys.path.insert(0, sa_score_path)
import sascorer

from config import PROPERTY_FULL_NAMES

# ---------------------------------------------------------------------------
# Property computation functions
# ---------------------------------------------------------------------------
RDKIT_PROPERTIES = {
    'qed': lambda mol: QED.qed(mol),
    'logp': lambda mol: Descriptors.MolLogP(mol),
    'sa': lambda mol: sascorer.calculateScore(mol),
    'tpsa': lambda mol: Descriptors.TPSA(mol),
    'mw': lambda mol: Descriptors.MolWt(mol),
    'hba': lambda mol: float(Descriptors.NumHAcceptors(mol)),
    'hbd': lambda mol: float(Descriptors.NumHDonors(mol)),
    'rotatable_bonds': lambda mol: float(Descriptors.NumRotatableBonds(mol)),
    'aromatic_rings': lambda mol: float(Descriptors.NumAromaticRings(mol)),
    'fsp3': lambda mol: Descriptors.FractionCSP3(mol),
    'ring_count': lambda mol: float(Descriptors.RingCount(mol)),
    'heavy_atoms': lambda mol: float(Descriptors.HeavyAtomCount(mol)),
}


def compute_all_properties(mol):
    """Compute all RDKit properties for a molecule. Returns dict or None if any fail."""
    if mol is None:
        return None
    try:
        return {name: fn(mol) for name, fn in RDKIT_PROPERTIES.items()}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Fragment removal methods
# ---------------------------------------------------------------------------
def remove_fragment_replace_h(mol, atom_indices):
    """Method A: Delete fragment atoms, cap with H. Direct atom removal approach."""
    if not atom_indices:
        return None
    try:
        frag_set = set(atom_indices)
        if len(frag_set) >= mol.GetNumAtoms():
            return None

        rw = Chem.RWMol(Chem.RWMol(mol))

        # For each bond crossing the boundary, note the outside atom
        caps = []
        for bond in mol.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (a1 in frag_set) != (a2 in frag_set):
                outside = a2 if a1 in frag_set else a1
                caps.append(outside)

        # Remove fragment atoms (reverse order)
        for idx in sorted(frag_set, reverse=True):
            rw.RemoveAtom(idx)

        # Build old→new index mapping
        old_to_new = {}
        new_idx = 0
        for old_idx in range(mol.GetNumAtoms()):
            if old_idx not in frag_set:
                old_to_new[old_idx] = new_idx
                new_idx += 1

        # Cap broken bonds with explicit H
        for old_idx in caps:
            if old_idx in old_to_new:
                atom = rw.GetAtomWithIdx(old_to_new[old_idx])
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)

        result = rw.GetMol()
        Chem.SanitizeMol(result)
        # If disconnected, take largest fragment
        frags = Chem.GetMolFrags(result, asMols=True, sanitizeFrags=True)
        if len(frags) > 1:
            result = max(frags, key=lambda f: f.GetNumAtoms())
        return result
    except Exception:
        return None


def remove_fragment_delete_cap(mol, atom_indices):
    """Method B: Use FragmentOnBonds to cut, pick scaffold, replace dummies with H."""
    if not atom_indices:
        return None
    try:
        frag_set = set(atom_indices)
        keep_set = set(range(mol.GetNumAtoms())) - frag_set
        if not keep_set:
            return None

        bonds_to_cut = []
        for bond in mol.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (a1 in frag_set) != (a2 in frag_set):
                bonds_to_cut.append(bond.GetIdx())

        if not bonds_to_cut:
            rw = Chem.RWMol(mol)
            for idx in sorted(frag_set, reverse=True):
                rw.RemoveAtom(idx)
            try:
                result = rw.GetMol()
                Chem.SanitizeMol(result)
                return result
            except Exception:
                return None

        fragmented = Chem.FragmentOnBonds(mol, bonds_to_cut, addDummies=True)
        if fragmented is None:
            return None

        frags = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=False)

        best_frag = None
        best_keep_count = 0
        for frag in frags:
            real_atoms = sum(1 for a in frag.GetAtoms() if a.GetAtomicNum() != 0)
            if real_atoms > best_keep_count and real_atoms >= len(keep_set):
                best_keep_count = real_atoms
                best_frag = frag

        if best_frag is None:
            best_frag = max(frags, key=lambda f: f.GetNumAtoms())

        rw = Chem.RWMol(best_frag)
        dummy_indices = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
        for idx in dummy_indices:
            rw.GetAtomWithIdx(idx).SetAtomicNum(1)
        try:
            result = Chem.RemoveHs(rw.GetMol())
            Chem.SanitizeMol(result)
            return result
        except Exception:
            return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Per-molecule processing
# ---------------------------------------------------------------------------
METHODS = ['Murcko', 'BRICS', 'EFG']
DECOMPOSE_FNS = [
    partial(decompose_murcko, dummylabel=True, return_scaffold=True),
    partial(decompose_brics, dummylabel=True),
    partial(decompose_efg, dummylabel=True),
]


def process_one_molecule(smi):
    """
    For a single SMILES, try decomposition methods in random order.
    Use the FIRST successful one (>= 3 frags). Compute per-atom attribution
    for all properties using both removal methods.

    Returns list of dicts, one per (property, removal_method), or None.
    """
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() > 64:
            return None

        smi = Chem.MolToSmiles(mol, canonical=True)
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None

        # Compute full molecule properties
        full_props = compute_all_properties(mol)
        if full_props is None:
            return None

        # Try decomposition methods in random order, use first success
        order = list(range(len(DECOMPOSE_FNS)))
        random.shuffle(order)

        frags, masks, method_idx = None, None, None
        for idx in order:
            try:
                f, m = DECOMPOSE_FNS[idx](smi)
                if len(f) >= 3:
                    frags, masks, method_idx = f, m, idx
                    break
            except Exception:
                continue

        if frags is None:
            return None

        results = []

        # For each removal method
        for removal_name, removal_fn in [('replace_h', remove_fragment_replace_h),
                                          ('delete_cap', remove_fragment_delete_cap)]:
            # Compute delta for each fragment
            deltas = {prop_name: [] for prop_name in RDKIT_PROPERTIES}
            frag_full_props = {prop_name: [] for prop_name in RDKIT_PROPERTIES}
            frag_removed_props = {prop_name: [] for prop_name in RDKIT_PROPERTIES}
            n_atoms_list = []  # atom count per fragment for per-atom normalization

            valid = True
            for frag_smi, mask in zip(frags, masks):
                n_atoms = max(len(mask), 1)  # avoid div by zero
                n_atoms_list.append(n_atoms)

                if not mask:  # empty mask = whole molecule
                    for prop_name in RDKIT_PROPERTIES:
                        deltas[prop_name].append(0.0)
                        frag_full_props[prop_name].append(full_props[prop_name])
                        frag_removed_props[prop_name].append(full_props[prop_name])
                    continue

                removed_mol = removal_fn(mol, list(mask))
                if removed_mol is None or removed_mol.GetNumAtoms() == 0:
                    valid = False
                    break

                removed_props = compute_all_properties(removed_mol)
                if removed_props is None:
                    valid = False
                    break

                for prop_name in RDKIT_PROPERTIES:
                    delta = full_props[prop_name] - removed_props[prop_name]
                    # Per-atom attribution
                    deltas[prop_name].append(delta / n_atoms)
                    frag_full_props[prop_name].append(full_props[prop_name])
                    frag_removed_props[prop_name].append(removed_props[prop_name])

            if not valid or any(len(v) != len(frags) for v in deltas.values()):
                continue

            # Store results per property (raw deltas + property values for later normalization)
            for prop_name in RDKIT_PROPERTIES:
                results.append({
                    'smiles': smi,
                    'method': METHODS[method_idx],
                    'removal': removal_name,
                    'property': prop_name,
                    'frags': frags,
                    'masks': masks,
                    'deltas': deltas[prop_name],
                    'full_prop': frag_full_props[prop_name][0],  # same for all frags
                    'removed_props': frag_removed_props[prop_name],
                })

        return results if results else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Convert to training format
# ---------------------------------------------------------------------------
RANKING_TEMPLATES = [
    "Based on their per-atom contribution to the '{property_name}' of the parent molecule, please rank the following fragments from highest to lowest. The fragments were generated using the '{method_name}' method.",
    "Analyze the following fragments produced by the '{method_name}' method and arrange them in descending order of their per-atom contribution to the '{property_name}'.",
    "Evaluate the contribution of each fragment below to the '{property_name}' and list them in order from most significant to least significant. These fragments were derived from {molecule_smiles} via the '{method_name}' method.",
    "Which fragment contributes the most to the '{property_name}'? Please provide a complete ranking of all the following fragments generated by the '{method_name}' method.",
]

RANKING_MAG_TEMPLATES = [
    "Rank the following fragments by their per-atom contribution to '{property_name}' from highest to lowest, and provide the normalized contribution score (0-1) for each.",
    "Evaluate each fragment's contribution to '{property_name}' and rank them with normalized scores. The fragments were generated using the '{method_name}' method.",
    "Which fragment contributes the most to '{property_name}'? Rank all fragments and include their normalized contribution scores (0 = lowest, 1 = highest observed contribution).",
]

VULNERABILITY_TEMPLATES = [
    "Identify the fragment that contributes least to '{property_name}' and should be targeted for replacement. The fragments were derived via the '{method_name}' method.",
    "Which fragment is the weakest contributor to '{property_name}'? These fragments were generated from {molecule_smiles} using the '{method_name}' method.",
    "Find the fragment with the lowest contribution to '{property_name}' among the following '{method_name}' fragments.",
]

VULNERABILITY_MAG_TEMPLATES = [
    "Identify the fragment that contributes least to '{property_name}' and provide its normalized contribution score (0-1).",
    "Which fragment is the weakest contributor to '{property_name}'? Report its normalized score.",
]

wrap_smi = lambda x: f'<start_smiles>{x}<end_smiles>'


def result_to_training_samples(result, vulnerability_ratio=0.25, magnitude_ratio=0.35):
    """Convert a single result dict to training JSON entries.

    Uses 'norm_deltas' (0-1 normalized) if available, otherwise raw deltas.
    magnitude_ratio: fraction of samples that include numerical scores.
    """
    samples = []
    prop_name = result['property']
    method_name = result['method']
    smi = result['smiles']
    frags = result['frags']
    deltas = result['deltas']
    norm_deltas = result.get('norm_deltas', deltas)  # normalized 0-1 scores

    # Get human-readable property name
    prop_full_names = PROPERTY_FULL_NAMES.get(prop_name, [prop_name])
    prop_display = random.choice(prop_full_names)

    # Sort fragments by delta (descending = highest contribution first)
    frag_delta_pairs = list(zip(frags, deltas, norm_deltas))
    ranked_pairs = sorted(frag_delta_pairs, key=lambda x: x[1], reverse=True)
    ranked_frags = [f for f, d, n in ranked_pairs]
    ranked_scores = [n for f, d, n in ranked_pairs]

    # Shuffled input
    unordered = list(frags)
    random.shuffle(unordered)

    use_magnitude = random.random() < magnitude_ratio
    fmt_kwargs = dict(property_name=prop_display, method_name=method_name,
                      molecule_smiles=wrap_smi(smi))

    if random.random() < vulnerability_ratio:
        worst_frag = ranked_frags[-1]
        worst_score = ranked_scores[-1]

        if use_magnitude:
            instruction = random.choice(VULNERABILITY_MAG_TEMPLATES).format(**fmt_kwargs)
            output = f'{wrap_smi(worst_frag)} (score: {worst_score:.2f})'
            task = "vulnerability_magnitude"
        else:
            instruction = random.choice(VULNERABILITY_TEMPLATES).format(**fmt_kwargs)
            output = wrap_smi(worst_frag)
            task = "vulnerability"

        samples.append({
            "instruction": instruction,
            "input": f"Molecule SMILES: {wrap_smi(smi)}\nFragments: {wrap_smi('.'.join(unordered))}",
            "output": output,
            "task": task,
        })
    else:
        if use_magnitude:
            instruction = random.choice(RANKING_MAG_TEMPLATES).format(**fmt_kwargs)
            # Output: "frag1" (score: 0.82) > "frag2" (score: 0.55) > ...
            ranked_strs = [f'{wrap_smi(f)} (score: {s:.2f})' for f, s in zip(ranked_frags, ranked_scores)]
            output = ' > '.join(ranked_strs)
            task = "ranking_magnitude"
        else:
            instruction = random.choice(RANKING_TEMPLATES).format(**fmt_kwargs)
            output = wrap_smi('.'.join(ranked_frags))
            task = "ranking"

        samples.append({
            "instruction": instruction,
            "input": f"Molecule SMILES: {wrap_smi(smi)}\nList of fragments to be ranked:\n{wrap_smi('.'.join(unordered))}",
            "output": output,
            "task": task,
        })

    return samples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smiles_dir', default='../sme_data/ZINC_1M-raw/data',
                        help='Directory containing parquet files with SMILES column')
    parser.add_argument('--output_dir', default='../sme_data')
    parser.add_argument('--n_samples', type=int, default=600000,
                        help='Total number of training samples (each molecule used at most once)')
    parser.add_argument('--n_cores', type=int, default=min(24, cpu_count()))
    parser.add_argument('--vulnerability_ratio', type=float, default=0.25)
    args = parser.parse_args()

    # Load SMILES from all parquet files in the directory
    print(f"Loading SMILES from {args.smiles_dir}...")
    import glob as glob_mod
    parquet_files = sorted(glob_mod.glob(os.path.join(args.smiles_dir, '*.parquet')))
    dfs = [pd.read_parquet(f, columns=['SMILES']) for f in parquet_files]
    all_smiles = pd.concat(dfs, ignore_index=True)['SMILES'].drop_duplicates().tolist()
    print(f"  Loaded {len(parquet_files)} parquet files, {len(all_smiles)} unique SMILES")

    from tqdm import tqdm

    # Sample more molecules than needed (some will fail decomposition)
    n_to_process = min(args.n_samples * 2, len(all_smiles))
    smiles = random.sample(all_smiles, n_to_process)
    print(f"Processing {len(smiles)} molecules with {args.n_cores} cores...")

    results = Parallel(n_jobs=args.n_cores, backend='loky', verbose=0)(
        delayed(process_one_molecule)(smi) for smi in tqdm(smiles, desc="Processing")
    )

    # Group raw results by molecule (SMILES), then pick ONE (property, removal) per molecule
    mol_results_map = {}  # smiles -> list of result dicts
    for mol_results in results:
        if mol_results is None:
            continue
        smi = mol_results[0]['smiles']
        mol_results_map[smi] = mol_results

    print(f"\n  Successfully processed {len(mol_results_map)} molecules")

    # Each molecule used at most once: pick one random (property, removal) result
    selected_results = []
    for smi, mol_res_list in mol_results_map.items():
        selected_results.append(random.choice(mol_res_list))
        if len(selected_results) >= args.n_samples:
            break

    print(f"  Selected {len(selected_results)} results (1 per molecule)")

    # Normalize property values per property on the selected set
    # Group by property for normalization
    prop_groups = defaultdict(list)
    for r in selected_results:
        prop_groups[r['property']].append(r)

    print("\nNormalizing property values per property...")
    for prop_name, prop_data in prop_groups.items():
        if not prop_data:
            continue
        all_prop_values = []
        for r in prop_data:
            all_prop_values.append(r['full_prop'])
            all_prop_values.extend(r['removed_props'])

        p_min = min(all_prop_values)
        p_max = max(all_prop_values)
        p_range = p_max - p_min if p_max > p_min else 1.0
        print(f"  {prop_name}: {len(prop_data)} samples, property range [{p_min:.4f}, {p_max:.4f}]")

        for r in prop_data:
            norm_full = (r['full_prop'] - p_min) / p_range
            masks = r['masks']
            norm_deltas = []
            for removed_p, mask in zip(r['removed_props'], masks):
                n_atoms = max(len(mask), 1)
                norm_removed = (removed_p - p_min) / p_range
                norm_deltas.append((norm_full - norm_removed) / n_atoms)
            r['norm_deltas'] = norm_deltas

    # Generate training data
    all_training_samples = []
    for r in selected_results:
        all_training_samples.extend(
            result_to_training_samples(r, args.vulnerability_ratio)
        )

    random.shuffle(all_training_samples)

    # Split train/test
    split = int(len(all_training_samples) * 0.9)
    train = all_training_samples[:split]
    test = all_training_samples[split:]

    train_path = os.path.join(args.output_dir, 'stage1_rdkit_train.json')
    test_path = os.path.join(args.output_dir, 'stage1_rdkit_test.json')
    json.dump(train, open(train_path, 'w'))
    json.dump(test, open(test_path, 'w'))
    print(f"Saved {len(train)} train, {len(test)} test samples")

    # Also save raw results for ICL data construction later
    raw_path = os.path.join(args.output_dir, 'rdkit_fragment_attributions_raw.pkl')
    pkl.dump(selected_results, open(raw_path, 'wb'))
    print(f"Saved raw attributions to {raw_path}")


if __name__ == '__main__':
    main()
