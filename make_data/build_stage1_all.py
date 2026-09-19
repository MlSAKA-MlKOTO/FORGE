"""
Build final Stage 1 SFT dataset by merging all data sources with configurable ratios.

Data sources:
  1. GNN ranking + decomposition (stage1_all_train.json)
  2. RDKit ranking + vulnerability (stage1_rdkit_train.json)
  3. ICL data - RDKit + MMP (stage1_icl_train.json)
  4. General chemistry text (description_guided_molecule_design_smiles.json)

Usage:
    python build_stage1_all.py [--total_samples 500000]
"""
import json
import random
import argparse
import os
from collections import defaultdict


def load_json(path):
    print(f"  Loading {path}...")
    data = json.load(open(path))
    print(f"    {len(data)} entries")
    return data


def sample_data(data, n, name=""):
    """Sample n items from data. If n > len(data), repeat with shuffling."""
    if n <= 0:
        return []
    if n <= len(data):
        return random.sample(data, n)
    else:
        # Oversample: repeat data with reshuffling
        result = []
        while len(result) < n:
            shuffled = list(data)
            random.shuffle(shuffled)
            result.extend(shuffled)
        result = result[:n]
        if name:
            print(f"    {name}: oversampled {len(data)} → {n}")
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gnn_data', default='../sme_data/stage1_all_train.json')
    parser.add_argument('--rdkit_data', default='../sme_data/stage1_rdkit_train.json')
    parser.add_argument('--icl_data', default='../sme_data/stage1_icl_train.json')
    parser.add_argument('--mol_instruct',
                        default='../sme_data/Molecule-oriented_Instructions/description_guided_molecule_design_smiles.json')
    parser.add_argument('--gnn_test', default='../sme_data/stage1_all_test.json')
    parser.add_argument('--rdkit_test', default='../sme_data/stage1_rdkit_test.json')
    parser.add_argument('--icl_test', default='../sme_data/stage1_icl_test.json')
    parser.add_argument('--output_dir', default='../sme_data')
    parser.add_argument('--total_samples', type=int, default=2000000,
                        help='Target total training samples')
    parser.add_argument('--seed', type=int, default=None)

    # Ratios (should sum to ~1.0)
    parser.add_argument('--ratio_rdkit_ranking', type=float, default=0.25)
    parser.add_argument('--ratio_gnn_ranking', type=float, default=0.15)
    parser.add_argument('--ratio_gnn_decomp', type=float, default=0.10)
    parser.add_argument('--ratio_icl', type=float, default=0.35)
    parser.add_argument('--ratio_mol_instruct', type=float, default=0.15)
    # Remaining 20% goes to additional GNN ranking/decomp

    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # --- Load all data ---
    print("Loading data sources...")
    gnn_all = load_json(args.gnn_data) if os.path.exists(args.gnn_data) else []
    rdkit_all = load_json(args.rdkit_data) if os.path.exists(args.rdkit_data) else []
    icl_all = load_json(args.icl_data) if os.path.exists(args.icl_data) else []
    mol_instruct = load_json(args.mol_instruct) if os.path.exists(args.mol_instruct) else []

    # --- Split GNN data by task type ---
    gnn_ranking = [d for d in gnn_all if d.get('task') == 'ranking']
    gnn_decomp = [d for d in gnn_all if d.get('task') == 'decomposition']
    print(f"  GNN ranking: {len(gnn_ranking)}, decomp: {len(gnn_decomp)}")

    # --- Normalize mol_instruct format to match ---
    # Mol-Instructions has 'metadata' field, normalize to have 'task' field
    for d in mol_instruct:
        if 'task' not in d:
            d['task'] = 'molecule_design'

    # --- Compute sample counts ---
    total = args.total_samples
    n_rdkit = int(total * args.ratio_rdkit_ranking)
    n_gnn_rank = int(total * args.ratio_gnn_ranking)
    n_gnn_decomp = int(total * args.ratio_gnn_decomp)
    n_icl = int(total * args.ratio_icl)
    n_mol = int(total * args.ratio_mol_instruct)
    n_remaining = total - n_rdkit - n_gnn_rank - n_gnn_decomp - n_icl - n_mol
    # Give remaining to GNN ranking
    n_gnn_rank += max(n_remaining, 0)

    print(f"\nTarget distribution (total={total}):")
    print(f"  RDKit ranking+vuln: {n_rdkit}")
    print(f"  GNN ranking:        {n_gnn_rank}")
    print(f"  GNN decomposition:  {n_gnn_decomp}")
    print(f"  ICL (all types):    {n_icl}")
    print(f"  Mol-Instructions:   {n_mol}")

    # --- Sample ---
    print("\nSampling...")
    sampled = []
    sampled.extend(sample_data(rdkit_all, n_rdkit, "RDKit"))
    sampled.extend(sample_data(gnn_ranking, n_gnn_rank, "GNN ranking"))
    sampled.extend(sample_data(gnn_decomp, n_gnn_decomp, "GNN decomp"))
    sampled.extend(sample_data(icl_all, n_icl, "ICL"))
    sampled.extend(sample_data(mol_instruct, n_mol, "Mol-Instruct"))

    random.shuffle(sampled)
    print(f"\nTotal sampled: {len(sampled)}")

    # --- Save train ---
    train_path = os.path.join(args.output_dir, 'stage1_final_train.json')
    json.dump(sampled, open(train_path, 'w'))
    print(f"Saved train: {train_path} ({len(sampled)} samples)")

    # --- Merge test sets ---
    print("\nMerging test sets...")
    test_all = []
    for test_path in [args.gnn_test, args.rdkit_test, args.icl_test]:
        if os.path.exists(test_path):
            test_data = json.load(open(test_path))
            test_all.extend(test_data)
            print(f"  {test_path}: {len(test_data)}")
    random.shuffle(test_all)

    test_out_path = os.path.join(args.output_dir, 'stage1_final_test.json')
    json.dump(test_all, open(test_out_path, 'w'))
    print(f"Saved test: {test_out_path} ({len(test_all)} samples)")

    # --- Stats ---
    print("\n=== Final dataset stats ===")
    task_counts = defaultdict(int)
    for s in sampled:
        task_counts[s.get('task', 'unknown')] += 1
    for task, count in sorted(task_counts.items(), key=lambda x: -x[1]):
        pct = count / len(sampled) * 100
        print(f"  {task:45s} {count:>7d}  ({pct:.1f}%)")


if __name__ == '__main__':
    main()
