"""
Build ICL (In-Context Learning) training data for fragment ranking.

Two data sources:
  3a: RDKit/GNN properties - simulate unknown properties by masking the property name
  3b: ChEMBL MMP - real biological targets: rank fragments on the same scaffold by pChEMBL

Data variants:
  - ICL with target description (full context)
  - ICL without target description (pure pattern matching)
  - Non-ICL direct ranking (no demos, baseline capability)

Also includes Task 3 variant A (vulnerability identification) at configurable ratio.

Usage:
    python build_icl_data.py [--n_icl_rdkit 10000] [--n_icl_mmp 200000] [--n_cores 24]
"""
import sys
import os


import random
import json
import pickle as pkl
import argparse
from collections import defaultdict
from multiprocessing import cpu_count

from joblib import Parallel, delayed
from tqdm import tqdm

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')



from config import PROPERTY_FULL_NAMES

# wrap_smi = lambda x: f'"{x}"'
wrap_smi = lambda x: f'<start_smiles>{x}<end_smiles>'
# ---------------------------------------------------------------------------
# 3a: RDKit/GNN property ICL (unchanged from before)
# ---------------------------------------------------------------------------

ICL_INSTRUCTION_TEMPLATES = [
    "Based on the demonstrated fragment ranking examples for an unknown molecular property, deduce the ranking pattern and rank the query molecule's fragments from highest to lowest contribution.",
    "The following examples show how fragments are ranked for an unknown property. Apply the same ranking logic to the query molecule.",
    "Given the fragment ranking demonstrations below, predict the fragment ranking for the query molecule.",
    "Study the examples of fragment contribution ranking. Then rank the query molecule's fragments accordingly.",
]

ICL_VULN_TEMPLATES = [
    "Based on the demonstrated fragment ranking examples for an unknown property, identify which fragment of the query molecule contributes least and should be replaced.",
    "The following examples show fragment rankings for an unknown property. Determine which fragment of the query molecule is the weakest contributor.",
]


def build_rdkit_icl_samples(raw_data, n_samples=10000, n_demos=5, vulnerability_ratio=0.25):
    """Build ICL training data from RDKit fragment attribution results."""
    prop_groups = defaultdict(list)
    for r in raw_data:
        key = (r['property'], r['removal'])
        prop_groups[key].append(r)

    valid_keys = [k for k, v in prop_groups.items() if len(v) >= n_demos + 2]
    if not valid_keys:
        print("  WARNING: no property groups have enough molecules for ICL")
        return []

    samples = []
    for _ in tqdm(range(n_samples), desc="Building RDKit ICL"):
        prop_key = random.choice(valid_keys)
        prop_name, removal = prop_key
        group = prop_groups[prop_key]

        selected = random.sample(group, n_demos + 1)
        demos = selected[:n_demos]
        query = selected[-1]

        demo_lines = []
        for i, demo in enumerate(demos):
            ranked = [f for f, d in sorted(zip(demo['frags'], demo['deltas']),
                                           key=lambda x: x[1], reverse=True)]
            demo_lines.append(
                f"Example {i+1}: Molecule {wrap_smi(demo['smiles'])}, "
                f"Fragment Ranking: {wrap_smi('.'.join(ranked))}"
            )

        q_ranked = [f for f, d in sorted(zip(query['frags'], query['deltas']),
                                          key=lambda x: x[1], reverse=True)]
        q_shuffled = list(query['frags'])
        random.shuffle(q_shuffled)

        query_text = (
            f"Query: Molecule {wrap_smi(query['smiles'])}\n"
            f"Fragments to rank: {wrap_smi('.'.join(q_shuffled))}"
        )
        input_text = '\n'.join(demo_lines) + '\n\n' + query_text

        if random.random() < vulnerability_ratio:
            instruction = random.choice(ICL_VULN_TEMPLATES)
            output = wrap_smi(q_ranked[-1])
            task = "icl_vulnerability"
        else:
            instruction = random.choice(ICL_INSTRUCTION_TEMPLATES)
            output = wrap_smi('.'.join(q_ranked))
            task = "icl_ranking"

        samples.append({
            "instruction": instruction,
            "input": input_text,
            "output": output,
            "task": task,
        })

    return samples


# ---------------------------------------------------------------------------
# 3b: ChEMBL MMP fragment ranking
# ---------------------------------------------------------------------------

# ICL with target description
MMP_ICL_DESC_TEMPLATES = [
    "The following examples show how different fragments on the same molecular scaffold affect bioactivity for '{target_desc}'. Based on these patterns, rank the query fragments on the given scaffold from highest to lowest activity contribution.",
    "Study the fragment-activity relationships below for '{target_desc}'. Then rank the query fragments accordingly.",
    "Given these structure-activity examples for '{target_desc}', predict the contribution ranking of the query fragments.",
]

# ICL without target description (pure pattern matching)
MMP_ICL_NO_DESC_TEMPLATES = [
    "The following examples show how different fragments on molecular scaffolds affect an unknown bioactivity. Deduce the SAR pattern and rank the query fragments from highest to lowest contribution.",
    "Study the fragment-activity patterns below for an unknown target. Rank the query fragments accordingly.",
    "Based on the demonstrated structure-activity relationships, predict the ranking of the query fragments.",
]

# No ICL, direct ranking with description
MMP_DIRECT_DESC_TEMPLATES = [
    "Given the molecular scaffold below and the candidate fragments, rank them by their likely contribution to bioactivity for '{target_desc}' from highest to lowest.",
    "For '{target_desc}', rank the following candidate fragments on the given scaffold by expected activity contribution.",
]

# No ICL, no description (hardest)
MMP_DIRECT_NO_DESC_TEMPLATES = [
    "Rank the following candidate fragments on the given scaffold by their likely contribution to bioactivity from highest to lowest.",
    "Given the molecular scaffold and candidate fragments below, predict their activity contribution ranking.",
]

MMP_VULN_TEMPLATES = [
    "Which of the following fragments on the given scaffold contributes least to the bioactivity and should be replaced?",
    "Identify the weakest fragment among the candidates on this scaffold.",
]


def _build_context_tid_groups(mmp_data):
    """
    Group MMP data by (context, tid) to find scaffolds where multiple
    fragments have been tested on the same target.

    Memory-efficient: only stores fragment-level summaries, not full pairs.
    Normalizes pChEMBL per-target to [0, 1] for cross-target comparability.

    Returns dict: (context, tid) -> list of {'frag': str, 'pchembl': float, 'score': float}
    """
    # First pass: collect unique (context, tid, frag) -> pchembl values
    frag_scores = defaultdict(list)  # (context, tid, frag) -> [pchembl, ...]
    for m in tqdm(mmp_data, desc="Grouping (pass 1)"):
        ctx = m['context']
        tid = m['tid']
        frag_scores[(ctx, tid, m['frag_a'])].append(m['pchembl_a'])
        frag_scores[(ctx, tid, m['frag_b'])].append(m['pchembl_b'])

    # Second pass: aggregate into (context, tid) -> fragment list
    ctx_tid_frags = defaultdict(dict)  # (ctx, tid) -> {frag: mean_pchembl}
    for (ctx, tid, frag), scores in frag_scores.items():
        ctx_tid_frags[(ctx, tid)][frag] = sum(scores) / len(scores)

    del frag_scores

    # Filter: need at least 3 unique fragments per (context, tid)
    filtered = {}
    for key, frag_dict in ctx_tid_frags.items():
        if len(frag_dict) >= 3:
            filtered[key] = frag_dict
    del ctx_tid_frags

    # Normalize per-target: collect all pchembl for each tid, then min-max
    print("  Normalizing pChEMBL per target...")
    tid_stats = defaultdict(list)  # tid -> [all pchembl values]
    for (ctx, tid), frag_dict in filtered.items():
        tid_stats[tid].extend(frag_dict.values())

    tid_minmax = {}
    for tid, values in tid_stats.items():
        v_min, v_max = min(values), max(values)
        v_range = v_max - v_min if v_max > v_min else 1.0
        tid_minmax[tid] = (v_min, v_range)
    del tid_stats

    # Build final result with normalized scores
    result = {}
    for (ctx, tid), frag_dict in filtered.items():
        v_min, v_range = tid_minmax[tid]
        result[(ctx, tid)] = [
            {'frag': f, 'pchembl': p, 'score': (p - v_min) / v_range}
            for f, p in frag_dict.items()
        ]

    return result

from build_stage2_chembl_opt_data import filter
def build_mmp_icl_samples(mmp_data, target_descs, n_samples=200000,
                          n_demos=5, vulnerability_ratio=0.25,
                          no_desc_ratio=0.3, no_icl_ratio=0.2,
                          magnitude_ratio=0.35):
    """
    Build MMP-based training data with three variants:
    - ICL with target description (50%)
    - ICL without target description (30%)
    - Direct ranking without ICL demos (20%)

    magnitude_ratio: fraction of samples that include normalized scores (0-1).

    The fragment ranking ground truth comes directly from pChEMBL values:
    same scaffold + same target, different fragments → rank by pChEMBL.
    """
    print("  Grouping MMP data by (context, target)...")
    ctx_tid_groups = _build_context_tid_groups(mmp_data)
    print(f"  Found {len(ctx_tid_groups)} (context, tid) groups with >=3 fragments")

    # Group by tid for ICL demo sampling
    tid_groups = defaultdict(list)
    for (ctx, tid), frags in ctx_tid_groups.items():
        tid_groups[tid].append((ctx, frags))

    valid_tids_ = [tid for tid, groups in tid_groups.items() if len(groups) >= 2]
    valid_tids=[]
    for tid in valid_tids_:
        tid_str = str(tid)
        if not (tid_str in target_descs and filter(target_descs[tid_str]['description'])):
            valid_tids.append(tid)

    print(f"  Targets with >=2 scaffold groups: {len(valid_tids)}")

    samples = []
    for _ in tqdm(range(n_samples), desc="Building MMP samples"):
        if not valid_tids:
            break

        tid = random.choice(valid_tids)
        groups = tid_groups[tid]

        # Get target description
        tid_str = str(tid)
        has_desc = tid_str in target_descs
        target_desc = target_descs[tid_str]['description'] if has_desc else ""

        # Decide variant
        r = random.random()
        if r < no_icl_ratio:
            variant = 'no_icl'
        elif r < no_icl_ratio + no_desc_ratio:
            variant = 'icl_no_desc'
        else:
            variant = 'icl_with_desc'

        if variant == 'no_icl':
            # Direct ranking: pick one scaffold group, rank its fragments
            ctx, frags = random.choice(groups)
            ranked_frags = sorted(frags, key=lambda x: x['pchembl'], reverse=True)
            ranked_names = [f['frag'] for f in ranked_frags]
            ranked_scores = [f['score'] for f in ranked_frags]

            shuffled = list(ranked_names)
            random.shuffle(shuffled)

            if has_desc and random.random() > 0.5:
                instruction = random.choice(MMP_DIRECT_DESC_TEMPLATES).format(
                    target_desc=target_desc)
            else:
                instruction = random.choice(MMP_DIRECT_NO_DESC_TEMPLATES)

            input_text = (
                f"Scaffold: {wrap_smi(ctx)}\n"
                f"Candidate fragments: {wrap_smi('.'.join(shuffled))}"
            )

            use_mag = random.random() < magnitude_ratio

            if random.random() < vulnerability_ratio:
                instruction = random.choice(MMP_VULN_TEMPLATES)
                if use_mag:
                    output = f'{wrap_smi(ranked_names[-1])} (score: {ranked_scores[-1]:.2f})'
                    task = "mmp_direct_vulnerability_magnitude"
                else:
                    output = wrap_smi(ranked_names[-1])
                    task = "mmp_direct_vulnerability"
            else:
                if use_mag:
                    ranked_strs = [f'{wrap_smi(f)} (score: {s:.2f})' for f, s in zip(ranked_names, ranked_scores)]
                    output = ' > '.join(ranked_strs)
                    task = "mmp_direct_ranking_magnitude"
                else:
                    output = wrap_smi('.'.join(ranked_names))
                    task = "mmp_direct_ranking"

        else:
            # ICL: use some scaffold groups as demos, one as query
            if len(groups) < 2:
                continue

            selected = random.sample(groups, min(n_demos + 1, len(groups)))
            demo_groups = selected[:-1]
            query_ctx, query_frags = selected[-1]

            # Build demo lines (demos always include scores for context)
            demo_lines = []
            use_mag = random.random() < magnitude_ratio
            for i, (d_ctx, d_frags) in enumerate(demo_groups):
                d_ranked = sorted(d_frags, key=lambda x: x['pchembl'], reverse=True)
                if use_mag:
                    d_strs = [f'{wrap_smi(f["frag"])} (score: {f["score"]:.2f})' for f in d_ranked]
                    demo_lines.append(
                        f"Example {i+1}: Scaffold {wrap_smi(d_ctx)}, "
                        f"Fragment Ranking: {' > '.join(d_strs)}"
                    )
                else:
                    d_names = [f['frag'] for f in d_ranked]
                    demo_lines.append(
                        f"Example {i+1}: Scaffold {wrap_smi(d_ctx)}, "
                        f"Fragment Ranking: {wrap_smi('.'.join(d_names))}"
                    )

            # Build query
            q_ranked = sorted(query_frags, key=lambda x: x['pchembl'], reverse=True)
            q_names = [f['frag'] for f in q_ranked]
            q_scores = [f['score'] for f in q_ranked]
            q_shuffled = list(q_names)
            random.shuffle(q_shuffled)

            query_text = (
                f"Query: Scaffold {wrap_smi(query_ctx)}\n"
                f"Fragments to rank: {wrap_smi('.'.join(q_shuffled))}"
            )
            input_text = '\n'.join(demo_lines) + '\n\n' + query_text

            if variant == 'icl_with_desc' and has_desc:
                instruction = random.choice(MMP_ICL_DESC_TEMPLATES).format(
                    target_desc=target_desc)
            else:
                instruction = random.choice(MMP_ICL_NO_DESC_TEMPLATES)

            if random.random() < vulnerability_ratio:
                instruction = random.choice(MMP_VULN_TEMPLATES)
                if use_mag:
                    output = f'{wrap_smi(q_names[-1])} (score: {q_scores[-1]:.2f})'
                    task = f"mmp_{variant}_vulnerability_magnitude"
                else:
                    output = wrap_smi(q_names[-1])
                    task = f"mmp_{variant}_vulnerability"
            else:
                if use_mag:
                    q_strs = [f'{wrap_smi(f)} (score: {s:.2f})' for f, s in zip(q_names, q_scores)]
                    output = ' > '.join(q_strs)
                    task = f"mmp_{variant}_ranking_magnitude"
                else:
                    output = wrap_smi('.'.join(q_names))
                    task = f"mmp_{variant}_ranking"

        samples.append({
            "instruction": instruction,
            "input": input_text,
            "output": output,
            "task": task,
        })

    return samples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rdkit_raw', default='../sme_data/rdkit_fragment_attributions_raw.pkl')
    parser.add_argument('--mmp_data', default='../sme_data/chembl_mmp_data.pkl')
    parser.add_argument('--target_descs', default='../sme_data/chembl_target_descriptions.json')
    parser.add_argument('--output_dir', default='../sme_data')
    parser.add_argument('--n_icl_rdkit', type=int, default=100000,
                        help='Number of RDKit ICL samples')
    parser.add_argument('--n_icl_mmp', type=int, default=500000,
                        help='Number of MMP samples (ICL + direct)')
    parser.add_argument('--n_demos', type=int, default=5,
                        help='Number of demo examples per ICL sample')
    parser.add_argument('--n_cores', type=int, default=min(24, cpu_count()))
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--vulnerability_ratio', type=float, default=0.25)
    parser.add_argument('--no_desc_ratio', type=float, default=0.3,
                        help='Ratio of ICL samples without target description')
    parser.add_argument('--no_icl_ratio', type=float, default=0.2,
                        help='Ratio of direct ranking samples (no ICL demos)')
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    # --- 3a: RDKit ICL ---
    print("=== Building RDKit ICL data ===")
    raw_data = pkl.load(open(args.rdkit_raw, 'rb'))
    print(f"  Loaded {len(raw_data)} raw RDKit attribution entries")

    rdkit_icl = build_rdkit_icl_samples(
        raw_data, n_samples=args.n_icl_rdkit,
        n_demos=args.n_demos, vulnerability_ratio=args.vulnerability_ratio
    )
    print(f"  Generated {len(rdkit_icl)} RDKit ICL samples")

    # --- 3b: MMP data ---
    print("\n=== Building ChEMBL MMP data ===")
    mmp_data = pkl.load(open(args.mmp_data, 'rb'))
    target_descs = json.load(open(args.target_descs))
    print(f"  Loaded {len(mmp_data)} MMP pairs, {len(target_descs)} target descriptions")

    mmp_samples = build_mmp_icl_samples(
        mmp_data, target_descs, n_samples=args.n_icl_mmp,
        n_demos=args.n_demos, vulnerability_ratio=args.vulnerability_ratio,
        no_desc_ratio=args.no_desc_ratio, no_icl_ratio=args.no_icl_ratio
    )
    print(f"  Generated {len(mmp_samples)} MMP samples")

    # --- Combine and save ---
    all_samples = rdkit_icl + mmp_samples
    random.shuffle(all_samples)

    split = int(len(all_samples) * 0.9)
    train = all_samples[:split]
    test = all_samples[split:]

    train_path = os.path.join(args.output_dir, 'stage1_icl_train.json')
    test_path = os.path.join(args.output_dir, 'stage1_icl_test.json')
    json.dump(train, open(train_path, 'w'))
    json.dump(test, open(test_path, 'w'))
    print(f"\nSaved {len(train)} train, {len(test)} test samples")

    # Stats
    task_counts = defaultdict(int)
    for s in all_samples:
        task_counts[s['task']] += 1
    print("\nTask distribution:")
    for task, count in sorted(task_counts.items()):
        print(f"  {task}: {count}")


if __name__ == '__main__':
    main()
