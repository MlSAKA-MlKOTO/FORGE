"""
Build molecular optimization SFT data from VERIFIED SME pairs.

This mirrors build_chembl_opt_data.py but consumes
`verified_{property}_{mode}.pickle` produced by postprocess_sme_filtered.py
(atom-map-verified labeled fragments, sub-trajectories). Single-turn:
each verified step becomes one optimization pair.

Variants:
  Instruction: direct (10%), icl_no_desc (72%), icl_with_desc (18%)
  Output:      with_value (80%), no_value (20%)

Usage:
  python build_sme_opt_data.py \
    --sme_data_dir ../sme_data \
    --output_dir ../sme_data \
    --max_samples 500000 --seed 42
"""

import argparse
import json
import os
import pickle
import random
import re
from collections import Counter, defaultdict

import numpy as np
# ── SME property definitions ──────────────────────────────────────────────────

# SME_PROPERTIES = [
#     # (property_name, mode, value_transform)
#     # All scores are transformed so that higher = better (aligned with PMO convention)
#     ('ESOL', 'higher', lambda x: x),
#     ('BBBP', 'higher', lambda x: x),
#     ('hERG', 'lower', lambda x: 1 - x),        # flip: lower blocking → higher score
#     ('lipop', 'higher', lambda x: x),
#     ('Mutagenicity', 'lower', lambda x: 1 - x), # flip: lower mutagenicity → higher score
# ]
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
# SME_PROPERTIES=[
#     ('ESOL','higher', sigmoid),
#     ('BBBP','higher', lambda x:x),
#     ('hERG','lower', lambda x:1-x),
#     ('lipop','higher',sigmoid),
#     ('Mutagenicity','lower',lambda x:1-x),
# ]
SME_PROPERTIES = [
    ('ESOL', 'higher', sigmoid),
    ('BBBP', 'higher', lambda x: x),
    ('hERG', 'lower', lambda x: 1 - x),
    ('lipop', 'higher', lambda x: x),
    ('Mutagenicity', 'lower', lambda x: 1 - x),
]


# Natural language descriptions for each property (all framed as "higher is better")
PROPERTY_DESCRIPTIONS = {
    'ESOL': 'aqueous solubility (ESOL)',
    'BBBP': 'blood-brain barrier permeability (BBBP)',
    'hERG': 'hERG safety (low channel blocking)',
    'lipop': 'lipophilicity',
    'Mutagenicity': 'non-mutagenicity (low Ames test risk)',
}

# Direction: unified to "improve" since scores are already flipped
PROPERTY_DIRECTION = {
    'ESOL': 'improve',
    'BBBP': 'improve',
    'hERG': 'improve',
    'lipop': 'improve',
    'Mutagenicity': 'improve',
}

# ── Formatting helpers ─────────────────────────────────────────────────────────




ORGANIC_SUBSET = {'B', 'C', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I'}                                                                                                     
                                                                                                                                                                        
def _strip_isotope(match):                                                                                                                                                
    content = match.group(1)                              
    if content == '*':            # 保留 [1*]、[2*] 这类 dummy 标号                                                                                                       
        return match.group(0)                                                                                                                                             
    if content in ORGANIC_SUBSET:                                                                                                                                         
        return content                                                                                                                                                    
    return f'[{content}]'                                 

def clean_smiles(smi):                                                                                                                                                    
    return re.sub(r'\[\d+(.*?)\]', _strip_isotope, smi)

wrap_smi = lambda x: f'<start_smiles>{clean_smiles(x)}<end_smiles>'
# ── Instruction templates (same structure as build_chembl_opt_data.py) ────────

DIRECT_DESC_TEMPLATES = [
    "Optimize the molecule {src_smi} to {direction} its {target_desc}.",
    "Modify the molecule {src_smi} to {direction} {target_desc}.",
    "Given the molecule {src_smi}, propose a structural modification to {direction} its {target_desc}.",
]

DIRECT_NAME_TEMPLATES = [
    "{direction_cap} the '{target_name}' of the molecule {src_smi}.",
    "Optimize the molecule {src_smi} to {direction} '{target_name}'.",
    "Modify the molecule {src_smi} to {direction} its '{target_name}'.",
]

ICL_DESC_TEMPLATES = [
    "The following examples show successful molecular optimizations for {target_desc}. Based on these patterns, optimize the query molecule.",
    "Study the optimization examples below for {target_desc}. Then apply a similar strategy to the query molecule.",
    "Given these successful modifications for {target_desc}, propose an optimization for the query molecule.",
]

ICL_NO_DESC_TEMPLATES = [
    "The following examples show successful molecular optimizations for an unknown property. Deduce the optimization pattern and apply it to the query molecule.",
    "Study the optimization examples below. Predict a suitable modification for the query molecule.",
    "Based on the demonstrated molecular optimizations, propose a modification for the query molecule.",
]

# ── Answer templates ───────────────────────────────────────────────────────────

ANSWER_WITH_VALUE = (
    "\nModification: {frag_src} >> {frag_tgt}"
    "\nResult: {tgt_smi} (value: {score})"
    "\n"
)
 
ANSWER_NO_VALUE = (
    "\nModification: {frag_src} >> {frag_tgt}"
    "\nResult: {tgt_smi}"
    "\n"
)

# ── ICL demo/query templates ──────────────────────────────────────────────────

DEMO_PAIR_VALUE = 'Example {i}: Input: {src_smi} (value: {src_score}), Modification: {frag_src} >> {frag_tgt}, Result: {tgt_smi} (value: {score})'
DEMO_PAIR_NO_VALUE = 'Example {i}: Input: {src_smi} (value: {src_score}), Modification: {frag_src} >> {frag_tgt}, Result: {tgt_smi}'

QUERY_TEMPLATE = 'Query: Optimize {src_smi} (value: {src_score})'


# ── Data loading & extraction ─────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sme_data_dir", default="../sme_data")
    p.add_argument("--output_dir", default="../sme_data")
    p.add_argument("--max_samples", type=int, default=1_000_000)
    p.add_argument("--n_demos", type=int, default=5)
    p.add_argument("--direct_ratio", type=float, default=0.1,
                   help="Fraction of samples in direct (non-ICL) mode")
    p.add_argument("--value_ratio", type=float, default=0.8,
                   help="Fraction of samples that include property values")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def extract_pairs_from_trajectories(sme_data_dir):
    """
    Load `verified_{prop}_{mode}.pickle` (list[list[step_dict]]) and flatten
    into single-step optimization pairs.

    Each step dict has: src_smi, tgt_smi, src_value, tgt_value, frag_src
    (with [k*] labels), frag_tgt (with [k*] labels), ...

    Returns list of dicts with keys:
        src_smi, tgt_smi, frag_src, frag_tgt, src_score, tgt_score, property
    """
    all_pairs = []

    for prop_name, mode, transform in SME_PROPERTIES:
        pkl_path = f"{sme_data_dir}/verified_{prop_name}_{mode}.pickle"
        try:
            with open(pkl_path, 'rb') as f:
                sub_trajs = pickle.load(f)
        except FileNotFoundError:
            print(f"  WARNING: {pkl_path} not found, skipping")
            continue

        n_steps_total = sum(len(t) for t in sub_trajs)
        print(f"  {prop_name} ({mode}): {len(sub_trajs)} sub-trajs, "
              f"{n_steps_total} verified steps")
        n_pairs = 0

        for traj in sub_trajs:
            for step in traj:
                try:
                    src_val = float(transform(step['src_value']))
                    tgt_val = float(transform(step['tgt_value']))

                    # Only keep pairs where the target is strictly better
                    if tgt_val <= src_val + 0.01:
                        continue

                    all_pairs.append({
                        'src_smi': clean_smiles(step['src_smi']),
                        'tgt_smi': clean_smiles(step['tgt_smi']),
                        'frag_src': step['frag_src'],
                        'frag_tgt': step['frag_tgt'],
                        'src_score': src_val,
                        'tgt_score': tgt_val,
                        'property': prop_name,
                    })
                    n_pairs += 1
                except Exception:
                    continue

        print(f"    extracted {n_pairs} pairs (after improvement filter)")

    return all_pairs


def normalize_scores(pairs):
    """Min-max normalize scores per property to [0, 1]."""
    prop_values = defaultdict(list)
    for p in pairs:
        prop_values[p['property']].append(p['src_score'])
        prop_values[p['property']].append(p['tgt_score'])

    prop_stats = {}
    for prop, vals in prop_values.items():
        v_min, v_max = min(vals), max(vals)
        v_range = v_max - v_min if v_max > v_min else 1.0
        prop_stats[prop] = (v_min, v_range)
        print(f"  {prop}: min={v_min:.3f}, max={v_max:.3f}, range={v_range:.3f}")

    for p in pairs:
        v_min, v_range = prop_stats[p['property']]
        p['score'] = round((p['tgt_score'] - v_min) / v_range, 2)
        p['src_score_norm'] = round((p['src_score'] - v_min) / v_range, 2)

    return pairs


def deduplicate_by_modify(pairs, max_per_modify=5):
    """Limit samples per unique modification pattern (same as stage 1.5)."""
    modify_counts = defaultdict(int)
    filtered = []
    random.shuffle(pairs)
    for p in pairs:
        key = f"{p['frag_src']}>>{p['frag_tgt']}"
        if modify_counts[key] >= max_per_modify:
            continue
        modify_counts[key] += 1
        filtered.append(p)
    return filtered


# ── Sample builders ────────────────────────────────────────────────────────────

def format_answer(rec, use_value):
    if use_value:
        return ANSWER_WITH_VALUE.format(
            frag_src=wrap_smi(rec['frag_src']),
            frag_tgt=wrap_smi(rec['frag_tgt']),
            tgt_smi=wrap_smi(rec['tgt_smi']),
            score=f"{rec['score']:.2f}",
        )
    else:
        return ANSWER_NO_VALUE.format(
            frag_src=wrap_smi(rec['frag_src']),
            frag_tgt=wrap_smi(rec['frag_tgt']),
            tgt_smi=wrap_smi(rec['tgt_smi']),
        )


def build_direct_samples(pairs, max_n, value_ratio):
    """Build direct (non-ICL) optimization samples."""
    random.shuffle(pairs)
    samples = []

    for rec in pairs:
        if len(samples) >= max_n:
            break

        prop = rec['property']
        desc = PROPERTY_DESCRIPTIONS[prop]
        direction = PROPERTY_DIRECTION[prop]
        direction_cap = direction.capitalize()

        use_value = random.random() < value_ratio

        if random.random() < 0.5:
            instruction = random.choice(DIRECT_DESC_TEMPLATES).format(
                src_smi=wrap_smi(rec['src_smi']),
                target_desc=desc,
                direction=direction,
            )
            task = "sme_direct_desc"
        else:
            instruction = random.choice(DIRECT_NAME_TEMPLATES).format(
                src_smi=wrap_smi(rec['src_smi']),
                target_name=prop,
                direction=direction,
                direction_cap=direction_cap,
            )
            task = "sme_direct_name"

        if use_value:
            task += "_value"

        samples.append({
            "instruction": "",
            "input": instruction,
            "output": format_answer(rec, use_value),
            "task": task,
        })

    print(f"  Direct samples: {len(samples)}")
    return samples


def build_icl_samples(prop_groups, max_n, n_demos, value_ratio):
    """Build ICL optimization samples — demos from same property."""
    samples = []

    eligible_props = [p for p, pairs in prop_groups.items()
                      if len(pairs) >= n_demos + 1]
    print(f"  Properties eligible for ICL (>= {n_demos+1} pairs): {eligible_props}")

    if not eligible_props:
        return samples

    samples_per_prop = max(1, max_n // len(eligible_props))

    for prop in eligible_props:
        if len(samples) >= max_n:
            break

        pairs = prop_groups[prop]
        desc = PROPERTY_DESCRIPTIONS[prop]

        n_this = min(samples_per_prop, len(pairs) // (n_demos + 1))
        n_this = max(1, n_this)

        for _ in range(n_this):
            if len(samples) >= max_n:
                break

            selected = random.sample(pairs, min(n_demos + 1, len(pairs)))
            demos = selected[:n_demos]
            query_rec = selected[-1]

            use_value = random.random() < value_ratio

            # 20% with description, 80% without
            if random.random() < 0.2:
                instruction = random.choice(ICL_DESC_TEMPLATES).format(
                    target_desc=desc,
                )
                task = "sme_icl_desc"
            else:
                instruction = random.choice(ICL_NO_DESC_TEMPLATES)
                task = "sme_icl_no_desc"

            # Build demo lines
            demo_lines = []
            for i, d in enumerate(demos, 1):
                if use_value:
                    line = DEMO_PAIR_VALUE.format(
                        i=i, src_smi=wrap_smi(d['src_smi']),
                        src_score=f"{d['src_score_norm']:.2f}",
                        frag_src=wrap_smi(d['frag_src']),
                        frag_tgt=wrap_smi(d['frag_tgt']),
                        tgt_smi=wrap_smi(d['tgt_smi']),
                        score=f"{d['score']:.2f}",
                    )
                else:
                    line = DEMO_PAIR_NO_VALUE.format(
                        i=i, src_smi=wrap_smi(d['src_smi']),
                        src_score=f"{d['src_score_norm']:.2f}",
                        frag_src=wrap_smi(d['frag_src']),
                        frag_tgt=wrap_smi(d['frag_tgt']),
                        tgt_smi=wrap_smi(d['tgt_smi']),
                    )
                demo_lines.append(line)

            query_line = QUERY_TEMPLATE.format(
                src_smi=wrap_smi(query_rec['src_smi']),
                src_score=f"{query_rec['src_score_norm']:.2f}",
            )
            input_text = "\n".join(demo_lines) + "\n\n" + query_line

            if use_value:
                task += "_value"

            samples.append({
                "instruction": instruction,
                "input": input_text,
                "output": format_answer(query_rec, use_value),
                "task": task,
            })

    print(f"  ICL samples: {len(samples)}")
    return samples


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    random.seed(args.seed)

    print("=== Extracting pairs from SME trajectories ===")
    pairs = extract_pairs_from_trajectories(args.sme_data_dir)
    print(f"  Total raw pairs: {len(pairs)}")

    print("\nNormalizing scores per property ...")
    pairs = normalize_scores(pairs)

    print("\nDeduplicating by modification pattern ...")
    pairs = deduplicate_by_modify(pairs, max_per_modify=5)
    print(f"  After dedup: {len(pairs)}")

    # Group by property for ICL
    prop_groups = defaultdict(list)
    for p in pairs:
        prop_groups[p['property']].append(p)
    print(f"  Properties: {list(prop_groups.keys())}")
    for prop, group in prop_groups.items():
        print(f"    {prop}: {len(group)} pairs")

    # Allocate budgets
    direct_budget = int(args.max_samples * args.direct_ratio)
    icl_budget = args.max_samples - direct_budget
    print(f"\nBudget: direct={direct_budget}, icl={icl_budget}")

    print("\nBuilding direct samples ...")
    direct_samples = build_direct_samples(pairs, direct_budget, args.value_ratio)

    print("\nBuilding ICL samples ...")
    icl_samples = build_icl_samples(
        prop_groups, icl_budget, args.n_demos, args.value_ratio)

    # Merge, shuffle, split
    all_samples = direct_samples + icl_samples
    random.shuffle(all_samples)
    print(f"\nTotal samples: {len(all_samples)}")

    # Task distribution
    from collections import Counter
    task_dist = Counter(s["task"] for s in all_samples)
    print("Task distribution:")
    for t, c in task_dist.most_common():
        print(f"  {t}: {c} ({c/len(all_samples)*100:.1f}%)")

    # Train/test split
    split_idx = int(len(all_samples) * 0.9999)
    train = all_samples[:split_idx]
    test = all_samples[split_idx:]
    print(f"\nTrain: {len(train)}, Test: {len(test)}")

    # Save
    import os
    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "stage2_pmo_sme_opt_train.json")
    test_path = os.path.join(args.output_dir, "stage2_pmo_opt_test.json")

    with open(train_path, "w") as f:
        json.dump(train, f)
    with open(test_path, "w") as f:
        json.dump(test, f)
    print(f"\nSaved: {train_path}")
    print(f"Saved: {test_path}")

    # Print examples
    print("\n" + "=" * 60)
    print("Sample examples:")
    for i, s in enumerate(all_samples[:5]):
        print(f"\n--- Example {i} (task={s['task']}) ---")
        print(f"INSTRUCTION: {s['instruction'][:200]}")
        print(f"INPUT: {s['input'][:400]}")
        print(f"OUTPUT: {s['output'][:200]}")


if __name__ == "__main__":
    main()
