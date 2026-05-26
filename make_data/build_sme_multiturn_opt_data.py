"""
Build multi-turn molecular optimization SFT data from VERIFIED SME trajectories.

Aligned with ./make_data/build_chembl_opt_data.py (same wrap_smi tag, same
instruction template families, same answer format), but:
  * source data is `verified_{property}_{mode}.pickle` from
    postprocess_sme_filtered.py (atom-map-verified labeled fragments);
  * the answer concatenates *every* verified step in one sub-trajectory,
    so the model learns to emit a multi-step optimization plan in one shot.

Variants:
  Instruction: direct (10%), icl_no_desc (72%), icl_with_desc (18%)
  Output:      with_value (80%), no_value (20%)

Usage:
  python make_data/build_sme_multiturn_opt_data.py \
      --sme_data_dir ./sme_data --output_dir ./sme_data \
      --max_samples 500000 --seed 42
"""

import argparse
import json
import os
import pickle
import random
from collections import Counter, defaultdict
import re
import numpy as np


# ── property metadata (kept in sync with build_sme_opt_data.py) ──────────────

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# SME_PROPERTIES = [
#     ('ESOL', 'higher', sigmoid),
#     ('BBBP', 'higher', lambda x: x),
#     ('hERG', 'lower', lambda x: 1 - x),
#     ('lipop', 'higher', sigmoid),
#     ('Mutagenicity', 'lower', lambda x: 1 - x),
# ]
SME_PROPERTIES = [
    ('ESOL', 'higher', sigmoid),
    ('BBBP', 'higher', lambda x: x),
    ('hERG', 'lower', lambda x: 1 - x),
    ('lipop', 'higher', lambda x: x),
    ('Mutagenicity', 'lower', lambda x: 1 - x),
]

PROPERTY_DESCRIPTIONS = {
    'ESOL': 'aqueous solubility (ESOL)',
    'BBBP': 'blood-brain barrier permeability (BBBP)',
    'hERG': 'hERG safety (low channel blocking)',
    'lipop': 'lipophilicity',
    'Mutagenicity': 'non-mutagenicity (low Ames test risk)',
}

PROPERTY_DIRECTION = {p: 'improve' for p, _, _ in SME_PROPERTIES}


# ── templates (mirror build_chembl_opt_data.py) ──────────────────────────────

# wrap_smi = lambda x: f'<start_smiles>{x}<end_smiles>'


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

DIRECT_DESC_TEMPLATES = [
    "Optimize the molecule {src_smi} to {direction} its {target_desc}.",
    "Modify the molecule {src_smi} to {direction} {target_desc}.",
    "Given the molecule {src_smi}, propose a sequence of structural modifications to {direction} its {target_desc}.",
]

DIRECT_NAME_TEMPLATES = [
    "{direction_cap} the '{target_name}' of the molecule {src_smi}.",
    "Optimize the molecule {src_smi} to {direction} '{target_name}'.",
    "Modify the molecule {src_smi} step-by-step to {direction} its '{target_name}'.",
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

# per-step blocks (multi-turn answer is the concatenation)
STEP_WITH_VALUE = (
    "Modification: {frag_src} >> {frag_tgt}\n"
    "Result: {tgt_smi} (value: {score})\n"
)
STEP_NO_VALUE = (
    "Modification: {frag_src} >> {frag_tgt}\n"
    "Result: {tgt_smi}\n"
)

DEMO_VALUE = ('Example {i}: Input: {src_smi} (value: {src_score}), '
              'Modification: {frag_src} >> {frag_tgt}, '
              'Result: {tgt_smi} (value: {score})')
DEMO_NO_VALUE = ('Example {i}: Input: {src_smi} (value: {src_score}), '
                 'Modification: {frag_src} >> {frag_tgt}, '
                 'Result: {tgt_smi}')

QUERY_TEMPLATE = 'Query: Optimize {src_smi} (value: {src_score})'


# ── loading + normalization ──────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sme_data_dir", default="../sme_data")
    p.add_argument("--output_dir", default="../sme_data")
    p.add_argument("--max_samples", type=int, default=1_000_000)
    p.add_argument("--n_demos", type=int, default=5)
    p.add_argument("--direct_ratio", type=float, default=1)
    p.add_argument("--value_ratio", type=float, default=1)
    p.add_argument("--max_steps_per_traj", type=int, default=6)
    p.add_argument("--balance_property", type=int, default=1,
                   help="If 1, upsample per-property to match the max property count.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def balance_by_property(samples):
    """Upsample per-property so each property reaches the max-property count.
    Mirrors make_stage2_data.ipynb cell 30 pattern."""
    by_prop = defaultdict(list)
    for s in samples:
        by_prop[s["property"]].append(s)
    if not by_prop:
        return samples
    max_len = max(len(v) for v in by_prop.values())
    out = []
    for prop, lst in by_prop.items():
        n = len(lst)
        if n == 0:
            continue
        quotient, remainder = divmod(max_len, n)
        upsampled = lst * quotient + random.sample(lst, remainder)
        print(f"  {prop}: {n} -> {len(upsampled)} (x{quotient} + {remainder})")
        out.extend(upsampled)
    return out


def load_trajectories(sme_data_dir):
    """dict[property] -> list[sub_trajectory]; per-step transformed values added."""
    out = {}
    for prop, mode, transform in SME_PROPERTIES:
        path = os.path.join(sme_data_dir, f"verified_{prop}_{mode}.pickle")
        if not os.path.exists(path):
            print(f"  [skip] {path} not found")
            continue
        with open(path, 'rb') as f:
            sub_trajs = pickle.load(f)
        for t in sub_trajs:
            for s in t:
                s['src_value_t'] = float(transform(s['src_value']))
                s['tgt_value_t'] = float(transform(s['tgt_value']))
        out[prop] = sub_trajs
        print(f"  {prop} ({mode}): {len(sub_trajs)} sub-trajs, "
              f"{sum(len(t) for t in sub_trajs)} steps")
    return out


def normalize_per_property(prop_trajs):
    for prop, trajs in prop_trajs.items():
        vals = [v for t in trajs for s in t
                for v in (s['src_value_t'], s['tgt_value_t'])]
        if not vals:
            continue
        v_min, v_max = min(vals), max(vals)
        v_range = v_max - v_min if v_max > v_min else 1.0
        for t in trajs:
            for s in t:
                s['src_score'] = round((s['src_value_t'] - v_min) / v_range, 2)
                s['tgt_score'] = round((s['tgt_value_t'] - v_min) / v_range, 2)
        print(f"  {prop}: min={v_min:.3f}, max={v_max:.3f}")


# ── formatting ───────────────────────────────────────────────────────────────

def format_multi_turn_answer(traj, use_value):
    tmpl = STEP_WITH_VALUE if use_value else STEP_NO_VALUE
    pieces = ['']
    for s in traj:
        if use_value:
            pieces.append(tmpl.format(
                frag_src=wrap_smi(s['frag_src']),
                frag_tgt=wrap_smi(s['frag_tgt']),
                tgt_smi=wrap_smi(s['tgt_smi']),
                score=f"{s['tgt_score']:.2f}",
            ))
        else:
            pieces.append(tmpl.format(
                frag_src=wrap_smi(s['frag_src']),
                frag_tgt=wrap_smi(s['frag_tgt']),
                tgt_smi=wrap_smi(s['tgt_smi']),
            ))
    return '\n'.join(pieces) + '\n'


def format_demo_line(s, i, use_value):
    if use_value:
        return DEMO_VALUE.format(
            i=i, src_smi=wrap_smi(s['src_smi']),
            src_score=f"{s['src_score']:.2f}",
            frag_src=wrap_smi(s['frag_src']),
            frag_tgt=wrap_smi(s['frag_tgt']),
            tgt_smi=wrap_smi(s['tgt_smi']),
            score=f"{s['tgt_score']:.2f}",
        )
    return DEMO_NO_VALUE.format(
        i=i, src_smi=wrap_smi(s['src_smi']),
        src_score=f"{s['src_score']:.2f}",
        frag_src=wrap_smi(s['frag_src']),
        frag_tgt=wrap_smi(s['frag_tgt']),
        tgt_smi=wrap_smi(s['tgt_smi']),
    )


# ── sample builders ──────────────────────────────────────────────────────────

def build_direct_samples(prop_trajs, max_n, value_ratio):
    samples = []
    flat = [(prop, t) for prop, trajs in prop_trajs.items() for t in trajs]
    random.shuffle(flat)
    for prop, traj in flat:
        if len(samples) >= max_n:
            break
        if not traj:
            continue
        desc = PROPERTY_DESCRIPTIONS[prop]
        direction = PROPERTY_DIRECTION[prop]
        direction_cap = direction.capitalize()
        use_value = random.random() < value_ratio

        if random.random() < 0:
            instruction = random.choice(DIRECT_DESC_TEMPLATES).format(
                src_smi=wrap_smi(traj[0]['src_smi']),
                target_desc=desc, direction=direction)
            task = "sme_mt_direct_desc"
        else:
            instruction = random.choice(DIRECT_NAME_TEMPLATES).format(
                src_smi=wrap_smi(traj[0]['src_smi']),
                target_name=prop,
                direction=direction, direction_cap=direction_cap)
            task = "sme_mt_direct_name"

        if use_value:
            task += "_value"

        samples.append({
            "instruction": "",
            "input": instruction,
            "output": format_multi_turn_answer(traj, use_value),
            "task": task,
            "n_steps": len(traj),
            "property": prop,
        })
    print(f"  Direct (multi-turn) samples: {len(samples)}")
    return samples


def build_icl_samples(prop_trajs, max_n, n_demos, value_ratio):
    """ICL: demos = single steps from other sub-trajectories of the same property,
    query = one full multi-turn sub-trajectory."""
    samples = []
    eligible = [p for p, trajs in prop_trajs.items() if len(trajs) >= 2]
    if not eligible:
        return samples
    print(f"  Eligible properties: {eligible}")

    samples_per_prop = max(1, max_n // len(eligible))

    for prop in eligible:
        if len(samples) >= max_n:
            break
        trajs = prop_trajs[prop]
        all_steps_by_traj = [(idx, s) for idx, t in enumerate(trajs) for s in t]
        if len(all_steps_by_traj) < n_demos + 1:
            continue
        desc = PROPERTY_DESCRIPTIONS[prop]

        for _ in range(samples_per_prop):
            if len(samples) >= max_n:
                break
            qi = random.randrange(len(trajs))
            query_traj = trajs[qi]
            if not query_traj:
                continue
            candidates = [s for idx, s in all_steps_by_traj if idx != qi]
            if len(candidates) < n_demos:
                continue
            demos = random.sample(candidates, n_demos)
            use_value = random.random() < value_ratio

            if random.random() < 0.2:
                instruction = random.choice(ICL_DESC_TEMPLATES).format(target_desc=desc)
                task = "sme_mt_icl_desc"
            else:
                instruction = random.choice(ICL_NO_DESC_TEMPLATES)
                task = "sme_mt_icl_no_desc"

            demo_lines = [format_demo_line(d, i + 1, use_value)
                          for i, d in enumerate(demos)]
            query_line = QUERY_TEMPLATE.format(
                src_smi=wrap_smi(query_traj[0]['src_smi']),
                src_score=f"{query_traj[0]['src_score']:.2f}",
            )
            input_text = "\n".join(demo_lines) + "\n\n" + query_line
            if use_value:
                task += "_value"

            samples.append({
                "instruction": instruction,
                "input": input_text,
                "output": format_multi_turn_answer(query_traj, use_value),
                "task": task,
                "n_steps": len(query_traj),
                "property": prop,
            })
    print(f"  ICL (multi-turn) samples: {len(samples)}")
    return samples


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    random.seed(args.seed)

    print("=== Loading verified trajectories ===")
    prop_trajs = load_trajectories(args.sme_data_dir)
    if not prop_trajs:
        print("No verified_*.pickle found. Run postprocess_sme_filtered.py first.")
        return

    print("\n=== Truncating long trajectories ===")
    for prop in prop_trajs:
        prop_trajs[prop] = [t[:args.max_steps_per_traj] for t in prop_trajs[prop] if t]

    print("\n=== Per-property normalization ===")
    normalize_per_property(prop_trajs)

    direct_budget = int(args.max_samples * args.direct_ratio)
    icl_budget = args.max_samples - direct_budget
    print(f"\nBudget: direct={direct_budget}, icl={icl_budget}")

    print("\n=== Direct samples ===")
    direct_samples = build_direct_samples(prop_trajs, direct_budget, args.value_ratio)

    print("\n=== ICL samples ===")
    icl_samples = build_icl_samples(prop_trajs, icl_budget, args.n_demos, args.value_ratio)

    all_samples = direct_samples + icl_samples
    random.shuffle(all_samples)
    print(f"\nTotal samples: {len(all_samples)}")

    task_dist = Counter(s["task"] for s in all_samples)
    print("Task distribution:")
    for t, c in task_dist.most_common():
        print(f"  {t}: {c} ({c/max(1,len(all_samples))*100:.1f}%)")
    step_dist = Counter(s["n_steps"] for s in all_samples)
    print("Step-count distribution:")
    for k in sorted(step_dist):
        print(f"  {k} step(s): {step_dist[k]}")
    prop_dist = Counter(s["property"] for s in all_samples)
    print("Property distribution:")
    for k, v in prop_dist.most_common():
        print(f"  {k}: {v}")

    split_idx = int(len(all_samples) * 0.99999)
    train, test = all_samples[:split_idx], all_samples[split_idx:]
    print(f"\nTrain (pre-balance): {len(train)}, Test: {len(test)}")

    if args.balance_property:
        print("\n=== Balancing train by property (upsample to max) ===")
        train = balance_by_property(train)
        random.shuffle(train)
        print(f"Train (post-balance): {len(train)}")
        prop_dist_b = Counter(s["property"] for s in train)
        print("Balanced property distribution:")
        for k, v in prop_dist_b.most_common():
            print(f"  {k}: {v}")
        task_dist_b = Counter(s["task"] for s in train)
        print("Balanced task distribution:")
        for t, c in task_dist_b.most_common():
            print(f"  {t}: {c} ({c/max(1,len(train))*100:.1f}%)")

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "stage2_sme_multiturn_train.json")
    test_path = os.path.join(args.output_dir, "stage2_sme_multiturn_test.json")
    # with open(train_path, "w") as f:
    #     json.dump(train, f)
    # with open(test_path, "w") as f:
    #     json.dump(test, f)
    print(f"\nSaved -> {train_path}")
    print(f"Saved -> {test_path}")

    print("\n" + "=" * 60)
    print("Sample examples:")
    for i, s in enumerate(all_samples[:3]):
        print(f"\n--- Example {i} (task={s['task']}, n_steps={s['n_steps']}) ---")
        print(f"INSTRUCTION: {s['instruction'][:200]}")
        print(f"INPUT: {s['input'][:300]}")
        print(f"OUTPUT: {s['output'][:600]}")


if __name__ == "__main__":
    main()
