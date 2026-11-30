"""
Build molecular optimization SFT data from ChEMBL MMP pairs.

After orienting each pair, validate both labeled decompositions ignoring
stereo, keep the source SMILES, and align the target traversal to the source
while preserving the recorded target's stereo.
Invalid pairs are excluded from direct samples and ICL demos/queries alike.

Variants:
  Instruction: direct_with_desc (30%), direct_with_name (30%),
               icl_with_desc (20%), icl_no_desc (20%)
  Output:      frag_with_value (50%), frag_no_value (50%)

Usage:
  python build_chembl_opt_data.py \
    --mmp_path ../sme_data/chembl_mmp_data.pkl \
    --desc_path ../sme_data/chembl_target_descriptions.json \
    --output_dir ../sme_data \
    --max_samples 2000000 --seed 42
"""

import argparse
import json
import pickle
import random
from collections import Counter, defaultdict
import re
from multiprocessing import get_context

if __package__:
    from .chembl_mmp_alignment import align_mmp_target
else:
    from chembl_mmp_alignment import align_mmp_target
# ── Formatting helpers ──────────────────────────────────────────────────────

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
# ── Instruction templates ───────────────────────────────────────────────────

DIRECT_DESC_TEMPLATES = [
    "Optimize the molecule {src_smi} to improve its bioactivity for '{target_desc}'.",
    "Modify the molecule {src_smi} to increase the activity against '{target_desc}'.",
    "Given the molecule {src_smi}, propose a structural modification to enhance its bioactivity for '{target_desc}'.",
]

DIRECT_NAME_TEMPLATES = [
    "Increase the '{target_name}' activity of the molecule {src_smi}.",
    "Optimize the molecule {src_smi} to improve '{target_name}' activity.",
    "Modify the molecule {src_smi} to enhance its '{target_name}' activity.",
]

ICL_DESC_TEMPLATES = [
    "The following examples show successful molecular optimizations for '{target_desc}'. Based on these patterns, optimize the query molecule to improve its activity.",
    "Study the optimization examples below for '{target_desc}'. Then apply a similar strategy to the query molecule.",
    "Given these successful modifications for '{target_desc}', propose an optimization for the query molecule.",
]

ICL_NO_DESC_TEMPLATES = [
    "The following examples show successful molecular optimizations for an unknown property. Deduce the optimization pattern and apply it to the query molecule.",
    "Study the optimization examples below. Predict a suitable modification for the query molecule.",
    "Based on the demonstrated molecular optimizations, propose a modification for the query molecule.",
]
# ── Answer templates ────────────────────────────────────────────────────────

ANSWER_WITH_VALUE = (
    "\nModification: {frag_src} >> {frag_tgt}"
    "\nResult: {tgt_smi} (activity: {score})"
    "\n"
)

ANSWER_NO_VALUE = (
    "\nModification: {frag_src} >> {frag_tgt}"
    "\nResult: {tgt_smi}"
    "\n"
)

# ── ICL demo/query templates ───────────────────────────────────────────────

# Mode "pair": full optimization process with before/after scores
DEMO_PAIR_VALUE = 'Example {i}: Input: {src_smi} (activity: {src_score}), Modification: {frag_src} >> {frag_tgt}, Result: {tgt_smi} (activity: {score})'
DEMO_PAIR_NO_VALUE = 'Example {i}: Input: {src_smi} (activity: {src_score}), Modification: {frag_src} >> {frag_tgt}, Result: {tgt_smi}'

QUERY_TEMPLATE = 'Query: Optimize {src_smi} (activity: {src_score})'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mmp_path", default="../sme_data/chembl_mmp_data.pkl")
    p.add_argument("--desc_path", default="../sme_data/chembl_target_descriptions.json")
    p.add_argument("--output_dir", default="../sme_data")
    p.add_argument("--max_samples", type=int, default=1_000_000)
    p.add_argument("--n_demos", type=int, default=5)
    p.add_argument("--direct_ratio", type=float, default=0.1,
                   help="Fraction of max_samples allocated to direct mode")
    p.add_argument("--value_ratio", type=float, default=0.8,
                   help="Fraction of samples with property values")
    p.add_argument("--max_frag_atoms", type=int, default=15,
                   help="Max heavy atoms in either fragment (default 15, keeps ~81%%)")
    p.add_argument("--max_frag_ratio", type=float, default=0.4,
                   help="Max ratio of fragment size to molecule size (default 0.5, keeps ~90%%)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_data(mmp_path, desc_path):
    print(f"Loading MMP data from {mmp_path} ...")
    with open(mmp_path, "rb") as f:
        mmp_data = pickle.load(f)
    print(f"  {len(mmp_data)} pairs loaded")

    print(f"Loading target descriptions from {desc_path} ...")
    with open(desc_path) as f:
        target_descs = json.load(f)
    print(f"  {len(target_descs)} targets loaded")
    return mmp_data, target_descs


def _count_heavy_atoms(smi):
    """Count heavy atoms in a SMILES string using RDKit."""
    # from rdkit import Chem
    # mol = Chem.MolFromSmiles(smi)
    # return mol.GetNumHeavyAtoms() if mol else None
    return sum(1 for c in smi if c.isalpha() and c.upper() != 'H')


def _align_record(record):
    return align_mmp_target(record['src_smi'], record['tgt_smi'], record['context'],
                            record['frag_src'], record['frag_tgt'])


def orient_and_normalize(mmp_data, max_frag_atoms=15, max_frag_ratio=0.5, num_workers=1):
    """Orient pairs so delta > 0 (improvement), compute per-target min-max normalization.
    Filter oversized/invalid replacements and align target traversal to source.
    Direct samples and every ICL demo/query share these processed records.
    """
    # Collect per-target pChEMBL values for normalization
    target_values = defaultdict(list)
    for d in mmp_data:
        tid = d["tid"]
        target_values[tid].append(d["pchembl_a"])
        target_values[tid].append(d["pchembl_b"])

    target_stats = {}
    for tid, vals in target_values.items():
        v_min, v_max = min(vals), max(vals)
        v_range = v_max - v_min if v_max > v_min else 1.0
        target_stats[tid] = (v_min, v_range)

    # Orient, filter, and normalize
    oriented = []
    n_filtered = 0
    alignment_counts = Counter()
    for d in mmp_data:
        tid = d["tid"]
        v_min, v_range = target_stats[tid]

        if d["delta_pchembl"] > 0:
            src_smi, tgt_smi = d["smi_a"], d["smi_b"]
            frag_src, frag_tgt = d["frag_a"], d["frag_b"]
            pchembl_src, pchembl_tgt = d["pchembl_a"], d["pchembl_b"]
        else:
            src_smi, tgt_smi = d["smi_b"], d["smi_a"]
            frag_src, frag_tgt = d["frag_b"], d["frag_a"]
            pchembl_src, pchembl_tgt = d["pchembl_b"], d["pchembl_a"]

        # Fragment size filter
        fa = _count_heavy_atoms(frag_src)
        fb = _count_heavy_atoms(frag_tgt)
        mol_size = _count_heavy_atoms(src_smi)
        if fa is None or fb is None or mol_size is None or mol_size == 0:
            n_filtered += 1
            continue
        max_frag = max(fa, fb)
        if max_frag > max_frag_atoms or max_frag / mol_size > max_frag_ratio:
            n_filtered += 1
            continue

        score = (pchembl_tgt - v_min) / v_range
        src_score = (pchembl_src - v_min) / v_range

        oriented.append({
            "src_smi": src_smi,
            "tgt_smi": tgt_smi,
            "frag_src": frag_src,
            "frag_tgt": frag_tgt,
            "context": d["context"],
            "tid": tid,
            "score": round(score, 2),
            "src_score": round(src_score, 2),
        })

    print(f"  Validating/alignment: {len(oriented):,} size-filtered pairs", flush=True)
    pool = get_context('spawn').Pool(num_workers) if num_workers > 1 else None
    try:
        results = (pool.imap(_align_record, oriented, chunksize=256) if pool
                   else map(_align_record, oriented))
        kept = []
        for index, (record, (target, status)) in enumerate(zip(oriented, results), 1):
            alignment_counts[status] += 1
            if target is None:
                n_filtered += 1
            else:
                # Copy rather than mutate records while a pool feeder may
                # still be serializing nearby input records.
                record = dict(record, tgt_smi=target, alignment_status=status)
                kept.append(record)
            if index % 100_000 == 0:
                print(f"  Aligned {index:,}/{len(oriented):,}", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    oriented = kept
    print(f"  Filtered out {n_filtered} pairs ({n_filtered/max(1, len(mmp_data))*100:.1f}%)")
    print(f"  MMP validation/alignment: {dict(alignment_counts)}")
    return oriented, target_stats


def group_by_target(oriented):
    """Group oriented pairs by target for ICL sampling."""
    groups = defaultdict(list)
    for rec in oriented:
        groups[rec["tid"]].append(rec)
    return groups


def format_answer(rec, use_value):
    if use_value:
        return ANSWER_WITH_VALUE.format(
            frag_src=wrap_smi(rec["frag_src"]),
            frag_tgt=wrap_smi(rec["frag_tgt"]),
            tgt_smi=wrap_smi(rec["tgt_smi"]),
            score=f"{rec['score']:.2f}",
        )
    else:
        return ANSWER_NO_VALUE.format(
            frag_src=wrap_smi(rec["frag_src"]),
            frag_tgt=wrap_smi(rec["frag_tgt"]),
            tgt_smi=wrap_smi(rec["tgt_smi"]),
        )

def filter(t):
    pattern = [
        # JNK3 相关
        'jnk 3','jnk3', 'jnk-3',
        
        # DRD2 相关
        'drd 2','drd2', 'drd-2', 'dopamine receptor d2', 'd2dr', 'd2r',
        
        # GSK3beta 相关
        'gsk 3b','gsk3b', 'gsk-3b', 'gsk3beta', 'gsk-3beta', 'glycogen synthase kinase 3 beta', 'glycogen synthase kinase-3 beta',
    ]
    tl=t.lower()
    for p in pattern:
        if p in t:
            return True
    return False

def build_direct_samples(oriented, target_descs, max_n, value_ratio):
    """Build direct (non-ICL) optimization samples."""
    random.shuffle(oriented)
    samples = []

    for rec in oriented:
        if len(samples) >= max_n:
            break
        
        tid_str = str(rec["tid"])
        desc_info = target_descs.get(tid_str, {})
        has_desc = bool(desc_info.get("description"))
        target_name = desc_info.get("target_name", "")
        target_desc = desc_info.get("description", "")

        if filter(target_desc):
            continue

        use_value = random.random() < value_ratio

        # 50/50 split between desc and name variants
        r = random.random()
        if r < 0.5 and has_desc:
            instruction = random.choice(DIRECT_DESC_TEMPLATES).format(
                src_smi=wrap_smi(rec["src_smi"]),
                target_desc=target_desc,
            )
            task = "chembl_direct_desc"
        elif target_name:
            instruction = random.choice(DIRECT_NAME_TEMPLATES).format(
                src_smi=wrap_smi(rec["src_smi"]),
                target_name=target_name,
            )
            task = "chembl_direct_name"
        else:
            # Fallback: use desc if available, otherwise skip
            if has_desc:
                instruction = random.choice(DIRECT_DESC_TEMPLATES).format(
                    src_smi=wrap_smi(rec["src_smi"]),
                    target_desc=target_desc,
                )
                task = "chembl_direct_desc"
            else:
                continue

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


def build_icl_samples(target_groups, target_descs, max_n, n_demos, value_ratio):
    """Build ICL optimization samples — demos from same target, different pairs."""
    samples = []

    # Filter targets with enough pairs for ICL
    eligible_tids = [tid for tid, pairs in target_groups.items()
                     if len(pairs) >= n_demos + 1]
    print(f"  Targets eligible for ICL (>= {n_demos+1} pairs): {len(eligible_tids)}")

    if not eligible_tids:
        return samples

    # Distribute samples across targets
    samples_per_target = max(1, max_n // len(eligible_tids))

    for tid in eligible_tids:
        if len(samples) >= max_n:
            break

        pairs = target_groups[tid]
        tid_str = str(tid)
        desc_info = target_descs.get(tid_str, {})
        has_desc = bool(desc_info.get("description"))
        target_desc = desc_info.get("description", "")
        if filter(target_desc):
            continue
        n_samples_this_target = min(samples_per_target,
                                    len(pairs) // (n_demos + 1))
        n_samples_this_target = max(1, n_samples_this_target)

        for _ in range(n_samples_this_target):
            if len(samples) >= max_n:
                break

            # Sample n_demos + 1 pairs
            selected = random.sample(pairs, min(n_demos + 1, len(pairs)))
            demos = selected[:n_demos]
            query_rec = selected[-1]

            use_value = random.random() < value_ratio

            # Choose ICL variant: with_desc (50%) or no_desc (50%)
            if has_desc and random.random() < 0.2:
                instruction = random.choice(ICL_DESC_TEMPLATES).format(
                    target_desc=target_desc,
                )
                task = "chembl_icl_desc"
            else:
                instruction = random.choice(ICL_NO_DESC_TEMPLATES)
                task = "chembl_icl_no_desc"

            # Build demo block — pair mode with src_score
            demo_lines = []
            for i, d in enumerate(demos, 1):
                if use_value:
                    line = DEMO_PAIR_VALUE.format(
                        i=i, src_smi=wrap_smi(d["src_smi"]),
                        src_score=f"{d['src_score']:.2f}",
                        frag_src=wrap_smi(d["frag_src"]),
                        frag_tgt=wrap_smi(d["frag_tgt"]),
                        tgt_smi=wrap_smi(d["tgt_smi"]),
                        score=f"{d['score']:.2f}",
                    )
                else:
                    line = DEMO_PAIR_NO_VALUE.format(
                        i=i, src_smi=wrap_smi(d["src_smi"]),
                        src_score=f"{d['src_score']:.2f}",
                        frag_src=wrap_smi(d["frag_src"]),
                        frag_tgt=wrap_smi(d["frag_tgt"]),
                        tgt_smi=wrap_smi(d["tgt_smi"]),
                    )
                demo_lines.append(line)

            query_line = QUERY_TEMPLATE.format(
                src_smi=wrap_smi(query_rec["src_smi"]),
                src_score=f"{query_rec['src_score']:.2f}",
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


def main():
    args = parse_args()
    random.seed(args.seed)

    mmp_data, target_descs = load_data(args.mmp_path, args.desc_path)

    print(f"Orienting pairs and normalizing pChEMBL (max_frag_atoms={args.max_frag_atoms}, max_frag_ratio={args.max_frag_ratio}) ...")
    oriented, target_stats = orient_and_normalize(
        mmp_data, args.max_frag_atoms, args.max_frag_ratio)
    print(f"  {len(oriented)} oriented pairs kept")

    target_groups = group_by_target(oriented)
    print(f"  {len(target_groups)} targets")

    # Allocate sample budgets
    direct_budget = int(args.max_samples * args.direct_ratio)
    icl_budget = args.max_samples - direct_budget
    print(f"\nBudget: direct={direct_budget}, icl={icl_budget}")

    print("\nBuilding direct samples ...")
    direct_samples = build_direct_samples(
        oriented, target_descs, direct_budget, args.value_ratio)

    print("\nBuilding ICL samples ...")
    icl_samples = build_icl_samples(
        target_groups, target_descs, icl_budget, args.n_demos, args.value_ratio)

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
    split_idx = int(len(all_samples) * 0.9)
    train = all_samples[:split_idx]
    test = all_samples[split_idx:]
    print(f"\nTrain: {len(train)}, Test: {len(test)}")

    # Save
    import os
    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "stage2_chembl_opt_train.json")
    test_path = os.path.join(args.output_dir, "stage2_chembl_opt_test.json")

    with open(train_path, "w") as f:
        json.dump(train, f)
    with open(test_path, "w") as f:
        json.dump(test, f)
    print(f"\nSaved: {train_path}")
    print(f"Saved: {test_path}")

    # Print a few examples
    print("\n" + "="*60)
    print("Sample examples:")
    for i, s in enumerate(all_samples[:5]):
        print(f"\n--- Example {i} (task={s['task']}) ---")
        print(f"INSTRUCTION: {s['instruction'][:200]}")
        print(f"INPUT: {s['input'][:300]}")
        print(f"OUTPUT: {s['output'][:200]}")


if __name__ == "__main__":
    main()
