"""
Build no-fragment molecular optimization SFT data from VERIFIED SME pairs.

This is the no-frag counterpart of build_stage2_sme_opt_data.py. It keeps the
same verified-pair extraction, normalization, deduplication, sampling, and
value/no-value mix, but removes explicit fragment-change supervision from
answers and ICL demonstrations.

Usage:
  python make_data/build_stage2_sme_opt_nofrag_data.py \
    --sme_data_dir ../sme_data \
    --output_dir ../sme_data \
    --max_samples 500000 --seed 42
"""

import json
import os
import random
from collections import Counter, defaultdict

import build_stage2_sme_opt_data as base


base.ANSWER_WITH_VALUE = (
    "\nResult: {tgt_smi} (value: {score})"
    "\n"
)

base.ANSWER_NO_VALUE = (
    "\nResult: {tgt_smi}"
    "\n"
)

base.DEMO_PAIR_VALUE = (
    "Example {i}: Input: {src_smi} (value: {src_score}), "
    "Result: {tgt_smi} (value: {score})"
)

base.DEMO_PAIR_NO_VALUE = (
    "Example {i}: Input: {src_smi} (value: {src_score}), "
    "Result: {tgt_smi}"
)


def mark_nofrag(samples):
    for sample in samples:
        sample["task"] = f"{sample['task']}_nofrag"
    return samples


def main():
    args = base.parse_args()
    random.seed(args.seed)

    print("=== Extracting pairs from SME trajectories ===")
    pairs = base.extract_pairs_from_trajectories(args.sme_data_dir)
    print(f"  Total raw pairs: {len(pairs)}")

    print("\nNormalizing scores per property ...")
    pairs = base.normalize_scores(pairs)

    print("\nDeduplicating by modification pattern ...")
    pairs = base.deduplicate_by_modify(pairs, max_per_modify=5)
    print(f"  After dedup: {len(pairs)}")

    prop_groups = defaultdict(list)
    for pair in pairs:
        prop_groups[pair["property"]].append(pair)
    print(f"  Properties: {list(prop_groups.keys())}")
    for prop, group in prop_groups.items():
        print(f"    {prop}: {len(group)} pairs")

    direct_budget = int(args.max_samples * args.direct_ratio)
    icl_budget = args.max_samples - direct_budget
    print(f"\nBudget: direct={direct_budget}, icl={icl_budget}")

    print("\nBuilding direct no-frag samples ...")
    direct_samples = base.build_direct_samples(pairs, direct_budget, args.value_ratio)

    print("\nBuilding ICL no-frag samples ...")
    icl_samples = base.build_icl_samples(
        prop_groups, icl_budget, args.n_demos, args.value_ratio
    )

    all_samples = mark_nofrag(direct_samples + icl_samples)
    random.shuffle(all_samples)
    print(f"\nTotal samples: {len(all_samples)}")

    task_dist = Counter(s["task"] for s in all_samples)
    print("Task distribution:")
    for task, count in task_dist.most_common():
        print(f"  {task}: {count} ({count / len(all_samples) * 100:.1f}%)")

    split_idx = int(len(all_samples) * 0.9999)
    train = all_samples[:split_idx]
    test = all_samples[split_idx:]
    print(f"\nTrain: {len(train)}, Test: {len(test)}")

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "stage2_pmo_sme_opt_nofrag_train.json")
    test_path = os.path.join(args.output_dir, "stage2_pmo_opt_nofrag_test.json")

    with open(train_path, "w") as f:
        json.dump(train, f)
    with open(test_path, "w") as f:
        json.dump(test, f)
    print(f"\nSaved: {train_path}")
    print(f"Saved: {test_path}")

    print("\n" + "=" * 60)
    print("Sample examples:")
    for i, sample in enumerate(all_samples[:5]):
        print(f"\n--- Example {i} (task={sample['task']}) ---")
        print(f"INSTRUCTION: {sample['instruction'][:200]}")
        print(f"INPUT: {sample['input'][:400]}")
        print(f"OUTPUT: {sample['output'][:200]}")


if __name__ == "__main__":
    main()
