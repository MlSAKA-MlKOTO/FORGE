"""
Build no-fragment molecular optimization SFT data from ChEMBL MMP pairs.

This is the no-frag counterpart of build_stage2_chembl_opt_data.py. It keeps
the same loading, filtering, score normalization, sampling, and value/no-value
mix, but removes explicit fragment-change supervision from answers and ICL
demonstrations.

Usage:
  python make_data/build_stage2_chembl_opt_nofrag_data.py \
    --mmp_path ../sme_data/chembl_mmp_data.pkl \
    --desc_path ../sme_data/chembl_target_descriptions.json \
    --output_dir ../sme_data \
    --max_samples 2000000 --seed 42
"""

import json
import os
import random
from collections import Counter

import build_stage2_chembl_opt_data as base


base.ANSWER_WITH_VALUE = (
    "\nResult: {tgt_smi} (activity: {score})"
    "\n"
)

base.ANSWER_NO_VALUE = (
    "\nResult: {tgt_smi}"
    "\n"
)

base.DEMO_PAIR_VALUE = (
    "Example {i}: Input: {src_smi} (activity: {src_score}), "
    "Result: {tgt_smi} (activity: {score})"
)

base.DEMO_PAIR_NO_VALUE = (
    "Example {i}: Input: {src_smi} (activity: {src_score}), "
    "Result: {tgt_smi}"
)


def mark_nofrag(samples):
    for sample in samples:
        sample["task"] = f"{sample['task']}_nofrag"
    return samples


def main():
    args = base.parse_args()
    random.seed(args.seed)

    mmp_data, target_descs = base.load_data(args.mmp_path, args.desc_path)

    print(
        "Orienting pairs and normalizing pChEMBL "
        f"(max_frag_atoms={args.max_frag_atoms}, "
        f"max_frag_ratio={args.max_frag_ratio}) ..."
    )
    oriented, _ = base.orient_and_normalize(
        mmp_data, args.max_frag_atoms, args.max_frag_ratio
    )
    print(f"  {len(oriented)} oriented pairs kept")

    target_groups = base.group_by_target(oriented)
    print(f"  {len(target_groups)} targets")

    direct_budget = int(args.max_samples * args.direct_ratio)
    icl_budget = args.max_samples - direct_budget
    print(f"\nBudget: direct={direct_budget}, icl={icl_budget}")

    print("\nBuilding direct no-frag samples ...")
    direct_samples = base.build_direct_samples(
        oriented, target_descs, direct_budget, args.value_ratio
    )

    print("\nBuilding ICL no-frag samples ...")
    icl_samples = base.build_icl_samples(
        target_groups, target_descs, icl_budget, args.n_demos, args.value_ratio
    )

    all_samples = mark_nofrag(direct_samples + icl_samples)
    random.shuffle(all_samples)
    print(f"\nTotal samples: {len(all_samples)}")

    task_dist = Counter(s["task"] for s in all_samples)
    print("Task distribution:")
    for task, count in task_dist.most_common():
        print(f"  {task}: {count} ({count / len(all_samples) * 100:.1f}%)")

    split_idx = int(len(all_samples) * 0.9)
    train = all_samples[:split_idx]
    test = all_samples[split_idx:]
    print(f"\nTrain: {len(train)}, Test: {len(test)}")

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "stage2_chembl_opt_nofrag_train.json")
    test_path = os.path.join(args.output_dir, "stage2_chembl_opt_nofrag_test.json")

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
        print(f"INPUT: {sample['input'][:300]}")
        print(f"OUTPUT: {sample['output'][:200]}")


if __name__ == "__main__":
    main()
