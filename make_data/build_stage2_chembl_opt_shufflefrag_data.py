"""
Build shuffled-fragment-direction molecular optimization SFT data from ChEMBL
MMP pairs.

This ablation keeps fragment supervision but removes the directional prior:
after orienting each molecule pair from lower to higher activity, the script
swaps frag_src/frag_tgt with 50% probability before formatting the data. The
optimized molecule result remains unchanged, so only the explicit fragment
modification direction is randomized.

Usage:
  python build_stage2_chembl_opt_shufflefrag_data.py \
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


def shuffle_fragment_direction(records, swap_ratio=0.5):
    shuffled = []
    n_swapped = 0
    for rec in records:
        new_rec = dict(rec)
        if random.random() < swap_ratio:
            new_rec["frag_src"], new_rec["frag_tgt"] = (
                new_rec["frag_tgt"],
                new_rec["frag_src"],
            )
            n_swapped += 1
        shuffled.append(new_rec)
    return shuffled, n_swapped


def mark_shufflefrag(samples):
    for sample in samples:
        sample["task"] = f"{sample['task']}_shufflefrag"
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

    oriented, n_swapped = shuffle_fragment_direction(oriented)
    swap_pct = n_swapped / len(oriented) * 100 if oriented else 0.0
    print(
        "  Randomized fragment direction for "
        f"{n_swapped}/{len(oriented)} pairs ({swap_pct:.1f}%)"
    )

    target_groups = base.group_by_target(oriented)
    print(f"  {len(target_groups)} targets")

    direct_budget = int(args.max_samples * args.direct_ratio)
    icl_budget = args.max_samples - direct_budget
    print(f"\nBudget: direct={direct_budget}, icl={icl_budget}")

    print("\nBuilding direct shuffle-frag samples ...")
    direct_samples = base.build_direct_samples(
        oriented, target_descs, direct_budget, args.value_ratio
    )

    print("\nBuilding ICL shuffle-frag samples ...")
    icl_samples = base.build_icl_samples(
        target_groups, target_descs, icl_budget, args.n_demos, args.value_ratio
    )

    all_samples = mark_shufflefrag(direct_samples + icl_samples)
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
    train_path = os.path.join(
        args.output_dir, "stage2_chembl_opt_shufflefrag_train.json"
    )
    test_path = os.path.join(
        args.output_dir, "stage2_chembl_opt_shufflefrag_test.json"
    )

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
