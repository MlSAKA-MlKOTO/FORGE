"""Build the Stage 1 random-ranking ablation dataset.

This script uses the same sources and sampling ratios as ``build_stage1_all.py``
but replaces ranking-derived training labels with random labels. It randomizes:

  * direct and ICL query rankings;
  * fragment/score assignments in magnitude rankings;
  * vulnerability targets (the weakest fragment is a ranking endpoint); and
  * demonstration rankings embedded in ICL inputs.

Decomposition and general molecule-design samples are unchanged. Test labels are
also left unchanged so the ablation is evaluated against the regular Stage 1
test set.

The default paths are resolved relative to this file, so the command can be run
from either the repository root or ``make_data``::

    python make_data/build_stage1_all_random_ranking.py \
        --total_samples 2000000 --seed 42
"""

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict


SMILES_RE = re.compile(r"<start_smiles>(.*?)<end_smiles>")
QUOTED_SMILES_RE = re.compile(r'"([^"\n]+)"')
DEMO_RANKING_RE = re.compile(r"(Fragment Ranking:\s*)([^\n]+)")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "sme_data"))


def data_path(*parts):
    return os.path.join(DEFAULT_DATA_DIR, *parts)


def load_json(path):
    print(f"  Loading {path}...")
    with open(path) as f:
        data = json.load(f)
    print(f"    {len(data)} entries")
    return data


def dump_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f)


def sample_data(data, n, rng, name=""):
    """Sample n items, cycling through shuffled copies when oversampling."""
    if n <= 0:
        return []
    if not data:
        raise ValueError(f"Cannot sample {n} entries from empty source {name!r}")
    if n <= len(data):
        return rng.sample(data, n)

    result = []
    while len(result) < n:
        shuffled = list(data)
        rng.shuffle(shuffled)
        result.extend(shuffled)
    if name:
        print(f"    {name}: oversampled {len(data)} -> {n}")
    return result[:n]


def shuffled(items, rng):
    result = list(items)
    rng.shuffle(result)
    return result


def split_fragment_list(value):
    """Split the dot-joined connected fragments emitted by Stage 1 builders."""
    return value.split(".") if value else []


def wrapped_matches(text):
    """Return the wrapper regex and matches for new or legacy Stage 1 data."""
    matches = list(SMILES_RE.finditer(text))
    if matches:
        return SMILES_RE, matches
    return QUOTED_SMILES_RE, list(QUOTED_SMILES_RE.finditer(text))


def replace_wrapped_value(match, value):
    """Replace group 1 while retaining the sample's original wrapper style."""
    return match.group(0)[: match.start(1) - match.start(0)] + value + match.group(0)[
        match.end(1) - match.start(0) :
    ]


def randomize_ranking_text(text, rng):
    """Randomize a plain or magnitude ranking while preserving its format."""
    wrapper_re, matches = wrapped_matches(text)
    if not matches:
        raise ValueError(f"Ranking has no SMILES block: {text[:160]!r}")

    # Magnitude rankings contain one wrapped fragment per score. Keep score
    # positions fixed and randomly assign fragments to them, so the resulting
    # labels remain syntactically and numerically coherent.
    if len(matches) > 1 or " > " in text:
        fragments = shuffled([match.group(1) for match in matches], rng)
        iterator = iter(fragments)
        return wrapper_re.sub(
            lambda match: replace_wrapped_value(match, next(iterator)), text
        )

    fragments = split_fragment_list(matches[0].group(1))
    randomized = ".".join(shuffled(fragments, rng))
    return (
        text[: matches[0].start(1)]
        + randomized
        + text[matches[0].end(1) :]
    )


def randomize_demo_rankings(input_text, rng):
    count = 0

    def replace(match):
        nonlocal count
        count += 1
        return match.group(1) + randomize_ranking_text(match.group(2), rng)

    return DEMO_RANKING_RE.sub(replace, input_text), count


def query_fragments(input_text):
    """Return the query candidates, which are the final SMILES block in input."""
    _, matches = wrapped_matches(input_text)
    if not matches:
        raise ValueError(f"Ranking input has no SMILES block: {input_text[:160]!r}")
    fragments = split_fragment_list(matches[-1].group(1))
    if not fragments:
        raise ValueError("Ranking input has an empty fragment list")
    return fragments


def randomize_query_label(sample, rng, randomize_vulnerability=True):
    task = sample.get("task", "").lower()
    is_ranking = "ranking" in task
    is_vulnerability = "vulnerability" in task
    if not is_ranking and not (randomize_vulnerability and is_vulnerability):
        return False

    fragments = query_fragments(sample["input"])
    output = sample["output"]
    output_re, output_matches = wrapped_matches(output)
    if not output_matches:
        raise ValueError(f"Output has no SMILES block for task {task!r}")

    if is_ranking:
        if len(output_matches) > 1 or " > " in output:
            if len(output_matches) != len(fragments):
                raise ValueError(
                    f"Task {task!r} has {len(fragments)} input fragments but "
                    f"{len(output_matches)} ranked outputs"
                )
            randomized = iter(shuffled(fragments, rng))
            sample["output"] = output_re.sub(
                lambda match: replace_wrapped_value(match, next(randomized)),
                output,
            )
        else:
            first = output_matches[0]
            randomized = ".".join(shuffled(fragments, rng))
            sample["output"] = (
                output[: first.start()]
                + replace_wrapped_value(first, randomized)
                + output[first.end() :]
            )
    else:
        # Keep the original low-score value, when present, but attach it to a
        # random candidate. This removes fragment identity supervision without
        # changing the target format or score distribution.
        chosen = rng.choice(fragments)
        first = output_matches[0]
        sample["output"] = (
            output[: first.start(1)] + chosen + output[first.end(1) :]
        )
    return True


def randomize_training_labels(data, rng, randomize_vulnerability=True):
    stats = Counter()
    for sample in data:
        input_text = sample.get("input", "")
        if "Fragment Ranking:" in input_text:
            sample["input"], demo_count = randomize_demo_rankings(input_text, rng)
            stats["demo_rankings"] += demo_count

        if randomize_query_label(sample, rng, randomize_vulnerability):
            task = sample.get("task", "").lower()
            key = "vulnerability_labels" if "vulnerability" in task else "ranking_labels"
            stats[key] += 1
    return stats


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build Stage 1 data with randomized ranking supervision"
    )
    parser.add_argument("--gnn_data", default=data_path("stage1_all_train.json"))
    parser.add_argument("--rdkit_data", default=data_path("stage1_rdkit_train.json"))
    parser.add_argument("--icl_data", default=data_path("stage1_icl_train.json"))
    parser.add_argument(
        "--mol_instruct",
        default=data_path(
            "Molecule-oriented_Instructions",
            "description_guided_molecule_design_smiles.json",
        ),
    )
    parser.add_argument("--gnn_test", default=data_path("stage1_all_test.json"))
    parser.add_argument("--rdkit_test", default=data_path("stage1_rdkit_test.json"))
    parser.add_argument("--icl_test", default=data_path("stage1_icl_test.json"))
    parser.add_argument("--output_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--total_samples", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratio_rdkit_ranking", type=float, default=0.25)
    parser.add_argument("--ratio_gnn_ranking", type=float, default=0.15)
    parser.add_argument("--ratio_gnn_decomp", type=float, default=0.10)
    parser.add_argument("--ratio_icl", type=float, default=0.35)
    parser.add_argument("--ratio_mol_instruct", type=float, default=0.15)
    parser.add_argument(
        "--ranking_only",
        action="store_true",
        help="Randomize ranking tasks but retain true vulnerability labels",
    )
    parser.add_argument(
        "--train_name", default="stage1_random_ranking_train.json"
    )
    parser.add_argument(
        "--test_name", default="stage1_random_ranking_test.json"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.total_samples < 0:
        raise ValueError("--total_samples must be non-negative")

    ratios = {
        "rdkit": args.ratio_rdkit_ranking,
        "gnn_ranking": args.ratio_gnn_ranking,
        "gnn_decomp": args.ratio_gnn_decomp,
        "icl": args.ratio_icl,
        "mol_instruct": args.ratio_mol_instruct,
    }
    if any(value < 0 for value in ratios.values()):
        raise ValueError("Sampling ratios must be non-negative")
    if sum(ratios.values()) > 1.0 + 1e-9:
        raise ValueError(f"Sampling ratios sum to {sum(ratios.values()):.6f}, above 1")

    rng = random.Random(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading training sources...")
    gnn_all = load_json(args.gnn_data)
    rdkit_all = load_json(args.rdkit_data)
    icl_all = load_json(args.icl_data)
    mol_instruct = load_json(args.mol_instruct)

    gnn_ranking = [sample for sample in gnn_all if sample.get("task") == "ranking"]
    gnn_decomp = [
        sample for sample in gnn_all if sample.get("task") == "decomposition"
    ]
    print(f"  GNN ranking: {len(gnn_ranking)}, decomp: {len(gnn_decomp)}")

    for sample in mol_instruct:
        sample.setdefault("task", "molecule_design")

    print("\nRandomizing rank-derived training supervision...")
    random_stats = Counter()
    for source in (gnn_ranking, rdkit_all, icl_all):
        random_stats.update(
            randomize_training_labels(
                source, rng, randomize_vulnerability=not args.ranking_only
            )
        )
    for key, count in sorted(random_stats.items()):
        print(f"  {key}: {count}")

    total = args.total_samples
    counts = {name: int(total * ratio) for name, ratio in ratios.items()}
    counts["gnn_ranking"] += total - sum(counts.values())
    print(f"\nTarget distribution (total={total}):")
    for name, count in counts.items():
        print(f"  {name:20s} {count}")

    print("\nSampling...")
    sampled = []
    sampled.extend(sample_data(rdkit_all, counts["rdkit"], rng, "RDKit"))
    sampled.extend(
        sample_data(gnn_ranking, counts["gnn_ranking"], rng, "GNN ranking")
    )
    sampled.extend(
        sample_data(gnn_decomp, counts["gnn_decomp"], rng, "GNN decomp")
    )
    sampled.extend(sample_data(icl_all, counts["icl"], rng, "ICL"))
    sampled.extend(
        sample_data(mol_instruct, counts["mol_instruct"], rng, "Mol-Instruct")
    )
    rng.shuffle(sampled)

    train_path = os.path.join(args.output_dir, args.train_name)
    dump_json(sampled, train_path)
    print(f"Saved randomized train: {train_path} ({len(sampled)} samples)")

    # Evaluation labels must remain real. Only the ordering of test examples is
    # shuffled, matching the original Stage 1 builder.
    print("\nMerging unchanged test sets...")
    test_all = []
    for path in (args.gnn_test, args.rdkit_test, args.icl_test):
        test_data = load_json(path)
        test_all.extend(test_data)
    rng.shuffle(test_all)
    test_path = os.path.join(args.output_dir, args.test_name)
    dump_json(test_all, test_path)
    print(f"Saved unchanged-label test: {test_path} ({len(test_all)} samples)")

    print("\n=== Final training dataset stats ===")
    task_counts = defaultdict(int)
    for sample in sampled:
        task_counts[sample.get("task", "unknown")] += 1
    denominator = len(sampled) or 1
    for task, count in sorted(task_counts.items(), key=lambda item: -item[1]):
        print(f"  {task:45s} {count:>7d} ({count / denominator * 100:.1f}%)")


if __name__ == "__main__":
    main()
