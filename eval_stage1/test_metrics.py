"""
Quick sanity check: test the metrics pipeline on a few synthetic examples,
then optionally on real test data (gold vs gold = perfect score).

Usage:
    python test_metrics.py                # synthetic tests only
    python test_metrics.py --test_data ../sme_data/stage1_final_test.json  # + real data check
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_metrics import (
    parse_fragment_list, kendall_tau, spearman_rho, ndcg,
    top_k_accuracy, vulnerability_exact_match,
    decomposition_fragment_f1, smiles_validity,
    compute_metrics, aggregate_metrics,
    RANKING_TASKS, VULNERABILITY_TASKS,
)


def test_parse_fragment_list():
    # Standard dot-separated
    frags = parse_fragment_list('"[1*]C.[2*]N.[3*]O"')
    assert frags == ['[1*]C', '[2*]N', '[3*]O'], f"Got {frags}"

    # Score-annotated format
    frags = parse_fragment_list('"[1*]C" (score: 0.47) > "[2*]N" (score: 0.12)')
    assert frags == ['[1*]C', '[2*]N'], f"Got {frags}"

    # Complex SMILES with nested brackets
    frags = parse_fragment_list('[1*]c1ccc([2*])cc1.[2*]OCCN(C)C.[1*]CC')
    assert len(frags) == 3, f"Got {len(frags)}: {frags}"

    print("  parse_fragment_list: OK")


def test_ranking_metrics():
    gold = ['A', 'B', 'C', 'D']

    # Perfect match
    assert kendall_tau(gold, gold) == 1.0
    assert spearman_rho(gold, gold) == 1.0
    assert ndcg(gold, gold) == 1.0
    assert top_k_accuracy(gold, gold, k=1) == 1.0

    # Reversed
    rev = list(reversed(gold))
    assert kendall_tau(rev, gold) == -1.0
    assert top_k_accuracy(rev, gold, k=1) == 0.0

    # Partial overlap
    pred = ['B', 'A', 'C', 'D']
    tau = kendall_tau(pred, gold)
    assert 0 < tau < 1, f"Expected partial correlation, got {tau}"

    print("  ranking_metrics: OK")


def test_vulnerability():
    assert vulnerability_exact_match('[1*]CC', '"[1*]CC"') == 1.0
    assert vulnerability_exact_match('[1*]CC', '[1*]N') == 0.0
    print("  vulnerability_exact_match: OK")


def test_decomposition():
    gold = 'Fragment: "[1*]C#N.[2*]CO"\nAtom Indices: (0, 1).(2, 3)'
    pred_perfect = gold
    m = decomposition_fragment_f1(pred_perfect, gold)
    assert m['f1'] == 1.0, f"Got {m}"

    pred_partial = 'Fragment: "[1*]C#N.[3*]O"\nAtom Indices: (0, 1).(5,)'
    m = decomposition_fragment_f1(pred_partial, gold)
    assert 0 < m['f1'] < 1.0, f"Got {m}"

    print("  decomposition_fragment_f1: OK")


def test_smiles_validity():
    assert smiles_validity('"CCO"') == 1.0
    assert smiles_validity('"c1ccccc1"') == 1.0
    assert smiles_validity('"not_a_smiles_xyz"') == 0.0
    print("  smiles_validity: OK")


def test_compute_metrics():
    # Ranking task
    m = compute_metrics(
        '"[1*]C.[2*]N.[3*]O"',
        '"[1*]C.[2*]N.[3*]O"',
        'ranking'
    )
    assert m['kendall_tau'] == 1.0
    assert m['exact_match'] == 1.0

    # Vulnerability task
    m = compute_metrics('[1*]CC', '"[1*]CC"', 'vulnerability')
    assert m['exact_match'] == 1.0

    print("  compute_metrics dispatch: OK")


def test_on_real_data(test_path, max_per_task=50):
    """Gold vs gold should give perfect scores."""
    with open(test_path) as f:
        data = json.load(f)

    by_task = defaultdict(list)
    for d in data:
        by_task[d['task']].append(d)

    print(f"\n  Testing gold-vs-gold on {test_path}")
    import random
    random.seed(42)
    for task in sorted(by_task):
        samples = by_task[task]
        if len(samples) > max_per_task:
            samples = random.sample(samples, max_per_task)

        metrics_list = []
        for d in samples:
            m = compute_metrics(d['output'], d['output'], task)
            metrics_list.append(m)

        agg = aggregate_metrics(metrics_list)
        status = "OK"
        # Check expected perfect scores
        if task in RANKING_TASKS:
            if agg.get('exact_match', 0) < 0.99:
                status = f"WARN exact_match={agg['exact_match']:.4f}"
        elif task in VULNERABILITY_TASKS:
            if agg.get('exact_match', 0) < 0.99:
                status = f"WARN exact_match={agg['exact_match']:.4f}"
        elif task == 'decomposition':
            if agg.get('f1', 0) < 0.99:
                status = f"WARN f1={agg['f1']:.4f}"

        metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in sorted(agg.items()))
        print(f"    {task:<40s} [{status}] {metrics_str}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_data', default=None, help='Path to test JSON for gold-vs-gold check')
    args = parser.parse_args()

    print("Running synthetic tests...")
    test_parse_fragment_list()
    test_ranking_metrics()
    test_vulnerability()
    test_decomposition()
    test_smiles_validity()
    test_compute_metrics()
    print("\nAll synthetic tests passed!")

    if args.test_data:
        test_on_real_data(args.test_data)


if __name__ == '__main__':
    main()
