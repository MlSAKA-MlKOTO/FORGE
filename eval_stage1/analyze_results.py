"""
Analyze saved evaluation results: generate summary tables, per-task breakdowns,
comparison across models, and optional plots.

Usage:
    # Analyze a single result
    python analyze_results.py results/checkpoint-28000_20260406_preds.json

    # Compare multiple models
    python analyze_results.py results/*_metrics.json --compare

    # Show error examples
    python analyze_results.py results/xxx_preds.json --show_errors 10

    # Export to CSV
    python analyze_results.py results/*_metrics.json --compare --csv results/comparison.csv
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_metrics import (
    RANKING_TASKS, VULNERABILITY_TASKS,
    compute_metrics, aggregate_metrics, parse_fragment_list,
)


def load_predictions(path):
    """Load a predictions JSON file."""
    with open(path) as f:
        return json.load(f)


def load_metrics(path):
    """Load a metrics JSON file."""
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Single-model analysis
# ---------------------------------------------------------------------------

def analyze_single(pred_path, show_errors=0):
    """Detailed analysis of a single prediction file."""
    records = load_predictions(pred_path)
    print(f"Loaded {len(records)} predictions from {pred_path}\n")

    by_task = defaultdict(list)
    for r in records:
        by_task[r['task']].append(r)

    for task in sorted(by_task):
        samples = by_task[task]
        metrics_list = [r['metrics'] for r in samples]
        agg = aggregate_metrics(metrics_list)

        print(f"=== {task} ({len(samples)} samples) ===")
        for k, v in sorted(agg.items()):
            print(f"  {k:20s} {v:.4f}")

        # Error analysis
        if show_errors > 0:
            errors = []
            for r in samples:
                m = r['metrics']
                # Identify errors based on task type
                if task in RANKING_TASKS:
                    if m.get('exact_match', 1) == 0:
                        errors.append((m.get('kendall_tau', 0), r))
                elif task in VULNERABILITY_TASKS:
                    if m.get('exact_match', 1) == 0:
                        errors.append((0, r))
                elif task == 'decomposition':
                    if m.get('f1', 1) < 1.0:
                        errors.append((m.get('f1', 0), r))

            # Show worst errors
            errors.sort(key=lambda x: x[0])
            n_show = min(show_errors, len(errors))
            if n_show > 0:
                print(f"\n  Worst {n_show} errors:")
                for score, r in errors[:n_show]:
                    print(f"    Gold: {r['gold'][:120]}")
                    print(f"    Pred: {r['prediction'][:120]}")
                    print(f"    Metrics: {r['metrics']}")
                    print()
        print()


# ---------------------------------------------------------------------------
# Per-property analysis (ranking tasks)
# ---------------------------------------------------------------------------

def analyze_by_property(pred_path):
    """Break down ranking metrics by property (extracted from instruction)."""
    records = load_predictions(pred_path)

    # Only ranking tasks
    ranking_records = [r for r in records if r['task'] in RANKING_TASKS]
    if not ranking_records:
        print("No ranking tasks found.")
        return

    by_prop = defaultdict(list)
    for r in ranking_records:
        # Extract property name from instruction
        prop = _extract_property(r['instruction'])
        by_prop[prop].append(r['metrics'])

    print(f"{'Property':<25s} {'N':>5s} {'Tau':>7s} {'NDCG':>7s} {'Top1':>7s} {'EM':>7s}")
    print("-" * 65)
    for prop in sorted(by_prop):
        agg = aggregate_metrics(by_prop[prop])
        n = len(by_prop[prop])
        print(f"{prop:<25s} {n:>5d} {agg.get('kendall_tau',0):>7.4f} "
              f"{agg.get('ndcg',0):>7.4f} {agg.get('top1_acc',0):>7.4f} "
              f"{agg.get('exact_match',0):>7.4f}")


def _extract_property(instruction: str) -> str:
    """Extract property name from instruction text."""
    # Pattern: 'XXX' in instruction
    import re
    m = re.search(r"'([^']+)'", instruction)
    if m:
        return m.group(1)
    return "unknown"


# ---------------------------------------------------------------------------
# Fragment count analysis
# ---------------------------------------------------------------------------

def analyze_by_fragment_count(pred_path):
    """Break down ranking metrics by number of fragments."""
    records = load_predictions(pred_path)
    ranking_records = [r for r in records if r['task'] in RANKING_TASKS]

    by_count = defaultdict(list)
    for r in ranking_records:
        n = r['metrics'].get('n_gold_frags', 0)
        by_count[n].append(r['metrics'])

    print(f"{'#Frags':<8s} {'N':>5s} {'Tau':>7s} {'NDCG':>7s} {'Top1':>7s} {'EM':>7s}")
    print("-" * 45)
    for n_frags in sorted(by_count):
        agg = aggregate_metrics(by_count[n_frags])
        n = len(by_count[n_frags])
        print(f"{n_frags:<8d} {n:>5d} {agg.get('kendall_tau',0):>7.4f} "
              f"{agg.get('ndcg',0):>7.4f} {agg.get('top1_acc',0):>7.4f} "
              f"{agg.get('exact_match',0):>7.4f}")


# ---------------------------------------------------------------------------
# Multi-model comparison
# ---------------------------------------------------------------------------

def compare_models(metric_paths, csv_path=None):
    """Compare multiple models side by side."""
    models = {}
    for p in metric_paths:
        name = Path(p).stem.replace('_metrics', '')
        models[name] = load_metrics(p)

    # Collect all tasks
    all_tasks = sorted(set(t for m in models.values() for t in m))

    # Header
    model_names = list(models.keys())
    short_names = [n[:25] for n in model_names]

    # Ranking comparison
    ranking_tasks = [t for t in all_tasks if t in RANKING_TASKS]
    if ranking_tasks:
        print("\n=== Ranking: Kendall's Tau ===")
        header = f"{'Task':<35s}" + "".join(f" {n:>25s}" for n in short_names)
        print(header)
        print("-" * len(header))
        for task in ranking_tasks:
            row = f"{task:<35s}"
            for name in model_names:
                v = models[name].get(task, {}).get('kendall_tau', float('nan'))
                row += f" {v:>25.4f}"
            print(row)

    # Vulnerability comparison
    vuln_tasks = [t for t in all_tasks if t in VULNERABILITY_TASKS]
    if vuln_tasks:
        print("\n=== Vulnerability: Exact Match ===")
        header = f"{'Task':<40s}" + "".join(f" {n:>25s}" for n in short_names)
        print(header)
        print("-" * len(header))
        for task in vuln_tasks:
            row = f"{task:<40s}"
            for name in model_names:
                v = models[name].get(task, {}).get('exact_match', float('nan'))
                row += f" {v:>25.4f}"
            print(row)

    # CSV export
    if csv_path:
        rows = []
        for task in all_tasks:
            for name in model_names:
                m = models[name].get(task, {})
                for metric_name, val in m.items():
                    rows.append({
                        'model': name,
                        'task': task,
                        'metric': metric_name,
                        'value': val,
                    })
        import csv
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['model', 'task', 'metric', 'value'])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nCSV exported to {csv_path}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(metric_paths, output_dir=None):
    """Generate comparison plots."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not available, skipping plots.")
        return

    models = {}
    for p in metric_paths:
        name = Path(p).stem.replace('_metrics', '')
        models[name] = load_metrics(p)

    if output_dir is None:
        output_dir = Path(metric_paths[0]).parent
    output_dir = Path(output_dir)

    # 1. Ranking radar chart per model
    ranking_metrics = ['kendall_tau', 'spearman_rho', 'ndcg', 'top1_acc', 'exact_match']
    for model_name, task_metrics in models.items():
        ranking_tasks = [t for t in task_metrics if t in RANKING_TASKS]
        if not ranking_tasks:
            continue

        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(ranking_tasks))
        width = 0.15
        for i, metric in enumerate(ranking_metrics):
            vals = [task_metrics[t].get(metric, 0) for t in ranking_tasks]
            ax.bar(x + i * width, vals, width, label=metric)
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(ranking_tasks, rotation=30, ha='right', fontsize=8)
        ax.set_ylabel('Score')
        ax.set_title(f'Ranking Metrics - {model_name}')
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1.05)
        plt.tight_layout()
        fig.savefig(output_dir / f'{model_name}_ranking.png', dpi=150)
        plt.close()
        print(f"Saved {output_dir / f'{model_name}_ranking.png'}")

    # 2. Multi-model comparison on key metrics
    if len(models) > 1:
        key_metrics = {
            'ranking (Tau)': ('ranking', 'kendall_tau'),
            'vuln (EM)': ('vulnerability', 'exact_match'),
            'decomp (F1)': ('decomposition', 'f1'),
        }
        fig, ax = plt.subplots(figsize=(8, 5))
        model_names = list(models.keys())
        x = np.arange(len(key_metrics))
        width = 0.8 / len(model_names)
        for i, name in enumerate(model_names):
            vals = []
            for _, (task, metric) in key_metrics.items():
                vals.append(models[name].get(task, {}).get(metric, 0))
            ax.bar(x + i * width, vals, width, label=name[:20])
        ax.set_xticks(x + width * (len(model_names) - 1) / 2)
        ax.set_xticklabels(list(key_metrics.keys()))
        ax.set_ylabel('Score')
        ax.set_title('Model Comparison')
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1.05)
        plt.tight_layout()
        fig.savefig(output_dir / 'model_comparison.png', dpi=150)
        plt.close()
        print(f"Saved {output_dir / 'model_comparison.png'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Analyze Stage 1 evaluation results')
    parser.add_argument('files', nargs='+', help='Prediction or metrics JSON files')
    parser.add_argument('--compare', action='store_true', help='Compare multiple models (input should be *_metrics.json)')
    parser.add_argument('--show_errors', type=int, default=0, help='Show N worst errors per task')
    parser.add_argument('--by_property', action='store_true', help='Break down ranking by property')
    parser.add_argument('--by_frag_count', action='store_true', help='Break down ranking by fragment count')
    parser.add_argument('--csv', default=None, help='Export comparison to CSV')
    parser.add_argument('--plot', action='store_true', help='Generate plots')
    args = parser.parse_args()

    if args.compare:
        compare_models(args.files, csv_path=args.csv)
        if args.plot:
            plot_results(args.files)
    elif len(args.files) == 1 and args.files[0].endswith('_preds.json'):
        analyze_single(args.files[0], show_errors=args.show_errors)
        if args.by_property:
            print("\n" + "=" * 65)
            print("BREAKDOWN BY PROPERTY")
            analyze_by_property(args.files[0])
        if args.by_frag_count:
            print("\n" + "=" * 45)
            print("BREAKDOWN BY FRAGMENT COUNT")
            analyze_by_fragment_count(args.files[0])
        if args.plot:
            # Recompute metrics to get metrics file, then plot
            from eval_metrics import compute_metrics as _cm
            print("(Plotting requires _metrics.json files; use --compare mode)")
    else:
        # Treat as metrics files for comparison
        compare_models(args.files, csv_path=args.csv)
        if args.plot:
            plot_results(args.files)


if __name__ == '__main__':
    main()
