"""Aggregate saved FORGE CSV runs and the five Prompt-MolOpt result columns.

Run from the repository root with ``python -m eval_molopt.summarize --help``.
Rates use all test rows per task as the denominator, including failed outputs.
"""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .metrics import CONSTRAINTS, TASKS, clean_smiles, compute_similarity, load_test_set, success_mask

ROOT = Path(__file__).resolve().parents[1]


def summarize_forge(path, test_set, label=None):
    frame = pd.read_csv(path)
    counts = test_set['property'].value_counts()
    records = []
    if frame.duplicated(['sim_constraint', 'idx']).any():
        raise ValueError(f'Duplicate constraint/sample rows in {path}')
    for constraint in CONSTRAINTS:
        subset = frame[frame.sim_constraint == constraint]
        # Older runs omitted parsing failures. The test set supplies the denominator.
        if subset.empty:
            raise ValueError(f'Missing constraint {constraint} in {path}')
        indices = pd.to_numeric(subset['idx'], errors='raise')
        if not ((indices == indices.astype(int)) & (indices >= 0) & (indices < len(test_set))).all():
            raise ValueError(f'Invalid test indices in {path}')
        expected = test_set.iloc[indices.astype(int)]['property'].to_numpy()
        if not np.array_equal(expected, subset['property'].to_numpy()):
            raise ValueError(f'Task/index mismatch with test set in {path}')
        sources = test_set.iloc[indices.astype(int)]['instruction'].str.extract(
            r'<start_smiles>(.*?)<end_smiles>', expand=False)
        known = subset['input_smi'].notna().to_numpy()
        expected_sources = [clean_smiles(smi) for smi in sources.to_numpy()[known]]
        saved_sources = [clean_smiles(smi) for smi in subset['input_smi'].to_numpy()[known]]
        if expected_sources != saved_sources:
            raise ValueError(f'Source/index mismatch with test set in {path}')
        for task in TASKS:
            rows = subset[subset['property'] == task]
            selected = rows['status'].eq('candidate_selected')
            if rows.loc[selected, ['input_pred', 'output_pred']].isna().any().any():
                raise ValueError(f'Missing oracle predictions for selected candidates in {path}')
            ok = success_mask(task, rows.input_pred, rows.output_pred)
            # FORGE selected the last candidate with similarity strictly above delta.
            ok &= rows.similarity.to_numpy() > constraint
            ok &= selected.to_numpy()
            total = int(counts.get(task, 0))
            if not total:
                raise ValueError(f'Test set has no {task} rows')
            records.append(dict(model=label or Path(path).stem, run=Path(path).stem, unit='seed',
                                sim_constraint=constraint, property=task, n_total=total,
                                n_success=int(ok.sum()), success_rate=float(ok.sum() / total)))
    return records


def summarize_baseline(path):
    frame = pd.read_csv(path)
    records = []
    for task in TASKS:
        rows = frame[frame['task name'] == task]
        if rows.empty:
            raise ValueError(f'Baseline has no single-task {task} rows')
        for run in range(1, 6):
            smiles = rows[f'opt smi {run}']
            sims = np.array([compute_similarity(a, b) for a, b in zip(rows['src smi'], smiles)])
            ok = success_mask(task, rows[f'src pred {task}'], rows[f'opt smi {run} pred {task}'])
            ok &= smiles.ne('CC').to_numpy() & smiles.notna().to_numpy()
            for constraint in CONSTRAINTS:
                # Retain the baseline notebook's inclusive threshold and CC sentinel.
                successes = int((ok & (sims >= constraint)).sum())
                records.append(dict(model='Prompt-MolOpt', run=str(run), unit='candidate_rank',
                                    sim_constraint=constraint, property=task,
                                    n_total=len(rows), n_success=successes,
                                    success_rate=successes / len(rows)))
    return records


def aggregate(records, ddof=1):
    frame = pd.DataFrame(records)
    summary = frame.groupby(['model', 'unit', 'sim_constraint', 'property'], sort=False).success_rate.agg(
        n_values='count', mean='mean', std=lambda x: x.std(ddof=ddof)).reset_index()
    return frame, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, nargs='+', default=[])
    parser.add_argument('--test-set', type=Path, default=ROOT / 'sme_data/single_opt_test_originpromptmolopt.json')
    parser.add_argument('--baseline', type=Path, help='Prompt_MolOpt_ADMET_result_all_pred.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'molopt_results/summary')
    parser.add_argument('--ddof', type=int, choices=(0, 1), default=1,
                        help='Standard deviation: 1=sample (default), 0=population')
    args = parser.parse_args()
    if not args.results and not args.baseline:
        parser.error('Supply --results and/or --baseline')
    records = []
    if args.results:
        test_set = load_test_set(args.test_set)
        paths = [p.resolve() for p in args.results]
        if len(paths) != len(set(paths)):
            parser.error('Repeated result paths would double-count runs')
        for path in paths:
            # Existing runner appends seeds 0..4 immediately before .csv.
            match = re.fullmatch(r'(.+)([0-4])', path.stem)
            if not match:
                parser.error(f'Expected MODEL<seed 0..4>.csv: {path}')
            records.extend(summarize_forge(path, test_set, match[1]))
    if args.baseline:
        records.extend(summarize_baseline(args.baseline))
    runs, summary = aggregate(records, args.ddof)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output_dir / 'per_run.csv', index=False)
    summary.to_csv(args.output_dir / 'mean_std.csv', index=False)
    shown = summary.copy()
    shown['success_rate (%)'] = [f'{100*m:.2f} ± {100*s:.2f}' for m, s in zip(shown['mean'], shown['std'])]
    print(shown[['model', 'sim_constraint', 'property', 'unit', 'n_values', 'success_rate (%)']].to_string(index=False))
    print(f'\nstd ddof={args.ddof}; one value gives undefined sample std (NaN). Saved to {args.output_dir}')


if __name__ == '__main__':
    main()
