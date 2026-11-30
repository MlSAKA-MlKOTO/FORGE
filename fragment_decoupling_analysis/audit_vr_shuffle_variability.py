"""Recover all 20 canonical permutation draws without rerunning predictors.

Run with the sme Python environment, from any working directory. Outputs are
new audit files; published result CSVs are never overwritten. Standard deviations
across permutations describe Monte Carlo variability on the fixed molecule pool,
not uncertainty across independently sampled molecule collections.
"""
from pathlib import Path
import os

import numpy as np
import pandas as pd
from rdkit import RDLogger

BASE = Path(__file__).resolve().parent
os.chdir(BASE)  # imported legacy modules use relative paths
from run_topk_findenv import (DATASETS, K_LIST, MAX_MOL, NUM_FILES, RADIUS,
                             N_SHUFFLE, SEED, compute_envs_for_radius,
                             load_preprocessed, collect_smiles_and_records,
                             vr_for_vals)


def measure(vals, envs, rng):
    """Same statistic and RNG calls as the canonical script; retain each draw."""
    codes, _ = pd.factorize(envs, sort=True)
    counts = np.bincount(codes)
    groups = [np.flatnonzero(codes == e) for e in np.flatnonzero(counts >= 2)]
    if len(vals) < 5 or len(groups) < 2 or vals.std(ddof=0) <= 0:
        return None
    sizes = np.array([len(idx) for idx in groups])
    denominator = vals.std(ddof=0)

    def statistic(v):
        return 100 * (1 - np.average(
            [v[idx].std(ddof=0) for idx in groups], weights=sizes) / denominator)

    real = statistic(vals)
    np.testing.assert_allclose(real, vr_for_vals(vals, envs), atol=1e-10, rtol=0)
    null = np.array([statistic(rng.permutation(vals)) for _ in range(N_SHUFFLE)])
    return real, null, {
        'n_occurrences': len(vals), 'n_env_total': len(counts),
        'n_env_retained': len(groups), 'n_singletons': int((counts == 1).sum()),
        'n_retained_occurrences': int(sizes.sum()),
        'n_size2_groups': int((sizes == 2).sum()),
        'n_size3_groups': int((sizes == 3).sum()),
    }


def main():
    RDLogger.DisableLog('rdApp.warning')
    RDLogger.DisableLog('rdApp.error')
    processed = load_preprocessed(num_files=NUM_FILES)
    _, records = collect_smiles_and_records(processed, max_mol=MAX_MOL)
    envs = compute_envs_for_radius(records, RADIUS)
    reference = pd.read_csv(BASE / 'results/topk_shuffle_null_both_findenv.csv')
    ref = reference.set_index(['model', 'property', 'K', 'fragment'])
    cells, draws = [], []
    for model, prefix in [('Uni-Mol', 'unimol'), ('ChemBERTa', 'chemberta')]:
        rng = np.random.default_rng(SEED)
        for prop in DATASETS:
            attr = pd.read_csv(BASE / f'results/{prefix}_{prop}_attributions_topk.csv')
            assert len(attr) == len(records)
            assert attr['smiles'].tolist() == [r['full_smi'] for r in records]
            assert attr['sub_smi'].tolist() == [r['sub_smi'] for r in records]
            attr['env'] = envs
            attr = attr[attr.env.notna() & (attr.sub_connect_num <= 2)]
            by_fragment = dict(tuple(attr.groupby('sub_smi', sort=False)))
            for k in K_LIST:
                for frag in attr.sub_smi.value_counts().head(k).index:
                    fd = by_fragment[frag]
                    result = measure(fd.attri_mean.to_numpy(), fd.env.to_numpy(), rng)
                    if result is None:
                        continue
                    real, null, sizes = result
                    key = dict(model=model, property=prop, K=k, fragment=frag)
                    old = ref.loc[(model, prop, k, frag)]
                    np.testing.assert_allclose(
                        [real, null.mean()], [old.real_vr, old.shuffled_vr_mean],
                        atol=1e-9, rtol=0)
                    cells.append({**key, **sizes, 'real_vr': real,
                                  'shuffled_vr_mean': null.mean(),
                                  'shuffle_sd': null.std(ddof=1),
                                  'delta': real - null.mean()})
                    draws.extend({**key, 'shuffle': b + 1, 'shuffled_vr': v,
                                  'delta': real - v} for b, v in enumerate(null))
            print(f'Validated {model}/{prop}', flush=True)
    cells, draws = pd.DataFrame(cells), pd.DataFrame(draws)
    assert len(cells) == len(reference)
    # Each b is a product-null replicate: one independent permutation per cell.
    # Cells receive equal weight, matching the published headline aggregation.
    aggregate = draws.groupby(['model', 'K', 'shuffle'], as_index=False).agg(
        shuffled_vr=('shuffled_vr', 'mean'), delta=('delta', 'mean'))
    summary = aggregate.groupby(['model', 'K']).agg(
        delta_mean=('delta', 'mean'), delta_shuffle_sd=('delta', 'std'),
        delta_min=('delta', 'min'), delta_max=('delta', 'max'),
        shuffled_vr_mean=('shuffled_vr', 'mean')).reset_index()
    summary['delta_mcse'] = summary.delta_shuffle_sd / np.sqrt(N_SHUFFLE)
    summary = summary.merge(cells.groupby(['model', 'K'], as_index=False).agg(
        n_cells=('delta', 'size'), real_vr=('real_vr', 'mean'),
        median_cell_shuffle_sd=('shuffle_sd', 'median')))
    # Singleton fraction is occurrence-weighted within each model/K set of cells.
    fractions = cells.groupby(['model', 'K']).apply(
        lambda d: d.n_singletons.sum() / d.n_occurrences.sum(),
        include_groups=False).rename('singleton_occurrence_fraction').reset_index()
    summary = summary.merge(fractions)
    out = BASE / 'results/reviewer_vr_audit'
    out.mkdir(exist_ok=True)
    cells.to_csv(out / 'cells.csv', index=False)
    draws.to_csv(out / 'shuffle_draws.csv', index=False)
    aggregate.to_csv(out / 'aggregate_draws.csv', index=False)
    summary.to_csv(out / 'summary.csv', index=False)
    print(summary.to_string(index=False))
    print(f'All {len(cells)} canonical cells reproduced (atol=1e-9). Results: {out}')


if __name__ == '__main__':
    main()
