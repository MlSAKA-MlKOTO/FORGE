"""Shuffle null baseline for the top-K decoupling sweep.

For each (property, fragment) cell, shuffle attri_mean within that
fragment's rows N_SHUFFLE times, recompute VR, average.
Real VR comes from results/unimol_topk_sweep.csv (already computed).
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_unimol_topk_sweep import K_LIST

RESULTS = Path('/data/qingczhang/molecule/SME/fragment_decoupling_analysis/results')
DATASETS = ['BACE', 'BBBP', 'ClinTox', 'ESOL', 'FreeSolv', 'Lipophilicity']
N_SHUFFLE = 20
SEED = 0


def vr_for_fragment(fd):
    orig_std = fd['attri_mean'].std()
    grp = fd.groupby('env')['attri_mean'].apply(list)
    grp = grp[grp.apply(len) >= 2]
    if len(grp) < 2 or orig_std <= 0:
        return None
    stds = [np.std(v) for v in grp]
    sizes = [len(v) for v in grp]
    w_std = np.average(stds, weights=sizes)
    return (1 - w_std / orig_std) * 100


def shuffled_vr(fd, rng, n=N_SHUFFLE):
    vals = fd['attri_mean'].values
    envs = fd['env'].values
    orig_std = vals.std()
    if orig_std <= 0:
        return None
    out = []
    for _ in range(n):
        permuted = rng.permutation(vals)
        s = pd.Series(permuted, index=envs)
        grp = s.groupby(level=0).apply(list)
        grp = grp[grp.apply(len) >= 2]
        if len(grp) < 2:
            continue
        stds = [np.std(v) for v in grp]
        sizes = [len(v) for v in grp]
        w_std = np.average(stds, weights=sizes)
        out.append((1 - w_std / orig_std) * 100)
    return np.mean(out) if out else None


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for prop in DATASETS:
        attr = pd.read_csv(RESULTS / f'unimol_{prop}_attributions_topk.csv')
        attr = attr[attr['env'].notna() & (attr['sub_connect_num'] <= 2)].copy()
        for K in K_LIST:
            top_frags = attr['sub_smi'].value_counts().head(K).index
            for frag in top_frags:
                fd = attr[attr['sub_smi'] == frag]
                if len(fd) < 5:
                    continue
                real = vr_for_fragment(fd)
                if real is None:
                    continue
                null = shuffled_vr(fd, rng)
                rows.append({
                    'property': prop, 'K': K, 'fragment': frag,
                    'n_mol': len(fd),
                    'real_vr': real, 'shuffled_vr_mean': null,
                    'delta': real - (null if null is not None else 0),
                })
            print(f'  [{prop}] K={K}: done')
    df = pd.DataFrame(rows)
    out = RESULTS / 'unimol_topk_shuffle_null.csv'
    df.to_csv(out, index=False)
    print(f'\nSaved {out} ({len(df)} rows)')

    print('\n=== real vs shuffled VR by K ===')
    for K in K_LIST:
        sub = df[df['K'] == K]
        print(f'K={K:>4d}: n={len(sub):>4d}  '
              f'real mean={sub["real_vr"].mean():>6.2f}%  '
              f'shuffled mean={sub["shuffled_vr_mean"].mean():>6.2f}%  '
              f'delta mean={sub["delta"].mean():>6.2f}%')

    print('\n=== per (property, K): real - shuffled ===')
    for prop in DATASETS:
        for K in K_LIST:
            sub = df[(df['property'] == prop) & (df['K'] == K)]
            if not len(sub):
                continue
            print(f'  {prop:<14s} K={K:>4d}: real={sub["real_vr"].mean():>6.2f}%  '
                  f'shuf={sub["shuffled_vr_mean"].mean():>6.2f}%  '
                  f'delta={sub["delta"].mean():>6.2f}%')


if __name__ == '__main__':
    main()
