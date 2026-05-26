"""Shared-permutation shuffle null: same permutation indices for Uni-Mol and ChemBERTa.

This directly tests whether independent shuffles artificially deflate r(Δ_u, Δ_c).
For each (property, fragment) cell, we generate N_SHUFFLE permutations once and
apply them to both models' attri_mean values.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).parent))

RESULTS = Path('./results')
DATASETS = ['BACE', 'BBBP', 'ClinTox', 'ESOL', 'FreeSolv', 'Lipophilicity']
K_LIST = [30, 100, 300]
N_SHUFFLE = 20
SEED = 0


def vr_for_vals(vals, envs):
    orig_std = vals.std()
    if orig_std <= 0:
        return None
    s = pd.Series(vals, index=envs)
    grp = s.groupby(level=0).apply(list)
    grp = grp[grp.apply(len) >= 2]
    if len(grp) < 2:
        return None
    stds = [np.std(v) for v in grp]
    sizes = [len(v) for v in grp]
    return (1 - np.average(stds, weights=sizes) / orig_std) * 100


def shared_shuffled_vr(vals_u, vals_c, envs, rng, n=N_SHUFFLE):
    orig_std_u = vals_u.std()
    orig_std_c = vals_c.std()
    if orig_std_u <= 0 or orig_std_c <= 0:
        return None, None
    out_u, out_c = [], []
    for _ in range(n):
        perm = rng.permutation(len(vals_u))
        pu, pc = vals_u[perm], vals_c[perm]
        vu = vr_for_vals(pu, envs)
        vc = vr_for_vals(pc, envs)
        if vu is not None:
            out_u.append(vu)
        if vc is not None:
            out_c.append(vc)
    return (np.mean(out_u) if out_u else None,
            np.mean(out_c) if out_c else None)


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for prop in DATASETS:
        attr_u = pd.read_csv(RESULTS / f'unimol_{prop}_attributions_topk.csv')
        attr_c = pd.read_csv(RESULTS / f'chemberta_{prop}_attributions_topk.csv')
        attr_u = attr_u[attr_u['env'].notna() & (attr_u['sub_connect_num'] <= 2)].copy()
        attr_c = attr_c[attr_c['env'].notna() & (attr_c['sub_connect_num'] <= 2)].copy()

        for K in K_LIST:
            top_frags = attr_u['sub_smi'].value_counts().head(K).index
            for frag in top_frags:
                fd_u = attr_u[attr_u['sub_smi'] == frag].sort_values('smiles').reset_index(drop=True)
                fd_c = attr_c[attr_c['sub_smi'] == frag].sort_values('smiles').reset_index(drop=True)
                # align on common smiles
                common = set(fd_u['smiles']) & set(fd_c['smiles'])
                if len(common) < 5:
                    continue
                fd_u = fd_u[fd_u['smiles'].isin(common)].sort_values('smiles').reset_index(drop=True)
                fd_c = fd_c[fd_c['smiles'].isin(common)].sort_values('smiles').reset_index(drop=True)
                envs = fd_u['env'].values
                vals_u = fd_u['attri_mean'].values
                vals_c = fd_c['attri_mean'].values

                real_u = vr_for_vals(vals_u, envs)
                real_c = vr_for_vals(vals_c, envs)
                if real_u is None or real_c is None:
                    continue
                shuf_u, shuf_c = shared_shuffled_vr(vals_u, vals_c, envs, rng)
                if shuf_u is None or shuf_c is None:
                    continue
                rows.append({
                    'property': prop, 'K': K, 'fragment': frag, 'n_mol': len(fd_u),
                    'real_vr_u': real_u, 'real_vr_c': real_c,
                    'shuf_vr_u': shuf_u, 'shuf_vr_c': shuf_c,
                    'delta_u': real_u - shuf_u, 'delta_c': real_c - shuf_c,
                })
        print(f'  [{prop}] done')

    df = pd.DataFrame(rows)
    out = RESULTS / 'shared_shuffle_both.csv'
    df.to_csv(out, index=False)
    print(f'\nSaved {out} ({len(df)} rows)')

    print('\n=== Cross-model r with SHARED shuffle ===')
    for K in K_LIST:
        sub = df[df.K == K]
        if len(sub) < 5:
            continue
        r_real, _ = pearsonr(sub.real_vr_u, sub.real_vr_c)
        r_shuf, _ = pearsonr(sub.shuf_vr_u, sub.shuf_vr_c)
        r_delta, p_delta = pearsonr(sub.delta_u, sub.delta_c)
        print(f'K={K:>4d}  n={len(sub):>4d}  '
              f'real r={r_real:.3f}  shuf r={r_shuf:.3f}  delta r={r_delta:.3f} (p={p_delta:.1e})')

    print('\nAll K pooled:')
    r_real, _ = pearsonr(df.real_vr_u, df.real_vr_c)
    r_shuf, _ = pearsonr(df.shuf_vr_u, df.shuf_vr_c)
    r_delta, p_delta = pearsonr(df.delta_u, df.delta_c)
    print(f'  n={len(df)}  real r={r_real:.3f}  shuf r={r_shuf:.3f}  delta r={r_delta:.3f} (p={p_delta:.1e})')

    # Compare with independent-shuffle results
    print('\n=== 对比：独立shuffle vs 共享shuffle 的 r(Δ) ===')
    indep = pd.read_csv(RESULTS / 'topk_shuffle_null_both.csv')
    merged = indep[indep.model == 'Uni-Mol'].merge(
        indep[indep.model == 'ChemBERTa'],
        on=['property', 'fragment', 'K'], suffixes=('_u', '_c')
    )
    for K in K_LIST:
        sub_i = merged[merged.K == K]
        sub_s = df[df.K == K]
        if len(sub_i) < 5 or len(sub_s) < 5:
            continue
        r_indep, _ = pearsonr(sub_i.delta_u, sub_i.delta_c)
        r_shared, _ = pearsonr(sub_s.delta_u, sub_s.delta_c)
        print(f'K={K:>4d}  独立shuffle r(Δ)={r_indep:.3f}  共享shuffle r(Δ)={r_shared:.3f}  '
              f'差值={r_shared - r_indep:+.3f}')


if __name__ == '__main__':
    main()
