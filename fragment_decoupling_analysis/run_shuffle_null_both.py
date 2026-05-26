"""Combined shuffle-null + cross-model comparison for Uni-Mol and ChemBERTa."""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon, pearsonr

sys.path.insert(0, str(Path(__file__).parent))

RESULTS = Path('/data/qingczhang/molecule/SME/fragment_decoupling_analysis/results')
DATASETS = ['BACE', 'BBBP', 'ClinTox', 'ESOL', 'FreeSolv', 'Lipophilicity']
K_LIST = [30, 100, 300]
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
    return (1 - np.average(stds, weights=sizes) / orig_std) * 100


def shuffled_vr(fd, rng, n=N_SHUFFLE):
    vals = fd['attri_mean'].values
    envs = fd['env'].values
    orig_std = vals.std()
    if orig_std <= 0:
        return None
    out = []
    for _ in range(n):
        perm = rng.permutation(vals)
        s = pd.Series(perm, index=envs)
        grp = s.groupby(level=0).apply(list)
        grp = grp[grp.apply(len) >= 2]
        if len(grp) < 2:
            continue
        stds = [np.std(v) for v in grp]
        sizes = [len(v) for v in grp]
        out.append((1 - np.average(stds, weights=sizes) / orig_std) * 100)
    return np.mean(out) if out else None


def run_one_model(prefix, model_name):
    rng = np.random.default_rng(SEED)
    rows = []
    for prop in DATASETS:
        attr = pd.read_csv(RESULTS / f'{prefix}_{prop}_attributions_topk.csv')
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
                    'model': model_name, 'property': prop, 'K': K, 'fragment': frag,
                    'n_mol': len(fd),
                    'real_vr': real, 'shuffled_vr_mean': null,
                    'delta': real - (null if null is not None else 0),
                })
        print(f'  [{model_name}/{prop}] done')
    return pd.DataFrame(rows)


def main():
    chem = run_one_model('chemberta', 'ChemBERTa')
    chem.to_csv(RESULTS / 'chemberta_topk_shuffle_null.csv', index=False)
    uni = pd.read_csv(RESULTS / 'unimol_topk_shuffle_null.csv')
    uni['model'] = 'Uni-Mol'

    combined = pd.concat([uni, chem], ignore_index=True)
    combined.to_csv(RESULTS / 'topk_shuffle_null_both.csv', index=False)

    print('\n=== ChemBERTa: real vs shuffled by K ===')
    for K in K_LIST:
        sub = chem[chem.K == K]
        _, p = wilcoxon(sub['real_vr'], sub['shuffled_vr_mean'])
        print(f'K={K:>4d}  n={len(sub):>4d}  '
              f'real={sub["real_vr"].mean():5.2f}%  shuf={sub["shuffled_vr_mean"].mean():5.2f}%  '
              f'delta={sub["delta"].mean():5.2f}%  median delta={sub["delta"].median():5.2f}%  '
              f'real>shuf {(sub["delta"]>0).mean()*100:.1f}%  p={p:.2e}')

    print('\n=== Cross-model Pearson r (Uni-Mol vs ChemBERTa) ===')
    print('Joined on (property, fragment, K).\n')
    merged = uni.merge(chem, on=['property', 'fragment', 'K'], suffixes=('_u', '_c'))
    for K in K_LIST:
        sub = merged[merged.K == K]
        if len(sub) < 5:
            continue
        r_real, p_real = pearsonr(sub['real_vr_u'], sub['real_vr_c'])
        r_delta, p_delta = pearsonr(sub['delta_u'], sub['delta_c'])
        r_shuf, p_shuf = pearsonr(sub['shuffled_vr_mean_u'], sub['shuffled_vr_mean_c'])
        print(f'K={K:>4d}  n={len(sub):>4d}  '
              f'real r={r_real:.3f} (p={p_real:.1e})  '
              f'shuf r={r_shuf:.3f} (p={p_shuf:.1e})  '
              f'delta r={r_delta:.3f} (p={p_delta:.1e})')

    # All K pooled
    print('\nAll K pooled:')
    r_real, p_real = pearsonr(merged['real_vr_u'], merged['real_vr_c'])
    r_delta, p_delta = pearsonr(merged['delta_u'], merged['delta_c'])
    r_shuf, p_shuf = pearsonr(merged['shuffled_vr_mean_u'], merged['shuffled_vr_mean_c'])
    print(f'  n={len(merged)}  real r={r_real:.3f}  shuf r={r_shuf:.3f}  delta r={r_delta:.3f}')


if __name__ == '__main__':
    main()
