"""Rerun top-K sweep + shuffle null with find_env (compare_ecfp_radius) at r=2.

This replaces run_shuffle_null_both.py output with numbers using the same
env-extraction algorithm as run_radius_sweep.py, so tab_vr_topk and
tab_vr_radius are byte-consistent at r=2.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem
from scipy.stats import wilcoxon, pearsonr

sys.path.insert(0, str(Path(__file__).parent))
from run_unimol_experiment import load_preprocessed, collect_smiles_and_records
from compare_ecfp_radius import find_env

RESULTS = Path('./results')
DATASETS = ['BACE', 'BBBP', 'ClinTox', 'ESOL', 'FreeSolv', 'Lipophilicity']
K_LIST = [30, 100, 300]
N_SHUFFLE = 20
MAX_MOL = 10000
NUM_FILES = 10
SEED = 0
RADIUS = 2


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


def shuffled_vr(vals, envs, rng, n=N_SHUFFLE):
    orig_std = vals.std()
    if orig_std <= 0:
        return None
    out = []
    for _ in range(n):
        v = vr_for_vals(rng.permutation(vals), envs)
        if v is not None:
            out.append(v)
    return np.mean(out) if out else None


def compute_envs_for_radius(records, radius):
    mol_cache, env_cache, out = {}, {}, []
    for rec in records:
        smi = rec['full_smi']
        mk = tuple(sorted(rec['mask_atoms']))
        key = (smi, mk)
        if key not in env_cache:
            if smi not in mol_cache:
                mol_cache[smi] = Chem.MolFromSmiles(smi)
            mol = mol_cache[smi]
            env_cache[key] = None if mol is None else find_env(mol, mk, radius=radius)
        out.append(env_cache[key])
    return out


def run_model(model_name, prefix, envs_aligned):
    rng = np.random.default_rng(SEED)
    rows = []
    for prop in DATASETS:
        attr = pd.read_csv(RESULTS / f'{prefix}_{prop}_attributions_topk.csv')
        assert len(attr) == len(envs_aligned), f'{prop}: {len(attr)} vs {len(envs_aligned)}'
        attr['env'] = envs_aligned
        attr = attr[attr['env'].notna() & (attr['sub_connect_num'] <= 2)].copy()
        for K in K_LIST:
            top_frags = attr['sub_smi'].value_counts().head(K).index
            for frag in top_frags:
                fd = attr[attr['sub_smi'] == frag]
                if len(fd) < 5:
                    continue
                vals = fd['attri_mean'].values
                envs_f = fd['env'].values
                real = vr_for_vals(vals, envs_f)
                if real is None:
                    continue
                shuf = shuffled_vr(vals, envs_f, rng)
                rows.append({
                    'model': model_name, 'property': prop, 'K': K, 'fragment': frag,
                    'n_mol': len(fd),
                    'real_vr': real,
                    'shuffled_vr_mean': shuf,
                    'delta': real - (shuf if shuf is not None else 0),
                })
        print(f'  [{model_name}/{prop}] done')
    return pd.DataFrame(rows)


def main():
    print(f'Loading {NUM_FILES} pkl files...')
    processed = load_more = load_preprocessed(num_files=NUM_FILES)
    smi_list, records = collect_smiles_and_records(processed, max_mol=MAX_MOL)
    print(f'\nComputing envs at r={RADIUS} ({len(records)} records)...')
    envs = compute_envs_for_radius(records, RADIUS)
    print(f'  {sum(e is not None for e in envs)}/{len(envs)} non-null')

    print('\n--- Uni-Mol ---')
    uni = run_model('Uni-Mol', 'unimol', envs)
    print('\n--- ChemBERTa ---')
    chem = run_model('ChemBERTa', 'chemberta', envs)

    combined = pd.concat([uni, chem], ignore_index=True)
    out = RESULTS / 'topk_shuffle_null_both_findenv.csv'
    combined.to_csv(out, index=False)
    print(f'\nSaved {out} ({len(combined)} rows)')

    print('\n=== Headline (find_env r=2) ===')
    print(f'{"model":<10}  {"K":>4}  {"n":>4}  {"real":>7}  {"shuf":>7}  {"delta":>6}  {"real>shuf":>9}  {"p":>9}')
    for model in ['Uni-Mol', 'ChemBERTa']:
        for K in K_LIST:
            sub = combined[(combined.model == model) & (combined.K == K)]
            try:
                _, p = wilcoxon(sub.real_vr, sub.shuffled_vr_mean)
            except Exception:
                p = float('nan')
            print(f'{model:<10}  {K:>4d}  {len(sub):>4d}  '
                  f'{sub.real_vr.mean():>6.2f}%  {sub.shuffled_vr_mean.mean():>6.2f}%  '
                  f'{sub.delta.mean():>5.2f}%  {(sub.delta>0).mean()*100:>8.1f}%  {p:>.1e}')

    print('\n=== Cross-model Pearson r ===')
    merged = uni.merge(chem, on=['property', 'fragment', 'K'], suffixes=('_u', '_c'))
    for K in K_LIST:
        sub = merged[merged.K == K]
        if len(sub) < 5:
            continue
        r_real, _ = pearsonr(sub.real_vr_u, sub.real_vr_c)
        r_shuf, _ = pearsonr(sub.shuffled_vr_mean_u, sub.shuffled_vr_mean_c)
        r_delta, p_delta = pearsonr(sub.delta_u, sub.delta_c)
        print(f'K={K:>4d}  n={len(sub):>4d}  real r={r_real:.3f}  '
              f'shuf r={r_shuf:.3f}  delta r={r_delta:.3f} (p={p_delta:.1e})')
    r_real, _ = pearsonr(merged.real_vr_u, merged.real_vr_c)
    r_shuf, _ = pearsonr(merged.shuffled_vr_mean_u, merged.shuffled_vr_mean_c)
    r_delta, p_delta = pearsonr(merged.delta_u, merged.delta_c)
    print(f'all      n={len(merged):>4d}  real r={r_real:.3f}  '
          f'shuf r={r_shuf:.3f}  delta r={r_delta:.3f} (p={p_delta:.1e})')

    print('\n=== Per-property delta at K=300 ===')
    sub = combined[combined.K == 300]
    pivot = sub.groupby(['property', 'model'])['delta'].mean().unstack().round(2)
    print(pivot.to_string())


if __name__ == '__main__':
    main()
