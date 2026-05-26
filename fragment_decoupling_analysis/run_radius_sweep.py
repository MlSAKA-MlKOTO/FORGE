"""ECFP radius sweep on the large pool (10K mols), with shuffle null.

Reuses cached ChemBERTa attributions (attri_mean is independent of env). For
each radius r in {1,2,3,4} we recompute env per record using find_env, attach
to the attribution rows by record-index alignment, then run the top-K
decoupling sweep + within-fragment shuffle null at K=100.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from run_unimol_experiment import load_preprocessed, collect_smiles_and_records
from compare_ecfp_radius import find_env

RESULTS = Path('/data/qingczhang/molecule/SME/fragment_decoupling_analysis/results')
DATASETS = ['BACE', 'BBBP', 'ClinTox', 'ESOL', 'FreeSolv', 'Lipophilicity']
RADII = [1, 2, 3, 4]
K = 100
N_SHUFFLE = 20
MAX_MOL = 10000
NUM_FILES = 10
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
    """Recompute env per record at given radius. Returns list aligned to records."""
    mol_cache = {}
    env_cache = {}  # (smi, mask_tuple) -> env
    out = []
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


def main():
    print(f'Loading {NUM_FILES} pkl files...')
    processed = load_preprocessed(num_files=NUM_FILES)
    smi_list, records = collect_smiles_and_records(processed, max_mol=MAX_MOL)

    # Sanity check against cached CSV
    sample = pd.read_csv(RESULTS / 'chemberta_ESOL_attributions_topk.csv')
    assert len(sample) == len(records), f'mismatch: {len(sample)} vs {len(records)}'
    print(f'Records aligned with cached attributions: {len(records)} rows.\n')

    summary_rows = []
    rng = np.random.default_rng(SEED)

    for radius in RADII:
        print(f'\n=== Radius {radius} ===')
        envs = compute_envs_for_radius(records, radius)

        for prop in DATASETS:
            attr = pd.read_csv(RESULTS / f'chemberta_{prop}_attributions_topk.csv')
            attr['env'] = envs  # override radius=2 env with current
            attr = attr[attr['env'].notna() & (attr['sub_connect_num'] <= 2)].copy()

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
                summary_rows.append({
                    'radius': radius, 'property': prop, 'fragment': frag,
                    'n_mol': len(fd),
                    'n_unique_env': fd['env'].nunique(),
                    'real_vr': real,
                    'shuffled_vr': shuf,
                    'delta': real - (shuf if shuf is not None else 0),
                })
            print(f'  [{prop}] r={radius} done')

    df = pd.DataFrame(summary_rows)
    out = RESULTS / 'ecfp_radius_topk_shuffle.csv'
    df.to_csv(out, index=False)
    print(f'\nSaved {out} ({len(df)} rows)')

    print('\n=== Summary by radius (ChemBERTa, K=100, ~10K mols) ===')
    print(f'{"radius":>6}  {"n cells":>7}  {"avg envs":>8}  {"real VR":>8}  {"shuf VR":>8}  {"Delta":>7}  {"real>shuf":>9}  {"p":>9}')
    for r in RADII:
        sub = df[df.radius == r]
        if len(sub) == 0:
            continue
        try:
            _, p = wilcoxon(sub['real_vr'], sub['shuffled_vr'])
        except Exception:
            p = float('nan')
        print(f'{r:>6}  {len(sub):>7d}  {sub.n_unique_env.mean():>8.1f}  '
              f'{sub.real_vr.mean():>7.2f}%  {sub.shuffled_vr.mean():>7.2f}%  '
              f'{sub.delta.mean():>6.2f}%  {(sub.delta>0).mean()*100:>8.1f}%  {p:>.1e}')

    print('\n=== Per-property delta by radius ===')
    pivot = df.groupby(['property', 'radius'])['delta'].mean().unstack().round(2)
    print(pivot.to_string())


if __name__ == '__main__':
    main()
