"""Top-K fragment sweep on a larger molecule pool.

Loads the first 10 pkl files from sme_data/preprocess (~10K unique mols
after capping) and re-runs the Uni-Mol decoupling analysis at
K in {30, 100, 300} top-frequent fragments per property.
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import pickle as pkl
import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_unimol_experiment import (
    DATASETS, MODELS_DIR, RESULTS_DIR,
    collect_smiles_and_records, batch_predict, build_attributions,
)

PREPROCESS_DIR = Path('/data/qingczhang/molecule/SME/sme_data/preprocess')
NUM_FILES = 10
MAX_MOL = 10000
K_LIST = [30, 100, 300]


def load_more(num_files):
    files = sorted(PREPROCESS_DIR.glob('*.pkl'))[:num_files]
    data = []
    for f in files:
        data.extend(pkl.load(open(f, 'rb')))
    print(f'Loaded {len(data)} molecules from {len(files)} pkl files')
    return data


def decouple_topk(df, prop, K, model='Uni-Mol'):
    df = df[df['env'].notna() & (df['sub_connect_num'] <= 2)].copy()
    if len(df) == 0:
        return pd.DataFrame()

    top_frags = df['sub_smi'].value_counts().head(K).index
    rows = []
    for frag in top_frags:
        fd = df[df['sub_smi'] == frag]
        if len(fd) < 5:
            continue
        orig_std = fd['attri_mean'].std()
        grp = fd.groupby('env')['attri_mean'].apply(list)
        grp = grp[grp.apply(len) >= 2]
        if len(grp) < 2:
            continue
        stds = [np.std(v) for v in grp]
        sizes = [len(v) for v in grp]
        w_std = np.average(stds, weights=sizes)
        vr = (1 - w_std / orig_std) * 100 if orig_std > 0 else 0
        rows.append({
            'model': model, 'property': prop, 'K': K,
            'fragment': frag, 'n_molecules': len(fd), 'n_groups': len(grp),
            'original_std': orig_std, 'grouped_std': w_std,
            'variance_reduction': vr,
            'fraction_lower': sum(1 for s in stds if s < orig_std) / len(grp),
        })
    return pd.DataFrame(rows)


def main():
    processed = load_more(NUM_FILES)
    smi_list, records = collect_smiles_and_records(processed, max_mol=MAX_MOL)

    all_results = []
    for name in DATASETS:
        model_dir = MODELS_DIR / name
        if not (model_dir / 'config.yaml').exists():
            print(f'[{name}] No model, skipping.')
            continue

        attr_path = RESULTS_DIR / f'unimol_{name}_attributions_topk.csv'
        if attr_path.exists():
            print(f'[{name}] reusing cached attributions {attr_path}')
            attr_df = pd.read_csv(attr_path)
        else:
            print(f'\n[{name}] Predicting on {len(smi_list)} unique SMILES...')
            preds = batch_predict(str(model_dir), smi_list)
            if len(preds) != len(smi_list):
                print(f'  [{name}] count mismatch: {len(preds)} vs {len(smi_list)}')
                continue
            attr_df = build_attributions(records, preds)
            attr_df.to_csv(attr_path, index=False)
            print(f'  [{name}] {len(attr_df)} attributions saved')

        for K in K_LIST:
            dec = decouple_topk(attr_df, name, K)
            if len(dec):
                all_results.append(dec)
                vr = dec['variance_reduction'].mean()
                pos = (dec['variance_reduction'] > 0).mean() * 100
                print(f'  [{name}] K={K:>4d}: n={len(dec):>4d}  mean VR={vr:>6.2f}%  pos={pos:>5.1f}%')

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        out = RESULTS_DIR / 'unimol_topk_sweep.csv'
        combined.to_csv(out, index=False)
        print(f'\nSaved {out} ({len(combined)} rows)')

        print('\n=== Sweep summary (Uni-Mol, ~10K mols pool) ===')
        for K in K_LIST:
            sub = combined[combined['K'] == K]['variance_reduction']
            print(f'K={K:>4d}: n={len(sub):>5d}  mean={sub.mean():>6.2f}%  '
                  f'median={sub.median():>6.2f}%  pos={(sub>0).mean()*100:>5.1f}%')


if __name__ == '__main__':
    main()
