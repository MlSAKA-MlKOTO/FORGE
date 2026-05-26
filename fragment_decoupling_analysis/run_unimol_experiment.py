"""
Finetune Uni-Mol on MoleculeNet datasets, then test ECFP2 decoupling.
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import pickle as pkl
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from rdkit import Chem

BASE_DIR = Path('/data/qingczhang/molecule/SME/fragment_decoupling_analysis')
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
RESULTS_DIR = BASE_DIR / 'results'
PREPROCESS_DIR = Path('/data/qingczhang/molecule/SME/sme_data/preprocess')

for d in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    d.mkdir(exist_ok=True)

DATASETS = {
    'ESOL':          {'task': 'regression',     'metrics': 'mse'},
    'FreeSolv':      {'task': 'regression',     'metrics': 'mse'},
    'Lipophilicity': {'task': 'regression',     'metrics': 'mse'},
    'BBBP':          {'task': 'classification', 'metrics': 'auc'},
    'BACE':          {'task': 'classification', 'metrics': 'auc'},
    'ClinTox':       {'task': 'classification', 'metrics': 'auc'},
    # HIV is large, skip for now
}


# ============================================================
# Step 1: Finetune
# ============================================================
def finetune(name, epochs=10):
    from unimol_tools import MolTrain
    model_dir = str(MODELS_DIR / name)
    if Path(model_dir, 'config.yaml').exists():
        print(f"[{name}] Model already exists, skipping training.")
        return model_dir

    csv_path = str(DATA_DIR / f'{name}.csv')
    info = DATASETS[name]
    print(f"\n[{name}] Finetuning ({info['task']}, epochs={epochs})...")

    clf = MolTrain(
        task=info['task'],
        data_type='molecule',
        epochs=epochs,
        batch_size=32,
        metrics=info['metrics'],
        model_name='unimolv1',
        save_path=model_dir,
    )
    clf.fit(data=csv_path)
    print(f"[{name}] Model saved to {model_dir}")
    return model_dir


# ============================================================
# Step 2: Collect SMILES from preprocessed data
# ============================================================
def load_preprocessed(num_files=1):
    files = sorted(PREPROCESS_DIR.glob('*.pkl'))[:num_files]
    data = []
    for f in tqdm(files, desc="Loading"):
        data.extend(pkl.load(open(f, 'rb')))
    print(f"Loaded {len(data)} molecules")
    return data


def collect_smiles_and_records(processed_data, max_mol=500):
    """Collect all unique SMILES (full + masked) and build record table."""
    smi2idx = {}
    smi_list = []
    records = []

    for mol_data in tqdm(processed_data[:max_mol], desc="Collecting"):
        try:
            _, _, smiles_l, sub_smi_l, smask_idx_l, env_l = mol_data
            full_smi = smiles_l[0]
            mol = Chem.MolFromSmiles(full_smi)
            if mol is None or mol.GetNumAtoms() < 2:
                continue

            if full_smi not in smi2idx:
                smi2idx[full_smi] = len(smi_list)
                smi_list.append(full_smi)

            for i in range(1, len(smask_idx_l)):
                mask_idx = smask_idx_l[i]
                if not mask_idx:
                    continue
                try:
                    rw = Chem.RWMol(mol)
                    for idx in sorted(mask_idx, reverse=True):
                        if idx < rw.GetNumAtoms():
                            rw.RemoveAtom(idx)
                    msmi = Chem.MolToSmiles(rw)
                    if not msmi or Chem.MolFromSmiles(msmi) is None:
                        continue
                except:
                    continue

                if msmi not in smi2idx:
                    smi2idx[msmi] = len(smi_list)
                    smi_list.append(msmi)

                records.append({
                    'full_smi': full_smi,
                    'full_idx': smi2idx[full_smi],
                    'masked_idx': smi2idx[msmi],
                    'sub_smi': sub_smi_l[i],
                    'env': env_l[i] if i < len(env_l) else None,
                    'mask_atoms': mask_idx,
                    'n_mask': len(mask_idx),
                    'n_atoms': mol.GetNumAtoms(),
                })
        except:
            continue

    print(f"Unique SMILES: {len(smi_list)}, Records: {len(records)}")
    return smi_list, records


# ============================================================
# Step 3: Batch predict
# ============================================================
def batch_predict(model_dir, smi_list):
    from unimol_tools import MolPredict
    print(f"Predicting {len(smi_list)} SMILES with model {model_dir}...")
    predictor = MolPredict(load_model=model_dir)
    result = predictor.predict(data=smi_list)
    if isinstance(result, pd.DataFrame):
        return result.values.flatten()
    elif isinstance(result, dict):
        return np.array(result.get('predict', result.get('pred', []))).flatten()
    return np.array(result).flatten()


# ============================================================
# Step 4: Build attribution DataFrame
# ============================================================
def build_attributions(records, preds):
    rows = []
    for r in records:
        a = float(preds[r['full_idx']]) - float(preds[r['masked_idx']])
        rows.append({
            'smiles': r['full_smi'],
            'sub_smi': r['sub_smi'],
            'env': r['env'],
            'attri_mean': a,
            'sub_atom_num': r['n_mask'],
            'sub_connect_num': r['sub_smi'].count('*') if r['sub_smi'] else 0,
            'attri_per_atom': a / max(r['n_mask'], 1),
            'change_atom_rate': r['n_mask'] / r['n_atoms'],
        })
    return pd.DataFrame(rows)


# ============================================================
# Step 5: Decoupling analysis
# ============================================================
def analyze_decoupling(df, prop, model='Uni-Mol'):
    df = df[df['env'].notna() & (df['sub_connect_num'] <= 2)].copy()
    if len(df) == 0:
        print(f"  [{prop}] No valid data after filtering")
        return pd.DataFrame()

    top_frags = df['sub_smi'].value_counts().head(30).index
    results = []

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

        results.append({
            'model': model, 'property': prop,
            'fragment': frag, 'n_molecules': len(fd), 'n_groups': len(grp),
            'original_std': orig_std, 'grouped_std': w_std,
            'variance_reduction': vr,
            'fraction_lower': sum(1 for s in stds if s < orig_std) / len(grp),
        })

    return pd.DataFrame(results)


# ============================================================
# Main
# ============================================================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS.keys()))
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--max-mol', type=int, default=500)
    parser.add_argument('--num-files', type=int, default=1)
    parser.add_argument('--skip-train', action='store_true')
    args = parser.parse_args()

    print("="*80)
    print("Uni-Mol Finetune + ECFP2 Decoupling Test")
    print(f"Datasets: {args.datasets}")
    print(f"Epochs: {args.epochs}, Max molecules: {args.max_mol}")
    print("="*80)

    # Step 1: Finetune all datasets
    if not args.skip_train:
        for name in args.datasets:
            try:
                finetune(name, epochs=args.epochs)
            except Exception as e:
                print(f"[{name}] Training failed: {e}")

    # Step 2: Load preprocessed data (shared across all properties)
    processed = load_preprocessed(num_files=args.num_files)
    smi_list, records = collect_smiles_and_records(processed, max_mol=args.max_mol)

    # Step 3-5: For each dataset, predict + analyze
    all_results = []

    for name in args.datasets:
        model_dir = str(MODELS_DIR / name)
        if not Path(model_dir, 'config.yaml').exists():
            print(f"\n[{name}] No model found, skipping.")
            continue

        print(f"\n{'='*80}")
        print(f"[{name}] Predicting and analyzing...")
        print(f"{'='*80}")

        try:
            preds = batch_predict(model_dir, smi_list)
            if len(preds) != len(smi_list):
                print(f"  [{name}] Prediction count mismatch: {len(preds)} vs {len(smi_list)}")
                continue

            attr_df = build_attributions(records, preds)
            attr_df.to_csv(RESULTS_DIR / f'unimol_{name}_attributions.csv', index=False)
            print(f"  [{name}] {len(attr_df)} attributions saved")

            dec_df = analyze_decoupling(attr_df, name)
            if len(dec_df) > 0:
                dec_df.to_csv(RESULTS_DIR / f'unimol_{name}_decoupling.csv', index=False)
                all_results.append(dec_df)

                vr = dec_df['variance_reduction'].mean()
                print(f"\n  [{name}] Mean variance reduction: {vr:.2f}%")
                print(f"  [{name}] Positive: {(dec_df['variance_reduction'] > 0).mean()*100:.1f}%")
                print(f"  [{name}] Top fragments:")
                for _, r in dec_df.nlargest(5, 'variance_reduction').iterrows():
                    print(f"    {r['fragment']:<20} {r['variance_reduction']:>6.1f}%  "
                          f"groups={r['n_groups']:>3}")

        except Exception as e:
            print(f"  [{name}] Error: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        combined.to_csv(RESULTS_DIR / 'unimol_all_decoupling.csv', index=False)

        print(f"\n{'='*80}")
        print("SUMMARY")
        print(f"{'='*80}")

        rgcn = {'ESOL': 21.43, 'Lipophilicity': 22.96, 'BBBP': 14.93}

        for prop in combined['property'].unique():
            pdata = combined[combined['property'] == prop]
            vr = pdata['variance_reduction'].mean()
            pos = (pdata['variance_reduction'] > 0).mean() * 100
            rv = rgcn.get(prop, None)
            line = f"  {prop:<15} Uni-Mol: {vr:>6.2f}%"
            if rv:
                line += f"  RGCN: {rv:>6.2f}%"
            line += f"  (positive: {pos:.0f}%)"
            print(line)

        overall = combined['variance_reduction'].mean()
        print(f"\n  Overall mean: {overall:.2f}%")
        if overall > 5:
            print("  ✓ ECFP2 decoupling confirmed across Uni-Mol!")
        print("="*80)


if __name__ == '__main__':
    main()