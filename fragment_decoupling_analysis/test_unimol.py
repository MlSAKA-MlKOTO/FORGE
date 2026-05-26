"""
Test fragment decoupling with Uni-Mol (batch mode for speed).

Strategy:
1. Collect ALL smiles (full + masked variants) from preprocessed data
2. One-shot batch predict with Uni-Mol
3. Map predictions back to compute attributions
4. Analyze decoupling
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import pickle as pkl
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from rdkit import Chem

OUTPUT_DIR = Path('./results')
OUTPUT_DIR.mkdir(exist_ok=True)


def load_preprocessed_data(num_files=1, data_dir='/data/qingczhang/molecule/SME/sme_data/preprocess'):
    data_path = Path(data_dir)
    files = sorted(data_path.glob('*.pkl'))[:num_files]
    all_data = []
    for f in tqdm(files, desc="Loading pkl"):
        all_data.extend(pkl.load(open(f, 'rb')))
    print(f"Loaded {len(all_data)} molecules")
    return all_data


def collect_all_smiles(processed_data, max_molecules=500):
    """
    Phase 1: Collect all SMILES that need prediction.
    Returns (smiles_to_predict, molecule_records)
    """
    smiles_set = {}  # smiles -> index
    smiles_list = []
    records = []  # (mol_idx, full_smi, frag_smi_idx, sub_smi, env, mask_idx)

    for mol_i, data in enumerate(tqdm(processed_data[:max_molecules], desc="Collecting SMILES")):
        try:
            graph, smask, smiles_l, sub_smi_l, smask_idx_l, env_l = data
            full_smi = smiles_l[0]
            mol = Chem.MolFromSmiles(full_smi)
            if mol is None or mol.GetNumAtoms() < 2:
                continue

            # Register full molecule
            if full_smi not in smiles_set:
                smiles_set[full_smi] = len(smiles_list)
                smiles_list.append(full_smi)
            full_idx = smiles_set[full_smi]

            for i in range(1, len(smask_idx_l)):
                mask_idx = smask_idx_l[i]
                if not mask_idx:
                    continue
                # Build masked SMILES by removing fragment atoms
                try:
                    rw = Chem.RWMol(mol)
                    for idx in sorted(mask_idx, reverse=True):
                        if idx < rw.GetNumAtoms():
                            rw.RemoveAtom(idx)
                    masked_smi = Chem.MolToSmiles(rw)
                    if not masked_smi or Chem.MolFromSmiles(masked_smi) is None:
                        continue
                except:
                    continue

                if masked_smi not in smiles_set:
                    smiles_set[masked_smi] = len(smiles_list)
                    smiles_list.append(masked_smi)
                masked_idx = smiles_set[masked_smi]

                records.append({
                    'full_smi': full_smi,
                    'full_idx': full_idx,
                    'masked_idx': masked_idx,
                    'sub_smi': sub_smi_l[i],
                    'env': env_l[i] if i < len(env_l) else None,
                    'mask_atoms': mask_idx,
                    'n_atoms_mol': mol.GetNumAtoms(),
                })
        except:
            continue

    print(f"Unique SMILES to predict: {len(smiles_list)}")
    print(f"Fragment records: {len(records)}")
    return smiles_list, records


def batch_predict(predictor, smiles_list):
    """Phase 2: One-shot batch prediction."""
    print(f"\nBatch predicting {len(smiles_list)} SMILES...")
    result = predictor.predict(data=smiles_list)
    if isinstance(result, pd.DataFrame):
        preds = result.values.flatten()
    elif isinstance(result, dict):
        preds = np.array(result.get('predict', result.get('pred', [])))
    else:
        preds = np.array(result).flatten()
    print(f"Got {len(preds)} predictions")
    return preds


def build_attribution_df(records, preds):
    """Phase 3: Map predictions back to compute attributions."""
    rows = []
    for rec in records:
        full_pred = float(preds[rec['full_idx']])
        masked_pred = float(preds[rec['masked_idx']])
        attri = full_pred - masked_pred
        n_mask = len(rec['mask_atoms'])
        rows.append({
            'smiles': rec['full_smi'],
            'sub_smi': rec['sub_smi'],
            'env': rec['env'],
            'attri_mean': attri,
            'sub_atom_num': n_mask,
            'sub_connect_num': rec['sub_smi'].count('*') if rec['sub_smi'] else 0,
            'attri_per_atom': attri / max(n_mask, 1),
            'change_atom_rate': n_mask / rec['n_atoms_mol'],
        })
    return pd.DataFrame(rows)


def analyze_decoupling(df, property_name, model_name='Uni-Mol'):
    """Phase 4: Analyze decoupling by ECFP2 environment."""
    print(f"\n{'='*80}")
    print(f"Decoupling: {model_name} / {property_name}")
    print(f"{'='*80}")

    df = df[df['env'].notna() & (df['sub_connect_num'] <= 2)].copy()
    print(f"  Attributions: {len(df)}, Molecules: {df['smiles'].nunique()}, "
          f"Fragments: {df['sub_smi'].nunique()}, Envs: {df['env'].nunique()}")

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
            'model': model_name, 'property': property_name,
            'fragment': frag, 'n_molecules': len(fd), 'n_groups': len(grp),
            'original_std': orig_std, 'grouped_std': w_std,
            'variance_reduction': vr,
            'fraction_lower': sum(1 for s in stds if s < orig_std) / len(grp),
        })

    rdf = pd.DataFrame(results)
    if len(rdf) > 0:
        print(f"\n  Fragments: {len(rdf)}")
        print(f"  Mean var reduction: {rdf['variance_reduction'].mean():.2f}%")
        print(f"  Median: {rdf['variance_reduction'].median():.2f}%")
        print(f"  Positive: {(rdf['variance_reduction'] > 0).mean()*100:.1f}%")
        print(f"\n  Top fragments:")
        for _, r in rdf.nlargest(10, 'variance_reduction').iterrows():
            print(f"    {r['fragment']:<20} {r['variance_reduction']:>6.1f}%  "
                  f"groups={r['n_groups']:>3}  mols={r['n_molecules']:>5}")
    return rdf


def main():
    from unimol_tools import MolPredict
    import sys

    model_dir = './exp'
    max_mol = 500
    prop = 'example'

    if '--model' in sys.argv:
        model_dir = sys.argv[sys.argv.index('--model') + 1]
    if '--max' in sys.argv:
        max_mol = int(sys.argv[sys.argv.index('--max') + 1])
    if '--property' in sys.argv:
        prop = sys.argv[sys.argv.index('--property') + 1]

    print("="*80)
    print(f"Fragment Decoupling with Uni-Mol  (model={model_dir}, max={max_mol})")
    print("="*80)

    # Load data
    data = load_preprocessed_data(num_files=1)

    # Phase 1: collect SMILES
    smiles_list, records = collect_all_smiles(data, max_molecules=max_mol)

    # Phase 2: batch predict
    predictor = MolPredict(load_model=model_dir)
    preds = batch_predict(predictor, smiles_list)

    # Phase 3: build attributions
    attr_df = build_attribution_df(records, preds)
    attr_path = OUTPUT_DIR / f'unimol_{prop}_attributions.csv'
    attr_df.to_csv(attr_path, index=False)
    print(f"\nSaved {len(attr_df)} attributions to {attr_path}")

    # Phase 4: decoupling analysis
    if len(attr_df) > 0:
        dec_df = analyze_decoupling(attr_df, prop, 'Uni-Mol')
        if len(dec_df) > 0:
            dec_path = OUTPUT_DIR / f'unimol_{prop}_decoupling.csv'
            dec_df.to_csv(dec_path, index=False)
            print(f"Saved decoupling to {dec_path}")

            # Compare with RGCN
            baselines = {'ESOL': 21.43, 'lipop': 22.96, 'BBBP': 14.93, 'hERG': 9.19}
            uv = dec_df['variance_reduction'].mean()
            rv = baselines.get(prop)
            print(f"\n{'='*80}")
            if rv:
                print(f"  RGCN    ({prop}): {rv:.2f}%")
            print(f"  Uni-Mol ({prop}): {uv:.2f}%")
            if uv > 5:
                print("  ✓ Decoupling confirmed!")
            print("="*80)

    print("\nDone!")


if __name__ == '__main__':
    main()
