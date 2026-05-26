"""
Test fragment decoupling with ChemBERTa (transformer sequence model).

Same strategy as test_unimol.py:
1. Fine-tune ChemBERTa on each property dataset
2. Collect ALL smiles (full + masked variants) from preprocessed data
3. Batch predict with fine-tuned ChemBERTa
4. Compute attributions (full_pred - masked_pred)
5. Analyze decoupling
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import pickle as pkl
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from rdkit import Chem
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split

OUTPUT_DIR = Path('./results')
MODEL_DIR = Path('./models_chemberta')
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Datasets: name -> (task_type, metric)
DATASETS = {
    'ESOL': ('regression', 'rmse'),
    'FreeSolv': ('regression', 'rmse'),
    'Lipophilicity': ('regression', 'rmse'),
    'BBBP': ('classification', 'auc'),
    'BACE': ('classification', 'auc'),
    'ClinTox': ('classification', 'auc'),
}

CHEMBERTA_MODEL = 'seyonec/ChemBERTa-zinc-base-v1'


class SmilesDataset(Dataset):
    def __init__(self, smiles_list, labels, tokenizer, max_length=128):
        self.smiles_list = smiles_list
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.smiles_list[idx],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        )
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'label': torch.tensor(self.labels[idx], dtype=torch.float32),
        }


class ChemBERTaPredictor(nn.Module):
    """ChemBERTa with a regression/classification head."""

    def __init__(self, model_name, task_type='regression'):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.task_type = task_type

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token representation
        cls_repr = outputs.last_hidden_state[:, 0, :]
        logits = self.head(cls_repr).squeeze(-1)
        return logits


def train_chemberta(dataset_name, task_type, data_path, epochs=20, batch_size=32, lr=2e-5):
    """Fine-tune ChemBERTa on a MoleculeNet dataset."""
    save_dir = MODEL_DIR / dataset_name
    if save_dir.exists() and (save_dir / 'model.pt').exists():
        print(f"  Model already trained for {dataset_name}, skipping.")
        return load_chemberta(dataset_name, task_type)

    save_dir.mkdir(exist_ok=True)
    print(f"\n  Training ChemBERTa on {dataset_name} ({task_type})...")

    # Load data
    df = pd.read_csv(data_path)
    smiles = df['SMILES'].tolist()
    labels = df['TARGET'].values.astype(float)

    # Validate SMILES
    valid_mask = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        valid_mask.append(mol is not None)
    valid_mask = np.array(valid_mask)
    smiles = [s for s, v in zip(smiles, valid_mask) if v]
    labels = labels[valid_mask]
    print(f"  Valid molecules: {len(smiles)}")

    # Split
    train_smi, val_smi, train_y, val_y = train_test_split(
        smiles, labels, test_size=0.1, random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL)
    train_ds = SmilesDataset(train_smi, train_y, tokenizer)
    val_ds = SmilesDataset(val_smi, val_y, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = ChemBERTaPredictor(CHEMBERTA_MODEL, task_type).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    if task_type == 'regression':
        criterion = nn.MSELoss()
    else:
        criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            ids = batch['input_ids'].to(DEVICE)
            mask = batch['attention_mask'].to(DEVICE)
            y = batch['label'].to(DEVICE)

            pred = model(ids, mask)
            loss = criterion(pred, y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                ids = batch['input_ids'].to(DEVICE)
                mask = batch['attention_mask'].to(DEVICE)
                y = batch['label'].to(DEVICE)
                pred = model(ids, mask)
                val_loss += criterion(pred, y).item()

        val_loss /= len(val_loader)
        train_loss = total_loss / len(train_loader)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_dir / 'model.pt')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 5:
                print(f"    Early stopping at epoch {epoch+1}")
                break

    # Save tokenizer name for loading
    with open(save_dir / 'config.txt', 'w') as f:
        f.write(f"{CHEMBERTA_MODEL}\n{task_type}\n")

    print(f"  Best val loss: {best_val_loss:.4f}")

    # Load best model
    model.load_state_dict(torch.load(save_dir / 'model.pt', weights_only=True))
    return model


def load_chemberta(dataset_name, task_type):
    """Load a fine-tuned ChemBERTa model."""
    save_dir = MODEL_DIR / dataset_name
    model = ChemBERTaPredictor(CHEMBERTA_MODEL, task_type).to(DEVICE)
    model.load_state_dict(torch.load(save_dir / 'model.pt', map_location=DEVICE, weights_only=True))
    model.eval()
    print(f"  Loaded ChemBERTa model from {save_dir}")
    return model


def batch_predict_chemberta(model, smiles_list, batch_size=256):
    """Batch predict with ChemBERTa."""
    tokenizer = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL)
    model.eval()
    all_preds = []

    for i in tqdm(range(0, len(smiles_list), batch_size), desc="Predicting"):
        batch_smi = smiles_list[i:i + batch_size]
        enc = tokenizer(
            batch_smi,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt',
        )
        with torch.no_grad():
            pred = model(
                enc['input_ids'].to(DEVICE),
                enc['attention_mask'].to(DEVICE),
            )
        all_preds.append(pred.cpu().numpy())

    return np.concatenate(all_preds)


def load_preprocessed_data(num_files=1, data_dir='/data/qingczhang/molecule/SME/sme_data/preprocess'):
    data_path = Path(data_dir)
    files = sorted(data_path.glob('*.pkl'))[:num_files]
    all_data = []
    for f in tqdm(files, desc="Loading pkl"):
        all_data.extend(pkl.load(open(f, 'rb')))
    print(f"Loaded {len(all_data)} molecules")
    return all_data


def collect_all_smiles(processed_data, max_molecules=500):
    """Collect all SMILES that need prediction (full + masked)."""
    smiles_set = {}
    smiles_list = []
    records = []

    for mol_i, data in enumerate(tqdm(processed_data[:max_molecules], desc="Collecting SMILES")):
        try:
            graph, smask, smiles_l, sub_smi_l, smask_idx_l, env_l = data
            full_smi = smiles_l[0]
            mol = Chem.MolFromSmiles(full_smi)
            if mol is None or mol.GetNumAtoms() < 2:
                continue

            if full_smi not in smiles_set:
                smiles_set[full_smi] = len(smiles_list)
                smiles_list.append(full_smi)
            full_idx = smiles_set[full_smi]

            for i in range(1, len(smask_idx_l)):
                mask_idx = smask_idx_l[i]
                if not mask_idx:
                    continue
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


def build_attribution_df(records, preds):
    """Map predictions back to compute attributions."""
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


def analyze_decoupling(df, property_name, model_name='ChemBERTa'):
    """Analyze decoupling by ECFP2 environment."""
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
    import sys

    max_mol = 500
    properties = list(DATASETS.keys())

    if '--max' in sys.argv:
        max_mol = int(sys.argv[sys.argv.index('--max') + 1])
    if '--property' in sys.argv:
        properties = [sys.argv[sys.argv.index('--property') + 1]]

    print("=" * 80)
    print(f"Fragment Decoupling with ChemBERTa  (max={max_mol})")
    print(f"Properties: {properties}")
    print("=" * 80)

    # Load preprocessed data (for fragment extraction)
    data = load_preprocessed_data(num_files=1)
    smiles_list, records = collect_all_smiles(data, max_molecules=max_mol)

    all_decoupling = []

    for prop in properties:
        task_type = DATASETS[prop][0]
        data_path = f'./data/{prop}.csv'

        if not Path(data_path).exists():
            print(f"\n  Skipping {prop}: data file not found at {data_path}")
            continue

        print(f"\n{'='*80}")
        print(f"Property: {prop} ({task_type})")
        print(f"{'='*80}")

        # Step 1: Train (or load) ChemBERTa
        model = train_chemberta(prop, task_type, data_path)

        # Step 2: Batch predict all SMILES
        preds = batch_predict_chemberta(model, smiles_list)
        print(f"  Got {len(preds)} predictions")

        # Step 3: Build attributions
        attr_df = build_attribution_df(records, preds)
        attr_path = OUTPUT_DIR / f'chemberta_{prop}_attributions.csv'
        attr_df.to_csv(attr_path, index=False)
        print(f"  Saved {len(attr_df)} attributions to {attr_path}")

        # Step 4: Decoupling analysis
        if len(attr_df) > 0:
            dec_df = analyze_decoupling(attr_df, prop, 'ChemBERTa')
            if len(dec_df) > 0:
                dec_path = OUTPUT_DIR / f'chemberta_{prop}_decoupling.csv'
                dec_df.to_csv(dec_path, index=False)
                print(f"  Saved decoupling to {dec_path}")
                all_decoupling.append(dec_df)

        # Free GPU memory
        del model
        torch.cuda.empty_cache()

    # Combine all results
    if all_decoupling:
        combined = pd.concat(all_decoupling, ignore_index=True)
        combined.to_csv(OUTPUT_DIR / 'chemberta_all_decoupling.csv', index=False)
        print(f"\n{'='*80}")
        print("Combined ChemBERTa results:")
        print(f"{'='*80}")
        for prop in combined['property'].unique():
            pdata = combined[combined['property'] == prop]
            print(f"  {prop:<15} mean_vr={pdata['variance_reduction'].mean():>6.2f}%  "
                  f"median={pdata['variance_reduction'].median():>6.2f}%  "
                  f"n_frags={len(pdata)}")

        # Compare with Uni-Mol
        unimol_path = OUTPUT_DIR / 'unimol_all_decoupling.csv'
        if unimol_path.exists():
            unimol_df = pd.read_csv(unimol_path)
            print(f"\n{'='*80}")
            print("Comparison: ChemBERTa vs Uni-Mol")
            print(f"{'='*80}")
            print(f"{'Property':<15} {'ChemBERTa':>12} {'Uni-Mol':>12}")
            print("-" * 42)
            for prop in combined['property'].unique():
                cb_vr = combined[combined['property'] == prop]['variance_reduction'].mean()
                um_data = unimol_df[unimol_df['property'] == prop]
                um_vr = um_data['variance_reduction'].mean() if len(um_data) > 0 else float('nan')
                print(f"  {prop:<13} {cb_vr:>10.2f}% {um_vr:>10.2f}%")

    print("\nDone!")


if __name__ == '__main__':
    main()
