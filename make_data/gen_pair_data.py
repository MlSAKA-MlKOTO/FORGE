# gen data for gaven pair by substructure change
from joblib import Parallel, delayed
import os
os.environ['HF_ENDPOINT']='https://hf-mirror.com'
import datasets
from rdkit import Chem
from rdkit.Chem import rdFMCS

def get_sub_change(line):
    try:
        smiles1 = line['src_smi']
        smiles2 = line['tgt_smi']
        assert (smiles1 and smiles2)

        mols = [Chem.MolFromSmiles(smiles1), Chem.MolFromSmiles(smiles2)]

        # 1. Find the Maximum Common Substructure
        # The result contains information about the MCS, including a SMARTS pattern
        mcs_result = rdFMCS.FindMCS(mols, timeout=1,  
                                    bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                                    ringMatchesRingOnly=True,
                                    completeRingsOnly=True,
                                    ) # timeout in seconds

        # The MCS is found as a SMARTS pattern, convert it to a molecule object
        mcs_mol = Chem.MolFromSmarts(mcs_result.smartsString)
        # Chem.SanitizeMol(mcs_mol)

        fragments1 = Chem.ReplaceCore(mols[0], mcs_mol)
        fragments2 = Chem.ReplaceCore(mols[1], mcs_mol)

        scaffold_with_attachments_mol1 = Chem.ReplaceSidechains(mols[0], mcs_mol)
        scaffold_with_attachments_mol2 = Chem.ReplaceSidechains(mols[1], mcs_mol)

        mcs1=Chem.MolToSmiles(scaffold_with_attachments_mol1, canonical=False)
        mcs2=Chem.MolToSmiles(scaffold_with_attachments_mol2, canonical=False)
        frags1=Chem.MolToSmiles(fragments1)
        frags2=Chem.MolToSmiles(fragments2)
        return line,smiles1,smiles2,mcs1,mcs2,frags1,frags2
    except:
        return None
def load_json_gz(file):
    import gzip, json
    with gzip.open(file, 'rt') as f:
        return json.load(f)

# data=load_json_gz('~/.cache/huggingface/hub/datasets--NingLab--C-MuMOInstruct/snapshots/fc63b17305ec41bb00d5f12572ae2cdbac9e4c2c/train.json.gz')
# for d in data:
#     d['src_smi']=d['source_smiles']
#     d['tgt_smi']=d['target_smiles']
import pandas as pd
data=pd.read_csv('../Prompt-MolOpt/data/origin_data/Prompt_MolOpt_train_val_ADMET.csv')

results = Parallel(n_jobs=160, backend="loky")(
    delayed(get_sub_change)(d) for d in data.iloc
)
import pickle as pkl
pkl.dump(results,open('Prompt_MolOpt_train_val_ADMET.pkl','wb'))