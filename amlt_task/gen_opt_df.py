import rdkit
from rdkit import Chem
from rdkit.Chem import QED
import numpy as np
import pandas as pd

def get_smi_from_substructure(m:Chem.Mol,substructures):
    res_smi = []
    for substructure in substructures:
        bond_ids = set()
        rw_mol=Chem.RWMol(m)
        for atom_idx in substructure:
            atom = m.GetAtomWithIdx(atom_idx)
            bonds = atom.GetBonds()
            for bond in bonds:
                bond_ids.add(bond.GetIdx())
                begin_idx=bond.GetBeginAtomIdx()
                end_idx=bond.GetEndAtomIdx()
                if begin_idx not in substructure:
                    rw_mol.ReplaceAtom(begin_idx,Chem.Atom(0))
                if end_idx not in substructure:
                    rw_mol.ReplaceAtom(end_idx,Chem.Atom(0))
        sub_mol=Chem.PathToSubmol(rw_mol,list(bond_ids))
        sub_smi=Chem.MolToSmiles(sub_mol)
        res_smi.append(sub_smi)
    return res_smi

def get_df_from_processed(processed,value_func):
    sub_smi,smask_idx,env=processed[-3:]
    sme_opt_detect = save_infos.copy()
    mol=Chem.MolFromSmiles(sub_smi[0])
    num_atoms=mol.GetNumAtoms()
    all_set=set(range(num_atoms))
    structure_idx=[all_set^set(s) for s in smask_idx[1:]]
    structure_smi=get_smi_from_substructure(mol,structure_idx)
    origin_qed=value_func(sub_smi[0])
    sub_connect_num=[i.count('*') for i in structure_smi]
    sub_num_atoms=np.array([len(i) for i in smask_idx[1:]])
    attri=[value_func(i) for i in structure_smi]
    attri_mean=origin_qed-np.array(attri)
    attri_per_atom=attri_mean/sub_num_atoms
    attri_std=np.zeros_like(attri_mean)
    change_atom_rate=sub_num_atoms/num_atoms
    
    sme_opt_detect['smiles'] = [sub_smi[0]]*len(structure_smi)
    sme_opt_detect['smask_idx'] = smask_idx[1:]
    sme_opt_detect['attri_mean'] = attri_mean
    sme_opt_detect['attri_std'] = attri_std
    sme_opt_detect['change_atom_rate'] = change_atom_rate
    sme_opt_detect['attri_per_atom'] = attri_per_atom
    sme_opt_detect['sub_atom_num'] = sub_num_atoms
    sme_opt_detect['sub_connect_num'] = sub_connect_num
    sme_opt_detect['sub_smi'] = sub_smi[1:]
    sme_opt_detect['env'] = env[1:]
    df=pd.DataFrame(sme_opt_detect)
    return df

save_infos = {
    'smiles': [],
    'smask_idx': [],
    'attri_mean': [],
    'attri_std': [],
    'change_atom_rate': [],
    'attri_per_atom': [],
    'sub_atom_num': [],
    'sub_connect_num': [],
    'sub_smi': [],
    'env': []
}

import pickle as pkl
import os
from concurrent.futures import ProcessPoolExecutor
import tqdm
import sys
sys.path.append('/home/v-qingczhang/workspace/Prompt-MolOpt/sme_opt_utils/tools')
from properties import get_prop
fianl_dfs=[]
preprocessed_path = '/home/v-qingczhang/workspace/preprocess'

get_prop('CCO','drd2')
def drd2(x):
    return get_prop(x, 'drd2')

def get_df_from_processed_with_value(x):
    return get_df_from_processed(x,drd2)
for preprocessed in tqdm.tqdm(os.listdir(preprocessed_path)):
    preprocessed=pkl.load(open(os.path.join(preprocessed_path,preprocessed),'rb'))
    processed=[i for i in preprocessed if i is not None]
    with ProcessPoolExecutor(16) as p:
        dfs=p.map(get_df_from_processed_with_value,processed)
    fianl_dfs.extend(dfs)
fianl_dfs=pd.concat(fianl_dfs)
# fianl_dfs.drop_duplicates(subset=['smiles','smask_idx'],inplace=True)
fianl_dfs = fianl_dfs[(fianl_dfs['change_atom_rate']<=0.6) | (fianl_dfs['sub_atom_num']<=8)]
fianl_dfs.to_csv('/home/v-qingczhang/workspace/sme_opt_dataset/sme_opt_detect_DRD2.csv',index=False)