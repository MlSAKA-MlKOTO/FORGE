import random
import pandas as pd
from rdkit.Chem import rdmolops
import torch as th
import pickle as pkl
from rdkit import Chem
import itertools
from typing import List
import numpy as np


# 返回所有键的index
def get_bond_indices(smiles):
    mol = Chem.MolFromSmiles(smiles)
    bond_indices = []
    for bond in mol.GetBonds():
        bond_indices.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
    return bond_indices


def find_broken_atom_idx(bond_list, fg_atom_list):
    result = []
    for lst in bond_list:
        if len(set(lst).intersection(set(fg_atom_list))) == 1:
            num = set(lst).difference(set(fg_atom_list)).pop()
            result.append(num)
    return result


def return_connect_bond_list(connect_atom_1_list, connect_atom_2_list):
    """
    将两个连接原子列表逐一对应，给出所有组合可能性。
    """
    return [list(zip(x, connect_atom_2_list)) for x in itertools.permutations(connect_atom_1_list, len(connect_atom_2_list))]


def get_bond_type(mol, atom1_idx, atom2_idx):
    bond = mol.GetBondBetweenAtoms(atom1_idx, atom2_idx)

    if bond is not None:
        bond_type = bond.GetBondType()
        return bond_type
    else:
        return None


def is_molecule_valid(mol):
    try:
        rdmolops.SanitizeMol(mol)
        return True
    except:
        return False


def generate_optimized_molecules(smiles: str, match: List[int], optimized_fg_smiles: str, re_opt=False) -> List[str]:
    """"smiles 表示化学物质的 SMILES 表示法;
        match 表示需要被替换的官能团原子的索引;
        optimized_fg_smiles 表示需要添加到化学物质中的优化官能团的 SMILES 表示法;
        输出为一个列表，包含优化后的化学物质的 SMILES列表"""
    match=list(match)
    match.sort(reverse=True)
    mol = Chem.MolFromSmiles(smiles)
    bond_idx_list = get_bond_indices(smiles)
    if not re_opt:
        [atom.SetProp('molAtomMapNumber', '1') for atom in mol.GetAtoms()]
    connect_atom_1 = find_broken_atom_idx(bond_idx_list, match)
    connect_atom_2 = []
    try:
        if len(match) > 0:
            # 创建一个新分子对象
            new_mol = Chem.RWMol(mol)
            # 定义优化官能团的SMILES表示法
            optimized_fg = Chem.MolFromSmiles(optimized_fg_smiles)
            # 添加官能团
            for atom in optimized_fg.GetAtoms():
                atom.SetProp('molAtomMapNumber', '0')
                new_mol.AddAtom(atom)
                if atom.GetSymbol() == '*':
                    connect_atom_2.append(atom.GetIdx())
            for bond in optimized_fg.GetBonds():
                begin_idx = bond.GetBeginAtomIdx() + len(mol.GetAtoms())
                end_idx = bond.GetEndAtomIdx() + len(mol.GetAtoms())
                new_mol.AddBond(begin_idx, end_idx, bond.GetBondType())
            # 得到官能团与原分子连接位置
            connect_bond_list = return_connect_bond_list(connect_atom_1, connect_atom_2)
            # 为官能团与原分子添加连接键
            optimized_molecule_list = []
            for connect_bonds in connect_bond_list:
                new_change_mol = Chem.RWMol(new_mol)
                for bond in connect_bonds:
                    begin_idx = bond[0]
                    end_idx = bond[1] + len(mol.GetAtoms())
                    new_change_mol.AddBond(begin_idx, end_idx, Chem.BondType.SINGLE)
                # 移除原有的官能团
                for atom_idx in match:
                    new_change_mol.RemoveAtom(atom_idx)
                # 先添加连接处的化学键，再删除连接标记
                virtual_connect_atom_list = []
                for atom in new_change_mol.GetAtoms():
                    if atom.GetSymbol() == '*':
                        virtual_connect_atom_list.append(atom.GetIdx())
                        real_bond = sorted([neighbor.GetIdx() for neighbor in atom.GetNeighbors()], reverse=True)
                        # 排序大的为添加的化学键，按照添加的化学键类型来添加化学键
                        bond_type = get_bond_type(new_change_mol, atom.GetIdx(), real_bond[0])
                        new_change_mol.AddBond(real_bond[0], real_bond[1], bond_type)
                # 删除虚拟节点*
                virtual_connect_atom_list.sort(reverse=True)
                for atom_idx in virtual_connect_atom_list:
                    new_change_mol.RemoveAtom(atom_idx)
                if is_molecule_valid(new_change_mol.GetMol()):
                     # 将RWMol对象转换为Mol对象
                    final_mol = new_change_mol.GetMol()
                    optimized_molecule_list.append(Chem.MolToSmiles(final_mol,canonical=False))
                # else:
                #     print('Smiles:{} match:{} with opt sub:{} is Failed.'.format(smiles, match, optimized_fg_smiles))
    except:
        optimized_molecule_list=[]
    return optimized_molecule_list

softmax=lambda x:np.exp(x)/sum(np.exp(x))
def sub_data_filter(sub_connect_num,sub_atom_num,sub_to_change_value,env,rm_sub_smi,sub_data, mode='higher',top_p=1,temp=2,mean=False,**kwargs):
    if '*=' in rm_sub_smi:
        sub_data = sub_data[sub_data['sub_smi'].str.contains('\*=')] # regex 

    sub_data = sub_data[sub_data['sub_connect_num']==sub_connect_num]
    sub_data = sub_data[(sub_data['sub_atom_num']>=sub_atom_num-2)&(sub_data['sub_atom_num']<=sub_atom_num+2)]
    sub_data = sub_data[sub_data['sub_smi']!=rm_sub_smi]
    sub_data.sort_values(by=['attri_mean'], ascending=(mode=='lower'), inplace=True)
    assert mode in ['higher', 'lower'], \
            'Expect Mode name to be "higher", "lower", got {}'.format(mode)
    
    if mode =='higher':
        key='attri_mean' if mean else 'max_attri'
        sub_data = sub_data[sub_data[key] > sub_to_change_value] 
        sub_data=sub_data[:max(1, int(len(sub_data)*top_p))]
        data=sub_data[sub_data['env']==env]
        if len(data)<=10:
            data=sub_data

        result=data.groupby(['sub_smi']).agg(
            attris_from_attri_mean=('attri_mean', list), 
            attris_from_max_attri=('max_attri', list),     
            attris_from_min_attri=('min_attri', list),     
        ).reset_index()
        result['attris_from_attri_mean'] = result['attris_from_attri_mean'].apply(lambda x: np.mean(x))
        result['attris_from_max_attri'] = result['attris_from_max_attri'].apply(lambda x: np.mean(x))
        result['attris_from_min_attri'] = result['attris_from_min_attri'].apply(lambda x: np.mean(x))

        result['weight']=softmax(temp*(result['attris_from_attri_mean'].to_numpy()))
        # sub_data.sort_values(by=['attri_mean'], ascending=False, inplace=True)
    if mode == 'lower':
        key='attri_mean' if mean else 'min_attri'
        sub_data = sub_data[sub_data[key] < sub_to_change_value]
        sub_data=sub_data[:max(1, int(len(sub_data)*top_p))]
        data=sub_data[sub_data['env']==env]
        if len(data)<=10:
            data=sub_data

        result=data.groupby(['sub_smi']).agg(
            attris_from_attri_mean=('attri_mean', list), 
            attris_from_max_attri=('max_attri', list),     
            attris_from_min_attri=('min_attri', list),     
        ).reset_index()
        result['attris_from_attri_mean'] = result['attris_from_attri_mean'].apply(lambda x: np.mean(x))
        result['attris_from_max_attri'] = result['attris_from_max_attri'].apply(lambda x: np.mean(x))
        result['attris_from_min_attri'] = result['attris_from_min_attri'].apply(lambda x: np.mean(x))

        result['weight']=softmax(-temp*(result['attris_from_attri_mean'].to_numpy()))
        # sub_data.sort_values(by=['attri_mean'], ascending=True, inplace=True)

    # std punish
    return result['sub_smi'].tolist(), result['weight'].tolist()


def sme_mol_opt(origin_smi, rm_atom_idx, rm_sub_smi, opt_sub_smi, sub_num, weights=None,re_opt=False,**kwargs):
    copy_opt_sub_smi = opt_sub_smi.copy()
    mol_opt_change_list = []
    opt_smi_list = []
    count = 0
    max_try = 100
    while (count < sub_num)&(len(opt_sub_smi)!=0) :
        try:
            max_try-=1
            if max_try==0:
                break
            # opt_sub = random.choice(opt_sub_smi)
            if weights is not None:
                opt_sub = random.choices(opt_sub_smi,weights=weights)[0]
            else:
                opt_sub = random.choice(opt_sub_smi) 
            # assert len(opt_sub_smi)==len(weights), 'The length of opt_sub_smi and weights should be the same.'
            if len(opt_sub_smi)>1:
                opt_sub_smi,weights=zip(*[(x,w) for x,w in zip(opt_sub_smi,weights) if x != opt_sub]) 
            else:
                opt_sub_smi = []
                weights = []

            optimize_smi_i = random.choice(generate_optimized_molecules(origin_smi, rm_atom_idx, opt_sub, re_opt))
            mol_opt_change_i = '{}->{}'.format(rm_sub_smi, opt_sub)
            mol_opt_change_list.append(mol_opt_change_i)
            opt_smi_list.append(optimize_smi_i)
            count = len(opt_smi_list)
        except:
            pass
    if len(opt_smi_list)==0:
        # print(rm_sub_smi, list(set(copy_opt_sub_smi)))
        print(f'failed to replace {rm_atom_idx} in {origin_smi} with {len(copy_opt_sub_smi)} frags')
    origin_mol = Chem.MolFromSmiles(origin_smi)
    atoms = [a for a in origin_mol.GetAtoms()]
    [a.SetProp('molAtomMapNumber', '0') for a in atoms if a.GetIdx() in rm_atom_idx]
    [a.SetProp('molAtomMapNumber', '1') for a in atoms if a.GetIdx() not in rm_atom_idx]
    re_origin_smi = Chem.MolToSmiles(origin_mol,canonical=False)
    re_origin_smi_list = [re_origin_smi for x in opt_smi_list]
    return re_origin_smi_list, mol_opt_change_list, opt_smi_list

















