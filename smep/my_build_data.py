from rdkit import Chem
from rdkit.Chem import BRICS
from rdkit.Chem.Scaffolds import MurckoScaffold
from EFGs import mol2frag
from .build_data import construct_RGCN_mol_graph_from_smiles

def find_env_length_2(mol:Chem.Mol, atom_ids):
    bond_set = set()
    neighbor_set= set()
    atom_ids = set(atom_ids)
    special_single_atom=[]
    for atom_idx in atom_ids:
        atom=mol.GetAtomWithIdx(atom_idx)
        neighbors = atom.GetNeighbors()
        neighbor_ids=set([neighbor.GetIdx() for neighbor in neighbors])
        neighbor_set|=(neighbor_ids)
    neighbor_set-=atom_ids
    for atom_idx in neighbor_set:
        atom=mol.GetAtomWithIdx(atom_idx)
        bonds=atom.GetBonds()
        if len(bonds)==1:
            special_single_atom.append(atom.GetAtomicNum())
        bond_ids=set([bond.GetIdx() for bond in bonds if not (bond.GetBeginAtomIdx() in atom_ids or bond.GetEndAtomIdx() in atom_ids)])
        bond_set|=bond_ids
    submol = Chem.PathToSubmol(mol,list(bond_set) ,useQuery=True)
    submol=Chem.RWMol(submol)
    for special_atom in special_single_atom:
        submol.AddAtom(Chem.Atom(special_atom))
    return Chem.MolToSmarts(submol)

def decompose_murcko(smiles_string: str,return_scaffold=False,dummylabel=False):
    """
    使用Murcko骨架分解分子，smiles保留连接位点，indices不保留
    返回（smiles列表，对应的原子索引列表）
    """
    mol = Chem.MolFromSmiles(smiles_string)
    if not mol:
        return [],[]
    for atom in mol.GetAtoms():
        atom.SetIntProp("original_idx", atom.GetIdx())
    # 1. 确定核心骨架结构（不带连接位点），这作为定义“核心”的依据
    scaffold_mol_definition = MurckoScaffold.GetScaffoldForMol(mol)

    # 2. 从原始分子中移除核心，得到带连接位点的侧链
    side_chains_mol = Chem.ReplaceCore(mol, scaffold_mol_definition)

    # 3. 从原始分子中移除侧链，得到带连接位点的骨架
    #    这个函数是实现您需求的关键
    if side_chains_mol and side_chains_mol.GetNumAtoms():
        # 将可能不相连的侧链片段分割成独立的分子
        side_chain_list = Chem.GetMolFrags(side_chains_mol, asMols=True)

        if not dummylabel:
            for m in side_chain_list:
                for atom in m.GetAtoms():
                    if atom.GetAtomicNum() == 0:
                        atom.SetIsotope(0)
        smiles = [Chem.MolToSmiles(sc) for sc in side_chain_list]
        chain_indices = [tuple(sorted([
            atom.GetIntProp("original_idx") 
            for atom in sc.GetAtoms() 
            if atom.GetAtomicNum() != 0
        ])) for sc in side_chain_list]
        
        if return_scaffold:
            scaffold_with_attachments_mol = Chem.ReplaceSidechains(mol, scaffold_mol_definition)
            scaffold_indices = tuple(sorted([
                atom.GetIntProp("original_idx") 
                for atom in scaffold_with_attachments_mol.GetAtoms() 
                if atom.GetAtomicNum() != 0
            ]))
            if not dummylabel:
                for atom in scaffold_with_attachments_mol.GetAtoms():
                    if atom.GetAtomicNum() == 0:
                        atom.SetIsotope(0)
            scaffold_smiles = Chem.MolToSmiles(scaffold_with_attachments_mol)
            smiles.append(scaffold_smiles)
            chain_indices.append(scaffold_indices)
        return smiles,chain_indices
    return [],[]

# def decompose_brics(smiles_string: str,dummylabel=False) -> list:
#     """
#     执行BRICS分解，但使用唯一的、成对的标签来标记断点。
#     """
#     mol = Chem.MolFromSmiles(smiles_string)
#     if not mol:
#         return [],[]
#     # 1. 找到BRICS算法定义的所有可切断的键的原子索引对
#     brics_bonds = list(BRICS.FindBRICSBonds(mol))
#     if not brics_bonds:
#         return [],[]
#     # 将原子索引对转换为键的索引
#     bond_indices = [mol.GetBondBetweenAtoms(i[0], i[1]).GetIdx() for i, j in brics_bonds]
#     # 2. 使用唯一的标签在这些键上进行切割
#     # 创建标签，例如 [(1,1), (2,2), ...]
#     dummy_labels = [(i, i) for i in range(1, len(bond_indices) + 1)]
#     fragmented_mol = Chem.FragmentOnBonds(mol, bond_indices, dummyLabels=dummy_labels)
#     # 3. 将可能不相连的片段分割成独立的分子，并转换为SMILES

#     fragment_mols = Chem.GetMolFrags(fragmented_mol, asMols=True)
#     if not dummylabel:
#         for m in fragment_mols:
#             for atom in m.GetAtoms():
#                 # 虚拟原子的原子序数为0
#                 if atom.GetAtomicNum() == 0:
#                     # RDKit将标签（如1, 2, ...）存储在同位素属性中
#                     # 将同位素设置为0，即可移除标签，使其变为通用的 '*'
#                     atom.SetIsotope(0)
#     fragmented_mol_nodummy=Chem.FragmentOnBonds(mol, bond_indices,addDummies=False)
#     fragment_mols_idx=Chem.GetMolFrags(fragmented_mol_nodummy)
#     return [Chem.MolToSmiles(frag) for frag in fragment_mols],list(fragment_mols_idx)

def decompose_brics(smiles_string: str, dummylabel=False, max_blocks: int = 6) -> tuple:
    """
    执行BRICS分解，限制最大块数，优先切断边缘侧链，保留中心大骨架。
    
    :param smiles_string: 分子的SMILES字符串
    :param dummylabel: 是否保留带有同位素标记的虚拟原子标签
    :param max_blocks: 允许的最大碎片块数
    :return: 包含 (碎片SMILES列表, 碎片原子索引列表) 的元组
    """
    mol = Chem.MolFromSmiles(smiles_string)
    if not mol:
        return [], []
        
    # 1. 找到BRICS算法定义的所有可切断的键的原子索引对
    brics_bonds_info = list(BRICS.FindBRICSBonds(mol))
    if not brics_bonds_info:
        return [smiles_string], [tuple(range(mol.GetNumAtoms()))]

    # 将 BRICS 信息与键索引绑定: (bond_idx, (atom1, atom2))
    brics_bonds = []
    for (u, v), _ in brics_bonds_info:
        bond_idx = mol.GetBondBetweenAtoms(u, v).GetIdx()
        brics_bonds.append(bond_idx)

    # ================= 新增逻辑：计算边缘分数并排序 =================
    if max_blocks is not None and max_blocks > 0:
        max_cuts = max_blocks - 1
        
        if len(brics_bonds) > max_cuts:
            def get_peripheral_score(b_idx):
                """
                内部函数：模拟切断特定键，返回最小碎片的原子数。
                数值越小，说明切掉的侧链越小，该键越处于“边缘”。
                """
                # 仅切断当前这一个键
                frag_mol = Chem.FragmentOnBonds(mol, [b_idx], addDummies=False)
                # 获取切开后的碎片原子索引列表
                frags = Chem.GetMolFrags(frag_mol)
                # BRICS切断的是非环键，必然分成至少两块，取最小块的大小
                if len(frags) >= 2:
                    return min(len(f) for f in frags)
                return 9999 # 防御性编程：如果切不断，赋予极大值放到最后
            
            # 按边缘分数从小到大排序
            brics_bonds.sort(key=get_peripheral_score)
            
            # 截取前 max_cuts 个最边缘的键
            bond_indices = brics_bonds[:max_cuts]
        else:
            bond_indices = brics_bonds
    else:
        bond_indices = brics_bonds
    # ==========================================================
    
    if not bond_indices:
        return [smiles_string], [tuple(range(mol.GetNumAtoms()))]

    # 2. 使用唯一的标签在筛选后的键上进行切割
    dummy_labels = [(i, i) for i in range(1, len(bond_indices) + 1)]
    fragmented_mol = Chem.FragmentOnBonds(mol, bond_indices, dummyLabels=dummy_labels)
    
    # 3. 分割成独立的分子并处理虚拟原子
    fragment_mols = Chem.GetMolFrags(fragmented_mol, asMols=True)
    
    if not dummylabel:
        for m in fragment_mols:
            for atom in m.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    atom.SetIsotope(0) # 移除数字标签，变为通用的 '*'
                    
    # 提取不带虚拟原子（Dummy）的纯粹原子索引，用于追踪原子来源
    fragmented_mol_nodummy = Chem.FragmentOnBonds(mol, bond_indices, addDummies=False)
    fragment_mols_idx = Chem.GetMolFrags(fragmented_mol_nodummy)
    
    return [Chem.MolToSmiles(frag) for frag in fragment_mols], list(fragment_mols_idx)

def decompose_efg(smiles_string,dummylabel=False):
    mol = Chem.MolFromSmiles(smiles_string)
    if not mol:
        return [],[]

    # 1. 首先，调用 mol2frag 获取基础的片段和原子索引信息
    try:
        # 我们只需要第三个返回值：每个片段对应的原子索引列表
        _, _, frag_indices, _ = mol2frag(mol, returnidx=True)
    except Exception:
        # 如果 mol2frag 失败或分子无法被分解，返回原始分子的SMILES
        return [Chem.MolToSmiles(mol)]

    # 2. 创建一个从原子索引到其所属片段ID的映射
    # 例如: {0: 0, 1: 0, 2: 1, 3: 1, ...}
    atom_to_frag_map = {}
    for frag_id, atom_indices in enumerate(frag_indices):
        for atom_idx in atom_indices:
            atom_to_frag_map[atom_idx] = frag_id
            
    # 3. 遍历分子中的所有键，找到连接不同片段的键
    bonds_to_break = {}
    label_counter = 1
    for bond in mol.GetBonds():
        begin_atom_idx = bond.GetBeginAtomIdx()
        end_atom_idx = bond.GetEndAtomIdx()
        
        # 检查键连接的两个原子是否在同一个片段中
        if atom_to_frag_map.get(begin_atom_idx) != atom_to_frag_map.get(end_atom_idx):
            # 这是一个连接不同片段的键
            bond_idx = bond.GetIdx()
            bonds_to_break[bond_idx] = label_counter
            label_counter += 1
            
    # 如果没有找到需要断开的键 (例如，分子本身就是一个片段)
    if not bonds_to_break:
        return [],[]

    # 4. 使用 RDKit 的 FragmentOnBonds 函数进行切割
    # 准备断裂键的索引列表和对应的唯一标签
    bond_indices = list(bonds_to_break.keys())
    # 创建成对的标签, e.g., [(1, 1), (2, 2), ...]
    dummy_labels = [(label, label) for label in bonds_to_break.values()]
    
    fragmented_mol = Chem.FragmentOnBonds(mol, bond_indices, dummyLabels=dummy_labels)
    
    # 5. 将结果分割成独立的SMILES字符串并返回
    fragment_mols = Chem.GetMolFrags(fragmented_mol, asMols=True)
    if not dummylabel:
        for m in fragment_mols:
            for atom in m.GetAtoms():
                # 虚拟原子的原子序数为0
                if atom.GetAtomicNum() == 0:
                    # RDKit将标签（如1, 2, ...）存储在同位素属性中
                    # 将同位素设置为0，即可移除标签，使其变为通用的 '*'
                    atom.SetIsotope(0)
    
    fragment_smiles = [Chem.MolToSmiles(m) for m in fragment_mols]
    fragmented_mol_nodummy=Chem.FragmentOnBonds(mol, bond_indices,addDummies=False)
    fragment_mols_idx=Chem.GetMolFrags(fragmented_mol_nodummy)
    return fragment_smiles,list(fragment_mols_idx)



def build_mol_graph_for_one_mol(smiles, for_mol=False, return_env=False):
    # 39 function group config
    # fName = os.path.join(RDConfig.RDDataDir, 'FunctionalGroups.txt')
    num_atom=Chem.MolFromSmiles(smiles).GetNumAtoms()
    # fg_masks=[list(range(num_atom))]
    fg_masks=[()]
    fg_smis=[smiles]
    
    smis,masks=decompose_murcko(smiles,return_scaffold=True,dummylabel=False)
    if smis!=None:
        fg_smis.extend(smis)
        fg_masks.extend(masks)
    smis,masks=decompose_brics(smiles,dummylabel=False)
    if smis!=None:
        fg_smis.extend(smis)
        fg_masks.extend(masks)
    smis,masks=decompose_efg(smiles,dummylabel=False)
    if smis!=None:
        fg_smis.extend(smis)
        fg_masks.extend(masks)
         

    new_fg_smis = []
    new_fg_masks = []
    for i in range(len(fg_masks)):
        if fg_masks[i] not in new_fg_masks:
            new_fg_smis.append(fg_smis[i])
            new_fg_masks.append(fg_masks[i])
    fg_masks=new_fg_masks
    fg_smis=new_fg_smis

    fg_graphs=[]
    for fg_mask_j in fg_masks:
        g_rgcn_fg = construct_RGCN_mol_graph_from_smiles(smiles, smask=fg_mask_j)
        fg_graphs.append(g_rgcn_fg)

    if return_env==True:
        mol=Chem.MolFromSmiles(smiles)
        env=[find_env_length_2(mol,ids) for ids in fg_masks]
        return fg_graphs, fg_smis, fg_masks, env
    return fg_graphs, fg_smis, fg_masks
if __name__=="__main__":
    from gen_fragdb import SME_opt_sub_detect

    smi='Clc1ccccn1'
    # SME_opt_sub_detect()
    # print(build_mol_graph_for_one_mol(smi, for_mol=True, return_env=True))