from rdkit import Chem
from rdkit.Chem import BRICS
from rdkit.Chem.Scaffolds import MurckoScaffold
from EFGs import mol2frag
from build_data import construct_RGCN_mol_graph_from_smiles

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
    if side_chains_mol:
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
def decompose_brics(smiles_string: str,dummylabel=False) -> list:
    """
    执行BRICS分解，但使用唯一的、成对的标签来标记断点。
    """
    mol = Chem.MolFromSmiles(smiles_string)
    if not mol:
        return [],[]
    # 1. 找到BRICS算法定义的所有可切断的键的原子索引对
    brics_bonds = list(BRICS.FindBRICSBonds(mol))
    if not brics_bonds:
        return [],[]
    # 将原子索引对转换为键的索引
    bond_indices = [mol.GetBondBetweenAtoms(i[0], i[1]).GetIdx() for i, j in brics_bonds]
    # 2. 使用唯一的标签在这些键上进行切割
    # 创建标签，例如 [(1,1), (2,2), ...]
    dummy_labels = [(i, i) for i in range(1, len(bond_indices) + 1)]
    fragmented_mol = Chem.FragmentOnBonds(mol, bond_indices, dummyLabels=dummy_labels)
    # 3. 将可能不相连的片段分割成独立的分子，并转换为SMILES

    fragment_mols = Chem.GetMolFrags(fragmented_mol, asMols=True)
    if not dummylabel:
        for m in fragment_mols:
            for atom in m.GetAtoms():
                # 虚拟原子的原子序数为0
                if atom.GetAtomicNum() == 0:
                    # RDKit将标签（如1, 2, ...）存储在同位素属性中
                    # 将同位素设置为0，即可移除标签，使其变为通用的 '*'
                    atom.SetIsotope(0)
    fragmented_mol_nodummy=Chem.FragmentOnBonds(mol, bond_indices,addDummies=False)
    fragment_mols_idx=Chem.GetMolFrags(fragmented_mol_nodummy)
    return [Chem.MolToSmiles(frag) for frag in fragment_mols],fragment_mols_idx

def decompose_efg(smiles_string,dummylabel=False):
    mol = Chem.MolFromSmiles(smiles_string)
    if not mol:
        return []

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
    return fragment_smiles,fragment_mols_idx



def build_mol_graph_for_one_mol(smiles, for_mol=False, return_env=False):
    # 39 function group config
    # fName = os.path.join(RDConfig.RDDataDir, 'FunctionalGroups.txt')
    fg_masks=[]
    fg_smis=[]
    fg_graphs=[]
    smis,masks=decompose_murcko(smiles,return_scaffold=False,dummylabel=False)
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

    for fg_mask_j in fg_masks:
        g_rgcn_fg = construct_RGCN_mol_graph_from_smiles(smiles, smask=fg_mask_j)
        fg_graphs.append(g_rgcn_fg)

    if return_env==True:
        mol=Chem.MolFromSmiles(smiles)
        env=[find_env_length_2(mol,ids) for ids in fg_masks]
        return fg_graphs, fg_smis, fg_masks, env
    return fg_graphs, fg_smis, fg_masks