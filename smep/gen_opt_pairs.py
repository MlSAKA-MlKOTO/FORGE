import os
from my_opt_mol_pair_generator import sub_data_filter, sme_mol_opt
from gen_fragdb import SME_opt_sub_detect
import pandas as pd
import pickle as pkl
from rdkit import Chem
from rdkit import RDLogger
from multiprocessing import Pool
import tqdm
RDLogger.DisableLog('rdApp.*')
import re
import torch
from model import RGCN
import random
# random.seed(42)
import os
from multiprocessing import cpu_count

cpu_num = cpu_count() # 自动获取最大核心数目
os.environ ['OMP_NUM_THREADS'] = str(cpu_num)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_num)
os.environ ['MKL_NUM_THREADS'] = str(cpu_num)
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_num)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_num)
torch.set_num_threads(cpu_num)
# mode = 'higher'
# model_name = 'BBBP'
modes=['higher','lower','higher','higher','lower']
model_names=['lipop','hERG','ESOL','BBBP','Mutagenicity']
batch_size = 4096
for mode, model_name in zip(modes, model_names):
    sub_data = pd.read_csv(f'../sme_data/sme_opt_detect_{model_name}_filtered.csv')
    output_path=f'../sme_data/results_{model_name}_{mode}_minmax.pickle'
    n_cores=cpu_num
    default_args = {
        'device': "cpu",
        'node_data_field': 'node',
        'edge_data_field': 'edge',
        'substructure_mask': 'smask',
        # model parameter
        'num_epochs': 500,
        'patience': 30,
        'batch_size': 8,
        'mode': 'higher',
        'rgcn_node_feats': 40,
        'classification': False,
        'rgcn_hidden_feats': [64, 64, 64],
        'ffn_hidden_feats': 128,
        'rgcn_drop_out': 0,
        'ffn_drop_out': 0,
        'lr': 0.0003,
        'loop': True,
        'task_name': None,# task name (model name)
    }

    def load_model(model_name, rgcn_hidden_feats, lr,ffn_hidden_feats,classification):
        args = default_args.copy()
        args['classification'] = classification
        args['rgcn_hidden_feats'] = rgcn_hidden_feats
        args['ffn_hidden_feats'] = ffn_hidden_feats
        args['lr'] = lr
        # task name (model name)
        args['task_name'] = model_name  # change
        models=[]
        for seed in range(1,11):
            model = RGCN(**args)
            state_dict = torch.load('../Prompt-MolOpt/checkpoints/sme/{}_{}_early_stop.pth'.format(model_name,seed),map_location=torch.device('cpu'))
            t=state_dict['model_state_dict']
            try:
                for i in range(4):
                    t[f'rgcn_gnn_layers.{i}.graph_conv_layer.linear_r.W']=t[f'rgcn_gnn_layers.{i}.graph_conv_layer.weight']
                    t[f'rgcn_gnn_layers.{i}.graph_conv_layer.linear_r.coeff']=torch.eye(65)
            except:
                pass
            model.load_state_dict(t,strict=False)
            models.append(model)
        return models

    def canonical_smi(smiles):
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        
        Chem.SanitizeMol(mol)
        Chem.RemoveHs(mol)
        atoms_marked_zero = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomMapNum() == 0]
        cleaned_smiles = re.sub(r'\:\d+\]', ']', smiles)
        mol = Chem.MolFromSmiles(cleaned_smiles)
        cleaned_smiles = Chem.MolToSmiles(mol,canonical=False)
        return cleaned_smiles, atoms_marked_zero

    def opt_mol(to_change):
        opt_sub_smi, weights = sub_data_filter(sub_data=sub_data,**to_change,mode=mode)
        origin_smi, sub_change, optimized_mol_smi = sme_mol_opt(opt_sub_smi=opt_sub_smi,sub_num=1,weights=weights, **to_change) 
        smi = None
        if len(optimized_mol_smi)>0:
            smi, atom_idx = canonical_smi(optimized_mol_smi[0])
        return {'input':to_change['smiles'],'input_value':to_change['pred'] ,'sub_change':sub_change,'output':smi,
                'smask_idx':to_change['smask_idx'],'attri_dic':to_change['attri_dic']}
        

    # load model hyperparameter, if Mutagenicity, use BBBP config

    with open('../Prompt-MolOpt/result/hyperparameter_{}.pkl'.format(model_name), 'rb') as f:
        hyperparameter = pkl.load(f)

    smiles_file='../sme_data/smiles-molecules-chembl/train.csv'
    data = pd.read_csv(smiles_file)
    indices=random.sample(range(len(data)), 100000)  # Limit to 100k smiles for testing
    smiles=data['smiles'][indices].tolist()  # Limit to 100k smiles for testing
    results = []
    opt_times = 6
    models=load_model(model_name=model_name,rgcn_hidden_feats=hyperparameter['rgcn_hidden_feats'],
            ffn_hidden_feats=hyperparameter['ffn_hidden_feats'],
            lr=hyperparameter['lr'], classification=hyperparameter['classification'])

    for i in tqdm.trange(0,len(smiles),batch_size):
        batch_smiles=smiles[i:i+batch_size]
        filtered_smiles = []
        for smi in batch_smiles:    
            smis=smi.split('.')
            s= max(smis, key=len)
            # if not ((len(s)==2 and min([len(ss) for ss in s])<5) or len(s)==1) or len(smi)>100:
            if '.' in s or len(smi)>100:
                continue
            # smi=Chem.MolToSmiles(Chem.MolFromSmiles(smi),isomericSmiles=False)
            m=Chem.MolFromSmiles(s)
            if m is None:
                continue
            smi=Chem.MolToSmiles(m,canonical=False)
            filtered_smiles.append(smi)
        batch_smiles=filtered_smiles.copy()
        temp_results = []

        for i in range(opt_times):
            temp_results.append({})
            groups = SME_opt_sub_detect(models=models,smiles=filtered_smiles,filter=False)
            if groups is None:
                break
            to_changes = []
            for group_name, group_df in groups:
                pred=group_df.iloc[0]['attri_mean']
                temp_df=group_df[1:].sort_values(by=['attri_mean'], ascending=(mode=='higher'), inplace=False)
                attri_dic={mask:attri_mean for mask,attri_mean in zip(temp_df['smask_idx'],temp_df['attri_mean'])}
                temp_df = temp_df[temp_df['sub_connect_num']<=2]
                temp_df = temp_df[(temp_df['change_atom_rate']<=0.35) 
                                        | ((temp_df['sub_atom_num']<=6) & (temp_df['change_atom_rate']<=0.5))
                                        | (temp_df['change_atom_rate']==1)]
                if len(temp_df)>0:
                    

                    dic=temp_df.iloc[0].to_dict()
                    dic['pred']=pred
                    dic['sub_to_change_value']=dic['attri_mean']
                    dic['rm_sub_smi']=dic['sub_smi']
                    dic['rm_atom_idx']=dic['smask_idx']
                    dic['origin_smi']=dic['smiles']
                    dic['attri_dic']=attri_dic
                    to_changes.append(dic)
                else:
                    print('SMILES sub detect failed: ',group_df.iloc[0]['smiles'])

            with Pool(n_cores) as p:
                map_results = p.map(opt_mol, to_changes)
            filtered_smiles = []
            for result in map_results:
                # TODO: it seems could seperate the result to different layers
                if result['output'] is not None:
                    temp_results[i][result['input']]=result
                    filtered_smiles.append(result['output'])

        for smi in batch_smiles:
            single_results = []
            for i in range(opt_times):
                try:
                    if smi in temp_results[i]:
                        single_results.append(temp_results[i][smi])
                        smi=temp_results[i][smi]['output']
                except:
                    pass
            results.append(single_results)

    with open(output_path,'wb') as f:
        pkl.dump(results,f)
    # import json
    # json.dump(results, open(output_path, 'w'))