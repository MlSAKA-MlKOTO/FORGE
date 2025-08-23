import random
import sys
import pandas as pd
from rdkit.Chem import rdmolops
import torch
from model import RGCN
import pickle as pkl
import build_data
import itertools
from rdkit import Chem
from build_data import build_mol_graph_for_one_mol, construct_RGCN_mol_graph_from_smiles
from typing import List
import dgl
import tqdm
from multiprocessing import Pool
# from concurrent.futures import ProcessPoolExecutor
import os
import warnings
warnings.filterwarnings("ignore")
# graph show have
# ndata: node, smask
# edata: edge
MAX_ATOM_NUM = 64

def cal_attri(pred_list):
    mol_pred = pred_list[0]*torch.ones_like(pred_list)
    mol_pred[1:] -= pred_list[1:]
    return mol_pred


def return_atom_num(smi):
    try:
        sub_mol_atom_num = Chem.MolFromSmarts(smi).GetNumAtoms()
        vir_atom_num = str(smi).count("*")
        return sub_mol_atom_num - vir_atom_num
    except:
        return 10000

def turn_batched_graph_to_one(mol_g_list: List[dgl.DGLGraph]):
    smask=torch.stack([g.ndata['smask'] for g in mol_g_list]).T
    g=mol_g_list[0]
    del g.ndata['smask']
    return (g,smask)

def preprocess(smi):
    """
    return a tuple of (graph,smask,dupsmiles,sub_smi_list,smask_idx_list,env)
    """
    try:
        mol=Chem.MolFromSmiles(smi)
        if mol.GetNumAtoms()>MAX_ATOM_NUM:
            # print('{} has more than {} atoms, too long and skip.'.format(smi,MAX_ATOM_NUM))
            return None
        if smi.count('.')>=1:
            # print('{} has more than 1 molecule, skip.'.format(smi))
            smis=smi.split('.')
            maxlen_smi= max(smis, key=len)
            mol=Chem.MolFromSmiles(maxlen_smi)
            # return None
        # smi1=Chem.MolToSmiles(mol, isomericSmiles=False)
        smi1=Chem.MolToSmiles(mol,canonical=False)
        mol_g_list, sub_smi_list, smask_idx_list, env = build_mol_graph_for_one_mol(smi1,return_env=True)
        if len(mol_g_list)==1:
            print('{} mol graph build failed.'.format(smi))
            return None
        return [*turn_batched_graph_to_one(mol_g_list),[smi]*len(sub_smi_list), sub_smi_list, smask_idx_list, env]
    except:
        # print('{} mol graph build failed.'.format(smi))
        return None

def save_preprocess(smiles,batch_size=4096,savefolder='./preprocess/',max_workers=24):
    os.makedirs(savefolder,exist_ok=True)
    with Pool(max_workers) as executor:
        for i in tqdm.trange(0,len(smiles),batch_size):
            processed=executor.map(preprocess,smiles[i:i+batch_size])
            # processed=[preprocess(smi) for smi in smiles[i:i+batch_size]]
            processed=[i for i in processed if i is not None]
            pkl.dump(processed,open(os.path.join(savefolder,'{}.pkl'.format(i)),'wb'))


# def postprocess(sme_opt_detect,smi):
#     single_detect = sme_opt_detect[sme_opt_detect['smiles'] != smi]
#     single_detect.sort_values(by=['attri_per_atom'], ascending=(mode == 'higher'), inplace=True)
#     if single_detect.empty:
#         return None
#     else:
#         return (single_detect.iloc[0].to_dict())

default_args = {
    'device': "cuda",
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

def SME_opt_sub_detect_from_processed(processed, model_name, rgcn_hidden_feats=[64, 64, 64], ffn_hidden_feats=128,
                                  lr=0.0003, classification=False,max_workers=16):
    torch.cuda.empty_cache()
    args = default_args.copy()
    args['classification'] = classification
    args['rgcn_hidden_feats'] = rgcn_hidden_feats
    args['ffn_hidden_feats'] = ffn_hidden_feats
    # task name (model name)
    args['task_name'] = model_name  # change

    for key in save_infos.keys():
        save_infos[key] = []
    sme_opt_detect = save_infos.copy()
    # processed=[]
    # for smi in smiles:
    #     processed.append(preprocess(smi))
    processed=[i for i in processed if i is not None]
    graphs,smasks,dupsmiles,sub_smi_list,smask_idx_list,env=zip(*processed)
    for smi in dupsmiles:
        sme_opt_detect['smiles'].extend(smi)
    for sub_smi in sub_smi_list:
        sme_opt_detect['sub_smi'].extend(sub_smi)
    for smask_idx in smask_idx_list:
        sme_opt_detect['smask_idx'].extend(smask_idx)
    for e in env:
        sme_opt_detect['env'].extend(e)

    # graphs,smasks=zip(*graphs_smasks)
    smask_ids=list(itertools.accumulate([smask.shape[1] for smask in smasks],initial=0))
    graphs = dgl.batch(graphs)
    attri_pred = []
    with torch.no_grad():
        for seed in range(1,11):
            torch.cuda.empty_cache()
            model = RGCN(**args)
            model.eval()
            state_dict = torch.load('../Prompt-MolOpt/checkpoints/sme/{}_{}_early_stop.pth'.format(model_name,seed))
            t=state_dict['model_state_dict']
            t['rgcn_gnn_layers.0.graph_conv_layer.linear_r.W']=t['rgcn_gnn_layers.0.graph_conv_layer.weight']
            t['rgcn_gnn_layers.1.graph_conv_layer.linear_r.W']=t['rgcn_gnn_layers.1.graph_conv_layer.weight']
            t['rgcn_gnn_layers.0.graph_conv_layer.linear_r.coeff']=torch.eye(65)
            t['rgcn_gnn_layers.1.graph_conv_layer.linear_r.coeff']=torch.eye(65)
            model.load_state_dict(t,strict=False)
            y_pred,weight = model(graphs,smasks)
            y_pred=y_pred.cpu()
            y_pred_split=torch.cat([cal_attri(y_pred[smask_ids[i-1]:smask_ids[i]]) for i in range(1,len(smask_ids))])
            attri_pred.append(y_pred_split)
    attri_pred=torch.stack(attri_pred)
    attri_mean = attri_pred.mean(dim=0)
    attri_std = attri_pred.std(dim=0)
    # for i in range(1,len(smask_ids)):
    sme_opt_detect['attri_mean'].extend(attri_mean.tolist())
    sme_opt_detect['attri_std'].extend(attri_std.tolist())
    
    
    sub_atom_nums=[]
    for smask in smasks:
        sub_atom_num=(smask==0).sum(dim=0)
        sub_atom_num[0]=smask.shape[0]
        sub_atom_nums.append(sub_atom_num)

    change_atom_rate= lambda sub_atom_num:(sub_atom_num/sub_atom_num[0])
    sme_opt_detect['change_atom_rate']=torch.cat([change_atom_rate(sub_atom_num) for sub_atom_num in sub_atom_nums]).reshape(-1).tolist()
    sub_connect_num = [sub_smi.count('*') for sub_smi in sme_opt_detect['sub_smi']]
    sme_opt_detect['sub_connect_num'] = sub_connect_num
    sub_atom_nums = torch.cat(sub_atom_nums)
    sme_opt_detect['attri_per_atom'] = (attri_mean/sub_atom_nums).tolist()
    sme_opt_detect['sub_atom_num'] = sub_atom_nums.tolist()


    sme_opt_detect=pd.DataFrame(sme_opt_detect)
    # sme_opt_detect=sme_opt_detect[abs(sme_opt_detect['attri_mean']) > abs(sme_opt_detect['attri_std'])]
    # sme_opt_detect = sme_opt_detect[sme_opt_detect['sub_connect_num']<=2]
    sme_opt_detect = sme_opt_detect[(sme_opt_detect['change_atom_rate']<=0.5) | (sme_opt_detect['sub_atom_num']<=8)]
    # sme_opt_detect.drop_duplicates(subset=['sub_smi', 'attri_mean'], inplace=True, keep='first')
    return sme_opt_detect


def SME_opt_sub_detect(smiles,models,max_workers=24,filter=True):
    for key in save_infos.keys():
        save_infos[key] = []
    sme_opt_detect = save_infos.copy()

    with Pool(max_workers) as executor:
        processed=executor.map(preprocess,smiles)

    # processed=[]
    # for smi in smiles:
    #     processed.append(preprocess(smi))
    processed=[i for i in processed if i is not None]
    if len(processed)==0:
        return None
    graphs,smasks,dupsmiles,sub_smi_list,smask_idx_list,env=zip(*processed)
    for smi in dupsmiles:
        sme_opt_detect['smiles'].extend(smi)
    for sub_smi in sub_smi_list:
        sme_opt_detect['sub_smi'].extend(sub_smi)
    for smask_idx in smask_idx_list:
        sme_opt_detect['smask_idx'].extend(smask_idx)
    for e in env:
        sme_opt_detect['env'].extend(e)

    # graphs,smasks=zip(*graphs_smasks)
    smask_ids=list(itertools.accumulate([smask.shape[1] for smask in smasks],initial=0))
    graphs = dgl.batch(graphs)
    attri_pred = []
    with torch.no_grad():
        for model in models:
            torch.cuda.empty_cache()
            model.eval()
            y_pred,weight = model(graphs,smasks)
            y_pred=y_pred.cpu()
            y_pred_split=torch.cat([cal_attri(y_pred[smask_ids[i-1]:smask_ids[i]]) for i in range(1,len(smask_ids))])
            attri_pred.append(y_pred_split)
    attri_pred=torch.stack(attri_pred)
    attri_mean = attri_pred.mean(dim=0)
    attri_std = attri_pred.std(dim=0)
    # for i in range(1,len(smask_ids)):
    sme_opt_detect['attri_mean'].extend(attri_mean.tolist())
    sme_opt_detect['attri_std'].extend(attri_std.tolist())
    
    
    sub_atom_nums=[]
    for smask in smasks:
        sub_atom_num=(smask==0).sum(dim=0)
        sub_atom_num[0]=smask.shape[0]
        sub_atom_nums.append(sub_atom_num)

    change_atom_rate= lambda sub_atom_num:(sub_atom_num/sub_atom_num[0])
    sme_opt_detect['change_atom_rate']=torch.cat([change_atom_rate(sub_atom_num) for sub_atom_num in sub_atom_nums]).reshape(-1).tolist()
    sub_connect_num = [sub_smi.count('*') for sub_smi in sme_opt_detect['sub_smi']]
    sme_opt_detect['sub_connect_num'] = sub_connect_num
    sub_atom_nums = torch.cat(sub_atom_nums)
    sme_opt_detect['attri_per_atom'] = (attri_mean/sub_atom_nums).tolist()
    sme_opt_detect['sub_atom_num'] = sub_atom_nums.tolist()

    sme_opt_detect=pd.DataFrame(sme_opt_detect)
    # sme_opt_detect=sme_opt_detect[abs(sme_opt_detect['attri_mean']) > abs(sme_opt_detect['attri_std'])]
    if filter:
        sme_opt_detect = sme_opt_detect[sme_opt_detect['sub_connect_num']<=2]
        sme_opt_detect = sme_opt_detect[(sme_opt_detect['change_atom_rate']<=0.35) 
                                        | ((sme_opt_detect['sub_atom_num']<=6) & (sme_opt_detect['change_atom_rate']<=0.5))
                                        | (sme_opt_detect['change_atom_rate']==1)]
    else:
        sme_opt_detect = sme_opt_detect[(sme_opt_detect['change_atom_rate']<=0.6) | ((sme_opt_detect['sub_atom_num']<=6) & (sme_opt_detect['change_atom_rate']<=0.75))]
    sme_opt_detect.drop_duplicates(subset=['sub_smi', 'attri_mean'], inplace=True, keep='first')

    grouped = sme_opt_detect.groupby('smiles')
    return grouped

def SME_property_predictor(smiles,models,max_workers=16,filter=True):
    graphs=[construct_RGCN_mol_graph_from_smiles(smi,[]) for smi in smiles]
    smasks=[g.ndata['smask'] for g in graphs]
    graphs = dgl.batch(graphs)
    attri_pred = []
    def cal_attri(model,graphs,smasks):
        model.eval()
        y_pred,weight = model(graphs,smasks)
        return y_pred.cpu()
    with torch.no_grad():
        with Pool(max_workers) as executor:
            y_preds=list(executor.starmapp(cal_attri,[(model,graphs,smasks) for model in models]))
    return y_preds
if __name__ == '__main__':
    # import time
    # a=time.time()
    
    # # since the mode is higher(to improve the logS), we will use SME to detected the most  
    smiles=pd.read_csv('../sme_data/smiles-molecules-chembl/train.csv')['smiles']
    smiles.drop_duplicates(inplace=True)
    smiles=smiles.tolist()


    # batch_size=10
    # sme_opt_detects=pd.DataFrame()
    # for i in tqdm.trange(0,len(smiles),batch_size):
    #     sme_opt_detect,results = SME_opt_sub_detect(smiles=smiles[i:i+batch_size], model_name=model_name,
    #                         rgcn_hidden_feats=hyperparameter['rgcn_hidden_feats'],
    #                         ffn_hidden_feats=hyperparameter['ffn_hidden_feats'],
    #                         lr=hyperparameter['lr'], classification=hyperparameter['classification'], mode=mode)

    #     sme_opt_detects=pd.concat([sme_opt_detects,sme_opt_detect])

    # save_preprocess(smiles,batch_size=4096,savefolder='../sme_data/preprocess',max_workers=24)

    # model_name = 'hERG'
    # with open('../Prompt-MolOpt/result/hyperparameter_{}.pkl'.format(model_name), 'rb') as f:
    #     hyperparameter = pkl.load(f)
    # sme_opt_detects=pd.DataFrame()
    # preprocessed_path = '../sme_data/preprocess'
    # for preprocessed in tqdm.tqdm(os.listdir(preprocessed_path)):
    #     preprocessed=pkl.load(open(os.path.join(preprocessed_path,preprocessed),'rb'))
    #     sme_opt_detect = SME_opt_sub_detect_from_processed(preprocessed, model_name=model_name,
    #             rgcn_hidden_feats=hyperparameter['rgcn_hidden_feats'],
    #             ffn_hidden_feats=hyperparameter['ffn_hidden_feats'],
    #             lr=hyperparameter['lr'], classification=hyperparameter['classification'])
    #     sme_opt_detects=pd.concat([sme_opt_detects,sme_opt_detect])
    # sme_opt_detects.to_csv(f'../sme_data/sme_opt_detect_{model_name}.csv',index=False)

    # model_name = 'BBBP'
    model_names = ['ESOL']
    for model_name in model_names:
        with open('../Prompt-MolOpt/result/hyperparameter_{}.pkl'.format(model_name), 'rb') as f:
            hyperparameter = pkl.load(f)
        sme_opt_detects=pd.DataFrame()
        preprocessed_path = '../sme_data/preprocess'
        for preprocessed in tqdm.tqdm(os.listdir(preprocessed_path)):
            preprocessed=pkl.load(open(os.path.join(preprocessed_path,preprocessed),'rb'))
            sme_opt_detect = SME_opt_sub_detect_from_processed(preprocessed, model_name=model_name,
                    rgcn_hidden_feats=hyperparameter['rgcn_hidden_feats'],
                    ffn_hidden_feats=hyperparameter['ffn_hidden_feats'],
                    lr=hyperparameter['lr'], classification=hyperparameter['classification'])
            sme_opt_detects=pd.concat([sme_opt_detects,sme_opt_detect])
        sme_opt_detects.to_csv(f'../sme_data/sme_opt_detect_{model_name}.csv',index=False)

    # model_name = 'hERG'
    # with open('/home/v-qingczhang/workspace/Prompt-MolOpt/result/hyperparameter_{}.pkl'.format(model_name), 'rb') as f:
    #     hyperparameter = pkl.load(f)
    # sme_opt_detects=pd.DataFrame()
    # preprocessed_path = '/home/v-qingczhang/workspace/preprocess'
    # for preprocessed in tqdm.tqdm(os.listdir(preprocessed_path)):
    #     preprocessed=pkl.load(open(os.path.join(preprocessed_path,preprocessed),'rb'))
    #     sme_opt_detect = SME_opt_sub_detect_from_processed(preprocessed, model_name=model_name,
    #             rgcn_hidden_feats=hyperparameter['rgcn_hidden_feats'],
    #             ffn_hidden_feats=hyperparameter['ffn_hidden_feats'],
    #             lr=hyperparameter['lr'], classification=hyperparameter['classification'])
    #     sme_opt_detects=pd.concat([sme_opt_detects,sme_opt_detect])
    # sme_opt_detects.to_csv(f'/home/v-qingczhang/workspace/sme_opt_detect_{model_name}.csv',index=False)



