
import sys
import json
import os
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"
sys.path.append('./train')
model_path='/data/qingczhang/molecule/SME/models/qwen/qwen+stage2_smeoriginfrag_train'
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer,AutoModelForCausalLM
import os
import re
import rdkit
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem
from rdkit import Chem
import numpy as np
import pandas as pd
from smep.opt_mol_all_pred import SME_pred_for_mols
import pickle as pkl
from train.qwen3_mol_tokenizer import Qwen3MolTokenizer

from vllm.inputs import TokenInputs,TokensPrompt


def compute_similarity(smiles1, smiles2):
    try:
        mol1 = Chem.MolFromSmiles(smiles1)
        mol2 = Chem.MolFromSmiles(smiles2)
        if mol1 is None or mol2 is None:
            return -1
        fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2)
        fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2)
        return DataStructs.TanimotoSimilarity(fp1, fp2)
    except:
        return -1
    
def get_res_smi(txt):
    return re.findall('Result: <start_smiles>(.*?)<end_smiles>',txt)
def get_ins_smi(txt):
    return re.findall('<start_smiles>(.*?)<end_smiles>',txt)
def get_sim(txt):
    return re.findall('Similarity:(.*?);',txt)
def get_property(txt):
    return re.findall("'(.*?)': (.*?)\n",txt)


tokenizer=Qwen3MolTokenizer.from_pretrained(model_path)
# tokenizer=AutoTokenizer.from_pretrained(model_path)
model = LLM(model_path,skip_tokenizer_init=True,gpu_memory_utilization=0.5)

keys=[
    ('ESOL',0.5),
    ('BBBP',0.2),
    ('hERG',-0.2),
    ('lipop',0.5),
    ('Mutagenicity',-0.2),
]
test_set=json.load(open(f'./sme_data/single_opt_test2.json','r'))
df=pd.DataFrame(test_set)
task_counts={}
for k in keys:
    task_counts[k[0]]=(df['properties']=={k[0]:k[1]}).sum()


sampling_params = SamplingParams(temperature=0, top_p=0.9,max_tokens=4096,stop_token_ids=tokenizer.encode('</s>'),n=1)
input_ids=[]
for example in test_set:
    q=example['instruction'].replace('[START_I_SMILES]','"').replace('[END_I_SMILES]','"')
    i=example['input'].replace('[START_I_SMILES]','"').replace('[END_I_SMILES]','"')
    a=''
    PROMPT="You are a chemist, you should think like a human expert and answer the question"
    instruction = tokenizer(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n".format(PROMPT,q+'\n'+i) ,
            add_special_tokens=False,
        )['input_ids']

    input_ids.append(TokensPrompt(prompt_token_ids=instruction))

output = model.generate(input_ids,sampling_params=sampling_params)

# minimum

res=[]
for sim_restrict in [0.6,0.4,0.0]:
# sim_restrict=0.4


    output_smis=[]
    input_smis=[]
    properties=[]
    ppt_values=[]
    sims=[]
    for i,o in enumerate(output):
        try:
            txt=tokenizer.decode(o.outputs[0].token_ids).replace('<smi>','')
            oss=get_res_smi(txt)
            input_smi=get_ins_smi(test_set[i]['instruction'])[0]
            ss=[compute_similarity(input_smi,os) for os in oss]
            oss=[oss[j] for j in range(len(oss)) if ss[j]>sim_restrict]
            
            ss=[s for s in ss if s>sim_restrict]
            assert len(oss)>0
            assert len(ss)>0
            output_smis.append(oss[-1])
            sims.append(ss[-1])
            input_smis.append(input_smi)
            properties.append(test_set[i]['properties'])
        except:
            pass
    # Create a DataFrame from the inputs and outputs lists
    data = {'inputs': input_smis, 'outputs': output_smis, 'properties': properties,'sims':sims}
    df = pd.DataFrame(data)



    results={}
    for k in keys:
        sub_df=df[df['properties']=={k[0]:k[1]}]
        model_name = k[0]
        with open('./repos/Prompt-MolOpt/result/hyperparameter_{}.pkl'.format(model_name), 'rb') as f:
            hyperparameter = pkl.load(f)

        p_inputs=SME_pred_for_mols(smis=sub_df['inputs'].to_list(), model_name=model_name, 
                                    rgcn_hidden_feats=hyperparameter['rgcn_hidden_feats'],
                                ffn_hidden_feats=hyperparameter['ffn_hidden_feats'],
                                lr=hyperparameter['lr'], classification=hyperparameter['classification'],batch_size=1000)
        p_outputs=SME_pred_for_mols(smis=sub_df['outputs'].to_list(), model_name=model_name,
                                    rgcn_hidden_feats=hyperparameter['rgcn_hidden_feats'],
                                ffn_hidden_feats=hyperparameter['ffn_hidden_feats'],
                                lr=hyperparameter['lr'], classification=hyperparameter['classification'],batch_size=1000)
        results[k[0]]={'inputs':p_inputs,'outputs':p_outputs}

    r=[]
    for k in keys:
        task=k[0]
        # num_valid = len(sims[task])
        p_outputs=np.array(results[task]['outputs'])
        p_inputs=np.array(results[task]['inputs'])    
        num_valid=len(p_inputs)
        sim=np.array(df[df['properties']=={k[0]:k[1]}]['sims'])
        if task in ['ESOL', 'lipop']:
            num_succeed = sum(((p_outputs - p_inputs)>=0.5) & (sim>=sim_restrict))
        if task in ['Mutagenicity', 'hERG']:
            num_valid = sum(p_inputs>=0.5)
            num_succeed = sum((p_outputs<0.5) & (p_inputs>=0.5) & (sim>=sim_restrict))
        if task in ['BBBP']:
            num_valid = sum(p_inputs<=0.5)
            num_succeed = sum((p_outputs>0.5) & (p_inputs<=0.5) & (sim>=sim_restrict))
        r.append((num_succeed/task_counts[task],num_succeed,num_valid))
    res.append(r)
    print(r)
        # print(f"%.3f"%(num_succeed/num_valid*len(df)/len(test_set)),end='\t')
print(res)
for r in res:
    print('\n')
    for rr in r:
        print(f"%.3f"%rr[0],end='\t')