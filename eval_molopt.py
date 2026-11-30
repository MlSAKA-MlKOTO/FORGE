import sys
import pandas as pd
import os
# os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"

sys.path.append('./train')
model_path='./models/qwen/qwenatom+stage1_final_trainv1+stage2_clean_trainv5+stage2_sme_multiturn_train'

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer,AutoModelForCausalLM
import os

model = LLM(model_path,skip_tokenizer_init=True,gpu_memory_utilization=0.4)
test_set=pd.read_json(f'./sme_data/single_opt_test3.json')

for turn in range(5):

    from train.qwen3_mol_tokenizer import Qwen3MolTokenizer
    try:
        tokenizer=AutoTokenizer.from_pretrained(model_path)
    except:
        tokenizer=Qwen3MolTokenizer.from_pretrained(model_path)

    from vllm.inputs import TokenInputs,TokensPrompt
    sampling_params = SamplingParams(temperature=0.3, top_p=0.95,max_tokens=1024,n=1,min_tokens=512,seed=turn)
    input_ids=[]
    for example in test_set.iloc:
        q=example['instruction']#.replace('<start_smiles>',"'").replace('<end_smiles>',"'")
        i=example['input']#.replace('<start_smiles>',"'").replace('<end_smiles>',"'")
        a=''
        PROMPT="You are a chemist, you should think like a human expert and answer the question"
        instruction = tokenizer(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n".format(PROMPT,q+i) ,
                add_special_tokens=False,
            )['input_ids']
        # a=t['output'].split(':')[0]
        # input_ids.append(TokenInputs(prompt_token_ids=tokenizer.encode(template.format(q=t['instruction'],i=t['input'],a=a))))#.replace('<mol>',"'").replace('</mol>',"'")))
        input_ids.append(TokensPrompt(prompt_token_ids=instruction))

    output = model.generate(input_ids,sampling_params=sampling_params)

    import re
    import rdkit
    from rdkit import Chem
    def get_res_smi(txt):
        return re.findall('Result: <start_smiles>(.*?)<end_smiles>',txt)
    # def get_res_smi(txt):
    #     return re.findall('<start_smiles>(.*?)<end_smiles>',txt)
    def get_ins_smi(txt):
        return re.findall('<start_smiles>(.*?)<end_smiles>',txt)

    # def get_res_smi(txt):
    #     return re.findall('"(.*?)"',txt)
    # def get_ins_smi(txt):
    #     return re.findall('"(.*?)"',txt)

    def get_sim(txt):
        return re.findall('Similarity:(.*?);',txt)
    def get_property(txt):
        return re.findall("'(.*?)': (.*?)\n",txt)

    from rdkit import DataStructs
    from rdkit.Chem import AllChem
    from rdkit import Chem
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

    import numpy as np
    import pandas as pd
    import pickle as pkl
    import re
    sys.path.append('./smep')
    from opt_mol_all_pred import SME_pred_for_mols
    prompt_molopt=pd.read_csv('./repos/Prompt-MolOpt/result/Prompt_MolOpt_ADMET_result_all_pred.csv')
    ORGANIC_SUBSET = {'B', 'C', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I'}                                                                                                     
                                                                                                                                                                            
    def _strip_isotope(match):                                                                                                                                                
        content = match.group(1)                              
        if content == '*':            # 保留 [1*]、[2*] 这类 dummy 标号                                                                                                       
            return match.group(0)                                                                                                                                             
        if content in ORGANIC_SUBSET:                                                                                                                                         
            return content                                                                                                                                                    
        return f'[{content}]'                                 

    def clean_smiles(smi):                                                                                                                                                    
        return re.sub(r'\[\d+(.*?)\]', _strip_isotope, smi)

    prompt_molopt['src smi']=prompt_molopt['src smi'].apply(clean_smiles)



    all_records = []

    keys = [
        'ESOL',
        'BBBP',
        'hERG',
        'lipop',
        'Mutagenicity'
    ]

    # ---------------------------------------------------------
    # 1. Load hyperparameters once
    # ---------------------------------------------------------

    hyperparameters = {}

    for k in keys:
        with open(f'./repos/Prompt-MolOpt/result/hyperparameter_{k}.pkl', 'rb') as f:
            hyperparameters[k] = pkl.load(f)


    # ---------------------------------------------------------
    # 2. Parse model outputs once
    # ---------------------------------------------------------

    parsed_outputs = {}

    for i, o in enumerate(output):

        record = {
            'idx': i,
            'input_smi': None,
            'output_smi': None,
            'similarity': None,
            'property': None,
            'raw_text': None,
            'status': 'error',
            'error': None,
        }

        try:
            txt = tokenizer.decode(
                o.outputs[0].token_ids
            ).replace('<smi>', '')

            record['raw_text'] = txt

            oss = get_res_smi(txt)

            input_smi = get_ins_smi(
                test_set.iloc[i]['instruction']
            )[0]

            record['input_smi'] = input_smi
            record['property'] = test_set.iloc[i]['property']

            ss = [
                compute_similarity(input_smi, os)
                for os in oss
            ]

            record['all_output_smis'] = oss
            record['all_similarities'] = ss

            if len(oss) == 0:
                record['status'] = 'no_output'
                parsed_outputs[i] = record
                continue

            # 不在这里做 constraint filtering
            # 因为后面要同时分析 0.0 / 0.4 / 0.6
            record['status'] = 'parsed'

        except Exception as e:
            record['status'] = 'error'
            record['error'] = repr(e)

        parsed_outputs[i] = record

    for sim_constraint in [0.0, 0.4, 0.6]:

        for i, record in parsed_outputs.items():

            if record['status'] != 'parsed':
                continue

            input_smi = record['input_smi']
            property_name = record['property']

            oss = record['all_output_smis']
            ss = record['all_similarities']

            # 满足 similarity constraint 的 candidate
            valid_candidates = [
                (smi, sim)
                for smi, sim in zip(oss, ss)
                if sim > sim_constraint
            ]

            if len(valid_candidates) == 0:
                all_records.append({
                    'sim_constraint': sim_constraint,
                    'idx': i,
                    'property': property_name,
                    'input_smi': input_smi,
                    'output_smi': None,
                    'similarity': None,
                    'status': 'no_candidate',
                    'input_pred': None,
                    'output_pred': None,
                    'success': False,
                    'error': None,
                })
                continue

            # 保持你原来的逻辑：取最后一个
            output_smi, similarity = valid_candidates[-1]

            all_records.append({
                'sim_constraint': sim_constraint,
                'idx': i,
                'property': property_name,
                'input_smi': input_smi,
                'output_smi': output_smi,
                'similarity': similarity,
                'status': 'candidate_selected',
                'input_pred': None,
                'output_pred': None,
                'success': None,
                'error': None,
            })
    df_all = pd.DataFrame(all_records)

    for k in keys:

        mask = (
            (df_all['property'] == k) &
            (df_all['status'] == 'candidate_selected')
        )

        sub_df = df_all.loc[mask].copy()

        if len(sub_df) == 0:
            continue

        # --------------------------------------------
        # input prediction
        # --------------------------------------------

        sub_pm = prompt_molopt[
            prompt_molopt['task name'] == k
        ]

        p_inputs = np.array([
            sub_pm[
                sub_pm['src smi'] == clean_smiles(input_smi)
            ][f'src pred {k}'].iloc[0]
            for input_smi in sub_df['input_smi']
        ])

        # --------------------------------------------
        # output prediction
        # --------------------------------------------

        hp = hyperparameters[k]

        p_outputs = SME_pred_for_mols(
            smis=sub_df['output_smi'].tolist(),
            model_name=k,
            rgcn_hidden_feats=hp['rgcn_hidden_feats'],
            ffn_hidden_feats=hp['ffn_hidden_feats'],
            lr=hp['lr'],
            classification=hp['classification'],
            batch_size=10000
        )

        df_all.loc[sub_df.index, 'input_pred'] = p_inputs
        df_all.loc[sub_df.index, 'output_pred'] = np.asarray(
            p_outputs
        )

    df_all.to_csv(os.path.join('molopt_results',model_path.split('/')[-1]+str(turn)+'.csv'))