from transformers import AutoModelForCausalLM
import sys
sys.path.append('/home/v-qingczhang/workspace/sme_opt_utils/train')
from train.tokenizer import NlmLlama3Tokenizer
model_path='/home/v-qingczhang/containers/v-qingczhang/model/subchange/'

tokenizer=NlmLlama3Tokenizer.from_pretrained(model_path)
from vllm import LLM, SamplingParams
model = LLM(model_path,tokenizer='hf-internal-testing/llama-tokenizer',gpu_memory_utilization=0.5,trust_remote_code=True,enable_prefix_caching=True)
model.set_tokenizer(tokenizer)
import pandas as pd
train_data=pd.read_csv('/home/v-qingczhang/workspace/Prompt-MolOpt/data/origin_data/Prompt_MolOpt_train_val_ADMET.csv')
keys={
 'BBBP Mutagenicity',
 'ESOL hERG',
 'Mutagenicity BBBP',
 'Mutagenicity hERG',
 'hERG ESOL',
 'hERG Mutagenicity',
}
train_data[train_data['task_name'].isin(keys)]

inst_data=train_data[train_data['task_name'].isin(keys)][:1000]
template = 'Instruction: {q}\n\n\nResponse: {a}'
question='How to change {smi1} to {smi2}'
sampling_params = SamplingParams(temperature=0, top_p=1,max_tokens=1024,stop_token_ids=[tokenizer.eos_token_id,128009],n=5,use_beam_search=True)

formated_data=[]
input_ids=[]

smi=lambda x: f'<mol>{x}</mol>'
list_smi=lambda x: ''.join(['\n'+smi(i) for i in x])
modf_smi=lambda x: ' to '.join([smi(i) for i in x.split('->')])

for i in range(len(inst_data)):
    row=inst_data.iloc[i]
    d = {
        'task_name': row['task_name'],
        'src_smi': row['src_smi'],
        'tgt_smi': row['tgt_smi']
    }
    q=question.format(smi1=smi(row['src_smi']),smi2=smi(row['tgt_smi']))
    a=''
    input_ids.append(template.format(q=q,a=a))
    formated_data.append(d)
batched_outputs =[]
for i in range(0, len(input_ids), 1024):
    batch = input_ids[i:i+1024]
    batched_outputs.extend(model.generate(batch,sampling_params))

# output = model.generate(prompt_token_ids=input_ids,sampling_params=sampling_params)
for i in range(len(inst_data)):
    formated_data[i]['model_output']=batched_outputs[i].outputs[0].text.replace('<m>','')
import json
json.dump(formated_data,open('multi_property_extract.json','w'))