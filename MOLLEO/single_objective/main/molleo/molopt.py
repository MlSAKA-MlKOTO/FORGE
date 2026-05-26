from transformers import AutoTokenizer, AutoModelForCausalLM
import selfies as sf
from rdkit import Chem
from main.molleo.mol_lm_utils import clean_edits
import re
import pdb
import asyncio
from openai import AsyncOpenAI
client = AsyncOpenAI(
base_url="http://localhost:8000/v1",
api_key="",
)
async def query_LLM_async(model_input, model='/home/qingczhang/workspace/SME/models/qwen/pmo_pretrain/', temperature=0.0):
    """异步版本的 LLM 查询函数"""
    params = {
        "model": model,
        "max_tokens": 1536,
        "temperature": temperature,
        "prompt": model_input
    }
    
    for retry in range(3):
        try:
            # 使用异步方法调用 API
            response = await client.completions.create(**params)
            # 注意：原始代码是 response.choices[0].txt，根据openai v1.0+，应该是 .text
            return response.choices[0].text
        except Exception as e:
            print(f"Attempt {retry+1} failed: {type(e).__name__} {e}")
            if retry < 2:
                await asyncio.sleep(1) # 异步等待1秒后重试
    return None # 所有重试都失败后返回 None

def get_res_smi(txt):
    if txt is None:
        return []
    return re.findall('smiles "(.*?)"', txt)

smi = lambda x: f'"{x}"'


class MolOpt:
    # def __init__(self):
    #     model_path='/home/qingczhang/workspace/SME/models/qwen/pmo_pretrain'
    #     self.tokenizer = AutoTokenizer.from_pretrained(model_path)
    #     self.model = AutoModelForCausalLM.from_pretrained(model_path).cuda()
    #     self.task=None
    async def edit(self, smiles_list, values_list):
        task = self.task
        
        # 1. 首先，准备好所有的 prompts
        prompts = []
        for MOL, v in zip(smiles_list, values_list):
            SMILES = Chem.MolToSmiles(MOL)
            q = f"optimize the property of the smiles {smi(SMILES)} with value {'%.2f'%v}"
            PROMPT = "You are a chemist, you should think like a human expert and answer the question"
            instruction = f"<|im_start|>system\n{PROMPT}<|im_end|>\n<|im_start|>user\n{q}\n<|im_end|>\n<|im_start|>assistant\n"
            prompts.append(instruction)
        if prompts:
            print(f"Sample model input: {prompts[0]}")
        tasks = [query_LLM_async(prompt) for prompt in prompts]
        
        # 3. 使用 asyncio.gather 并行执行所有任务
        print(f"Sending {len(tasks)} requests to LLM in parallel...")
        all_output_txt = await asyncio.gather(*tasks)
        print("All LLM responses received.")
        
        # 4. 所有结果返回后，再统一处理
        editted_molecules = []
        for i, output_txt in enumerate(all_output_txt):
            print(f"--- Processing result for input {i+1} ---")
            print("output_txt:", output_txt)
            try:
                # 提取最后一个匹配的smiles
                output_smiles = get_res_smi(output_txt)
                output_smiles=[smi for smi in output_smiles if '*' not in smi][0]
                print("generated smiles:", output_smiles)
                mol = Chem.MolFromSmiles(output_smiles)
                if mol:
                    editted_molecules.append(mol)
                    print("Added!")
            except (IndexError, TypeError):
                # 如果 get_res_smi 返回空列表或 output_txt 为 None，会触发异常
                print("Failed to extract valid SMILES from response.")
            except Exception as e:
                print(f"An error occurred while processing SMILES: {e}")
                
        return editted_molecules

    # def edit(self, smiles_list, values_list):
    #     task = self.task
    #     editted_molecules = []
    #     for i, p in enumerate(zip(smiles_list, values_list)):
    #         MOL,v=p
    #         SMILES = Chem.MolToSmiles(MOL)

    #         print("===== for SMILES {} =====".format(SMILES))

    #         q="optimize the property of the smiles {input_smiles} with value {property_value}".format(
    #             input_smiles=smi(SMILES),
    #             property_value='%.2f'%v
    #         )
    #         PROMPT="You are a chemist, you should think like a human expert and answer the question"
    #         instruction = "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n".format(PROMPT,q+'\n')

    #         model_input = instruction
    #         if i == 0:
    #             print("sample model input", model_input)
    #         # input_ids = self.tokenizer(model_input, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            
    #         # generation_config = self.model.generation_config
    #         # generation_config.max_length = 1024
    #         # generation_config.num_beams = 1
            
    #         # outputs = self.model.generate(input_ids, generation_config=generation_config)
    #         # output_txt = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
    #         output_txt=query_LLM(model_input, temperature=0.0)
    #         print("output_txt", output_txt)
            
    #         try:
    #             output_smiles = get_res_smi(output_txt)[-1]
    #             print("generated smiles", output_smiles)
    #             mol = Chem.MolFromSmiles(output_smiles)
    #             editted_molecules.append(mol)
    #             print("added!")

    #         except:
    #             pass
    #     return editted_molecules


