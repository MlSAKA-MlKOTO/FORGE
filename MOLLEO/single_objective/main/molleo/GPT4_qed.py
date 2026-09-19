from openai import OpenAI
# client = OpenAI(
# base_url="http://localhost:8000/v1",
# api_key="token-abc123",
# )
key='sk-sp-djI.iw9r0iGXxJdwkgT9oj046thLFjZn793ynXcEcK4qNO7p7mqBYdDGPu_4ejOD4ZzH4MJGvTR4FtGurqe2Do-Xk1NP-Xc9-zYqPrUBs5WOAe6aooimi0T6QWSkVtP_xTtR5kaUA8BliYNLkZuvPxO3Gnb0aoEdswi6N15MoQGBL80.MEUCIQD0ulae8SNpxFHh5Iwis6vwWM78UCuzZOukDqfBNxZgTgIgeJaxJRMEw2bCbJqwp-2_0kkDWo_xl203EPGYVWsfr_o'
# 初始化客户端，填入你的 Base URL 和想要使用的 Key
client = OpenAI(
    base_url="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    api_key=key  # 这里换成 user-1 到 user-5 的任意一个
)
import re
import json
from rdkit import Chem
import main.molleo.crossover as co, main.molleo.mutate as mu
# openai.api_type = "azure"
# openai.api_base = ""
# openai.api_version = "2023-07-01-preview"
# openai.api_key = ""
import random
MINIMUM = 1e-10
# MODEL='openai/gpt-oss-20b'
MODEL='deepseek-v4-flash'
# MODEL='Qwen/Qwen3-30B-A3B-GPTQ-Int4'
def query_LLM(question, model=MODEL, temperature=1.0):
    message = [{"role": "system", "content": "You are a helpful agent who can answer the question based on your molecule knowledge."}]

    prompt1 = question
    message.append({"role": "user", "content": prompt1})

    params = {
        "max_tokens": 1500,
        "temperature": temperature,
        "messages": message
    }

    for retry in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                extra_body={"reasoning_effort": "low"},
                **params
                )
            response=response.choices[0].message.content
            # response = openai.ChatCompletion.create(**params)["choices"][0]["message"]["content"]
            message.append({"role": "assistant", "content": response})
            break
        except Exception as e:
            print(f"{type(e).__name__} {e}")


    print("=>")
    return message, response

class GPT4:
    def __init__(self):
        self.task2description = {
                'unk': 'I have two molecules and their property scores.\n\n',
                'qed': 'I have two molecules and their QED scores. The QED score measures the drug-likeness of the molecule.\n\n',
                'jnk3': 'I have two molecules and their JNK3 scores. The JNK3 score measures a molecular\'s biological activity against JNK3.\n\n',
                'drd2': 'I have two molecules and their DRD2 scores. The DRD2 score measures a molecule\'s biological activity against a biological target named the dopamine type 2 receptor (DRD2).\n\n',
                'gsk3b': 'I have two molecules and their GSK3$\\beta$ scores. The GSK3$\\beta$ score measures a molecular\'s biological activity against Glycogen Synthase Kinase 3 Beta.\n\n',
                'isomers_c9h10n2o2pf2cl': 'I have two molecules and their isomer scores. The isomer score measures a molecule\'s similarity in terms of atom counter to C9H10N2O2PF2Cl.\n\n',
                'perindopril_mpo': 'I have two molecules and their perindopril multiproperty objective scores. The perindopril multiproperty objective score measures the geometric means of several scores, including the molecule\'s Tanimoto similarity to perindopril and number of aromatic rings.\n\n',
                'sitagliptin_mpo': 'I have two molecules and their sitagliptin multiproperty objective scores. The sitagliptin rediscovery score measures the geometric means of several scores, including the molecule\'s Tanimoto similarity to sitagliptin, TPSA score, LogP score and isomer score with C16H15F6N5O.\n\n',
                'ranolazine_mpo': 'I have two molecules and their ranolazine multiproperty objective scores. The ranolazine multiproperty objective score measures the geometric means of several scores, including the molecule\'s Tanimoto similarity to ranolazine, TPSA score, LogP score and number of fluorine atoms.\n\n',
                'thiothixene_rediscovery': 'I have two molecules and their thiothixene rediscovery measures a molecule\'s Tanimoto similarity with thiothixene\'s SMILES to check whether it could be rediscovered.\n\n',
                'mestranol_similarity': 'I have two molecules and their mestranol similarity scores. The mestranol similarity score measures a molecule\'s Tanimoto similarity with mestranol.\n\n',
                'albuterol_similarity': 'I have two molecules and their albuterol similarity scores. The albuterol similarity score measures a molecule\'s Tanimoto similarity with albuterol.\n\n',
                'amlodipine_mpo': 'I have two molecules and their amlodipine multiproperty objective scores. The amlodipine multiproperty objective score measures the geometric means of several scores, including the molecule\'s Tanimoto similarity to amlodipine and other relevant physicochemical properties.\n\n',
                'celecoxib_rediscovery': 'I have two molecules and their celecoxib rediscovery scores. The celecoxib rediscovery score measures a molecule\'s Tanimoto similarity with celecoxib\'s SMILES to check whether it could be rediscovered.\n\n',
                'deco_hop': 'I have two molecules and their decoration hop scores. The decoration hop score measures a molecule\'s Tanimoto similarity to a target molecule while possessing different decorations or side chains.\n\n',
                'fexofenadine_mpo': 'I have two molecules and their fexofenadine multiproperty objective scores. The fexofenadine multiproperty objective score measures the geometric means of several scores, including the molecule\'s Tanimoto similarity to fexofenadine and other relevant physicochemical properties.\n\n',
                'isomers_c7h8n2o2': 'I have two molecules and their isomer scores. The isomer score measures a molecule\'s similarity in terms of atom counter to C7H8N2O2.\n\n',
                'median1': 'I have two molecules and their median 1 scores. The median 1 score measures a molecule\'s similarity to the Median 1 target molecule.\n\n',
                'median2': 'I have two molecules and their median 2 scores. The median 2 score measures a molecule\'s similarity to the Median 2 target molecule.\n\n',
                'osimertinib_mpo': 'I have two molecules and their osimertinib multiproperty objective scores. The osimertinib multiproperty objective score measures the geometric means of several scores, including the molecule\'s Tanimoto similarity to osimertinib and other relevant physicochemical properties.\n\n',
                'scaffold_hop': 'I have two molecules and their scaffold hop scores. The scaffold hop score measures a molecule\'s Tanimoto similarity to a target molecule while explicitly possessing a different molecular scaffold.\n\n',
                'troglitazone_rediscovery': 'I have two molecules and their troglitazone rediscovery scores. The troglitazone rediscovery score measures a molecule\'s Tanimoto similarity with troglitazone\'s SMILES to check whether it could be rediscovered.\n\n',
                'valsartan_smarts': 'I have two molecules and their valsartan SMARTS scores. The valsartan SMARTS score measures a molecule\'s compliance with specific SMARTS substructure patterns related to valsartan.\n\n',
                'zaleplon_mpo': 'I have two molecules and their zaleplon multiproperty objective scores. The zaleplon multiproperty objective score measures the geometric means of several scores, including the molecule\'s isomer score with zaleplon and other relevant physicochemical properties.\n\n',
        }

        self.task2objective = {
                'unk': 'Please propose a new molecule that has a higher score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'qed': 'Please propose a new molecule that has a higher QED score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'jnk3': 'Please propose a new molecule that has a higher JNK3 score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'drd2': 'Please propose a new molecule that has a higher DRD2 score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'gsk3b': 'Please propose a new molecule that has a higher GSK3$\\beta$ score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'isomers_c9h10n2o2pf2cl': 'Please propose a new molecule that has a higher isomer score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'perindopril_mpo': 'Please propose a new molecule that has a higher perindopril multiproperty objective score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'sitagliptin_mpo': 'Please propose a new molecule that has a higher sitagliptin multiproperty objective score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'ranolazine_mpo': 'Please propose a new molecule that has a higher ranolazine multiproperty objective score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'thiothixene_rediscovery': 'Please propose a new molecule that has a higher thiothixene rediscovery score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'mestranol_similarity': 'Please propose a new molecule that has a higher mestranol similarity score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'albuterol_similarity': 'Please propose a new molecule that has a higher albuterol similarity score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'amlodipine_mpo': 'Please propose a new molecule that has a higher amlodipine multiproperty objective score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'celecoxib_rediscovery': 'Please propose a new molecule that has a higher celecoxib rediscovery score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'deco_hop': 'Please propose a new molecule that has a higher decoration hop score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'fexofenadine_mpo': 'Please propose a new molecule that has a higher fexofenadine multiproperty objective score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'isomers_c7h8n2o2': 'Please propose a new molecule that has a higher isomer score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'median1': 'Please propose a new molecule that has a higher median 1 score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'median2': 'Please propose a new molecule that has a higher median 2 score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'osimertinib_mpo': 'Please propose a new molecule that has a higher osimertinib multiproperty objective score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'scaffold_hop': 'Please propose a new molecule that has a higher scaffold hop score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'troglitazone_rediscovery': 'Please propose a new molecule that has a higher troglitazone rediscovery score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'valsartan_smarts': 'Please propose a new molecule that has a higher valsartan SMARTS score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
                'zaleplon_mpo': 'Please propose a new molecule that has a higher zaleplon multiproperty objective score. You can either make crossover and mutations based on the given molecules or just propose a new molecule based on your knowledge.\n\n',
        }
        self.requirements = '''Answer the follow question. Your output should follow the format: 
```json
{
    "Explaination": $EXPLANATION,
    "Molecule": $Molecule
}
```
Here are the requirements:
1. $EXPLANATION should be your brief analysis.
2. The $Molecule should be the smiles of your propsosed molecule.
3. The molecule should be valid.'''
        self.task=None

    def edit(self, mating_tuples, mutation_rate):
        task = self.task
        task_definition = self.task2description[task[0]]
        task_objective = self.task2objective[task[0]]
        # task_definition = self.task2description['unk']
        # task_objective = self.task2objective['unk']
        parent = []
        parent.append(random.choice(mating_tuples))
        parent.append(random.choice(mating_tuples))
        parent_mol = [t[1] for t in parent]
        parent_scores = [t[0] for t in parent]
        try:
            mol_tuple = ''
            for i in range(2):
                tu = '\n[ ' + Chem.MolToSmiles(parent_mol[i]) + ' , ' + str(parent_scores[i]) + ' ]'
                mol_tuple = mol_tuple + tu
            prompt = self.requirements+ task_definition + mol_tuple + task_objective
            _, r = query_LLM(prompt)
            proposed_smiles = json.loads(re.findall(r'```json\n(.*?)```',r, re.DOTALL)[0])['Molecule']
            proposed_smiles = sanitize_smiles(proposed_smiles)
            print(proposed_smiles)
            assert proposed_smiles != None
            new_child = Chem.MolFromSmiles(proposed_smiles)

            return new_child
        except Exception as e:
            print(f"{type(e).__name__} {e}")
            new_child = co.crossover(parent_mol[0], parent_mol[1])
            if new_child is not None:
                new_child = mu.mutate(new_child, mutation_rate)
            return new_child
    
def sanitize_smiles(smi):
    """
    Return a canonical smile representation of smi 

    Parameters
    ----------
    smi : str
        smile string to be canonicalized 

    Returns
    -------
    mol (rdkit.Chem.rdchem.Mol) : 
        RdKit mol object (None if invalid smile string smi)
    smi_canon (string)          : 
        Canonicalized smile representation of smi (None if invalid smile string smi)
    conversion_successful (bool): 
        True/False to indicate if conversion was  successful 
    """
    if smi == '':
        return None
    try:
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        smi_canon = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        return smi_canon
    except:
        return None