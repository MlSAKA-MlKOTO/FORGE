import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen
from rdkit.Chem import DataStructs
import sys
import re
from rdkit.Chem import QED
from rdkit.Contrib.SA_Score import sascorer
from typing import List
import pickle as pkl
import json
sys.path.append('../')
import subprocess
from opt_mol_all_pred import SME_pred_for_mols
cache_dir='./cache'
code = f"""
import sys
sys.path.append('/home/v-qingczhang/workspace/Prompt-MolOpt/sme_opt_utils/tools')
from properties import get_prop
from concurrent.futures import ProcessPoolExecutor
import json
cache_dir='{cache_dir}'
cache=json.load(open(cache_dir))
prop=cache['prop']
def get_prop_(x):
    return get_prop(x, prop)
get_prop_('C') 
with ProcessPoolExecutor(8) as p:
    properties=list(p.map(get_prop_,cache['inputs']))
cache[prop]=properties
json.dump(cache,open(cache_dir,'w'),indent=4)
"""
func_map = {
    'QED': QED.qed,
    'logP': Crippen.MolLogP,
    'SA': sascorer.calculateScore,
}
def compute_property(smiles:List[str],property_name:str):
    """
    find the last molecule in the sentence and compute the property of the molecule
    """
    propertys=[]
    if property_name in ['ESOL','BBBP','hERG','lipop','Mutagenicity']:
        with open('/home/v-qingczhang/workspace/Prompt-MolOpt/result/hyperparameter_{}.pkl'.format(property_name), 'rb') as f:
            hyperparameter = pkl.load(f)
        propertys.extend(SME_pred_for_mols(smis=smiles, model_name=property_name, 
                                rgcn_hidden_feats=hyperparameter['rgcn_hidden_feats'],
                            ffn_hidden_feats=hyperparameter['ffn_hidden_feats'],
                            lr=hyperparameter['lr'], classification=hyperparameter['classification'],batch_size=256,))
    elif property_name in ['QED','logP','SA']:
        for i in range(len(smiles)):
            mol=Chem.MolFromSmiles(smiles[i])
            if mol is None:
                propertys.append(-100)
            else:
                propertys.append(func_map[property_name](mol))
    elif property_name in ['qed','plogp','drd2']:
        json.dump({'inputs':smiles,'prop':property_name},open(cache_dir,'w'))
        subprocess.run(
            ["conda", "run", "-n", "temp", "python", "-c", code])
        propertys=json.load(open(cache_dir))[property_name]
    return propertys
    
def similarity(smiles1, smiles2):
    mol1 = Chem.MolFromSmiles(smiles1)
    mol2 = Chem.MolFromSmiles(smiles2)
    if mol1 is None or mol2 is None:
        return -100
    fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2)
    return DataStructs.TanimotoSimilarity(fp1, fp2)

if __name__ == '__main__':
    smi='OC1=CC=C(C=C1)/C=C/C1=CC=C(C=C1)OCCOCCOCC[18F]'
    print(compute_property([smi],'BBBP'))
