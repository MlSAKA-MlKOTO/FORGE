# results=[]
# import pandas as pd
# properties=['ESOL','BBBP','hERG','lipop']
# smi_dfs=[pd.read_csv(f'./sme_data/sme_opt_detect_{property_}.csv') for property_ in properties]
# from tqdm import tqdm
# from amlt_task.my_build_data import decompose_murcko,decompose_brics,decompose_efg,build_mol_graph_for_one_mol
# from multiprocessing import Pool
# def get_decompose_all_property(smi,smi_dfs=smi_dfs):
#     example={'smiles':smi,'frags':[],'masks':[],'properties':[]}
#     frags,masks=decompose_murcko(smi,dummylabel=True,return_scaffold=True)
#     if frags:
#         example['frags'].append(frags)
#         example['masks'].append(masks)
#         properties=[]
#         for data in smi_dfs:
#             smi_df=data[data['smiles']==smi]
#             ppt=[]
#             for mask in masks:
#                 ppt.append(smi_df[smi_df['smask_idx']==str(mask)]['attri_mean'].item())
#             properties.append(ppt)
#         example['properties'].append(properties)
#     frags,masks=decompose_brics(smi,dummylabel=True)
#     if frags:
#         example['frags'].append(frags)
#         example['masks'].append(masks)
#         properties=[]
#         for data in smi_dfs:
#             smi_df=data[data['smiles']==smi]
#             ppt=[]
#             for mask in masks:
#                 ppt.append(smi_df[smi_df['smask_idx']==str(mask)]['attri_mean'].item())
#             properties.append(ppt)
#         example['properties'].append(properties)
#     frags,masks=decompose_efg(smi,dummylabel=True)
#     if frags:
#         example['frags'].append(frags)
#         example['masks'].append(masks)
#         properties=[]
#         for data in smi_dfs:
#             smi_df=data[data['smiles']==smi]
#             ppt=[]
#             for mask in masks:
#                 ppt.append(smi_df[smi_df['smask_idx']==str(mask)]['attri_mean'].item())
#             properties.append(ppt)
#         example['properties'].append(properties)
#     return example

# smiles=list(set(smi_dfs[0]['smiles']))
# with Pool(24) as executor:
#     result=list(tqdm(executor.imap(get_decompose_all_property, smiles), total=len(smiles)))
# import pickle
# pickle.dump(result,open('./sme_data/stage1_preprocess.pkl'))
from multiprocessing import Pool
def work(x, y):
    return x + y
with Pool(2) as executor:
    x = [1,2,3,4,5,6]
    y = [1,1,1,1,1,1]
    x_y = zip(x, y)
    results = executor.map(work, x_y)