templates=[
  {
    "input": "separate the molecule {smiles} into fragments and arrange them based on their {property}.",
    "output": "Molecule {smiles} could be split into {frags}. The fragments are sorted by {property} in ascending order: {sorted_frags}"
  },
  {
    "input": "break down the molecule {smiles} and sort the resulting parts by {property}.",
    "output": "Molecule {smiles} could be divided into {frags}. After sorting by {property}, the fragments are arranged as: {sorted_frags}"
  },
  {
    "input": "decompose the molecule {smiles} and order the parts based on {property}.",
    "output": "Molecule {smiles} breaks into {frags}. These fragments are ordered in terms of {property} as: {sorted_frags}"
  },
  {
    "input": "split the molecule {smiles} into smaller fragments and sort them by {property}.",
    "output": "Molecule {smiles} can be split into {frags}. Sorting by {property} gives the order: {sorted_frags}"
  },
  {
    "input": "break the molecule {smiles} into its components and arrange them by {property}.",
    "output": "Molecule {smiles} separates into {frags}. The sorted fragments according to {property} are: {sorted_frags}"
  },
  {
    "input": "divide the molecule {smiles} into parts and order them according to {property}.",
    "output": "Molecule {smiles} could be separated into {frags}. When sorted by {property}, the order of fragments is: {sorted_frags}"
  },
  {
    "input": "dissect the molecule {smiles} and organize the parts based on {property}.",
    "output": "Molecule {smiles} can be dissected into {frags}. The fragments sorted by {property} are: {sorted_frags}"
  },
  {
    "input": "fragment the molecule {smiles} and rank the parts based on {property}.",
    "output": "Molecule {smiles} is fragmented into {frags}. After sorting by {property}, the ranking is: {sorted_frags}"
  },
  {
    "input": "split the molecule {smiles} into pieces and order by {property}.",
    "output": "Molecule {smiles} is divided into {frags}. The pieces ordered by {property} are: {sorted_frags}"
  },
  {
    "input": "separate the molecule {smiles} and sort the components by {property}.",
    "output": "Molecule {smiles} can be split into {frags}. When sorted by {property}, the components are arranged as: {sorted_frags}"
  },
  {
    "input": "distribute the molecule {smiles} into parts and sort them according to {property}.",
    "output": "Molecule {smiles} is distributed into {frags}. Sorted according to {property}, the order is: {sorted_frags}"
  },
  {
    "input": "fragment the molecule {smiles} and classify the fragments by {property}.",
    "output": "Molecule {smiles} could be fragmented into {frags}. The classification by {property} results in the following order: {sorted_frags}"
  },
  {
    "input": "split the molecule {smiles} and arrange its pieces by {property}.",
    "output": "Molecule {smiles} is split into {frags}. When arranged by {property}, the order is: {sorted_frags}"
  },
  {
    "input": "divide the molecule {smiles} into smaller parts and sort them according to {property}.",
    "output": "Molecule {smiles} divides into {frags}. The parts sorted by {property} are: {sorted_frags}"
  },
  {
    "input": "break the molecule {smiles} into smaller fragments and sort based on {property}.",
    "output": "Molecule {smiles} could be split into {frags}. After sorting by {property}, the order is: {sorted_frags}"
  },
  {
    "input": "separate the molecule {smiles} into fragments and rank them based on {property}.",
    "output": "Molecule {smiles} is separated into {frags}. Ranking the fragments by {property}, the order is: {sorted_frags}"
  },
  {
    "input": "fragment the molecule {smiles} and organize by {property}.",
    "output": "Molecule {smiles} breaks into {frags}. When organized by {property}, the sorted fragments are: {sorted_frags}"
  },
  {
    "input": "dissect the molecule {smiles} and sort by {property}.",
    "output": "Molecule {smiles} dissects into {frags}. After sorting by {property}, the fragments appear as: {sorted_frags}"
  }
]

import pandas as pd

for property_ in ['BBBP','hERG','lipop','ESOL']:
# property_='Mutagenicity'
    mnt='/home/v-qingczhang/containers/v-qingczhang'
    data=pd.read_csv(f'{mnt}/processed_molgraph/sme_opt_detect_{property_}.csv')

    data=data.drop_duplicates(subset=['smiles','smask_idx'])
    import random
    train_data=[]
    grouped_data = data.groupby('smiles')
    smi=lambda x: f'<mol>{x}</mol>'
    list_smi=lambda x: ''.join(['\n'+smi(i) for i in x])
    sampled_groups = random.sample(list(grouped_data), min(100000, len(grouped_data)))

    for name, group in sampled_groups:
        if '.' in name:
            continue
        template=random.choice(templates)
        attri_per_atom = group['attri_per_atom']
        sub_smi=group['sub_smi']
        sorted_sub_smi=group.sort_values('attri_per_atom',ascending=True)['sub_smi']
        input=template['input'].format(smiles=smi(name), property=f'{property_} value (ascending)')
        output=template['output'].format(smiles=smi(name), frags=list_smi(sub_smi.to_list()), property=f'{property_} value (ascending)', sorted_frags=list_smi(sorted_sub_smi.to_list()))
        train_data.append({'input':input, 'output':output})

    print(len(train_data))

    from sklearn.model_selection import train_test_split

    train_set, test_set = train_test_split(train_data, test_size=0.01, random_state=42)

    print(f"Training set size: {len(train_set)}")
    print(f"Testing set size: {len(test_set)}")

    import json
    json.dump(train_set, open(f'{mnt}/processed_molgraph/data/stage1/{property_}_train.json', 'w'))
    json.dump(test_set, open(f'{mnt}/processed_molgraph/data/stage1/{property_}_test.json', 'w'))