"""Shared success criteria; no GPU or oracle dependencies."""

import numpy as np

TASKS = ('ESOL', 'BBBP', 'hERG', 'lipop', 'Mutagenicity')
CONSTRAINTS = (0.0, 0.4, 0.6)


def load_test_set(path):
    import pandas as pd

    frame = pd.read_json(path).reset_index(drop=True)
    if 'property' not in frame:
        def single_task(value):
            if not isinstance(value, dict) or len(value) != 1:
                raise ValueError('Expected exactly one property per test sample')
            return next(iter(value))
        frame['property'] = frame['properties'].map(single_task)
    if not set(frame['property']).issubset(TASKS):
        raise ValueError('Test set contains unsupported properties')
    return frame


def success_mask(task, inputs, outputs):
    inputs, outputs = np.asarray(inputs, dtype=float), np.asarray(outputs, dtype=float)
    finite = np.isfinite(inputs) & np.isfinite(outputs)
    if task in ('ESOL', 'lipop'):
        condition = outputs - inputs >= 0.5
    elif task in ('hERG', 'Mutagenicity'):
        condition = (inputs >= 0.5) & (outputs < 0.5)
    elif task == 'BBBP':
        condition = (inputs <= 0.5) & (outputs > 0.5)
    else:
        raise ValueError(f'Unknown task: {task}')
    return finite & condition


def clean_smiles(smiles):
    """Match the isotope normalization used by the original notebook."""
    import re

    def strip(match):
        content = match.group(1)
        if content == '*':
            return match.group(0)
        if content in {'B', 'C', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I'}:
            return content
        return f'[{content}]'

    return re.sub(r'\[\d+(.*?)\]', strip, smiles)


def compute_similarity(first, second):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    if not isinstance(first, str) or not isinstance(second, str):
        return -1.0
    mol1, mol2 = Chem.MolFromSmiles(first), Chem.MolFromSmiles(second)
    if mol1 is None or mol2 is None:
        return -1.0
    return DataStructs.TanimotoSimilarity(
        AllChem.GetMorganFingerprintAsBitVect(mol1, 2),
        AllChem.GetMorganFingerprintAsBitVect(mol2, 2),
    )
