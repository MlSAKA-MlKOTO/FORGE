"""CPU checks for published success rates and failure accounting."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from .metrics import CONSTRAINTS, TASKS, success_mask
from .run import parse_outputs
from .summarize import aggregate, summarize_baseline, summarize_forge


class MetricsTest(unittest.TestCase):
    def test_thresholds_and_nonfinite_predictions(self):
        for task in ('ESOL', 'lipop'):
            self.assertEqual(success_mask(task, [0, 0, 0], [.5, .49, np.nan]).tolist(), [True, False, False])
        for task in ('hERG', 'Mutagenicity'):
            self.assertEqual(success_mask(task, [.5, .49, .8], [.49, .1, .5]).tolist(), [True, False, False])
        self.assertEqual(success_mask('BBBP', [.5, .51, .4], [.51, .8, .5]).tolist(), [True, False, False])

    def test_selection_and_failed_rows(self):
        test = pd.DataFrame([dict(instruction='<start_smiles>CCC<end_smiles>', property='ESOL')] * 2)
        with patch('eval_molopt.run.compute_similarity', side_effect=[.7, .4]):
            rows = parse_outputs(['Result: <start_smiles>CCO<end_smiles> Result: <start_smiles>CCN<end_smiles>', ''], test)
        self.assertEqual(rows.loc[rows.idx == 0, 'output_smi'].tolist(), ['CCN', 'CCO', 'CCO'])
        self.assertEqual(rows.loc[rows.idx == 1, 'status'].tolist(), ['no_output'] * 3)

    def test_legacy_omitted_failure_stays_in_denominator(self):
        test = pd.DataFrame([dict(property=task, instruction='<start_smiles>CCC<end_smiles>') for task in TASKS for _ in range(2)])
        rows = []
        for constraint in CONSTRAINTS:
            for idx in range(0, len(test), 2):
                task = test.iloc[idx]['property']
                rows.append(dict(sim_constraint=constraint, idx=idx, property=task, input_smi='CCC',
                                 input_pred=.5, output_pred=1.5 if task in ('ESOL', 'lipop', 'BBBP') else .1,
                                 similarity=.8, status='candidate_selected'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model0.csv'
            pd.DataFrame(rows).to_csv(path, index=False)
            records = summarize_forge(path, test, 'model')
            self.assertTrue(all(row['success_rate'] == .5 for row in records))
            test.loc[0, 'instruction'] = '<start_smiles>CCN<end_smiles>'
            with self.assertRaisesRegex(ValueError, 'Source/index mismatch'):
                summarize_forge(path, test)
        first = records[0]
        _, summary = aggregate([first, dict(first, run='second', success_rate=1)])
        self.assertAlmostEqual(summary.iloc[0]['mean'], .75)
        self.assertAlmostEqual(summary.iloc[0]['std'], np.std([.5, 1], ddof=1))
        self.assertTrue(np.isnan(aggregate([first])[1].iloc[0]['std']))

    def test_baseline_runs_sentinel_and_inclusive_similarity(self):
        rows = []
        for task in TASKS:
            row = {'task name': task, 'src smi': 'CCC', f'src pred {task}': .5}
            for seed in range(1, 6):
                row[f'opt smi {seed}'] = 'CC' if seed == 1 else 'CCO'
                row[f'opt smi {seed} pred {task}'] = 1.5 if task in ('ESOL', 'lipop', 'BBBP') else .1
            rows.append(row)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'baseline.csv'
            pd.DataFrame(rows).to_csv(path, index=False)
            with patch('eval_molopt.summarize.compute_similarity', return_value=.6):
                records = summarize_baseline(path)
        _, summary = aggregate(records)
        self.assertTrue((summary.n_values == 5).all())
        np.testing.assert_allclose(summary['mean'], .8)


if __name__ == '__main__':
    unittest.main()
