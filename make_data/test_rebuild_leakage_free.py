"""Regression checks for the frozen holdout and row-level exclusion rules."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rebuild_leakage_free import oracle_molecules, row_excluded, structure_key, write_filtered_json


class RebuildTests(unittest.TestCase):
    def test_stereo_and_salts_share_holdout_key(self):
        self.assertEqual(structure_key("F[C@H](Cl)Br"), structure_key("F[C@@H](Cl)Br"))
        self.assertEqual(structure_key("CCO.[Na+]"), structure_key("CCO"))

    def test_demonstration_and_answer_are_checked(self):
        key = structure_key("CCO")
        self.assertTrue(row_excluded({"input": "Example: <start_smiles>CCO<end_smiles>"}, {key}))
        self.assertTrue(row_excluded({"output": "Result: <start_smiles>OCC<end_smiles>"}, {key}))
        self.assertFalse(row_excluded({"output": "<start_smiles>[1*]CO<end_smiles>"}, {key}))

    def test_filter_preserves_clean_samples_and_never_overwrites(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.json"
            output = Path(tmp) / "output.json"
            source.write_text(json.dumps([
                {"input": "<start_smiles>CCO<end_smiles>", "task": "a"},
                {"input": "<start_smiles>CCC<end_smiles>", "task": "b"},
            ]))
            counts = write_filtered_json([(source, 2)], output, {structure_key("CCO")})
            self.assertEqual(counts["retained_rows_with_repeats"], 2)
            self.assertEqual(counts["removed_by_task_with_repeats"], {"a": 2})
            self.assertEqual(len(json.loads(output.read_text())), 2)
            with self.assertRaises(FileExistsError):
                write_filtered_json([(source, 1)], output, set())

    def test_oracle_parser_includes_median_and_mpo_literals(self):
        source = '''
camphor_smiles = "CC1CC1"
median1 = median_meta(target_smiles_1=camphor_smiles, target_smiles_2="CCC")
celecoxib_rediscovery = rediscovery_meta(target_smiles="CCO")
def ranolazine_mpo(smi):
    ranolazine_smiles = "CCN"
'''
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "oracle.py"
            path.write_text(source)
            found = oracle_molecules(path)
            self.assertEqual(found["pmo:median1:target_smiles_1"], "CC1CC1")
            self.assertEqual(found["pmo:ranolazine_mpo:ranolazine_smiles"], "CCN")


if __name__ == "__main__":
    unittest.main()
