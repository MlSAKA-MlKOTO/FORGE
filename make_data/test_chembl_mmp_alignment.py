import random
import unittest
from unittest.mock import patch

from rdkit import Chem

from make_data.chembl_mmp_alignment import align_mmp_target
from make_data import build_stage2_chembl_opt_data as builder


class MMPAlignmentTests(unittest.TestCase):
    source = 'CCOc1ccc(Cl)cc1'
    target = 'Nc1ccc(OCC)cc1'
    context = 'CCOc1ccc([1*])cc1'

    def align(self, source=None, target=None, context=None, frag_src='Cl[1*]', frag_tgt='N[1*]'):
        return align_mmp_target(source or self.source, target or self.target,
                                context or self.context, frag_src, frag_tgt)

    def assertSameMolecule(self, left, right):
        self.assertEqual(Chem.MolToSmiles(Chem.MolFromSmiles(left)),
                         Chem.MolToSmiles(Chem.MolFromSmiles(right)))

    def test_target_traversal_follows_source(self):
        aligned, status = self.align()
        self.assertEqual(aligned, 'CCOc1ccc(N)cc1')
        self.assertEqual(status, 'aligned')
        self.assertSameMolecule(aligned, self.target)

    def test_source_starts_inside_replaced_fragment(self):
        aligned, status = self.align(
            target='Clc1ccc(OC)cc1', context='Clc1ccc(O[1*])cc1',
            frag_src='CC[1*]', frag_tgt='C[1*]')
        self.assertEqual(aligned, 'COc1ccc(Cl)cc1')
        self.assertEqual(status, 'aligned')

    def test_multiple_side_chains(self):
        target = 'NCCc1ccc(OC)cc1'
        aligned, status = self.align(
            source='CCOc1ccc(CC)cc1', target=target,
            context='c1cc([1*])ccc1[2*]',
            frag_src='CCO[1*].CC[2*]', frag_tgt='CO[1*].NCC[2*]')
        self.assertIsNotNone(aligned)
        self.assertIn(status, ('aligned', 'unchanged'))
        self.assertSameMolecule(aligned, target)

    def test_incomplete_side_chain_set_is_rejected(self):
        aligned, status = self.align(
            source='CCOc1ccc(CC)cc1', target='NCCc1ccc(OC)cc1',
            context='c1cc([1*])ccc1[2*]',
            frag_src='CCO[1*]', frag_tgt='CO[1*]')
        self.assertIsNone(aligned)
        self.assertEqual(status, 'invalid_decomposition')

    def test_valid_but_wrong_replacement_is_rejected(self):
        aligned, status = self.align(frag_tgt='Br[1*]')
        self.assertIsNone(aligned)
        self.assertEqual(status, 'reconstruction_mismatch')

    def test_reconstruction_stereo_difference_keeps_original_target_stereo(self):
        source = 'C[C@H](F)COc1ccc(Cl)cc1'
        context = 'C[C@H](F)COc1ccc([1*])cc1'
        # Write the same target with a different traversal using RDKit so the
        # test does not assume @/@@ stays unchanged when neighbors reorder.
        target = Chem.MolToSmiles(Chem.MolFromSmiles('C[C@H](F)COc1ccc(N)cc1'),
                                  canonical=False, rootedAtAtom=10)
        aligned, _ = self.align(source, target, context)
        self.assertIsNotNone(aligned)
        self.assertSameMolecule(aligned, target)
        inverted = 'C[C@@H](F)COc1ccc(N)cc1'
        aligned, status = self.align(source, inverted, context)
        self.assertIsNotNone(aligned)
        self.assertNotEqual(status, 'fallback')
        self.assertSameMolecule(aligned, inverted)
        unspecified = 'CC(F)COc1ccc(N)cc1'
        aligned, _ = self.align(source, unspecified, context)
        self.assertIsNotNone(aligned)
        self.assertSameMolecule(aligned, unspecified)

    def test_double_bond_stereo_is_preserved(self):
        source = 'C/C=C/COc1ccc(Cl)cc1'
        target = 'Nc1ccc(OC/C=C/C)cc1'
        context = 'C/C=C/COc1ccc([1*])cc1'
        aligned, _ = self.align(source, target, context)
        self.assertIsNotNone(aligned)
        self.assertSameMolecule(aligned, target)
        inverted = 'Nc1ccc(OC/C=C\\C)cc1'
        aligned, status = self.align(source, inverted, context)
        self.assertIsNotNone(aligned)
        self.assertNotEqual(status, 'fallback')
        self.assertSameMolecule(aligned, inverted)

    def test_builder_keeps_pairs_with_reconstruction_stereo_difference(self):
        pair = self.pair()
        pair.update(smi_a='C[C@H](F)COc1ccc(Cl)cc1',
                    smi_b='C[C@@H](F)COc1ccc(N)cc1',
                    context='C[C@H](F)COc1ccc([1*])cc1')
        records, _ = builder.orient_and_normalize([pair])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['src_smi'], pair['smi_a'])
        self.assertSameMolecule(records[0]['tgt_smi'], pair['smi_b'])

    def test_alignment_failure_keeps_verified_original(self):
        align_mmp_target.cache_clear()
        with patch('make_data.chembl_mmp_alignment.Chem.RenumberAtoms',
                   side_effect=RuntimeError('serialization failure')):
            self.assertEqual(self.align(), (self.target, 'fallback'))
        align_mmp_target.cache_clear()

    def test_invalid_smiles(self):
        self.assertEqual(self.align(target='not-a-smiles'), (None, 'invalid_smiles'))

    def pair(self, reverse=False):
        return {
            'smi_a': self.target if reverse else self.source,
            'smi_b': self.source if reverse else self.target,
            'frag_a': 'N[1*]' if reverse else 'Cl[1*]',
            'frag_b': 'Cl[1*]' if reverse else 'N[1*]',
            'context': self.context, 'tid': 1,
            'pchembl_a': 6.0 if reverse else 5.0,
            'pchembl_b': 5.0 if reverse else 6.0,
            'delta_pchembl': -1.0 if reverse else 1.0,
        }

    def test_both_activity_directions_use_alignment(self):
        for reverse in (False, True):
            records, _ = builder.orient_and_normalize([self.pair(reverse)])
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]['src_smi'], self.source)
            self.assertEqual(records[0]['tgt_smi'], 'CCOc1ccc(N)cc1')

    def test_invalid_pairs_are_filtered_and_empty_input_works(self):
        pair = self.pair()
        pair['frag_b'] = 'Br[1*]'
        self.assertEqual(builder.orient_and_normalize([pair])[0], [])
        self.assertEqual(builder.orient_and_normalize([]), ([], {}))

    def test_direct_and_icl_demo_and_answer_use_aligned_records(self):
        records, _ = builder.orient_and_normalize([self.pair(), self.pair(True)])
        descriptions = {'1': {'description': 'test target', 'target_name': 'test'}}
        state = random.getstate()
        try:
            random.seed(42)
            direct = builder.build_direct_samples(records, descriptions, 2, 1.0)
            icl = builder.build_icl_samples(builder.group_by_target(records),
                                           descriptions, 1, 1, 1.0)
        finally:
            random.setstate(state)
        self.assertEqual(len(direct), 2)
        self.assertEqual(len(icl), 1)
        result = 'Result: <start_smiles>CCOc1ccc(N)cc1<end_smiles>'
        for sample in direct + icl:
            self.assertIn(result, sample['output'])
        self.assertIn(result, icl[0]['input'])
        self.assertIn('Query: Optimize <start_smiles>' + self.source, icl[0]['input'])


if __name__ == '__main__':
    unittest.main()
