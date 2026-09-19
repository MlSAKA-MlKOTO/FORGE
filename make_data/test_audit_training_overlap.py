"""Focused checks for molecule matching and target alias boundaries."""

import unittest

from audit_training_overlap import has_alias, molecule_keys


class AuditOverlapTests(unittest.TestCase):
    def test_salt_and_parent(self):
        self.assertEqual(molecule_keys("CCO.[Na+]"), molecule_keys("CCO"))

    def test_stereochemistry(self):
        left = molecule_keys("F[C@H](Cl)Br")
        right = molecule_keys("F[C@@H](Cl)Br")
        self.assertNotEqual(left[0], right[0])
        self.assertEqual(left[1], right[1])

    def test_fragment_is_not_full_molecule(self):
        self.assertIsNone(molecule_keys("[1*]C(=O)N"))

    def test_alias_boundaries(self):
        self.assertTrue(has_alias("PARP1", ["PARP1"]))
        self.assertFalse(has_alias("PARP14", ["PARP1"]))
        self.assertFalse(has_alias("Coagulation factor VIII", ["Coagulation factor VII"]))


if __name__ == "__main__":
    unittest.main()
