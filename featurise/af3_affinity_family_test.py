"""af3-featurise refuses --affinity for a family that predicts none (every one but boltz2).

exportAf3 resolves the binder for boltz2 alone, so any other family took `--affinity=<anything>` - a chain
the input does not have included - unchecked, and featuriseAf3Into then recorded affinity.args beside an
input no affinity head reads, exiting 0. The second pass has always said "only boltz2 predicts affinity",
for --affinity-coords; the first pass now says it too.

    cd featurise && LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 af3_affinity_family_test.py
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', ROOT / 'featurise')).absolute()
SEQUENCE = 'ACDEFGHIKLMNPQRSTVWY'


class AffinityFamily(unittest.TestCase):
    def run_port(self, family, *flags):
        with tempfile.TemporaryDirectory() as out:
            r = subprocess.run([BINARY, 'af3-featurise', out, '--no-weights', f'--family={family}', f'--sequence={SEQUENCE}',
                                '--smiles=CCO', *flags], cwd=out, capture_output=True, text=True, timeout=120)
            return r, (Path(out) / 'affinity.args').exists(), (Path(out) / 'model.idx').exists()

    def test_another_family_refuses_the_flag(self):
        for family in ('openfold3', 'alphafold3', 'chai1', 'protenix2'):
            for binder in ('B', 'Z'):          # (B is the ligand; Z is no chain of this input at all)
                with self.subTest(family=family, binder=binder):
                    r, recorded, _ = self.run_port(family, f'--affinity={binder}')
                    self.assertNotEqual(r.returncode, 0, f'{family} took --affinity={binder} and exited 0')
                    self.assertIn('only boltz2 predicts affinity (--affinity)', r.stderr)
                    self.assertFalse(recorded, 'affinity.args was recorded for a family with no affinity head')

    def test_boltz2_still_takes_it(self):
        r, recorded, wrote = self.run_port('boltz2', '--affinity=B')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('affinity: binder chain B', r.stdout)
        self.assertTrue(recorded and wrote)
        r, recorded, _ = self.run_port('boltz2', '--affinity=Z')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('affinity: unknown binder chain Z', r.stderr)

    def test_no_affinity_still_works(self):
        for family in ('openfold3', 'boltz2'):
            with self.subTest(family=family):
                r, recorded, wrote = self.run_port(family)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertTrue(wrote)
                self.assertFalse(recorded)


if __name__ == '__main__':
    unittest.main()
