"""af3-featurise refuses cf-mfold's flags without --contacts=mfold, and a --mfold-ensemble= left empty.

--mfold, --mfold-weights, --mfold-ensemble and --mfold-out are read inside the --contacts=mfold branch
alone. Anywhere else - no --contacts, a --contacts file, a family that is not Helico - they were dropped:
`--mfold-out=<file>` wrote no file and `--mfold-ensemble=banana` was never parsed, each exiting 0.
--contacts-top without a map has always been refused; these four were not.

    cd featurise && LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 af3_mfold_flags_test.py
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', ROOT / 'featurise')).absolute()
SEQUENCE = 'ACDEFGHIKLMNPQRSTVWY'
MFOLD = ('--mfold=cf-mfold', '--mfold-weights=weights', '--mfold-ensemble=4', '--mfold-ensemble=banana', '--mfold-out=kept.json')


class MfoldFlags(unittest.TestCase):
    def run_port(self, family, *flags, files=None):
        with tempfile.TemporaryDirectory() as out:
            for name, text in (files or {}).items():
                (Path(out) / name).write_text(text)
            r = subprocess.run([BINARY, 'af3-featurise', out, '--no-weights', f'--family={family}', f'--sequence={SEQUENCE}', *flags],
                               cwd=out, capture_output=True, text=True, timeout=120)
            return r, (Path(out) / 'kept.json').exists()

    def test_an_mfold_flag_with_no_contacts_is_refused(self):
        for family in ('helico', 'openfold3'):
            for flag in MFOLD:
                with self.subTest(family=family, flag=flag):
                    r, _ = self.run_port(family, flag)
                    self.assertNotEqual(r.returncode, 0, f'{family} took {flag} with no --contacts=mfold and exited 0')
                    self.assertIn(flag.split('=')[0] + " is cf-mfold's, read for --contacts=mfold, and there is none", r.stderr)

    def test_an_mfold_flag_beside_a_contacts_file_is_refused(self):
        for flag in MFOLD:
            with self.subTest(flag=flag):
                r, _ = self.run_port('helico', '--contacts=map.txt', flag, files={'map.txt': '1 9 present\n'})
                self.assertNotEqual(r.returncode, 0, f'helico took {flag} beside a --contacts file and exited 0')
                self.assertIn(flag.split('=')[0] + " is cf-mfold's, read for --contacts=mfold, and there is none", r.stderr)

    def test_a_blank_ensemble_is_refused_by_name(self):
        # (predictedContacts keeps its 8 realisations for an empty count: stock went on to look for cf-mfold)
        r, _ = self.run_port('helico', '--contacts=mfold', '--mfold-ensemble=')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('--mfold-ensemble=: want a count of realisations', r.stderr)

    def test_the_flags_still_reach_cf_mfold(self):
        # (with --contacts=mfold they pass the new refusal and are read: the count's own sentence, then the binary's)
        r, _ = self.run_port('helico', '--contacts=mfold', '--mfold-ensemble=banana')
        self.assertIn('--mfold-ensemble=banana: want a count of realisations', r.stderr)
        r, _ = self.run_port('helico', '--contacts=mfold', '--mfold=absent/cf-mfold', '--mfold-ensemble=2', '--mfold-out=kept.json')
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("is cf-mfold's, read for --contacts=mfold", r.stderr)

    def test_a_contacts_file_alone_still_works(self):
        r, _ = self.run_port('helico', '--contacts=map.txt', files={'map.txt': '1 9 present\n'})
        self.assertEqual(r.returncode, 0, r.stderr)
        r, _ = self.run_port('openfold3')
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == '__main__':
    unittest.main()
