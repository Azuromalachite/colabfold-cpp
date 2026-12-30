"""bioemu2-featurise refuses --steering= (a table named and left empty) rather than reading it as the bare --steering.

exportBioemu2 took an empty path for "no path given", so `--steering=$TABLE` with TABLE unset fetched
BioEmu2's own stereo_chemistry.yaml, wrote its steering tables into the input and exited 0.

    cd featurise && LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 bioemu2_steering_blank_test.py
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', ROOT / 'featurise')).absolute()
SEQUENCE = 'ACDEFGHIKLMNPQRSTVWY'


class SteeringBlank(unittest.TestCase):
    def run_port(self, *flags):
        with tempfile.TemporaryDirectory() as out:
            r = subprocess.run([BINARY, 'bioemu2-featurise', out, f'--sequence={SEQUENCE}', *flags], cwd=out,
                               capture_output=True, text=True, timeout=300)
            return r, (Path(out) / 'model.idx').exists()

    def test_a_blank_table_is_refused_by_name(self):
        r, wrote = self.run_port('--steering=')
        self.assertNotEqual(r.returncode, 0, 'bioemu2-featurise took --steering= and exited 0')
        self.assertIn('--steering=: a value left empty', r.stderr)
        self.assertFalse(wrote)

    def test_a_named_table_is_still_read(self):
        # (a path that is not empty goes on to the reader: here, a file that is not there)
        r, _ = self.run_port('--steering=absent.yaml')
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn('a value left empty', r.stderr)
        self.assertIn('absent.yaml', r.stderr)

    def test_no_steering_still_works(self):
        r, wrote = self.run_port()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(wrote)


if __name__ == '__main__':
    unittest.main()
