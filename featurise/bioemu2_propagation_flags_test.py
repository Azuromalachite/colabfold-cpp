"""bioemu2-featurise refuses --lag-ns and --propagation-steps without a --propagate-from frame, and a frame left empty.

Both flags are read for a propagation alone. Without a frame the lag was never parsed (`--lag-ns=banana`
passed) and `--propagation-steps=5` wrote a structure-mode input with meta/propagation_steps 0 - the
same bytes as no flag at all - and exited 0. `--propagate-from=` dropped the propagation the same way.

    cd featurise && LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 bioemu2_propagation_flags_test.py
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', ROOT / 'featurise')).absolute()
SEQUENCE = 'ACDEFGHIKLMNPQRSTVWY'


class PropagationFlags(unittest.TestCase):
    def run_port(self, *flags):
        with tempfile.TemporaryDirectory() as out:
            return subprocess.run([BINARY, 'bioemu2-featurise', out, f'--sequence={SEQUENCE}', *flags], cwd=out,
                                  capture_output=True, text=True, timeout=120)

    def test_a_propagation_flag_without_a_frame_is_refused(self):
        for flag in ('--lag-ns=2', '--lag-ns=banana', '--propagation-steps=5'):
            with self.subTest(flag=flag):
                r = self.run_port(flag)
                self.assertNotEqual(r.returncode, 0, f'bioemu2-featurise took {flag} with no frame and exited 0')
                self.assertIn(flag.split('=')[0] + ' describes a --propagate-from frame, and there is none', r.stderr)

    def test_a_frame_left_empty_is_refused_by_name(self):
        for flags in (['--propagate-from='], ['--propagate-from=', '--lag-ns=2', '--propagation-steps=5']):
            with self.subTest(flags=flags):
                r = self.run_port(*flags)
                self.assertNotEqual(r.returncode, 0, 'bioemu2-featurise took --propagate-from= and exited 0')
                self.assertIn('--propagate-from=: a value left empty', r.stderr)

    def test_a_named_frame_still_reads_its_flags(self):
        # (past the new refusals: the frame is the next thing read, and this one is not there)
        r = self.run_port('--propagate-from=absent.pdb', '--lag-ns=2', '--propagation-steps=5')
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn('describes a --propagate-from frame', r.stderr)
        self.assertNotIn('a value left empty', r.stderr)
        self.assertIn('absent.pdb', r.stderr)
        r = self.run_port('--propagate-from=absent.pdb', '--lag-ns=banana')
        self.assertIn('--lag-ns=banana: want a positive finite number', r.stderr)

    def test_no_propagation_still_works(self):
        r = self.run_port()
        self.assertEqual(r.returncode, 0, r.stderr)
        r = self.run_port('--mode=equilibrium')
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == '__main__':
    unittest.main()
