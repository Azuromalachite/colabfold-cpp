"""prepare-input and finalize-output refuse a flag they do not know, and a known one in a form they do not read.

Both tools read their flags by name and nothing held the rest: a misspelled `--sede=9`, a bare `--seed`
and `--seed 9` each prepared the job at its own seed and exited 0 - what the four featuriser programs did
before refuseUnknownFlags (standalone.h).

    cd featurise && LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 prepare_input_unknown_flags_test.py
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', ROOT / 'featurise')).absolute()
JOB = dict(name='test', modelSeeds=[7], dialect='alphafold3', version=4,
           sequences=[{'protein': dict(id='X', sequence='AG', unpairedMsa='', pairedMsa='', templates=[])}])


class PrepareInputUnknownFlags(unittest.TestCase):
    def run_tool(self, tool, *flags):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        (root / 'input.json').write_text(json.dumps(JOB))
        r = subprocess.run([BINARY, tool, f'--input={root / "input.json"}', f'--out={root / "native"}', *flags],
                           cwd=root, capture_output=True, text=True, timeout=120)
        job = root / 'native' / 'job.json'
        return r, (json.loads(job.read_text())['modelSeeds'] if job.is_file() else None)

    def test_a_seed_the_tool_cannot_read_is_refused(self):
        # (each of these prepared the job at its own seed, 7, and exited 0)
        for flags, said in ((['--sede=9'], 'unknown flag --sede: prepare-input does not take this flag'),
                            (['--seed'], '--seed takes a value: --seed=<...>'),
                            (['--seed', '9'], '--seed takes a value: --seed=<...>'),
                            (['--seed=9', 'stray'], 'unexpected argument stray'),
                            (['--seeds'], '--seeds takes a value'), (['--name'], '--name takes a value'),
                            (['--max-template-date'], '--max-template-date takes a value'),
                            (['--prepared'], '--prepared takes a value'),
                            (['--max_template_date=2020-01-01'], 'unknown flag --max_template_date:'),
                            (['--seed=9', '--seed=4'], '--seed is given twice'),
                            (['--annotated-topology=true'], '--annotated-topology takes no value'),
                            (['--all'], 'unknown flag --all: prepare-input does not take this flag')):
            with self.subTest(flags=flags):
                r, seeds = self.run_tool('prepare-input', *flags)
                self.assertNotEqual(r.returncode, 0, f'prepare-input took {flags} and prepared seeds {seeds}')
                self.assertIn(said, r.stderr)
                self.assertIsNone(seeds)

    def test_finalize_output_is_held_to_its_own_names(self):
        for flags, said in ((['--famly=alphafold3'], 'unknown flag --famly: finalize-output does not take this flag'),
                            (['--physicality'], '--physicality takes a value'),
                            (['--seed=9'], 'unknown flag --seed: finalize-output does not take this flag'),
                            (['--all=true'], '--all takes no value'), (['stray'], 'unexpected argument stray')):
            with self.subTest(flags=flags):
                r, _ = self.run_tool('finalize-output', *flags)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(said, r.stderr)

    def test_the_older_sentences_stand(self):
        r, _ = self.run_tool('prepare-input', '--family')
        self.assertIn('--family takes a value: --family=<...>', r.stderr)
        r, _ = self.run_tool('prepare-input', '--sandbox-paths=true')
        self.assertIn('--sandbox-paths takes no value (use --sandbox-paths on its own)', r.stderr)
        r, _ = self.run_tool('prepare-input', '--family=nope')
        self.assertIn('unknown --family=nope', r.stderr)

    def test_every_flag_the_tool_reads_still_passes(self):
        r, seeds = self.run_tool('prepare-input')
        self.assertEqual((r.returncode, seeds), (0, [7]), r.stderr)
        r, seeds = self.run_tool('prepare-input', '--seed=9', '--name=renamed', '--family=alphafold3', '--sandbox-paths',
                                 '--max-template-date=2020-01-01', '--ccd=absent.cif', '--annotated-topology',
                                 '--ccd-dir=.', '--msa-server=http://localhost:9', '--seed=9')
        self.assertEqual((r.returncode, seeds), (0, [9]), r.stderr)
        r, seeds = self.run_tool('prepare-input', '--seeds=4,5', '--prepared=p.cif')
        self.assertEqual((r.returncode, seeds), (0, [4, 5]), r.stderr)
        self.assertTrue((Path(self.temporary.name) / 'p.cif').exists())
        # (finalize-output: past its names, it stops at the prediction, which is not there)
        for flags in (['--family=alphafold3', '--physicality=high_quality'], ['--all']):
            r, _ = self.run_tool('finalize-output', *flags)
            self.assertNotIn('unknown flag', r.stderr)
            self.assertNotIn('takes a value', r.stderr)
            self.assertNotIn('takes no value', r.stderr)


if __name__ == '__main__':
    unittest.main()
