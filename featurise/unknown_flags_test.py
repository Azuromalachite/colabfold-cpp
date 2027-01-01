"""Each featuriser program refuses a flag it does not know, by name (standalone.h, refuseUnknownFlags).

    LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 featurise/unknown_flags_test.py
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', ROOT / 'featurise')).absolute()
SEQUENCE = 'ACDEFGHIKLMNPQRSTVWY'
# (a program, the arguments it runs on with no weights and no network; None: af2-featurise reads a model's shapes)
RUNS = {'af3': ['--no-weights', '--family=openfold3'], 'ef2': [], 'bioemu2': [], 'af2': None}
EXPORTERS = {'af3': 'af3_export.h', 'af2': 'af2_export.h', 'ef2': 'esmfold2_export.h', 'bioemu2': 'bioemu2_export.h'}
PROCESS = {'msa-server', 'ccd-dir', 'accept-model-terms'}


def known(port):
    """featuriserFlags' names for a program, as standalone.h has them."""
    text = (ROOT / 'standalone.h').read_text()
    body = text[text.index('featuriserFlags(const std::string& port) {'):]
    body = body[:body.index('return s.at(port)')]
    return set(re.findall(r'"([a-z0-9-]+)"', re.search(r'\{"%s", \{(.*?)\}\}' % port, body, re.S).group(1)))


class UnknownFlags(unittest.TestCase):
    def run_port(self, port, *flags):
        with tempfile.TemporaryDirectory() as out:
            return subprocess.run([BINARY, f'{port}-featurise', out, *flags], cwd=out, capture_output=True, text=True, timeout=120)

    def test_misspelled_name_is_refused_by_name(self):
        for port, run in RUNS.items():
            for flag, name in (('--max_msa=2', '--max_msa'), ('--a3ms=x.a3m', '--a3ms'), ('--no-such-switch', '--no-such-switch'),
                               ('--steps=200', '--steps'), ('--', '--')):
                with self.subTest(port=port, flag=flag):
                    r = self.run_port(port, f'--sequence={SEQUENCE}', *(run or []), flag)
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn(f'unknown flag {name}:', r.stderr)

    def test_a_flag_another_port_reads_is_refused(self):
        for port, flag in (('af2', '--ccd=x'), ('af2', '--method=md'), ('ef2', '--pair-by=species'), ('ef2', '--seed=1'),
                           ('ef2', '--method=md'), ('bioemu2', '--template=x'), ('bioemu2', '--method=md'),
                           ('af3', '--max-extra=4')):
            with self.subTest(port=port, flag=flag):
                r = self.run_port(port, f'--sequence={SEQUENCE}', *(RUNS[port] or []), flag)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn('unknown flag ' + flag.split('=')[0] + ':', r.stderr)

    def test_boltz2_method_flag_reaches_af3_exporter(self):
        with tempfile.TemporaryDirectory() as out:
            r = subprocess.run([BINARY, 'af3-featurise', out, '--no-weights', '--family=boltz2',
                                f'--sequence={SEQUENCE}', '--method=md'],
                               cwd=out, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('m batch.method 0', (Path(out) / 'model.idx').read_text().splitlines())
        for flags, said in ((['--method'], '--method takes a value'),
                            (['--method=md', '--method=solution nmr'], '--method is given twice')):
            with self.subTest(flags=flags):
                r = self.run_port('af3', f'--sequence={SEQUENCE}', '--no-weights', '--family=boltz2', *flags)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(said, r.stderr)
        r = self.run_port('af3', f'--sequence={SEQUENCE}', *RUNS['af3'], '--method=md')
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn('unknown flag', r.stderr)
        self.assertIn('--method is supported only by Boltz-2', r.stderr)

    def test_every_known_name_passes(self):
        # (no sequence and no job: past the names, each stops before it reads a file or searches)
        for port in RUNS:
            for name in sorted(known(port) - {'sequence', 'job'}):
                with self.subTest(port=port, name=name):
                    self.assertNotIn('unknown flag', self.run_port(port, f'--{name}=x').stderr)
            for name in ('sequence', 'job'):
                with self.subTest(port=port, name=name):
                    self.assertNotIn('unknown flag', self.run_port(port, f'--{name}=').stderr)
            for flag in ('--msa-server=http://localhost:9', '--ccd-dir=.', '--accept-model-terms=alphafold3'):
                with self.subTest(port=port, flag=flag):
                    self.assertNotIn('unknown flag', self.run_port(port, flag).stderr)

    def test_old_weights_names_pass(self):
        for port, flag in (('af2', '--bundle=x'), ('ef2', '--fold-bundle=x')):
            with self.subTest(port=port, flag=flag):
                self.assertNotIn('unknown flag', self.run_port(port, flag).stderr)

    def test_a_plain_run_still_works(self):
        for port, run in RUNS.items():
            if run is None:
                continue
            with self.subTest(port=port):
                r = self.run_port(port, f'--sequence={SEQUENCE}', *run)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_a_known_name_in_a_form_the_exporter_does_not_read_is_refused(self):
        # (each of these used to featurise with the flag unread, and exit 0)
        for port, run in RUNS.items():
            if run is None:
                continue
            for flags, said in ((['--max-msa', '4'], '--max-msa takes a value'), (['--max-msa'], '--max-msa takes a value'),
                                (['--max-msa=4', '--max-msa=8'], '--max-msa is given twice'),
                                (['--max-msa=8', '--max-msa=4'], '--max-msa is given twice'),
                                (['--annotated-topology=true'], '--annotated-topology takes no value'),
                                (['stray'], 'unexpected argument stray')):
                with self.subTest(port=port, flags=flags):
                    r = self.run_port(port, f'--sequence={SEQUENCE}', *run, *flags)
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn(said, r.stderr)
            with self.subTest(port=port, flags='the same flag twice'):
                r = self.run_port(port, f'--sequence={SEQUENCE}', *run, '--max-msa=4', '--max-msa=4')
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_the_switches_are_the_names_the_exporters_read_bare(self):
        text = (ROOT / 'standalone.h').read_text()
        body = text[text.index('featuriserSwitches() {'):]
        switches = set(re.findall(r'"([a-z0-9-]+)"', body[:body.index('return s;')]))
        # (read by args.has only to refuse the bare form, in the exporter's own sentence)
        refused_bare = {'atomize', 'max-msa', 'template-slots'}
        for port, header in EXPORTERS.items():
            with self.subTest(port=port):
                bare = set(re.findall(r'args\.has\("([a-z0-9-]+)"', (ROOT / header).read_text())) - refused_bare
                self.assertEqual(bare - switches, set())
                valued = set(re.findall(r'args\.(?:option|given)\("([a-z0-9-]+)"', (ROOT / header).read_text()))
                self.assertEqual(valued & switches, set())

    def test_the_lists_hold_every_name_the_exporters_read(self):
        for port, header in EXPORTERS.items():
            with self.subTest(port=port):
                read = set(re.findall(r'args\.(?:option|has)\("([a-z0-9-]+)"', (ROOT / header).read_text()))
                self.assertTrue(read)
                self.assertEqual(read - known(port) - PROCESS, set())


if __name__ == '__main__':
    unittest.main()
