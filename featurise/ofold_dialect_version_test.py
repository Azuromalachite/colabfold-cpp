"""A job's dialect `version` is read by the OFold and BioEmu2 readers, not dropped.

Both readers take the job's `dialect` and ignored its `version`. job.h's jobFromJson
refuses a version it does not read for every other family, so a job written for a
future dialect version was caught there and featurised under version 1's rules here,
exit 0. The last case is the positive control, because refusing everything would also
pass: a versionless job and each of versions 1-4 still fold, to one digest.

LOCALFOLD_TEST_NATIVE names the common binary (featurise.cpp, dispatched on argv[0]).

    cd featurise && LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 ofold_dialect_version_test.py
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', Path(__file__).with_name('featurise'))).absolute()
CHAIN = 'MKTAYIAKQRQISFVK'


def job(chain=None, **fields):
    entries = [{'protein': dict({'id': 'A', 'sequence': CHAIN}, **(chain or {}))}]
    return dict({'dialect': 'alphafold3', 'version': 1, 'modelSeeds': [7], 'sequences': entries}, **fields)


class OfoldDialectVersionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.serial = 0

    def port(self, name):
        # (the binary dispatches on argv[0], so each port's link gets its own directory)
        directory = self.root / ('port-' + name)
        directory.mkdir(exist_ok=True)
        link = directory / name
        if not link.exists():
            link.symlink_to(BINARY)
        return link

    def run_job(self, document, family='ofold'):
        """sha256 of this job's model.bin, or ('error', <last line of stderr>).

        A digest, not the bytes: a failing assertEqual on model.bin itself prints megabytes.
        """
        self.serial += 1
        case = self.root / str(self.serial)
        case.mkdir()
        source = case / 'job.json'
        source.write_text(json.dumps(document))
        out = case / 'out'
        if family == 'bioemu2':
            command = [str(self.port('bioemu2-featurise')), str(out), '--job=%s' % source]
        else:
            command = [str(self.port('af3-featurise')), str(out), '--no-weights',
                       '--family=%s' % family, '--job=%s' % source]
        result = subprocess.run(command, capture_output=True, text=True, cwd=str(case))
        if result.returncode != 0:
            return 'error', (result.stderr.strip().splitlines() or ['(no stderr, rc=%d)' % result.returncode])[-1]
        model = out / 'model.bin'
        self.assertTrue(model.exists(), result.stderr)
        return hashlib.sha256(model.read_bytes()).hexdigest()

    def refusal(self, document, wanted, family='ofold'):
        answer = self.run_job(document, family)
        self.assertIsInstance(answer, tuple, '%s featurised the job instead of refusing it' % family)
        self.assertIn(wanted, answer[1])

    def folds(self, document, family='ofold'):
        answer = self.run_job(document, family)
        self.assertNotIsInstance(answer, tuple, 'the positive control was refused: %r' % (answer,))
        return answer

    def test_ofold_refuses_an_unknown_dialect_version(self):
        self.refusal(job(version=99), 'is not one this reader reads', 'ofold')
        self.refusal(job(version=0), 'is not one this reader reads', 'ofold')

    def test_bioemu2_refuses_an_unknown_dialect_version(self):
        self.refusal(job(version=99), 'is not one this reader reads', 'bioemu2')
        self.refusal(job(version=0), 'is not one this reader reads', 'bioemu2')

    def test_a_version_the_reader_reads_still_folds(self):
        for family in ('ofold', 'bioemu2'):
            versionless = {k: v for k, v in job().items() if k != 'version'}
            folded = self.folds(versionless, family)
            for known in (1, 2, 3, 4):
                self.assertEqual(folded, self.folds(job(version=known), family))


if __name__ == '__main__':
    unittest.main()
