"""A job's residue numbering and _bondsAreTopology are refused by --family=ofold, not dropped.

exportOfold is the one AF3-lineage entrypoint that never calls af3_export.h's
readResidueNumbering, so residueNumbering, modelResidueNumbering and the prepare-input
marker _bondsAreTopology were read as absent: the job featurised, exit 0, numbered 1..n.
The last two cases are the controls: the sibling families do fold a job's model numbering
into model.bin (so the field is not inert and dropping it was the fault), and a job
without these fields still folds (because refusing everything would also pass).

LOCALFOLD_TEST_NATIVE names the common binary (featurise.cpp, dispatched on argv[0]).

    cd featurise && LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 ofold_residue_numbering_test.py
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


class OfoldResidueNumberingTest(unittest.TestCase):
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

    def test_residue_numbering_is_refused(self):
        self.refusal(job(residueNumbering={'A': [101 + i for i in range(16)]}),
                     'residueNumbering is not read')

    def test_model_residue_numbering_is_refused(self):
        self.refusal(job(modelResidueNumbering={'A': [1 + 2 * i for i in range(16)]}),
                     'modelResidueNumbering is not read')

    def test_bonds_are_topology_is_refused(self):
        self.refusal(job(_bondsAreTopology=True), '_bondsAreTopology is reserved for prepare-input')

    def test_the_sibling_families_fold_the_same_numbering(self):
        numbered = job(modelResidueNumbering={'A': [1 + 2 * i for i in range(16)]})
        for family in ('alphafold3', 'bioemu2'):
            self.assertNotEqual(self.folds(job(), family), self.folds(numbered, family))

    def test_a_plain_job_still_folds(self):
        self.folds(job())


if __name__ == '__main__':
    unittest.main()
