"""A job's bondedAtomOrders is checked by --family=ofold, not dropped.

OFold's reader validates bondedAtomTypes against bondedAtomPairs and never looked at
bondedAtomOrders beside it; job.h's validateTypedBonds checks both. So a list of the
wrong length, or holding a word that is no bond order, featurised with nothing said.
An order is publication metadata and changes no feature - the last case holds that,
and is the positive control, because refusing everything would also pass.

LOCALFOLD_TEST_NATIVE names the common binary (featurise.cpp, dispatched on argv[0]).

    cd featurise && LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 ofold_bond_orders_test.py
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


class OfoldBondOrdersTest(unittest.TestCase):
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

    def bonded(self, **fields):
        document = job(**fields)
        document['sequences'].append({'ligand': {'id': 'L', 'ccdCodes': ['ATP']}})
        document['bondedAtomPairs'] = [[['A', 16, 'C'], ['L', 1, 'PG']]]
        return document

    def test_an_unknown_bond_order_is_refused(self):
        self.refusal(self.bonded(bondedAtomOrders=['banana']), 'is not one of sing, doub, trip')

    def test_orders_that_do_not_match_the_pairs_are_refused(self):
        self.refusal(self.bonded(bondedAtomOrders=['sing', 'sing']),
                     'bondedAtomOrders must match bondedAtomPairs')

    def test_an_order_that_is_not_a_string_is_refused(self):
        self.refusal(self.bonded(bondedAtomOrders=[2]), 'a value that is not a string')

    def test_a_stated_order_still_folds_and_changes_no_feature(self):
        # (an order is publication metadata - job.h validateTypedBonds - so it must change nothing)
        plain = self.folds(self.bonded())
        self.assertEqual(plain, self.folds(self.bonded(bondedAtomOrders=['doub'])))
        self.assertEqual(plain, self.folds(self.bonded(bondedAtomOrders=['?'])))


if __name__ == '__main__':
    unittest.main()
