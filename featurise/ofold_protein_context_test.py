"""A protein entry's proteinContext is refused by --family=ofold, not dropped.

proteinContext is the full sequence a cropped chain was cut from. job.h's readProteinContext
validates it and af3_extras.h feeds it to the ESM trunk of the families that have one;
bioemu2_features.h refuses it by name. OFold's reader never looked at it: the job featurised,
exit 0, as the crop alone - a malformed context included. The last case is the positive
control, because refusing everything would also pass.

LOCALFOLD_TEST_NATIVE names the common binary (featurise.cpp, dispatched on argv[0]).

    cd featurise && LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 ofold_protein_context_test.py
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
MSA = '>query\n%s\n>hit\nMKTAYIAKQRQISFAK\n' % CHAIN
THREE = {'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS', 'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
         'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO', 'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'}
# the chain is residues 2..17 of an 18-residue parent: a context job.h's readProteinContext takes as it stands
FULL = [THREE[c] for c in 'GS' + CHAIN]


def job(chain=None, **fields):
    entries = [{'protein': dict({'id': 'A', 'sequence': CHAIN}, **(chain or {}))}]
    return dict({'dialect': 'alphafold3', 'version': 1, 'modelSeeds': [7], 'sequences': entries}, **fields)


class OfoldProteinContextTest(unittest.TestCase):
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

    def test_protein_context_is_refused(self):
        context = {'residues': FULL, 'indices': list(range(2, 18))}
        self.refusal(job(chain={'proteinContext': context}), 'proteinContext is not supported')
        # (the context is one the AlphaFold 3 reader takes, so what OFold dropped was a field that reads)
        self.folds(job(chain={'proteinContext': context}), 'alphafold3')

    def test_a_malformed_protein_context_is_refused(self):
        # (job.h refuses this one as "invalid proteinContext": 3 indices for a 16-residue crop)
        self.refusal(job(chain={'proteinContext': {'residues': FULL, 'indices': [0, 1, 2]}}),
                     'proteinContext is not supported')

    def test_a_plain_job_still_folds(self):
        folded = self.folds(job())
        # a description is a field AlphaFold 3 takes and no reader here needs: still accepted, still inert
        self.assertEqual(folded, self.folds(job(chain={'description': 'a probe chain'})))
        # and an inline alignment is still read, so the refusal does not reach a field that works
        self.assertNotEqual(folded, self.folds(job(chain={'unpairedMsa': MSA})))


if __name__ == '__main__':
    unittest.main()
