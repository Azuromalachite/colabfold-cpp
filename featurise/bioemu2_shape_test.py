"""CPU BioEmu2 job-shape regressions; LOCALFOLD_TEST_NATIVE names the common binary.

Each case compares the whole last stderr line rather than a substring: the guards below answer
jobs that differ only in shape, so a substring of one is satisfied by another and the case would pass
with its own guard deleted.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', Path(__file__).with_name('featurise'))).absolute()
CHAIN = 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ'
CONTACT = {'contact': {'token1': ['A', 3], 'token2': ['B', 4], 'maxDistance': 8}}
NOT_READ = ("Error: BioEmu2: a job's constraints are not read"
            ' - remove them and give the contacts with --contacts')
NO_STACK = 'Error: BioEmu2: chain A has templates, but BioEmu2 has no template stack'
TWO_RESIDUES = 'Error: bondedAtomPairs[0]: A bond joins two different residues'
NO_ENCODER = 'Error: BioEmu2 has no encoder for supplied {} MSA'
RNA = 'AGCUUAGCUAGC'
DNA = 'AGCTTAGCTAGC'
PROTEIN_MSA = '>query\n' + CHAIN + '\n>h1\n' + CHAIN[:-1] + 'A\n'
RNA_MSA = '>query\n' + RNA + '\n>r1\nAGCUUAGCUAGG\n'
NOT_PROTEIN = {'rna': dict(id='R', sequence=RNA), 'dna': dict(id='R', sequence=DNA),
               'ligand': dict(id='R', ccdCodes=['ATP'])}


def request():
    return dict(name='t', dialect='alphafold3', version=1,
                sequences=[{'protein': dict(id='A', sequence=CHAIN)},
                           {'protein': dict(id='B', sequence=CHAIN)}])


def digest(outputs):
    """the exported files as (name, sha256), so a failure names them instead of printing them"""
    return [(name, hashlib.sha256(body).hexdigest()) for name, body in outputs]


def beside(kind, **fields):
    """the two-protein job with one more chain of `kind`, carrying `fields` of its own"""
    job = request()
    job['sequences'].append({kind: dict(NOT_PROTEIN[kind], **fields)})
    return job


class BioEmu2ShapeTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.binary = self.root / 'bioemu2-featurise'
        self.binary.symlink_to(BINARY)
        self.serial = 0

    def export(self, job, error=None):
        self.serial += 1
        path = self.root / str(self.serial)
        path.mkdir()
        source = path / 'job.json'
        source.write_text(json.dumps(job))
        result = subprocess.run([str(self.binary), str(path), f'--job={source}'],
                                capture_output=True, text=True)
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
            return sorted((f.name, f.read_bytes()) for f in path.iterdir() if f.name != 'job.json')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stderr.strip().splitlines()[-1], error)
        return None

    def test_constraints_shape(self):
        # (an object is not an array, so .a is empty: written {...} rather than [{...}] the block walked past
        #  the guard and the job was folded without the contacts it asked for)
        self.export(dict(request(), constraints=CONTACT), error=NOT_READ)
        self.export(dict(request(), constraints=[CONTACT]), error=NOT_READ)

    def test_templates_shape(self):
        job = request()
        job['sequences'][0]['protein']['templates'] = {'mmcif': 'data_x'}
        self.export(job, error=NO_STACK)
        job['sequences'][0]['protein']['templates'] = [{'mmcif': 'data_x'}]
        self.export(job, error=NO_STACK)

    def test_bond_within_one_residue(self):
        # (this set tokenBonds[t*T+t], a token bonded to itself, and the fold went on. The crosslink reader
        #  refuses the same thing, as the shared job reader does for every other family)
        self.export(dict(request(), bondedAtomPairs=[[['A', 3, 'CA'], ['A', 3, 'CB']]]), error=TWO_RESIDUES)

    def test_an_alignment_on_a_chain_that_is_not_a_protein(self):
        # (the MSA stack walks the protein chains alone, so an RNA, DNA or ligand chain's rows had nowhere to
        #  go: the job folded with exit 0 and every output byte-identical to the same job without them, the
        #  alignment's own width never checked. ESMFold2, the other family with no non-protein encoder, refuses
        #  them in these words on its own --job path, folding_input.h gives this family the same sentence on the
        #  resident path, and the three readers in job.h refuse the field by name)
        for kind in ('rna', 'dna', 'ligand'):
            for field in ('unpairedMsa', 'pairedMsa'):
                with self.subTest(kind=kind, field=field):
                    self.export(beside(kind, **{field: RNA_MSA}), error=NO_ENCODER.format(kind.upper()))
            for field in ('unpairedMsaPath', 'pairedMsaPath'):
                with self.subTest(kind=kind, field=field):
                    self.export(beside(kind, **{field: 'hits.a3m'}), error=NO_ENCODER.format(kind.upper()))

    def test_an_empty_alignment_on_such_a_chain_is_the_asked_for_none(self):
        # ("" is the asked-for none everywhere in this reader, and null is the field left out: neither names rows)
        for kind in ('rna', 'dna', 'ligand'):
            with self.subTest(kind=kind):
                bare = digest(self.export(beside(kind)))
                self.assertEqual(bare, digest(self.export(beside(kind, unpairedMsa='', pairedMsa=''))))
                self.assertEqual(bare, digest(self.export(beside(kind, unpairedMsa=None, pairedMsaPath=None))))

    def test_a_protein_alignment_beside_such_a_chain_is_still_read(self):
        # (the guard above reaches every chain of the job, so this pins that it stops at the proteins: a homomer
        #  takes as many rows as its shallowest copy, so both copies carry the alignment here)
        for kind in ('rna', 'dna', 'ligand'):
            with self.subTest(kind=kind):
                job = beside(kind)
                for entry in job['sequences'][:2]:
                    entry['protein']['unpairedMsa'] = PROTEIN_MSA
                self.assertNotEqual(digest(self.export(job)), digest(self.export(beside(kind))))

    def test_a_job_without_them_is_unchanged(self):
        self.assertEqual(self.export(request()), self.export(request()))


if __name__ == '__main__':
    unittest.main()
