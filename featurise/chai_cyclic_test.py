"""CPU Chai-1 cyclic input regressions; LOCALFOLD_TEST_NATIVE names the common binary."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from af2_topology_test import entries, integers

BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', Path(__file__).with_name('featurise'))).absolute()
PERIOD = 'batch.features.cyclicPeriod'
OFOLD_PERIOD = 'ofold.cyclic_period'


def request():
    return dict(name='cyclic', dialect='alphafold3', version=4, modelSeeds=[7],
                sequences=[{'protein': dict(id='PEP', sequence='GAAL', unpairedMsa='', pairedMsa='', templates=[])}])


class ChaiCyclicTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.binary = self.root / 'af3-featurise'
        self.binary.symlink_to(BINARY)
        self.serial = 0

    def export(self, job=None, flags=(), error=None, family='chai1'):
        self.serial += 1
        path = self.root / str(self.serial)
        path.mkdir()
        command = [str(self.binary), str(path), '--no-weights', '--wide-tokens',
                   f'--family={family}', '--seed=7']
        if job is not None:
            source = path / 'job.json'
            source.write_text(json.dumps(job))
            command.append(f'--job={source}')
        command.extend(flags)
        result = subprocess.run(command, capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse((path / 'model.idx').exists())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return entries(path)

    def test_only_periods_change(self):
        job = request()
        plain = self.export(job)
        job['cyclicChains'] = ['PEP']
        cyclic = self.export(job)
        self.assertEqual(integers(cyclic, PERIOD), (4,) * 4)
        self.assertEqual(plain, {k: v for k, v in cyclic.items() if k != PERIOD})
        self.assertEqual(cyclic, self.export([job]))
        job['cyclicChains'] = []
        self.assertEqual(plain, self.export(job))

    def test_cli_and_json_select_same_chain(self):
        job = request()
        job['sequences'].insert(0, {'protein': dict(id='TARGET', sequence='ACDEFG', unpairedMsa='', pairedMsa='', templates=[])})
        cli = self.export(job, ['--cyclic-chains=1'])
        job['cyclicChains'] = ['PEP', 'PEP']
        named = self.export(job)
        self.assertEqual(cli, named)
        self.assertEqual(integers(named, PERIOD), (0,) * 6 + (4,) * 4)
        sequence = self.export(flags=['--sequence=ACDEFG:GAAL', '--cyclic-chains=1'])
        self.assertEqual(integers(sequence, PERIOD), (0,) * 6 + (4,) * 4)
        both = self.export(job, ['--cyclic-chains=0'])
        self.assertEqual(integers(both, PERIOD), (6,) * 6 + (4,) * 4)

    def test_homomer_copies_and_polymer_first_order(self):
        job = request()
        job['sequences'][0]['protein']['id'] = ['COPY', 'PEP']
        # A custom ligand avoids any component download, and appears before the proteins in JSON.
        job['sequences'].insert(0, {'ligand': dict(id='L', ccdCodes=['ZION'])})
        job['userCCD'] = ('data_ZION\n_chem_comp.id ZION\n_chem_comp.type NON-POLYMER\n'
                          'loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n'
                          '_chem_comp_atom.pdbx_model_Cartn_x_ideal\n'
                          '_chem_comp_atom.pdbx_model_Cartn_y_ideal\n'
                          '_chem_comp_atom.pdbx_model_Cartn_z_ideal\nNA NA 0 0 0\n')
        job['cyclicChains'] = ['PEP']
        self.export(job, error='names some of the copies')
        job['cyclicChains'] = ['COPY', 'PEP']
        self.assertEqual(integers(self.export(job), PERIOD), (4,) * 8 + (0,))

    def test_ofold_shares_the_copies_and_chain_id_rules(self):
        # OFold reads the job itself (ofold_features.h inputFromJob), deliberately: job.h's reader refuses what
        # AlphaFold 3's own takes. The cyclicChains rules still have to agree, so pin them on this family too.
        job = request()
        job['sequences'][0]['protein']['id'] = ['COPY', 'PEP']
        job['cyclicChains'] = ['PEP']
        self.export(job, error='names some of the copies', family='ofold')
        job['cyclicChains'] = [0]
        self.export(job, error='is not a string', family='ofold')
        job['cyclicChains'] = ['COPY', 'PEP']
        self.assertEqual(integers(self.export(job, family='ofold'), OFOLD_PERIOD), (4,) * 8)
        # an entry marked cyclic is the rule's own way out, as it is for every other family
        del job['cyclicChains']
        job['sequences'][0]['protein']['cyclic'] = True
        self.assertEqual(integers(self.export(job, family='ofold'), OFOLD_PERIOD), (4,) * 8)

    def test_atomized_modification_uses_residue_count(self):
        job = request()
        job['sequences'][0]['protein']['modifications'] = [dict(ptmType='ZZZ', ptmPosition=2)]
        job['userCCD'] = ('data_ZZZ\n_chem_comp.id ZZZ\n_chem_comp.type "L-PEPTIDE LINKING"\n'
                          'loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n'
                          '_chem_comp_atom.pdbx_model_Cartn_x_ideal\n'
                          '_chem_comp_atom.pdbx_model_Cartn_y_ideal\n'
                          '_chem_comp_atom.pdbx_model_Cartn_z_ideal\nN N 0 0 0\nC C 1 0 0\n')
        job['cyclicChains'] = ['PEP']
        features = self.export(job)
        self.assertEqual(integers(features, PERIOD), (4,) * 5)
        self.assertEqual(integers(features, 'batch.features.residueIndex'), (1, 2, 2, 3, 4))

    def test_numbering_keeps_period_equal_to_sequence_length(self):
        job = request()
        job['cyclicChains'] = ['PEP']
        job['modelResidueNumbering'] = {'PEP': [1, 2, 7, 8]}
        features = self.export(job)
        self.assertEqual(integers(features, PERIOD), (4,) * 4)
        self.assertEqual(integers(features, 'batch.features.residueIndex'), (1, 2, 7, 8))

    def test_explicit_bonds_and_contacts_are_preserved(self):
        job = request()
        job['bondedAtomPairs'] = [[['PEP', 1, 'N'], ['PEP', 4, 'C']]]
        job['constraints'] = [{'contact': {'token1': ['PEP', 1], 'token2': ['PEP', 4], 'maxDistance': 4.0}}]
        plain = self.export(job)
        job['cyclicChains'] = ['PEP']
        cyclic = self.export(job)
        self.assertIn('batch.declaredBondMatrix', cyclic)
        self.assertIn('batch.tokenDistanceRestraint', cyclic)
        self.assertEqual(plain, {k: v for k, v in cyclic.items() if k != PERIOD})

    def test_refusals(self):
        for flags, message in [(['--cyclic-chains'], 'takes a comma-separated'),
                               (['--cyclic-chains='], 'takes a comma-separated'),
                               (['--cyclic-chains=1'], 'no polymer chain'),
                               (['--cyclic-chains=-1'], 'takes a comma-separated'),
                               (['--cyclic-chains=0,'], 'takes a comma-separated'),
                               (['--cyclic-chains=PEP'], 'takes a comma-separated')]:
            with self.subTest(flags=flags):
                self.export(request(), flags, error=message)
        for value, message in [('PEP', 'is a list of chain ids'), ([0], 'is not a string'),
                               (['UNKNOWN'], 'no chain "UNKNOWN"')]:
            job = request()
            job['cyclicChains'] = value
            self.export(job, error=message)
        job = request()
        job['sequences'].append({'rna': dict(id='RNA', sequence='ACGU')})
        job['cyclicChains'] = ['RNA']
        self.assertEqual(integers(self.export(job), PERIOD), (0,) * 4 + (4,) * 4)
        del job['cyclicChains']
        self.assertEqual(integers(self.export(job, ['--cyclic-chains=1']), PERIOD), (0,) * 4 + (4,) * 4)
        job = request()
        job['cyclicChains'] = ['PEP']
        for family in ('alphafold3', 'boltz2', 'protenix2'):
            self.assertEqual(integers(self.export(job, family=family), PERIOD), (4,) * 4)
        self.export(job, family='helixfold3', error='reads no residue offset')


if __name__ == '__main__':
    unittest.main()
