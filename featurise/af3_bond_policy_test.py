"""CPU declared-bond regressions; LOCALFOLD_TEST_NATIVE names the common binary."""
import copy
import json
import itertools
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from af2_topology_test import entries, integers

BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', Path(__file__).with_name('featurise'))).absolute()
LINEAGE = ('protenix2', 'mol1', 'opendde', 'opendde_v2')


def request(sequence='CC', atoms=('SG', 'SG'), positions=(1, 2), topology=False):
    job = dict(name='bonds', dialect='alphafold3', version=4, modelSeeds=[7],
               sequences=[{'protein': dict(id='A', sequence=sequence, unpairedMsa='', pairedMsa='', templates=[])}],
               bondedAtomPairs=[[['A', 1, atoms[0]], ['A', 2, atoms[1]]]],
               modelResidueNumbering={'A': list(positions)},
               residueNumbering={'A': [101, 109]})
    if topology:
        job.update(_bondsAreTopology=True, bondedAtomTypes=['covale'], bondedAtomOrders=['sing'])
    return job


class Af3BondPolicyTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.binary = self.root / 'af3-featurise'
        self.binary.symlink_to(BINARY)
        self.serial = 0

    def export(self, job, family, error=None):
        self.serial += 1
        path = self.root / str(self.serial)
        path.mkdir()
        source = path / 'job.json'
        source.write_text(json.dumps(job))
        command = [str(self.binary), str(path), '--no-weights', '--wide-tokens',
                   f'--family={family}', f'--job={source}', '--seed=7']
        if job.get("_bondsAreTopology"):
            command.append("--annotated-topology")
        if ccd := os.environ.get("LOCALFOLD_TEST_CCD"):
            command.append(f"--ccd={ccd}")
        result = subprocess.run(command, capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse((path / 'model.idx').exists())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return entries(path)

    def edge(self, features, expected):
        kind, data = features.get('batch.bondMatrix', ('t', bytes(16)))
        self.assertEqual(kind, 't')
        matrix = struct.unpack('<' + 'f' * (len(data) // 4), data)
        self.assertEqual(matrix, (0, expected, expected, 0))

    def test_annotated_glycans_keep_reducing_end_oxygen(self):
        for topology in (False, True):
            for acceptor in (None, 'O1', 'C1', 'O4', 'O6'):
                for separate in (False, True):
                    with self.subTest(topology=topology, acceptor=acceptor, separate=separate):
                        job = request(sequence='A', topology=topology)
                        for key in ('modelResidueNumbering', 'residueNumbering'):
                            job.pop(key)
                        job['sequences'].append({'ligand': dict(id='L', ccdCodes=['GLC'] if separate else ['GLC', 'GLC'])})
                        if separate:
                            job['sequences'].append({'ligand': dict(id='M', ccdCodes=['GLC'])})
                        job['bondedAtomPairs'] = [] if acceptor is None else [
                            [['L', 1, acceptor], ['M' if separate else 'L', 1 if separate else 2, 'C1']]]
                        if topology:
                            job['bondedAtomTypes'] = ['covale'] * len(job['bondedAtomPairs'])
                            job['bondedAtomOrders'] = ['sing'] * len(job['bondedAtomPairs'])
                        features = self.export(job, 'alphafold3')
                        chars = integers(features, 'batch.refAtomNameChars')
                        names = [''.join(chr(v + 32) for v in chars[i:i+4]).strip() for i in range(0, len(chars), 4)]
                        expected = int(acceptor == 'O1' or (topology and acceptor != 'C1'))
                        expected += int(topology and acceptor is None)
                        self.assertEqual(names.count('O1'), expected)

    def test_chai_boltz_backbone_projection(self):
        for family in ('chai1', 'boltz2'):
            for kind, sequence, atoms, modification in (
                    ('protein', 'SA', ('C', 'N'), {'ptmType': 'SEP', 'ptmPosition': 1}),
                    ('rna', 'UA', ("O3'", 'P'), {'modificationType': 'PSU', 'basePosition': 1}),
                    ('dna', 'CA', ("O3'", 'P'), {'modificationType': '5HC', 'basePosition': 1})):
                for topology, modified, reverse in itertools.product((False, True), repeat=3):
                    with self.subTest(family=family, kind=kind, topology=topology, modified=modified, reverse=reverse):
                        job = request(atoms=atoms, topology=topology)
                        payload = dict(id='A', sequence=sequence, modifications=[modification] if modified else [])
                        if kind == 'protein':
                            payload.update(unpairedMsa='', pairedMsa='', templates=[])
                        job['sequences'] = [{kind: payload}]
                        if reverse:
                            job['bondedAtomPairs'][0].reverse()
                        actual = self.export(job, family)
                        if topology and not modified:
                            plain = copy.deepcopy(job)
                            for key in ('_bondsAreTopology', 'bondedAtomPairs', 'bondedAtomTypes', 'bondedAtomOrders'):
                                plain.pop(key, None)
                            self.assertEqual(actual, self.export(plain, family))
                        else:
                            key = 'batch.declaredBondMatrix' if family == 'chai1' else 'batch.bondMatrix'
                            self.assertTrue(any(actual[key][1]))

    def test_intellifold_connections_and_implicit_backbone(self):
        for topology in (False, True):
            with self.subTest(topology=topology):
                self.edge(self.export(request(topology=topology), 'intellifold2'), int(topology))
                canonical = request(atoms=('C', 'N'), topology=topology)
                self.edge(self.export(canonical, 'intellifold2'), 0)
                canonical['modelResidueNumbering']['A'] = [1, 5]
                self.edge(self.export(canonical, 'intellifold2'), int(topology))

    def test_openbind_atomizes_only_annotated_nonbackbone_links(self):
        plain = self.export(request(), 'openbind0')
        self.edge(plain, 0)
        linked = self.export(request(topology=True), 'openbind0')
        self.assertEqual(len(integers(linked, 'batch.residueIndex')), 12)
        dense = int(linked['batch.dense'][1][0])
        chars = integers(linked, 'batch.refAtomNameChars')
        names = [''.join(chr(v + 32) for v in chars[4*t*dense:4*t*dense+4]).strip() for t in range(12)]
        a, b = [i for i, name in enumerate(names) if name == 'SG']
        matrix = struct.unpack('<144f', linked['batch.bondMatrix'][1])
        self.assertEqual((matrix[12*a+b], matrix[12*b+a]), (1, 1))
        self.edge(self.export(request(atoms=('C', 'N'), topology=True), 'openbind0'), 0)
        nucleic = request(atoms=("O5'", 'P'), topology=True)
        nucleic['sequences'] = [{'dna': dict(id='A', sequence='AC')}]
        self.export(nucleic, 'openbind0', 'both endpoints must be atomized')

    def test_rf3_refuses_only_unrepresentable_annotated_links(self):
        self.edge(self.export(request(), 'rosettafold3'), 0)  # Existing JSON convention.
        for atoms, order in [(('SG', 'SG'), 'sing'), (('N', 'C'), 'sing'), (('C', 'N'), 'doub')]:
            with self.subTest(atoms=atoms, order=order):
                job = request(atoms=atoms, topology=True)
                job['bondedAtomOrders'] = [order]
                self.export(job, 'rosettafold3', 'two standard residue tokens')
        self.edge(self.export(request(atoms=('C', 'N'), topology=True), 'rosettafold3'), 0)
        for kind, sequence in [('rna', 'AU'), ('dna', 'AT')]:
            with self.subTest(kind=kind):
                job = request(atoms=("O3'", 'P'), topology=True)
                job['sequences'] = [{kind: dict(id='A', sequence=sequence)}]
                self.edge(self.export(job, 'rosettafold3'), 0)
                job['bondedAtomOrders'] = ['doub']
                self.export(job, 'rosettafold3', 'two standard residue tokens')
        # A standard Cys already atomized by a ligand link can retain its SG link.
        job = request(topology=True)
        job['sequences'].append({'ligand': dict(id='L', ccdCodes=['LIG'])})
        job['userCCD'] = ("data_LIG\n_chem_comp.id LIG\n_chem_comp.type NON-POLYMER\n"
                          "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
                          "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
                          "_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C 0 0 0\n")
        job['bondedAtomPairs'].append([['A', 1, 'SG'], ['L', 1, 'C1']])
        job['bondedAtomTypes'].append('covale'); job['bondedAtomOrders'].append('sing')
        features = self.export(job, 'rosettafold3')
        n = len(integers(features, 'batch.residueIndex'))
        self.assertEqual(n, 8)  # Six Cys atom tokens, one residue token, one ligand.
        matrix = struct.unpack('<' + 'f' * (n*n), features['batch.bondMatrix'][1])
        dense = int(features['batch.dense'][1][0]); chars = integers(features, 'batch.refAtomNameChars')
        names = [''.join(chr(v + 32) for v in chars[4*t*dense:4*t*dense+4]).strip() for t in range(n)]
        a = names.index('S')  # RF3 atomized-element naming.
        self.assertEqual((matrix[n*a+6], matrix[n*6+a]), (1, 1))

    def test_openbind_annotated_reversed_and_cyclic_peptides(self):
        for sequence, positions in [('CC', (1, 2)), ('CAC', (1, 3))]:
            for reverse in (False, True):
                with self.subTest(sequence=sequence, reverse=reverse):
                    job = request(sequence=sequence, atoms=('N', 'C'), topology=True)
                    job['modelResidueNumbering']['A'] = list(range(1, len(sequence) + 1))
                    job['residueNumbering']['A'] = list(range(101, 101 + len(sequence)))
                    job['bondedAtomPairs'][0][1][1] = positions[1]
                    if reverse:
                        job['bondedAtomPairs'][0].reverse()
                    features = self.export(job, 'openbind0')
                    residues = integers(features, 'batch.residueIndex')
                    self.assertEqual(residues, (1,) * 6 + ((2,) if len(sequence) == 3 else ()) + (positions[1],) * 6)
                    n = len(residues)
                    dense = int(features['batch.dense'][1][0])
                    chars = integers(features, 'batch.refAtomNameChars')
                    names = [''.join(chr(v + 32) for v in chars[4*t*dense:4*t*dense+4]).strip() for t in range(n)]
                    a = next(t for t in range(n) if residues[t] == 1 and names[t] == 'N')
                    b = next(t for t in range(n) if residues[t] == positions[1] and names[t] == 'C')
                    matrix = struct.unpack('<' + 'f' * (n*n), features['batch.bondMatrix'][1])
                    self.assertEqual((matrix[n*a+b], matrix[n*b+a]), (1, 1))

    def test_openbind_peptide_atomization_guards(self):
        for reverse in (False, True):
            ordinary = request(atoms=('C', 'N'), topology=True)
            if reverse:
                ordinary['bondedAtomPairs'][0].reverse()
            self.edge(self.export(ordinary, 'openbind0'), 0)  # Authored 101/109 is still adjacent.
            ordinary['modelResidueNumbering']['A'] = [1, 5]
            self.export(ordinary, 'openbind0', 'both endpoints must be atomized')
        for order in ('doub', 'trip', '?'):
            job = request(atoms=('N', 'C'), topology=True)
            job['bondedAtomOrders'] = [order]
            self.export(job, 'openbind0', 'both endpoints must be atomized')
        for atoms in [('N', 'C'), ('N', 'N'), ('C', 'C')]:
            job = request(atoms=atoms, topology=True)
            if atoms == ('N', 'C'):
                job['bondedAtomTypes'] = ['metalc']
                self.export(job, 'openbind0', 'does not yet encode coordination bonds')
            else:
                self.export(job, 'openbind0', 'both endpoints must be atomized')
        self.edge(self.export(request(atoms=('N', 'C')), 'openbind0'), 0)

    def test_lineage_refuses_adjacent_noncanonical_links(self):
        for family in LINEAGE:
            for topology in (False, True):
                with self.subTest(family=family, topology=topology):
                    job = request(topology=topology)
                    for _ in range(2):
                        if topology:
                            self.export(job, family, 'non-backbone bond between adjacent polymer residues')
                        else:
                            self.edge(self.export(job, family), 0)  # Unchanged native JSON policy.
                        job['bondedAtomPairs'][0].reverse()

    def test_lineage_keeps_model_gaps_and_interchain_links(self):
        for family in LINEAGE:
            with self.subTest(family=family):
                gap = request(positions=(1, 5), topology=True)
                features = self.export(gap, family)
                self.edge(features, 1)
                self.assertEqual(integers(features, 'batch.residueIndex'), (1, 5))
                gap['modelResidueNumbering']['A'] = [1, 2]
                gap['sequences'][0]['protein']['sequence'] = 'C'
                gap['sequences'].append({'protein': dict(id='B', sequence='C', unpairedMsa='', pairedMsa='', templates=[])})
                gap['modelResidueNumbering'] = {'A': [1], 'B': [1]}
                gap['residueNumbering'] = {'A': [101], 'B': [109]}
                gap['bondedAtomPairs'][0][1] = ['B', 1, 'SG']
                self.edge(self.export(gap, family), 1)

    def test_lineage_canonical_backbone_is_implicit(self):
        for family in LINEAGE:
            with self.subTest(family=family):
                job = request(atoms=('C', 'N'), topology=True)
                actual = self.export(job, family)
                self.edge(actual, 0)
                plain = copy.deepcopy(job)
                for key in ('bondedAtomPairs', 'bondedAtomTypes', 'bondedAtomOrders', '_bondsAreTopology'):
                    plain.pop(key)
                # Declared bonds can remove leaving atoms; consumed token adjacency is unchanged.
                control = self.export(plain, family)
                for key in ('batch.bondMatrix', 'batch.residueIndex', 'batch.aatype'):
                    self.assertEqual(actual.get(key), control.get(key))


if __name__ == '__main__':
    unittest.main()
