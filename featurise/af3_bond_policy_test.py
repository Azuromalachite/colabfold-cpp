"""CPU declared-bond regressions; LOCALFOLD_TEST_NATIVE names the common binary."""
import copy
import json
import itertools
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from af2_topology_test import entries, integers

BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', Path(__file__).with_name('featurise'))).absolute()
LINEAGE = ('protenix2', 'mol1', 'opendde', 'opendde_v2')


def floats(features, name):
    kind, data = features[name]
    if kind != 't':
        raise ValueError(f'expected float entry for {name!r}, got {kind!r}')
    if len(data) % 4 != 0:
        raise ValueError(f'float entry {name!r} byte length {len(data)} is not a multiple of 4')
    return struct.unpack('<' + 'f' * (len(data) // 4), data)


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

    @unittest.skipUnless(os.environ.get("ATOMWORKS_CASES"), "requires the public AtomWorks matrix")
    def test_opendde_single_sequence_ccd_ligands(self):
        # Stock OpenDDE 1.1.0 and 2.0.0 with use_msa=false use the CCD type
        # in restype, the single query row and its profile. The three A3P
        # ligands in 4NDZ each contribute 27 adenine tokens (AF3 class 22).
        source = Path(os.environ["ATOMWORKS_CASES"]) / "4ndz.cif"
        for family in ("opendde", "opendde_v2"):
            with self.subTest(family=family):
                prepared = self.root / family
                args = [str(BINARY), "prepare-input", f"--input={source}",
                        f"--out={prepared}", f"--family={family}"]
                if ccd := os.environ.get("LOCALFOLD_TEST_CCD"):
                    args.append(f"--ccd={ccd}")
                subprocess.run(args, check=True, capture_output=True, text=True)
                job = json.loads((prepared / "job.json").read_text())
                features = self.export(job, family)
                types = integers(features, "batch.aatype")
                self.assertEqual(len(types), 1927)
                self.assertEqual(types.count(22), 81)
                self.assertEqual(integers(features, "batch.msaPacked"),
                                 tuple((1 << 16) | value for value in types))
                profile = features["batch.profile"][1]
                one_hot = [struct.pack("<31f", *(int(k == value) for k in range(31)))
                           for value in range(31)]
                self.assertEqual(profile, b"".join(one_hot[value] for value in types))

    def edge(self, features, expected):
        kind, data = features.get('batch.bondMatrix', ('t', bytes(16)))
        self.assertEqual(kind, 't')
        matrix = struct.unpack('<' + 'f' * (len(data) // 4), data)
        self.assertEqual(matrix, (0, expected, expected, 0))

    def link(self, features, ends):
        """Each named endpoint is an atom token of its residue and the declared link is a token bond both ways."""
        residues = integers(features, 'batch.residueIndex')
        n = len(residues)
        dense = int(features['batch.dense'][1][0])
        chars = integers(features, 'batch.refAtomNameChars')
        names = [''.join(chr(v + 32) for v in chars[4*t*dense:4*t*dense+4]).strip() for t in range(n)]
        matrix = struct.unpack('<' + 'f' * (n * n), features['batch.bondMatrix'][1])
        for (first, atomA), (second, atomB) in ends:
            self.assertGreater(residues.count(first), 1)    # an endpoint of such a link is atomized
            self.assertGreater(residues.count(second), 1)
            a = next(t for t in range(n) if residues[t] == first and names[t] == atomA)
            b = next(t for t in range(n) if residues[t] == second and names[t] == atomB)
            self.assertEqual((matrix[n*a+b], matrix[n*b+a]), (1, 1))

    def test_protenix_query_rows(self):
        from folding_input_test import request as single_chain
        for family in ('protenix2', 'mol1'):
            with self.subTest(family=family):
                features = self.export(single_chain(), family)
                self.assertEqual(features['batch.sequences'], ('m', ('2',)))
                rows = integers(features, 'batch.msaPacked')
                self.assertEqual(rows[:2], rows[2:])
                self.assertEqual([value & 255 for value in rows], [0, 7, 0, 7])
                self.assertTrue(all(value & (1 << 16) for value in rows))
        # Helico shares the base dialect and has no MSA stack.
        self.assertEqual(self.export(single_chain(), 'helico')['batch.sequences'], ('m', ('1',)))

    @unittest.skipUnless(os.environ.get("ATOMWORKS_CASES"), "requires the public AtomWorks matrix")
    def test_protenix_modified_dna_msa(self):
        # Mol-1 bfc01fa, Protenix v2.0.0, and OpenDDE 1.1/2.0 use the DNA
        # unknown MSA slot (31) on all 21 tokens of 5HC at C:7.
        source = Path(os.environ["ATOMWORKS_CASES"]) / "7psx.cif"
        for family, expected_rows in (('protenix2', 2), ('mol1', 2), ('opendde', 1), ('opendde_v2', 1)):
            with self.subTest(family=family):
                prepared = self.root / family
                args = [str(BINARY), "prepare-input", f"--input={source}",
                        f"--out={prepared}", f"--family={family}"]
                if ccd := os.environ.get("LOCALFOLD_TEST_CCD"):
                    args.append(f"--ccd={ccd}")
                subprocess.run(args, check=True, capture_output=True, text=True)
                features = self.export(json.loads((prepared / "job.json").read_text()), family)
                rows = integers(features, 'batch.msaPacked')
                self.assertEqual(len(rows), expected_rows * 118)
                if expected_rows == 2:
                    self.assertEqual(rows[:118], rows[118:])
                self.assertEqual([i for i, v in enumerate(rows[:118]) if v & 255 == 31],
                                 list(range(85, 106)))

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
                            values = floats(actual, key)
                            self.assertTrue(values, f'{key} is empty')
                            self.assertTrue(all(math.isfinite(v) for v in values), f'{key} has non-finite values')
                            self.assertTrue(any(v != 0.0 for v in values), f'{key} has no non-zero backbone bonds')

    def test_intellifold_connections_and_implicit_backbone(self):
        for topology, reverse in itertools.product((False, True), repeat=2):
            for atoms, positions, expected in (
                    (('SG', 'SG'), (1, 2), 1),
                    (('C', 'N'), (1, 2), int(not topology)),
                    (('C', 'N'), (1, 5), 1)):
                with self.subTest(topology=topology, reverse=reverse, atoms=atoms, positions=positions):
                    job = request(atoms=atoms, positions=positions, topology=topology)
                    if reverse:
                        job['bondedAtomPairs'][0].reverse()
                    self.edge(self.export(job, 'intellifold2'), expected)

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
        # O5'-P is no phosphodiester backbone link (that is O3'-P), so both nucleotides atomize and keep it.
        nucleic = request(atoms=("O5'", 'P'), topology=True)
        nucleic['sequences'] = [{'dna': dict(id='A', sequence='AC')}]
        self.link(self.export(nucleic, 'openbind0'), [((1, "O5'"), (2, 'P'))])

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

    @staticmethod
    def rf3_ligand_job():
        job = request(atoms=('C', 'N'), topology=True)
        job['sequences'].append({'ligand': dict(id='L', ccdCodes=['LIG'])})
        job['userCCD'] = ("data_LIG\n_chem_comp.id LIG\n_chem_comp.type NON-POLYMER\n"
                          "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
                          "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
                          "_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C 0 0 0\n")
        return job

    def test_rf3_copy_is_shared_only_within_the_merged_ligand_unit(self):
        # Symmetry copies count instances of an entity. Links from two
        # residues into one joined ligand must reuse the same copy.
        for joined, reverse in itertools.product((False, True), repeat=2):
            with self.subTest(joined=joined, reverse=reverse):
                job = self.rf3_ligand_job()
                job['sequences'].append({'ligand': dict(id='M', ccdCodes=['LIG'])})
                if reverse:
                    job['sequences'][1:] = job['sequences'][1:][::-1]
                links = job['bondedAtomPairs']
                links.extend([[['A', 1, 'SG'], ['L', 1, 'C1']], [['A', 2, 'SG'], ['M', 1, 'C1']]])
                if joined:
                    links.append([['L', 1, 'C1'], ['M', 1, 'C1']])
                job['bondedAtomTypes'] = ['covale'] * len(links)
                job['bondedAtomOrders'] = ['sing'] * len(links)
                result = self.export(job, 'rosettafold3')
                asym = integers(result, 'batch.asymId')
                entity = integers(result, 'batch.entityId')
                sym = integers(result, 'batch.symId')
                polymer = [i for i, e in enumerate(entity) if e == 1]
                self.assertEqual(len(polymer), 13)
                self.assertEqual({asym[i] for i in polymer}, {1} if joined else {1, 2})
                # Both residues move, so no unit named A survives. AtomWorks
                # numbers L and M by their final identifiers, even for M,L input.
                self.assertEqual([sym[i] for i in polymer], [1] * 6 + [1 if joined else 2] * 7)

    def test_rf3_backbone_does_not_move_atomized_residue_out_of_ligand_unit(self):
        # A sidechain linked to a ligand also has ordinary backbone neighbors.
        # The order and direction of struct_conn rows carry no unit information.
        job = self.rf3_ligand_job()
        backbone, = job['bondedAtomPairs']
        ligand = [['A', 1, 'SG'], ['L', 1, 'C1']]
        job['bondedAtomTypes'].append('covale')
        job['bondedAtomOrders'].append('sing')
        for reverse, ligand_first in itertools.product((False, True), repeat=2):
            with self.subTest(reverse=reverse, ligand_first=ligand_first):
                pair = ligand[::-1] if reverse else ligand
                job['bondedAtomPairs'] = [pair, backbone] if ligand_first else [backbone, pair]
                result = self.export(job, 'rosettafold3')
                # The six atom tokens join L and keep their polymer entity.
                # The second Cys stays on A.
                self.assertEqual(list(integers(result, 'batch.asymId')), [2] * 6 + [1, 2])
                self.assertEqual(list(integers(result, 'batch.entityId')), [1] * 7 + [2])
                self.assertEqual(list(integers(result, 'batch.symId')), [2] * 6 + [1, 1])

    def test_rf3_units_are_numbered_by_their_ids_as_text(self):
        # AtomWorks ranks pn_unit_iid (the chain id with "_1") as text for asym_id,
        # and within each entity for sym_id - bonded or not. Expected values are
        # stock rc-foundry 1.0.0 with atomworks 3.0.4 on the same chains.
        ccd = self.rf3_ligand_job()['userCCD']
        protein = lambda ids, sequence='GSA': {'protein': dict(id=ids, sequence=sequence, unpairedMsa='',
                                                                pairedMsa='', templates=[])}
        cases = [
            ([protein(['B', 'A'])], [2, 1], [2, 1]),
            ([protein(['C', 'A', 'B'])], [3, 1, 2], [3, 1, 2]),
            ([protein(['C', 'A', 'B']), protein('D', 'GSHM')], [3, 1, 2, 4], [3, 1, 2, 1]),
            ([protein(['AA', 'B', 'A'])], [1, 3, 2], [1, 3, 2]),   # "AA_1" < "A_1" < "B_1"
            ([protein('A'), {'ligand': dict(id=['M', 'L'], ccdCodes=['LIG'])}], [1, 3, 2], [1, 2, 1]),
        ]
        for sequences, asym, sym in cases:
            with self.subTest(ids=[e[k]['id'] for e in sequences for k in e]):
                job = dict(name='units', dialect='alphafold3', version=4, modelSeeds=[7],
                           sequences=sequences, userCCD=ccd)
                result = self.export(job, 'rosettafold3')
                source = integers(result, 'batch.outputAsymId')
                tokens = len(integers(result, 'batch.features.asymId'))
                for name, want in (('asym', asym), ('sym', sym)):
                    got = integers(result, f'batch.features.{name}Id')
                    self.assertEqual([got[source.index(c + 1)] for c in range(len(want))], want, name)
                    self.assertEqual(len(set(source[:tokens])), len(want))

    def test_rf3_alignment_follows_the_chain_not_its_asym(self):
        # Renaming chains reorders asym_id but must not move an alignment to
        # another chain: the MSA is placed by each token's own chain.
        def job(first, second):
            def chain(ids, sequence, depth):
                rows = '>q\n%s\n' % sequence + ''.join(
                    '>h%d\n%s\n' % (k, sequence[:k] + ('G' if sequence[k] != 'G' else 'A') + sequence[k + 1:])
                    for k in range(depth))
                return {'protein': dict(id=ids, sequence=sequence, unpairedMsa=rows, pairedMsa='', templates=[])}
            return dict(name='msa', dialect='alphafold3', version=4, modelSeeds=[7],
                        sequences=[chain(first, 'MKTAYIAKQRQISFV', 5), chain(second, 'GSHMLEDPV', 8)])
        ordered, swapped = self.export(job('A', 'B'), 'rosettafold3'), self.export(job('B', 'A'), 'rosettafold3')
        self.assertNotEqual(integers(ordered, 'batch.features.asymId'), integers(swapped, 'batch.features.asymId'))
        msa_keys = ('batch.msa', 'batch.msaPacked', 'batch.profile', 'batch.deletionMean', 'batch.msaMask')
        present_ordered = {name for name in msa_keys if name in ordered}
        present_swapped = {name for name in msa_keys if name in swapped}
        self.assertEqual(present_ordered, present_swapped, 'MSA key set mismatch between chain orderings')
        self.assertTrue(present_ordered, 'no MSA tensors present in RF3 export')
        self.assertIn('batch.msaPacked', present_ordered)
        for name in sorted(present_ordered):
            self.assertEqual(ordered[name], swapped[name], name)
        tokens = len(integers(ordered, 'batch.features.asymId'))
        self.assertEqual(tokens, 24)
        packed = integers(ordered, 'batch.msaPacked')
        self.assertGreater(len(packed), tokens, 'expected multi-row MSA, not a single query row')
        self.assertEqual(len(packed) % tokens, 0)
        rows = len(packed) // tokens
        query = packed[:tokens]
        for label, start, stop in (('first', 0, 15), ('second', 15, 24)):
            has_homolog = any(
                (packed[r * tokens + col] & (1 << 16))
                and (packed[r * tokens + col] & 255) != 21
                and (packed[r * tokens + col] & 255) != (query[col] & 255)
                for r in range(1, rows)
                for col in range(start, stop)
            )
            self.assertTrue(has_homolog, f'missing non-trivial homolog occupancy on {label} chain')

    def test_rf3_sequence_input_units_are_named_A_B(self):
        # A --sequence input names its chains A, B, ... as AtomWorks' chain id
        # generator does, so its units rank in chain order.
        path = self.root / 'sequence'
        path.mkdir()
        result = subprocess.run([str(self.binary), str(path), '--no-weights', '--wide-tokens',
                                 '--family=rosettafold3', '--sequence=GSA:GSHM:GSA', '--seed=7'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        features = entries(path)
        source = integers(features, 'batch.outputAsymId')
        first = [source.index(c) for c in (1, 2, 3)]
        self.assertEqual([integers(features, 'batch.features.asymId')[t] for t in first], [1, 2, 3])
        self.assertEqual([integers(features, 'batch.features.symId')[t] for t in first], [1, 1, 2])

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
        # Only a canonical linear *single* C-to-N link is implicit; a non-single order atomizes both ends and keeps it.
        for order in ('doub', 'trip', '?'):
            job = request(atoms=('N', 'C'), topology=True)
            job['bondedAtomOrders'] = [order]
            self.link(self.export(job, 'openbind0'), [((1, 'N'), (2, 'C'))])
        for atoms in [('N', 'C'), ('N', 'N'), ('C', 'C')]:
            job = request(atoms=atoms, topology=True)
            if atoms == ('N', 'C'):
                # (a metalc bond is no link: colabfold-jax leaves it out of covalent_bond_pairs and the covale-only
                # gathers, so it is the job without the bond)
                job['bondedAtomTypes'] = ['metalc']
                plain = request(atoms=atoms, topology=True)
                for key in ('bondedAtomPairs', 'bondedAtomTypes', 'bondedAtomOrders'):
                    plain.pop(key, None)
                self.assertEqual(self.export(job, 'openbind0'), self.export(plain, 'openbind0'))
            else:
                # N-N and C-C are no backbone link either, whatever the order, so both ends atomize and keep it.
                self.link(self.export(job, 'openbind0'), [((1, atoms[0]), (2, atoms[1]))])
        self.edge(self.export(request(atoms=('N', 'C')), 'openbind0'), 0)
        # The refusal survives for an end that cannot be atomized: an unmodified unknown 'X' has no component to
        # draw atoms from, so a macrocyclic link onto it is unrepresentable rather than merely noncanonical.
        job = request(sequence='XAGVL', atoms=('C', 'N'), topology=True)
        job['bondedAtomPairs'] = [[['A', 5, 'C'], ['A', 1, 'N']]]
        job['modelResidueNumbering']['A'] = list(range(1, 6))
        job['residueNumbering']['A'] = list(range(101, 106))
        self.export(job, 'openbind0', 'both endpoints must be atomized')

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


    def test_opendde_unknown_dna_and_rna_msa_encoding(self):
        # Unknown DNA ('N' -> DN, aatype 30) must map to MSA code 31 for both
        # OpenDDE v1 (single-sequence overwrite) and OpenDDE v2 (unknownMasked
        # clearUnknownMsa), while unknown RNA ('N', aatype 30) stays at code 30.
        job = {
            'name': 'dn_rn_msa',
            'modelSeeds': [1],
            'sequences': [
                {'dna': {'id': 'A', 'sequence': 'ANC'}},
                {'rna': {'id': 'B', 'sequence': 'ANC'}},
            ],
        }
        for family in ('protenix2', 'mol1', 'opendde', 'opendde_v2'):
            with self.subTest(family=family):
                features = self.export(job, family)
                aa = integers(features, 'batch.aatype')
                is_dna = integers(features, 'batch.isDna')
                is_rna = integers(features, 'batch.isRna')
                rows = integers(features, 'batch.msaPacked')
                n_tok = len(aa)
                self.assertEqual(n_tok, 6)
                self.assertEqual((aa[1], is_dna[1], is_rna[1]), (30, 1, 0))
                self.assertEqual((aa[4], is_dna[4], is_rna[4]), (30, 0, 1))
                self.assertEqual(rows[1] & 255, 31)
                self.assertEqual(rows[4] & 255, 30)
                _, prof_bytes = features['batch.profile']
                prof = struct.unpack('<' + 'f' * (len(prof_bytes) // 4), prof_bytes)
                self.assertAlmostEqual(prof[1 * 31 + 30], 1.0)
                self.assertAlmostEqual(prof[4 * 31 + 30], 1.0)

    def test_opendde_template_frame_epsilon(self):
        # Protenix, Mol-1, and OpenDDE 1.1.0/2.0.0 all compute
        # TemplateFeatures.compute_template_unit_vector with +1e-6 after each norm.
        tmpl_cif = (
            "data_T\nloop_\n"
            "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
            "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
            "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
            "_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n"
            "_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n"
            "ATOM 1 N N . ALA A 1 1 ? 0.0 1.458 0.0 1.0 10.0 1 ALA A N 1\n"
            "ATOM 2 C CA . ALA A 1 1 ? 0.0 0.0 0.0 1.0 10.0 1 ALA A CA 1\n"
            "ATOM 3 C C . ALA A 1 1 ? 1.525 0.0 0.0 1.0 10.0 1 ALA A C 1\n"
            "ATOM 4 C CB . ALA A 1 1 ? -0.529 -0.774 -1.205 1.0 10.0 1 ALA A CB 1\n"
            "ATOM 5 N N . ALA A 1 2 ? 0.000001 1.458 0.0 1.0 10.0 2 ALA A N 1\n"
            "ATOM 6 C CA . ALA A 1 2 ? 0.000001 0.0 0.0 1.0 10.0 2 ALA A CA 1\n"
            "ATOM 7 C C . ALA A 1 2 ? 1.525001 0.0 0.0 1.0 10.0 2 ALA A C 1\n"
            "ATOM 8 C CB . ALA A 1 2 ? -0.528999 -0.774 -1.205 1.0 10.0 2 ALA A CB 1\n"
        )
        job = dict(
            name='tmpl_eps', dialect='alphafold3', version=4, modelSeeds=[7],
            sequences=[{'protein': dict(
                id='A', sequence='AA', unpairedMsa='', pairedMsa='',
                templates=[dict(mmcif=tmpl_cif, queryIndices=[0, 1], templateIndices=[0, 1])],
            )}],
        )
        af3 = struct.unpack('<12f', self.export(job, 'alphafold3')['template.0.unitVector'][1])
        self.assertAlmostEqual(af3[3], 1.0, places=5)
        ref = struct.unpack('<12f', self.export(job, 'opendde')['template.0.unitVector'][1])
        self.assertAlmostEqual(ref[3], 0.5, places=5)
        self.assertEqual(struct.unpack('<12f', self.export(job, 'opendde_v2')['template.0.unitVector'][1]), ref)
        for family in ('protenix2', 'mol1'):
            with self.subTest(family=family):
                feat = self.export(job, family)
                idx = integers(feat, 'template.0.featuresIdx')
                vals = struct.unpack(f'<{len(feat["template.0.featuresVal"][1]) // 4}f',
                                     feat['template.0.featuresVal'][1])
                width = len(idx) // 4
                got = []
                for pair in range(4):
                    cols = {idx[pair * width + q]: vals[pair * width + q]
                            for q in range(width) if idx[pair * width + q] >= 0}
                    got.extend([cols.get(104, 0.0), cols.get(105, 0.0), cols.get(106, 0.0)])
                self.assertEqual(tuple(got), ref)

if __name__ == '__main__':
    unittest.main()
