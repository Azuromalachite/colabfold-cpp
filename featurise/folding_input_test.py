"""CPU boundary contract tests: run with the newly built common binary."""
import json
import gzip
import lzma
from pathlib import Path
import subprocess
import tempfile
import os
import struct
import unittest

ROOT = Path(__file__).resolve().parent
BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', ROOT / 'featurise')).absolute()
CIF = '''data_input
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_struct_asym.id
_struct_asym.entity_id
X 1
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ALA
1 2 GLY
loop_
_atom_site.id
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
1 ATOM N N ALA X 1 1 101 0 0 0 1 0
2 ATOM C CA ALA X 1 1 101 1.4 0 0 1 0
3 ATOM C C ALA X 1 1 101 2.4 1 0 1 0
4 ATOM O O ALA X 1 1 101 2.4 2.2 0 1 0
5 ATOM C CB ALA X 1 1 101 1.4 -1 1 1 0
6 ATOM N N GLY X 1 2 102 3.5 0.8 0 1 0
7 ATOM C CA GLY X 1 2 102 4.5 1.7 0 1 0
8 ATOM C C GLY X 1 2 102 5.8 1 0 1 0
9 ATOM O O GLY X 1 2 102 6.6 1.7 0 1 0
#
'''


def request():
    return dict(name='test', modelSeeds=[7], dialect='alphafold3', version=4,
                sequences=[{'protein':dict(id='X',sequence='AG',unpairedMsa='',pairedMsa='',templates=[])}])


def transport(job, mode='json'):
    return f'data_request\n_folding_input.version 1\n_folding_input.mode {mode}\n_folding_input.json\n;{json.dumps(job)}\n;\n'


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.count=0

    def prepare(self, contents, suffix='.json', model='alphafold3', error=None, flags=()):
        source=self.root/f'input{suffix}'
        source.write_text(json.dumps(contents) if isinstance(contents,dict) else contents)
        self.count += 1
        dest=self.root/f'prepared{self.count}'
        proc=subprocess.run([str(BINARY),'prepare-input',f'--input={source}',f'--out={dest}',f'--family={model}',*flags],capture_output=True,text=True)
        if error:
            self.assertNotEqual(proc.returncode,0)
            self.assertIn(error,proc.stderr)
            return
        self.assertEqual(proc.returncode,0,proc.stderr)
        return json.loads((dest/'job.json').read_text())

    def test_json_cif_same_controls(self):
        job=request()
        job['sequences'][0]['protein']['sequence']='KS'
        job.update(constraints=[dict(contact=dict(token1=['X',1],token2=['X',2],maxDistance=8))],
                   crosslinks=[dict(name='DSSO',residue_pairs=[[['X',1],['X',2]]])],
                   bondedAtomPairs=[[['X',1,'C'],['X',2,'N']]],bondedAtomTypes=['covale'],bondedAtomOrders=['sing'])
        for model in ['alphafold3','openbind0','boltz2','intellifold2','rosettafold3','chai1','protenix2','mol1','opendde','opendde_v2','bioemu2']:
            with self.subTest(model=model):
                self.assertEqual(self.prepare(job,model=model),self.prepare(transport(job),'.cif',model))

    def test_file_backed_controls(self):
        (self.root/'msa.a3m').write_text('>query\nAG\n>hit\nA-\n')
        (self.root/'hit.cif').write_text(CIF)
        (self.root/'user.cif').write_text('data_CUS\n_chem_comp.id CUS\n')
        job=request(); b=job['sequences'][0]['protein']; del b['unpairedMsa']
        b['unpairedMsaPath']='msa.a3m'; b['templates']=[dict(mmcifPath='hit.cif',queryIndices=[0,1],templateIndices=[0,1])]
        job['userCCDPath']='user.cif'
        out=self.prepare(job)
        self.assertEqual(out['sequences'][0]['protein']['unpairedMsa'],(self.root/'msa.a3m').read_text())
        self.assertEqual(out['sequences'][0]['protein']['templates'][0]['mmcif'],CIF)
        self.assertNotIn('userCCDPath',out)
        self.assertEqual(self.prepare(transport(job),'.cif'),out)

    def test_legacy_empty_template_mapping(self):
        job = request()
        job['sequences'][0]['protein']['templates'] = [
            dict(mmcif=CIF, queryIndices=[], templateIndices=None)]
        self.assertEqual(self.prepare(job), self.prepare(transport(job), '.cif'))

    def test_compressed_file_backed_controls(self):
        msa = '>query\nAG\n>hit\nA-\n'
        job = request()
        job['sequences'][0]['protein']['unpairedMsa'] = msa
        expected = self.prepare(job)
        for compress in (gzip.compress, lzma.compress):
            with self.subTest(compression=compress.__module__):
                # Magic bytes determine compression, even with a misleading name.
                path = self.root / "quoted ' alignment.data"
                path.write_bytes(compress(msa.encode()))
                body = job['sequences'][0]['protein']
                body.pop('unpairedMsa', None)
                body['unpairedMsaPath'] = path.name
                self.assertEqual(self.prepare(job), expected)

    def test_template_date_is_enforced(self):
        job = request()
        template = dict(mmcif=CIF, queryIndices=[0, 1], templateIndices=[0, 1])
        job['sequences'][0]['protein']['templates'] = [template]
        flag = ('--max-template-date=2020-01-01',)
        self.prepare(job, error='release date is unknown', flags=flag)
        for date, error in [('2019-01-01', None), ('2020-01-01', None),
                            ('2020-01-02', 'exceeds max-template-date')]:
            with self.subTest(date=date):
                template['mmcif'] = CIF + f'_pdbx_audit_revision_history.revision_date {date}\n'
                self.prepare(job, error=error, flags=flag)
        self.prepare(job, error='YYYY-MM-DD', flags=('--max-template-date=2020-02-30',))
        template['coordinateTarget'] = True
        self.prepare(job, flags=flag)  # Authored targets have no database cutoff.

    def test_reserved_topology_and_insertion_codes_refuse_early(self):
        job = request(); job['_bondsAreTopology'] = True
        self.prepare(job, error='reserved for structural')
        self.prepare(CIF + '\n_folding_residue_aliases.comp_id L:1\n', '.cif',
                     error='JAX-prepared residue aliases; use the original CIF')
        # The common CIF reader omits insertion codes; inspect original rows.
        text = CIF.replace('_atom_site.B_iso_or_equiv', '_atom_site.pdbx_PDB_ins_code\n_atom_site.B_iso_or_equiv')
        text = text.replace(' 1 0\n', ' 1 A 0\n')
        self.prepare(text, '.cif', error='insertion codes')

    def test_incomplete_reference_requires_exact_dictionary_chemistry(self):
        atom_header = ('loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n'
                       '_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n')
        bonds = ('loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n'
                 '_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\nCUS C1 N1 SING\n')
        reference = ('data_CUS\n_chem_comp.id CUS\n_chem_comp.type NON-POLYMER\n' + atom_header +
                     '_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n'
                     '_chem_comp_atom.model_Cartn_z\nCUS C1 C 0 0 0 0\nCUS N1 N 0 1.5 0 0\n' + bonds)
        dictionary = self.root / 'components.cif'; dictionary.write_text(reference)
        source = ('data_input\n_chem_comp.id CUS\n_chem_comp.type NON-POLYMER\n' + atom_header +
                  'CUS C1 C 0\nCUS N1 N 0\n' + bonds +
                  'loop_\n_atom_site.id\n_atom_site.group_PDB\n_atom_site.type_symbol\n'
                  '_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n'
                  '_atom_site.label_seq_id\n_atom_site.auth_seq_id\n'
                  '_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n'
                  '1 HETATM C C1 CUS A . 1 4 5 6\n2 HETATM N N1 CUS A . 1 5.5 5 6\n')
        flags = (f'--ccd={dictionary}',)
        prepared = self.prepare(source, '.cif', flags=flags)
        self.assertIn('_chem_comp_atom.model_Cartn_x', prepared['userCCD'])
        for original, changed in [('CUS N1 N 0', 'CUS N1 N 1'), ('CUS C1 C 0', 'CUS C1 C ?'),
                                  ('CUS N1 N 0', 'CUS N1 O 0'), ('CUS C1 N1 SING', 'CUS C1 N1 DOUB'),
                                  ('CUS N1 N 0\n', '')]:
            with self.subTest(change=changed):
                self.prepare(source.replace(original, changed), '.cif', flags=flags,
                             error='incomplete reference conflicts')
        # A mixed CCD table gives non-stereo components null stereo cells.
        # Missing labels make no claim; explicit N/R/S still must match.
        for stereo in ('?', '.', 'N', 'R'):
            with self.subTest(stereo=stereo):
                labelled = source.replace('_chem_comp_atom.charge\n',
                    '_chem_comp_atom.charge\n_chem_comp_atom.pdbx_stereo_config\n')
                labelled = labelled.replace('CUS C1 C 0\n', f'CUS C1 C 0 {stereo}\n')
                labelled = labelled.replace('CUS N1 N 0\n', f'CUS N1 N 0 {stereo}\n')
                self.prepare(labelled, '.cif', flags=flags,
                             error=None if stereo in ('?', '.') else 'incomplete reference conflicts')
        # An unknown charge in both sources still supplies no charge authority.
        dictionary.write_text(reference.replace('CUS C1 C 0', 'CUS C1 C ?'))
        self.prepare(source.replace('CUS C1 C 0', 'CUS C1 C ?'), '.cif', flags=flags,
                     error='incomplete reference conflicts')

    def test_reference_letter_recovery_preserves_authored_chemistry(self):
        atoms = ('loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n'
                 '_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n'
                 '_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n'
                 'CUS N N 0 0 0 0\nCUS CA C 0 1 0 0\nCUS C C 0 2 0 0\n'
                 'CUS O O 0 3 0 0\nCUS CB C 0 1 1 0\n')
        bonds = ('loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n'
                 '_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n'
                 'CUS N CA SING\nCUS CA C SING\nCUS C O DOUB\nCUS CA CB SING\n')
        definition = ('_chem_comp.id CUS\n_chem_comp.type "L-PEPTIDE LINKING"\n'
                      '_chem_comp.mon_nstd_parent_comp_id ALA\n' + atoms + bonds)
        dictionary = self.root / 'components.cif'
        dictionary.write_text('data_CUS\n_chem_comp.one_letter_code Q\n' + definition)
        cases = [('reference', definition, 'Q'),
                 ('coordinates', definition.replace('0 1 1 0', '0 1 2 0'), 'Q'),
                 ('reordered_bond', definition.replace('CUS CA CB SING', 'CUS CB CA SING'), 'Q'),
                 ('hydrogen', definition.replace('CUS CB C 0 1 1 0', 'CUS CB C 0 1 1 0\nCUS H H 0 0 1 0'), 'Q'),
                 ('extra_atom', definition.replace('CUS CB C 0 1 1 0', 'CUS CB C 0 1 1 0\nCUS S S 0 0 1 0'), None),
                 ('charge', definition.replace('CUS CB C 0', 'CUS CB C 1'), None),
                 ('unknown_charge', definition.replace('CUS CB C 0', 'CUS CB C ?'), None),
                 ('bond_order', definition.replace('CUS CA CB SING', 'CUS CA CB DOUB'), None),
                 ('missing_bond', definition.replace('CUS CA CB SING\n', ''), None)]
        cases += [(f'authored_{letter}', f'_chem_comp.one_letter_code {letter}\n' + definition, letter)
                  for letter in ('C', 'X', '?', '.')]
        (self.root / 'CUS.cif').write_text(dictionary.read_text())
        for dictionary_flags in ((f'--ccd={dictionary}',), (f'--ccd-dir={self.root}',),
                                 (f'--ccd-dir={self.root / "empty"}',)):
            for name, reference, expected in cases:
                with self.subTest(case=name, dictionary=dictionary_flags):
                    out = self.prepare(CIF.replace('ALA', 'CUS') + reference, '.cif',
                                       flags=dictionary_flags)['userCCD']
                    if dictionary_flags[0].endswith('/empty') and not name.startswith('authored_'):
                        expected = None
                    if expected is None:
                        self.assertNotIn('_chem_comp.one_letter_code', out)
                    else:
                        self.assertIn(f'_chem_comp.one_letter_code {expected}\n', out)

    def test_structural_sequence_numbering(self):
        out=self.prepare(CIF,'.cif')
        self.assertEqual(out['sequences'][0]['protein']['sequence'],'AG')
        self.assertEqual(out['residueNumbering'],{'X':[101,102]})
        self.assertTrue(out['_bondsAreTopology'])
        self.assertEqual(out['bondedAtomPairs'],[[['X',1,'C'],['X',2,'N']]])

    def test_structural_atom_identity(self):
        def definition(code, atoms, bonds=(), parent='ALA'):
            text = (f'_chem_comp.id {code}\n_chem_comp.type "L-PEPTIDE LINKING"\n'
                    f"_chem_comp.mon_nstd_parent_comp_id {parent}\n#\nloop_\n"
                    '_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.alt_atom_id\n'
                    '_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n'
                    '_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n')
            text += ''.join(f'{code} {name} {alias} {element} 0 {i} 0 0\n'
                            for i, (name, alias, element) in enumerate(atoms))
            if bonds:
                text += ('#\nloop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n'
                         '_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n')
                text += ''.join(f'{code} {a} {b} {order}\n' for a, b, order in bonds)
            return text + '#\n'

        ca_only = '\n'.join(line for line in CIF.splitlines() if ' ATOM ' not in line or ' CA ' in line) + '\n'
        custom = ca_only.replace('ALA', 'CUS').replace('C CA CUS', 'C XYZ CUS')
        mse = CIF.replace('ALA', 'MSE').replace('C CB MSE', 'SE SE MSE')
        mse += definition('MSE', [(a, a, e) for a, e in (
            ('N', 'N'), ('CA', 'C'), ('C', 'C'), ('O', 'O'), ('CB', 'C'), ('CG', 'C'), ('SE', 'SE'), ('CE', 'C'))],
            [('N', 'CA', 'SING'), ('CA', 'C', 'SING'), ('C', 'O', 'DOUB'), ('CA', 'CB', 'SING'),
             ('CB', 'CG', 'SING'), ('CG', 'SE', 'SING'), ('SE', 'CE', 'SING')], parent='MET')
        neutral_n = CIF.replace('_atom_site.B_iso_or_equiv\n', '_atom_site.B_iso_or_equiv\n_atom_site.pdbx_formal_charge\n')
        neutral_n = '\n'.join(line + ' 0' if ' ATOM ' in line else line for line in neutral_n.splitlines()) + '\n'
        neutral_n += definition('GLY', [(a, a, e) for a, e in (
            ('N', 'N'), ('CA', 'C'), ('C', 'C'), ('O', 'O'))],
            [('N', 'CA', 'SING'), ('CA', 'C', 'SING'), ('C', 'O', 'DOUB')], parent='GLY').replace(
                'GLY N N N 0 0 0 0', 'GLY N N N 1 0 0 0')
        invalid = CIF.replace('ALA', 'ASP').replace('C CB ASP', 'C XYZ ASP')
        invalid = invalid.replace('_atom_site.B_iso_or_equiv\n', '_atom_site.B_iso_or_equiv\n_atom_site.auth_atom_id\n')
        # The real invalid control labels carbon XYZ while its author name is CG.
        invalid = '\n'.join(line + ' ' + ('CG' if ' XYZ ' in line else line.split()[3])
                            if ' ATOM ' in line else line for line in invalid.splitlines()) + '\n'
        cases = [
            ('unknown_name', invalid, 'ASP:XYZ'),
            ('wrong_element', CIF.replace('C CA ALA', 'SE CA ALA'), 'element mismatch'),
            ('mse_selenium', mse, None),
            ('custom_atom', custom + definition('CUS', [('XYZ', 'XYZ', 'C')]), None),
            ('custom_alias', custom + definition('CUS', [('C1', 'XYZ', 'C')]), 'CUS:XYZ'),
            ('canonical_name_shadow', ca_only.replace('C CA ALA', 'C XYZ ALA') +
             definition('ALA', [('XYZ', 'XYZ', 'C')]), 'ALA:XYZ'),
            ('canonical_element_shadow', ca_only.replace('C CA ALA', 'SE CA ALA') +
             definition('ALA', [('CA', 'CA', 'SE')]), 'element mismatch'),
            ('missing_backbone', ca_only, None),
            ('crop_gap', ca_only.replace('GLY X 1 2 102', 'GLY X 1 9 109'), None),
            ('terminal_atom', CIF.replace('#\n', '10 ATOM O OXT GLY X 1 2 102 7 2 0 1 0\n#\n'), None),
            ('neutral_product_nitrogen', neutral_n, None),
        ]
        for label, source, error in cases:
            for model in ('alphafold3', 'bioemu2'):
                with self.subTest(case=label, model=model):
                    out = self.prepare(source, '.cif', model, error=error)
                    if label == 'mse_selenium':
                        self.assertEqual(out['sequences'][0]['protein']['modifications'],
                                         [dict(ptmType='MSE', ptmPosition=1)])
                        self.assertRegex(out['userCCD'], r'(?m)^SE SE 0 MSE .* SE[ \t]*$')
        # MSE has a bundled RFD4 definition, but modified-residue exporters use
        # the supplied dictionary. It must not be shadowed by that other table.
        dictionary = self.root / 'mse.cif'
        definition_start = mse.index('_chem_comp.id')
        dictionary.write_text('data_MSE\n' + mse[definition_start:].replace('MSE SE SE SE', 'MSE SE SE S'))
        self.prepare(mse[:definition_start], '.cif', 'bioemu2', error='element mismatch',
                     flags=[f'--ccd={dictionary}'])
        dictionary.write_text('data_ALA\n' + definition('ALA', [('XYZ', 'XYZ', 'C')]))
        self.prepare(ca_only.replace('C CA ALA', 'C XYZ ALA'), '.cif', 'bioemu2', error='ALA:XYZ',
                     flags=[f'--ccd={dictionary}'])
        self.prepare(ca_only, '.cif', 'bioemu2', flags=[f'--ccd={dictionary}'])

    def test_modified_parent_and_crop_gap(self):
        source = ROOT / 'fixtures' / 'modified_backbone_gap.cif'
        out = self.prepare(source.read_text(), '.cif')
        protein, = out['sequences']
        self.assertEqual(protein['protein']['sequence'], 'AGSTDA')
        self.assertEqual(protein['protein']['modifications'], [
            dict(ptmType='SEP', ptmPosition=3), dict(ptmType='TPO', ptmPosition=4)])
        self.assertEqual(out['modelResidueNumbering'], {'A': [1, 2, 3, 4, 5, 9]})
        self.assertEqual(out['bondedAtomPairs'], [
            [['A', i, 'C'], ['A', i + 1, 'N']] for i in range(1, 5)])

    def test_structural_link_capabilities(self):
        source = CIF.replace('ALA', 'CYS').replace('GLY', 'CYS')
        source = source.replace('6 ATOM', '10 ATOM S SG CYS X 1 1 101 2 -2 1 1 0\n6 ATOM')
        source = source.replace('#\n', '11 ATOM C CB CYS X 1 2 102 4 -1 1 1 0\n'
                                '12 ATOM S SG CYS X 1 2 102 4 -2 1 1 0\n#\n')
        def link(order='sing', reverse=False):
            ends = ['X CYS 1 SG', 'X CYS 2 SG']
            if reverse:
                ends.reverse()
            return ('loop_\n_struct_conn.conn_type_id\n'
                    '_struct_conn.ptnr1_label_asym_id\n_struct_conn.ptnr1_label_comp_id\n'
                    '_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_label_atom_id\n'
                    '_struct_conn.ptnr2_label_asym_id\n_struct_conn.ptnr2_label_comp_id\n'
                    '_struct_conn.ptnr2_label_seq_id\n_struct_conn.ptnr2_label_atom_id\n'
                    f'_struct_conn.pdbx_value_order\ncovale {ends[0]} {ends[1]} {order}\n')

        for model in ('boltz2', 'chai1', 'bioemu2'):
            with self.subTest(model=model):
                ordinary = self.prepare(source, '.cif', model)
                self.assertEqual(len(ordinary['bondedAtomPairs']), 1)
                for reverse in (False, True):
                    self.prepare(source + link(reverse=reverse), '.cif', model,
                                 error='cannot represent multiple atom links')
                # A single disulfide is distinct when the peptide link is absent.
                unlinked = '\n'.join(row for row in source.splitlines()
                                     if not row.startswith('3 ATOM C C ')) + '\n'
                single = self.prepare(unlinked + link(), '.cif', model)
                self.assertEqual(single['bondedAtomPairs'], [[['X', 1, 'SG'], ['X', 2, 'SG']]])
                # Modified residues can have separate atom tokens.
                self.prepare((ROOT / 'fixtures/modified_backbone_gap.cif').read_text(), '.cif', model)
                job = self.prepare(source + link(), '.cif')
                job.pop('_bondsAreTopology')
                self.assertEqual(self.prepare(job, model=model), self.prepare(transport(job), '.cif', model))

        for model in ('esmfold2', 'esmfold2_1', 'esmfold2_fast', 'esmfold2_1_fast',
                      'esmfold2_lm300m', 'esmfold2_lm600m'):
            for order in ('sing', 'doub', 'trip'):
                with self.subTest(model=model, order=order):
                    self.prepare(source + link(order), '.cif', model,
                                 error=None if order == 'sing' else 'supports only single inter-residue bonds')
                    job = self.prepare(source + link(order), '.cif')
                    job.pop('_bondsAreTopology')
                    self.assertEqual(self.prepare(job, model=model), self.prepare(transport(job), '.cif', model))

    def test_coordinate_annotation_column_lengths(self):
        for name, keys in [('coordinate', ('val0', 'val1', 'val2')), ('CoordinateGroup', ('val',))]:
            prefix = f'_condition_{name}_1_atom.'
            for bad in keys:
                with self.subTest(name=name, column=bad):
                    columns = ''.join(f'loop_\n{prefix}{k}\n1\n' + ('6\n' if k != bad else '')
                                      for k in ('idx0', *keys))
                    self.prepare(CIF + columns, '.cif', error=f'{bad} length differs from idx0')

    def test_direct_residue_numbering_and_atomize(self):
        def export(*flags, error=None):
            proc = subprocess.run([str(BINARY), 'af3-featurise', str(self.root / 'out'), '--no-weights', *flags],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1 if error else 0, proc.stderr)
            if error:
                self.assertIn(error, proc.stderr)

        for field in ('residueNumbering', 'modelResidueNumbering'):
            for ident, number, error in [({}, 1, 'missing id'), ({'id': None}, 1, 'id'),
                                          ({'id': 'A'}, 2**40, field), ({'id': 'A'}, -2**40, field),
                                          ({'id': 'A'}, 99999, None)]:
                with self.subTest(field=field, ident=ident, number=number):
                    job = {'sequences': [{'protein': {'sequence': 'A', **ident}}], field: {'A': [number]}}
                    source = self.root / 'numbering.json'
                    source.write_text(json.dumps(job))
                    export('--family=alphafold3', f'--job={source}', error=error)
        # (every one of these messages starts "--atomize:", so asking for that prefix alone was answered by
        #  any of them: the int32 check could be dropped and each case was then satisfied by the "no residue"
        #  refusal that follows it, reading an int that from_chars never wrote. Each case names its own.)
        atomize = [('1.5', 'expected an int32 in 1.5'), ('1x@0', 'expected an int32 in 1x'),
                   ('1@0x', 'expected an int32 in 0x'), ('1@', 'expected an int32 in '),
                   ('1@0@0', 'expected position[@chain] in 1@0@0'), ('1e30', 'expected an int32 in 1e30'),
                   ('1@2147483648', 'expected an int32 in 2147483648'),
                   ('1,', 'expected an int32 in '), ('1@0', None)]
        for spec, message in atomize:
            with self.subTest(atomize=spec):
                export('--family=rosettafold3', '--sequence=AC', f'--atomize={spec}',
                       error=None if message is None else f'--atomize: {message}')

    def test_coordinate_template_is_sparse(self):
        out=self.prepare(CIF+'''loop_
_condition_coordinate_1_atom.idx0
_condition_coordinate_1_atom.val0
_condition_coordinate_1_atom.val1
_condition_coordinate_1_atom.val2
1 10 20 30
6 40 50 60
''','.cif')
        t,=out['sequences'][0]['protein']['templates']
        self.assertEqual(t['queryIndices'],[0,1]); self.assertTrue(t['coordinateTarget'])
        self.assertIn('10',t['mmcif']); self.assertIn('40',t['mmcif'])
        # Only selected CA atoms are present, while the complete sequence remains.
        self.assertEqual(t['mmcif'].count(' CA '),2)
        self.assertNotIn(' CB ',t['mmcif'])

    def test_internal_template_uses_one_source_per_group(self):
        group = CIF + '''loop_
_condition_CoordinateGroup_1_atom.idx0
_condition_CoordinateGroup_1_atom.val
1 7
6 7
#
'''
        saved = '''loop_
_condition_InternalCoordinate_1_atom.idx0
_condition_InternalCoordinate_1_atom.val0
_condition_InternalCoordinate_1_atom.val1
_condition_InternalCoordinate_1_atom.val2
'''
        for rows in ('1 10 20 30', '6 40 50 60', '1 10 20 30\n6 . ? .',
                     '1 10 20 30\n6 40 . 60'):
            with self.subTest(rows=rows):
                self.prepare(group + saved + rows + '\n', '.cif',
                             error='Incomplete internal coordinate targets')

        def template(extra):
            job = self.prepare(group + extra, '.cif')
            target, = job['sequences'][0]['protein']['templates']
            self.assertEqual(target['queryIndices'], [0, 1])
            return target['mmcif']

        original = template('')
        self.assertEqual(template(saved + '1 . ? .\n6 nan nan nan\n'), original)
        translated = template(saved + '6 40 50 60\n1 10 20 30\n')
        self.assertNotEqual(translated, original)
        self.assertIn('10 20 30', translated)
        self.assertIn('40 50 60', translated)

    def test_bad_target_numbers_are_not_missing_coordinates(self):
        for name in ('coordinate', 'InternalCoordinate'):
            columns = ''.join(f'_condition_{name}_1_atom.{key}\n'
                              for key in ('idx0', 'val0', 'val1', 'val2'))
            for value in ('broken', '1x', 'inf', '1e400'):
                with self.subTest(name=name, value=value):
                    self.prepare(CIF + 'loop_\n' + columns + f'1 {value} {value} {value}\n',
                                 '.cif', error='Invalid coordinate target')

    def test_af2_template_limit(self):
        templates = [dict(mmcif=CIF.replace('data_input', f'data_hit{i}'),
                          queryIndices=[i % 2], templateIndices=[i % 2]) for i in range(5)]
        for model in ('af2_ptm', 'af2_multimer'):
            for count in range(6):
                with self.subTest(model=model, count=count):
                    controls = dict(chains={'X': dict(templates=templates[:count])})
                    source = CIF + transport(controls, 'controls').split('\n', 1)[1]
                    error = 'four template slots' if count == 5 else None
                    out = self.prepare(source, '.cif', model, error=error)
                    if not error:
                        self.assertEqual(out['sequences'][0]['protein']['templates'], templates[:count])

    def test_public_prepared_cif_relocates_controls(self):
        (self.root / 'msa.a3m').write_text('>query\nAG\n>hit\nA-\n')
        (self.root / 'hit.cif').write_text(CIF)
        control = dict(chains={'X': dict(unpairedMsaPath='msa.a3m', templates=[
            dict(mmcifPath='hit.cif', queryIndices=[0, 1], templateIndices=[0, 1])])})
        source = CIF + transport(control, 'controls').split('\n', 1)[1]
        public = self.root / 'public'
        public.mkdir()
        published = public / 'prepared_input.cif'
        expected = self.prepare(source, '.cif', flags=[f'--prepared={published}'])
        self.assertTrue(published.is_file())
        (self.root / 'msa.a3m').unlink()
        (self.root / 'hit.cif').unlink()
        result = subprocess.run([str(BINARY), 'prepare-input', f'--input={published}',
                                 f'--out={public / "reloaded"}', '--family=alphafold3'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = json.loads((public / 'reloaded/job.json').read_text())
        # The filename supplies the default request name; the controls and
        # chemistry must remain identical after relocation.
        actual['name'] = expected['name']
        self.assertEqual(actual, expected)

    def test_authored_stereochemistry(self):
        # Independently assigned by RDKit AssignStereochemistryFrom3D: R.
        # Mirroring x changes it to S; omitting an explicit neighbor is not a
        # representable authored reference, even if a tag is present.
        for mirror, tag, omit, error in [
                (False, 'R', False, None), (True, 'S', False, None),
                (False, 'S', False, 'conflicts'),
                # (three explicit neighbours: the missing hydrogen ranks lowest and points away, as a lone pair
                # does - colabfold-jax's RDKit adds it implicitly and labels the centre the same way)
                (False, 'R', True, None), (False, 'S', True, 'conflicts')]:
            with self.subTest(mirror=mirror, tag=tag, omit=omit):
                atoms = [('C', 'C', 0, 0, 0), ('F', 'F', 1, -1, -1),
                         ('CL', 'Cl', -1, 1, -1), ('BR', 'Br', -1, -1, 1),
                         ('I', 'I', 1, 1, 1)]
                if omit:
                    atoms = [a for a in atoms if a[0] != 'F']
                ccd = 'data_STER\n_chem_comp.id STER\n_chem_comp.type NON-POLYMER\n'
                ccd += ('loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n'
                        '_chem_comp_atom.charge\n_chem_comp_atom.pdbx_stereo_config\n'
                        '_chem_comp_atom.pdbx_model_Cartn_x_ideal\n'
                        '_chem_comp_atom.pdbx_model_Cartn_y_ideal\n'
                        '_chem_comp_atom.pdbx_model_Cartn_z_ideal\n')
                for name, element, x, y, z in atoms:
                    ccd += f'{name} {element} 0 {tag if name == "C" else "N"} {(-x if mirror else x)} {y} {z}\n'
                ccd += ('loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n'
                        '_chem_comp_bond.value_order\n')
                ccd += ''.join(f'C {a[0]} SING\n' for a in atoms[1:])
                job = request()
                job['sequences'] = [{'ligand': dict(id='L', ccdCodes=['STER'])}]
                job['userCCD'] = ccd
                self.prepare(job, error=error)

    def test_direct_native_ccd_element_symbols(self):
        for symbol, atomic_number in [('QQ', None), ('X', 0), ('Se', 34), ('C', 6)]:
            ccd = ('data_CUS\n_chem_comp.id CUS\n_chem_comp.type NON-POLYMER\nloop_\n'
                   '_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n'
                   '_chem_comp_atom.charge\n_chem_comp_atom.model_Cartn_x\n'
                   '_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n'
                   f'CUS Q1 {symbol} 0 0 0 0\n')
            job = request()
            job.update(sequences=[{'ligand': dict(id='L', ccdCodes=['CUS'])}], userCCD=ccd)
            # JSON preparation can preserve a reference without consuming it.
            # Direct feature export must validate the actual parsed component.
            self.prepare(job)
            source = self.root / f'{symbol}.json'
            source.write_text(json.dumps(job))
            for port in ('af3', 'bioemu2'):
                with self.subTest(symbol=symbol, port=port):
                    out = self.root / f'{symbol}-{port}'
                    family = ['--no-weights', '--family=alphafold3'] if port == 'af3' else []
                    result = subprocess.run([str(BINARY), f'{port}-featurise', str(out), *family,
                                             '--annotated-topology', f'--job={source}'],
                                            capture_output=True, text=True)
                    if atomic_number is None:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn('no atomic number for element QQ', result.stderr)
                        continue
                    self.assertEqual(result.returncode, 0, result.stderr)
                    blob = (out / 'model.bin').read_bytes()
                    fields = {}
                    for line in (out / 'model.idx').read_text().splitlines():
                        kind, key, *parts = line.split()
                        if kind not in ('i', 't'):
                            continue
                        offset, count = map(int, parts)
                        fields[key] = struct.unpack_from('<' + ('i' if kind == 'i' else 'f') * count, blob, 4 * offset)
                    element, mask = ('batch.refElement', 'batch.refMask') if port == 'af3' else ('element', 'atom_pad_mask')
                    self.assertEqual([z for z, present in zip(fields[element], fields[mask]) if present], [atomic_number])

    def test_direct_native_reader_keeps_coordination_out(self):
        # (a metalc bond reaches no family's features but rosettafold3's - colabfold-jax leaves it out of
        # covalent_bond_pairs and every covale-only gather, and rf3 keeps it in its retained bond graph, which is not built
        # here and so is refused by name): the job's features are the job's without the bond
        plain = request()
        typed = request()
        typed.update(bondedAtomPairs=[[['X', 1, 'C'], ['X', 2, 'N']]],
                     bondedAtomTypes=['metalc'], bondedAtomOrders=['sing'])
        for name, job in (('plain', plain), ('typed', typed)):
            (self.root / f'{name}.json').write_text(json.dumps(job))
        for port, family in (('af3', 'af3'), ('bioemu2', 'af3'), ('af3', 'rosettafold3')):
            with self.subTest(port=port, family=family):
                out = {}
                for name in ('plain', 'typed'):
                    dest = self.root / f'features-{port}-{family}-{name}'
                    flags = ['--no-weights', f'--family={family}'] if port == 'af3' else []
                    result = subprocess.run([str(BINARY), f'{port}-featurise', str(dest), *flags,
                                             f'--job={self.root / (name + ".json")}'], capture_output=True, text=True)
                    out[name] = (result, dest)
                result, dest = out['typed']
                if family == 'rosettafold3':
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('coordination', result.stderr)
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                for file in ('model.idx', 'model.bin'):
                    self.assertEqual((dest / file).read_bytes(), (out['plain'][1] / file).read_bytes())

    def test_refusals(self):
        cases=[]
        for field in ['unpairedMsa','pairedMsa','templates']:
            job=request();job['sequences'][0]['protein'][field]=None
            cases.append((job,'requests a database search'))
        job=request();job['sequences'][0]['protein']['unpairedMsa']='>q\nAG\n>bad\nAAA\n';cases.append((job,'aligned length 3'))
        # (a metalc bond is read, as colabfold-jax's folding_input reads it, and carried to the featuriser, which leaves it
        # out of every family's features but rosettafold3's - test_direct_native_reader_keeps_coordination_out)
        job=request();job['bondedAtomPairs']=[[['X',1,'SG'],['X',2,'N']]];job['bondedAtomTypes']=['metalc']
        self.assertEqual(self.prepare(job)['bondedAtomTypes'],['metalc'])
        job=request();job['modelSeeds']=[1,2]
        prepared_multi=self.prepare(job)
        self.assertEqual(prepared_multi['modelSeeds'],[1,2])
        for single_seed_model in ('af2_ptm', 'esmfold2', 'bioemu2'):
            with self.subTest(model=single_seed_model):
                self.prepare(job,model=single_seed_model,error='one seed')
        job=request();job['name']='../bad';cases.append((job,'filename'))
        for contents,error in cases:
            with self.subTest(error=error): self.prepare(contents,error=error)
        self.prepare('{"name":"one","name":"two"}',error='Duplicate JSON key')
        for bad,error in [(transport(request()).replace('version 1','version 2'),'Unsupported folding_input version'),
                          (transport(request())+'_atom_site.id 1\n','must contain only folding_input'),
                          (CIF+'loop_\n_extra.a\n_extra.b\n1\n','Incomplete CIF loop'),
                          (CIF+"_extra.a 'unterminated",'Unterminated CIF quoted value'),
                          (CIF+'_extra.a\n;unterminated','Unterminated CIF multiline value')]:
            self.prepare(bad,'.cif',error=error)

    def test_unknown_family_is_refused(self):
        # (every refusal at this boundary is keyed on the family's name, and a spelling none of them matched was
        #  prepared as alphafold3, exit 0: --family=bioemu kept the two seeds bioemu2 is refused, and --family=af2
        #  wrote none of the --a3m files af2-featurise then asks for)
        job = request(); job['modelSeeds'] = [1, 2]
        self.prepare(job, model='bioemu2', error='one seed')
        for family in ('bioemu', 'BioEmu2', 'ef2', 'esmfold2_bogus', 'af2', 'alphafold2', 'blotz2', ''):
            with self.subTest(family=family):
                self.prepare(job, model=family, error=f'unknown --family={family}; known: af2_ptm')
        self.prepare(request(), flags=['--family'], error='--family takes a value')
        # An alias af3-featurise takes is read as its family, so that family's refusals answer it.
        self.assertEqual(self.prepare(request(), model='af3'), self.prepare(request(), model='alphafold3'))
        source = CIF.replace('ALA', 'CYS').replace('GLY', 'CYS')
        source = source.replace('6 ATOM', '10 ATOM S SG CYS X 1 1 101 2 -2 1 1 0\n6 ATOM')
        source = source.replace('#\n', '11 ATOM C CB CYS X 1 2 102 4 -1 1 1 0\n'
                                '12 ATOM S SG CYS X 1 2 102 4 -2 1 1 0\n#\n')
        source += ('loop_\n_struct_conn.conn_type_id\n'
                   '_struct_conn.ptnr1_label_asym_id\n_struct_conn.ptnr1_label_comp_id\n'
                   '_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_label_atom_id\n'
                   '_struct_conn.ptnr2_label_asym_id\n_struct_conn.ptnr2_label_comp_id\n'
                   '_struct_conn.ptnr2_label_seq_id\n_struct_conn.ptnr2_label_atom_id\n'
                   '_struct_conn.pdbx_value_order\ncovale X CYS 1 SG X CYS 2 SG sing\n')
        for family in ('chai1', 'chai'):
            with self.subTest(family=family):
                self.prepare(source, '.cif', family, error='chai1 cannot represent multiple atom links')

    def test_esmfold2_protein_msa_policy(self):
        msa = '>query\nAG\n>hit\nA-\n'
        (self.root / 'chain.a3m').write_text(msa)
        for model in ('esmfold2', 'esmfold2_1', 'esmfold2_fast', 'esmfold2_1_fast'):
            with self.subTest(model=model, kind='protein-json'):
                job = request()
                job['sequences'][0]['protein']['unpairedMsa'] = msa
                out = self.prepare(job, model=model)
                self.assertEqual(out['sequences'][0]['protein']['unpairedMsa'], msa)
            with self.subTest(model=model, kind='protein-cif'):
                source = CIF + '_msa_paths_by_chain_id.X chain.a3m\n'
                out = self.prepare(source, '.cif', model=model)
                self.assertEqual(out['sequences'][0]['protein']['unpairedMsa'], msa)
            with self.subTest(model=model, kind='rna-json'):
                job = request()
                job['sequences'] = [{'rna': dict(id='R', sequence='AC', unpairedMsa='>q\nAC\n>h\nAU\n')}]
                self.prepare(job, model=model, error='has no encoder for supplied RNA MSA')
        for model in ('esmfold2_lm600m', 'esmfold2_lm300m'):
            with self.subTest(model=model, kind='protein-json'):
                job = request()
                job['sequences'][0]['protein']['unpairedMsa'] = msa
                self.prepare(job, model=model, error='has no encoder for supplied MSA')

    def test_prepared_cif_msa_paths_roundtrip_and_sandbox_paths(self):
        msa = '>query\nAG\n>hit\nA-\n'
        (self.root / 'chain.a3m').write_text(msa)
        source = CIF + '_msa_paths_by_chain_id.X chain.a3m\n'
        public = self.root / 'public_msa'
        public.mkdir()
        published = public / 'prepared_input.cif'
        expected = self.prepare(source, '.cif', flags=[f'--prepared={published}'])
        self.assertTrue(published.is_file())
        self.assertIn(str((self.root / 'chain.a3m').resolve()), published.read_text())
        reloaded = subprocess.run(
            [str(BINARY), 'prepare-input', f'--input={published}', f'--out={public / "reloaded"}', '--family=alphafold3'],
            capture_output=True, text=True)
        self.assertEqual(reloaded.returncode, 0, reloaded.stderr)
        actual = json.loads((public / 'reloaded/job.json').read_text())
        actual['name'] = expected['name']
        self.assertEqual(actual, expected)

        # --sandbox-paths accepts job-relative paths inside the job directory
        job_ok = request()
        job_ok['sequences'][0]['protein'].pop('unpairedMsa')
        job_ok['sequences'][0]['protein']['unpairedMsaPath'] = 'chain.a3m'
        ok = self.prepare(job_ok, flags=['--sandbox-paths'])
        self.assertEqual(ok['sequences'][0]['protein']['unpairedMsa'], msa)

        # --sandbox-paths rejects absolute paths, ../ traversal, and escaping symlinks
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: (outside / 'ext.a3m').unlink(missing_ok=True) or outside.rmdir())
        (outside / 'ext.a3m').write_text(msa)
        (self.root / 'escape_link.a3m').symlink_to(outside / 'ext.a3m')
        for bad_path, expected_err in [
            ('/etc/passwd', 'relative path'),
            ('../' + outside.name + '/ext.a3m', 'escapes the job directory'),
            ('escape_link.a3m', 'escapes the job directory'),
        ]:
            with self.subTest(bad_path=bad_path):
                bad_job = request()
                bad_job['sequences'][0]['protein'].pop('unpairedMsa')
                bad_job['sequences'][0]['protein']['unpairedMsaPath'] = bad_path
                self.prepare(bad_job, flags=['--sandbox-paths'], error=expected_err)

        # --sandbox-paths reads only its presence, so a value must be refused rather than dropped: written
        # --sandbox-paths=true it was read as absent, and the job it was meant to confine was prepared
        # without the confinement, exit 0. Either spelling is refused, naming the form that works.
        for valued in ['--sandbox-paths=true', '--sandbox-paths=false']:
            with self.subTest(valued=valued):
                confined = request()
                confined['sequences'][0]['protein'].pop('unpairedMsa')
                confined['sequences'][0]['protein']['unpairedMsaPath'] = '/etc/passwd'
                self.prepare(confined, flags=[valued], error='--sandbox-paths takes no value')


if __name__=='__main__': unittest.main(verbosity=2)
