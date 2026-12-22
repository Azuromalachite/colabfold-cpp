"""Regression tests for cross-stack annotation propagation audit fixes (Bugs 1-7)."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from af2_topology_test import entries, integers
from annotation_transport_test import fields, text
from folding_input_test import BINARY, CIF

CCD = os.environ.get('LOCALFOLD_CCD') or os.environ.get('LOCALFOLD_TEST_CCD', '')


def floats(features, name):
    kind, data = features[name]
    assert kind == 't', (name, kind)
    return struct.unpack('<' + 'f' * (len(data) // 4), data)


def meta(features, name):
    kind, vals = features[name]
    assert kind == 'm', (name, kind)
    return float(vals[0])


class AnnotationAuditRegressionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.af2_weights = self.root / 'af2_ptm_weights'
        self.af2_weights.mkdir()
        (self.af2_weights / 'model.idx').write_text('m meta/multimer 0\n')

    def run_bin(self, *args, error=None):
        proc = subprocess.run([str(BINARY), *map(str, args)], capture_output=True, text=True)
        if error:
            self.assertNotEqual(proc.returncode, 0, f'expected failure containing {error!r}, got stdout={proc.stdout!r}')
            self.assertIn(error, proc.stderr)
            return proc
        self.assertEqual(proc.returncode, 0, f'stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}')
        return proc

    def ccd_flags(self):
        return (f'--ccd={CCD}',) if CCD else ()

    def test_bug2_finalize_output_upgrades_covale_to_metalc(self):
        """Bug 2: finalize-output must upgrade native covale/? to declared metalc/?, while rejecting explicit order conflicts."""
        job = {
            'name': 'metalc_test',
            'modelSeeds': [1],
            'dialect': 'alphafold3',
            'version': 4,
            'sequences': [
                {'protein': {'id': 'A', 'sequence': 'AC', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
                {'ligand': {'id': 'Z', 'ccdCodes': ['ZN']}},
            ],
            'bondedAtomPairs': [[['A', 2, 'SG'], ['Z', 1, 'ZN']]],
            'bondedAtomTypes': ['metalc'],
            'bondedAtomOrders': ['?'],
        }
        job_path = self.root / 'job.json'
        job_path.write_text(json.dumps(job))

        def write_pred(order_val='?'):
            cif_text = (
                'data_pred\n'
                'loop_\n'
                '_atom_site.id\n_atom_site.group_PDB\n_atom_site.type_symbol\n'
                '_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n'
                '_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n'
                '_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n'
                '_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n'
                '1 ATOM N N ALA A 1 1 1 0 0 0 1 90\n'
                '2 ATOM S SG CYS A 1 2 2 2 0 0 1 90\n'
                '3 HETATM ZN ZN ZN Z 2 . 1 4 0 0 1 90\n'
                'loop_\n'
                '_struct_conn.id\n_struct_conn.conn_type_id\n_struct_conn.pdbx_value_order\n'
                '_struct_conn.ptnr1_label_asym_id\n_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_auth_seq_id\n_struct_conn.ptnr1_label_atom_id\n'
                '_struct_conn.ptnr2_label_asym_id\n_struct_conn.ptnr2_label_seq_id\n_struct_conn.ptnr2_auth_seq_id\n_struct_conn.ptnr2_label_atom_id\n'
                f'conn1 covale {order_val} A 2 2 SG Z . 1 ZN\n'
            )
            pred = self.root / 'pred.cif'
            pred.write_text(cif_text)
            (self.root / 'pred_confidences.json').write_text(json.dumps({
                'token_chain_ids': ['A', 'A', 'Z'],
                'token_res_ids': [1, 2, 1],
                'pae': [[1, 2, 3], [2, 1, 2], [3, 2, 1]],
                'atom_plddts': [90, 90, 90],
            }))
            (self.root / 'pred_summary_confidences.json').write_text('{}')
            return pred

        pred = write_pred('?')
        self.run_bin('finalize-output', f'--input={job_path}', f'--out={pred}', '--family=alphafold3')
        out = fields(pred.read_text())
        self.assertEqual(out['_struct_conn.conn_type_id'], ['metalc'])

        # Explicit covalent bond order (sing) must still conflict with declared metalc.
        pred_conflict = write_pred('sing')
        self.run_bin('finalize-output', f'--input={job_path}', f'--out={pred_conflict}', '--family=alphafold3',
                     error='Predicted bond type conflicts with input')

    def test_bug3_ligand_nonzero_auth_seq_id_restore_and_publish(self):
        """Bug 3: Annotated ligand with auth_seq_id != 1 (single & multi-residue, reversed) and preserved auth_seq_id bonds."""
        src_cif = (
            'data_lig\n'
            'loop_\n_entity.id\n_entity.type\n'
            '1 polymer\n2 non-polymer\n3 non-polymer\n'
            'loop_\n_entity_poly.entity_id\n_entity_poly.type\n'
            '1 polypeptide(L)\n'
            'loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n'
            '1 1 ALA\n1 2 GLY\n'
            'loop_\n_struct_asym.id\n_struct_asym.entity_id\n'
            'X 1\nL 2\nM 3\n'
            'loop_\n'
            '_atom_site.id\n_atom_site.group_PDB\n_atom_site.type_symbol\n'
            '_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n'
            '_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n'
            '_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n'
            '_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.condition_hotspot_1_atom\n'
            '1 ATOM N N ALA X 1 1 101 0 0 0 1 0 0\n'
            '2 ATOM C CA ALA X 1 1 101 1 0 0 1 0 0\n'
            '3 ATOM C C ALA X 1 1 101 2 0 0 1 0 0\n'
            '4 ATOM O O ALA X 1 1 101 2 1 0 1 0 0\n'
            '5 ATOM C CB ALA X 1 1 101 1 1 1 1 0 0\n'
            '6 ATOM N N GLY X 1 2 102 3 0 0 1 0 0\n'
            '7 ATOM C CA GLY X 1 2 102 4 0 0 1 0 0\n'
            '8 ATOM C C GLY X 1 2 102 5 0 0 1 0 0\n'
            '9 ATOM O O GLY X 1 2 102 5 1 0 1 0 0\n'
            '10 HETATM ZN ZN ZN L 2 . 301 8 0 0 1 0 1\n'
            '11 HETATM MG MG MG M 3 . 500 10 0 0 1 0 2\n'
            '12 HETATM ZN ZN ZN M 3 . 400 12 0 0 1 0 3\n'
            'loop_\n_condition_distance_2_atom.idx0\n_condition_distance_2_atom.idx1\n_condition_distance_2_atom.val0\n'
            '9 11 4.5\n'
        )
        src_path = self.root / 'src_lig.cif'
        src_path.write_text(src_cif)
        prep_dir = self.root / 'prep_lig'
        self.run_bin('prepare-input', f'--input={src_path}', f'--out={prep_dir}', '--family=alphafold3', *self.ccd_flags())

        raw = fields(src_cif)
        pred_data = {k: list(v) for k, v in raw.items() if k.startswith('_atom_site.') and 'condition_' not in k}
        pred_data['_atom_site.label_asym_id'] = ['A'] * 9 + ['B', 'C', 'C']
        pred_data['_atom_site.auth_seq_id'][9] = '1'
        pred_data['_atom_site.auth_seq_id'][10] = '1'
        pred_data['_atom_site.auth_seq_id'][11] = '2'
        pred_data = {k: list(reversed(v)) for k, v in pred_data.items()}
        pred_path = self.root / 'pred_lig.cif'
        pred_path.write_text(text(pred_data))
        (self.root / 'pred_lig_confidences.json').write_text(json.dumps({
            'token_chain_ids': ['A', 'A', 'B', 'C', 'C'],
            'token_res_ids': [1, 2, 1, 1, 2],
            'pae': [[1] * 5 for _ in range(5)],
            'atom_plddts': [80] * 12,
        }))
        (self.root / 'pred_lig_summary_confidences.json').write_text('{}')
        self.run_bin('finalize-output', f'--input={prep_dir / "job.json"}', f'--out={pred_path}', '--family=alphafold3')
        actual = fields(pred_path.read_text())
        expected_hotspots = list(reversed(raw['_atom_site.condition_hotspot_1_atom']))
        self.assertEqual(actual['_atom_site.condition_hotspot_1_atom'], expected_hotspots)
        self.assertEqual(actual['_condition_distance_2_atom.idx0'], ['2'])
        self.assertEqual(actual['_condition_distance_2_atom.idx1'], ['0'])

        # Part B: Preserved ligand auth_seq_id = 301 in emitted struct_conn resolves declared bond metadata
        job_b = {
            'name': 'lig_preserved_bond',
            'modelSeeds': [1],
            'dialect': 'alphafold3',
            'version': 4,
            'sequences': [
                {'protein': {'id': 'A', 'sequence': 'AC', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
                {'ligand': {'id': 'L', 'ccdCodes': ['ZN']}},
            ],
            'bondedAtomPairs': [[['A', 2, 'SG'], ['L', 1, 'ZN']]],
            'bondedAtomTypes': ['covale'],
            'bondedAtomOrders': ['doub'],
        }
        job_b_path = self.root / 'job_b.json'
        job_b_path.write_text(json.dumps(job_b))
        pred_b = self.root / 'pred_b.cif'
        pred_b.write_text(
            'data_pred_b\n'
            'loop_\n'
            '_atom_site.id\n_atom_site.group_PDB\n_atom_site.type_symbol\n'
            '_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n'
            '_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n'
            '_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n'
            '_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n'
            '1 ATOM N N ALA A 1 1 1 0 0 0 1 90\n'
            '2 ATOM S SG CYS A 1 2 2 2 0 0 1 90\n'
            '3 HETATM ZN ZN ZN L 2 . 301 4 0 0 1 90\n'
            'loop_\n'
            '_struct_conn.id\n_struct_conn.conn_type_id\n_struct_conn.pdbx_value_order\n'
            '_struct_conn.ptnr1_label_asym_id\n_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_auth_seq_id\n_struct_conn.ptnr1_label_atom_id\n'
            '_struct_conn.ptnr2_label_asym_id\n_struct_conn.ptnr2_label_seq_id\n_struct_conn.ptnr2_auth_seq_id\n_struct_conn.ptnr2_label_atom_id\n'
            'conn1 covale ? A 2 2 SG L . 301 ZN\n'
        )
        (self.root / 'pred_b_confidences.json').write_text(json.dumps({
            'token_chain_ids': ['A', 'A', 'L'],
            'token_res_ids': [1, 2, 1],
            'pae': [[1] * 3 for _ in range(3)],
            'atom_plddts': [90, 90, 90],
        }))
        (self.root / 'pred_b_summary_confidences.json').write_text('{}')
        self.run_bin('finalize-output', f'--input={job_b_path}', f'--out={pred_b}', '--family=alphafold3')
        out_b = fields(pred_b.read_text())
        self.assertEqual(out_b['_struct_conn.pdbx_value_order'], ['doub'])

    def test_bug4_authored_negative_nonmonotonic_and_large_residue_numbering(self):
        """Bug 4: Negative, zero, non-monotonic, and >9999 authored residueNumbering must survive prepare-input and all 4 exporters."""
        for label, numbers in [
            ('negative_zero', [-1, 0]),
            ('nonmonotonic', [100, 50]),
            ('above_9999', [10001, 10002]),
        ]:
            with self.subTest(case=label, numbers=numbers):
                cif_data = fields(CIF)
                cif_data['_atom_site.auth_seq_id'] = [str(numbers[0])] * 5 + [str(numbers[1])] * 4
                src = self.root / f'num_{label}.cif'
                src.write_text(text(cif_data))
                prep = self.root / f'prep_{label}'
                self.run_bin('prepare-input', f'--input={src}', f'--out={prep}', '--family=alphafold3', *self.ccd_flags())
                job = json.loads((prep / 'job.json').read_text())
                self.assertEqual(job['residueNumbering'], {'X': numbers})
                self.assertEqual(job['modelResidueNumbering'], {'X': [1, 2]})

                # AF3 exporter
                af3_out = self.root / f'af3_{label}'
                af3_out.mkdir()
                self.run_bin('af3-featurise', str(af3_out), f'--job={prep / "job.json"}',
                             '--no-weights', '--family=af3', '--annotated-topology', *self.ccd_flags())
                pdb_lines = [l for l in (af3_out / 'template.pdb').read_text().splitlines() if l.startswith('ATOM')]
                self.assertEqual(sorted({int(l[22:27]) for l in pdb_lines}), sorted(numbers))
                for l in pdb_lines:
                    float(l[30:38]); float(l[38:46]); float(l[46:54])

                # ESMFold2 exporter
                ef2_out = self.root / f'ef2_{label}'
                ef2_out.mkdir()
                self.run_bin('ef2-featurise', str(ef2_out), f'--job={prep / "job.json"}', '--annotated-topology', *self.ccd_flags())
                ef2_lines = [l for l in (ef2_out / 'pdb.template').read_text().splitlines() if l.startswith('ATOM')]
                self.assertEqual(sorted({int(l[22:27]) for l in ef2_lines}), sorted(numbers))

                # AF2 exporter
                af2_out = self.root / f'af2_{label}'
                af2_out.mkdir()
                self.run_bin('af2-featurise', str(af2_out), f'--job={prep / "job.json"}',
                             f'--weights={self.af2_weights}', '--recycles=1', '--max-msa=4', '--max-extra=4', '--annotated-topology')
                af2_feat = entries(af2_out)
                self.assertEqual(list(integers(af2_feat, 'output_residue_index')), [n - 1 for n in numbers])
                self.assertEqual(list(integers(af2_feat, 'residue_index')), [0, 1])

                # BioEmu2 exporter
                be2_out = self.root / f'be2_{label}'
                be2_out.mkdir()
                self.run_bin('bioemu2-featurise', str(be2_out), f'--job={prep / "job.json"}', '--annotated-topology', *self.ccd_flags())
                be2_lines = [l for l in (be2_out / 'pdb.template').read_text().splitlines() if l.startswith('ATOM')]
                self.assertEqual(sorted({int(l[22:27]) for l in be2_lines}), sorted(numbers))
                for l in be2_lines:
                    float(l[30:38]); float(l[38:46]); float(l[46:54])
                conf = json.loads((be2_out / 'confidence.template.json').read_text())
                self.assertEqual(conf['token_res_ids'], numbers)

        # Duplicate residueNumbering and non-monotonic modelResidueNumbering must still be rejected.
        bad_dup = {
            'name': 'bad_dup', 'modelSeeds': [1], 'dialect': 'alphafold3', 'version': 4,
            'sequences': [{'protein': {'id': 'A', 'sequence': 'AG', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
            'residueNumbering': {'A': [5, 5]},
        }
        p_dup = self.root / 'bad_dup.json'
        p_dup.write_text(json.dumps(bad_dup))
        bad_dup_dir = self.root / 'bad_dup_out'
        bad_dup_dir.mkdir()
        self.run_bin('af3-featurise', str(bad_dup_dir), f'--job={p_dup}', '--no-weights', '--family=af3',
                     *self.ccd_flags(), error='residueNumbering')

        bad_model = {
            'name': 'bad_model', 'modelSeeds': [1], 'dialect': 'alphafold3', 'version': 4,
            'sequences': [{'protein': {'id': 'A', 'sequence': 'AG', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
            'modelResidueNumbering': {'A': [5, 2]},
        }
        p_mod = self.root / 'bad_model.json'
        p_mod.write_text(json.dumps(bad_model))
        bad_mod_dir = self.root / 'bad_model_out'
        bad_mod_dir.mkdir()
        self.run_bin('af3-featurise', str(bad_mod_dir), f'--job={p_mod}', '--no-weights', '--family=af3',
                     *self.ccd_flags(), error='modelResidueNumbering')

    def test_bug5_bioemu2_propagate_from_with_custom_residue_numbering(self):
        """Bug 5: bioemu2-featurise --propagate-from must accept BioEmu2's own pdb.template and custom-numbered CIFs."""
        job = {
            'name': 'be2_prop',
            'modelSeeds': [1],
            'dialect': 'alphafold3',
            'version': 4,
            'sequences': [{'protein': {'id': 'A', 'sequence': 'AG', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
            'residueNumbering': {'A': [101, 102]},
        }
        job_path = self.root / 'be2_prop_job.json'
        job_path.write_text(json.dumps(job))
        base_out = self.root / 'be2_base'
        base_out.mkdir()
        self.run_bin('bioemu2-featurise', str(base_out), f'--job={job_path}', *self.ccd_flags())

        # 1) Propagate directly from BioEmu2's own pdb.template (which carries auth_seq_id 101, 102)
        prop_pdb_out = self.root / 'be2_from_pdb'
        prop_pdb_out.mkdir()
        self.run_bin('bioemu2-featurise', str(prop_pdb_out), f'--job={job_path}',
                     f'--propagate-from={base_out / "pdb.template"}', *self.ccd_flags())
        feat_pdb = entries(prop_pdb_out)
        self.assertIn('x0', feat_pdb)
        self.assertEqual(int(meta(feat_pdb, 'meta/is_dynamics_conditioned')), 1)

        # 2) Propagate from an mmCIF whose auth_seq_id is [101, 102] and label_seq_id is [1, 2]
        cif_frame = CIF.replace(' X ', ' A ')
        cif_path = self.root / 'frame_auth.cif'
        cif_path.write_text(cif_frame)
        prop_cif_out = self.root / 'be2_from_cif'
        prop_cif_out.mkdir()
        self.run_bin('bioemu2-featurise', str(prop_cif_out), f'--job={job_path}',
                     f'--propagate-from={cif_path}', *self.ccd_flags())
        feat_cif = entries(prop_cif_out)
        self.assertIn('x0', feat_cif)
        x0 = floats(feat_cif, 'x0')
        self.assertAlmostEqual(x0[3], 1.4, places=4)

        # 3) Propagate from an mmCIF where BOTH auth_seq_id and label_seq_id are [101, 102]
        cif_both = fields(cif_frame)
        cif_both['_atom_site.label_seq_id'] = list(cif_both['_atom_site.auth_seq_id'])
        cif_both_path = self.root / 'frame_both.cif'
        cif_both_path.write_text(text(cif_both))
        prop_both_out = self.root / 'be2_from_cif_both'
        prop_both_out.mkdir()
        self.run_bin('bioemu2-featurise', str(prop_both_out), f'--job={job_path}',
                     f'--propagate-from={cif_both_path}', *self.ccd_flags())
        feat_both = entries(prop_both_out)
        self.assertIn('x0', feat_both)

    def test_bug6_bioemu2_merged_homomer_a3m_preserves_per_copy_slices(self):
        """Bug 6: Merged 2-copy-wide homomer --a3m must keep distinct per-copy slices, while 1-copy-wide still shares copy 0."""
        job = {
            'name': 'be2_homomer',
            'modelSeeds': [1],
            'dialect': 'alphafold3',
            'version': 4,
            'sequences': [{'protein': {'id': ['A', 'B'], 'sequence': 'ACDEF', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
        }
        job_path = self.root / 'be2_hom.json'
        job_path.write_text(json.dumps(job))

        merged_two = self.root / 'two_copy.a3m'
        merged_two.write_text(
            '>q\nACDEFACDEF\n'
            '>hit_a1\nACDEW-----\n'
            '>hit_b1\n-----ACDEY\n'
            '>hit_b2\n-----ACDEK\n'
            '>hit_b3\n-----ACDER\n'
        )
        out_two = self.root / 'be2_two'
        out_two.mkdir()
        self.run_bin('bioemu2-featurise', str(out_two), f'--job={job_path}', f'--a3m={merged_two}', *self.ccd_flags())
        e_two = entries(out_two)
        T = int(meta(e_two, 'meta/tokens'))
        S = int(meta(e_two, 'meta/msa_rows'))
        mask = integers(e_two, 'msa_mask')
        msa = integers(e_two, 'msa')
        col_a = [msa[r * T + 4] for r in range(S) if mask[r * T + 4]]
        col_b = [msa[r * T + 9] for r in range(S) if mask[r * T + 9]]
        self.assertNotEqual(col_a, col_b, f'Copy A and Copy B collapsed to identical MSA slice: {col_a}')

        merged_one = self.root / 'one_copy.a3m'
        merged_one.write_text('>q\nACDEF\n>hit_a1\nACDEW\n>hit_a2\nACDEY\n')
        out_one = self.root / 'be2_one'
        out_one.mkdir()
        self.run_bin('bioemu2-featurise', str(out_one), f'--job={job_path}', f'--a3m={merged_one}', *self.ccd_flags())
        e_one = entries(out_one)
        T1 = int(meta(e_one, 'meta/tokens'))
        S1 = int(meta(e_one, 'meta/msa_rows'))
        msa1 = integers(e_one, 'msa')
        mask1 = integers(e_one, 'msa_mask')
        col_a1 = [msa1[r * T1 + 4] for r in range(S1) if mask1[r * T1 + 4]]
        col_b1 = [msa1[r * T1 + 9] for r in range(S1) if mask1[r * T1 + 9]]
        self.assertEqual(col_a1, col_b1)
        self.assertGreater(len(set(col_a1)), 1)

    def test_bug7_prepare_input_rna_msa_matches_dialect_support(self):
        """Bug 7: prepare-input must allow RNA MSA for all AF3 dialects that encode it, and refuse protein-only / MSA-free ones."""
        job = {
            'name': 'rna_msa_test',
            'modelSeeds': [1],
            'dialect': 'alphafold3',
            'version': 4,
            'sequences': [
                {'rna': {'id': 'R', 'sequence': 'ACGU', 'unpairedMsa': '>q\nACGU\n>h1\nACGA\n'}},
            ],
        }
        src = self.root / 'rna_msa.json'
        src.write_text(json.dumps(job))
        supported = ('alphafold3', 'af3', 'openbind0', 'rosettafold3', 'protenix2', 'mol1', 'opendde', 'opendde_v2')
        unsupported = ('boltz2', 'intellifold2', 'chai1', 'helico', 'bioemu2', 'esmfold2')
        for fam in supported:
            with self.subTest(supported=fam):
                dest = self.root / f'rna_ok_{fam}'
                self.run_bin('prepare-input', f'--input={src}', f'--out={dest}', f'--family={fam}', *self.ccd_flags())
                out = json.loads((dest / 'job.json').read_text())
                self.assertIn('>h1\nACGA', out['sequences'][0]['rna']['unpairedMsa'])
        for fam in unsupported:
            with self.subTest(unsupported=fam):
                dest = self.root / f'rna_no_{fam}'
                self.run_bin('prepare-input', f'--input={src}', f'--out={dest}', f'--family={fam}',
                             *self.ccd_flags(), error='has no encoder for supplied')


if __name__ == '__main__':
    unittest.main()
