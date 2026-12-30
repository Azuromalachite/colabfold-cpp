"""prepare-input refuses --max-template-date= and --prepared= (a value named and left empty).

`--max-template-date=$CUTOFF` with CUTOFF unset reached resolveJson as an empty cutoff, which it takes for
"no cutoff": a template released after any date was prepared with exit 0. `--prepared=` is option()'s empty
value, not its fallback, and prepareToDir takes an empty path for "write none": the public
prepared_input.cif was written neither where asked nor at its default.

    cd featurise && LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 prepare_input_blank_flags_test.py
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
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


def request(date=None):
    template = dict(mmcif=CIF + (f'_pdbx_audit_revision_history.revision_date {date}\n' if date else ''),
                    queryIndices=[0, 1], templateIndices=[0, 1])
    return dict(name='test', modelSeeds=[7], dialect='alphafold3', version=4,
                sequences=[{'protein': dict(id='X', sequence='AG', unpairedMsa='', pairedMsa='', templates=[template])}])


class PrepareInputBlankFlags(unittest.TestCase):
    def prepare(self, job, *flags):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        (root / 'input.json').write_text(json.dumps(job))
        r = subprocess.run([BINARY, 'prepare-input', f'--input={root / "input.json"}', f'--out={root / "native"}',
                            '--family=alphafold3', *flags], cwd=root, capture_output=True, text=True, timeout=120)
        return r, root

    def test_a_blank_cutoff_is_refused(self):
        # (2031: after any cutoff a caller could have meant)
        r, root = self.prepare(request('2031-06-01'), '--max-template-date=')
        self.assertNotEqual(r.returncode, 0, 'prepare-input took --max-template-date= and prepared the template')
        self.assertIn('max-template-date must be YYYY-MM-DD', r.stderr)
        self.assertFalse((root / 'native' / 'job.json').exists())

    def test_a_blank_cutoff_is_refused_with_no_template_too(self):
        job = request()
        job['sequences'][0]['protein']['templates'] = []
        r, _ = self.prepare(job, '--max-template-date=')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('max-template-date must be YYYY-MM-DD', r.stderr)

    def test_a_given_cutoff_is_still_enforced(self):
        r, _ = self.prepare(request('2031-06-01'), '--max-template-date=2020-01-01')
        self.assertIn('exceeds max-template-date', r.stderr)
        r, root = self.prepare(request('2019-06-01'), '--max-template-date=2020-01-01')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((root / 'native' / 'job.json').exists())
        r, _ = self.prepare(request('2031-06-01'))          # (no cutoff asked for: none enforced)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_a_blank_prepared_path_is_refused(self):
        r, root = self.prepare(request(), '--prepared=')
        self.assertNotEqual(r.returncode, 0, 'prepare-input took --prepared= and wrote no prepared_input.cif')
        self.assertIn('--prepared=: a value left empty', r.stderr)

    def test_the_prepared_path_is_still_honoured(self):
        r, root = self.prepare(request())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((root / 'native' / 'prepared_input.cif').exists())
        r, root = self.prepare(request(), '--prepared=elsewhere/p.cif')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((root / 'elsewhere' / 'p.cif').exists())
        self.assertFalse((root / 'native' / 'prepared_input.cif').exists())


if __name__ == '__main__':
    unittest.main()
