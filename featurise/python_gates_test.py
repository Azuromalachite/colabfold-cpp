"""Pure-Python unit tests for featurise gate scripts (no binaries, no network, no GPU)."""
import array
import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import check_blob_pins
import numbering_gate
import protenix_template_gate


def write_protenix_export(dest, asym, passes_spec):
    """Write a minimal model.idx + model.bin matching protenix_template_gate.read_export."""
    words = bytearray()
    lines = [f'm batch.tokens {len(asym)}', f'm template.passes {len(passes_spec)}']

    def add_array(kind, name, code, values):
        offset = len(words) // 4
        arr = array.array('f', values) if code == 'f' else array.array('i', values)
        words.extend(arr.tobytes())
        lines.append(f'{kind} {name} {offset} {len(arr)}')

    add_array('i', 'batch.asymId', 'i', asym)
    for k, spec in enumerate(passes_spec):
        lines.append(f'm template.{k}.repeat {spec["repeat"]}')
        lines.append(f'm template.{k}.featuresK {spec["width"]}')
        add_array('i', f'template.{k}.aatype', 'i', spec['aatype'])
        add_array('i', f'template.{k}.featuresIdx', 'i', spec['inds'])
        add_array('f', f'template.{k}.featuresVal', 'f', spec['vals'])
    (dest / 'model.idx').write_text('\n'.join(lines) + '\n')
    (dest / 'model.bin').write_bytes(words)


def make_sparse_pass(aatype, repeat=1, extra_cols=None, override=None):
    """Build valid sparse Protenix/Mol restype one-hot rows for a single pass."""
    n = len(aatype)
    remap = protenix_template_gate.REMAP
    extra = extra_cols or []
    width = max(2 + len(extra), 1)
    inds = []
    vals = []
    for i in range(n):
        for j in range(n):
            entries = [(40 + remap[aatype[j]], 1.0), (72 + remap[aatype[i]], 1.0)] + list(extra)
            if override is not None:
                entries = override(i, j, entries)
            assert len(entries) <= width
            for col, val in entries:
                inds.append(col)
                vals.append(val)
            for _ in range(width - len(entries)):
                inds.append(-1)
                vals.append(0.0)
    return {'repeat': repeat, 'width': width, 'aatype': list(aatype), 'inds': inds, 'vals': vals}


def valid_protenix_passes(count, asym=(1, 1, 2), aligned=(3, 5)):
    """Build valid 4-slot Protenix/Mol template passes for count in (0, 1, 2)."""
    n_first = sum(1 for a in asym if a == asym[0])
    n_other = len(asym) - n_first
    assert len(aligned) == n_first
    if count == 0:
        return [
            make_sparse_pass([21] * len(asym), repeat=1),
            make_sparse_pass([0] * len(asym), repeat=3),
        ]
    passes = [make_sparse_pass(list(aligned) + [21] * n_other, repeat=1)]
    for _ in range(1, count):
        passes.append(make_sparse_pass(list(aligned) + [0] * n_other, repeat=1))
    if count < 4:
        passes.append(make_sparse_pass([0] * len(asym), repeat=4 - count))
    return passes


def sample_protenix_job():
    return {
        'name': 'gate-test',
        'modelSeeds': [1],
        'dialect': 'alphafold3',
        'version': 1,
        'sequences': [
            {'protein': {'id': 'A', 'sequence': 'AC', 'templates': [{'mmcif': 'data_t\n#'}]}},
            {'protein': {'id': 'B', 'sequence': 'D', 'templates': []}},
        ],
    }


class ProtenixTemplateGateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_load_job_accepts_valid_dict_and_single_element_list(self):
        job = sample_protenix_job()
        self.assertEqual(protenix_template_gate.load_job(job), job)
        self.assertEqual(protenix_template_gate.load_job([job]), job)
        with_ligand = {
            'sequences': [
                {'protein': {'id': ['A'], 'sequence': 'AC', 'templates': [{'mmcif': 'data_t\n#'}]}},
                {'ligand': {'id': 'B', 'ccdCodes': ['ATP']}},
            ],
        }
        self.assertEqual(protenix_template_gate.load_job(with_ligand), with_ligand)

    def test_load_job_rejects_invalid_shapes_empty_templates_and_single_chain(self):
        base = sample_protenix_job()
        bad_cases = [
            ('empty list', []),
            ('two jobs', [base, base]),
            ('not a dict', 'not-a-job'),
            ('empty sequences', {'sequences': []}),
            ('first not protein', {'sequences': [{'ligand': {'id': 'A', 'ccdCodes': ['ATP']}},
                                                 {'protein': {'id': 'B', 'sequence': 'AC'}}]}),
            ('multi-copy first protein', {
                'sequences': [
                    {'protein': {'id': ['A', 'C'], 'sequence': 'AC', 'templates': [{'mmcif': 'x'}]}},
                    {'protein': {'id': 'B', 'sequence': 'D'}},
                ],
            }),
            ('empty templates', {
                'sequences': [
                    {'protein': {'id': 'A', 'sequence': 'AC', 'templates': []}},
                    {'protein': {'id': 'B', 'sequence': 'D'}},
                ],
            }),
            ('missing templates', {
                'sequences': [
                    {'protein': {'id': 'A', 'sequence': 'AC'}},
                    {'protein': {'id': 'B', 'sequence': 'D'}},
                ],
            }),
            ('single chain', {
                'sequences': [
                    {'protein': {'id': 'A', 'sequence': 'AC', 'templates': [{'mmcif': 'x'}]}},
                ],
            }),
            ('second chain also templated', {
                'sequences': [
                    {'protein': {'id': 'A', 'sequence': 'AC', 'templates': [{'mmcif': 'x'}]}},
                    {'protein': {'id': 'B', 'sequence': 'D', 'templates': [{'mmcif': 'y'}]}},
                ],
            }),
        ]
        for label, payload in bad_cases:
            with self.subTest(label=label), self.assertRaises((TypeError, ValueError)):
                protenix_template_gate.load_job(payload)

    def test_build_variant_does_not_mutate_original(self):
        job = sample_protenix_job()
        job['sequences'][0]['protein']['templates'].append({'mmcif': 'second'})
        for count in (0, 1, 2):
            variant = protenix_template_gate.build_variant(job, count)
            self.assertEqual(len(variant['sequences'][0]['protein']['templates']), count)
        self.assertEqual(len(job['sequences'][0]['protein']['templates']), 2)

    def test_check_export_accepts_valid_protenix_and_mol_layouts(self):
        for family in ('protenix2', 'mol1'):
            for count in (0, 1, 2):
                dest = self.root / f'{family}-{count}'
                dest.mkdir()
                passes = valid_protenix_passes(count)
                # Verify extra non-restype columns (e.g. distogram / unit vector) and explicit 0.0 are allowed.
                passes[0] = make_sparse_pass(
                    passes[0]['aatype'],
                    repeat=passes[0]['repeat'],
                    extra_cols=[(5, 1.0), (104, -0.5), (40 + 30, 0.0)],
                )
                write_protenix_export(dest, [1, 1, 2], passes)
                report = protenix_template_gate.check_export(dest, family, count)
                self.assertEqual(report, {'family': family, 'real_templates': count, 'slots': 4, 'tokens': 3})

    def test_check_export_rejects_single_chain_batch(self):
        dest = self.root / 'single-chain'
        dest.mkdir()
        passes = [make_sparse_pass([21, 21], repeat=1), make_sparse_pass([0, 0], repeat=3)]
        write_protenix_export(dest, [1, 1], passes)
        with self.assertRaises(AssertionError):
            protenix_template_gate.check_export(dest, 'protenix2', 0)

    def test_check_export_rejects_vacuous_all_gap_active_slot(self):
        dest = self.root / 'vacuous-active'
        dest.mkdir()
        passes = [make_sparse_pass([21, 21, 21], repeat=1), make_sparse_pass([0, 0, 0], repeat=3)]
        write_protenix_export(dest, [1, 1, 2], passes)
        with self.assertRaises(AssertionError):
            protenix_template_gate.check_export(dest, 'protenix2', 1)

    def test_check_export_rejects_zeroed_second_active_slot(self):
        dest = self.root / 'zeroed-second'
        dest.mkdir()
        passes = [
            make_sparse_pass([3, 5, 21], repeat=1),
            make_sparse_pass([0, 0, 0], repeat=1),
            make_sparse_pass([0, 0, 0], repeat=2),
        ]
        write_protenix_export(dest, [1, 1, 2], passes)
        with self.assertRaises(AssertionError):
            protenix_template_gate.check_export(dest, 'protenix2', 2)

    def test_check_export_rejects_non_binary_and_nan_one_hot_values(self):
        for label, bad_val in (
            ('nan', float('nan')),
            ('pos-inf', float('inf')),
            ('neg-inf', float('-inf')),
            ('negative', -1.0),
            ('above-one', 2.5),
            ('fractional', 0.5),
            ('zero-only', 0.0),
        ):
            with self.subTest(label=label):
                dest = self.root / f'bad-{label}'
                dest.mkdir()
                passes = valid_protenix_passes(1)
                passes[0] = make_sparse_pass(
                    passes[0]['aatype'],
                    override=lambda i, j, entries, v=bad_val: (
                        [(entries[0][0], v), entries[1]] if (i, j) == (0, 0) else entries
                    ),
                )
                write_protenix_export(dest, [1, 1, 2], passes)
                with self.assertRaises(AssertionError):
                    protenix_template_gate.check_export(dest, 'protenix2', 1)

    def test_check_export_rejects_duplicate_and_double_hot_columns(self):
        # Double 1.0 in the same restype band
        dest_double = self.root / 'double-hot'
        dest_double.mkdir()
        passes = valid_protenix_passes(1)
        passes[0] = make_sparse_pass(
            passes[0]['aatype'],
            extra_cols=[(40 + 19, 1.0)],
        )
        write_protenix_export(dest_double, [1, 1, 2], passes)
        with self.assertRaises(AssertionError):
            protenix_template_gate.check_export(dest_double, 'mol1', 1)

        # Duplicate column index hiding a corrupted value before 1.0
        dest_dup = self.root / 'dup-col'
        dest_dup.mkdir()
        passes = valid_protenix_passes(1)
        passes[0] = make_sparse_pass(
            passes[0]['aatype'],
            extra_cols=[(0, 0.0)],
            override=lambda i, j, entries: (
                [(entries[0][0], 2.5), entries[0], entries[1]] if (i, j) == (0, 0) else entries
            ),
        )
        write_protenix_export(dest_dup, [1, 1, 2], passes)
        with self.assertRaises(AssertionError):
            protenix_template_gate.check_export(dest_dup, 'mol1', 1)

    def test_check_export_rejects_bad_aatype_padding_and_slot_count(self):
        # Negative aatype must not wrap around REMAP[-1]
        dest_neg = self.root / 'neg-aatype'
        dest_neg.mkdir()
        passes = valid_protenix_passes(1)
        passes[0]['aatype'] = [-1, 5, 21]
        write_protenix_export(dest_neg, [1, 1, 2], passes)
        with self.assertRaises(AssertionError):
            protenix_template_gate.check_export(dest_neg, 'protenix2', 1)

        # Wrong total slot count (3 instead of 4)
        dest_slots = self.root / 'three-slots'
        dest_slots.mkdir()
        passes_3 = [make_sparse_pass([21, 21, 21], repeat=1), make_sparse_pass([0, 0, 0], repeat=2)]
        write_protenix_export(dest_slots, [1, 1, 2], passes_3)
        with self.assertRaises(AssertionError):
            protenix_template_gate.check_export(dest_slots, 'protenix2', 0)

        # Untemplated chain wrong padding in slot 0 (0 instead of 21)
        dest_untemplated = self.root / 'bad-untemplated'
        dest_untemplated.mkdir()
        passes_u = valid_protenix_passes(1)
        passes_u[0] = make_sparse_pass([3, 5, 0], repeat=1)
        write_protenix_export(dest_untemplated, [1, 1, 2], passes_u)
        with self.assertRaises(AssertionError):
            protenix_template_gate.check_export(dest_untemplated, 'protenix2', 1)

    def test_main_runs_end_to_end_on_list_wrapped_job(self):
        job_path = self.root / 'job.json'
        job_path.write_text(json.dumps([sample_protenix_job()]))
        out_dir = self.root / 'out'

        def fake_run(cmd, stdout=None, stderr=None, check=False):
            dest = Path(cmd[1])
            job_arg = next(a.split('=', 1)[1] for a in cmd if a.startswith('--job='))
            written = json.loads(Path(job_arg).read_text())
            count = len(written['sequences'][0]['protein']['templates'])
            write_protenix_export(dest, [1, 1, 2], valid_protenix_passes(count))
            return mock.Mock(returncode=0)

        buf = io.StringIO()
        with (
            mock.patch.object(protenix_template_gate.subprocess, 'run', side_effect=fake_run),
            contextlib.redirect_stdout(buf),
        ):
            protenix_template_gate.main([
                '--binary', '/fake/af3-featurise',
                '--ccd', '/fake/components.cif',
                '--job', str(job_path),
                '--out', str(out_dir),
            ])
        reports = json.loads(buf.getvalue())
        self.assertEqual(len(reports), 6)
        self.assertEqual(json.loads((out_dir / 'report.json').read_text()), reports)


class CheckBlobPinsTest(unittest.TestCase):
    def run_pins(self, argv, blobs, commits=None, oids=None):
        commits = commits if commits is not None else []
        oids = oids if oids is not None else {}

        def fake_run(cmd, check=False, capture_output=False, text=False):
            self.assertEqual(cmd[1:], ['dump-tables'])
            return mock.Mock(stdout=json.dumps({'blobs': blobs}), returncode=0)

        def fake_get(url, body=None):
            if '/paths-info/' in url:
                assert body is not None
                rev = url.rsplit('/', 1)[1]
                path = body['paths'][0]
                digest = oids.get((rev, path))
                if digest is None:
                    return []
                return [{'path': path, 'lfs': {'oid': digest}}]
            if '/commits/' in url:
                return commits
            raise AssertionError(f'unexpected URL {url}')

        out = io.StringIO()
        with (
            mock.patch.object(check_blob_pins.subprocess, 'run', side_effect=fake_run),
            mock.patch.object(check_blob_pins, 'get', side_effect=fake_get),
            contextlib.redirect_stdout(out),
        ):
            check_blob_pins.main(argv)
        return out.getvalue()

    def test_parse_args_accepts_valid_and_rejects_malformed(self):
        self.assertEqual(check_blob_pins.parse_args(['./featurise']), ('./featurise', None))
        self.assertEqual(check_blob_pins.parse_args(['./featurise', '--since=protenix2']),
                         ('./featurise', 'protenix2'))
        for bad in (
            [],
            ['--typo'],
            ['--since=foo'],
            ['--since=foo', './featurise'],
            ['./featurise', '--since', 'protenix2'],
            ['./featurise', '--typo'],
            ['./featurise', '--since='],
            ['./featurise', '--since=   '],
            ['./featurise', '--since=a', '--since=b'],
        ):
            with self.subTest(argv=bad):
                with self.assertRaises(SystemExit) as ctx:
                    check_blob_pins.parse_args(bad)
                self.assertNotEqual(ctx.exception.code, 0)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                check_blob_pins.parse_args(['--help'])
            self.assertEqual(ctx.exception.code, 0)

    def test_since_tracks_companion_changes_too(self):
        rev = 'cccc3333'
        blobs = {
            'revision': rev,
            'files': [{'name': 'boltz2', 'file': 'boltz2.bin', 'companion': 'boltz2.json', 'since': 'aaaa1111'}],
        }
        commits = [
            {'id': 'cccc3333', 'title': 'bump unrelated model'},
            {'id': 'bbbb2222', 'title': 'update boltz2 companion'},
            {'id': 'aaaa1111', 'title': 'initial boltz2 bin and companion'},
        ]
        oids = {
            ('cccc3333', 'boltz2.bin'): 'bin-v1',
            ('cccc3333', 'boltz2.json'): 'comp-v2',
            ('bbbb2222', 'boltz2.bin'): 'bin-v1',
            ('bbbb2222', 'boltz2.json'): 'comp-v2',
            ('aaaa1111', 'boltz2.bin'): 'bin-v1',
            ('aaaa1111', 'boltz2.json'): 'comp-v1',
        }
        output = self.run_pins(['./featurise', '--since=boltz2'], blobs, commits, oids)
        self.assertIn('bbbb2222', output)
        self.assertIn('boltz2.bin', output)
        self.assertIn('boltz2.json', output)
        self.assertNotIn('aaaa1111', output)

    def test_since_stops_when_companion_was_absent_in_older_commit(self):
        rev = 'bbbb2222'
        blobs = {
            'revision': rev,
            'files': [{'name': 'm', 'file': 'm.bin', 'companion': 'm.json', 'since': 'aaaa1111'}],
        }
        commits = [
            {'id': 'bbbb2222', 'title': 'add companion'},
            {'id': 'aaaa1111', 'title': 'only bin'},
        ]
        oids = {
            ('bbbb2222', 'm.bin'): 'bin-v1',
            ('bbbb2222', 'm.json'): 'comp-v1',
            ('aaaa1111', 'm.bin'): 'bin-v1',
        }
        output = self.run_pins(['./featurise', '--since=m'], blobs, commits, oids)
        self.assertIn('bbbb2222', output)

    def test_since_fails_when_file_or_companion_missing_at_revision(self):
        rev = 'bbbb2222'
        blobs = {
            'revision': rev,
            'files': [{'name': 'm', 'file': 'm.bin', 'companion': 'm.json', 'since': 'aaaa1111'}],
        }
        commits = [
            {'id': 'bbbb2222', 'title': 'head'},
            {'id': 'aaaa1111', 'title': 'old'},
        ]
        # Neither file nor companion present: must NOT match None == None back to aaaa1111
        with self.assertRaises(SystemExit) as ctx:
            self.run_pins(['./featurise', '--since=m'], blobs, commits, {})
        self.assertIn('is not in af3-any-model', str(ctx.exception))

        # Main file present, companion missing at revision
        with self.assertRaises(SystemExit) as ctx:
            self.run_pins(['./featurise', '--since=m'], blobs, commits, {('bbbb2222', 'm.bin'): 'bin-v1'})
        self.assertIn('m.json', str(ctx.exception))

    def test_since_fails_cleanly_when_no_commit_matches(self):
        rev = 'bbbb2222'
        blobs = {
            'revision': rev,
            'files': [{'name': 'm', 'file': 'm.bin', 'companion': '', 'since': 'aaaa1111'}],
        }
        # Empty commit history
        with self.assertRaises(SystemExit) as ctx:
            self.run_pins(['./featurise', '--since=m'], blobs, [], {('bbbb2222', 'm.bin'): 'bin-v1'})
        self.assertIn('no commit in history', str(ctx.exception))

        # Newest commit does not match revision OID
        commits = [{'id': 'cccc3333', 'title': 'other'}]
        with self.assertRaises(SystemExit) as ctx:
            self.run_pins(
                ['./featurise', '--since=m'],
                blobs,
                commits,
                {('bbbb2222', 'm.bin'): 'bin-v1', ('cccc3333', 'm.bin'): 'bin-v0'},
            )
        self.assertIn('no commit in history', str(ctx.exception))

    def test_since_tracks_main_file_change_and_unknown_name(self):
        rev = 'cccc3333'
        blobs = {
            'revision': rev,
            'files': [{'name': 'boltz2', 'file': 'boltz2.bin', 'companion': 'boltz2.json', 'since': 'aaaa1111'}],
        }
        commits = [
            {'id': 'cccc3333', 'title': 'update boltz2 main bin'},
            {'id': 'bbbb2222', 'title': 'older bin'},
        ]
        oids = {
            ('cccc3333', 'boltz2.bin'): 'bin-v2',
            ('cccc3333', 'boltz2.json'): 'comp-v1',
            ('bbbb2222', 'boltz2.bin'): 'bin-v1',
            ('bbbb2222', 'boltz2.json'): 'comp-v1',
        }
        output = self.run_pins(['./featurise', '--since=boltz2'], blobs, commits, oids)
        self.assertIn('cccc3333', output)
        self.assertNotIn('bbbb2222', output)

        with self.assertRaises(SystemExit) as ctx:
            self.run_pins(['./featurise', '--since=missing'], blobs, commits, oids)
        self.assertIn('no file named missing', str(ctx.exception))

    def test_verify_mode_checks_both_file_and_companion(self):
        rev = 'bbbb2222'
        blobs = {
            'revision': rev,
            'files': [{'name': 'm', 'file': 'm.bin', 'companion': 'm.json', 'since': 'aaaa1111'}],
        }
        ok_oids = {
            ('bbbb2222', 'm.bin'): 'bin-v1',
            ('aaaa1111', 'm.bin'): 'bin-v1',
            ('bbbb2222', 'm.json'): 'comp-v1',
            ('aaaa1111', 'm.json'): 'comp-v1',
        }
        output = self.run_pins(['./featurise'], blobs, oids=ok_oids)
        self.assertIn('2 af3-any-model files (1 entries)', output)

        bad_oids = {**ok_oids, ('bbbb2222', 'm.json'): 'comp-v2'}
        with self.assertRaises(SystemExit) as ctx:
            self.run_pins(['./featurise'], blobs, oids=bad_oids)
        self.assertIn('1 of 2 af3-any-model files', str(ctx.exception))


def _pdb_chain_char(ids, asym):
    """Mirror featurise/pdb.h buildPdbText chainChar rule."""
    chains = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    own = bool(ids) and all(len(c) == 1 for c in ids)
    if own and 1 <= asym <= len(ids):
        return ids[asym - 1]
    return chains[(asym - 1) % len(chains)]


def _atom_line(record, serial, atom_name, res_name, chain_char, res_num):
    return f'{record:<6}{serial:5d} {atom_name:<4} {res_name:>3} {chain_char}{res_num:4d}       0.000   0.000   0.000  1.00  0.00           C'


def _link_line(c1, r1, c2, r2):
    return f'LINK         SG  CYS {c1}{r1:4d}                 SG  CYS {c2}{r2:4d}     1555   1555  2.05'


def _write_af3_numbering_export(dest, job, include_link=False):
    """Emit minimal AF3 model.idx/model.bin/chain_ids.txt/template.pdb obeying pdb.h & job.h."""
    polymers = []
    ligands = []
    for entry in job['sequences']:
        kind, body = next(iter(entry.items()))
        ids = body['id'] if isinstance(body['id'], list) else [body['id']]
        if kind in ('protein', 'dna', 'rna'):
            for cid in ids:
                polymers.append((cid, len(body['sequence'])))
        else:
            ligands.extend(ids)
    chain_ids = [cid for cid, _ in polymers] + ligands
    (dest / 'chain_ids.txt').write_text('\n'.join(chain_ids) + '\n')

    model_num = job.get('modelResidueNumbering') or {}
    out_num = job.get('residueNumbering') or {}

    asym_ids = []
    res_indices = []
    pdb_lines = []
    if include_link and len(polymers) >= 2:
        c1 = _pdb_chain_char(chain_ids, 1)
        c2 = _pdb_chain_char(chain_ids, 2)
        r1 = out_num.get(polymers[0][0], [1])[0]
        r2 = out_num.get(polymers[1][0], [1])[0]
        pdb_lines.append(_link_line(c1, r1, c2, r2))

    serial = 1
    for idx, (cid, length) in enumerate(polymers, start=1):
        ch = _pdb_chain_char(chain_ids, idx)
        m_vals = model_num.get(cid, list(range(1, length + 1)))
        o_vals = out_num.get(cid, list(range(1, length + 1)))
        for m_val, o_val in zip(m_vals, o_vals):
            asym_ids.append(idx)
            res_indices.append(m_val)
            pdb_lines.append(_atom_line('ATOM  ', serial, ' CA ', 'ALA', ch, o_val))
            serial += 1
    for offset, _cid in enumerate(ligands, start=len(polymers) + 1):
        ch = _pdb_chain_char(chain_ids, offset)
        asym_ids.append(offset)
        res_indices.append(1)
        pdb_lines.append(_atom_line('HETATM', serial, ' C1 ', 'ATP', ch, 1))
        serial += 1
    pdb_lines.append('END')
    (dest / 'template.pdb').write_text('\n'.join(pdb_lines) + '\n')

    blob = bytearray()
    idx_lines = []
    for name, values in (('batch.asymId', asym_ids), ('batch.residueIndex', res_indices)):
        off = len(blob) // 4
        blob.extend(struct.pack('<' + 'i' * len(values), *values))
        idx_lines.append(f'i {name} {off} {len(values)}')
    (dest / 'model.idx').write_text('\n'.join(idx_lines) + '\n')
    (dest / 'model.bin').write_bytes(blob)


class NumberingGateChainLetterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_gate(self, job, include_link=False, corrupt_renumbered_pdb=False):
        job_path = self.root / 'job.json'
        job_path.write_text(json.dumps(job))

        def fake_run(cmd, capture_output=False, text=False):
            dest = Path(cmd[1])
            in_job = json.loads(Path(next(a.split('=', 1)[1] for a in cmd if a.startswith('--job='))).read_text())
            _write_af3_numbering_export(dest, in_job, include_link=include_link)
            if corrupt_renumbered_pdb and dest.name == 'renumbered':
                # Drop authored numbering by re-exporting with dense residueNumbering
                broken = dict(in_job)
                broken.pop('residueNumbering', None)
                _write_af3_numbering_export(dest, broken, include_link=include_link)
            return mock.Mock(returncode=0, stdout='', stderr='')

        out = io.StringIO()
        argv = ['numbering_gate.py', '--job', str(job_path), '--ccd', str(self.root / 'ccd.cif')]
        with (
            mock.patch.object(numbering_gate.subprocess, 'run', side_effect=fake_run),
            mock.patch.object(sys, 'argv', argv),
            contextlib.redirect_stdout(out),
        ):
            numbering_gate.main()
        return json.loads(out.getvalue())

    def test_non_sequential_single_letter_chains_h_and_l_with_link(self):
        job = {
            'sequences': [
                {'protein': {'id': 'H', 'sequence': 'ACD'}},
                {'protein': {'id': 'L', 'sequence': 'EF'}},
            ],
        }
        result = self.run_gate(job, include_link=True)
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['output_atoms'], 5)
        self.assertEqual(result['output_links'], 1)
        with self.assertRaises(AssertionError):
            self.run_gate(job, include_link=True, corrupt_renumbered_pdb=True)

    def test_ligand_a_plus_protein_b_polymers_first_order(self):
        job = {
            'sequences': [
                {'ligand': {'id': 'A', 'ccdCodes': ['ATP']}},
                {'protein': {'id': 'B', 'sequence': 'ACD'}},
            ],
        }
        result = self.run_gate(job)
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['output_atoms'], 4)

    def test_more_than_26_polymers_uses_positional_fallback(self):
        chain_ids = [chr(ord('A') + i) for i in range(26)] + ['AA']
        job = {
            'sequences': [{'protein': {'id': cid, 'sequence': 'AC'}} for cid in chain_ids],
        }
        result = self.run_gate(job)
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['output_atoms'], 54)


if __name__ == '__main__':
    unittest.main()
