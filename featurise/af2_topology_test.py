"""CPU AF2 topology/numbering regressions; set LOCALFOLD_TEST_NATIVE to the binary."""
import copy
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from folding_input_test import CIF

BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', Path(__file__).with_name('featurise'))).absolute()


def request(sequence='ACG', model=(1, 2, 3), output=(101, 105, 109)):
    pairs = [[['A', p, 'C'], ['A', p + 1, 'N']]
             for p in range(1, len(sequence)) if model[p] == model[p - 1] + 1]
    return dict(name='topology', dialect='alphafold3', version=4, modelSeeds=[7],
                sequences=[{'protein': dict(id='A', sequence=sequence, templates=[])}],
                modelResidueNumbering={'A': list(model)}, residueNumbering={'A': list(output)},
                _bondsAreTopology=True, bondedAtomPairs=pairs,
                bondedAtomTypes=['covale'] * len(pairs), bondedAtomOrders=['sing'] * len(pairs))


def entries(path):
    binary = (path / 'model.bin').read_bytes()
    if len(binary) % 4 != 0:
        raise ValueError(f'model.bin byte length {len(binary)} is not a multiple of 4')
    total_words = len(binary) // 4
    result = {}
    for lineno, line in enumerate((path / 'model.idx').read_text().splitlines(), 1):
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f'malformed model.idx line {lineno}: {line!r}')
        kind, name, *values = parts
        if name in result:
            raise ValueError(f'duplicate model.idx key {name!r} at line {lineno}')
        if kind == 'm':
            if not values:
                raise ValueError(f'missing metadata value for {name!r} at line {lineno}')
            result[name] = (kind, tuple(values))
        elif kind in ('t', 'i'):
            if len(values) != 2:
                raise ValueError(f'malformed {kind!r} entry for {name!r} at line {lineno}')
            offset, size = int(values[0]), int(values[1])
            if offset < 0 or size < 0:
                raise ValueError(f'negative offset/size for {name!r} at line {lineno}: {offset}, {size}')
            if offset + size > total_words:
                raise ValueError(
                    f'out-of-bounds slice for {name!r} at line {lineno}: {offset} + {size} > {total_words}'
                )
            result[name] = (kind, binary[4 * offset:4 * (offset + size)])
        else:
            raise ValueError(f'unknown model.idx entry kind {kind!r} for {name!r} at line {lineno}')
    return result


def integers(features, name):
    kind, data = features[name]
    if kind != 'i':
        raise ValueError(f'expected integer entry for {name!r}, got {kind!r}')
    if len(data) % 4 != 0:
        raise ValueError(f'integer entry {name!r} byte length {len(data)} is not a multiple of 4')
    return struct.unpack('<' + 'i' * (len(data) // 4), data)


class Af2TopologyTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.binary = self.root / 'af2-featurise'
        self.binary.symlink_to(BINARY)
        self.prepare_binary = self.root / 'cf-fetch'
        self.prepare_binary.symlink_to(BINARY)
        self.count = 0
        for family in ['ptm', 'multimer']:
            weights = self.root / family
            weights.mkdir()
            # Featurisation reads only the architecture marker, not neural weights.
            (weights / 'model.idx').write_text(f'm meta/multimer {int(family == "multimer")}\n')

    def export(self, job, family, error=None, flags=()):
        self.count += 1
        path = self.root / str(self.count)
        path.mkdir()
        source = path / 'job.json'
        source.write_text(json.dumps(job))
        result = subprocess.run([str(self.binary), str(path), f'--job={source}',
                                 f'--weights={self.root / family}', '--recycles=1',
                                 '--max-msa=4', '--max-extra=4', '--annotated-topology', *flags], capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse((path / 'model.idx').exists())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return entries(path)

    def assert_redundant(self, job, family, flags=()):
        actual = self.export(job, family, flags=flags)
        plain = copy.deepcopy(job)
        body = plain[0] if isinstance(plain, list) else plain
        for key in ['_bondsAreTopology', 'bondedAtomPairs', 'bondedAtomTypes', 'bondedAtomOrders']:
            body.pop(key, None)
        self.assertEqual(actual, self.export(plain, family, flags=flags))
        for key, field in [('residue_index', 'modelResidueNumbering'),
                           ('output_residue_index', 'residueNumbering')]:
            expected = []
            for entry in body['sequences']:
                chain = entry['protein']
                ids = chain['id'] if isinstance(chain['id'], list) else [chain['id']]
                for chain_id in ids:
                    expected.extend(n - 1 for n in body[field][chain_id])
            self.assertEqual(integers(actual, key), tuple(expected))
        return actual

    def test_canonical_and_gapped_topology(self):
        dense = request()
        reverse = copy.deepcopy(dense)
        reverse['bondedAtomPairs'] = [pair[::-1] for pair in reverse['bondedAtomPairs']]
        copies = request()
        copies['sequences'][0]['protein']['id'] = ['A', 'B']
        for field in ['modelResidueNumbering', 'residueNumbering']:
            copies[field]['B'] = copies[field]['A']
        copies['bondedAtomPairs'] += [[['B', 1, 'C'], ['B', 2, 'N']], [['B', 2, 'C'], ['B', 3, 'N']]]
        copies['bondedAtomTypes'] *= 2
        copies['bondedAtomOrders'] *= 2
        for family in ['ptm', 'multimer']:
            for job in [dense, reverse, copies, [dense], request(model=(1, 2, 7)),
                        request(model=(1, 6, 10)), request('A', (1,), (10,))]:
                with self.subTest(family=family, job=job):
                    self.assert_redundant(job, family)
            authored = request(output=(1, 2, 3))
            before, after = self.export(dense, family), self.export(authored, family)
            self.assertEqual([key for key in before if before[key] != after[key]], ['output_residue_index'])
            default = copy.deepcopy(dense)
            del default['modelResidueNumbering']
            self.assertEqual(before, self.export(default, family))

    def test_real_prepared_regressions(self):
        cases = [('RTCQSQSHRFRGPCLRRSNCGNVCRTEGFPGGRCRGFRRRCFCTTHC', list(range(1, 48))),
                 ('YKVTTIECPEDAEYPTSDV', [1, 2, 3, 4, 13, 14, 15, 16, 17, 18, 19, 25, 53, 78, 79, 80, 81, 82, 83])]
        for family in ['ptm', 'multimer']:
            for sequence, numbering in cases:
                with self.subTest(family=family, sequence=sequence):
                    self.assert_redundant(request(sequence, numbering, numbering), family)

    def test_structural_cif_boundary(self):
        source = self.root / 'input.cif'
        ca_only = '\n'.join(line for line in CIF.splitlines()
                            if ' ATOM ' not in line or ' CA ' in line) + '\n'
        partial = '\n'.join(line for line in CIF.splitlines()
                            if not line.startswith('3 ATOM ')) + '\n'
        variants = [(CIF, [1, 2], [101, 102], 1), (ca_only, [1, 2], [101, 102], 0),
                    (partial, [1, 2], [101, 102], 0),
                    (ca_only.replace(' X 1 2 102 ', ' X 1 6 106 '), [1, 6], [101, 106], 0)]
        for family in ['ptm', 'multimer']:
            for i, (cif, model, output, bonds) in enumerate(variants):
                with self.subTest(family=family, variant=i):
                    source.write_text(cif)
                    out = self.root / f'prepared-{family}-{i}'
                    result = subprocess.run([str(self.prepare_binary), 'prepare-input', f'--input={source}',
                                             f'--out={out}', f'--family=af2_{family}'], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    job = json.loads((out / 'job.json').read_text())
                    self.assertTrue(job['_bondsAreTopology'])
                    self.assertEqual(len(job['bondedAtomPairs']), bonds)
                    self.assertEqual(job['modelResidueNumbering'], {'X': model})
                    self.assertEqual(job['residueNumbering'], {'X': output})
                    self.assert_redundant(job, family, json.loads((out / 'featurise-flags.json').read_text()))

    def test_ordinary_json_keeps_declared_bond_refusal(self):
        for family in ['ptm', 'multimer']:
            for provenance in [None, False, 'true', 1]:
                with self.subTest(family=family, provenance=provenance):
                    job = request()
                    job['_bondsAreTopology'] = provenance
                    # (only a boolean is a provenance flag: anything else is refused as malformed, the way
                    #  AlphaFold 3, ESMFold2 and BioEmu2 refuse it, which af2_esmfold2_topology_bounds_test.cpp
                    #  case 4 asserts. Either way the job is refused and no model file is written, which is what
                    #  this case is here for)
                    self.export(job, family, 'takes no declared bond' if provenance is False
                                else '_bondsAreTopology must be boolean')
            job = request()
            del job['_bondsAreTopology']
            self.export(job, family, 'takes no declared bond')

    def test_unsupported_topology_is_refused(self):
        bad_pairs = [[['A', 1, 'SG'], ['A', 2, 'SG']],  # disulfide
                     [['A', 3, 'C'], ['A', 1, 'N']],   # cyclic
                     [['A', 1, 'N'], ['A', 2, 'C']],   # wrong direction
                     [['A', 1, 'C'], ['A', 3, 'N']],   # skipped position
                     [['A', 1, 'C'], ['A', 1, 'N']],   # within residue
                     [['A', 3, 'C'], ['B', 1, 'N']]]   # interchain
        for family in ['ptm', 'multimer']:
            for pair in bad_pairs:
                with self.subTest(family=family, pair=pair):
                    job = request()
                    job['sequences'].append({'protein': dict(id='B', sequence='C')})
                    job['bondedAtomPairs'] = [pair]
                    job['bondedAtomTypes'], job['bondedAtomOrders'] = ['covale'], ['sing']
                    error = 'different residues' if pair[0][:2] == pair[1][:2] else 'only adjacent peptide bonds'
                    self.export(job, family, error)
            for order in ['doub', 'trip', 'arom', '?']:
                job = request()
                job['bondedAtomOrders'][0] = order
                self.export(job, family, 'requires single peptide bonds')
            # (a metalc bond is no peptide bond and no link: colabfold-jax leaves it out of covalent_bond_pairs, so it
            # is the job without it)
            job = request()
            job['bondedAtomTypes'][0] = 'metalc'
            plain = request()
            for key in ('bondedAtomPairs', 'bondedAtomTypes', 'bondedAtomOrders'):
                plain[key] = plain[key][1:]
            self.assertEqual(self.export(job, family), self.export(plain, family))
            job = request('ASG')
            job['sequences'][0]['protein']['modifications'] = [dict(ptmType='SEP', ptmPosition=2)]
            self.export(job, family, 'modified residue')

    def test_inconsistent_gap_topology_is_refused(self):
        for family in ['ptm', 'multimer']:
            job = request(model=(1, 2, 7))
            job['bondedAtomPairs'].append([['A', 2, 'C'], ['A', 3, 'N']])
            job['bondedAtomTypes'] = ['covale'] * len(job['bondedAtomPairs'])
            job['bondedAtomOrders'] = ['sing'] * len(job['bondedAtomPairs'])
            self.export(job, family, 'crosses a model residue numbering gap')


if __name__ == '__main__':
    unittest.main(verbosity=2)
