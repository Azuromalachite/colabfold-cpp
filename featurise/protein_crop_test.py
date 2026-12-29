"""CPU regressions for actual prepared jobs and language-model row maps."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from af2_topology_test import entries, integers
from folding_input_test import BINARY, CIF, transport

ESMFOLD2 = ('esmfold2', 'esmfold2_1', 'esmfold2_1_fast', 'esmfold2_fast',
            'esmfold2_lm300m', 'esmfold2_lm600m')
MODELS = (*ESMFOLD2, 'af2_multimer', 'af2_ptm', 'alphafold3', 'bioemu2',
          'boltz2', 'chai1', 'helico', 'intellifold2', 'mol1', 'openbind0',
          'opendde', 'opendde_v2', 'protenix2', 'rosettafold3')
CROP = CIF.replace('1 2 GLY', '1 4 GLY').replace('GLY X 1 2 102', 'GLY X 1 4 104')
CONTEXT = dict(residues=['LYS', 'ALA', 'SEP', 'SER', 'GLY', 'GLN'], indices=[1, 4])


def structural(context):
    controls = {'chains': {'X': {'proteinContext': context}}}
    return CROP + transport(controls, 'controls').split('\n', 1)[1]


class ProteinCropTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ccd = os.environ.get('LOCALFOLD_TEST_CCD')
        self.counter = 0

    def prepare(self, model, source):
        self.counter += 1
        folder = self.root / str(self.counter)
        path = self.root / 'crop.cif'
        path.write_text(source)
        args = [str(BINARY), 'prepare-input', f'--family={model}', f'--input={path}', f'--out={folder}']
        if self.ccd:
            args.append(f'--ccd={self.ccd}')
        return folder, subprocess.run(args, capture_output=True, text=True)

    def export(self, model, source, second_chain=False, modified=False):
        folder, proc = self.prepare(model, source)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        path = folder / 'job.json'
        job = json.loads(path.read_text())
        self.assertEqual(job['residueNumbering']['X'], [101, 104])
        self.assertEqual(job['modelResidueNumbering']['X'], [1, 4])
        if second_chain:
            job['sequences'].append({'protein': dict(id='Y', sequence='GS', templates=[],
                                                     pairedMsa='', unpairedMsa='')})
            if modified:
                job['sequences'][-1]['protein'].update(
                    modifications=[dict(ptmType='SEP', ptmPosition=2)],
                    proteinContext=dict(residues=['THR', 'GLY', 'ALA', 'SEP'], indices=[1, 3]))
            job['residueNumbering']['Y'] = [42, 89]
            job['modelResidueNumbering']['Y'] = [1, 2]
            path.write_text(json.dumps(job))
        flags = json.loads((folder / 'featurise-flags.json').read_text())
        if model.startswith('af2_'):
            port = 'af2'
            weights = folder / 'weights'
            weights.mkdir()
            (weights / 'model.idx').write_text(f'm meta/multimer {int(model == "af2_multimer")}\n')
            flags += [f'--weights={weights}', '--recycles=1', '--max-msa=4', '--max-extra=4']
        elif model in ESMFOLD2:
            port = 'ef2'
        elif model == 'bioemu2':
            port = 'bioemu2'
        else:
            port = 'af3'
            flags += [f'--family={model}', '--no-weights', '--wide-tokens']
        if self.ccd and port != 'af2':
            flags.append(f'--ccd={self.ccd}')
        proc = subprocess.run([f'{port}-featurise', str(folder), f'--job={path}', *flags],
                              executable=BINARY, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return entries(folder)

    def test_internal_crop_preserves_model_and_author_positions(self):
        # BioEmu2 has no language model to give the whole chain to, and refuses the field by name.
        with self.assertRaisesRegex(AssertionError, 'BioEmu2: proteinContext is not supported'):
            self.export('bioemu2', structural(CONTEXT))
        for model in MODELS:
            if model == 'bioemu2':
                continue
            with self.subTest(model=model):
                features = self.export(model, structural(CONTEXT))
                if 'batch.residueIndex' in features:
                    self.assertEqual(integers(features, 'batch.residueIndex'), (1, 4))
                else:
                    self.assertEqual(integers(features, 'residue_index'), (0, 3))
                if model.startswith('af2_'):
                    self.assertEqual(integers(features, 'output_residue_index'), (100, 103))
                if model in ESMFOLD2:
                    self.assertEqual(integers(features, 'lm/ids'), (0, 15, 5, 24, 8, 6, 16, 2))
                    self.assertEqual(integers(features, 'lm/token_to_row'), (2, 5))
                elif model == 'chai1':
                    self.assertEqual(integers(features, 'esm.ids'), (0, 15, 5, 8, 8, 6, 16, 2))
                    self.assertEqual(integers(features, 'esm.tokenRow'), (1, 4))

    def test_chain_offsets_and_missing_source(self):
        # ESM-C gathers wrapped positions. ESM2 strips BOS and EOS first.
        ef2 = self.export('esmfold2', structural(CONTEXT), second_chain=True)
        self.assertEqual(integers(ef2, 'lm/sequence_id'), (0,) * 8 + (1,) * 4)
        self.assertEqual(integers(ef2, 'lm/token_to_row'), (2, 5, 9, 10))
        chai = self.export('chai1', structural(CONTEXT), second_chain=True)
        self.assertEqual(integers(chai, 'esm.chainLengths'), (6, 2))
        self.assertEqual(integers(chai, 'esm.tokenRow'), (1, 4, 6, 7))
        # Bare numbering gaps do not identify the missing sequence.
        for model, key in [('chai1', 'esm.ids'), ('esmfold2', 'lm/ids')]:
            self.assertEqual(integers(self.export(model, CROP), key), (0, 5, 6, 2))
        # UNK in uncropped context maps to X (24) in both ESM-C (#62) and ESM2.
        unk_context = dict(residues=['UNK', 'ALA', 'UNK', 'GLY'], indices=[1, 3])
        for model, key in [('chai1', 'esm.ids'), ('esmfold2', 'lm/ids')]:
            self.assertEqual(integers(self.export(model, structural(unk_context)), key), (0, 24, 5, 24, 6, 2))

    def test_atomized_residue_reuses_one_source_row(self):
        for model, key, start, last in [('esmfold2', 'lm/token_to_row', (2, 5, 10), 12),
                                        ('chai1', 'esm.tokenRow', (1, 4, 7), 9)]:
            features = self.export(model, structural(CONTEXT), second_chain=True, modified=True)
            rows = integers(features, key)
            self.assertEqual(rows[:3], start)
            self.assertGreater(len(rows), 4)
            self.assertEqual(set(rows[3:]), {last})

    def test_refuse_ambiguous_or_stale_context(self):
        # (the shape guard's message is the stem of every other one here, so asking only for "proteinContext"
        #  was answered by any of them and the indices guard could be deleted unnoticed. Each case names the
        #  guard that answers it, in full, so widening it again takes deliberate effort)
        stem = 'Error: X: invalid proteinContext'
        stale = ': retained residue does not match the structure'
        for context, message in [({}, stem), (dict(CONTEXT, extra=1), stem),
                                 (dict(residues=['ALA', 'bad', 'GLY'], indices=[0, 2]), stem + ' CCD code'),
                                 # Both codes match. Only the strict ordering check rejects the second index.
                                 (dict(residues=['GLY', 'ALA'], indices=[1, 0]), stem + ' indices'),
                                 *((dict(CONTEXT, indices=idx), stem + tail) for idx, tail in
                                   (([1], ''), ([-1, 4], ' indices'), ([1, 6], ' indices'),
                                    ([1, 1], ' indices'), ([4, 1], stale), ([True, 4], ' indices'),
                                    ([1.5, 4], ' indices'), ([1, 3], stale)))]:
            with self.subTest(context=context):
                _, proc = self.prepare('esmfold2', structural(context))
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(proc.stderr.strip().splitlines()[-1], message)

    def test_null_context_is_absent(self):
        # (an explicit null is absent, as protein_context_validation_test.cpp asserts for both paths. The case
        #  above asked for it to be refused, which is what it was before null was allowed. The key itself is
        #  still carried into the prepared job, so compare without it)
        omitted = CROP + transport({'chains': {'X': {}}}, 'controls').split('\n', 1)[1]
        jobs = []
        for source in [structural(None), omitted]:
            folder, proc = self.prepare('esmfold2', source)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            jobs.append(json.loads((folder / 'job.json').read_text()))
        self.assertIsNone(jobs[0]['sequences'][0]['protein'].pop('proteinContext'))
        jobs[1]['name'] = jobs[0]['name']
        self.assertEqual(jobs[0], jobs[1])


if __name__ == '__main__':
    unittest.main(verbosity=2)
