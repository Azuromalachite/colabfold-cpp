"""Compare the exported Helico entity and copy indices with its sequence API."""
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from af2_topology_test import BINARY, entries, integers


@unittest.skipUnless(os.getenv('ATOMWORKS_CASES'), 'set ATOMWORKS_CASES to the public fixture directory')
class HelicoEntityTest(unittest.TestCase):
    def export(self, case, family):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = Path(os.environ['ATOMWORKS_CASES']) / f'{case}.cif'
            ccd = [f'--ccd={os.environ["LOCALFOLD_TEST_CCD"]}'] if os.getenv('LOCALFOLD_TEST_CCD') else []
            subprocess.run([BINARY, 'prepare-input', f'--input={source}', f'--out={folder}',
                            f'--family={family}', *ccd], check=True)
            job = json.loads((folder / 'job.json').read_text())
            flags = json.loads((folder / 'featurise-flags.json').read_text())
            subprocess.run([BINARY, 'af3-featurise', folder, '--no-weights', '--wide-tokens',
                            f'--family={family}', f'--job={folder / "job.json"}', *flags, *ccd], check=True)
            features = entries(folder)
        # These fixtures have only standard proteins followed by non-protein chains.
        # Helico data.py tokenize_sequences compares representatives in insertion order.
        reps, counts, entities, copies = [], [], [], []
        for entry in job['sequences']:
            if 'protein' not in entry:
                continue
            self.assertFalse(entry['protein'].get('modifications'))
            sequence = entry['protein']['sequence']
            for idx, rep in enumerate(reps):
                if sequence == rep or (family == 'helico' and SequenceMatcher(None, rep, sequence).ratio() >= .95):
                    break
            else:
                idx = len(reps)
                reps.append(sequence)
                counts.append(0)
            counts[idx] += 1
            entities.extend([idx + 1] * len(sequence))
            copies.extend([counts[idx]] * len(sequence))
        self.assertGreater(len(entities), 0)
        for prefix in ('batch.', 'batch.features.'):
            for field, expected in [('entityId', entities), ('symId', copies)]:
                self.assertEqual(integers(features, prefix + field)[:len(expected)], tuple(expected))

        return features

    def test_helico_ideal_coordinates(self):
        # Helico reads raw ideal coordinates and centers once after OXT
        # removal. Differences between atoms must survive that translation.
        features = self.export('linear_protein', 'helico')
        names = integers(features, 'batch.refAtomNameChars')
        spaces = integers(features, 'batch.refSpaceUid')
        kind, raw = features['batch.refPos']
        self.assertEqual(kind, 't')
        coords = struct.unpack('<' + 'f' * (len(raw) // 4), raw)
        atoms = {}
        for i, residue in enumerate(spaces):
            name = ''.join(chr(x + 32) for x in names[4*i:4*i+4]).strip()
            if name:
                atoms[residue, name] = coords[3*i:3*i+3]
        # GLN and LYS ideal coordinates in the public fixture's _chem_comp_atom.
        self.assertAlmostEqual(atoms[4, 'C'][1] - atoms[4, 'N'][1], .022 - (-.148), places=6)
        self.assertAlmostEqual(atoms[7, 'CG'][2] - atoms[7, 'N'][2], .407 - .198, places=6)

    def test_helico_standard_nucleotide_ends(self):
        # data.py tokenize_sequences uses the non-leaving heavy atom mask
        # for every nucleotide. Standard proteins retain their final OXT.
        for case, protein_chains in [('3wbm', 4), ('7psx', 1)]:
            with self.subTest(case=case):
                features = self.export(case, 'helico')
                chars = integers(features, 'batch.refAtomNameChars')
                names = [''.join(chr(x + 32) for x in chars[i:i+4]).strip()
                         for i in range(0, len(chars), 4)]
                self.assertEqual(names.count('OXT'), protein_chains)
                self.assertEqual(names.count('OP3'), 0)

    def test_helico_ragged_termini(self):
        # 5ocm A/F share an entity despite two missing residues. In 3wbm
        # chains A, B and C match, and D is below the cutoff.
        for case in ('5ocm', '3wbm', 'linear_protein_dimer'):
            with self.subTest(case=case):
                self.export(case, 'helico')

    def test_protenix_keeps_exact_identity(self):
        self.export('5ocm', 'protenix2')


if __name__ == "__main__":
    unittest.main()
