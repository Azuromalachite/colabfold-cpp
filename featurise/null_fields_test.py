"""An explicit null is an absent field; LOCALFOLD_TEST_NATIVE names the common binary.

Both cases here were raw `!= nullptr` checks sitting between correct Json::absent() ones, so a null
read as present and then skipped by the absent() test below it, leaving the field's default in place
without a word. Each case carries a positive control, because making everything absent would also pass.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', Path(__file__).with_name('featurise'))).absolute()
CHAIN = 'MKTAYIAKQRQISFVK'
NEEDS_RES = 'Error: res_id must be explicitly set when atom_name is None'


def contacts(first):
    token1 = dict(asym_id='A')
    token1.update(first)
    return [{'token1': token1, 'token2': dict(asym_id='A', res_id=9), 'max_distance': 8}]


class NullFieldsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.serial = 0

    def run_tool(self, name, arguments, error=None):
        self.serial += 1
        binary = self.root / name
        if not binary.exists():
            binary.symlink_to(BINARY)
        path = self.root / str(self.serial)
        path.mkdir()
        result = subprocess.run([str(binary), str(path)] + arguments(path),
                                capture_output=True, text=True)
        if error is not None:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stderr.strip().splitlines()[-1], error)
            return None
        self.assertEqual(result.returncode, 0, result.stderr)
        return sorted((f.name, f.read_bytes()) for f in path.iterdir() if f.suffix != '.json')

    def contact(self, first, error=None):
        def arguments(path):
            source = path / 'contacts.json'
            source.write_text(json.dumps(contacts(first)))
            return [f'--sequence={CHAIN}', f'--contacts={source}']
        return self.run_tool('bioemu2-featurise', arguments, error)

    def seeds(self, job):
        def arguments(path):
            source = path / 'job.json'
            source.write_text(json.dumps(job))
            return [f'--job={source}']
        return self.run_tool('ef2-featurise', arguments)

    def test_null_res_id_is_not_explicitly_set(self):
        # (the message names the field as unset, which is exactly what a null leaves it)
        self.contact({}, error=NEEDS_RES)
        self.contact({'res_id': None}, error=NEEDS_RES)

    def test_a_given_res_id_still_places_the_contact(self):
        self.assertNotEqual(self.contact({'res_id': 1}), self.contact({'res_id': 3}))

    def test_null_model_seeds_takes_the_default(self):
        job = dict(name='t', dialect='alphafold3', version=1,
                   sequences=[{'protein': dict(id='A', sequence=CHAIN)}])
        self.assertEqual(self.seeds(job), self.seeds(dict(job, modelSeeds=None)))
        # (an explicit [0] still pins seed 0, which is what the null was being read as)
        self.assertNotEqual(self.seeds(job), self.seeds(dict(job, modelSeeds=[0])))


if __name__ == '__main__':
    unittest.main()
