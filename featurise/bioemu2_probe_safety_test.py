"""Regression test for CLI, --smiles-templates JSON bounds, and JSON output safety in bioemu2-probe.cpp.

Usage:
    python3 featurise/bioemu2_probe_safety_test.py
    BIOEMU2_PROBE_BIN=/path/to/bioemu2-probe python3 featurise/bioemu2_probe_safety_test.py
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent


def ensure_binary(tmp_dir: Path) -> Path:
    env_bin = os.environ.get("BIOEMU2_PROBE_BIN")
    if env_bin:
        return Path(env_bin).resolve()
    out_bin = tmp_dir / "bioemu2-probe"
    cmd = [
        "g++",
        "-std=c++17",
        "-O1",
        "-Wall",
        "-Wextra",
        str(ROOT / "bioemu2-probe.cpp"),
        "-o",
        str(out_bin),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile bioemu2-probe.cpp:\n{res.stderr}")
    return out_bin


class BioEmu2ProbeSafetyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp_dir = Path(cls._tmp.name)
        cls.binary = ensure_binary(cls.tmp_dir)
        cls.job_path = cls.tmp_dir / "job.json"
        cls.job_path.write_text(
            json.dumps(
                {
                    "sequences": [
                        {"protein": {"id": "A", "sequence": "AG"}},
                        {"ligand": {"id": "L", "smiles": "CO"}},
                    ]
                }
            ),
            encoding="utf-8",
        )
        cls.protein_job_path = cls.tmp_dir / "protein_job.json"
        cls.protein_job_path.write_text(
            json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "AG"}}]}),
            encoding="utf-8",
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def run_probe(self, *args):
        return subprocess.run(
            [str(self.binary), *args],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def assert_clean_error(self, res, label):
        self.assertEqual(
            res.returncode,
            1,
            f"{label}: expected clean rc=1, got rc={res.returncode} stderr={res.stderr!r}",
        )
        self.assertEqual(res.stdout, "", f"{label}: emitted unexpected stdout")
        self.assertTrue(res.stderr.strip(), f"{label}: missing error message")
        self.assertNotIn("AddressSanitizer", res.stderr, f"{label}: triggered ASan crash")
        self.assertNotIn("UndefinedBehaviorSanitizer", res.stderr, f"{label}: triggered UBSan")

    def test_requires_non_empty_job_and_rejects_unknown_flags(self):
        for args in (
            [],
            ["--job="],
            [f"--job={self.protein_job_path}", "--unknown-flag=1"],
            [f"--job={self.protein_job_path}", "--unknown-flag"],
            [f"--job={self.protein_job_path}", "stray_arg"],
        ):
            with self.subTest(args=args):
                res = self.run_probe(*args)
                self.assert_clean_error(res, f"args={args}")

    def test_rejects_malformed_smiles_templates_cleanly(self):
        valid = {
            "names": ["C1", "O1"],
            "element": [6, 8],
            "charge": [0, 0],
            "coords": [0.0, 0.0, 0.0, 1.4, 0.0, 0.0],
            "bonds": [[0, 1]],
        }
        bad_cases = {
            "top_level_array": [],
            "top_level_null": None,
            "entry_not_object": {"L": []},
            "missing_all_keys": {"L": {}},
            "missing_bonds": {"L": {k: v for k, v in valid.items() if k != "bonds"}},
            "names_not_array": {"L": {**valid, "names": "C1"}},
            "name_not_string": {"L": {**valid, "names": [1, "O1"]}},
            "element_wrong_len": {"L": {**valid, "element": [6]}},
            "element_non_int": {"L": {**valid, "element": [6.5, 8]}},
            "element_negative": {"L": {**valid, "element": [-1, 8]}},
            "element_string": {"L": {**valid, "element": ["C", 8]}},
            "charge_wrong_len": {"L": {**valid, "charge": [0]}},
            "charge_string": {"L": {**valid, "charge": ["0", 0]}},
            "coords_wrong_len": {"L": {**valid, "coords": [0.0, 0.0, 0.0, 1.4]}},
            "coords_string": {"L": {**valid, "coords": [0.0, 0.0, 0.0, "x", 0.0, 0.0]}},
            "coords_float32_overflow": {"L": {**valid, "coords": [1e300, 0.0, 0.0, 1.4, 0.0, 0.0]}},
            "bond_not_array": {"L": {**valid, "bonds": [0]}},
            "bond_len_1": {"L": {**valid, "bonds": [[0]]}},
            "bond_len_3": {"L": {**valid, "bonds": [[0, 1, 0]]}},
            "bond_non_int": {"L": {**valid, "bonds": [[0, 0.5]]}},
            "bond_negative": {"L": {**valid, "bonds": [[-1, 1]]}},
            "bond_oob": {"L": {**valid, "bonds": [[0, 2]]}},
        }
        for name, payload in bad_cases.items():
            with self.subTest(case=name):
                tpl_path = self.tmp_dir / f"bad_{name}.json"
                tpl_path.write_text(json.dumps(payload), encoding="utf-8")
                res = self.run_probe(
                    f"--job={self.job_path}",
                    f"--smiles-templates={tpl_path}",
                )
                self.assert_clean_error(res, f"case={name}")

    def test_valid_smiles_template_and_json_escaping(self):
        tpl_path = self.tmp_dir / "valid_escape.json"
        tpl_path.write_text(
            json.dumps(
                {
                    "L": {
                        "names": ['C"1', "O\\2"],
                        "element": [6, 8],
                        "charge": [0, 0],
                        "coords": [0.0, 0.0, 0.0, 1.4, 0.0, 0.0],
                        "bonds": [[0, 1]],
                    }
                }
            ),
            encoding="utf-8",
        )
        res = self.run_probe(
            f"--job={self.job_path}",
            f"--smiles-templates={tpl_path}",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertGreater(data["tokens"], 0)
        self.assertGreater(data["atoms"], 0)
        ligand_atoms = [k[2] for k in data["atomKeys"] if k[0] == "L"]
        self.assertEqual(ligand_atoms, ['C"1', "O\\2"])


if __name__ == "__main__":
    unittest.main()
