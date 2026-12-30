"""Pure-CPU regression tests for featurise/numbering_gate.py and featurise/numbering_extra_gate.py."""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_export(directory, idx_lines, words):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.idx").write_text("\n".join(idx_lines) + ("\n" if idx_lines else ""), encoding="utf-8")
    (directory / "model.bin").write_bytes(words)


class NumberingGatesIntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _check_entries_and_integers(self, mod_name, mod):
        good_words = struct.pack("<3i", 10, 20, 30)
        bad_cases = [
            ("negative_offset", ["i x -1 1"], good_words),
            ("negative_size", ["i x 0 -1"], good_words),
            ("oob_slice", ["i x 2 2"], good_words),
            ("unaligned_bin", ["i x 0 1"], b"\x00\x00\x00\x00\x01"),
            ("unknown_kind", ["z x 0 1"], good_words),
            ("malformed_short_line", ["onlyone"], good_words),
            ("malformed_extra_arg", ["i x 0 1 2"], good_words),
            ("missing_meta_value", ["m meta/x"], good_words),
            ("duplicate_key", ["i x 0 1", "i x 1 1"], good_words),
        ]
        good_dir = self.tmp / f"{mod_name}_good"
        write_export(good_dir, ["m meta/ok 1", "i x 0 3"], good_words)
        parsed = mod.entries(good_dir)
        self.assertEqual(parsed["meta/ok"], ("m", ("1",)))
        self.assertEqual(mod.integers(parsed, "x"), (10, 20, 30))

        for label, idx_lines, raw_bin in bad_cases:
            with self.subTest(module=mod_name, case=label):
                d = self.tmp / f"{mod_name}_{label}"
                write_export(d, idx_lines, raw_bin)
                with self.assertRaises(ValueError):
                    mod.entries(d)

        with self.subTest(module=mod_name, case="integers_wrong_kind"):
            with self.assertRaises(ValueError):
                mod.integers({"x": ("t", b"\x00\x00\x00\x00")}, "x")

        with self.subTest(module=mod_name, case="integers_unaligned_bytes"):
            with self.assertRaises(ValueError):
                mod.integers({"x": ("i", b"\x01\x02\x03\x04\x05")}, "x")

    def test_numbering_gate_entries_and_integers_reject_corrupt_inputs(self):
        mod = load_module("numbering_gate_under_test", HERE / "numbering_gate.py")
        self._check_entries_and_integers("numbering_gate", mod)

    def test_numbering_extra_gate_entries_and_integers_reject_corrupt_inputs(self):
        mod = load_module("numbering_extra_gate_under_test", HERE / "numbering_extra_gate.py")
        self._check_entries_and_integers("numbering_extra_gate", mod)

    def test_numbering_gate_catches_asymmetric_gap_keys_and_survives_python_O(self):
        mod = load_module("numbering_gate_cli_test", HERE / "numbering_gate.py")
        job_path = self.tmp / "job.json"
        ccd_path = self.tmp / "components.cif"
        ccd_path.write_text("", encoding="utf-8")
        job = {
            "name": "t",
            "modelSeeds": [7],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [{"protein": {"id": "A", "sequence": "AG"}}],
        }
        job_path.write_text(json.dumps(job), encoding="utf-8")

        def make_fake_run(drop_key_in_gap=False, fail_authored_diff=False):
            def fake_run(cmd, capture_output=True, text=True):
                out_dir = Path(cmd[1])
                label = out_dir.name
                job_in = json.loads((out_dir / "job.json").read_text(encoding="utf-8"))
                res_nums = job_in["residueNumbering"]["A"]
                model_nums = job_in.get("modelResidueNumbering", {"A": [1, 2]})["A"]
                asym = struct.pack("<2i", 1, 1)
                res = struct.pack("<2i", *model_nums)
                extra = struct.pack("<2i", 7, 8)
                if fail_authored_diff and label == "renumbered":
                    extra = struct.pack("<2i", 7, 99)
                idx = [
                    "i batch.asymId 0 2",
                    "i batch.residueIndex 2 2",
                ]
                blob = asym + res
                if not (drop_key_in_gap and label == "gap"):
                    idx.append("i batch.extra 4 2")
                    blob += extra
                write_export(out_dir, idx, blob)
                (out_dir / "chain_ids.txt").write_text("A\n", encoding="utf-8")
                lines = [
                    f"ATOM  {i:5d}  CA  ALA A{r:4d}       0.000   0.000   0.000  1.00 20.00           C"
                    for i, r in enumerate(res_nums, 1)
                ]
                (out_dir / "template.pdb").write_text("\n".join(lines) + "\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return fake_run

        argv = ["numbering_gate.py", "--job", str(job_path), "--ccd", str(ccd_path)]

        # Baseline valid run must pass.
        buf = StringIO()
        with patch.object(sys, "argv", argv), patch.object(mod.subprocess, "run", side_effect=make_fake_run()), \
                redirect_stdout(buf):
            mod.main()
        self.assertEqual(json.loads(buf.getvalue())["status"], "passed")

        # Missing key in gap_features (asymmetric diff) must fail.
        with patch.object(sys, "argv", argv), \
                patch.object(mod.subprocess, "run", side_effect=make_fake_run(drop_key_in_gap=True)):
            with self.assertRaises(AssertionError):
                mod.main()

        # Under python -O, a broken featuriser must NOT silently pass with exit 0.
        driver = (
            f"import json, struct, subprocess, sys\n"
            f"from pathlib import Path\n"
            f"from unittest.mock import patch\n"
            f"sys.path.insert(0, {str(HERE)!r})\n"
            f"import numbering_gate\n"
            f"def fake_run(cmd, capture_output=True, text=True):\n"
            f"    out = Path(cmd[1])\n"
            f"    job = json.loads((out / 'job.json').read_text())\n"
            f"    res_nums = job['residueNumbering']['A']\n"
            f"    model_nums = job.get('modelResidueNumbering', {{'A': [1, 2]}})['A']\n"
            f"    extra = struct.pack('<2i', 7, 99 if out.name == 'renumbered' else 8)\n"
            f"    blob = struct.pack('<2i', 1, 1) + struct.pack('<2i', *model_nums) + extra\n"
            f"    (out / 'model.bin').write_bytes(blob)\n"
            f"    (out / 'model.idx').write_text('i batch.asymId 0 2\\ni batch.residueIndex 2 2\\ni batch.extra 4 2\\n')\n"
            f"    (out / 'chain_ids.txt').write_text('A\\n')\n"
            f"    (out / 'template.pdb').write_text(''.join(f'ATOM  {{i:5d}}  CA  ALA A{{r:4d}}       0.000   0.000   0.000  1.00 20.00           C\\n' for i, r in enumerate(res_nums, 1)))\n"
            f"    return subprocess.CompletedProcess(cmd, 0, '', '')\n"
            f"with patch.object(sys, 'argv', ['numbering_gate.py', '--job', {str(job_path)!r}, '--ccd', {str(ccd_path)!r}]), \\\n"
            f"        patch.object(numbering_gate.subprocess, 'run', side_effect=fake_run):\n"
            f"    numbering_gate.main()\n"
        )
        proc = subprocess.run([sys.executable, "-O", "-c", driver], capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0, f"python -O silently passed broken gate: {proc.stdout} {proc.stderr}")

    def test_numbering_extra_gate_catches_asymmetric_keys_and_survives_python_O(self):
        mod = load_module("numbering_extra_gate_cli_test", HERE / "numbering_extra_gate.py")
        ccd_path = self.tmp / "components.cif"
        ccd_path.write_text("", encoding="utf-8")
        weights = self.tmp / "af2_weights"
        weights.mkdir()

        def make_fake_run(extra_key_in_authored=False, extra_key_in_gap=False, bad_authored_change=False):
            def fake_run(cmd, text=True, capture_output=True):
                out_dir = Path(cmd[1])
                port = out_dir.parent.name
                variant = out_dir.name
                job = json.loads((out_dir / "job.json").read_text(encoding="utf-8"))
                authored = [n - 1 for c in ("LONGA", "LONGB") for n in job["residueNumbering"][c]]
                if port == "af2":
                    model = [n - 1 for c in ("LONGA", "LONGB") for n in job["modelResidueNumbering"][c]]
                else:
                    model = []
                    origin = 0
                    for c in ("LONGA", "LONGB"):
                        nums = job["modelResidueNumbering"][c]
                        model.extend(origin + (n - nums[0]) for n in nums)
                        origin += len(nums)
                idx = ["i residue_index 0 5"]
                blob = struct.pack("<5i", *model)
                off = 5
                if port == "af2":
                    idx.append(f"i output_residue_index {off} 5")
                    blob += struct.pack("<5i", *authored)
                    off += 5
                if bad_authored_change and variant == "authored":
                    idx.append(f"i leaked_feat {off} 1")
                    blob += struct.pack("<1i", 42)
                    off += 1
                else:
                    idx.append(f"i leaked_feat {off} 1")
                    blob += struct.pack("<1i", 1)
                    off += 1
                if extra_key_in_authored and variant == "authored":
                    idx.append(f"i extra_authored {off} 1")
                    blob += struct.pack("<1i", 9)
                    off += 1
                if extra_key_in_gap and variant == "gap":
                    idx.append(f"i extra_gap {off} 1")
                    blob += struct.pack("<1i", 9)
                    off += 1
                write_export(out_dir, idx, blob)
                if port == "bioemu2":
                    toks = job["residueNumbering"]["LONGA"] + job["residueNumbering"]["LONGB"]
                    atoms = []
                    pdb_lines = []
                    serial = 1
                    for cid, letter in (("LONGA", "A"), ("LONGB", "B")):
                        for res_id in job["residueNumbering"][cid]:
                            atoms.append([serial - 1, cid, res_id, "ALA", "CA", "C", 1, 0])
                            pdb_lines.append(
                                f"ATOM  {serial:5d}  CA  ALA {letter}{res_id:4d}"
                                "       0.000   0.000   0.000  1.00  0.00           C"
                            )
                            serial += 1
                    (out_dir / "confidence.template.json").write_text(
                        json.dumps({"token_res_ids": toks, "atoms": atoms}),
                        encoding="utf-8",
                    )
                    (out_dir / "pdb.template").write_text("\n".join(pdb_lines) + "\nEND\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return fake_run

        # Valid baseline passes.
        out_ok = self.tmp / "extra_ok"
        buf = StringIO()
        with patch.object(mod.subprocess, "run", side_effect=make_fake_run()), redirect_stdout(buf):
            mod.main(["--ccd", str(ccd_path), "--af2-weights", str(weights), "--out", str(out_ok)])
        rows = json.loads(buf.getvalue())
        self.assertEqual([r["port"] for r in rows], ["af2", "bioemu2"])

        # Extra key in authored (absent from dense) must fail.
        with patch.object(mod.subprocess, "run", side_effect=make_fake_run(extra_key_in_authored=True)):
            with self.assertRaises(AssertionError):
                mod.main(["--ccd", str(ccd_path), "--af2-weights", str(weights), "--out", str(self.tmp / "extra_bad1")])

        # Extra key in gap (absent from authored) must fail.
        with patch.object(mod.subprocess, "run", side_effect=make_fake_run(extra_key_in_gap=True)):
            with self.assertRaises(AssertionError):
                mod.main(["--ccd", str(ccd_path), "--af2-weights", str(weights), "--out", str(self.tmp / "extra_bad2")])

        # Under python -O, a broken exporter must NOT silently pass with exit 0.
        out_opt = self.tmp / "extra_opt"
        driver = (
            f"import json, struct, subprocess, sys\n"
            f"from pathlib import Path\n"
            f"from unittest.mock import patch\n"
            f"sys.path.insert(0, {str(HERE)!r})\n"
            f"import numbering_extra_gate\n"
            f"def fake_run(cmd, text=True, capture_output=True):\n"
            f"    out = Path(cmd[1])\n"
            f"    port, variant = out.parent.name, out.name\n"
            f"    job = json.loads((out / 'job.json').read_text())\n"
            f"    authored = [n - 1 for c in ('LONGA', 'LONGB') for n in job['residueNumbering'][c]]\n"
            f"    if port == 'af2':\n"
            f"        model = [n - 1 for c in ('LONGA', 'LONGB') for n in job['modelResidueNumbering'][c]]\n"
            f"    else:\n"
            f"        model = []\n"
            f"        origin = 0\n"
            f"        for c in ('LONGA', 'LONGB'):\n"
            f"            nums = job['modelResidueNumbering'][c]\n"
            f"            model.extend(origin + (n - nums[0]) for n in nums)\n"
            f"            origin += len(nums)\n"
            f"    idx = ['i residue_index 0 5']\n"
            f"    blob = struct.pack('<5i', *model)\n"
            f"    off = 5\n"
            f"    if port == 'af2':\n"
            f"        idx.append(f'i output_residue_index {{off}} 5')\n"
            f"        blob += struct.pack('<5i', *authored)\n"
            f"        off += 5\n"
            f"    idx.append(f'i leaked {{off}} 1')\n"
            f"    blob += struct.pack('<1i', 99 if variant == 'authored' else 1)\n"
            f"    (out / 'model.idx').write_text('\\n'.join(idx) + '\\n')\n"
            f"    (out / 'model.bin').write_bytes(blob)\n"
            f"    if port == 'bioemu2':\n"
            f"        toks = job['residueNumbering']['LONGA'] + job['residueNumbering']['LONGB']\n"
            f"        atoms, lines, serial = [], [], 1\n"
            f"        for cid, ch in (('LONGA', 'A'), ('LONGB', 'B')):\n"
            f"            for r in job['residueNumbering'][cid]:\n"
            f"                atoms.append([serial - 1, cid, r, 'ALA', 'CA', 'C', 1, 0])\n"
            f"                lines.append(f'ATOM  {{serial:5d}}  CA  ALA {{ch}}{{r:4d}}       0.000   0.000   0.000  1.00  0.00           C')\n"
            f"                serial += 1\n"
            f"        (out / 'confidence.template.json').write_text(json.dumps({{'token_res_ids': toks, 'atoms': atoms}}))\n"
            f"        (out / 'pdb.template').write_text('\\n'.join(lines) + '\\nEND\\n')\n"
            f"    return subprocess.CompletedProcess(cmd, 0, '', '')\n"
            f"with patch.object(numbering_extra_gate.subprocess, 'run', side_effect=fake_run):\n"
            f"    numbering_extra_gate.main(['--ccd', {str(ccd_path)!r}, '--af2-weights', {str(weights)!r}, '--out', {str(out_opt)!r}])\n"
        )
        proc = subprocess.run([sys.executable, "-O", "-c", driver], capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0, f"python -O silently passed broken extra gate: {proc.stdout} {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
