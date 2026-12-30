"""Pure-Python reproducer tests proving featurise gates fail closed on false-PASS bugs."""
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import af2_topology_test
import af3_bond_policy_test
import check_dialects
import numbering_extra_gate
import numbering_gate


def _write_export(directory, idx_lines, blob):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.idx").write_text("\n".join(idx_lines) + ("\n" if idx_lines else ""), encoding="utf-8")
    (directory / "model.bin").write_bytes(blob)


def _atom_line(serial, chain_char, res_num):
    return (
        f"ATOM  {serial:5d}  CA  ALA {chain_char}{res_num:4d}"
        "       0.000   0.000   0.000  1.00  0.00           C"
    )


class CheckDialectsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _write_minimal_dialects(self, body, families='"alphafold3", "chai1", "boltz2"'):
        path = self.tmp / "dialects.inc"
        path.write_text(
            "inline const std::vector<const char*>& dialectFamilies() {\n"
            f"  static const std::vector<const char*> f = {{{families}}};\n"
            "  return f;\n"
            "}\n"
            "inline const std::vector<DialectKey>& dialectKeys() {\n"
            "  static const std::vector<DialectKey> k = {\n"
            f"{body}\n"
            "  };\n"
            "  return k;\n"
            "}\n",
            encoding="utf-8",
        )
        return path

    def _write_variants(self, body):
        path = self.tmp / "variants.h"
        path.write_text(
            "inline const std::vector<FamilyVariant>& familyVariants() {\n"
            "  static const std::vector<FamilyVariant> v = {\n"
            f"{body}\n"
            "  };\n"
            "  return v;\n"
            "}\n",
            encoding="utf-8",
        )
        return path

    def test_parses_real_dialects_and_variants(self):
        base_fams, base_rows = check_dialects.matrix(HERE / "dialects.inc")
        self.assertEqual(len(base_fams), 9)
        self.assertGreaterEqual(len(base_rows), 140)

        fams, rows = check_dialects.matrix(HERE / "dialects.inc", HERE / "variants.h")
        expected_variants = ["opendde_v2", "openfold3", "helixfold3", "helico", "protenix1", "nucleo1"]
        self.assertEqual(fams[len(base_fams):], expected_variants)
        idx = {fam: i for i, fam in enumerate(fams)}

        # Verify inheritance and overrides against variants.h.
        self.assertEqual(rows["perBlockPairLayerNorm"][idx["openbind0"]], "false")
        self.assertEqual(rows["perBlockPairLayerNorm"][idx["openfold3"]], "true")
        self.assertEqual(rows["perAtomHeadsByRank"][idx["openfold3"]], "true")
        self.assertEqual(rows["symmetriseBonds"][idx["helixfold3"]], "true")
        self.assertEqual(rows["msaDepth"][idx["helixfold3"]], "4096")
        self.assertEqual(rows["samplerGammaTokenCutoff"][idx["helixfold3"]], "1400")
        self.assertEqual(rows["msaFree"][idx["helico"]], "true")
        self.assertEqual(rows["targetDnClass"][idx["helico"]], "false")
        self.assertEqual(rows["pairInitFromSingle"][idx["nucleo1"]], "true")
        self.assertEqual(rows["noTemplateEmbedder"][idx["nucleo1"]], "true")
        self.assertEqual(rows["emptyTemplateGapAll"][idx["opendde_v2"]], "true")
        self.assertEqual(rows["ccdUnknownResidue"][idx["opendde_v2"]], "false")
        # protenix1 overrides nothing from protenix2.
        for key, cells in rows.items():
            self.assertEqual(cells[idx["protenix1"]], cells[idx["protenix2"]], key)

    def test_strips_comments_and_handles_multiline_rows(self):
        path = self._write_minimal_dialects(
            '    /* block comment with {"fake", {"true", "true", "true"}} */\n'
            '    {"distogramBias",\n'
            '      {"false", // inline comment\n'
            '       "true", /* mid */ "true"}},\n'
            '    {"entityKey", {"s:a//b", "s:c/*d*/", "null"}},\n'
        )
        fams, rows = check_dialects.matrix(path)
        self.assertEqual(fams, ["alphafold3", "chai1", "boltz2"])
        self.assertEqual(rows["distogramBias"], ["false", "true", "true"])
        self.assertEqual(rows["entityKey"], ["s:a//b", "s:c/*d*/", "null"])

    def test_rejects_malformed_rows_duplicate_keys_and_invalid_cells(self):
        bad_bodies = [
            ("duplicate_key", '{"distogramBias", {"false", "true", "true"}},\n{"distogramBias", {"true", "false", "false"}},'),
            ("typo_flase", '{"distogramBias", {"flase", "true", "true"}},'),
            ("capital_False", '{"distogramBias", {"False", "true", "true"}},'),
            ("capital_True", '{"distogramBias", {"True", "false", "false"}},'),
            ("empty_string_tag", '{"entityKey", {"s:", "null", "null"}},'),
            ("malformed_missing_comma", '{"distogramBias", {"false" "true", "true"}},'),
            ("malformed_stray_token", '{"distogramBias", {"false", "true", "true"}}, STRAY'),
            ("wrong_cell_count", '{"distogramBias", {"false", "true"}},'),
            ("unclosed_block_comment", '{"distogramBias", {"false", "true", "true"}}, /* oops'),
        ]
        for label, body in bad_bodies:
            with self.subTest(case=label):
                path = self._write_minimal_dialects(body)
                with self.assertRaises(ValueError):
                    check_dialects.matrix(path)

        with self.subTest(case="duplicate_family"):
            path = self._write_minimal_dialects('{"a", {"false", "false"}},', families='"af3", "af3"')
            with self.assertRaises(ValueError):
                check_dialects.matrix(path)

    def test_rejects_malformed_variants(self):
        dpath = self._write_minimal_dialects('{"distogramBias", {"false", "true", "true"}},')
        bad_variants = [
            ("unknown_base", '{"v1", "missing", {}},'),
            ("unknown_override_key", '{"v1", "alphafold3", {{"noSuchKey", "true"}}},'),
            ("duplicate_override_key", '{"v1", "alphafold3", {{"distogramBias", "true"}, {"distogramBias", "false"}}},'),
            ("duplicate_variant", '{"v1", "alphafold3", {}}, {"v1", "boltz2", {}},'),
            ("collides_with_base", '{"chai1", "alphafold3", {}},'),
            ("invalid_override_cell", '{"v1", "alphafold3", {{"distogramBias", "flase"}}},'),
        ]
        for label, vbody in bad_variants:
            with self.subTest(case=label):
                vpath = self._write_variants(vbody)
                with self.assertRaises(ValueError):
                    check_dialects.matrix(dpath, vpath)

    def test_directional_exceptions_and_non_boolean_cells_in_tuple_check(self):
        families = ["alphafold3", "chai1", "boltz2"]
        rows = {
            "distogramBias": ["false", "true", "true"],
            "perBlockPairLayerNorm": ["false", "true", "true"],
            "preSymmetrisedPde": ["false", "false", "true"],
        }
        tuples = {
            "DISTOGRAM_BIAS": ("boltz2",),
            "PER_BLOCK_PAIR_LAYER_NORM": ("boltz2",),
            "PRE_SYMMETRISED_PDE": (),
        }
        matched, used, failures = check_dialects.check_dialects(families, rows, tuples, min_matched=3)
        self.assertEqual((matched, len(used), failures), (3, 3, []))

        # Flipping direction on an excepted cell (stated=False, in_tuple=True) MUST fail!
        flipped_rows = dict(rows, distogramBias=["false", "false", "true"])
        flipped_tuples = dict(tuples, DISTOGRAM_BIAS=("chai1", "boltz2"))
        _, _, failures = check_dialects.check_dialects(families, flipped_rows, flipped_tuples, min_matched=3)
        self.assertTrue(any("opposite direction" in msg for msg in failures), failures)

        # A non-boolean cell in a boolean-tuple-matched row MUST fail instead of evaluating truthy.
        bad_cell_rows = dict(rows, distogramBias=["s:weird", "true", "true"])
        _, _, failures = check_dialects.check_dialects(families, bad_cell_rows, tuples, min_matched=3)
        self.assertTrue(any("non-boolean cell" in msg for msg in failures), failures)

    def test_main_verifies_variants_against_synthetic_model_config(self):
        base_fams, _ = check_dialects.matrix(HERE / "dialects.inc")
        fams, rows = check_dialects.matrix(HERE / "dialects.inc", HERE / "variants.h")
        # Mirror colabfold-jax model_config.MODELS: all 9 base families plus the 3 variants
        # present in colabfold-jax (openfold3, helixfold3, protenix1); C++-only variants
        # (opendde_v2, helico, nucleo1) are omitted from MODELS and tuples.
        ref_models = tuple(base_fams) + ("openfold3", "helixfold3", "protenix1")
        ref_set = set(ref_models)
        selected = [
            "PRE_TRUNK_QUERY", "PER_ATOM_HEADS_BY_RANK", "MSA_DOUBLE_ADD_PAIR", "CENTRE_REF_CONFORMERS",
            "RAW_REF_CHARGE", "FUSED_TEMPLATE_EMBEDDER", "PROJECTED_RELPOS", "PRE_SYMMETRISED_PDE",
            "SWAP_TRANSPOSED_BIAS", "SYMMETRISE_BONDS", "MASK_PADDED_KEYS", "KEYS_UID_FROM_QUERIES_LAYOUT",
            "PAIR_INIT_FROM_SINGLE", "DISTOGRAM_BIAS", "KEY_MASKED_ATOM_ATTENTION", "PER_BLOCK_PAIR_LAYER_NORM",
        ]

        def write_stub(repo_dir, mutate_tuple=None, models=ref_models):
            mod_dir = repo_dir / "src" / "alphafold3" / "model"
            mod_dir.mkdir(parents=True, exist_ok=True)
            (repo_dir / "src" / "alphafold3" / "__init__.py").write_text("", encoding="utf-8")
            (mod_dir / "__init__.py").write_text("", encoding="utf-8")
            lines = [f"MODELS = {tuple(models)!r}"]
            for const in selected:
                key = check_dialects.camel(const)
                members = []
                for fam, cell in zip(fams, rows[key]):
                    if fam not in ref_set:
                        continue
                    if (key, fam) in check_dialects.EXCEPTIONS:
                        continue
                    if cell == "true":
                        members.append(fam)
                if mutate_tuple and mutate_tuple[0] == const:
                    members = mutate_tuple[1](members)
                lines.append(f"{const} = {tuple(members)!r}")
            (mod_dir / "model_config.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

        def run_cli(repo_dir):
            return subprocess.run(
                [sys.executable, str(HERE / "check_dialects.py"), str(repo_dir)],
                check=False,
                capture_output=True,
                text=True,
            )

        good_repo = self.tmp / "good_cfj"
        write_stub(good_repo)
        res = run_cli(good_repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("over 12 families (3 C++-only variants skipped)", res.stdout)

        # Dropping a variant present in MODELS (openfold3) from PER_BLOCK_PAIR_LAYER_NORM must fail!
        bad_repo = self.tmp / "bad_cfj"
        write_stub(bad_repo, mutate_tuple=("PER_BLOCK_PAIR_LAYER_NORM", lambda m: [x for x in m if x != "openfold3"]))
        res_bad = run_cli(bad_repo)
        self.assertNotEqual(res_bad.returncode, 0, res_bad.stdout + res_bad.stderr)
        self.assertIn("openfold3", res_bad.stdout)

        # Adding a C++-only variant (helico) to MODELS without adding it to tuples must fail!
        helico_repo = self.tmp / "helico_cfj"
        write_stub(helico_repo, models=ref_models + ("helico",))
        res_helico = run_cli(helico_repo)
        self.assertNotEqual(res_helico.returncode, 0, res_helico.stdout + res_helico.stderr)
        self.assertIn("helico", res_helico.stdout)


class NumberingExtraGateFalsePassTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.ccd = self.tmp / "components.cif"
        self.ccd.write_text("", encoding="utf-8")
        self.weights = self.tmp / "af2_weights"
        self.weights.mkdir()

    def _run(self, **faults):
        def fake_run(cmd, text=True, capture_output=True):
            out_dir = Path(cmd[1])
            port, variant = out_dir.parent.name, out_dir.name
            job = json.loads((out_dir / "job.json").read_text(encoding="utf-8"))
            authored = [n - 1 for c in ("LONGA", "LONGB") for n in job["residueNumbering"][c]]
            if port == "af2":
                model = [n - 1 for c in ("LONGA", "LONGB") for n in job["modelResidueNumbering"][c]]
                if faults.get("bad_af2_model") == variant:
                    model[-1] += 10
            else:
                if faults.get("bioemu2_reset_origin"):
                    model = [n - 1 for c in ("LONGA", "LONGB") for n in job["modelResidueNumbering"][c]]
                else:
                    model = []
                    origin = 0
                    for c in ("LONGA", "LONGB"):
                        nums = job["modelResidueNumbering"][c]
                        model.extend(origin + (n - nums[0]) for n in nums)
                        origin += len(nums)
                if faults.get("bad_bioemu2_model") == variant:
                    model[-1] += 10
            idx = ["i residue_index 0 5"]
            blob = struct.pack("<5i", *model)
            if port == "af2":
                idx.append("i output_residue_index 5 5")
                blob += struct.pack("<5i", *authored)
            _write_export(out_dir, idx, blob)
            if port == "bioemu2":
                toks = job["residueNumbering"]["LONGA"] + job["residueNumbering"]["LONGB"]
                dense_nums = {"LONGA": [1, 2, 3], "LONGB": [1, 2]}
                atoms, lines, serial = [], [], 1
                for cid, letter in (("LONGA", "A"), ("LONGB", "B")):
                    atom_nums = dense_nums[cid] if faults.get("stale_bioemu2_atoms") else job["residueNumbering"][cid]
                    pdb_nums = dense_nums[cid] if faults.get("stale_bioemu2_pdb") else job["residueNumbering"][cid]
                    pdb_ch = " " if faults.get("blank_bioemu2_chain") else letter
                    for a_res, p_res in zip(atom_nums, pdb_nums):
                        atoms.append([serial - 1, cid, a_res, "ALA", "CA", "C", 1, 0])
                        lines.append(_atom_line(serial, pdb_ch, p_res))
                        serial += 1
                (out_dir / "confidence.template.json").write_text(
                    json.dumps({"token_res_ids": toks, "atoms": atoms}),
                    encoding="utf-8",
                )
                (out_dir / "pdb.template").write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        out_dir = self.tmp / f"run_{len(list(self.tmp.iterdir()))}"
        buf = io.StringIO()
        with patch.object(numbering_extra_gate.subprocess, "run", side_effect=fake_run), redirect_stdout(buf):
            numbering_extra_gate.main(["--ccd", str(self.ccd), "--af2-weights", str(self.weights), "--out", str(out_dir)])
        return json.loads(buf.getvalue())

    def test_valid_baseline_and_expected_model_positions(self):
        rows = self._run()
        by_port = {row["port"]: row for row in rows}
        self.assertEqual(by_port["af2"]["model_gap_positions"], [0, 1, 5, 0, 4])
        self.assertEqual(by_port["bioemu2"]["model_gap_positions"], [0, 1, 5, 3, 7])

    def test_rejects_wrong_residue_index_values_for_all_variants(self):
        for case in (
            {"bad_af2_model": "dense"},
            {"bad_af2_model": "authored"},
            {"bad_af2_model": "gap"},
            {"bioemu2_reset_origin": True},
            {"bad_bioemu2_model": "gap"},
        ):
            with self.subTest(case=case), self.assertRaises(AssertionError):
                self._run(**case)

    def test_rejects_stale_bioemu2_pdb_or_atom_numbering(self):
        for case in (
            {"stale_bioemu2_pdb": True},
            {"stale_bioemu2_atoms": True},
            {"blank_bioemu2_chain": True},
        ):
            with self.subTest(case=case), self.assertRaises(AssertionError):
                self._run(**case)


class NumberingGateFalsePassTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.ccd = self.tmp / "components.cif"
        self.ccd.write_text("", encoding="utf-8")

    def _run_af3(self, chains=None, **faults):
        chains = chains or [("A", "AG"), ("B", "CD")]
        job_path = self.tmp / "job.json"
        job = {
            "name": "t",
            "modelSeeds": [7],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [{"protein": {"id": cid, "sequence": seq}} for cid, seq in chains],
        }
        job_path.write_text(json.dumps(job), encoding="utf-8")

        def fake_run(cmd, capture_output=True, text=True):
            out = Path(cmd[1])
            label = out.name
            in_job = json.loads((out / "job.json").read_text(encoding="utf-8"))
            asym, res = [], []
            pdb_lines = []
            serial = 1
            for ci, (cid, seq) in enumerate(chains, 1):
                m_nums = in_job.get("modelResidueNumbering", {}).get(cid, list(range(1, len(seq) + 1)))
                o_nums = in_job["residueNumbering"][cid]
                if faults.get("drop_chain_from_pdb") == cid:
                    for m in m_nums:
                        asym.append(ci)
                        res.append(m)
                    continue
                ch = " " if faults.get("blank_pdb_chain") else cid
                for m, o in zip(m_nums, o_nums):
                    asym.append(ci)
                    res.append(m)
                    pdb_lines.append(_atom_line(serial, ch, o))
                    serial += 1
            if faults.get("zero_asym"):
                asym[0] = 0
            if faults.get("zero_res"):
                res[0] = 0

            feat_res = list(res)
            if faults.get("stale_batch_features_res") and label == "gap":
                feat_res = [1] * len(res)

            arrays = [
                ("batch.asymId", asym),
                ("batch.residueIndex", res),
                ("batch.features.residueIndex", feat_res),
            ]
            if faults.get("with_sbatch"):
                parents = list(range(len(res))) + [0]
                if faults.get("oob_parent"):
                    parents[-1] = -1
                s_res = [res[p] for p in parents]
                s_feat_res = list(s_res)
                if faults.get("stale_sbatch_res") and label == "gap":
                    s_res[-1] = 999
                if faults.get("stale_sbatch_feat_res") and label == "gap":
                    s_feat_res[-1] = 999
                arrays.append(("sbatch.residueIndex", s_res))
                arrays.append(("sbatch.features.residueIndex", s_feat_res))
                if not faults.get("omit_parent"):
                    arrays.append(("structural.parent", parents))

            blob = bytearray()
            idx = []
            for name, vals in arrays:
                off = len(blob) // 4
                blob.extend(struct.pack("<" + "i" * len(vals), *vals))
                idx.append(f"i {name} {off} {len(vals)}")
            _write_export(out, idx, bytes(blob))
            (out / "chain_ids.txt").write_text("\n".join(cid for cid, _ in chains) + "\n", encoding="utf-8")
            (out / "template.pdb").write_text("\n".join(pdb_lines) + "\nEND\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        buf = io.StringIO()
        argv = ["--job", str(job_path), "--ccd", str(self.ccd)]
        with patch.object(numbering_gate.subprocess, "run", side_effect=fake_run), redirect_stdout(buf):
            numbering_gate.main(argv)
        return json.loads(buf.getvalue())

    def test_valid_with_sbatch_and_secondary_indices(self):
        report = self._run_af3(with_sbatch=True)
        self.assertEqual(report["status"], "passed")

    def test_rejects_corrupt_secondary_residue_indices(self):
        for case in (
            {"stale_batch_features_res": True},
            {"with_sbatch": True, "stale_sbatch_res": True},
            {"with_sbatch": True, "stale_sbatch_feat_res": True},
            {"with_sbatch": True, "omit_parent": True},
            {"with_sbatch": True, "oob_parent": True},
        ):
            with self.subTest(case=case), self.assertRaises(AssertionError):
                self._run_af3(**case)

    def test_rejects_vacuous_pdb_chain_matching(self):
        with self.assertRaises(AssertionError):
            self._run_af3(blank_pdb_chain=True)
        with self.assertRaises(AssertionError):
            self._run_af3(drop_chain_from_pdb="B")

    def test_rejects_negative_index_wrap_zero_chain_or_residue(self):
        with self.assertRaises(AssertionError):
            self._run_af3(zero_asym=True)
        with self.assertRaises(AssertionError):
            self._run_af3(zero_res=True)

    def test_rejects_esmfold2_negative_index_wrap(self):
        job_path = self.tmp / "ef2_job.json"
        bundle = self.tmp / "bundle"
        bundle.mkdir()
        job = {
            "name": "ef2",
            "modelSeeds": [7],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [{"protein": {"id": "A", "sequence": "AG"}}],
        }
        job_path.write_text(json.dumps(job), encoding="utf-8")

        def run_ef2(neg_asym=False, neg_res=False):
            def fake_run(cmd, capture_output=True, text=True):
                out = Path(cmd[1])
                in_job = json.loads((out / "job.json").read_text(encoding="utf-8"))
                m_nums = [n - 1 for n in in_job.get("modelResidueNumbering", {}).get("A", [1, 2])]
                o_nums = in_job["residueNumbering"]["A"]
                asym = [0, 0]
                if neg_asym:
                    asym[0] = -1
                if neg_res:
                    m_nums[0] = -1
                mol = [0, 0]
                restype = [0, 7]
                bonds = [0.0, 0.0, 0.0, 0.0]
                blob = (
                    struct.pack("<2i", *asym)
                    + struct.pack("<2i", *m_nums)
                    + struct.pack("<2i", *mol)
                    + struct.pack("<2i", *restype)
                    + struct.pack("<4f", *bonds)
                )
                idx = [
                    "i asym_id 0 2",
                    "i residue_index 2 2",
                    "i mol_type 4 2",
                    "i res_type 6 2",
                    "t token_bonds 8 4",
                ]
                _write_export(out, idx, blob)
                (out / "chain_ids.txt").write_text("A\n", encoding="utf-8")
                lines = [_atom_line(i, "A", o) for i, o in enumerate(o_nums, 1)]
                (out / "pdb.template").write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            argv = ["--job", str(job_path), "--ccd", str(self.ccd), "--fold-bundle", str(bundle)]
            with patch.object(numbering_gate.subprocess, "run", side_effect=fake_run), redirect_stdout(io.StringIO()):
                numbering_gate.main(argv)

        run_ef2()
        with self.assertRaises(AssertionError):
            run_ef2(neg_asym=True)
        with self.assertRaises(AssertionError):
            run_ef2(neg_res=True)


class Af2TopologyEntriesAndAf3BondPolicyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_af2_topology_entries_rejects_corrupt_and_truncated_exports(self):
        good = struct.pack("<2i", 3, 4)
        valid_dir = self.tmp / "valid"
        _write_export(valid_dir, ["m meta/a 1", "i x 0 2", "t empty 2 0"], good)
        parsed = af2_topology_test.entries(valid_dir)
        self.assertEqual(af2_topology_test.integers(parsed, "x"), (3, 4))
        self.assertEqual(parsed["empty"], ("t", b""))

        bad_cases = [
            ("zero_byte_truncated", ["i x 0 2"], b""),
            ("duplicate_key", ["i x 0 1", "i x 1 1"], good),
            ("negative_offset", ["i x -1 1"], good),
            ("negative_count", ["i x 0 -1"], good),
            ("oob_slice", ["i x 1 2"], good),
            ("non_4_byte_bin", ["i x 0 1"], b"\x00\x00\x00\x00\x01"),
            ("unknown_kind", ["z x 0 1"], good),
            ("missing_meta_val", ["m meta/a"], good),
        ]
        for label, idx_lines, blob in bad_cases:
            with self.subTest(case=label):
                d = self.tmp / label
                _write_export(d, idx_lines, blob)
                with self.assertRaises(ValueError):
                    af2_topology_test.entries(d)

        with self.assertRaises(ValueError):
            af2_topology_test.integers({"x": ("i", b"\x01\x02\x03")}, "x")
        with self.assertRaises(ValueError):
            af2_topology_test.integers({"x": ("t", b"\x00\x00\x00\x00")}, "x")

    def test_backbone_projection_rejects_neg_zero_nan_inf_and_all_zero(self):
        case = af3_bond_policy_test.Af3BondPolicyTest("test_chai_boltz_backbone_projection")
        case.setUp()
        self.addCleanup(case.doCleanups)

        def fake_export(bad_values):
            raw = struct.pack("<4f", *bad_values)

            def _export(job, family, error=None):
                key = "batch.declaredBondMatrix" if family == "chai1" else "batch.bondMatrix"
                return {key: ("t", raw)}

            return _export

        for label, vals in (
            ("neg_zero", (-0.0, -0.0, -0.0, -0.0)),
            ("nan", (0.0, float("nan"), 0.0, 0.0)),
            ("pos_inf", (0.0, float("inf"), 0.0, 0.0)),
            ("neg_inf", (0.0, float("-inf"), 0.0, 0.0)),
            ("all_zero", (0.0, 0.0, 0.0, 0.0)),
        ):
            with (
                self.subTest(case=label),
                patch.object(case, "export", side_effect=fake_export(vals)),
                self.assertRaises(AssertionError),
            ):
                case.test_chai_boltz_backbone_projection()

        # Finite non-zero bond matrix passes.
        with patch.object(case, "export", side_effect=fake_export((0.0, 1.0, 1.0, 0.0))):
            case.test_chai_boltz_backbone_projection()

    def test_rf3_alignment_rejects_missing_asymmetric_or_empty_msa(self):
        case = af3_bond_policy_test.Af3BondPolicyTest("test_rf3_alignment_follows_the_chain_not_its_asym")
        case.setUp()
        self.addCleanup(case.doCleanups)

        asym_ab = struct.pack("<24i", *([1] * 15 + [2] * 9))
        asym_ba = struct.pack("<24i", *([2] * 15 + [1] * 9))
        query_row = [(1 << 16) | (i % 20) for i in range(24)]
        homolog_both = list(query_row)
        homolog_both[0] = (1 << 16) | ((query_row[0] + 1) % 20)
        homolog_both[15] = (1 << 16) | ((query_row[15] + 1) % 20)
        homolog_first_only = list(query_row)
        homolog_first_only[0] = (1 << 16) | ((query_row[0] + 1) % 20)
        for col in range(15, 24):
            homolog_first_only[col] = (1 << 16) | 21  # gap on second chain

        def make_export(mode):
            calls = [0]

            def _export(job, family, error=None):
                calls[0] += 1
                asym = asym_ab if calls[0] == 1 else asym_ba
                out = {"batch.features.asymId": ("i", asym)}
                if mode == "no_msa_keys":
                    return out
                if mode == "asymmetric_keys":
                    out["batch.msaPacked"] = ("i", struct.pack("<48i", *(query_row + homolog_both)))
                    if calls[0] == 2:
                        out["batch.profile"] = ("t", struct.pack("<24f", *([0.0] * 24)))
                    return out
                if mode == "single_row_query_only":
                    out["batch.msaPacked"] = ("i", struct.pack("<24i", *query_row))
                    return out
                if mode == "gap_only_second_chain":
                    out["batch.msaPacked"] = ("i", struct.pack("<48i", *(query_row + homolog_first_only)))
                    return out
                out["batch.msaPacked"] = ("i", struct.pack("<48i", *(query_row + homolog_both)))
                return out

            return _export

        # Valid multi-row MSA with homologs on both chains passes.
        with patch.object(case, "export", side_effect=make_export("valid")):
            case.test_rf3_alignment_follows_the_chain_not_its_asym()

        for bad_mode in ("no_msa_keys", "asymmetric_keys", "single_row_query_only", "gap_only_second_chain"):
            with (
                self.subTest(mode=bad_mode),
                patch.object(case, "export", side_effect=make_export(bad_mode)),
                self.assertRaises(AssertionError),
            ):
                case.test_rf3_alignment_follows_the_chain_not_its_asym()


if __name__ == "__main__":
    unittest.main()
