"""Real CPU feature checks for the annotated Helico contact boundary; no weights/GPU."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from folding_input_test import BINARY, CIF, request, transport


class HelicoContactsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.serial = 0

    def prepare(self, source, error=None, model="helico"):
        self.serial += 1
        path = self.root / f"input{self.serial}.cif"
        path.write_text(json.dumps(source) if isinstance(source, dict) else source)
        out = self.root / f"prepared{self.serial}"
        command = [str(BINARY), "prepare-input", f"--input={path}", f"--out={out}", f"--family={model}"]
        result = subprocess.run(command, capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return out

    def export(self, prepared, flags=(), error=None):
        out = prepared / "features"
        command = [str(BINARY), "af3-featurise", str(out), "--no-weights", "--wide-tokens",
                   "--family=helico", "--seed=7", f"--job={prepared / 'job.json'}", *flags]
        command += json.loads((prepared / "featurise-flags.json").read_text())
        if ccd := os.environ.get("LOCALFOLD_TEST_CCD"):
            command.append(f"--ccd={ccd}")
        result = subprocess.run(command, capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        blob = (out / "model.bin").read_bytes()
        entries = {}
        for line in (out / "model.idx").read_text().splitlines():
            kind, key, *values = line.split()
            if kind in ("t", "i"):
                offset, count = map(int, values)
                entries[key] = struct.unpack_from("<" + ("f" if kind == "t" else "i") * count, blob, 4 * offset)
        return entries

    @staticmethod
    def contacts(state="present", positions=(1, 10)):
        return dict(pairs=[dict(residue1=["X", 1], residue2=["X", 2], state=state)],
                    sequencePositions={"X": list(positions)})

    def test_json_structural_contact_state_and_crop_gap(self):
        for state, value in (("present", 2), ("absent", 1)):
            control = self.contacts(state)
            job = request(); job["helicoContacts"] = control
            structural = CIF + transport({"helicoContacts": control}, "controls").split("data_request\n", 1)[1]
            a = self.export(self.prepare(job))
            b = self.export(self.prepare(structural))
            self.assertEqual(a["batch.contactState"], (0, value, value, 0))
            self.assertEqual(a["batch.contactState"], b["batch.contactState"])
            # Author labels101/102 and dense model positions1/2 must not replace source1/10.
            self.assertEqual(b["batch.residueIndex"], (1, 2))

    def test_author_label_gap_is_not_sequence_separation(self):
        control = self.contacts(positions=(1, 2))
        source = CIF.replace("GLY X 1 2 102", "GLY X 1 2 110")
        source += transport({"helicoContacts": control}, "controls").split("data_request\n", 1)[1]
        self.assertEqual(self.export(self.prepare(source))["batch.contactState"], (0, 0, 0, 0))

    def test_real_chain_ids_and_raw_cli_parity(self):
        job = request()
        job["sequences"] = [{"protein": dict(id=id, sequence="AG", unpairedMsa="", pairedMsa="", templates=[])}
                            for id in ("RIGHT", "LEFT")]
        job["helicoContacts"] = dict(pairs=[dict(residue1=["LEFT", 2], residue2=["RIGHT", 1], state="absent")])
        typed = self.export(self.prepare(job))
        del job["helicoContacts"]
        raw = self.root / "contacts.txt"; raw.write_text("B:2 A:1 absent\n")
        plain = self.export(self.prepare(job), [f"--contacts={raw}"])
        self.assertEqual(typed["batch.contactState"], plain["batch.contactState"])
        self.assertEqual(typed["batch.contactState"], (0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0))

    def test_absent_map_is_distinct_from_empty_map(self):
        job = request()
        self.assertNotIn("batch.contactState", self.export(self.prepare(job)))
        job["helicoContacts"] = dict(pairs=[])
        self.assertEqual(self.export(self.prepare(job))["batch.contactState"], (0, 0, 0, 0))

    def test_atomized_residue_contact_uses_first_token(self):
        job = request(); job["helicoContacts"] = self.contacts()
        job["sequences"][0]["protein"]["sequence"] = "SG"
        job["sequences"][0]["protein"]["modifications"] = [dict(ptmType="SEP", ptmPosition=1)]
        features = self.export(self.prepare(job))
        residues = features["batch.residueIndex"]
        self.assertGreater(residues.count(1), 1)
        first, second, size = residues.index(1), residues.index(2), len(residues)
        expected = [0] * (size * size)
        expected[first * size + second] = expected[second * size + first] = 2
        self.assertEqual(features["batch.contactState"], tuple(expected))

    def test_modified_residues_and_ligands_keep_unknown_restype(self):
        # Helico data.py to_features assigns modified/ligand tokens UNK, even with a CCD letter.
        for kind, code, sequence in (("protein", "CSD", "C"), ("protein", "SCY", "C"),
                                     ("protein", "SEP", "S"), ("rna", "A3P", "A"), ("ligand", "GLY", None)):
            with self.subTest(kind=kind, code=code):
                fields = dict(id="X", ccdCodes=[code]) if kind == "ligand" else dict(
                    id="X", sequence=sequence, modifications=[dict(ptmType=code, ptmPosition=1)] if kind == "protein"
                    else [dict(modificationType=code, basePosition=1)])
                job = request(); job["sequences"] = [{kind: fields}]
                if kind == "ligand":
                    job["sequences"].insert(0, {"protein": dict(id="P", sequence="A")})
                features = self.export(self.prepare(job))
                types = features["batch.aatype"][int(kind == "ligand"):]
                self.assertGreater(len(types), 1)
                self.assertEqual(set(types), {20})
                if kind != "ligand":
                    self.assertEqual(set(features["batch.msaPacked"]), {65536 + 20})

    def test_caps_keep_declared_bonds_with_unknown_restypes(self):
        for code, position, atom in (("ACE", 1, "C"), ("NME", 2, "N"), ("DIY", 2, "N1")):
            with self.subTest(code=code):
                job = request(); job["sequences"][0]["protein"].update(
                    sequence="XG" if position == 1 else "GX",
                    modifications=[dict(ptmType=code, ptmPosition=position)])
                job["bondedAtomPairs"] = [[["X", position, atom], ["X", 3 - position, "N" if position == 1 else "C"]]]
                features = self.export(self.prepare(job))
                residues, types = features["batch.residueIndex"], features["batch.aatype"]
                chars = features["batch.refAtomNameChars"]; dense = len(chars) // (4 * len(types))
                names = ["".join(chr(v + 32) for v in chars[4*t*dense:4*t*dense+4]).strip() for t in range(len(types))]
                cap = next(t for t, res in enumerate(residues) if res == position and names[t] == atom)
                gly = residues.index(3 - position)
                bonds = features["batch.bondMatrix"]
                self.assertEqual(types[cap], 20)
                self.assertEqual((bonds[len(types)*cap+gly], bonds[len(types)*gly+cap]), (1, 1))

    def test_contact_endpoint_without_consumed_token_refuses(self):
        job = request(); job["helicoContacts"] = self.contacts()
        job["sequences"][0]["protein"]["modifications"] = [dict(ptmType="CUS", ptmPosition=1)]
        # The only atom is a leaving group at a nonterminal residue. Tokenization
        # removes it, but its authored contact endpoint must not silently vanish.
        job["userCCD"] = """data_CUS
_chem_comp.id CUS
_chem_comp.type 'L-PEPTIDE LINKING'
_chem_comp.mon_nstd_parent_comp_id ALA
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
CUS OXT O 0 Y 0 0 0
#
"""
        self.export(self.prepare(job), error="helicoContacts endpoint has no consumed token")

    def test_strict_controls_before_export(self):
        # (every refusal in helico_contacts.h starts "helicoContacts", so asking for that word alone was
        #  answered by any of them: the object check and the sequencePositions length check could each be
        #  dropped and their cases were then refused by a later check instead. Each case names its own.)
        integers = "helicoContacts positions must be positive integers"
        cases = []
        for value in (True, 1.5, 0, -1):
            c = self.contacts(); c["pairs"][0]["residue1"][1] = value
            cases.append((c, integers))
        c = self.contacts(); c["pairs"][0]["residue1"][1] = 3
        cases.append((c, "helicoContacts endpoint is outside its chain"))
        c = self.contacts(); c["pairs"][0]["residue1"][0] = "MISSING"
        cases.append((c, "helicoContacts endpoint names absent polymer chain MISSING"))
        c = self.contacts(); c["pairs"][0]["state"] = "unknown"
        cases.append((c, "helicoContacts state must be present or absent"))
        c = self.contacts(); c["pairs"][0]["residue1"].append("CA")
        cases.append((c, "helicoContacts endpoints must be [chain, position]"))
        c = self.contacts(); c["pairs"].append(dict(residue1=["X", 2], residue2=["X", 1], state="absent"))
        cases.append((c, "helicoContacts has contradictory states for a residue pair"))
        for values, message in (([1], "helicoContacts.sequencePositions length differs from chain X"),
                                ([2, 1], "helicoContacts.sequencePositions must be strictly increasing"),
                                ([1, True], integers), ([1, 1.5], integers)):
            c = self.contacts(); c["sequencePositions"]["X"] = values; cases.append((c, message))
        c = self.contacts(); c["sequencePositions"]["MISSING"] = [1, 2]
        cases.append((c, "helicoContacts.sequencePositions names absent polymer chain MISSING"))
        c = self.contacts(); c["unexpected"] = 1; cases.append((c, "helicoContacts: unsupported field unexpected"))
        cases += [(None, "helicoContacts requires objects"), ([], "helicoContacts requires objects"),
                  ({"pairs": None}, "helicoContacts.pairs must be a list")]
        for control, message in cases:
            with self.subTest(control=control):
                job = request(); job["helicoContacts"] = control
                self.prepare(job, error=message)
        job = request(); job["helicoContacts"] = dict(pairs=[])
        self.prepare(job, model="protenix2", error="only supported by helico")

    def test_symmetric_duplicate_and_ambiguous_sources(self):
        job = request(); control = self.contacts(); job["helicoContacts"] = control
        control["pairs"].append(dict(residue1=["X", 2], residue2=["X", 1], state="present"))
        self.assertEqual(self.export(self.prepare(job))["batch.contactState"], (0, 2, 2, 0))
        raw = self.root / "contacts.txt"; raw.write_text("1 2\n")
        self.export(self.prepare(job), [f"--contacts={raw}"], error="cannot be combined")

    def test_unsupported_msa_and_coordinate_templates(self):
        for field, value, error in (("unpairedMsa", ">query\nAG\n", "reads no alignment"),
                                    ("templates", [dict(mmcif=CIF, queryIndices=[0, 1], templateIndices=[0, 1])], "takes no template")):
            job = request(); job["helicoContacts"] = dict(pairs=[])
            job["sequences"][0]["protein"][field] = value
            self.export(self.prepare(job), error=error)


if __name__ == "__main__":
    unittest.main()
