// Regression tests for featurise/templates.h mmCIF atom_id fallback, quoted-whitespace
// label_alt_id / pdbx_PDB_ins_code trimming, and canonical rnaTemplate integer auth_seq_id keys.
#include "nucleo_templates.h"
#include "templates.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

const std::array<double, 3>* findAtom(const lf::TemplateResidue& r, const char* name) {
  for (const auto& [k, pos] : r.atoms) {
    if (k == name) return &pos;
  }
  return nullptr;
}

void testAuthAtomIdFallback() {
  // RNA template path: auth_atom_id '?' / '.' falls back to label_atom_id.
  const std::string rnaCif =
      "data_rna\nloop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.auth_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "ATOM \"C1'\" ? A A 1 11.0 0.0 0.0\n"
      "ATOM \"C1'\" . G A 2 22.0 0.0 0.0\n"
      "ATOM \"C4'\" \"C1'\" C A 3 33.0 0.0 0.0\n"
      "ATOM ? . U A 4 44.0 0.0 0.0\n";
  const auto rnaAtoms = lf::parseCifAtoms(rnaCif, /*rnaTemplate=*/true);
  require(rnaAtoms.size() == 4, "parseCifAtoms(rnaTemplate=true) row count");
  require(rnaAtoms[0].name == "C1'", "parseCifAtoms(rna) auth_atom_id '?' falls back to label_atom_id");
  require(rnaAtoms[1].name == "C1'", "parseCifAtoms(rna) auth_atom_id '.' falls back to label_atom_id");
  require(rnaAtoms[2].name == "C1'", "parseCifAtoms(rna) explicit auth_atom_id preserved");
  require(rnaAtoms[3].name.empty(), "parseCifAtoms(rna) both '?'/'.' yields empty atom name");

  const auto rna = lf::rnaTemplatePositions(rnaCif);
  require(rna.c1.count("A:1") == 1 && std::fabs(rna.c1.at("A:1")[0] - 11.0) < 1e-6,
          "rnaTemplatePositions auth_atom_id '?' falls back to C1'");
  require(rna.c1.count("A:2") == 1 && std::fabs(rna.c1.at("A:2")[0] - 22.0) < 1e-6,
          "rnaTemplatePositions auth_atom_id '.' falls back to C1'");
  require(rna.c1.count("A:3") == 1 && std::fabs(rna.c1.at("A:3")[0] - 33.0) < 1e-6,
          "rnaTemplatePositions explicit auth_atom_id C1' preserved");
  require(rna.c1.count("A:4") == 0, "rnaTemplatePositions both '?'/'.' skipped");

  // Non-rnaTemplate path preserves upstream external-template contract checked by
  // template_merge_and_ccd_test.cpp:74 (auth_atom_id='?' stays '?').
  const auto protAtoms = lf::parseCifAtoms(rnaCif, /*rnaTemplate=*/false);
  require(protAtoms.size() == 4 && protAtoms[0].name == "?",
          "parseCifAtoms(rnaTemplate=false) preserves existing auth_atom_id='?' contract");
}

void testTrimmedAltLocAndInsCode() {
  const std::string cif =
      "data_alt\nloop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.pdbx_PDB_ins_code\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "ATOM N ' ' ALA A 1 A 5 . ' ' 1.0 0.0 0.0 1.0\n"
      "ATOM CA ' ' ALA A 1 A 5 . . 2.0 0.0 0.0 1.0\n"
      "ATOM C ' ' ALA A 1 A 5 . ? 3.0 0.0 0.0 1.0\n"
      "ATOM CB A ALA A 1 A 5 . ' ' 10.0 1.0 0.0 0.3\n"
      "ATOM CB B ALA A 1 A 5 . . 20.0 1.0 0.0 0.7\n";

  const auto atoms = lf::parseCifAtoms(cif);
  require(atoms.size() == 5, "parseCifAtoms altLoc row count");
  require(atoms[0].altLoc.empty(), "parseCifAtoms trims quoted-space label_alt_id to empty");
  require(atoms[3].altLoc == "A" && atoms[4].altLoc == "B", "parseCifAtoms keeps real altLocs");

  // Default highest-occupancy policy: B (0.7) must win, not bogus " " (1.0).
  const auto occRes = lf::residuesFromCif(cif, nullptr);
  require(occRes.residues.size() == 1, "residuesFromCif merges quoted-space and '.' ins_code into one residue");
  require(occRes.residues[0].number == "5", "residuesFromCif trims quoted-space ins_code");
  const auto* cbOcc = findAtom(occRes.residues[0], "CB");
  require(cbOcc != nullptr && std::fabs((*cbOcc)[0] - 20.0) < 1e-6,
          "residuesFromCif quoted-space altLoc does not beat real altLoc B");

  // altlocFirst policy: A must win, not bogus " ".
  lf::TemplatePolicy firstPol;
  firstPol.altlocFirst = true;
  const auto firstRes = lf::residuesFromCif(cif, nullptr, firstPol);
  require(firstRes.residues.size() == 1, "residuesFromCif altlocFirst residue count");
  const auto* cbFirst = findAtom(firstRes.residues[0], "CB");
  require(cbFirst != nullptr && std::fabs((*cbFirst)[0] - 10.0) < 1e-6,
          "residuesFromCif altlocFirst selects A instead of quoted-space");

  // Multiline path parity.
  const std::string multiCif =
      "data_alt\nloop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "ATOM N ' ' ALA A 1 A\n"
      "5 1 1.0 0.0 0.0 1.0\n"
      "ATOM CB A ALA A 1 A 5 1 10.0 1.0 0.0 0.3\n"
      "ATOM CB B ALA A 1 A 5 1 20.0 1.0 0.0 0.7\n";
  const auto multiRes = lf::residuesFromCif(multiCif, nullptr);
  const auto* cbMulti = findAtom(multiRes.residues[0], "CB");
  require(cbMulti != nullptr && std::fabs((*cbMulti)[0] - 20.0) < 1e-6,
          "residuesFromCif multiline quoted-space altLoc does not beat real altLoc B");

  // RNA template path: mainchain P has label_alt_id ' ' (occ 1.0), C1' has A (0.4) and B (0.6).
  const std::string rnaCif =
      "data_rna_alt\nloop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "ATOM P ' ' A A 1 0.0 0.0 0.0 1.0\n"
      "ATOM \"C1'\" A A A 1 10.0 0.0 0.0 0.4\n"
      "ATOM \"C1'\" B A A 1 20.0 0.0 0.0 0.6\n";
  const auto rna = lf::rnaTemplatePositions(rnaCif);
  require(rna.c1.count("A:1") == 1 && std::fabs(rna.c1.at("A:1")[0] - 20.0) < 1e-6,
          "rnaTemplatePositions quoted-space altLoc does not beat real altLoc B");
}

void testCanonicalRnaAuthSeqKey() {
  // Without label_seq_id: "0001", "+2", ' 3 ', "-0004" must share altLoc groups with "1", "2", "3", "-4".
  const std::string cifNoLabel =
      "data_rna_canon\nloop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.pdbx_PDB_ins_code\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "ATOM \"C1'\" A A A 0001 . 10.0 0.0 0.0 0.25\n"
      "ATOM \"C1'\" B A A 1 . 20.0 0.0 0.0 0.75\n"
      "ATOM \"C1'\" A G A +2 . 10.0 0.0 0.0 0.25\n"
      "ATOM \"C1'\" B G A 2 . 30.0 0.0 0.0 0.75\n"
      "ATOM \"C1'\" A C A ' 3 ' . 10.0 0.0 0.0 0.25\n"
      "ATOM \"C1'\" B C A 3 . 40.0 0.0 0.0 0.75\n"
      "ATOM \"C1'\" A U A -0004 . 10.0 0.0 0.0 0.25\n"
      "ATOM \"C1'\" B U A -4 . 50.0 0.0 0.0 0.75\n"
      "ATOM \"C1'\" A A A 0001 A 99.0 0.0 0.0 0.95\n";
  const auto r1 = lf::rnaTemplatePositions(cifNoLabel);
  require(r1.c1.count("A:1") == 1 && std::fabs(r1.c1.at("A:1")[0] - 20.0) < 1e-6,
          "rnaTemplate canonical key groups 0001 and 1 (and keeps ins_code A separate)");
  require(r1.c1.count("A:2") == 1 && std::fabs(r1.c1.at("A:2")[0] - 30.0) < 1e-6,
          "rnaTemplate canonical key groups +2 and 2");
  require(r1.c1.count("A:3") == 1 && std::fabs(r1.c1.at("A:3")[0] - 40.0) < 1e-6,
          "rnaTemplate canonical key groups ' 3 ' and 3");
  require(r1.c1.count("A:-4") == 1 && std::fabs(r1.c1.at("A:-4")[0] - 50.0) < 1e-6,
          "rnaTemplate canonical key groups -0004 and -4");

  // With label_seq_id present as '.' or '?': same canonical auth_seq_id grouping.
  const std::string cifDotQuest =
      "data_rna_dq\nloop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "ATOM \"C1'\" A A A . 0005 10.0 0.0 0.0 0.2\n"
      "ATOM \"C1'\" B A A ? +5 60.0 0.0 0.0 0.8\n";
  const auto r2 = lf::rnaTemplatePositions(cifDotQuest);
  require(r2.c1.count("A:5") == 1 && std::fabs(r2.c1.at("A:5")[0] - 60.0) < 1e-6,
          "rnaTemplate canonical key groups '.'/'?' label_seq_id 0005 and +5");

  // Out-of-range integer auth_seq_id must not trigger float-cast-overflow UB.
  const std::string cifOverflow =
      "data_rna_ovf\nloop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "ATOM \"C1'\" A A 99999999999999999999999 1.0 0.0 0.0\n"
      "ATOM \"C1'\" A A -99999999999999999999999 2.0 0.0 0.0\n";
  const auto ovfAtoms = lf::parseCifAtoms(cifOverflow, /*rnaTemplate=*/true);
  require(ovfAtoms.size() == 2 && ovfAtoms[0].key != ovfAtoms[1].key,
          "rnaTemplate out-of-range auth_seq_id avoids float-to-int overflow");

  // Non-rnaTemplate parseCifAtoms preserves raw auth_seq_id key behavior.
  const auto protAtoms = lf::parseCifAtoms(cifNoLabel, /*rnaTemplate=*/false);
  require(protAtoms.size() >= 2 && protAtoms[0].key != protAtoms[1].key,
          "non-rnaTemplate parseCifAtoms preserves raw auth_seq_id key");
}

}  // namespace

int main() {
  testAuthAtomIdFallback();
  testTrimmedAltLocAndInsCode();
  testCanonicalRnaAuthSeqKey();
  std::cout << "templates_cif_altloc_test passed\n";
  return 0;
}
