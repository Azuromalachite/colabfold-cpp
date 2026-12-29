// Focused parity and edge-case test for C3b+C3a (validateMsa SIMD/LUT, structural() bond indexing,
// zero-copy structuralBonds with disulfides, validateAtomIdentities cache, and O(C+A) chem_comp indexing).
#include "chem.h"
#include "folding_input.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Fn>
void requireThrowsContains(Fn&& fn, const char* needle, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) == std::string::npos) {
      std::fprintf(stderr, "FAIL [%s]: expected '%s', got '%s'\n", label, needle, e.what());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL [%s]: did not throw\n", label);
  std::exit(1);
}

void testValidateMsaExhaustive() {
  using lf::input::validateMsa;

  // Empty string is valid.
  validateMsa("", 10, "msa");

  // Long line > 2048 bytes (crosses multiple 128x16 SIMD accumulation chunks without uint8 overflow).
  {
    std::string line;
    size_t expectedWidth = 0;
    for (int i = 0; i < 4500; ++i) {
      if (i % 7 == 0) {
        line.push_back((char)('a' + (i % 26)));  // insertion, width +0
      } else if (i % 5 == 0) {
        line.push_back('-');
        ++expectedWidth;
      } else {
        line.push_back((char)('A' + (i % 26)));
        ++expectedWidth;
      }
    }
    std::string msa = "#header comment\r\n  \t \r\n>q1\r\n" + line + "\r\n>q2\n" +
                      std::string(expectedWidth, 'A') + "xyz\n";
    validateMsa(msa, expectedWidth, "long_msa");

    // Off-by-one length must throw.
    requireThrowsContains([&] { validateMsa(msa, expectedWidth - 1, "long_msa"); },
                          "aligned length", "long_msa length mismatch");
  }

  // Wrapped multi-line sequence + leading/trailing ASCII whitespace (\t, \v, \f, \r, ' ').
  {
    std::string msa = " \t\v\f # comment\n>s1\n \tACaD\v\r\n-EFz\f \n>s2\nABCDEF";
    validateMsa(msa, 6, "wrapped");
  }

  // Exhaustively test every byte 0x00..0xFF at multiple offsets (0, 15, 16, 31, 2048) to cover both
  // SSE2 16-byte lanes, chunk boundaries, and scalar tails.
  for (int offset : {0, 15, 16, 31, 2048}) {
    for (int ch = 0; ch < 256; ++ch) {
      const unsigned char c = (unsigned char)ch;
      // Skip newline (splits lines) and leading/trailing whitespace when at boundary.
      if (c == '\n') continue;
      const bool isValid = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '-' || c == '.';
      // Surround with 'A' on both sides so whitespace characters cannot be trimmed away.
      std::string seq(offset + 1, 'A');
      seq.push_back((char)c);
      seq.push_back('A');
      const size_t expectedLen = (size_t)(offset + 2) + ((c >= 'A' && c <= 'Z') || c == '-' ? 1 : 0);
      std::string msa = ">q\n" + seq + "\n";
      if (isValid) {
        validateMsa(msa, expectedLen, "byte_test");
      } else {
        requireThrowsContains([&] { validateMsa(msa, expectedLen, "byte_test"); },
                              "invalid alignment character", "byte_test invalid char");
      }
    }
  }

  // Error precedence checks.
  requireThrowsContains([] { validateMsa("ACDEF\n", 5, "m"); }, "beginning with >", "no header");
  requireThrowsContains([] { validateMsa("#only comment\n  \r\n", 5, "m"); }, "no alignment rows", "only comments");
}

void testStructuralDisulfGapsLigandsAndErrors() {
  using namespace lf::input;

  // Build a CIF with:
  // - Protein chain A: 3 CYS residues with a residue number gap (1, 2, 10), peptide link 1-2, disulfide 1-10
  // - RNA chain B: 2 residues (1, 5) with explicit O3'-P link
  // - Two custom ligands (LIG1 with 4 atoms, LIG2 with 36 atoms -> exercises >32-atom duplicate check!)
  // - One unneeded chem_comp (UNUSED) + one HOH water + lowercase element ("c")
  std::string cifText = R"(data_test
#
loop_
_entity.id
_entity.type
1 polymer
2 polymer
3 non-polymer
4 non-polymer
5 water
#
loop_
_entity_poly.entity_id
_entity_poly.type
1 polypeptide(L)
2 polyribonucleotide
#
loop_
_chem_comp.id
_chem_comp.type
_chem_comp.name
UNUSED NON-POLYMER UNUSED
LG1 NON-POLYMER LIG1
LG2 NON-POLYMER LIG2
#
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_aromatic_flag
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
UNUSED C1 C 0 N N N 0 0 0
LG1 C1 C 0 N N N 0 0 0
LG1 C2 C 0 N N N 1.5 0 0
LG1 C3 C 0 N N N 3.0 0 0
LG1 O1 O 0 N N N 4.5 0 0
)";
  for (int a = 1; a <= 36; ++a) {
    cifText += "LG2 C" + std::to_string(a) + " C 0 N N N " + std::to_string(a * 1.5) + " 0 0\n";
  }
  cifText += R"(#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
LG1 C1 C2 SING N N
LG1 C2 C3 SING N N
LG1 C3 O1 SING N N
)";
  for (int a = 1; a < 36; ++a) {
    cifText += "LG2 C" + std::to_string(a) + " C" + std::to_string(a + 1) + " SING N N\n";
  }
  cifText += R"(#
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.pdbx_value_order
disulf1 disulf A CYS 1 1 SG A CYS 10 10 SG sing
rna1 covale B A 1 1 "O3'" B C 5 5 P sing
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . CYS A 1 1 ? 0.0 0.0 0.0 1.0 50.0 1 A 1
ATOM 2 c CA . CYS A 1 1 ? 1.4 0.0 0.0 1.0 50.0 1 A 1
ATOM 3 C C . CYS A 1 1 ? 2.4 1.0 0.0 1.0 50.0 1 A 1
ATOM 4 S SG . CYS A 1 1 ? 1.4 -1.5 0.0 1.0 50.0 1 A 1
ATOM 5 N N . CYS A 1 2 ? 3.7 1.0 0.0 1.0 50.0 2 A 1
ATOM 6 C CA . CYS A 1 2 ? 4.7 2.0 0.0 1.0 50.0 2 A 1
ATOM 7 C C . CYS A 1 2 ? 6.0 2.0 0.0 1.0 50.0 2 A 1
ATOM 8 S SG . CYS A 1 2 ? 4.7 3.5 0.0 1.0 50.0 2 A 1
ATOM 9 N N . CYS A 1 10 ? 12.0 0.0 0.0 1.0 50.0 10 A 1
ATOM 10 C CA . CYS A 1 10 ? 13.4 0.0 0.0 1.0 50.0 10 A 1
ATOM 11 C C . CYS A 1 10 ? 14.4 1.0 0.0 1.0 50.0 10 A 1
ATOM 12 S SG . CYS A 1 10 ? 13.4 -1.5 0.0 1.0 50.0 10 A 1
ATOM 13 P P . A B 2 1 ? 0.0 10.0 0.0 1.0 50.0 1 B 1
ATOM 14 O "O3'" . A B 2 1 ? 2.0 10.0 0.0 1.0 50.0 1 B 1
ATOM 15 P P . C B 2 5 ? 3.6 10.0 0.0 1.0 50.0 5 B 1
ATOM 16 O "O3'" . C B 2 5 ? 5.6 10.0 0.0 1.0 50.0 5 B 1
HETATM 17 C C1 . LG1 C 3 . ? 20.0 0.0 0.0 1.0 50.0 1 C 1
HETATM 18 C C2 . LG1 C 3 . ? 21.5 0.0 0.0 1.0 50.0 1 C 1
HETATM 19 C C3 . LG1 C 3 . ? 23.0 0.0 0.0 1.0 50.0 1 C 1
HETATM 20 O O1 . LG1 C 3 . ? 24.5 0.0 0.0 1.0 50.0 1 C 1
)";
  int id = 21;
  for (int a = 1; a <= 36; ++a) {
    cifText += "HETATM " + std::to_string(id++) + " C C" + std::to_string(a) +
               " . LG2 D 4 . ? " + std::to_string(30.0 + a * 1.5) + " 0.0 0.0 1.0 50.0 1 D 1\n";
  }
  cifText += "HETATM " + std::to_string(id++) + " O O . HOH E 5 . ? 50.0 50.0 50.0 1.0 50.0 1 E 1\n#\n";

  const Block blk = cif(cifText);
  const lf::Json control = object();
  const lf::Args args({"--family=alphafold3"});
  const auto prep = structural(blk, control, args, "test.cif");

  // Verify modelResidueNumbering: chain A has gap (1, 2, 10 -> 1, 2, 10), chain B linked via O3'-P (1, 5 -> 1, 2).
  const auto* mnum = prep.job.get("modelResidueNumbering");
  require(mnum && mnum->get("A") && mnum->get("B"), "modelResidueNumbering present");
  require(mnum->get("A")->a.size() == 3 && mnum->get("A")->a[0].n == 1 &&
          mnum->get("A")->a[1].n == 2 && mnum->get("A")->a[2].n == 10, "chain A gapped numbering");
  require(mnum->get("B")->a.size() == 2 && mnum->get("B")->a[0].n == 1 &&
          mnum->get("B")->a[1].n == 2, "chain B O3'-P linked numbering");

  // Verify disulfide bond was normalized & exported in bondedAtomPairs.
  const auto* pairs = prep.job.get("bondedAtomPairs");
  require(pairs && pairs->isArray(), "bondedAtomPairs present");
  bool foundDisulf = false;
  for (const auto& pair : pairs->a) {
    const auto& p0 = pair.a[0].a;
    const auto& p1 = pair.a[1].a;
    if (p0[0].s == "A" && p0[2].s == "SG" && p1[0].s == "A" && p1[2].s == "SG") foundDisulf = true;
  }
  require(foundDisulf, "disulf bond preserved in bondedAtomPairs");

  // Error checks: duplicate atom name in small residue AND >32-atom large residue.
  {
    Block badSmall = blk;
    badSmall["atom_site"]["label_atom_id"][2] = "CA";  // same element (C), passes validateAtomIdentities
    requireThrowsContains([&] { structural(badSmall, control, args, "bad.cif"); },
                          "Duplicate atom name", "duplicate atom small residue");
  }
  {
    Block badLarge = blk;
    auto& an = badLarge["atom_site"]["label_atom_id"];
    // Duplicate C1 -> C36 inside LG2 (last non-water residue, 36 atoms).
    an[an.size() - 2] = "C1";
    requireThrowsContains([&] { structural(badLarge, control, args, "bad.cif"); },
                          "Duplicate atom name", "duplicate atom large residue (>32)");
  }
  // Element mismatch check in validateAtomIdentities.
  {
    Block badEl = blk;
    badEl["atom_site"]["type_symbol"][1] = "O";
    requireThrowsContains([&] { structural(badEl, control, args, "bad.cif"); },
                          "element mismatch", "validateAtomIdentities element mismatch");
  }
  // Unknown atom name check in validateAtomIdentities.
  {
    Block badAtom = blk;
    badAtom["atom_site"]["label_atom_id"][1] = "ZZZ";
    requireThrowsContains([&] { structural(badAtom, control, args, "bad.cif"); },
                          "unknown atom name", "validateAtomIdentities unknown atom");
  }
  // Missing comp_id column in chem_comp_atom must throw when chem_comp has needed entries.
  {
    Block badCc = blk;
    badCc["chem_comp_atom"].erase("comp_id");
    requireThrowsContains([&] { structural(badCc, control, args, "bad.cif"); },
                          "chem_comp_atom lacks comp_id", "missing chem_comp_atom.comp_id");
  }
  // Missing comp_id column in chem_comp_atom must NOT throw when chem_comp only has unneeded entries.
  {
    Block okCc = cif(R"(data_unneeded
loop_
_chem_comp.id
UNUSED
loop_
_chem_comp_atom.atom_id
C1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 1.0 50.0 1 A 1
ATOM 2 C CA . ALA A 1 1 ? 1.4 0.0 0.0 1.0 50.0 1 A 1
ATOM 3 C C . ALA A 1 1 ? 2.4 1.0 0.0 1.0 50.0 1 A 1
)");
    auto p = structural(okCc, control, args, "unneeded.cif");
    require(p.job.isObject(), "unneeded chem_comp ignores missing chem_comp_atom.comp_id");
  }
}

}  // namespace

int main() {
  testValidateMsaExhaustive();
  testStructuralDisulfGapsLigandsAndErrors();
  std::printf("structural_msa_perf_parity_test: ok\n");
  return 0;
}
