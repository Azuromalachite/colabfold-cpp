// c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra featurise/template_cif_and_sparse_test.cpp -o template_cif_and_sparse_test
#include "templates.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace lf;

static void referenceTwoPassSparse(const std::function<void(size_t row, std::vector<float>& dense)>& rowAt,
                                   size_t rows, int width,
                                   std::vector<int>& idx, std::vector<float>& val, int& K) {
  std::vector<float> dense(width);
  K = 1;
  for (size_t r = 0; r < rows; ++r) {
    std::fill(dense.begin(), dense.end(), 0.0f);
    rowAt(r, dense);
    int nz = 0;
    for (float v : dense) if (v != 0) ++nz;
    K = std::max(K, nz);
  }
  idx.assign(rows * (size_t)K, -1);
  val.assign(rows * (size_t)K, 0.0f);
  for (size_t r = 0; r < rows; ++r) {
    std::fill(dense.begin(), dense.end(), 0.0f);
    rowAt(r, dense);
    int k = 0;
    for (int c = 0; c < width; ++c)
      if (dense[c] != 0) { idx[r * (size_t)K + k] = c; val[r * (size_t)K + k] = dense[c]; ++k; }
  }
}

static void testMultiBlockAtomSite() {
  const std::string cif =
      "data_first\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.pdbx_PDB_model_num\n"
      "ATOM CA ALA A 1 A 1 1 0 0 0 1\n"
      "ATOM CA GLY A 1 A 2 2 1 0 0 1\n"
      "data_second\n"
      "LOOP_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.pdbx_PDB_model_num\n"
      "ATOM CA VAL A 1 A 3 3 9 9 9 2\n";
  const auto atoms = parseCifAtoms(cif);
  assert(atoms.size() == 2);
  assert(atoms[0].resName == "ALA" && atoms[1].resName == "GLY");
}

static void testPolySeqScopedToAtomSiteBlock() {
  const std::string atomSite =
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.pdbx_PDB_model_num\n"
      "ATOM CA ALA A 1 A 1 1 0 0 0 1\n"
      "ATOM CA GLY A 1 A 2 2 1 0 0 1\n";
  const std::string polySeq =
      "loop_\n"
      "_entity_poly_seq.entity_id\n"
      "_entity_poly_seq.num\n"
      "_entity_poly_seq.mon_id\n"
      "1 1 ALA\n"
      "1 2 GLY\n"
      "1 3 SER\n";

  TemplatePolicy policy;
  policy.seqres = true;

  // _entity_poly_seq in a separate data_second block must not affect data_first.
  const std::string firstOnly = "data_first\n" + atomSite;
  const std::string withSecond = firstOnly + "data_second\n" + polySeq;
  const auto base = residuesFromCif(firstOnly, nullptr, policy);
  const auto scoped = residuesFromCif(withSecond, nullptr, policy);
  assert(base.sequence == "AG");
  assert(scoped.sequence == "AG");
  assert(scoped.counted == base.counted);
  assert(scoped.counted == 2);
  assert(scoped.residues.size() == base.residues.size());
  for (size_t i = 0; i < base.residues.size(); ++i) {
    assert(scoped.residues[i].hasLabel == base.residues[i].hasLabel);
    assert(scoped.residues[i].labelSeq == base.residues[i].labelSeq);
  }

  // _entity_poly_seq in the same data_ block before or after _atom_site still expands.
  const auto before = residuesFromCif("data_same\n" + polySeq + atomSite, nullptr, policy);
  assert(before.counted == 0 && before.sequence == "AGS");
  assert(before.residues.size() == 3);
  assert(before.residues[0].labelSeq == 1 && before.residues[1].labelSeq == 2 && before.residues[2].labelSeq == 3);

  const auto after = residuesFromCif("data_same\n" + atomSite + polySeq, nullptr, policy);
  assert(after.counted == 0 && after.sequence == "AGS");
  assert(after.residues.size() == 3);
  assert(after.residues[0].labelSeq == 1 && after.residues[1].labelSeq == 2 && after.residues[2].labelSeq == 3);

  // A line starting with data_ or loop_ inside a column-1 ';' text field (CIF 1.1 §17-18) must not split the block.
  const std::string textFieldDecoy =
      "_struct.title\n"
      ";Example\n"
      "data_decoy\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      ";\n";
  const auto afterDecoy = residuesFromCif("data_same\n" + atomSite + textFieldDecoy + polySeq, nullptr, policy);
  assert(afterDecoy.counted == 0 && afterDecoy.sequence == "AGS");
  assert(afterDecoy.residues.size() == 3);
  assert(afterDecoy.residues[0].labelSeq == 1 && afterDecoy.residues[1].labelSeq == 2 && afterDecoy.residues[2].labelSeq == 3);

  // A decoy _atom_site loop inside a ';' text field before the real _atom_site loop is skipped by all scans.
  const auto beforeDecoy = residuesFromCif("data_same\n" + textFieldDecoy + atomSite + polySeq, nullptr, policy);
  assert(beforeDecoy.counted == 0 && beforeDecoy.sequence == "AGS");
  assert(beforeDecoy.residues.size() == 3);

  // An indented ';' is not a CIF text-field delimiter; a following real data_second block still ends the first block.
  const auto indentedSemi = residuesFromCif(
      firstOnly + "_struct.note\n  ;not_a_text_field\ndata_second\n" + polySeq, nullptr, policy);
  assert(indentedSemi.counted == 2 && indentedSemi.sequence == "AG");
  assert(indentedSemi.residues.size() == 2);

  // Blockless mmCIF (no data_ header) still sees _entity_poly_seq.
  const auto blockless = residuesFromCif(polySeq + atomSite, nullptr, policy);
  assert(blockless.counted == 0 && blockless.sequence == "AGS");
  assert(blockless.residues.size() == 3);

  // Literal _entity_poly_seq. / _pdbx_poly_seq_scheme. inside a ';' text field, '#' comment, or quoted value
  // in the active block must not disable local ranking (counted stays 2).
  for (const std::string& decoy : {
           std::string("_abc.text\n;\n_entity_poly_seq.\n;\n"),
           std::string("_struct.title\n;\n_entity_poly_seq.entity_id\n;\n"),
           std::string("_struct.title\n;\n_pdbx_poly_seq_scheme.asym_id\n;\n"),
           std::string("# _entity_poly_seq.entity_id _pdbx_poly_seq_scheme.asym_id\n"),
           std::string("_struct.title '_entity_poly_seq.entity_id'\n"),
           std::string("_struct.title \"_pdbx_poly_seq_scheme.asym_id\"\n"),
       }) {
    const auto res = residuesFromCif(firstOnly + decoy, nullptr, policy);
    assert(res.sequence == "AG");
    assert(res.counted == 2);
    assert(res.residues.size() == 2);
  }

  // Negative controls: real _entity_poly_seq / _pdbx_poly_seq_scheme loops in the active block
  // (including uppercase CIF data names, even for a different entity) still disable local ranking (counted == 0).
  for (const std::string& realLoop : {
           std::string("loop_\n"
                       "_entity_poly_seq.entity_id\n"
                       "_entity_poly_seq.num\n"
                       "_entity_poly_seq.mon_id\n"
                       "2 1 VAL\n"),
           std::string("loop_\n"
                       "_ENTITY_POLY_SEQ.entity_id\n"
                       "_ENTITY_POLY_SEQ.num\n"
                       "_ENTITY_POLY_SEQ.mon_id\n"
                       "2 1 VAL\n"),
           std::string("loop_\n"
                       "_PDBX_POLY_SEQ_SCHEME.asym_id\n"
                       "_PDBX_POLY_SEQ_SCHEME.seq_id\n"
                       "_PDBX_POLY_SEQ_SCHEME.mon_id\n"
                       "B 1 VAL\n"),
       }) {
    const auto realOther = residuesFromCif(firstOnly + realLoop, nullptr, policy);
    assert(realOther.sequence == "AG");
    assert(realOther.counted == 0);
    assert(realOther.residues.size() == 2);
  }
}

// templateIndices into a file that lists no sequence count every residue it lists, as AlphaFold 3 does: its own reader
// gives this chain the sequence XAGX, and its template features put ACE at index 0 and ALA at index 1
static void testRankCountsCaps() {
  const std::string capped =
      "data_capped\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "HETATM C ACE A 1 A 0 1 0 0 0\n"
      "ATOM CA ALA A 1 A 1 2 1 0 0\n"
      "ATOM CA GLY A 1 A 2 3 2 0 0\n"
      "HETATM C NME A 1 A 3 4 3 0 0\n";
  const auto s = residuesFromCif(capped, nullptr);
  assert(s.sequence == "AG");
  assert(s.counted == 4);
  assert(s.residues.size() == 2);
  assert(s.residues[0].labelSeq == 2 && s.residues[1].labelSeq == 3);
  std::vector<std::pair<int, int>> map = {{0, 1}, {1, 2}};
  BuildOptions o;
  o.text = capped;
  o.query = "AG";
  o.tokens = 2;
  o.mapping = &map;
  const auto b = buildTemplate(o);
  assert(b.slot.covered == 2);
  assert((b.slot.aatype == std::vector<int>{0, 7}));

  const std::string badCoord =
      "data_badcoord\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "ATOM CA ALA A 1 A 1 1 ? ? ?\n"
      "ATOM CA GLY A 1 A 2 2 2 0 0\n";
  const auto s2 = residuesFromCif(badCoord, nullptr);
  assert(s2.sequence == "G");
  assert(s2.counted == 2);
  assert(s2.residues.size() == 1 && s2.residues[0].labelSeq == 2);
}

static void testQuotedPrimesAndTerminators() {
  const std::string primed =
      "data_prime_quoted\n"
      "LOOP_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "ATOM 'C1'' ALA A 1 A 10 1 1.5 2.5 3.5\n"
      "ATOM \"O3'\" GLY A 1 A 11 2 4.5 5.5 6.5\n"
      "_other.tag value1 value2 value3 value4\n"
      "data_next\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "ATOM CB 9 9 9\n";
  const auto atoms = parseCifAtoms(primed);
  assert(atoms.size() == 2);
  assert(atoms[0].name == "C1'" && atoms[0].resName == "ALA" && atoms[0].x == 1.5 && atoms[0].y == 2.5 && atoms[0].z == 3.5);
  assert(atoms[1].name == "O3'" && atoms[1].resName == "GLY" && atoms[1].x == 4.5 && atoms[1].y == 5.5 && atoms[1].z == 6.5);

  for (const char* term : {"_other.tag 1 2 3", "data_next", "DATA_next", "stop_", "global_", "save_foo"}) {
    const std::string cif =
        std::string("data_t\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n"
                    "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
                    "ATOM CA 1 2 3\n") + term + "\nATOM CB 4 5 6\n";
    const auto a = parseCifAtoms(cif);
    assert(a.size() == 1 && a[0].name == "CA");
  }

  const std::string poly =
      "data_p\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      "'1' 1 'A''\n"
      "1 2 GLY\n"
      "data_after\n"
      "1 3 VAL\n";
  const auto ps = parseCifPolySeq(poly);
  assert(ps.size() == 1 && ps.at("1").size() == 2);
  assert(ps.at("1")[0].second == "A'" && ps.at("1")[1].second == "GLY");
}

static void testNumericAndAltLocParity() {
  for (const char* raw : {"?", ".", "", "0", "-0", "1.5", "-2.25e-3", "Infinity", "-Infinity", "NaN", "inf", "0x10", "1e309", "3.5xyz"}) {
    const double a = cif_detail::parseFloat(raw);
    const double b = jsParseFloat(raw);
    if (std::isnan(b)) assert(std::isnan(a));
    else assert(a == b);
  }
  for (const char* raw : {"?", ".", "", "0", "42", "-7", "+9", "101A", "12345678901234567", "abc"}) {
    const double a = cif_detail::parseInt(raw);
    const double b = jsParseInt(raw);
    if (std::isnan(b)) assert(std::isnan(a));
    else assert(a == b);
  }
  const std::vector<AltAtom> alts = {
      {"R1", "B", 0.5}, {"R1", "A", 0.5},
      {"R2", "A", 0.4}, {"R2", "B", 0.8}, {"R2", "A", 0.4},
      {"R3", "C", 0.2}, {"R3", "B", 0.2}, {"R3", "A", 0.1},
  };
  const auto best = chosenAltLocs(alts, false);
  assert(best.at("R1") == "A");
  assert(best.at("R2") == "B");
  assert(best.at("R3") == "B");
  const auto first = chosenAltLocs(alts, true);
  assert(first.at("R1") == "B" && first.at("R2") == "A" && first.at("R3") == "C");
}

static void testSparseEmittersBitExact() {
  const int tokens = 32;
  const size_t pairs = (size_t)tokens * tokens;
  TemplateSlot slot;
  slot.slots = NUM_DENSE;
  slot.aatype.assign(tokens, 0);
  slot.atomPositions.assign((size_t)tokens * NUM_DENSE * 3, 0.0f);
  slot.atomMask.assign((size_t)tokens * NUM_DENSE, 0.0f);
  std::vector<float> mask(pairs, 1.0f);
  for (int i = 0; i < tokens; ++i) {
    slot.aatype[i] = (i == 29) ? 20 : (i == 30) ? 21 : (i == 31) ? 22 : (i % 20);
    if (i % 5 == 0) continue;  // unresolved gap
    for (int s : {0, 1, 2, 4}) {
      size_t base = ((size_t)i * NUM_DENSE + s) * 3;
      slot.atomPositions[base + 0] = (float)i * 1.7f + (float)s * 0.6f;
      slot.atomPositions[base + 1] = std::sin((float)i * 0.2f) * 8.0f + (s == 1 ? 0.0f : 1.0f);
      slot.atomPositions[base + 2] = std::cos((float)i * 0.2f) * 8.0f;
      slot.atomMask[(size_t)i * NUM_DENSE + s] = 1.0f;
    }
    for (int j = 0; j < tokens; ++j)
      if ((i < 16) != (j < 16)) mask[(size_t)i * tokens + j] = 0.0f;
  }

  auto checkSame = [](const std::vector<int>& i0, const std::vector<float>& v0, int k0,
                      const std::vector<int>& i1, const std::vector<float>& v1, int k1) {
    assert(k0 == k1);
    assert(i0 == i1);
    assert(v0.size() == v1.size());
    assert(std::memcmp(v0.data(), v1.data(), v0.size() * sizeof(float)) == 0);
  };

  // Protenix
  {
    std::vector<int> i0, i1, i2; std::vector<float> v0, v1, v2; int k0 = 0, k1 = 0, k2 = 0;
    auto rows = protenixRows(slot, mask, tokens, 39, 32, 108);
    referenceTwoPassSparse([&](size_t r, std::vector<float>& d) { rows.fill((int)(r / tokens), (int)(r % tokens), d); }, pairs, 108, i0, v0, k0);
    sparseRows([&](size_t r, std::vector<float>& d) { rows.fill((int)(r / tokens), (int)(r % tokens), d); }, pairs, 108, i1, v1, k1);
    sparseProtenixRows(slot, mask, tokens, 39, 32, i2, v2, k2);
    checkSame(i0, v0, k0, i1, v1, k1);
    checkSame(i0, v0, k0, i2, v2, k2);
  }
  // Boltz-2
  {
    std::vector<int> i0, i1, i2; std::vector<float> v0, v1, v2; int k0 = 0, k1 = 0, k2 = 0;
    auto rows = boltz2Rows(slot, mask, tokens);
    referenceTwoPassSparse([&](size_t r, std::vector<float>& d) { rows.fill((int)(r / tokens), (int)(r % tokens), d); }, pairs, 109, i0, v0, k0);
    sparseRows([&](size_t r, std::vector<float>& d) { rows.fill((int)(r / tokens), (int)(r % tokens), d); }, pairs, 109, i1, v1, k1);
    sparseBoltz2Rows(slot, mask, tokens, i2, v2, k2);
    checkSame(i0, v0, k0, i1, v1, k1);
    checkSame(i0, v0, k0, i2, v2, k2);
  }
  // RoseTTAFold3
  {
    std::vector<int> i0, i1, i2; std::vector<float> v0, v1, v2; int k0 = 0, k1 = 0, k2 = 0;
    auto rows = rosettafold3Rows(slot, mask, tokens);
    referenceTwoPassSparse([&](size_t r, std::vector<float>& d) { rows.fill((int)(r / tokens), (int)(r % tokens), d); }, pairs, 66, i0, v0, k0);
    sparseRows([&](size_t r, std::vector<float>& d) { rows.fill((int)(r / tokens), (int)(r % tokens), d); }, pairs, 66, i1, v1, k1);
    sparseRosettafold3Rows(slot, mask, tokens, i2, v2, k2);
    checkSame(i0, v0, k0, i1, v1, k1);
    checkSame(i0, v0, k0, i2, v2, k2);
  }
  // Empty slot (tokens == 0)
  {
    TemplateSlot empty;
    std::vector<float> em;
    std::vector<int> idx; std::vector<float> val; int K = 0;
    sparseProtenixRows(empty, em, 0, 39, 32, idx, val, K);
    assert(idx.empty() && val.empty() && K == 1);
    sparseBoltz2Rows(empty, em, 0, idx, val, K);
    assert(idx.empty() && val.empty() && K == 1);
    sparseRosettafold3Rows(empty, em, 0, idx, val, K);
    assert(idx.empty() && val.empty() && K == 1);
  }
}

int main() {
  testMultiBlockAtomSite();
  testPolySeqScopedToAtomSiteBlock();
  testRankCountsCaps();
  testQuotedPrimesAndTerminators();
  testNumericAndAltLocParity();
  testSparseEmittersBitExact();
  std::cout << "Template CIF and sparse emitter tests passed\n";
}
