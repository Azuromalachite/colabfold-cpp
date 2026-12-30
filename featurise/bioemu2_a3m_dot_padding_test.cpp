// Focused regression test for Stockholm/Infernal '.' insertion-column padding in BioEmu2 A3M parsing.
// Compile: g++ -std=c++20 -O1 -Wall -Wextra -Wno-unused-function -Wno-maybe-uninitialized -Wno-missing-field-initializers -Wno-format-truncation -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -pthread -Ifeaturise featurise/bioemu2_a3m_dot_padding_test.cpp -o /tmp/opencode/bioemu2_a3m_dot_padding_test && /tmp/opencode/bioemu2_a3m_dot_padding_test
#include "bioemu2_features.h"
#include "bioemu2_export.h"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace lf::bioemu2;

CcdReader noCcd() {
  return [](const std::string& code) -> std::string {
    throw std::runtime_error("unexpected CCD lookup: " + code);
  };
}

void assertFeaturesEqual(const Features& got, const Features& want, const char* label) {
  if (got.msaRows != want.msaRows || got.tokens != want.tokens) {
    std::fprintf(stderr, "FAIL %s: shape mismatch got=(%d,%d) want=(%d,%d)\n",
                 label, got.msaRows, got.tokens, want.msaRows, want.tokens);
    assert(false);
  }
  for (const char* k : {"msa", "msa_paired", "has_deletion", "msa_mask"}) {
    if (got.ints.at(k) != want.ints.at(k)) {
      std::fprintf(stderr, "FAIL %s: int feature '%s' differs\n", label, k);
      assert(false);
    }
  }
  for (const char* k : {"deletion_value", "profile", "deletion_mean"}) {
    if (got.floats.at(k) != want.floats.at(k)) {
      std::fprintf(stderr, "FAIL %s: float feature '%s' differs\n", label, k);
      assert(false);
    }
  }
}

void expectThrowsContaining(const std::function<void()>& fn, const std::string& needle, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) == std::string::npos) {
      std::fprintf(stderr, "FAIL %s: expected error containing '%s', got '%s'\n",
                   label, needle.c_str(), e.what());
      assert(false);
    }
    return;
  }
  std::fprintf(stderr, "FAIL %s: expected throw containing '%s'\n", label, needle.c_str());
  assert(false);
}

void testDetailHelpers() {
  using namespace lf::bioemu2::detail;

  assert(alignedWidth("A..cdCDEF") == 5);
  assert(alignedWidth("Acd..CDEF") == 5);
  assert(alignedWidth("Ac.dCDEF") == 5);
  assert(alignedWidth("A....C-EF") == 5);
  assert(alignedWidth("---...--") == 5);
  assert(alignedWidth("A..CDE") == 4);
  assert(alignedWidth("---..") == 3);

  assert(!hasNonGap("-----"));
  assert(!hasNonGap("---...--"));
  assert(!hasNonGap("....."));
  assert(hasNonGap("A....C-EF"));
  assert(hasNonGap("--.a.--"));

  assert(eqUpperNoGaps("A..CDEF", "ACDEF"));
  assert(eqUpperNoGaps("..A-C.D.EF..", "ACDEF"));
  assert(!eqUpperNoGaps("AcdCDEF", "ACDEF"));
  assert(!eqUpperNoGaps("A..cdCDEF", "ACDEF"));

  assert(noGaps("---...--").empty());
  assert(noGaps("A..C-EF") == "ACEF");
  assert(noGaps("A..C-E") == noGaps("AC-E"));

  assert(eqUpperQuery("A..CDEF", "ACDEF"));
  assert(eqUpperQuery("..Acd..CDEF..", "ACDEF"));
  assert(!eqUpperQuery("A..CDEG", "ACDEF"));
  assert(queryOf("..Acd..C-EF..") == "ACEF");

  Chain ch;
  ch.id = "A";
  ch.kind = "protein";
  ch.sequence = "ACDEF";
  const auto encodedDot = encodeRows({"A..cdCDEF", "Acd..CDEF", "Ac.dCDEF", "..A....C-EF..", "---...--",
                                      "ab..ACDEF", "Acd.-DEF", "ACDEFcd.."}, ch);
  const auto encodedClean = encodeRows({"AcdCDEF", "AcdCDEF", "AcdCDEF", "AC-EF", "-----",
                                        "abACDEF", "Acd-DEF", "ACDEFcd"}, ch);
  assert(encodedDot.size() == encodedClean.size());
  for (size_t i = 0; i < encodedDot.size(); ++i) {
    assert(encodedDot[i].res == encodedClean[i].res);
    assert(encodedDot[i].dels == encodedClean[i].dels);
  }
  assert((encodedDot[0].dels == std::map<int, int>{{1, 2}}));
  assert((encodedDot[1].dels == std::map<int, int>{{1, 2}}));
  assert((encodedDot[2].dels == std::map<int, int>{{1, 2}}));
  assert(encodedDot[3].dels.empty());
  assert(encodedDot[4].dels.empty());
  assert((encodedDot[5].dels == std::map<int, int>{{0, 2}}));
  assert((encodedDot[6].dels == std::map<int, int>{{1, 2}}));
  assert(encodedDot[7].dels.empty());

  PackedMsa pm;
  pm.reserve(1, 5);
  int bad = -1;
  pm.appendEncoded("A..*DEF", ch, 0, &bad);
  assert(bad == (int)(unsigned char)'*');
}

void testSplitA3mByChainsDotPadding() {
  using lf::bioemu2x::splitA3mByChains;

  // Heteromer merged A3M: A (len 5) + B (len 3) with '.' inside and at chain boundary.
  const std::string hetDot =
      ">q\nA..CDEF..GHP\n"
      ">h1\nA..cdCDEF..G.ab.HP\n"
      ">h2\n...A..C-EF...G..H-..\n"
      ">allgap\n---...-----..\n";
  const auto hetParts = splitA3mByChains(hetDot, {5, 3});
  assert(hetParts.size() == 2);
  {
    const auto aRows = lf::bioemu2::detail::a3mRows(hetParts[0]);
    const auto bRows = lf::bioemu2::detail::a3mRows(hetParts[1]);
    assert(aRows.size() == 4 && bRows.size() == 4);
    for (const auto& r : aRows) assert(lf::bioemu2::detail::alignedWidth(r) == 5);
    for (const auto& r : bRows) assert(lf::bioemu2::detail::alignedWidth(r) == 3);
  }
  const std::string hetClean =
      ">q\nACDEFGHP\n"
      ">h1\nAcdCDEFGabHP\n"
      ">h2\nAC-EFGH-\n"
      ">allgap\n--------\n";
  const auto hetCleanParts = splitA3mByChains(hetClean, {5, 3});
  {
    const auto mkHet = [&](const std::vector<std::string>& parts) {
      Job j;
      Chain a, b;
      a.id = "A"; a.kind = "protein"; a.sequence = "ACDEF";
      a.unpairedMsa = parts[0]; a.pairedMsa = parts[0];
      a.hasUnpaired = true; a.hasPaired = true;
      b.id = "B"; b.kind = "protein"; b.sequence = "GHP";
      b.unpairedMsa = parts[1]; b.pairedMsa = parts[1];
      b.hasUnpaired = true; b.hasPaired = true;
      j.chains = {a, b};
      return featurise(j, noCcd(), "structure", nullptr, {});
    };
    const auto fDot = mkHet(hetParts);
    const auto fClean = mkHet(hetCleanParts);
    assert(fDot.tokens == 8);
    assert(fDot.msaRows == 6);  // 1 query + 2 kept paired + 3 non-query unpaired
    assertFeaturesEqual(fDot, fClean, "splitA3mByChains heteromer dot parity");
  }

  // 3-chain merged A3M ({5, 3, 2} and {1, 2}) exercising chunked + scalar interior boundary transitions.
  {
    const std::string triDot = ">q\nA..CDEFab..G..HP..cdKL\n>h1\n..A-DEF..G.ab.H-..K-..\n";
    const auto triParts = splitA3mByChains(triDot, {5, 3, 2});
    assert(triParts.size() == 3);
    const size_t wantW[3] = {5, 3, 2};
    for (int c = 0; c < 3; ++c) {
      const auto rows = lf::bioemu2::detail::a3mRows(triParts[c]);
      assert(rows.size() == 2);
      for (const auto& r : rows) assert(lf::bioemu2::detail::alignedWidth(r) == wantW[c]);
    }
    const auto singleParts = splitA3mByChains(">q\n..A..cd..KL..\n", {1, 2});
    assert(singleParts.size() == 2);
    assert(lf::bioemu2::detail::alignedWidth(lf::bioemu2::detail::a3mRows(singleParts[0])[0]) == 1);
    assert(lf::bioemu2::detail::alignedWidth(lf::bioemu2::detail::a3mRows(singleParts[1])[0]) == 2);
  }

  // One-copy homomer A3M: A (len 5) + B (len 5) given only 1 copy with '.' padding.
  const std::string homDot =
      ">q\nA..CDEF\n"
      ">h1\nA..cdCDEF\n"
      ">h2\n..A....C-EF..\n";
  const auto homParts = splitA3mByChains(homDot, {5, 5});
  assert(homParts.size() == 2);
  assert(homParts[1].empty());
  const auto homRowsA = lf::bioemu2::detail::a3mRows(homParts[0]);
  assert(homRowsA.size() == 3);
  for (const auto& r : homRowsA) assert(lf::bioemu2::detail::alignedWidth(r) == 5);
}

void testMonomerDotParity() {
  const std::string dotJson = R"({
    "name": "monomer_dot",
    "modelSeeds": [1],
    "sequences": [
      {"protein": {
        "id": "A",
        "sequence": "ACDEF",
        "unpairedMsa": ">q\nA..CDEF\n>h1\nA..cdCDEF\n>h2\nAcd..CDEF\n>h3\nAc.dCDEF\n>h4\n..A....C-EF..\n>h5\n---...--\n",
        "pairedMsa": "",
        "templates": []
      }}
    ]
  })";
  const std::string cleanJson = R"({
    "name": "monomer_clean",
    "modelSeeds": [1],
    "sequences": [
      {"protein": {
        "id": "A",
        "sequence": "ACDEF",
        "unpairedMsa": ">q\nACDEF\n>h1\nAcdCDEF\n>h2\nAcdCDEF\n>h3\nAcdCDEF\n>h4\nAC-EF\n>h5\n-----\n",
        "pairedMsa": "",
        "templates": []
      }}
    ]
  })";

  const Features fDot = featurise(jobFromAf3Json(lf::parseJson(dotJson)), noCcd(), "structure", nullptr, {});
  const Features fClean = featurise(jobFromAf3Json(lf::parseJson(cleanJson)), noCcd(), "structure", nullptr, {});
  assert(fDot.msaRows == 6);
  assert(fDot.tokens == 5);
  assertFeaturesEqual(fDot, fClean, "monomer dot parity");

  const int T = fDot.tokens;
  const auto& msa = fDot.ints.at("msa");
  const auto& hasDel = fDot.ints.at("has_deletion");
  const auto& delVal = fDot.floats.at("deletion_value");
  const float expectedDel2 = detail::deletionTransform(2);

  // h1 (row 1), h2 (row 2), h3 (row 3): exactly 2 insertions before col 1 (dots did not increment count).
  for (int row : {1, 2, 3}) {
    for (int col = 0; col < T; ++col) {
      const size_t idx = (size_t)row * T + col;
      assert(hasDel[idx] == (col == 1 ? 1 : 0));
      assert(delVal[idx] == (col == 1 ? expectedDel2 : 0.0f));
    }
  }
  // h4 (row 4, "..A....C-EF.."): zero deletions everywhere, GAP at col 2.
  for (int col = 0; col < T; ++col) {
    const size_t idx = (size_t)4 * T + col;
    assert(hasDel[idx] == 0);
    assert(delVal[idx] == 0.0f);
    assert((msa[idx] == GAP) == (col == 2));
  }
  // h5 (row 5, "---...--"): all GAP, zero deletions.
  for (int col = 0; col < T; ++col) {
    const size_t idx = (size_t)5 * T + col;
    assert(msa[idx] == GAP);
    assert(hasDel[idx] == 0);
    assert(delVal[idx] == 0.0f);
  }
}

void testHeteromerDotParityAndFiltering() {
  const std::string dotJson = R"({
    "name": "heteromer_dot",
    "modelSeeds": [1],
    "sequences": [
      {"protein": {
        "id": "A",
        "sequence": "ACDEF",
        "pairedMsa": ">q\nA..CDEF\n>allgap\n---...--\n>p1\nA..cdCDEF\n>p2\nA....C-EF\n",
        "unpairedMsa": ">q\nA..CDEF\n>u1\nAcd..CDEF\n>u2\nA....C-EF\n",
        "templates": []
      }},
      {"protein": {
        "id": "B",
        "sequence": "GHP",
        "pairedMsa": ">q\n..GHP\n>allgap\n---..\n>p1\nG.ab.HP\n>p2\nG..H-\n",
        "unpairedMsa": ">q\n..GHP..\n>u1\nG..H-\n",
        "templates": []
      }}
    ]
  })";
  const std::string cleanJson = R"({
    "name": "heteromer_clean",
    "modelSeeds": [1],
    "sequences": [
      {"protein": {
        "id": "A",
        "sequence": "ACDEF",
        "pairedMsa": ">q\nACDEF\n>allgap\n-----\n>p1\nAcdCDEF\n>p2\nAC-EF\n",
        "unpairedMsa": ">q\nACDEF\n>u1\nAcdCDEF\n>u2\nAC-EF\n",
        "templates": []
      }},
      {"protein": {
        "id": "B",
        "sequence": "GHP",
        "pairedMsa": ">q\nGHP\n>allgap\n---\n>p1\nGabHP\n>p2\nGH-\n",
        "unpairedMsa": ">q\nGHP\n>u1\nGH-\n",
        "templates": []
      }}
    ]
  })";

  const Features fDot = featurise(jobFromAf3Json(lf::parseJson(dotJson)), noCcd(), "structure", nullptr, {});
  const Features fClean = featurise(jobFromAf3Json(lf::parseJson(cleanJson)), noCcd(), "structure", nullptr, {});
  // 1 query + 2 kept paired (all-gap filtered) + 2 max unpaired (query deduplicated via eqUpperNoGaps).
  assert(fDot.msaRows == 5);
  assert(fDot.tokens == 8);
  assertFeaturesEqual(fDot, fClean, "heteromer dot parity");

  // Asymmetric all-gap paired row: A has "---...--" (must be dropped), B has "G..HP" (kept).
  // Depth must be min(1, 2) == 1, matching clean "-----".
  const std::string asymDotJson = R"({
    "name": "heteromer_asym_dot",
    "modelSeeds": [1],
    "sequences": [
      {"protein": {
        "id": "A",
        "sequence": "ACDEF",
        "pairedMsa": ">q\nACDEF\n>allgap\n---...--\n>p1\nA..cdCDEF\n",
        "unpairedMsa": ">q\nACDEF\n",
        "templates": []
      }},
      {"protein": {
        "id": "B",
        "sequence": "GHP",
        "pairedMsa": ">q\nGHP\n>p0\nG..HP\n>p1\nG.a.HP\n",
        "unpairedMsa": ">q\nGHP\n",
        "templates": []
      }}
    ]
  })";
  const std::string asymCleanJson = R"({
    "name": "heteromer_asym_clean",
    "modelSeeds": [1],
    "sequences": [
      {"protein": {
        "id": "A",
        "sequence": "ACDEF",
        "pairedMsa": ">q\nACDEF\n>allgap\n-----\n>p1\nAcdCDEF\n",
        "unpairedMsa": ">q\nACDEF\n",
        "templates": []
      }},
      {"protein": {
        "id": "B",
        "sequence": "GHP",
        "pairedMsa": ">q\nGHP\n>p0\nGHP\n>p1\nGaHP\n",
        "unpairedMsa": ">q\nGHP\n",
        "templates": []
      }}
    ]
  })";

  const Features fAsymDot = featurise(jobFromAf3Json(lf::parseJson(asymDotJson)), noCcd(), "structure", nullptr, {});
  const Features fAsymClean = featurise(jobFromAf3Json(lf::parseJson(asymCleanJson)), noCcd(), "structure", nullptr, {});
  assert(fAsymDot.msaRows == 2);
  assertFeaturesEqual(fAsymDot, fAsymClean, "heteromer asymmetric all-gap dot filtering");
}

void testInvalidRowsStillRejected() {
  // Too short after skipping dots: "A..CDE" has aligned width 4, expected 5.
  expectThrowsContaining([&]() {
    const auto j = lf::parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","unpairedMsa":">q\nACDEF\n>bad\nA..CDE\n"}}]})");
    (void)featurise(jobFromAf3Json(j), noCcd(), "structure", nullptr, {});
  }, "has aligned length 4, expected 5", "short row with dots");

  // "---.." has 5 raw chars but only 3 aligned columns, expected 5.
  expectThrowsContaining([&]() {
    const auto j = lf::parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","unpairedMsa":">q\nACDEF\n>bad\n---..\n"}}]})");
    (void)featurise(jobFromAf3Json(j), noCcd(), "structure", nullptr, {});
  }, "has aligned length 3, expected 5", "short gap+dot row");

  // Valid aligned width 5 with dots, but invalid residue '*'.
  expectThrowsContaining([&]() {
    const auto j = lf::parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","unpairedMsa":">q\nACDEF\n>bad\nA..*DEF\n"}}]})");
    (void)featurise(jobFromAf3Json(j), noCcd(), "structure", nullptr, {});
  }, "* is not an MSA residue", "invalid char alongside dots");

  // Paired MSA row with wrong aligned width alongside dots (6 dashes + 3 dots -> width 6 != 5).
  expectThrowsContaining([&]() {
    const auto j = lf::parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","pairedMsa":">q\nACDEF\n>bad\n---...---\n"}}]})");
    (void)featurise(jobFromAf3Json(j), noCcd(), "structure", nullptr, {});
  }, "has aligned length 6, expected 5", "wide paired row with dots");
}

void testLongRowSimdAndScalarDotParity() {
  using namespace lf::bioemu2::detail;
  // 64-residue query exercises AVX2 (>= 32B) and NEON (>= 16B) paths alongside scalar.
  const std::string seq =
      "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDE";
  assert(seq.size() == 64);

  const std::string dotGap64 = std::string(31, '-') + "..." + std::string(33, '-');
  const std::string cleanGap64 = std::string(64, '-');
  for (bool useAvx2 : {false, true}) {
    assert(alignedWidth(dotGap64, useAvx2) == 64);
    assert(!hasNonGap(dotGap64, useAvx2));
    assert(!hasNonGap(std::string(64, '.'), useAvx2));
    assert(hasNonGap(std::string(32, '.') + "A" + std::string(31, '-'), useAvx2));
  }

  // Row with insertions ending right at byte 32 (chunk boundary) followed by '.' and another insertion at byte 35.
  const std::string rowBoundaryDot =
      seq.substr(0, 30) + "ab" + "..." + "c" + seq.substr(30, 34);
  const std::string rowBoundaryClean =
      seq.substr(0, 30) + "abc" + seq.substr(30, 34);
  // Row with '.' in first 32B chunk and insertions in second chunk.
  const std::string rowEarlyDot =
      ".." + seq.substr(0, 15) + "cd..ef" + seq.substr(15, 25) + "g." + seq.substr(40, 24) + "..";
  const std::string rowEarlyClean =
      seq.substr(0, 15) + "cdef" + seq.substr(15, 25) + "g" + seq.substr(40, 24);
  // Row with raw size == 64 containing '.' (short aligned width 62 != 64, tests clean-row fast path break).
  const std::string rowShortDot = seq.substr(0, 31) + ".." + seq.substr(31, 31);
  assert(rowShortDot.size() == 64);
  for (bool useAvx2 : {false, true}) {
    assert(alignedWidth(rowBoundaryDot, useAvx2) == 64);
    assert(alignedWidth(rowEarlyDot, useAvx2) == 64);
    assert(alignedWidth(rowShortDot, useAvx2) == 62);
  }

  Chain ch;
  ch.id = "A";
  ch.kind = "protein";
  ch.sequence = seq;
  for (bool useAvx2 : {false, true}) {
    PackedMsa pmDot, pmClean;
    pmDot.reserve(3, 64);
    pmClean.reserve(3, 64);
    pmDot.appendEncoded(rowBoundaryDot, ch, 1, nullptr, useAvx2);
    pmDot.appendEncoded(rowEarlyDot, ch, 2, nullptr, useAvx2);
    pmDot.appendEncoded(dotGap64, ch, 3, nullptr, useAvx2);
    pmClean.appendEncoded(rowBoundaryClean, ch, 1, nullptr, useAvx2);
    pmClean.appendEncoded(rowEarlyClean, ch, 2, nullptr, useAvx2);
    pmClean.appendEncoded(cleanGap64, ch, 3, nullptr, useAvx2);
    assert(pmDot.res == pmClean.res);
    assert(pmDot.delOff == pmClean.delOff);
    assert(pmDot.dels == pmClean.dels);
    expectThrowsContaining([&]() {
      PackedMsa badPm;
      badPm.reserve(1, 64);
      badPm.appendEncoded(rowShortDot, ch, 1, nullptr, useAvx2);
    }, "has aligned length 62, expected 64", "long short row with dots");
  }

  // End-to-end featurise parity on 64-residue heteromer (exercises paired/unpaired SIMD paths).
  Job jDot, jClean;
  Chain aDot, bDot, aClean, bClean;
  aDot.id = aClean.id = "A";
  aDot.kind = aClean.kind = "protein";
  aDot.sequence = aClean.sequence = seq;
  aDot.hasPaired = aClean.hasPaired = true;
  aDot.hasUnpaired = aClean.hasUnpaired = true;
  aDot.pairedMsa = ">q\n" + seq + "\n>g\n" + dotGap64 + "\n>p1\n" + rowBoundaryDot + "\n>p2\n" + rowEarlyDot + "\n";
  aClean.pairedMsa = ">q\n" + seq + "\n>g\n" + cleanGap64 + "\n>p1\n" + rowBoundaryClean + "\n>p2\n" + rowEarlyClean + "\n";
  aDot.unpairedMsa = ">q\n.." + seq + "..\n>u1\n" + rowBoundaryDot + "\n>u2\n" + rowEarlyDot + "\n";
  aClean.unpairedMsa = ">q\n" + seq + "\n>u1\n" + rowBoundaryClean + "\n>u2\n" + rowEarlyClean + "\n";
  bDot.id = bClean.id = "B";
  bDot.kind = bClean.kind = "protein";
  bDot.sequence = bClean.sequence = "GHP";
  bDot.hasPaired = bClean.hasPaired = true;
  bDot.hasUnpaired = bClean.hasUnpaired = true;
  bDot.pairedMsa = ">q\nGHP\n>g\n---..\n>p1\nG.a.HP\n>p2\nG..H-\n";
  bClean.pairedMsa = ">q\nGHP\n>g\n---\n>p1\nGaHP\n>p2\nGH-\n";
  bDot.unpairedMsa = ">q\n..GHP\n>u1\nG..H-\n";
  bClean.unpairedMsa = ">q\nGHP\n>u1\nGH-\n";
  jDot.chains = {aDot, bDot};
  jClean.chains = {aClean, bClean};
  const Features fDot = featurise(jDot, noCcd(), "structure", nullptr, {});
  const Features fClean = featurise(jClean, noCcd(), "structure", nullptr, {});
  assertFeaturesEqual(fDot, fClean, "long row SIMD/scalar heteromer dot parity");
}

}  // namespace

int main() {
  testDetailHelpers();
  testSplitA3mByChainsDotPadding();
  testMonomerDotParity();
  testHeteromerDotParityAndFiltering();
  testInvalidRowsStillRejected();
  testLongRowSimdAndScalarDotParity();
  std::printf("bioemu2_a3m_dot_padding_test: ok\n");
  return 0;
}
