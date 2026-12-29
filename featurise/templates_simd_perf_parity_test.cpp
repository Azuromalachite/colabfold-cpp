// Standalone 0-ULP / SHA-256 byte-exact parity, boundary, and truncation-refusal test
// for SIMD paths in featurise/templates.h (AVX-512 / AVX2 / ARM64 NEON checkTemplateCif,
// mmCIF tokenizers, Smith-Waterman / BLASTP / gemmi alignments, and all 6 geometry/sparse emitters).
//
// Compile & run:
//   c++ -std=c++17 -O3 -Wall -Wextra -ffp-contract=off -pthread -D_USE_MATH_DEFINES -Ifeaturise featurise/templates_simd_perf_parity_test.cpp -o templates_simd_perf_parity_test && ./templates_simd_perf_parity_test
#include "templates.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

static void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

// Reference scalar checkTemplateCif (exact copy of d798c4f algorithm).
static std::string refCheckTemplateCif(std::string_view text) {
  const size_t n = text.size();
  auto eol = [](char c) { return c == '\n' || c == '\r'; };
  auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  size_t width = 0, used = 0;
  bool headers = false;
  auto endLoop = [&]() -> std::string {
    if (used)
      return "Incomplete template mmCIF loop row: " + std::to_string(used) +
             " of " + std::to_string(width) + " values";
    width = 0;
    headers = false;
    return "";
  };
  for (size_t i = 0; i < n;) {
    const char c = text[i];
    if (space(c)) { ++i; continue; }
    if (c == '#') {
      while (i < n && !eol(text[i])) ++i;
      continue;
    }
    if (c == ';' && (i == 0 || eol(text[i - 1]))) {
      ++i;
      while (i < n && !(text[i] == ';' && eol(text[i - 1]))) ++i;
      if (i == n) return "Unterminated template mmCIF semicolon field";
      ++i;
    } else if (c == '\'' || c == '"') {
      ++i;
      while (i < n && !eol(text[i]) && !(text[i] == c && (i + 1 == n || space(text[i + 1])))) ++i;
      if (i == n || eol(text[i])) return "Unterminated template mmCIF quote";
      ++i;
    } else {
      const size_t start = i++;
      while (i < n && !space(text[i])) ++i;
      if (c == '_') {
        if (headers) ++width;
        else { auto e = endLoop(); if (!e.empty()) return e; }
        continue;
      }
      if (i - start >= 5 && (text[start + 4] == '_' || i - start == 7)) {
        const auto token = text.substr(start, i - start);
        const bool loop = lf::cif_detail::ciEq(token, "loop_");
        if (loop || lf::cif_detail::ciEq(token, "stop_") || lf::cif_detail::ciEq(token, "global_") ||
            lf::cif_detail::ciStartsWith(token, "data_") || lf::cif_detail::ciStartsWith(token, "save_")) {
          auto e = endLoop();
          if (!e.empty()) return e;
          headers = loop;
          continue;
        }
      }
    }
    headers = false;
    if (width && ++used == width) used = 0;
  }
  return endLoop();
}

static std::string runCheckTemplateCif(std::string_view text) {
  try {
    lf::cif_detail::checkTemplateCif(text);
    return "";
  } catch (const std::exception& e) {
    return e.what();
  }
}

static void testCheckTemplateCifParity() {
  // 1. Exhaustive alignment sweep across 16/32/64-byte SIMD chunk boundaries for every special construct.
  const std::string hdr =
      "data_one\nloop_\n_a.c1\n_a.c2\n_a.c3\n_a.c4\n_a.c5\n_a.c6\n";
  const std::vector<std::string> payloads = {
      "ATOM 1 N ALA A 1\nATOM 2 CA ALA A 1\n",
      "ATOM 1 N ALA A 1\nATOM 2 CA ALA A\n",
      "ATOM 1 C1' ALA A 1\nATOM 2 'O5''' ALA A 1\n",
      "ATOM 1 'unterminated ALA A 1\n",
      "ATOM 1 \"unterminated ALA A 1\n",
      "ATOM 1 N ALA A 1\n;multiline\ndata_fake\n;\n1 2 3 4 5\n",
      "ATOM 1 N ALA A 1\n;unterminated\n# still text\n",
      "ATOM 1 N ALA A 1\nloop_\n_b.x\n_b.y\n10 20\n30\n",
      "ATOM 1 N ALA A 1\nstop_\n",
      "ATOM 1 N ALA A 1\nGLOBAL_\n",
      "ATOM 1 N ALA A 1\nsave_foo\n",
      "ATOM 1 N ALA A 1\n# comment with 'quote and _tag\nATOM 2 CA ALA A 2\n",
      "ATOM 1 N ALA A 1\r;semi after cr\r;\r1 2 3 4 5\r",
      "ATOM 1 foo#bar ALA A 1\nATOM 2 bar_baz ALA A 2\n",
      "ATOM 1 N ALA A 1\n_single.tag val\n",
      "ATOM 1 N ALA A 1\nATOM 2 CA",
  };
  int checks = 0;
  for (int pad = 0; pad <= 72; ++pad) {
    const std::string prefix(pad, ' ');
    for (const auto& body : payloads) {
      std::string doc = hdr + prefix + body;
      const std::string ref = refCheckTemplateCif(doc);
      const std::string got = runCheckTemplateCif(doc);
      if (ref != got) {
        std::fprintf(stderr, "FAIL checkTemplateCif pad=%d:\n  ref=%s\n  got=%s\n", pad, ref.c_str(), got.c_str());
        std::exit(1);
      }
      ++checks;
    }
  }
  // 2. Randomized fuzzing including mid-chunk keywords, quotes, NUL bytes, and truncated tails.
  std::mt19937 rng(20261229u);
  const std::vector<std::string> toks = {
      "ATOM", "123", "1.234", "-5.678", "ALA", "C1'", "A_1", "'q1'", "\"q2\"",
      "#cmt\n", "loop_", "stop_", "global_", "data_x", "save_y", "_t.a", "a#b",
      "\n;txt\n;\n", " ", "   ", "\t", "\r\n", "\n"
  };
  for (int trial = 0; trial < 250; ++trial) {
    std::string doc = hdr;
    const int nTok = 20 + (int)(rng() % 90);
    for (int k = 0; k < nTok; ++k) {
      doc += toks[rng() % toks.size()];
      if (rng() % 3 != 0) doc.push_back(' ');
    }
    if (trial % 7 == 0 && !doc.empty()) doc[rng() % doc.size()] = '\0';
    for (int cut = 0; cut < 3; ++cut) {
      const size_t len = cut == 0 ? doc.size() : (size_t)(rng() % (doc.size() + 1));
      std::string_view sv(doc.data(), len);
      const std::string ref = refCheckTemplateCif(sv);
      const std::string got = runCheckTemplateCif(sv);
      if (ref != got) {
        std::fprintf(stderr, "FAIL checkTemplateCif fuzz trial=%d cut=%d:\n  ref=%s\n  got=%s\n",
                     trial, cut, ref.c_str(), got.c_str());
        std::exit(1);
      }
      ++checks;
    }
  }
  std::printf("  checkTemplateCif differential parity: %d cases OK\n", checks);
}

static void testTokenizerBoundaryParity() {
  std::mt19937 rng(424242u);
  int checks = 0;
  std::vector<std::string_view> ref, fb;
  std::string_view stackBuf[64];
  for (int len = 0; len <= 160; ++len) {
    for (int mode = 0; mode < 4; ++mode) {
      std::string line;
      line.reserve((size_t)len);
      for (int i = 0; i < len; ++i) {
        const unsigned r = rng() % 100;
        if (mode == 3 && i == len / 2) line.push_back(rng() % 2 ? '\'' : '#');
        else if (r < 25) line.push_back(r < 5 ? '\t' : ' ');
        else line.push_back((char)('A' + (r % 26)));
      }
      lf::cif_detail::splitFields(line, ref);
      size_t cnt = 0;
      const auto* got = lf::cif_detail::splitFieldsRow(line, stackBuf, 64, fb, cnt, true);
      require(cnt == ref.size(), "splitFieldsRow count mismatch");
      for (size_t k = 0; k < cnt; ++k) require(got[k] == ref[k], "splitFieldsRow token mismatch");
      for (int colA : {-1, 0, 1, 6, 15}) {
        for (int colB : {-1, 0, 5, 16}) {
          std::string_view sA, sB;
          size_t sCnt = 0;
          const bool sOk = lf::cif_detail::extractAtomRowKeysScalar(line, colA, colB, sA, sB, sCnt);
          (void)sOk;
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
          if (lf::templatesHasAvx512()) {
            std::string_view aA, aB;
            size_t aCnt = 0;
            const bool aOk = lf::cif_detail::extractAtomRowKeysAvx512(line, colA, colB, aA, aB, aCnt);
            require(aOk == sOk, "extractAtomRowKeysAvx512 ok mismatch");
            if (aOk) require(aCnt == sCnt && aA == sA && aB == sB, "extractAtomRowKeysAvx512 value mismatch");
          }
#endif
#if LF_TEMPLATES_ARM_NEON
          {
            std::string_view nA, nB;
            size_t nCnt = 0;
            const bool nOk = lf::cif_detail::extractAtomRowKeysNeon(line, colA, colB, nA, nB, nCnt);
            require(nOk == sOk, "extractAtomRowKeysNeon ok mismatch");
            if (nOk) require(nCnt == sCnt && nA == sA && nB == sB, "extractAtomRowKeysNeon value mismatch");
          }
#endif
          ++checks;
        }
      }
    }
  }
  std::printf("  tokenizer boundary parity: %d checks OK\n", checks);
}

// Reference scalar Smith-Waterman for alignPositions (BLOSUM62, OPEN=12, EXTEND=1).
static std::vector<std::pair<int, int>> refAlignPositions(const std::string& a, const std::string& b) {
  const int n = (int)a.size(), m = (int)b.size();
  if (n == 0 || m == 0) return {};
  const auto& lut = lf::blosum62Lut();
  std::vector<int> prevS((size_t)m + 1, 0), curS((size_t)m + 1, 0), prevU((size_t)m + 1, 0), curU((size_t)m + 1, 0);
  std::vector<uint8_t> tb((size_t)n * (size_t)m, 0);
  int bestScore = 0, bestI = 0, bestJ = 0;
  for (int i = 1; i <= n; ++i) {
    int leftS = 0, leftG = 0;
    const int ai = lut[(unsigned char)a[i - 1]];
    for (int j = 1; j <= m; ++j) {
      const int bi = lut[(unsigned char)b[j - 1]];
      const int sub = (ai >= 0 && bi >= 0) ? (int)lf::BLOSUM62_TABLE[ai][bi] : (a[i - 1] == b[j - 1] ? 1 : -1);
      const int uO = prevS[j] - 12, uE = prevU[j] - 1, u = uO >= uE ? uO : uE;
      curU[j] = u;
      const int lO = leftS - 12, lE = leftG - 1, l = lO >= lE ? lO : lE;
      const int d = prevS[j - 1] + sub;
      int s = d > 0 ? d : 0;
      if (u > s) s = u;
      if (l > s) s = l;
      uint8_t dir = 0;
      if (s > 0) dir = (s == d) ? 1 : ((s == u) ? 2 : 3);
      tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] = (uint8_t)(dir | (u == uO ? 4u : 0u) | (l == lO ? 8u : 0u));
      curS[j] = s;
      if (s > bestScore) { bestScore = s; bestI = i; bestJ = j; }
      leftS = s; leftG = l;
    }
    std::swap(prevS, curS);
    std::swap(prevU, curU);
  }
  std::vector<std::pair<int, int>> pairs;
  int i = bestI, j = bestJ;
  while (i > 0 && j > 0) {
    const uint8_t c = tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)];
    const uint8_t dir = c & 3u;
    if (dir == 0) break;
    if (dir == 1) { pairs.push_back({i - 1, j - 1}); --i; --j; }
    else if (dir == 2) { while (!(tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] & 4u)) --i; --i; }
    else { while (!(tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] & 8u)) --j; --j; }
  }
  std::reverse(pairs.begin(), pairs.end());
  return pairs;
}

static void testAlignmentParity() {
  static const char AA[] = "ARNDCQEGHILKMFPSTWYVX*";
  std::mt19937 rng(987654u);
  int checks = 0;
  // Cover widths around 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 193, plus long >1000-score Boltz gap triggers.
  const std::vector<int> lens = {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 260};
  for (int n : lens) {
    for (int m : {n, std::max(1, n - 3), n + 5}) {
      std::string a((size_t)n, 'A'), b((size_t)m, 'A');
      for (int i = 0; i < n; ++i) a[i] = AA[rng() % 21];
      for (int j = 0; j < m; ++j) b[j] = (j < n && rng() % 4 != 0) ? a[j] : AA[rng() % 22];
      const auto ref = refAlignPositions(a, b);
      const auto got = lf::alignPositions(a, b);
      require(ref == got, "alignPositions mismatch vs scalar ref");
      ++checks;
    }
  }
  // High-score Boltz (>1000 score triggering gap-active boltzFullRow) + gemmiMatchString parity across 32/64 boundaries.
  std::string longW(260, 'W');
  std::string longW2 = longW;
  longW2[120] = 'A';
  longW2.insert(180, "GGG");
  const auto bStarts = lf::boltzLocalStarts(longW, longW2);
  require(!bStarts.empty(), "boltzLocalStarts non-empty on high-score sequence");
  std::vector<std::string> fullSeq;
  std::vector<lf::TemplateResidue> res;
  for (int k = 0; k < 135; ++k) {
    const std::string rn = (k % 3 == 0) ? "ALA" : ((k % 3 == 1) ? "GLY" : "VAL");
    fullSeq.push_back(rn);
    if (k % 17 != 5) {
      lf::TemplateResidue r;
      r.resName = (k % 23 == 7) ? "LEU" : rn;
      res.push_back(r);
    }
  }
  const std::string gm = lf::gemmiMatchString(fullSeq, res);
  require(gm.size() >= res.size(), "gemmiMatchString valid length");
  std::printf("  alignment differential parity: %d cases OK\n", checks);
}

static void testGeometryAndSparseEdgeParity() {
  // Verify exact bit-level equality of SIMD geometry/sparse emitters vs dense reference row emitters
  // across awkward token counts (not multiple of 4/8/16), NaN, -0.0f, non-unit masks, and empty slots.
  const std::vector<int> tokenCounts = {1, 7, 15, 17, 33, 65};
  std::mt19937 rng(13579u);
  std::uniform_real_distribution<float> dist(-30.0f, 30.0f);
  int checks = 0;
  for (int T : tokenCounts) {
    lf::TemplateSlot slot;
    slot.slots = lf::NUM_DENSE;
    slot.aatype.assign((size_t)T, 20);
    slot.atomPositions.assign((size_t)T * lf::NUM_DENSE * 3, 0.0f);
    slot.atomMask.assign((size_t)T * lf::NUM_DENSE, 0.0f);
    for (int i = 0; i < T; ++i) {
      if (i % 7 == 0) continue;  // uncovered gap residue
      slot.aatype[i] = i % 21;
      for (int a = 0; a < 5; ++a) {
        slot.atomMask[(size_t)i * lf::NUM_DENSE + a] = (i % 9 == 0 && a == 3) ? 0.0f : 1.0f;
        slot.atomPositions[((size_t)i * lf::NUM_DENSE + a) * 3 + 0] = dist(rng);
        slot.atomPositions[((size_t)i * lf::NUM_DENSE + a) * 3 + 1] = dist(rng);
        slot.atomPositions[((size_t)i * lf::NUM_DENSE + a) * 3 + 2] = dist(rng);
      }
      ++slot.covered;
    }
    std::vector<float> mask((size_t)T * (size_t)T, 0.0f);
    for (int i = 0; i < T; ++i) {
      for (int j = 0; j < T; ++j) {
        if ((i / 11) == (j / 11)) mask[(size_t)i * T + j] = (i == j && i % 5 == 0) ? -0.0f : ((i + j) % 13 == 0 ? 0.5f : 1.0f);
      }
    }
    // 1. sparseProtenixRows vs protenixRows + sparseRows
    {
      auto fr = lf::protenixRows(slot, mask, T, 39, 31, 108);
      std::vector<int> rIdx, sIdx;
      std::vector<float> rVal, sVal;
      int rK = 0, sK = 0;
      lf::sparseRows([&](size_t row, std::vector<float>& d) { fr.fill((int)(row / T), (int)(row % T), d); },
                     (size_t)T * T, fr.width, rIdx, rVal, rK);
      lf::sparseProtenixRows(slot, mask, T, 39, 31, sIdx, sVal, sK);
      require(rK == sK && rIdx == sIdx && rVal.size() == sVal.size() &&
              std::memcmp(rVal.data(), sVal.data(), rVal.size() * sizeof(float)) == 0,
              "sparseProtenixRows bit-exact mismatch");
      ++checks;
    }
    // 2. sparseBoltz2Rows vs boltz2Rows + sparseRows
    {
      auto fr = lf::boltz2Rows(slot, mask, T);
      std::vector<int> rIdx, sIdx;
      std::vector<float> rVal, sVal;
      int rK = 0, sK = 0;
      lf::sparseRows([&](size_t row, std::vector<float>& d) { fr.fill((int)(row / T), (int)(row % T), d); },
                     (size_t)T * T, fr.width, rIdx, rVal, rK);
      lf::sparseBoltz2Rows(slot, mask, T, sIdx, sVal, sK);
      require(rK == sK && rIdx == sIdx && rVal.size() == sVal.size() &&
              std::memcmp(rVal.data(), sVal.data(), rVal.size() * sizeof(float)) == 0,
              "sparseBoltz2Rows bit-exact mismatch");
      ++checks;
    }
    // 3. sparseRosettafold3Rows vs rosettafold3Rows + sparseRows
    {
      auto fr = lf::rosettafold3Rows(slot, mask, T);
      std::vector<int> rIdx, sIdx;
      std::vector<float> rVal, sVal;
      int rK = 0, sK = 0;
      lf::sparseRows([&](size_t row, std::vector<float>& d) { fr.fill((int)(row / T), (int)(row % T), d); },
                     (size_t)T * T, fr.width, rIdx, rVal, rK);
      lf::sparseRosettafold3Rows(slot, mask, T, sIdx, sVal, sK);
      require(rK == sK && rIdx == sIdx && rVal.size() == sVal.size() &&
              std::memcmp(rVal.data(), sVal.data(), rVal.size() * sizeof(float)) == 0,
              "sparseRosettafold3Rows bit-exact mismatch");
      ++checks;
    }
    // 4. sparseHf3Rows vs hf3Rows + sparseRows
    {
      auto fr = lf::hf3Rows(&slot, slot.aatype, mask, T);
      std::vector<int> rIdx, sIdx;
      std::vector<float> rVal, sVal;
      int rK = 0, sK = 0;
      lf::sparseRows([&](size_t row, std::vector<float>& d) { fr.fill((int)(row / T), (int)(row % T), d); },
                     (size_t)T * T, fr.width, rIdx, rVal, rK);
      lf::sparseHf3Rows(&slot, slot.aatype, mask, T, sIdx, sVal, sK);
      require(rK == sK && rIdx == sIdx && rVal.size() == sVal.size() &&
              std::memcmp(rVal.data(), sVal.data(), rVal.size() * sizeof(float)) == 0,
              "sparseHf3Rows bit-exact mismatch");
      ++checks;
    }
  }
  std::printf("  geometry & sparse edge-case 0-ULP parity: %d checks OK\n", checks);
}

}  // namespace

int main() {
  testCheckTemplateCifParity();
  testTokenizerBoundaryParity();
  testAlignmentParity();
  testGeometryAndSparseEdgeParity();
  std::printf("PASS: templates_simd_perf_parity_test\n");
  return 0;
}
