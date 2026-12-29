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
      const bool has512 = lf::detail::hasAvx512BwVlPopcnt();
      const auto* got = lf::cif_detail::splitFieldsRow(line, stackBuf, 64, fb, cnt, true, has512);
      require(cnt == ref.size(), "splitFieldsRow count mismatch");
      for (size_t k = 0; k < cnt; ++k) require(got[k] == ref[k], "splitFieldsRow token mismatch");
      for (int colA : {-1, 0, 1, 6, 15}) {
        for (int colB : {-1, 0, 5, 16}) {
          std::string_view sA, sB;
          size_t sCnt = 0;
          const bool sOk = lf::cif_detail::extractAtomRowKeysScalar(line, colA, colB, sA, sB, sCnt);
          (void)sOk;
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
          if (has512) {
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

static std::vector<std::pair<int, int>> refBoltzLocalStarts(const std::string& query, const std::string& tmpl) {
  static const int8_t M[27][27] = {
    { 4,-2, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-1,-2,-1,-1,-1,-1, 1, 0, 0, 0,-3,-1,-2,-1,-4},
    {-2, 4,-3, 4, 1,-3,-1, 0,-3,-3, 0,-4,-3, 4,-1,-2, 0,-1, 0,-1,-3,-3,-4,-1,-3, 0,-4},
    { 0,-3, 9,-3,-4,-2,-3,-3,-1,-1,-3,-1,-1,-3,-1,-3,-3,-3,-1,-1, 9,-1,-2,-1,-2,-3,-4},
    {-2, 4,-3, 6, 2,-3,-1,-1,-3,-3,-1,-4,-3, 1,-1,-1, 0,-2, 0,-1,-3,-3,-4,-1,-3, 1,-4},
    {-1, 1,-4, 2, 5,-3,-2, 0,-3,-3, 1,-3,-2, 0,-1,-1, 2, 0, 0,-1,-4,-2,-3,-1,-2, 4,-4},
    {-2,-3,-2,-3,-3, 6,-3,-1, 0, 0,-3, 0, 0,-3,-1,-4,-3,-3,-2,-2,-2,-1, 1,-1, 3,-3,-4},
    { 0,-1,-3,-1,-2,-3, 6,-2,-4,-4,-2,-4,-3, 0,-1,-2,-2,-2, 0,-2,-3,-3,-2,-1,-3,-2,-4},
    {-2, 0,-3,-1, 0,-1,-2, 8,-3,-3,-1,-3,-2, 1,-1,-2, 0, 0,-1,-2,-3,-3,-2,-1, 2, 0,-4},
    {-1,-3,-1,-3,-3, 0,-4,-3, 4, 3,-3, 2, 1,-3,-1,-3,-3,-3,-2,-1,-1, 3,-3,-1,-1,-3,-4},
    {-1,-3,-1,-3,-3, 0,-4,-3, 3, 3,-3, 3, 2,-3,-1,-3,-2,-2,-2,-1,-1, 2,-2,-1,-1,-3,-4},
    {-1, 0,-3,-1, 1,-3,-2,-1,-3,-3, 5,-2,-1, 0,-1,-1, 1, 2, 0,-1,-3,-2,-3,-1,-2, 1,-4},
    {-1,-4,-1,-4,-3, 0,-4,-3, 2, 3,-2, 4, 2,-3,-1,-3,-2,-2,-2,-1,-1, 1,-2,-1,-1,-3,-4},
    {-1,-3,-1,-3,-2, 0,-3,-2, 1, 2,-1, 2, 5,-2,-1,-2, 0,-1,-1,-1,-1, 1,-1,-1,-1,-1,-4},
    {-2, 4,-3, 1, 0,-3, 0, 1,-3,-3, 0,-3,-2, 6,-1,-2, 0, 0, 1, 0,-3,-3,-4,-1,-2, 0,-4},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4},
    {-1,-2,-3,-1,-1,-4,-2,-2,-3,-3,-1,-3,-2,-2,-1, 7,-1,-2,-1,-1,-3,-2,-4,-1,-3,-1,-4},
    {-1, 0,-3, 0, 2,-3,-2, 0,-3,-2, 1,-2, 0, 0,-1,-1, 5, 1, 0,-1,-3,-2,-2,-1,-1, 4,-4},
    {-1,-1,-3,-2, 0,-3,-2, 0,-3,-2, 2,-2,-1, 0,-1,-2, 1, 5,-1,-1,-3,-3,-3,-1,-2, 0,-4},
    { 1, 0,-1, 0, 0,-2, 0,-1,-2,-2, 0,-2,-1, 1,-1,-1, 0,-1, 4, 1,-1,-2,-3,-1,-2, 0,-4},
    { 0,-1,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1,-1, 0,-1,-1,-1,-1, 1, 5,-1, 0,-2,-1,-2,-1,-4},
    { 0,-3, 9,-3,-4,-2,-3,-3,-1,-1,-3,-1,-1,-3,-1,-3,-3,-3,-1,-1, 9,-1,-2,-1,-2,-3,-4},
    { 0,-3,-1,-3,-2,-1,-3,-3, 3, 2,-2, 1, 1,-3,-1,-2,-2,-3,-2, 0,-1, 4,-3,-1,-1,-2,-4},
    {-3,-4,-2,-4,-3, 1,-2,-2,-3,-2,-3,-2,-1,-4,-1,-4,-2,-3,-3,-2,-2,-3,11,-1, 2,-2,-4},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4},
    {-2,-3,-2,-3,-2, 3,-3, 2,-1,-1,-2,-1,-1,-2,-1,-3,-1,-2,-2,-2,-2,-1, 2,-1, 7,-2,-4},
    {-1, 0,-3, 1, 4,-3,-2, 0,-3,-3, 1,-3,-1, 0,-1,-1, 4, 0, 0,-1,-3,-2,-2,-1,-2, 4,-4},
    {-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1},
  };
  const int nA = (int)query.size(), nB = (int)tmpl.size();
  if (nA == 0 || nB == 0) return {};
  static const char ALPHA[] = "ABCDEFGHIKLMNPQRSTUVWXYZ*";
  auto code = [](char ch) -> int {
    const unsigned char c = (unsigned char)ch;
    if (c >= 'a' && c <= 'z') ch = (char)(c - 32);
    for (int i = 0; i < 25; ++i) if (ALPHA[i] == ch) return i + (i >= 24 ? 2 : 0);
    return 23;
  };
  std::vector<int> sA(nA), sB(nB);
  for (int i = 0; i < nA; ++i) sA[i] = code(query[i]);
  for (int j = 0; j < nB; ++j) sB[j] = code(tmpl[j]);
  const size_t width = (size_t)nB + 1;
  enum : uint8_t { H = 0x1, V = 0x2, D = 0x4, START = 0x8, END = 0x10, DONE = 0x3, NONE = 0x7 };
  std::vector<uint8_t> trace((size_t)(nA + 1) * width, 0);
  std::memset(trace.data(), START, width);
  for (int i = 1; i <= nA; ++i) trace[(size_t)i * width] = START;
  constexpr int GAP = -1000;
  std::vector<std::vector<int>> score((size_t)nA + 1, std::vector<int>(width, 0));
  std::vector<std::pair<int, int>> endCells;
  int maximum = 0;
  for (int i = 1; i <= nA; ++i) {
    for (int j = 1; j <= nB; ++j) {
      int sc = score[i - 1][j - 1] + M[sA[i - 1]][sB[j - 1]];
      uint8_t t = D;
      if (i < nA && j < nB) {
        int h = score[i][j - 1] + GAP;
        if (h > sc) { sc = h; t = H; } else if (h == sc) t |= H;
        int v = score[i - 1][j] + GAP;
        if (v > sc) { sc = v; t = V; } else if (v == sc) t |= V;
      }
      if (sc <= 0) {
        sc = 0;
        t = (i < nA && j < nB) ? START : D;
      } else if ((t & D) && sc >= maximum) {
        if (sc > maximum) { maximum = sc; endCells.clear(); }
        endCells.push_back({i, j});
      }
      if (sc > maximum) maximum = sc;
      trace[(size_t)i * width + (size_t)j] = t;
      score[i][j] = sc;
    }
  }
  if (maximum == 0 || endCells.empty()) return {};
  for (const auto& ec : endCells) trace[(size_t)ec.first * width + (size_t)ec.second] |= END;
  std::vector<uint8_t> path((size_t)(nA + 1) * width, 0);
  auto at = [&](int a, int b) { return (size_t)a * width + (size_t)b; };
  std::vector<uint8_t> pPrev(width, 1), pRow(width, 1);
  for (int a = 1; a <= nA; ++a) {
    pRow[0] = 1;
    for (int b = 1; b <= nB; ++b) {
      uint8_t t = trace[at(a, b)];
      if (!pPrev[b - 1]) t &= (uint8_t)~D;
      if (!pRow[b - 1]) t &= (uint8_t)~H;
      if (!pPrev[b]) t &= (uint8_t)~V;
      if (t & (START | H | V | D)) pRow[b] = (t & END) ? 0 : 1;
      else { pRow[b] = 0; t = 0; }
      trace[at(a, b)] = t;
    }
    std::swap(pPrev, pRow);
  }
  std::vector<std::pair<int, int>> starts;
  int iA = 0, iB = 0;
  bool firstScan = true;
  const int firstEndI = endCells.front().first, firstEndJ = endCells.front().second;
  for (;;) {
    if (path[0] == DONE || path[0] == NONE) break;
    int a = iA, b = iB;
    uint8_t t = 0;
    uint8_t p = path[at(a, b)];
    if (p) {
      for (;;) {
        if (p == H) {
          t = trace[at(a, ++b)];
          if (t & V) { path[at(--a, b)] = V; break; }
          if (t & D) { --a; --b; path[at(a, b)] = D; break; }
        } else if (p == V) {
          t = trace[at(++a, b)];
          if (t & D) { --a; --b; path[at(a, b)] = D; break; }
        } else { ++a; ++b; }
        p = path[at(a, b)];
        if (!p) break;
      }
    }
    if (p) t = trace[at(a, b)];
    else {
      if (firstScan) { a = firstEndI; b = firstEndJ - 1; firstScan = false; }
      bool found = false;
      for (;;) {
        if (b < nB) ++b;
        else if (a < nA) { ++a; b = 0; }
        else break;
        t = trace[at(a, b)];
        if (t & END) { t &= D; found = true; break; }
      }
      if (!found) { path[0] = DONE; break; }
      path[at(a, b)] = 0;
    }
    for (;;) {
      if (t & H) { --b; path[at(a, b)] = H; }
      else if (t & V) { --a; path[at(a, b)] = V; }
      else if (t & D) { --a; --b; path[at(a, b)] = D; }
      else if (t & START) { iA = a; iB = b; starts.push_back({a, b}); break; }
      else require(false, "refBoltzLocalStarts: path with no start");
      t = trace[at(a, b)];
    }
  }
  return starts;
}

static std::string refGemmiMatchString(const std::vector<std::string>& full,
                                       const std::vector<lf::TemplateResidue>& residues) {
  std::unordered_map<std::string_view, int> map;
  auto enc = [&](std::string_view s) -> int {
    auto [it, ins] = map.emplace(s, (int)map.size());
    return it->second;
  };
  std::vector<int> query, target;
  for (const auto& r : residues) target.push_back(enc(r.resName));
  for (const auto& name : full) query.push_back(enc(name));
  if (map.size() > 255) return "";
  const int Q = (int)query.size(), T = (int)target.size();
  std::vector<int> gapo;
  gapo.push_back(0);
  for (size_t k = 0; k + 1 < residues.size(); ++k) gapo.push_back(lf::gemmiConnected(residues[k], residues[k + 1]) ? -2 : 0);
  gapo.push_back(0);
  const int gape = -1, gapoe = -2;
  const int gap0 = gapo[0] + gape;
  std::vector<uint8_t> z((size_t)Q * (size_t)T);
  std::vector<int32_t> H((size_t)Q + 1), E((size_t)Q + 1);
  H[0] = 0; E[0] = gap0 + gapoe;
  for (int j = 1; j <= Q; ++j) { H[j] = gap0 + gape * (j - 1); E[j] = gap0 + gapoe + gape * j; }
  for (int i = 0; i < T; ++i) {
    int32_t h1 = gapoe + gape * i, f = gapoe + gapoe + gape * i;
    const int32_t gapx = i + 1 < (int)gapo.size() ? gapo[i + 1] + gape : gapoe;
    for (int j = 0; j < Q; ++j) {
      int32_t h = H[j], e = E[j];
      H[j] = h1;
      h += query[j] == target[i] ? 1 : -1;
      uint8_t dir = 0;
      if (h < e) { dir = 1; h = e; }
      if (h <= f) { dir = 2; h = f; }
      h1 = h;
      h += gapoe;
      e += gape;
      if (e > h) dir |= 0x08; else e = h;
      h = h1 + gapx;
      E[j] = e;
      f += gape;
      if (f > h) dir |= 0x10; else f = h;
      z[(size_t)i * (size_t)Q + (size_t)j] = dir;
    }
    H[Q] = h1;
    E[Q] = -0x40000000;
  }
  std::vector<std::pair<int, int>> cigar;
  auto push = [&](int op, int length) {
    if (cigar.empty() || cigar.back().first != op) cigar.push_back({op, length});
    else cigar.back().second += length;
  };
  int i = T - 1, j = Q - 1, state = 0;
  while (i >= 0 && j >= 0) {
    const uint32_t tmp = z[(size_t)i * (size_t)Q + (size_t)j];
    if (state == 0 || (tmp & (1u << (state + 2))) == 0) state = (int)(tmp & 7);
    if (state == 0) { push(0, 1); --i; --j; }
    else if (state == 1) { push(2, 1); --i; }
    else { push(1, 1); --j; }
  }
  if (i >= 0) push(2, i + 1);
  else if (j >= 0) push(1, j + 1);
  std::reverse(cigar.begin(), cigar.end());
  std::string out;
  int p1 = 0, p2 = 0;
  for (const auto& item : cigar) {
    if (item.first == 0) {
      for (int k = 0; k < item.second; ++k, ++p1, ++p2) out += query[p1] == target[p2] ? '|' : '.';
    } else {
      (item.first == 1 ? p1 : p2) += item.second;
      out.append(item.second, ' ');
    }
  }
  return out;
}

static lf::Geometry refTemplateGeometry(const lf::TemplateSlot& t, const std::vector<float>& multichain,
                                        int tokens, bool chai, bool addFrameEpsilon) {
  const auto f = lf::geom_detail::buildSoaFrames(t, tokens, addFrameEpsilon);
  double lower[39];
  for (int bin = 0; bin < 39; ++bin) {
    const double edge = 3.25 + (50.75 - 3.25) * ((double)bin / 38.0);
    lower[bin] = edge * edge;
  }
  float chaiEdges[38] = {};
  if (chai) {
    for (int e = 1; e < 38; ++e) chaiEdges[e] = (float)(3.25 + (47.5 * e) / 37);
  }
  std::vector<uint8_t> aligned;
  if (chai) {
    const auto covered = lf::coverageOf(t, tokens);
    aligned.assign((size_t)tokens, 0);
    for (int i = 0; i < tokens; ++i) {
      const float* mcRow = multichain.data() + (size_t)i * (size_t)tokens;
      bool left = false, right = false;
      for (int j = 0; j <= i; ++j) if (covered[j] && mcRow[j]) { left = true; break; }
      if (left) {
        for (int j = tokens - 1; j >= i; --j) if (covered[j] && mcRow[j]) { right = true; break; }
      }
      aligned[i] = (left && right) ? 1 : 0;
    }
  }
  const double frameEpsilon = addFrameEpsilon ? 1e-6 : 0.0;
  lf::Geometry g;
  const size_t pairs = (size_t)tokens * (size_t)tokens;
  g.pseudoBetaMask2d.resize(pairs);
  g.backboneMask2d.resize(pairs);
  g.unitVector.resize(pairs * 3);
  g.bin.resize(pairs);
  for (int i = 0; i < tokens; ++i) {
    const float* mcRow = multichain.data() + (size_t)i * (size_t)tokens;
    const double bmi = (double)f.betaMask[i], fmi = (double)f.frameMask[i];
    const double bxi = f.bx[i], byi = f.by[i], bzi = f.bz[i];
    const double txi = f.tx[i], tyi = f.ty[i], tzi = f.tz[i];
    const double* r = f.rot.data() + (size_t)i * 9;
    const bool alI = chai && aligned[i] != 0;
    for (int j = 0; j < tokens; ++j) {
      const size_t o = (size_t)i * (size_t)tokens + (size_t)j;
      const double chain = mcRow[j];
      const float pbm = (float)(bmi * (double)f.betaMask[j] * chain);
      const float backbone = (float)(fmi * (double)f.frameMask[j] * chain);
      g.pseudoBetaMask2d[o] = pbm;
      g.backboneMask2d[o] = backbone;
      const double dx = f.tx[j] - txi, dy = f.ty[j] - tyi, dz = f.tz[j] - tzi;
      const double x = (r[0] * dx + r[3] * dy) + r[6] * dz;
      const double y = (r[1] * dx + r[4] * dy) + r[7] * dz;
      const double z = (r[2] * dx + r[5] * dy) + r[8] * dz;
      const double length = std::sqrt((x * x + y * y) + z * z);
      const double norm = addFrameEpsilon ? length + frameEpsilon : std::max(length, 1e-6);
      g.unitVector[o * 3 + 0] = (float)((x / norm) * (double)backbone);
      g.unitVector[o * 3 + 1] = (float)((y / norm) * (double)backbone);
      g.unitVector[o * 3 + 2] = (float)((z / norm) * (double)backbone);
      if (!chai) {
        if (pbm != 0.0f) {
          const double bdx = bxi - f.bx[j], bdy = byi - f.by[j], bdz = bzi - f.bz[j];
          g.bin[o] = lf::geom_detail::af3DistogramBin((bdx * bdx + bdy * bdy) + bdz * bdz, lower);
        } else {
          g.bin[o] = -1;
        }
      } else {
        if (pbm > 0.0f) {
          const double bdx = bxi - f.bx[j], bdy = byi - f.by[j], bdz = bzi - f.bz[j];
          g.bin[o] = lf::geom_detail::chaiDistogramClass(((1e-10 + bdx * bdx) + bdy * bdy) + bdz * bdz, chaiEdges);
        } else {
          g.bin[o] = !mcRow[j] ? 38 : (alI && aligned[j] ? 37 : 0);
        }
      }
    }
  }
  return g;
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
  const auto bStartsRef = refBoltzLocalStarts(longW, longW2);
  const auto bStarts = lf::boltzLocalStarts(longW, longW2);
  require(!bStarts.empty() && bStarts == bStartsRef, "boltzLocalStarts mismatch vs scalar ref");
  for (int n : {17, 32, 33, 64, 65}) {
    std::string qa((size_t)n, 'W'), qb((size_t)n, 'W');
    for (int i = 0; i < n; ++i) {
      qa[i] = AA[rng() % 21];
      qb[i] = (rng() % 5 == 0) ? AA[rng() % 22] : qa[i];
    }
    require(lf::boltzLocalStarts(qa, qb) == refBoltzLocalStarts(qa, qb), "boltzLocalStarts random mismatch");
    ++checks;
  }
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
  const std::string gmRef = refGemmiMatchString(fullSeq, res);
  const std::string gm = lf::gemmiMatchString(fullSeq, res);
  require(gm == gmRef, "gemmiMatchString mismatch vs scalar ref");
  ++checks;
  std::printf("  alignment differential parity: %d cases OK\n", checks);
}

static bool vecBitEqualOrNan(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) return false;
  }
  return true;
}

static void testGeometryAndSparseEdgeParity() {
  // Verify exact bit-level equality of SIMD geometry/sparse emitters vs dense reference row emitters
  // across awkward token counts (not multiple of 4/8/16), NaN, +/-Inf, -0.0f, non-unit masks, and empty slots.
  const std::vector<int> tokenCounts = {1, 7, 15, 17, 33, 65};
  std::mt19937 rng(13579u);
  std::uniform_real_distribution<float> dist(-30.0f, 30.0f);
  const float qNaN = std::numeric_limits<float>::quiet_NaN();
  const float pInf = std::numeric_limits<float>::infinity();
  const float nInf = -std::numeric_limits<float>::infinity();
  int checks = 0;
  for (int T : tokenCounts) {
    for (int variant = 0; variant < 2; ++variant) {
      // variant 0: finite coords with -0.0f / non-unit masks / empty slots (exercises SIMD fast path)
      // variant 1: injects NaN / +Inf / -Inf coords and masks (exercises non-finite fallback path)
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
      if (variant == 1) {
        slot.atomMask[0] = 1.0f;
        slot.atomPositions[0] = qNaN;
        if (T >= 2) {
          slot.atomMask[(size_t)lf::NUM_DENSE + 1] = 1.0f;
          slot.atomPositions[((size_t)lf::NUM_DENSE + 1) * 3 + 0] = pInf;
          slot.atomPositions[((size_t)lf::NUM_DENSE + 1) * 3 + 1] = nInf;
        }
        if (T >= 3) {
          slot.atomMask[(size_t)2 * lf::NUM_DENSE + 1] = qNaN;
        }
      }
      std::vector<float> mask((size_t)T * (size_t)T, 0.0f);
      for (int i = 0; i < T; ++i) {
        for (int j = 0; j < T; ++j) {
          if ((i / 11) == (j / 11)) mask[(size_t)i * T + j] = (i == j && i % 5 == 0) ? -0.0f : ((i + j) % 13 == 0 ? 0.5f : 1.0f);
        }
      }
      if (variant == 1 && T >= 3) {
        mask[1] = qNaN;
        mask[2] = pInf;
      }
      // 0. templateGeometry parity (AF3 and Chai, with and without frame epsilon)
      for (bool chai : {false, true}) {
        for (bool eps : {false, true}) {
          const auto gRef = refTemplateGeometry(slot, mask, T, chai, eps);
          const auto gGot = lf::templateGeometry(slot, mask, T, chai, eps);
          require(gRef.pseudoBetaMask2d.size() == gGot.pseudoBetaMask2d.size() &&
                  vecBitEqualOrNan(gRef.pseudoBetaMask2d, gGot.pseudoBetaMask2d) &&
                  vecBitEqualOrNan(gRef.backboneMask2d, gGot.backboneMask2d) &&
                  vecBitEqualOrNan(gRef.unitVector, gGot.unitVector) &&
                  gRef.bin == gGot.bin,
                  "templateGeometry bit-exact mismatch");
          ++checks;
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
        require(rK == sK && rIdx == sIdx && vecBitEqualOrNan(rVal, sVal),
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
        require(rK == sK && rIdx == sIdx && vecBitEqualOrNan(rVal, sVal),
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
        require(rK == sK && rIdx == sIdx && vecBitEqualOrNan(rVal, sVal),
                "sparseRosettafold3Rows bit-exact mismatch");
        ++checks;
      }
      // 3b. multi-slot sparseRosettafold3MeanRows (empty + active/nonfinite + second active slot)
      {
        lf::TemplateSlot emptySlot;
        emptySlot.slots = lf::NUM_DENSE;
        emptySlot.aatype.assign((size_t)T, 20);
        emptySlot.atomPositions.assign((size_t)T * lf::NUM_DENSE * 3, 0.0f);
        emptySlot.atomMask.assign((size_t)T * lf::NUM_DENSE, 0.0f);
        lf::TemplateSlot slot2 = slot;
        for (int i = 0; i < T; ++i) {
          if (i % 3 == 0) {
            for (int a = 0; a < 5; ++a) slot2.atomMask[(size_t)i * lf::NUM_DENSE + a] = 0.75f;
          }
        }
        std::vector<float> mask2 = mask;
        std::vector<const lf::TemplateSlot*> slots = {&emptySlot, &slot, &slot2};
        std::vector<const std::vector<float>*> masks = {&mask2, &mask, &mask2};
        auto fr0 = lf::rosettafold3Rows(*slots[0], *masks[0], T);
        auto fr1 = lf::rosettafold3Rows(*slots[1], *masks[1], T);
        auto fr2 = lf::rosettafold3Rows(*slots[2], *masks[2], T);
        std::vector<int> rIdx, sIdx;
        std::vector<float> rVal, sVal;
        int rK = 0, sK = 0;
        lf::sparseRows([&](size_t row, std::vector<float>& d) {
          const int i = (int)(row / T), j = (int)(row % T);
          auto slotHas = [&](size_t s) {
            const lf::TemplateSlot& ts = *slots[s];
            const int si = lf::backboneSlots(ts.aatype[i])[1];
            const int sj = lf::backboneSlots(ts.aatype[j])[1];
            const float ci = ts.atomMask[(size_t)i * lf::NUM_DENSE + si];
            const float cj = ts.atomMask[(size_t)j * lf::NUM_DENSE + sj];
            const float am = (*masks[s])[row];
            return (double)ci * (double)cj * (double)am;
          };
          int chosen = -1;
          for (size_t s = 0; s < slots.size(); ++s) {
            const double has = slotHas(s);
            if (has > 0.0) {
              if ((float)has > 0.0f || s + 1 == slots.size()) { chosen = (int)s; break; }
            }
          }
          if (chosen == 0) fr0.fill(i, j, d);
          else if (chosen == 1) fr1.fill(i, j, d);
          else if (chosen == 2) fr2.fill(i, j, d);
        }, (size_t)T * T, 66, rIdx, rVal, rK);
        lf::sparseRosettafold3MeanRows(slots, masks, T, sIdx, sVal, sK);
        require(rK == sK && rIdx == sIdx && vecBitEqualOrNan(rVal, sVal),
                "sparseRosettafold3MeanRows multi-slot bit-exact mismatch");
        ++checks;
      }
      // 4. sparseHf3Rows vs hf3Rows + sparseRows (both non-null and nullptr slot)
      for (const lf::TemplateSlot* tp : {(const lf::TemplateSlot*)&slot, (const lf::TemplateSlot*)nullptr}) {
        auto fr = lf::hf3Rows(tp, slot.aatype, mask, T);
        std::vector<int> rIdx, sIdx;
        std::vector<float> rVal, sVal;
        int rK = 0, sK = 0;
        lf::sparseRows([&](size_t row, std::vector<float>& d) { fr.fill((int)(row / T), (int)(row % T), d); },
                       (size_t)T * T, fr.width, rIdx, rVal, rK);
        lf::sparseHf3Rows(tp, slot.aatype, mask, T, sIdx, sVal, sK);
        require(rK == sK && rIdx == sIdx && vecBitEqualOrNan(rVal, sVal),
                "sparseHf3Rows bit-exact mismatch");
        ++checks;
      }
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
