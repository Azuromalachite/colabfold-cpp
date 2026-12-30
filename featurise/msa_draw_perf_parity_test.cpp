// Standalone bit-exact parity test for featurise/msa_draw.h scalar fast paths
// (packedSpanHasResidueScalar, unpackedSpanHasResidueScalar, msaChainOccupancy stack/heap spans,
// msaSlotSources shuffle & direct-fill no-shuffle, unpackMsaRow, unpackSlotRow).
//
// Compile & run:
//   g++ -O2 -std=c++17 -Wall -Wextra -Werror -ffp-contract=off -D_USE_MATH_DEFINES -I . featurise/msa_draw_perf_parity_test.cpp -o msa_draw_perf_parity_test && ./msa_draw_perf_parity_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "featurise/msa_draw.h"

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static bool refPackedHasRes(const int32_t* p, size_t len) {
  for (size_t k = 0; k < len; ++k) {
    const int32_t v = p[k];
    if (((v >> 16) & 1) != 0) {
      const int8_t c = (int8_t)(v & 0xff);
      if (c != 21 && c != 31) return true;
    }
  }
  return false;
}

static std::vector<uint8_t> refOccupancy(const lf::MsaPoolView& pool, int rows, size_t n,
                                         const std::vector<int>& chainOf, int chains) {
  if (rows <= 0 || n == 0 || chains <= 0) return {};
  std::vector<uint8_t> occ((size_t)rows * (size_t)chains, 0);
  for (int r = 0; r < rows; ++r) {
    for (size_t k = 0; k < n; ++k) {
      const int c = chainOf[k];
      if (occ[(size_t)r * (size_t)chains + (size_t)c]) continue;
      if (pool.packed) {
        const int32_t v = pool.packed[(size_t)r * n + k];
        if (((v >> 16) & 1) != 0 && (int8_t)(v & 0xff) != 21 && (int8_t)(v & 0xff) != 31)
          occ[(size_t)r * (size_t)chains + (size_t)c] = 1;
      } else {
        if (pool.mask[(size_t)r * n + k] > 0 && pool.codes[(size_t)r * n + k] != 21 && pool.codes[(size_t)r * n + k] != 31)
          occ[(size_t)r * (size_t)chains + (size_t)c] = 1;
      }
    }
  }
  return occ;
}

static std::vector<int> refSlotSources(const std::vector<int>& chosen, const std::vector<uint8_t>& occ,
                                       int rows, int chains, uint64_t seed, int pass, bool shuffle) {
  const int S = (int)chosen.size();
  if (chains <= 0 || S == 0) return {};
  std::vector<int> src((size_t)S * (size_t)chains);
  for (int k = 0; k < S; ++k)
    for (int c = 0; c < chains; ++c) src[(size_t)k * (size_t)chains + (size_t)c] = chosen[(size_t)k];
  if (rows <= 1 || (size_t)rows > occ.size() / (size_t)chains) return src;
  std::vector<uint8_t> picked((size_t)rows, 0);
  for (int r : chosen) if (r >= 0 && r < rows) picked[(size_t)r] = 1;
  const uint32_t seedBase = lf::msaSeedKey(seed) + (uint32_t)(pass + 1) * 0x9e3779b9u;
  for (int c = 0; c < chains; ++c) {
    size_t want = 0;
    for (int k = 0; k < S; ++k) {
      const int ch = chosen[(size_t)k];
      if (ch > 0 && ch < rows && !occ[(size_t)ch * (size_t)chains + (size_t)c]) ++want;
    }
    if (want == 0) continue;
    std::vector<int> donors;
    for (int r = 1; r < rows; ++r)
      if (!picked[(size_t)r] && occ[(size_t)r * (size_t)chains + (size_t)c]) donors.push_back(r);
    if (donors.empty()) continue;
    if (shuffle) {
      uint32_t state = lf::msaMix32(seedBase + (uint32_t)(c + 1) * 0x85ebca6bu);
      const size_t stop = std::min(want, donors.size() - 1);
      for (size_t a = 0; a < stop; ++a) {
        state += 0x9e3779b9u;
        const size_t b = a + (size_t)(((uint64_t)lf::msaMix32(state) * (uint32_t)(donors.size() - a)) >> 32);
        std::swap(donors[a], donors[b]);
      }
    }
    size_t d = 0;
    for (int k = 0; k < S && d < donors.size(); ++k) {
      const int ch = chosen[(size_t)k];
      if (ch > 0 && ch < rows && !occ[(size_t)ch * (size_t)chains + (size_t)c])
        src[(size_t)k * (size_t)chains + (size_t)c] = donors[d++];
    }
  }
  return src;
}

static void testPackedSpanEdgeCases() {
  const int32_t gapCells[] = {
      0,
      21 | (1 << 16),
      31 | (1 << 16),
      21 | (255 << 8) | (1 << 16) | (1 << 17),
      31 | (123 << 8) | (1 << 16) | (1 << 17),
      5 | (7 << 8) | (0 << 16) | (1 << 17), // masked off
      255 | (0 << 16),
  };
  const int32_t liveCells[] = {
      0 | (1 << 16),
      20 | (1 << 16),
      22 | (1 << 16),
      30 | (1 << 16),
      32 | (1 << 16),
      255 | (1 << 16), // -1 as int8_t
      19 | (200 << 8) | (1 << 16) | (1 << 17),
  };
  for (size_t len = 0; len <= 36; ++len) {
    std::vector<int32_t> buf(len);
    for (size_t i = 0; i < len; ++i) buf[i] = gapCells[i % (sizeof(gapCells) / sizeof(gapCells[0]))];
    check(!lf::msa_draw_detail::packedSpanHasResidueScalar(buf.data(), len), "all-gap packed span");
    for (size_t pos = 0; pos < len; ++pos) {
      for (int32_t live : liveCells) {
        const int32_t saved = buf[pos];
        buf[pos] = live;
        const bool got = lf::msa_draw_detail::packedSpanHasResidueScalar(buf.data(), len);
        const bool exp = refPackedHasRes(buf.data(), len);
        check(got == exp && got, "single-live packed span");
        buf[pos] = saved;
      }
    }
  }
}

static void testOccupancyStackAndHeapSpans() {
  // 20 interleaved chains/spans -> forces stackSpans[16] to spill into heapSpans.
  const int rows = 40;
  const int chains = 20;
  std::vector<int> asymId;
  for (int s = 0; s < 24; ++s) {
    const int id = (s % chains) + 1;
    const int len = 1 + (s % 11);
    for (int k = 0; k < len; ++k) asymId.push_back(id);
  }
  const size_t n = asymId.size();
  std::vector<int> chainOf;
  const int nCh = lf::msaChainIndex(asymId.data(), n, chainOf);
  check(nCh == chains, "chain count == 20");

  std::vector<int32_t> packed((size_t)rows * n), codes((size_t)rows * n);
  std::vector<float> del((size_t)rows * n), mask((size_t)rows * n);
  uint64_t rng = 0x12345678ULL;
  auto nextU = [&]() -> uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng >> 32);
  };
  for (int r = 0; r < rows; ++r) {
    for (size_t k = 0; k < n; ++k) {
      const uint32_t u = nextU();
      int c = ((u & 3u) == 0) ? (int)(u % 20u) : (((u & 1u) == 0) ? 21 : 31);
      int d = (int)((u >> 8) & 0xffu);
      int m = (int)((u >> 16) & 1u);
      int p = (int)((u >> 17) & 1u);
      packed[(size_t)r * n + k] = (c & 0xff) | (d << 8) | (m << 16) | (p << 17);
      codes[(size_t)r * n + k] = c;
      del[(size_t)r * n + k] = (float)d;
      mask[(size_t)r * n + k] = (float)m;
    }
  }
  // Edge float masks: NaN, -0.0, -1.0 should all behave as masked-off (> 0 is false).
  mask[0] = std::numeric_limits<float>::quiet_NaN();
  mask[1] = -0.0f;
  mask[2] = -1.0f;
  codes[0] = 0; codes[1] = 1; codes[2] = 2;

  lf::MsaPoolView pView{packed.data(), nullptr, nullptr, nullptr};
  lf::MsaPoolView uView{nullptr, codes.data(), del.data(), mask.data()};
  check(lf::msaChainOccupancy(pView, 0, n, chainOf, chains).empty(), "occ empty rows");
  check(lf::msaChainOccupancy(pView, rows, 0, chainOf, chains).empty(), "occ empty n");
  check(lf::msaChainOccupancy(pView, rows, n, chainOf, 0).empty(), "occ empty chains");

  const auto occP = lf::msaChainOccupancy(pView, rows, n, chainOf, chains);
  check(occP == refOccupancy(pView, rows, n, chainOf, chains), "occ packed >16 spans parity");
  const auto occU = lf::msaChainOccupancy(uView, rows, n, chainOf, chains);
  check(occU == refOccupancy(uView, rows, n, chainOf, chains), "occ unpacked >16 spans + NaN/-0 mask parity");
}

static void testSlotSourcesAndUnpack() {
  const int rows = 50, chains = 5;
  std::vector<uint8_t> occ((size_t)rows * (size_t)chains, 0);
  uint64_t rng = 0xCAFEBABEULL;
  auto nextU = [&]() -> uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng >> 32);
  };
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < chains; ++c) {
      // Chain 4 intentionally sparse to test exhausted donors.
      const uint32_t thresh = (c == 4) ? 20u : 2u;
      occ[(size_t)r * (size_t)chains + (size_t)c] = (r == 0 || (nextU() % thresh) == 0) ? 1 : 0;
    }
  }
  const std::vector<int> chosen = {0, 2, 5, 6, 7, 10, 11, 12, 15, 20, 25, 30, 35, 99 /*oob*/, -1 /*oob*/};
  for (bool shuf : {false, true}) {
    for (int pass = 0; pass < 4; ++pass) {
      const auto got = lf::msaSlotSources(chosen, occ, rows, chains, 0xABCD12345678ULL, pass, shuf);
      const auto exp = refSlotSources(chosen, occ, rows, chains, 0xABCD12345678ULL, pass, shuf);
      check(got == exp, shuf ? "msaSlotSources shuffle parity" : "msaSlotSources no-shuffle parity");
    }
  }
  check(lf::msaSlotSources({}, occ, rows, chains, 1, 0, true).empty(), "slotSources empty chosen");
  check(lf::msaSlotSources({0, 1}, occ, 1, chains, 1, 0, true).size() == (size_t)(2 * chains), "slotSources rows==1");

  // unpackMsaRow + unpackSlotRow (packed & unpacked, with and without paired)
  const size_t n = 45;
  std::vector<int> chainOf(n);
  for (size_t k = 0; k < n; ++k) chainOf[k] = (int)(k / 9);
  std::vector<int32_t> packed((size_t)rows * n), codes((size_t)rows * n);
  std::vector<float> del((size_t)rows * n), mask((size_t)rows * n);
  for (int r = 0; r < rows; ++r) {
    for (size_t k = 0; k < n; ++k) {
      const uint32_t u = nextU();
      const int c = (int)(int8_t)(u & 0xffu);
      const int d = (int)((u >> 8) & 0xffu);
      const int m = (int)((u >> 16) & 1u);
      const int p = (int)((u >> 17) & 1u);
      packed[(size_t)r * n + k] = (c & 0xff) | (d << 8) | (m << 16) | (p << 17);
      codes[(size_t)r * n + k] = c;
      del[(size_t)r * n + k] = (float)d;
      mask[(size_t)r * n + k] = (float)m;
    }
  }
  lf::MsaPoolView pView{packed.data(), nullptr, nullptr, nullptr};
  lf::MsaPoolView uView{nullptr, codes.data(), del.data(), mask.data()};
  std::vector<int> c1(n), c2(n), p1(n), p2(n);
  std::vector<float> d1(n), d2(n), m1(n), m2(n);
  for (int r : {0, 3, 17, 49}) {
    lf::unpackMsaRow(pView, (size_t)r, n, c1.data(), d1.data(), m1.data(), p1.data());
    lf::unpackMsaRow(pView, (size_t)r, n, c2.data(), d2.data(), m2.data(), nullptr);
    check(c1 == c2 && d1 == d2 && m1 == m2, "unpackMsaRow packed paired vs null");
    for (size_t k = 0; k < n; ++k) {
      const int32_t v = packed[(size_t)r * n + k];
      check(c1[k] == (int8_t)(v & 0xff), "unpackMsaRow code");
      check(d1[k] == (float)((v >> 8) & 0xff), "unpackMsaRow del");
      check(m1[k] == (float)((v >> 16) & 1), "unpackMsaRow mask");
      check(p1[k] == ((v >> 17) & 1), "unpackMsaRow paired");
    }
    lf::unpackMsaRow(uView, (size_t)r, n, c1.data(), d1.data(), m1.data(), p1.data());
    for (size_t k = 0; k < n; ++k) {
      check(c1[k] == codes[(size_t)r * n + k] && d1[k] == del[(size_t)r * n + k] &&
                m1[k] == mask[(size_t)r * n + k] && p1[k] == 0,
            "unpackMsaRow unpacked");
    }
  }
  const int rowSrc[chains] = {5, 12, 5, 33, 5};
  lf::unpackSlotRow(pView, 5, rowSrc, chainOf, chains, n, c1.data(), d1.data(), m1.data(), nullptr, nullptr, nullptr, p1.data());
  lf::unpackSlotRow(pView, 5, rowSrc, chainOf, chains, n, c2.data(), d2.data(), m2.data(), nullptr, nullptr, nullptr, nullptr);
  check(c1 == c2 && d1 == d2 && m1 == m2, "unpackSlotRow packed paired vs null");
  for (size_t k = 0; k < n; ++k) {
    const int sr = rowSrc[chainOf[k]];
    const int32_t v = packed[(size_t)sr * n + k];
    check(c1[k] == (int8_t)(v & 0xff) && d1[k] == (float)((v >> 8) & 0xff) && m1[k] == (float)((v >> 16) & 1),
          "unpackSlotRow packed values");
    check(p1[k] == (sr == 5 ? ((v >> 17) & 1) : 0), "unpackSlotRow paired cleared on filled chain");
  }
  lf::unpackSlotRow(uView, 5, rowSrc, chainOf, chains, n, c1.data(), d1.data(), m1.data(), nullptr, nullptr, nullptr, p1.data());
  for (size_t k = 0; k < n; ++k) {
    const int sr = rowSrc[chainOf[k]];
    check(c1[k] == codes[(size_t)sr * n + k] && d1[k] == del[(size_t)sr * n + k] &&
              m1[k] == mask[(size_t)sr * n + k] && p1[k] == 0,
          "unpackSlotRow unpacked");
  }
}

}  // namespace

int main() {
  testPackedSpanEdgeCases();
  testOccupancyStackAndHeapSpans();
  testSlotSourcesAndUnpack();
  std::printf("ALL CHECKS PASSED (%d checks)\n", gChecks);
  return 0;
}
