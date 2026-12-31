// Standalone 0-ULP bit-exact parity, rounding-mode stress, and benchmark driver
// for rfd4p::assign::minimize and rfd4p::assign::maximize in rfd4p/src/assign.h.
//
// Compile & run:
//   g++ -O2 -DNDEBUG -std=c++17 -Wall -Wextra -Werror -ffp-contract=off rfd4p/src/assign_perf_parity_test.cpp -o /tmp/assign_perf_parity_test
//   /tmp/assign_perf_parity_test
// Optional cross-build digest verification:
//   /tmp/assign_perf_parity_test --ref-digest <16-hex-digest>
// Optional benchmark timing mode (single workload pass per shape for external ABBA harness):
//   /tmp/assign_perf_parity_test --bench [iters]
#include "assign.h"

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint64_t FNV_OFFSET = 14695981039346656037ULL;
constexpr uint64_t FNV_PRIME = 1099511628211ULL;

inline uint64_t fnvMix64(uint64_t h, uint64_t x) {
  for (int b = 0; b < 8; ++b) {
    h ^= (x >> (b * 8)) & 0xFFu;
    h *= FNV_PRIME;
  }
  return h;
}

inline uint64_t hashAssignment(uint64_t h, const rfd4p::assign::Assignment& a) {
  h = fnvMix64(h, (uint64_t)a.row.size());
  h = fnvMix64(h, (uint64_t)a.col.size());
  for (size_t i = 0; i < a.row.size(); ++i) {
    h = fnvMix64(h, (uint64_t)(uint32_t)a.row[i]);
  }
  for (size_t i = 0; i < a.col.size(); ++i) {
    h = fnvMix64(h, (uint64_t)(uint32_t)a.col[i]);
  }
  return h;
}

struct Lcg {
  uint64_t s;
  explicit Lcg(uint64_t seed) : s(seed) {}
  uint64_t nextU64() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s;
  }
  double nextUnit() {
    // 53-bit uniform in [0, 1)
    return (double)(nextU64() >> 11) * (1.0 / 9007199254740992.0);
  }
  double nextRange(double lo, double hi) { return lo + nextUnit() * (hi - lo); }
};

struct CaseSpec {
  std::string name;
  int nRows;
  int nCols;
  bool isMax;
  std::vector<double> data;
};

std::vector<CaseSpec> buildCorpus() {
  std::vector<CaseSpec> cases;
  const double PINF = std::numeric_limits<double>::infinity();
  const double NINF = -std::numeric_limits<double>::infinity();
  const double QNAN = std::numeric_limits<double>::quiet_NaN();
  const double DMAX = std::numeric_limits<double>::max();
  const double DMIN = std::numeric_limits<double>::min();
  const double DENORM = std::numeric_limits<double>::denorm_min();

  // 1. Empty and degenerate shapes (0 rows, 0 cols, negative dimensions).
  cases.push_back({"empty_0x0_min", 0, 0, false, {}});
  cases.push_back({"empty_0x5_min", 0, 5, false, {}});
  cases.push_back({"empty_5x0_min", 5, 0, false, {}});
  cases.push_back({"neg_-3x4_min", -3, 4, false, {}});
  cases.push_back({"empty_0x0_max", 0, 0, true, {}});
  cases.push_back({"empty_0x7_max", 0, 7, true, {}});
  cases.push_back({"neg_4x-2_max", 4, -2, true, {}});

  // 2. Oversized buffers (trailing extreme/NaN values past nRows*nCols must be ignored).
  cases.push_back({"oversized_min", 2, 2, false, {2e-100, 1e-100, 1e-100, 2e-100, 1e308, QNAN}});
  cases.push_back({"oversized_max", 2, 2, true, {0.0, 1.0, 1.0, 0.0, 1e308, PINF}});

  // 3. All-equal ties, signed zeros (+0.0 vs -0.0), and quantized tie-heavy matrices.
  for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64, 65}) {
    std::vector<double> zeros((size_t)n * (size_t)n, 0.0);
    cases.push_back({"all_pos_zero_" + std::to_string(n), n, n, false, zeros});
    std::vector<double> altZero((size_t)n * (size_t)n);
    for (size_t i = 0; i < altZero.size(); ++i) altZero[i] = (i & 1u) ? -0.0 : +0.0;
    cases.push_back({"alt_signed_zero_" + std::to_string(n), n, n, false, altZero});
    std::vector<double> constNeg((size_t)n * (size_t)n, -42.5);
    cases.push_back({"all_equal_neg_" + std::to_string(n), n, n, true, constNeg});
  }

  // Quantized integer ties across SIMD widths (4, 8, 64 boundaries).
  {
    Lcg rng(0x1111222233334444ULL);
    for (int n : {7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 71, 72, 75, 127, 128, 129}) {
      std::vector<double> m((size_t)n * (size_t)n);
      for (double& x : m) x = (double)((int)(rng.nextU64() % 5u) - 2);
      cases.push_back({"quant_ties_min_" + std::to_string(n), n, n, false, m});
      cases.push_back({"quant_ties_max_" + std::to_string(n), n, n, true, m});
    }
  }

  // 4. Random dense continuous double matrices spanning SIMD/word boundaries.
  {
    Lcg rng(0xABCDEF0123456789ULL);
    for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 71, 72, 75, 127,
                  128, 129}) {
      std::vector<double> m((size_t)n * (size_t)n);
      for (double& x : m) x = rng.nextRange(-100.0, 100.0);
      cases.push_back({"dense_min_" + std::to_string(n), n, n, false, m});
      cases.push_back({"dense_max_" + std::to_string(n), n, n, true, m});
    }
  }

  // 5. Rectangular matrices (both nRows < nCols and nRows > nCols).
  {
    Lcg rng(0xCAFEBABE12345678ULL);
    const std::pair<int, int> rectShapes[] = {
        {1, 17},  {17, 1},  {3, 7},   {7, 3},   {4, 15},  {15, 4},  {5, 64},  {64, 5},
        {8, 65},  {65, 8},  {17, 73}, {73, 17}, {32, 95}, {95, 32}, {64, 131}, {131, 64},
    };
    for (const auto& [r, c] : rectShapes) {
      std::vector<double> m((size_t)r * (size_t)c);
      for (double& x : m) x = rng.nextRange(-50.0, 50.0);
      const std::string tag = std::to_string(r) + "x" + std::to_string(c);
      cases.push_back({"rect_min_" + tag, r, c, false, m});
      cases.push_back({"rect_max_" + tag, r, c, true, m});
    }
  }

  // 6. Non-finite costs (+Inf, -Inf, NaN): sparse, full row/col, all non-finite.
  {
    Lcg rng(0xDEADBEEF55AA1234ULL);
    for (int n : {4, 8, 9, 17, 65}) {
      std::vector<double> m((size_t)n * (size_t)n);
      for (size_t i = 0; i < m.size(); ++i) {
        const uint64_t r = rng.nextU64() % 11u;
        if (r == 0) m[i] = PINF;
        else if (r == 1) m[i] = NINF;
        else if (r == 2) m[i] = QNAN;
        else m[i] = rng.nextRange(-25.0, 25.0);
      }
      cases.push_back({"nonfinite_sparse_min_" + std::to_string(n), n, n, false, m});
      cases.push_back({"nonfinite_sparse_max_" + std::to_string(n), n, n, true, m});
    }
    cases.push_back({"all_nan_9x9_min", 9, 9, false, std::vector<double>(81, QNAN)});
    cases.push_back({"all_inf_9x9_max", 9, 9, true, std::vector<double>(81, PINF)});
    cases.push_back({"all_ninf_17x17_min", 17, 17, false, std::vector<double>(289, NINF)});
    // Full row non-finite + full col non-finite.
    std::vector<double> rc(17 * 17, 1.0);
    for (int j = 0; j < 17; ++j) rc[5 * 17 + j] = PINF;
    for (int i = 0; i < 17; ++i) rc[i * 17 + 11] = QNAN;
    cases.push_back({"row_col_nonfinite_17x17", 17, 17, false, rc});
  }

  // 7. Extreme magnitudes (rescaling scale != 1.0, DBL_MAX, subnormals, maximize halfScale).
  {
    cases.push_back({"extreme_inf_1e303", 2, 2, false, {PINF, 1e303, PINF, PINF}});
    cases.push_back({"extreme_wide_max", 2, 2, true, {1e308, 0.0, -1e308, QNAN}});
    cases.push_back({"extreme_wide_max2", 2, 2, true, {1e308, 1e308, -1e308, -1.5e308}});

    Lcg rng(0x9988776655443322ULL);
    for (int n : {8, 17, 65}) {
      std::vector<double> huge((size_t)n * (size_t)n);
      for (size_t i = 0; i < huge.size(); ++i) {
        const uint64_t r = rng.nextU64() % 13u;
        if (r == 0) huge[i] = PINF;
        else if (r == 1) huge[i] = QNAN;
        else if (r == 2) huge[i] = DMAX * 0.5;
        else if (r == 3) huge[i] = -DMAX * 0.5;
        else huge[i] = rng.nextRange(-1e304, 1e304);
      }
      cases.push_back({"huge_rescale_min_" + std::to_string(n), n, n, false, huge});
      cases.push_back({"huge_rescale_max_" + std::to_string(n), n, n, true, huge});

      std::vector<double> tiny((size_t)n * (size_t)n);
      for (size_t i = 0; i < tiny.size(); ++i) {
        const uint64_t r = rng.nextU64() % 5u;
        if (r == 0) tiny[i] = DENORM;
        else if (r == 1) tiny[i] = -DENORM;
        else if (r == 2) tiny[i] = DMIN;
        else tiny[i] = rng.nextRange(-1e-305, 1e-305);
      }
      cases.push_back({"subnormal_min_" + std::to_string(n), n, n, false, tiny});
      cases.push_back({"subnormal_max_" + std::to_string(n), n, n, true, tiny});
    }
  }

  // 8. Structured worst-case / long-augmenting-path matrices (monge / anti-monge / rank-1 + eps).
  {
    Lcg rng(0x5566778899AABBCCULL);
    for (int n : {32, 65, 96}) {
      std::vector<double> m((size_t)n * (size_t)n);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          m[(size_t)i * (size_t)n + (size_t)j] =
              (double)(i + 1) * (double)(j + 1) + rng.nextRange(-1e-6, 1e-6);
        }
      }
      cases.push_back({"structured_long_path_" + std::to_string(n), n, n, false, m});
    }
  }

  return cases;
}

void verifyGuards() {
  auto expectInvalid = [](auto&& fn, const char* expectedSubstr, const char* tag) {
    try {
      fn();
    } catch (const std::invalid_argument& e) {
      if (std::strstr(e.what(), expectedSubstr) == nullptr) {
        std::fprintf(stderr, "FAIL [%s]: unexpected message '%s' (expected substr '%s')\n", tag,
                     e.what(), expectedSubstr);
        std::exit(1);
      }
      return;
    }
    std::fprintf(stderr, "FAIL [%s]: expected std::invalid_argument\n", tag);
    std::exit(1);
  };

  expectInvalid([] { (void)rfd4p::assign::minimize({1.0, 2.0}, 2, 2); },
                "cost buffer smaller than nRows * nCols", "min_short_buf");
  expectInvalid([] { (void)rfd4p::assign::minimize({1.0}, INT_MAX, 1); }, "dimensions overflow",
                "min_intmax_rows");
  expectInvalid([] { (void)rfd4p::assign::minimize({1.0}, 1, INT_MAX); }, "dimensions overflow",
                "min_intmax_cols");
  expectInvalid([] { (void)rfd4p::assign::maximize({1.0, 2.0}, 2, 2); },
                "score buffer smaller than nRows * nCols", "max_short_buf");
  expectInvalid([] { (void)rfd4p::assign::maximize({1.0}, INT_MAX, 1); }, "dimensions overflow",
                "max_intmax_rows");
  expectInvalid([] { (void)rfd4p::assign::maximize({1.0}, 1, INT_MAX); }, "dimensions overflow",
                "max_intmax_cols");
}

void verifySolutionInvariants(const CaseSpec& cs, const rfd4p::assign::Assignment& a) {
  const int expectedLen = (cs.nRows > 0 && cs.nCols > 0) ? std::min(cs.nRows, cs.nCols) : 0;
  if ((int)a.row.size() != expectedLen || (int)a.col.size() != expectedLen) {
    std::fprintf(stderr, "FAIL [%s]: size mismatch got=(%zu,%zu) expected=%d\n", cs.name.c_str(),
                 a.row.size(), a.col.size(), expectedLen);
    std::exit(1);
  }
  if (expectedLen == 0) return;
  std::vector<uint8_t> seenRow((size_t)cs.nRows, 0), seenCol((size_t)cs.nCols, 0);
  for (int k = 0; k < expectedLen; ++k) {
    const int r = a.row[(size_t)k];
    const int c = a.col[(size_t)k];
    if (r < 0 || r >= cs.nRows || c < 0 || c >= cs.nCols || seenRow[(size_t)r] ||
        seenCol[(size_t)c]) {
      std::fprintf(stderr, "FAIL [%s]: invalid permutation at k=%d (%d,%d)\n", cs.name.c_str(), k,
                   r, c);
      std::exit(1);
    }
    if (k > 0 && r <= a.row[(size_t)(k - 1)]) {
      std::fprintf(stderr, "FAIL [%s]: rows not strictly ascending at k=%d\n", cs.name.c_str(), k);
      std::exit(1);
    }
    seenRow[(size_t)r] = 1;
    seenCol[(size_t)c] = 1;
  }
}

void runBench(int reps) {
  struct BenchShape {
    const char* label;
    int r, c;
    int iters;
    bool isMax;
  };
  const BenchShape shapes[] = {
      {"min_64x64", 64, 64, 200, false},
      {"min_128x128", 128, 128, 40, false},
      {"min_256x256", 256, 256, 10, false},
      {"min_512x512", 512, 512, 3, false},
      {"min_128x256", 128, 256, 25, false},
      {"max_256x256", 256, 256, 10, true},
  };
  uint64_t sink = FNV_OFFSET;
  for (const auto& s : shapes) {
    Lcg rng(0x13579BDF2468ACE0ULL ^ ((uint64_t)s.r << 16) ^ (uint64_t)s.c ^
            (s.isMax ? 0x5555ULL : 0ULL));
    std::vector<double> m((size_t)s.r * (size_t)s.c);
    for (double& x : m) x = rng.nextRange(-50.0, 50.0);
    // Warmup
    {
      const auto a = s.isMax ? rfd4p::assign::maximize(m, s.r, s.c)
                             : rfd4p::assign::minimize(m, s.r, s.c);
      sink = hashAssignment(sink, a);
    }
    const int totalIters = s.iters * reps;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < totalIters; ++it) {
      const auto a = s.isMax ? rfd4p::assign::maximize(m, s.r, s.c)
                             : rfd4p::assign::minimize(m, s.r, s.c);
      sink = hashAssignment(sink, a);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("BENCH %s iters=%d total_ms=%.4f us_per_call=%.3f\n", s.label, totalIters, ms,
                (ms * 1000.0) / (double)totalIters);
  }
  std::printf("BENCH_DIGEST %016llx\n", (unsigned long long)sink);
}

}  // namespace

int main(int argc, char** argv) {
  std::string refDigest;
  std::string dumpPath;
  bool printDigest = false;
  bool benchMode = false;
  int benchReps = 1;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) {
      refDigest = argv[++i];
    } else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
      dumpPath = argv[++i];
    } else if (std::strcmp(argv[i], "--print-digest") == 0) {
      printDigest = true;
    } else if (std::strcmp(argv[i], "--bench") == 0) {
      benchMode = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') benchReps = std::max(1, std::atoi(argv[++i]));
    }
  }

  if (benchMode) {
    runBench(benchReps);
    return 0;
  }

  verifyGuards();
  const auto cases = buildCorpus();

  FILE* dumpFp = nullptr;
  if (!dumpPath.empty()) {
    dumpFp = std::fopen(dumpPath.c_str(), "wb");
    if (!dumpFp) {
      std::fprintf(stderr, "FAIL: cannot open dump file '%s'\n", dumpPath.c_str());
      return 1;
    }
  }

  struct RoundMode {
    const char* name;
    int mode;
    uint64_t expectedDigest;
  };
  const RoundMode modes[] = {
      {"FE_TONEAREST", FE_TONEAREST, 0xcd9712e149b029fcULL},
      {"FE_UPWARD", FE_UPWARD, 0xbc5fa803f884f45cULL},
      {"FE_DOWNWARD", FE_DOWNWARD, 0x7d3b9a2613dc3d7cULL},
      {"FE_TOWARDZERO", FE_TOWARDZERO, 0x0b7003e147938dfcULL},
  };
  constexpr uint64_t EXPECTED_OVERALL_DIGEST = 0xf09c5f90c5749244ULL;

  const int savedRound = std::fegetround();
  uint64_t modeDigests[4] = {};
  uint64_t overallDigest = FNV_OFFSET;

  for (int m = 0; m < 4; ++m) {
    if (std::fesetround(modes[m].mode) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", modes[m].name);
      return 1;
    }
    uint64_t h = FNV_OFFSET;
    for (const auto& cs : cases) {
      const auto a = cs.isMax ? rfd4p::assign::maximize(cs.data, cs.nRows, cs.nCols)
                              : rfd4p::assign::minimize(cs.data, cs.nRows, cs.nCols);
      verifySolutionInvariants(cs, a);
      h = hashAssignment(h, a);
      if (dumpFp) {
        std::fprintf(dumpFp, "%s %s:", modes[m].name, cs.name.c_str());
        for (size_t k = 0; k < a.row.size(); ++k) {
          std::fprintf(dumpFp, " %d:%d", a.row[k], a.col[k]);
        }
        std::fprintf(dumpFp, "\n");
      }
    }
    modeDigests[m] = h;
    overallDigest = fnvMix64(overallDigest, h);
  }
  std::fesetround(savedRound);
  if (dumpFp) std::fclose(dumpFp);

  char hexBuf[32];
  std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)overallDigest);

  if (printDigest) {
    for (int m = 0; m < 4; ++m) {
      std::printf("MODE %s %016llx\n", modes[m].name, (unsigned long long)modeDigests[m]);
    }
    std::printf("OVERALL %s\n", hexBuf);
  }

  for (int m = 0; m < 4; ++m) {
    if (modeDigests[m] != modes[m].expectedDigest) {
      std::fprintf(stderr, "FAIL [%s]: digest mismatch got=%016llx expected=%016llx\n",
                   modes[m].name, (unsigned long long)modeDigests[m],
                   (unsigned long long)modes[m].expectedDigest);
      return 1;
    }
  }
  if (overallDigest != EXPECTED_OVERALL_DIGEST) {
    std::fprintf(stderr, "FAIL [OVERALL]: digest mismatch got=%s expected=%016llx\n", hexBuf,
                 (unsigned long long)EXPECTED_OVERALL_DIGEST);
    return 1;
  }

  if (!refDigest.empty()) {
    if (refDigest != hexBuf) {
      std::fprintf(stderr, "FAIL: ref-digest mismatch got=%s ref=%s\n", hexBuf, refDigest.c_str());
      return 1;
    }
  }

  std::printf("assign_perf_parity_test: %zu cases x 4 rounding modes PASSED (digest=%s)\n",
              cases.size(), hexBuf);
  return 0;
}
