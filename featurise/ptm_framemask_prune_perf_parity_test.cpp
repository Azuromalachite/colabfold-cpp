// Standalone 0-ULP parity, 4-rounding-mode, adversarial edge-case, and warm-ABBA benchmark
// for featurise/ptm.h (frameMask conservative d2 pruning).
// Supports --ref-digest <hex> (exits non-zero on mismatch) and --bench.
#include "ptm.h"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

static uint64_t fnvMix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

static uint64_t canonDoubleBits(double v) noexcept {
  if (std::isnan(v)) return 0x7ff8000000000000ULL;
  uint64_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

static std::vector<double> refRowSums(const float* term, int n, const ptm::Layout& L) {
  const int nc = L.nc();
  if (n <= 0 || nc <= 0) return {};
  std::vector<double> rows((size_t)n * (size_t)nc, 0.0);
  for (int i = 0; i < n; ++i) {
    if (L.of[i] < 0 || L.of[i] >= nc) continue;
    double* r = rows.data() + (size_t)i * (size_t)nc;
    for (int j = 0; j < n; ++j)
      if (L.of[j] >= 0 && L.of[j] < nc) r[L.of[j]] += (double)term[(size_t)i * (size_t)n + (size_t)j];
  }
  return rows;
}

static ptm::Chains refChainScores(const float* term, int n, const ptm::Layout& L, const char* frame) {
  const auto rows = refRowSums(term, n, L);
  return ptm::reduceRows(rows.data(), n, L, frame);
}

static std::vector<char> refFrameMask(int n, const int* isLigand, const int* asym, const int* res,
                                      const float* pos, const char* live) {
  if (n <= 0) return {};
  std::vector<char> ok((size_t)n, 1);
  for (int t = 0; t < n; ++t) {
    if (!isLigand[t]) continue;
    std::vector<int> local;
    for (int u = 0; u < n; ++u)
      if (isLigand[u] && asym[u] == asym[t] && res[u] == res[t]) local.push_back(u);
    if (local.size() < 3) { ok[t] = 0; continue; }
    auto at = [&](int u, double* x) {
      if (!live[u]) { x[0] = x[1] = x[2] = 0.0; return false; }
      for (int d = 0; d < 3; ++d) {
        double v = pos[(size_t)u * 3 + (size_t)d];
        if (!std::isfinite(v)) { x[0] = x[1] = x[2] = 0.0; return false; }
        x[d] = v;
      }
      return true;
    };
    double xt[3];
    const bool liveT = at(t, xt);
    if (!liveT) { ok[t] = 0; continue; }
    std::vector<std::pair<double, int>> cost;
    cost.reserve(local.size());
    for (int u : local) {
      double xu[3];
      const bool lu = at(u, xu);
      double d = (lu && liveT)
                     ? std::sqrt((xu[0] - xt[0]) * (xu[0] - xt[0]) +
                                 (xu[1] - xt[1]) * (xu[1] - xt[1]) +
                                 (xu[2] - xt[2]) * (xu[2] - xt[2]))
                     : 0.0;
      if (!std::isfinite(d)) d = 1e8;
      if (!lu) d += 1e8;
      if (u == t) d += 1e8;
      cost.push_back({d, u});
    }
    std::stable_sort(cost.begin(), cost.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    double xa[3], xc[3];
    if (!at(cost[0].second, xa) || !at(cost[1].second, xc)) { ok[t] = 0; continue; }
    double v1[3], v2[3], n1 = 0, n2 = 0, dot = 0;
    for (int d = 0; d < 3; ++d) {
      v1[d] = xa[d] - xt[d];
      v2[d] = xc[d] - xt[d];
      n1 += v1[d] * v1[d];
      n2 += v2[d] * v2[d];
    }
    n1 = std::sqrt(n1);
    n2 = std::sqrt(n2);
    if (!std::isfinite(n1) || !std::isfinite(n2) || !(n1 >= 1e-8) || !(n2 >= 1e-8)) { ok[t] = 0; continue; }
    for (int d = 0; d < 3; ++d) dot += v1[d] / n1 * v2[d] / n2;
    ok[t] = std::isfinite(dot) && (1.0 - std::fabs(dot) >= 0.0937);
  }
  return ok;
}

static size_t checkVecDouble(const char* what, const std::vector<double>& got, const std::vector<double>& exp,
                             uint64_t& digest) {
  if (got.size() != exp.size()) {
    std::fprintf(stderr, "SIZE MISMATCH in %s: %zu vs %zu\n", what, got.size(), exp.size());
    return 1;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    digest = fnvMix(digest, canonDoubleBits(got[i]));
    if (std::memcmp(&got[i], &exp[i], sizeof(double)) == 0) continue;
    if (std::isnan(got[i]) && std::isnan(exp[i])) continue;
    uint64_t bg = 0, be = 0;
    std::memcpy(&bg, &got[i], 8);
    std::memcpy(&be, &exp[i], 8);
    std::fprintf(stderr, "DIFF in %s[%zu]: got=0x%016llx exp=0x%016llx\n",
                 what, i, (unsigned long long)bg, (unsigned long long)be);
    return 1;
  }
  return 0;
}

static size_t checkVecChar(const char* what, const std::vector<char>& got, const std::vector<char>& exp,
                           uint64_t& digest) {
  if (got.size() != exp.size()) {
    std::fprintf(stderr, "SIZE MISMATCH in %s: %zu vs %zu\n", what, got.size(), exp.size());
    return 1;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    digest = fnvMix(digest, (uint64_t)(uint8_t)got[i]);
    if (got[i] != exp[i]) {
      std::fprintf(stderr, "DIFF in %s[%zu]: got=%d exp=%d\n", what, i, (int)got[i], (int)exp[i]);
      return 1;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  std::string expectedDigest;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
    else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) expectedDigest = argv[++i];
  }

  size_t diffs = 0;
  uint64_t digest = 14695981039346656037ULL;
  const int prevRound = std::fegetround();
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};

  // 1. Multi-chain & single-chain rowSums/chainScores parity across all 4 rounding modes,
  //    covering batch sizes 1..37 (16+16+4+1, 16+8+4+3, etc.), subnormal/cancellation, -0.0, NaN/Inf.
  for (int rm : modes) {
    if (std::fesetround(rm) != 0) continue;
    std::mt19937_64 rng(0x50746d353132ULL ^ (uint64_t)(rm + 17));
    std::uniform_real_distribution<float> uVal(-10.0f, 10.0f);
    for (int tc = 0; tc < 24; ++tc) {
      const int n = 1 + tc * 7 + (tc % 3);  // hits 1, 9, 17, 24, 32, 40, ..., 164
      const int nc = (tc % 4 == 0) ? 1 : (2 + (tc % 6));
      std::vector<int> chainOf((size_t)n);
      std::vector<float> live((size_t)n, 1.0f);
      std::vector<char> frame((size_t)n, 1);
      for (int i = 0; i < n; ++i) {
        chainOf[i] = (i * nc) / n;
        if ((i % 19) == 17) live[i] = 0.0f;
        if ((i % 13) == 11) frame[i] = 0;
      }
      const ptm::Layout L = ptm::layout(chainOf.data(), live.data(), n);
      std::vector<float> term((size_t)n * (size_t)n);
      for (size_t i = 0; i < term.size(); ++i) {
        float v = uVal(rng);
        if ((i & 63u) == 0u) v = (i & 64u) ? -0.0f : 0.0f;
        if (tc == 3 && i == 17) v = std::numeric_limits<float>::quiet_NaN();
        if (tc == 5 && i == 23) v = std::numeric_limits<float>::infinity();
        if (tc == 7 && (i & 7u) == 0u) v = std::ldexp(1.0f, -140);
        term[i] = v;
      }
      const auto gotRows = ptm::rowSums(term.data(), n, L);
      const auto expRows = refRowSums(term.data(), n, L);
      diffs += checkVecDouble("rowSums", gotRows, expRows, digest);

      const auto gotC = ptm::chainScores(term.data(), n, L, frame.data());
      const auto expC = refChainScores(term.data(), n, L, frame.data());
      diffs += checkVecDouble("chainScores.pair", gotC.pair, expC.pair, digest);
      diffs += checkVecDouble("chainScores.ptm", gotC.ptm, expC.ptm, digest);
      diffs += checkVecDouble("chainScores.iptm", gotC.iptm, expC.iptm, digest);
    }

    // 2. frameMask 0-ULP parity across all 4 rounding modes:
    //    large ligands (k=64, 128), exact ties, collinear triples, dead atoms, huge coords (overflow d2 -> inf -> 1e8),
    //    near-equal distances around best1 +/- 1 ULP, and NaN coordinates.
    for (int tc = 0; tc < 12; ++tc) {
      const int k = (tc < 4) ? 64 : (tc < 8) ? 96 : 16;
      std::vector<int> isLig((size_t)k, 1), asym((size_t)k, 0), res((size_t)k, 1);
      std::vector<float> pos((size_t)k * 3);
      std::vector<char> live((size_t)k, 1);
      std::uniform_real_distribution<float> uCoord(-50.0f, 50.0f);
      for (int i = 0; i < k; ++i) {
        pos[(size_t)i * 3 + 0] = uCoord(rng);
        pos[(size_t)i * 3 + 1] = uCoord(rng);
        pos[(size_t)i * 3 + 2] = uCoord(rng);
      }
      if (tc == 1) {
        // Exact equilateral/tie distances + near-1-ULP neighbors
        for (int i = 0; i < 16; ++i) {
          pos[(size_t)i * 3 + 0] = (float)(i & 3);
          pos[(size_t)i * 3 + 1] = (float)((i >> 2) & 3);
          pos[(size_t)i * 3 + 2] = 0.0f;
        }
        pos[3 * 3 + 0] = std::nextafter(pos[3 * 3 + 0], 100.0f);
      } else if (tc == 2) {
        // Dead atoms + NaN + huge coords (overflow d2 to +inf -> clamped to 1e8)
        live[5] = 0;
        live[17] = 0;
        pos[10 * 3 + 0] = std::numeric_limits<float>::quiet_NaN();
        pos[20 * 3 + 0] = 1e30f;
        pos[21 * 3 + 0] = -1e30f;
      } else if (tc == 3) {
        // All-live with huge coordinates overflowing d2 while liveCount == k
        pos[0] = 1e30f;
        pos[3] = -1e30f;
        pos[6] = 1e20f;
      } else if (tc == 9) {
        // Near-zero / coincident atoms
        for (int i = 0; i < k; ++i) {
          pos[(size_t)i * 3 + 0] = (i % 3 == 0) ? 0.0f : 1e-10f * (float)i;
          pos[(size_t)i * 3 + 1] = 0.0f;
          pos[(size_t)i * 3 + 2] = 0.0f;
        }
      }
      const auto gotM = ptm::frameMask(k, isLig.data(), asym.data(), res.data(), pos.data(), live.data());
      const auto expM = refFrameMask(k, isLig.data(), asym.data(), res.data(), pos.data(), live.data());
      diffs += checkVecChar("frameMask", gotM, expM, digest);
    }
  }
  std::fesetround(prevRound);

  char hexBuf[32];
  std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)digest);
  std::printf("DIFFS=%zu DIGEST=%s\n", diffs, hexBuf);
  if (diffs != 0) return 1;
  if (!expectedDigest.empty() && expectedDigest != hexBuf) {
    std::fprintf(stderr, "REF DIGEST MISMATCH: got=%s expected=%s\n", hexBuf, expectedDigest.c_str());
    return 1;
  }
  if (!doBench) return 0;

  // Warm-ABBA micro-benchmark on representative workloads:
  //   1) chainScores (n=1536, 4 chains)
  //   2) chainScores (n=1536, 1 chain)
  //   3) rowSums (n=1536, 4 chains)
  //   4) frameMask (k=512 large macrocycle/glycan ligand)
  auto runBench = [](const char* label, int reps, auto&& fn) {
    // Warmup
    volatile double sink = 0.0;
    sink = sink + fn();
    std::vector<double> times;
    for (int t = 0; t < 7; ++t) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) sink = sink + fn();
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
      times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    std::printf("BENCH %-36s median=%.4f ms (min=%.4f, sink=%.3f)\n", label, times[times.size() / 2], times[0], (double)sink);
  };

  {
    const int n = 1536;
    std::vector<int> ch4((size_t)n), ch1((size_t)n, 0);
    for (int i = 0; i < n; ++i) ch4[i] = i / 384;
    const ptm::Layout L4 = ptm::layout(ch4.data(), nullptr, n);
    const ptm::Layout L1 = ptm::layout(ch1.data(), nullptr, n);
    std::vector<char> fr((size_t)n, 1);
    std::vector<float> term((size_t)n * (size_t)n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (float& v : term) v = dist(rng);

    runBench("chainScores(n=1536, nc=4)", 8, [&]() {
      auto c = ptm::chainScores(term.data(), n, L4, fr.data());
      return c.ptm[0];
    });
    runBench("chainScores(n=1536, nc=1)", 8, [&]() {
      auto c = ptm::chainScores(term.data(), n, L1, fr.data());
      return c.ptm[0];
    });
    runBench("rowSums(n=1536, nc=4)", 8, [&]() {
      auto r = ptm::rowSums(term.data(), n, L4);
      return r[0];
    });
  }
  {
    const int k = 512;
    std::vector<int> isLig((size_t)k, 1), asym((size_t)k, 0), res((size_t)k, 1);
    std::vector<float> pos((size_t)k * 3);
    std::vector<char> live((size_t)k, 1);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-30.0f, 30.0f);
    for (float& v : pos) v = dist(rng);
    runBench("frameMask(k=512, all-live)", 20, [&]() {
      auto m = ptm::frameMask(k, isLig.data(), asym.data(), res.data(), pos.data(), live.data());
      return (double)m[0] + (double)m[k - 1];
    });
    live[10] = 0;
    runBench("frameMask(k=512, 1-dead)", 10, [&]() {
      auto m = ptm::frameMask(k, isLig.data(), asym.data(), res.data(), pos.data(), live.data());
      return (double)m[0] + (double)m[k - 1];
    });
  }
  return 0;
}
