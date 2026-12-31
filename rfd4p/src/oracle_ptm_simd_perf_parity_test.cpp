// 0-ULP bit-exact parity (all 4 IEEE rounding modes) and ABBA benchmark for
// SIMD-accelerated predictedTmScore / detail::readChainTm / detail::TmBins in rfd4p/src/oracle.h.
//
// Build & run (fast parity default < 2s; pass --bench for ABBA timings):
//   g++ -O2 -std=c++17 -ffp-contract=off -D_USE_MATH_DEFINES -Irfd4p/src rfd4p/src/oracle_ptm_simd_perf_parity_test.cpp -o /tmp/oracle_ptm_simd_test && /tmp/oracle_ptm_simd_test
#include "../featurise/oracle_test_cpu/generate.cuh"
#define RFD4P_GENERATE_STUB_INCLUDED
#include "oracle.h"

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint32_t u32() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return (uint32_t)((s * 2685821657736338717ULL) >> 32);
  }
  float f32(float lo, float hi) {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
    return lo + (hi - lo) * ((float)(u32() & 0xFFFFFFu) / 16777216.0f);
  }
};

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC pop_options
#endif

bool eqBits64(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  return ua == ub;
}

uint64_t canonBits64(double a) {
  if (std::isnan(a)) return 0x7ff8000000000000ULL;
  uint64_t u = 0;
  std::memcpy(&u, &a, 8);
  return u;
}

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif

double refTermScalar(const float* x, const double* tmPerBin) {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  float top = x[0];
  for (int k = 1; k < 64; ++k) top = std::max(top, x[k]);
  float e[64];
  for (int k = 0; k < 64; ++k) e[k] = std::exp(x[k] - top);
  const float sum = rfd4p::oracle::detail::sum64(e);
  double t[64];
  for (int k = 0; k < 64; ++k) t[k] = (double)(e[k] / sum) * tmPerBin[k];
  return rfd4p::oracle::detail::sum64(t);
}

void buildRefTmBins(size_t m, double tmPerBin[64]) {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  const int clipped = std::max((int)m, 19);
  const double d0 = 1.24 * std::pow((double)(clipped - 15), 1.0 / 3) - 1.8;
  for (int k = 0; k < 64; ++k) {
    const float c = k < 63 ? 0.25f + 0.5f * (float)k : 31.75f;
    tmPerBin[k] = 1.0 / (1 + (double)(c * c) / (d0 * d0));
  }
}

double refPredictedTmScore(const std::vector<float>& logits, size_t n, const std::vector<int>& idx,
                           const std::vector<int>* asym) {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  const size_t m = idx.size();
  double tmPerBin[64];
  buildRefTmBins(m, tmPerBin);
  if (m == 0) return 0.0;
  std::vector<double> weighted(m);
  double best = -1.0, ans = 0.0;
  for (size_t r = 0; r < m; ++r) {
    size_t count = 0;
    for (size_t c = 0; c < m; ++c) count += !asym || (*asym)[r] != (*asym)[c];
    const double normed = 1.0 / (1e-8 + (double)count);
    const size_t rowBase = (size_t)idx[r] * n;
    for (size_t c = 0; c < m; ++c) {
      const bool pair = !asym || (*asym)[r] != (*asym)[c];
      const float* x = &logits[(rowBase + (size_t)idx[c]) * 64];
      const double term = refTermScalar(x, tmPerBin) * (pair ? 1.0 : 0.0);
      weighted[c] = term * (pair ? normed : 0.0);
    }
    const double score = rfd4p::oracle::pairwiseSum(weighted.data(), m);
    if (r == 0) ans = score;
    if (score > best) { best = score; ans = score; }
  }
  return ans;
}

void refReadChainTm(const std::string& path, size_t n, const std::vector<int>& lengths,
                    const std::vector<size_t>& off, rfd4p::oracle::Summary& s) {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  const size_t nc = lengths.size();
  std::vector<float> logits(n * n * 64);
  {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f || std::fread(logits.data(), sizeof(float), logits.size(), f) != logits.size()) {
      if (f) std::fclose(f);
      rfd4p::oracle::refuse("cannot read " + path);
    }
    std::fclose(f);
  }
  std::vector<int> chainOf(n);
  for (size_t c = 0; c < nc; ++c) {
    for (int i = 0; i < lengths[c]; ++i) chainOf[off[c] + (size_t)i] = (int)c;
  }
  s.chainPtm.clear();
  s.pairIptm.assign(nc, std::vector<double>(nc, 0.0));
  for (size_t a = 0; a < nc; ++a) {
    std::vector<int> ra;
    for (size_t i = 0; i < n; ++i) if (chainOf[i] == (int)a) ra.push_back((int)i);
    s.chainPtm.push_back(rfd4p::oracle::npRound4(refPredictedTmScore(logits, n, ra, nullptr)));
    for (size_t b = a; b < nc; ++b) {
      std::vector<int> both, asym;
      for (size_t i = 0; i < n; ++i) {
        if (chainOf[i] == (int)a || chainOf[i] == (int)b) { both.push_back((int)i); asym.push_back(chainOf[i]); }
      }
      const double score = refPredictedTmScore(logits, n, both, a != b ? &asym : nullptr);
      const double rounded = rfd4p::oracle::npRound4f((float)score);
      s.pairIptm[a][b] = s.pairIptm[b][a] = rounded;
    }
  }
}

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC pop_options
#endif

int testFiniteLogits64() {
  int diffs = 0;
  float x[64];
  for (int k = 0; k < 64; ++k) x[k] = (float)(k - 32) * 0.25f;
  auto check = [&](const char* tag, bool expect) {
    const bool got = rfd4p::oracle::detail::finiteLogits64(x);
    if (got != expect) { ++diffs; std::fprintf(stderr, "DIFF finiteLogits64 %s: got=%d want=%d\n", tag, (int)got, (int)expect); }
#if LF_ORACLE_X86_AVX2
    const int lvl = rfd4p::oracle::detail::tmSimdLevel();
    if (lvl >= 1 && rfd4p::oracle::detail::finiteLogits64Avx2(x) != expect) {
      ++diffs; std::fprintf(stderr, "DIFF finiteLogits64Avx2 %s\n", tag);
    }
#if LF_ORACLE_X86_AVX512
    if (lvl >= 2 && rfd4p::oracle::detail::finiteLogits64Avx512(x) != expect) {
      ++diffs; std::fprintf(stderr, "DIFF finiteLogits64Avx512 %s\n", tag);
    }
#endif
#endif
  };
  check("finite", true);
  x[0] = -0.0f; x[1] = 0.0f;
  x[2] = std::numeric_limits<float>::denorm_min();
  x[3] = -std::numeric_limits<float>::denorm_min();
  x[4] = std::numeric_limits<float>::max();
  x[5] = -std::numeric_limits<float>::max();
  check("finite_extremes", true);
  for (int k = 0; k < 64; ++k) {
    const float saved = x[k];
    x[k] = std::numeric_limits<float>::quiet_NaN();
    check("nan_lane", false);
    x[k] = std::numeric_limits<float>::infinity();
    check("pinf_lane", false);
    x[k] = -std::numeric_limits<float>::infinity();
    check("ninf_lane", false);
    x[k] = saved;
  }
  return diffs;
}

int testDirectKernelsAndFeInvalid() {
  int diffs = 0;
  Rng rng(0xabcdef1234567890ULL);
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* names[4] = {"NEAREST", "UPWARD", "DOWNWARD", "TOWARDZERO"};

  // Build tricky 64-logit vectors: normal, zeros/signed-zero, subnormals,
  // large negatives (subnormal exp boundary), extreme spread, ties, non-finite.
  std::vector<std::vector<float>> vecs;
  {
    std::vector<float> v(64);
    // 0: -0.0 first, +0.0 second, negative rest
    for (int k = 0; k < 64; ++k) v[k] = -0.5f * (float)k;
    v[0] = -0.0f; v[1] = 0.0f;
    vecs.push_back(v);
    // 1: +0.0 first, -0.0 second
    v[0] = 0.0f; v[1] = -0.0f;
    vecs.push_back(v);
    // 2: all -0.0
    std::fill(v.begin(), v.end(), -0.0f);
    vecs.push_back(v);
    // 3: all ties
    std::fill(v.begin(), v.end(), -3.25f);
    vecs.push_back(v);
    // 4: subnormals + signed zero
    for (int k = 0; k < 64; ++k) {
      const float s = std::numeric_limits<float>::denorm_min();
      v[k] = (k % 4 == 0) ? -0.0f : (k % 4 == 1) ? 0.0f : (k % 4 == 2) ? s : -s;
    }
    vecs.push_back(v);
    // 5: mixed in-range and < -87.0f (subnormal exp & underflow)
    for (int k = 0; k < 64; ++k) v[k] = -(float)k * 2.1f;
    v[0] = 0.0f; v[1] = -87.0f; v[2] = -87.336548f; v[3] = -88.722839f;
    v[4] = -103.97208f; v[5] = -105.0f; v[6] = -1e20f; v[7] = -1e30f;
    vecs.push_back(v);
    // 6: extreme finite spread causing x[k] - top == -INFINITY
    for (int k = 0; k < 64; ++k) v[k] = (k & 1) ? -3.0e38f : 3.0e38f;
    vecs.push_back(v);
    // 7..10: non-finite cases
    for (int k = 0; k < 64; ++k) v[k] = rng.f32(-8.0f, 3.0f);
    v[19] = std::numeric_limits<float>::quiet_NaN();
    vecs.push_back(v);
    v[19] = std::numeric_limits<float>::infinity();
    vecs.push_back(v);
    v[19] = -std::numeric_limits<float>::infinity();
    vecs.push_back(v);
    std::fill(v.begin(), v.end(), -std::numeric_limits<float>::infinity());
    vecs.push_back(v);
    // 11..110: random vectors spanning wide and narrow ranges
    for (int t = 0; t < 100; ++t) {
      const float lo = (t % 3 == 0) ? -120.0f : (t % 3 == 1) ? -12.0f : -1.0f;
      const float hi = (t % 3 == 0) ? 10.0f : (t % 3 == 1) ? 4.0f : 1.0f;
      for (int k = 0; k < 64; ++k) v[k] = rng.f32(lo, hi);
      vecs.push_back(v);
    }
  }

  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) return 1;
    const size_t mVal = 37 + (size_t)mi * 13;
    rfd4p::oracle::detail::TmBins bins(mVal);
    double refTab[64];
    buildRefTmBins(mVal, refTab);
    for (int k = 0; k < 64; ++k) {
      if (!eqBits64(bins.tmPerBin[k], refTab[k])) {
        ++diffs;
        std::fprintf(stderr, "DIFF tmPerBin mode=%s k=%d\n", names[mi], k);
      }
    }
    for (size_t vi = 0; vi < vecs.size(); ++vi) {
      const float* x = vecs[vi].data();
      const double want = refTermScalar(x, refTab);
      const double got = bins.term(x);
      if (!eqBits64(got, want)) {
        if (diffs < 10) std::fprintf(stderr, "DIFF bins.term mode=%s v=%zu got=%.17g want=%.17g\n", names[mi], vi, got, want);
        ++diffs;
      }
#if LF_ORACLE_X86_AVX2
      const int simdLvl = rfd4p::oracle::detail::tmSimdLevel();
      if (simdLvl >= 1) {
        const double g = rfd4p::oracle::detail::termAvx2NoZiv(x, bins.tmPerBin);
        if (!eqBits64(g, want)) {
          if (diffs < 10) std::fprintf(stderr, "DIFF termAvx2NoZiv mode=%s v=%zu\n", names[mi], vi);
          ++diffs;
        }
      }
#if LF_ORACLE_X86_AVX512
      if (simdLvl >= 2) {
        const double g = rfd4p::oracle::detail::termAvx512NoZiv(x, bins.tmPerBin);
        if (!eqBits64(g, want)) {
          if (diffs < 10) std::fprintf(stderr, "DIFF termAvx512NoZiv mode=%s v=%zu\n", names[mi], vi);
          ++diffs;
        }
      }
#endif
#if LF_ORACLE_ZIV_EXPF
      const int zivLvl = rfd4p::oracle::detail::tmZivSimdLevel();
      if (mi == 0 && zivLvl >= 1) {
        if (vi == 5) std::feclearexcept(FE_ALL_EXCEPT);
        const double g = rfd4p::oracle::detail::termAvx2Ziv(x, bins.tmPerBin);
        if (vi == 5 && std::fetestexcept(FE_INVALID)) {
          ++diffs; std::fprintf(stderr, "DIFF FE_INVALID raised in termAvx2Ziv\n");
        }
        if (!eqBits64(g, want)) {
          if (diffs < 10) std::fprintf(stderr, "DIFF termAvx2Ziv v=%zu\n", vi);
          ++diffs;
        }
      }
#if LF_ORACLE_X86_AVX512
      if (mi == 0 && zivLvl >= 2) {
        if (vi == 5) std::feclearexcept(FE_ALL_EXCEPT);
        const double g = rfd4p::oracle::detail::termAvx512Ziv(x, bins.tmPerBin);
        if (vi == 5 && std::fetestexcept(FE_INVALID)) {
          ++diffs; std::fprintf(stderr, "DIFF FE_INVALID raised in termAvx512Ziv\n");
        }
        if (!eqBits64(g, want)) {
          if (diffs < 10) std::fprintf(stderr, "DIFF termAvx512Ziv v=%zu\n", vi);
          ++diffs;
        }
      }
#endif
#endif
#endif
    }
  }
  std::fesetround(FE_TONEAREST);
  return diffs;
}

int testAllRoundingModes(const fs::path& dir, std::vector<uint64_t>* dumpOut) {
  int diffs = 0;
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* names[4] = {"NEAREST", "UPWARD", "DOWNWARD", "TOWARDZERO"};

  auto record = [&](double got, double want, const char* tag) {
    if (dumpOut) dumpOut->push_back(canonBits64(got));
    if (!eqBits64(got, want)) {
      if (diffs < 10) std::fprintf(stderr, "DIFF %s: got=%.17g (%016llx) want=%.17g (%016llx)\n",
                                   tag, got, (unsigned long long)canonBits64(got),
                                   want, (unsigned long long)canonBits64(want));
      ++diffs;
    }
  };

  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) return 1;
    Rng rng(0x13579bdf2468ace0ULL ^ (uint64_t)mi * 0x9e3779b97f4a7c15ULL);

    // 1. predictedTmScore across sizes, contiguous & permuted idx, mono / multimer / all-same asym
    for (size_t m : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(7), size_t(8), size_t(9),
                     size_t(17), size_t(19), size_t(23), size_t(31), size_t(63), size_t(64), size_t(65)}) {
      const size_t n = m + 3;
      std::vector<float> logits(n * n * 64);
      for (float& v : logits) v = rng.f32(-12.0f, 5.0f);
      std::vector<int> idxPerm(m), idxContig(m), asym(m), sameAsym(m, 42);
      for (size_t i = 0; i < m; ++i) {
        idxPerm[i] = (int)((i * 7 + 1) % n);
        idxContig[i] = (int)(i + 1);
        asym[i] = (int)(i % 3) - 1;
      }
      record(rfd4p::oracle::predictedTmScore(logits, n, idxContig, nullptr),
             refPredictedTmScore(logits, n, idxContig, nullptr), names[mi]);
      record(rfd4p::oracle::predictedTmScore(logits, n, idxPerm, nullptr),
             refPredictedTmScore(logits, n, idxPerm, nullptr), names[mi]);
      record(rfd4p::oracle::predictedTmScore(logits, n, idxContig, &asym),
             refPredictedTmScore(logits, n, idxContig, &asym), names[mi]);
      record(rfd4p::oracle::predictedTmScore(logits, n, idxPerm, &asym),
             refPredictedTmScore(logits, n, idxPerm, &asym), names[mi]);
      record(rfd4p::oracle::predictedTmScore(logits, n, idxPerm, &sameAsym),
             refPredictedTmScore(logits, n, idxPerm, &sameAsym), names[mi]);
    }

    // 2. Special values (NaN, +Inf, -Inf, all -Inf, extreme spread, -0.0/subnormals, large neg)
    const float specials[] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -0.0f, 0.0f, 1e-40f, -1e-40f, 3.0e38f, -3.0e38f, -95.0f,
    };
    for (int mode = 0; mode < 14; ++mode) {
      volatile size_t nVol = 6;
      const size_t n = nVol;
      std::vector<float> logits(n * n * 64);
      for (float& v : logits) v = rng.f32(-8.0f, 4.0f);
      std::vector<int> idx(n), asym(n);
      for (size_t i = 0; i < n; ++i) { idx[i] = (int)i; asym[i] = i < 3 ? 0 : 1; }
      const size_t targetCell = (mode < 7) ? (0 * n + 1) : (0 * n + 4);
      if (mode % 7 == 0) logits[targetCell * 64 + 17] = specials[0];
      else if (mode % 7 == 1) logits[targetCell * 64 + 3] = specials[1];
      else if (mode % 7 == 2) std::fill_n(&logits[targetCell * 64], 64, specials[2]);
      else if (mode % 7 == 3) logits[targetCell * 64 + 5] = specials[2];
      else if (mode % 7 == 4) { logits[targetCell * 64] = specials[7]; logits[targetCell * 64 + 1] = specials[8]; }
      else if (mode % 7 == 5) { for (int k = 0; k < 64; ++k) logits[targetCell * 64 + k] = specials[3 + (k % 4)]; }
      else { for (int k = 0; k < 64; ++k) logits[targetCell * 64 + k] = (k == 0) ? 0.0f : specials[9] - (float)k; }
      record(rfd4p::oracle::predictedTmScore(logits, n, idx, &asym),
             refPredictedTmScore(logits, n, idx, &asym), names[mi]);
      record(rfd4p::oracle::predictedTmScore(logits, n, idx, nullptr),
             refPredictedTmScore(logits, n, idx, nullptr), names[mi]);
    }

    // 3. Ties and single-element NaN
    {
      volatile size_t nOne = 1;
      const size_t n = nOne;
      std::vector<float> logits(n * 64, std::numeric_limits<float>::quiet_NaN());
      std::vector<int> idx(n, 0), asym(n, 7);
      record(rfd4p::oracle::predictedTmScore(logits, n, idx, &asym),
             refPredictedTmScore(logits, n, idx, &asym), names[mi]);
    }
    {
      volatile size_t nTie = 8;
      const size_t n = nTie;
      std::vector<float> logits(n * n * 64, -1.5f);
      std::vector<int> idx(n), asym(n);
      for (size_t i = 0; i < n; ++i) { idx[i] = (int)i; asym[i] = i < 4 ? 0 : 1; }
      record(rfd4p::oracle::predictedTmScore(logits, n, idx, &asym),
             refPredictedTmScore(logits, n, idx, &asym), names[mi]);
    }

    // 4. detail::readChainTm across monomer, 2-chain, 3-chain boundary, 4-chain, NaN/Inf, single-residue
    struct ChainCase { const char* name; std::vector<int> lengths; bool injectNan; bool allTie; };
    const std::vector<ChainCase> cases = {
        {"mono", {29}, false, false},
        {"ppi", {23, 11}, false, false},
        {"bounds", {63, 64, 65}, false, false},
        {"4chain", {7, 5, 11, 9}, false, false},
        {"nan_ppi", {9, 7}, true, false},
        {"first_nan", {1, 9}, true, false},
        {"all_nan", {1, 1}, true, false},
        {"one", {1}, false, false},
        {"tie", {8, 8}, false, true},
    };
    for (size_t ci = 0; ci < cases.size(); ++ci) {
      const auto& tc = cases[ci];
      size_t n = 0;
      std::vector<size_t> off;
      for (int l : tc.lengths) { off.push_back(n); n += (size_t)l; }
      std::vector<float> logits(n * n * 64);
      if (tc.allTie) {
        std::fill(logits.begin(), logits.end(), -2.25f);
      } else {
        for (float& v : logits) v = rng.f32(-10.0f, 4.0f);
        if (tc.injectNan && n >= 2) {
          logits[0 * 64 + 7] = std::numeric_limits<float>::quiet_NaN();
          logits[(n * n - 1) * 64 + 3] = std::numeric_limits<float>::infinity();
          if (n >= 3) {
            logits[(n + 1) * 64 + 5] = -std::numeric_limits<float>::infinity();
            std::fill_n(logits.data() + (2 * n) * 64, 64, -std::numeric_limits<float>::infinity());
          }
        }
      }
      const std::string p = (dir / ("rc_" + std::to_string(mi) + "_" + std::to_string(ci) + ".f32")).string();
      {
        FILE* f = std::fopen(p.c_str(), "wb");
        std::fwrite(logits.data(), sizeof(float), logits.size(), f);
        std::fclose(f);
      }
      rfd4p::oracle::Summary gotS, refS;
      rfd4p::oracle::detail::readChainTm(p, n, tc.lengths, off, gotS);
      refReadChainTm(p, n, tc.lengths, off, refS);
      const size_t nc = tc.lengths.size();
      for (size_t a = 0; a < nc; ++a) {
        record(gotS.chainPtm[a], refS.chainPtm[a], tc.name);
        for (size_t b = 0; b < nc; ++b) record(gotS.pairIptm[a][b], refS.pairIptm[a][b], tc.name);
      }
      std::remove(p.c_str());
    }
  }

  std::fesetround(FE_TONEAREST);
  return diffs;
}

void runBench(const fs::path& dir, bool singleArm) {
  auto msSince = [](auto t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
  auto benchCase = [&](const char* label, int reps, auto fnRef, auto fnOpt) {
    // Warmup
    volatile double sink = fnOpt();
    if (!singleArm) sink = sink + fnRef();
    (void)sink;
    if (singleArm) {
      std::vector<double> ts;
      for (int i = 0; i < 7; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        volatile double v = 0.0;
        for (int r = 0; r < reps; ++r) v = v + fnOpt();
        ts.push_back(msSince(t0) / reps);
      }
      std::sort(ts.begin(), ts.end());
      std::printf("ARM  %-32s med=%8.3f ms\n", label, ts[ts.size() / 2]);
      return;
    }
    // Warm ABBA (6 alternating blocks => 12 runs/arm)
    std::vector<double> ratios, aTimes, bTimes;
    for (int blk = 0; blk < 6; ++blk) {
      double a1, b1, b2, a2;
      { auto t0 = std::chrono::steady_clock::now(); volatile double v = 0; for (int r = 0; r < reps; ++r) v = v + fnRef(); a1 = msSince(t0) / reps; }
      { auto t0 = std::chrono::steady_clock::now(); volatile double v = 0; for (int r = 0; r < reps; ++r) v = v + fnOpt(); b1 = msSince(t0) / reps; }
      { auto t0 = std::chrono::steady_clock::now(); volatile double v = 0; for (int r = 0; r < reps; ++r) v = v + fnOpt(); b2 = msSince(t0) / reps; }
      { auto t0 = std::chrono::steady_clock::now(); volatile double v = 0; for (int r = 0; r < reps; ++r) v = v + fnRef(); a2 = msSince(t0) / reps; }
      aTimes.push_back(a1); aTimes.push_back(a2);
      bTimes.push_back(b1); bTimes.push_back(b2);
      ratios.push_back((a1 + a2) / std::max(b1 + b2, 1e-9));
    }
    std::sort(aTimes.begin(), aTimes.end());
    std::sort(bTimes.begin(), bTimes.end());
    std::sort(ratios.begin(), ratios.end());
    const double aMed = 0.5 * (aTimes[5] + aTimes[6]);
    const double bMed = 0.5 * (bTimes[5] + bTimes[6]);
    const double rMed = 0.5 * (ratios[2] + ratios[3]);
    std::printf("ABBA %-32s ref=%8.3f ms  opt=%8.3f ms  med=%5.2fx  min=%5.2fx\n",
                label, aMed, bMed, rMed, ratios[0]);
  };

  for (size_t N : {size_t(256), size_t(512), size_t(1024)}) {
    Rng rng(0x20261231ULL + N);
    std::vector<float> logits(N * N * 64);
    for (float& v : logits) v = rng.f32(-10.0f, 2.0f);
    std::vector<int> idx(N), asym(N);
    const size_t nA = (N * 3) / 4, nB = N - nA;
    for (size_t i = 0; i < N; ++i) { idx[i] = (int)i; asym[i] = i < nA ? 0 : 1; }
    const int reps = (N <= 256) ? 3 : 1;
    char lbl[64];
    std::snprintf(lbl, sizeof lbl, "predictedTmScore(N=%zu,mono)", N);
    benchCase(lbl, reps,
              [&] { return refPredictedTmScore(logits, N, idx, nullptr); },
              [&] { return rfd4p::oracle::predictedTmScore(logits, N, idx, nullptr); });
    std::snprintf(lbl, sizeof lbl, "predictedTmScore(N=%zu,ppi)", N);
    benchCase(lbl, reps,
              [&] { return refPredictedTmScore(logits, N, idx, &asym); },
              [&] { return rfd4p::oracle::predictedTmScore(logits, N, idx, &asym); });

    const std::string p = (dir / ("bench_rc_" + std::to_string(N) + ".f32")).string();
    {
      FILE* f = std::fopen(p.c_str(), "wb");
      std::fwrite(logits.data(), sizeof(float), logits.size(), f);
      std::fclose(f);
    }
    const std::vector<int> lengths = {(int)nA, (int)nB};
    const std::vector<size_t> off = {0, nA};
    std::snprintf(lbl, sizeof lbl, "readChainTm(N=%zu,ppi)", N);
    benchCase(lbl, reps,
              [&] { rfd4p::oracle::Summary s; refReadChainTm(p, N, lengths, off, s); return s.pairIptm[0][1]; },
              [&] { rfd4p::oracle::Summary s; rfd4p::oracle::detail::readChainTm(p, N, lengths, off, s); return s.pairIptm[0][1]; });
    std::remove(p.c_str());
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false, singleArm = false;
  std::string dumpPath;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    else if (std::strcmp(argv[i], "--bench-arm") == 0) { bench = true; singleArm = true; }
    else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) dumpPath = argv[++i];
  }
  const fs::path dir = fs::temp_directory_path() / ("lf_oracle_ptm_simd_" + std::to_string((unsigned long long)getpid()));
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);

  int diffs = 0;
  std::vector<uint64_t> dumpVals;
  diffs += testFiniteLogits64();
  diffs += testDirectKernelsAndFeInvalid();
  diffs += testAllRoundingModes(dir, dumpPath.empty() ? nullptr : &dumpVals);
  if (!dumpPath.empty()) {
    std::ofstream out(dumpPath, std::ios::binary);
    for (uint64_t v : dumpVals) {
      char buf[32];
      std::snprintf(buf, sizeof buf, "%016llx\n", (unsigned long long)v);
      out << buf;
    }
  }
  std::printf("oracle_ptm_simd_perf_parity_test: DIFFS=%d\n", diffs);
  if (diffs == 0 && bench) runBench(dir, singleArm);

  fs::remove_all(dir, ec);
  return diffs == 0 ? 0 : 1;
}
