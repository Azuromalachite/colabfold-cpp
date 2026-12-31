#include "ptm.h"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
__attribute__((optimize("fp-contract=off")))
#endif
std::vector<float> refInterfaceTerm(const float* logits, int n, int bins, const ptm::Layout& L, const std::vector<float>& tab) {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  const int nc = L.nc();
  std::vector<float> out((size_t)n * n, 0.f);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const int a = L.of[i], b = L.of[j];
      if (a < 0 || b < 0) continue;
      const float* l = logits + ((size_t)i * n + j) * bins;
      const float* t = tab.data() + ((size_t)a * nc + b) * bins;
      float mx = -INFINITY;
      for (int k = 0; k < bins; ++k) mx = std::max(mx, l[k]);
      float total = 0.f, w = 0.f;
      for (int k = 0; k < bins; ++k) { const float e = std::exp(l[k] - mx); total += e; w += e * t[k]; }
      out[(size_t)i * n + j] = w / total;
    }
  return out;
}

bool fpBitEq(float a, float b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return std::memcmp(&a, &b, sizeof(float)) == 0;
}

int testExhaustiveExpf() {
#if LF_PTM_ZIV_EXPF && LF_PTM_X86_AVX2 && !defined(__CUDACC__)
  // Exhaustively test EVERY single float32 bit pattern in [-110.0f, +0.0f] (negative floats down to -110)
  // plus [-1e30, -110], +0.0f, -0.0f, +-inf, NaN, subnormals!
  std::fesetround(FE_TONEAREST);
  uint32_t uNegZero = 0x80000000u;
  float fLim = -110.0f;
  uint32_t uLim = 0;
  std::memcpy(&uLim, &fLim, 4);
  const size_t total = (size_t)(uLim - uNegZero) + 1;
  constexpr size_t CHUNK = 4096;
  std::vector<float> in(CHUNK), out512(CHUNK), out2(CHUNK);
  size_t diffs512 = 0, diffs2 = 0;
  const int lvl = ptm::detail::expSimdLevel();
  for (uint32_t u = uNegZero; u <= uLim; ) {
    size_t cnt = 0;
    while (cnt < CHUNK && u <= uLim) {
      float v;
      std::memcpy(&v, &u, 4);
      in[cnt++] = v;
      ++u;
    }
#if LF_SIMD_X86_AVX512_CAPABLE
    if (lvl >= 2) ptm::detail::expSubAvx512Ziv(in.data(), (int)cnt, 0.0f, out512.data());
#endif
    if (lvl >= 1) ptm::detail::expSubAvx2Ziv(in.data(), (int)cnt, 0.0f, out2.data());
    for (size_t i = 0; i < cnt; ++i) {
      const float want = std::exp(in[i]);
      if (lvl >= 2 && !fpBitEq(out512[i], want)) {
        if (diffs512 < 5) std::fprintf(stderr, "AVX512 EXPF DIFF x=%.9g got=%.9g want=%.9g\n", in[i], out512[i], want);
        ++diffs512;
      }
      if (lvl >= 1 && !fpBitEq(out2[i], want)) {
        if (diffs2 < 5) std::fprintf(stderr, "AVX2 EXPF DIFF x=%.9g got=%.9g want=%.9g\n", in[i], out2[i], want);
        ++diffs2;
      }
    }
  }
  // Special values: +0, -0, +-inf, NaNs, subnormals, positive inputs, huge negatives
  const float sp[16] = {
    0.0f, -0.0f, -std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::denorm_min(),
    -1e-30f, -87.336548f, -88.722839f, -103.97208f, -104.5f, -105.0f, -1e30f, -INFINITY,
    INFINITY, std::nanf("1"), -std::nanf("2"), 1.5f
  };
  float o5[16], o2[16];
#if LF_SIMD_X86_AVX512_CAPABLE
  if (lvl >= 2) ptm::detail::expSubAvx512Ziv(sp, 16, 0.0f, o5);
#endif
  if (lvl >= 1) ptm::detail::expSubAvx2Ziv(sp, 16, 0.0f, o2);
  for (int i = 0; i < 16; ++i) {
    const float want = std::exp(sp[i]);
    if (lvl >= 2 && !fpBitEq(o5[i], want)) ++diffs512;
    if (lvl >= 1 && !fpBitEq(o2[i], want)) ++diffs2;
  }
  std::printf("EXHAUSTIVE_EXPF tested=%zu simdLvl=%d diffs512=%zu diffs2=%zu\n", total + 16, lvl, diffs512, diffs2);
  return (diffs512 == 0 && diffs2 == 0) ? 0 : 1;
#else
  std::printf("EXHAUSTIVE_EXPF skipped (no ZIV SIMD)\n");
  return 0;
#endif
}

// A rejected lane must not raise FE_INVALID in the vector fast path
// before its value is replaced with the result of scalar exp.
int testMixedLanes() {
#if LF_PTM_ZIV_EXPF && LF_PTM_X86_AVX2 && !defined(__CUDACC__)
  const float in[8] = {0.f, -INFINITY, -1.e30f, -1.f, -1.e20f, -2.f, -95.f, -3.f};
  auto check = [&](auto fn) {
    float out[8] = {};
    std::feclearexcept(FE_ALL_EXCEPT);
    fn(in, 8, 0.f, out);
    if (std::fetestexcept(FE_INVALID)) return false;
    for (int k = 0; k < 8; ++k) if (!fpBitEq(out[k], std::exp(in[k]))) return false;
    return true;
  };
  const int lvl = ptm::detail::expSimdLevel();
  if (lvl >= 1 && !check(ptm::detail::expSubAvx2Ziv)) return 1;
#if LF_SIMD_X86_AVX512_CAPABLE
  if (lvl >= 2 && !check(ptm::detail::expSubAvx512Ziv)) return 1;
#endif
#endif
  return 0;
}

int test4RoundingModes() {
  const int modes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
  const char* names[4] = {"NEAREST", "TOWARDZERO", "UPWARD", "DOWNWARD"};
  std::mt19937 rng(0x512BEEFu);
  size_t diffs = 0, cases = 0;
  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) return 1;
    for (int bins : {1, 3, 4, 7, 8, 15, 16, 31, 63, 64, 65, 128, 131}) {
      const int n = 19;
      std::vector<int> ch(n);
      // Width 11 exercises both vertical loops plus a tail. Keep column
      // zero live so the injected extreme lanes below actually reach SIMD.
      for (int i = 0; i < n; ++i) ch[i] = i < 11 ? 0 : (i == 11 ? -1 : 1);
      const ptm::Layout L = ptm::layout(ch.data(), nullptr, n);
      std::vector<float> centres(bins);
      for (int k = 0; k < bins; ++k) centres[k] = 0.25f + 0.5f * k;
      const auto tab = ptm::tables(L, centres.data(), bins, mi & 1);
      std::vector<float> logits((size_t)n * n * bins);
      for (float& x : logits) x = ((int)(rng() % 401) - 200) * 0.1f;
      // Inject edge cases: -0.0f, +0.0f, NaN, -inf, +inf, huge negative (-1e9f)
      logits[0] = -0.0f;
      if (bins >= 2) logits[1] = 0.0f;
      if (bins >= 4) {
        logits[(size_t)n * bins + 0] = -1e9f;
        logits[(size_t)n * bins + 1] = -95.0f;
        logits[(size_t)n * bins + 2] = -87.336548f;
        logits[(size_t)n * bins + 3] = 0.0f;
      }
      logits[(size_t)(2 * n + 2) * bins] = std::nanf("1");
      logits[(size_t)(3 * n + 3) * bins] = INFINITY;
      logits[(size_t)(4 * n + 4) * bins] = -INFINITY;
      const auto got = ptm::interfaceTerm(logits.data(), n, bins, L, tab);
      const auto want = refInterfaceTerm(logits.data(), n, bins, L, tab);
      for (size_t i = 0; i < got.size(); ++i) {
        if (!fpBitEq(got[i], want[i])) {
          if (diffs < 5) std::fprintf(stderr, "4RM DIFF mode=%s bins=%d idx=%zu got=%.9g want=%.9g\n", names[mi], bins, i, got[i], want[i]);
          ++diffs;
        }
      }
#if LF_PTM_ZIV_EXPF && LF_PTM_X86_AVX2 && !defined(__CUDACC__)
      // Exercise the narrower path even on an AVX-512 host.
      if (mi == 0 && bins >= 4 && ptm::detail::expSimdLevel() == 2) {
        float row[11] = {};
        ptm::detail::interfaceSpanAvx2(logits.data(), n, bins, tab.data(), 0, 11, row);
        for (int j = 0; j < 11; ++j) if (!fpBitEq(row[j], want[n + j])) ++diffs;
      }
#endif
      ++cases;
    }
  }
  std::fesetround(FE_TONEAREST);
  std::printf("PTM_IFACE_4RM cases=%zu DIFFS=%zu\n", cases, diffs);
  return diffs == 0 ? 0 : 1;
}

void runBench() {
  std::mt19937 rng(20261231u);
  struct Shape { const char* name; int n; int nc; int bins; int reps; };
  const Shape shapes[] = {
    {"N=400_1ch_B64",  400, 1, 64, 5},
    {"N=400_4ch_B64",  400, 4, 64, 5},
    {"N=1000_4ch_B64", 1000, 4, 64, 2},
  };
  for (const auto& s : shapes) {
    std::vector<int> ch(s.n);
    for (int i = 0; i < s.n; ++i) ch[i] = i * s.nc / s.n;
    const ptm::Layout L = ptm::layout(ch.data(), nullptr, s.n);
    std::vector<float> centres(s.bins);
    for (int k = 0; k < s.bins; ++k) centres[k] = 0.25f + 0.5f * k;
    const auto tab = ptm::tables(L, centres.data(), s.bins);
    std::vector<float> logits((size_t)s.n * s.n * s.bins);
    for (float& x : logits) x = ((int)(rng() % 2001) - 1000) * 0.01f;

    const auto expOut = refInterfaceTerm(logits.data(), s.n, s.bins, L, tab);
    const auto gotOut = ptm::interfaceTerm(logits.data(), s.n, s.bins, L, tab);
    size_t diffs = 0;
    for (size_t i = 0; i < gotOut.size(); ++i) if (!fpBitEq(gotOut[i], expOut[i])) ++diffs;
    if (diffs != 0) { std::fprintf(stderr, "BENCH PARITY FAIL on %s diffs=%zu\n", s.name, diffs); std::exit(1); }

    auto timeFn = [&](auto fn) {
      const auto t0 = std::chrono::steady_clock::now();
      volatile float sink = 0.f;
      for (int r = 0; r < s.reps; ++r) { auto v = fn(); sink = sink + v[0] + v.back(); }
      const auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / s.reps;
    };
    // Warmup
    timeFn([&] { return refInterfaceTerm(logits.data(), s.n, s.bins, L, tab); });
    timeFn([&] { return ptm::interfaceTerm(logits.data(), s.n, s.bins, L, tab); });
    std::vector<double> ratios;
    double aSum = 0.0, bSum = 0.0;
    for (int blk = 0; blk < 5; ++blk) {
      const double a1 = timeFn([&] { return refInterfaceTerm(logits.data(), s.n, s.bins, L, tab); });
      const double b1 = timeFn([&] { return ptm::interfaceTerm(logits.data(), s.n, s.bins, L, tab); });
      const double b2 = timeFn([&] { return ptm::interfaceTerm(logits.data(), s.n, s.bins, L, tab); });
      const double a2 = timeFn([&] { return refInterfaceTerm(logits.data(), s.n, s.bins, L, tab); });
      ratios.push_back((a1 + a2) / (b1 + b2));
      aSum += 0.5 * (a1 + a2); bSum += 0.5 * (b1 + b2);
    }
    std::sort(ratios.begin(), ratios.end());
    std::printf("%-16s | %7.3f -> %7.3f ms (med %5.2fx, min %5.2fx)\n",
                s.name, aSum / 5.0, bSum / 5.0, ratios[2], ratios[0]);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (testMixedLanes() != 0) { std::fprintf(stderr, "MIXED LANES FAIL\n"); return 1; }
  if (test4RoundingModes() != 0) return 1;
  if (argc > 1 && std::strcmp(argv[1], "--exhaustive") == 0) return testExhaustiveExpf();
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) { runBench(); return 0; }
  return 0;
}
