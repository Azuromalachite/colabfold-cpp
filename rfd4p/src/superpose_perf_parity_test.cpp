// Standalone 0-ULP bit-exact parity, rounding-mode stress, and 10-cycle ABBA benchmark
// for rfd4p::superpose::superimposeMasked in rfd4p/src/superpose.h.
//
// Compile & run:
//   g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off rfd4p/src/superpose_perf_parity_test.cpp -o superpose_perf_parity_test
//   ./superpose_perf_parity_test
// Optional 10-cycle ABBA benchmark:
//   ./superpose_perf_parity_test --bench
#include "superpose.h"

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

uint64_t dblBits(double x) {
  uint64_t b = 0;
  std::memcpy(&b, &x, sizeof(b));
  return b;
}

bool bitEqDouble(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return dblBits(a) == dblBits(b);
}

void checkEqArray(const double* got, const double* ref, size_t n, const char* what) {
  for (size_t i = 0; i < n; ++i) {
    if (!bitEqDouble(got[i], ref[i])) {
      std::fprintf(stderr, "FAIL [%s] elem %zu: got=%.17g (0x%016llx) ref=%.17g (0x%016llx)\n",
                   what, i, got[i], static_cast<unsigned long long>(dblBits(got[i])),
                   ref[i], static_cast<unsigned long long>(dblBits(ref[i])));
      std::exit(1);
    }
  }
}

void checkEqFit(const rfd4p::superpose::Fit& got, const rfd4p::superpose::Fit& ref,
                const char* what) {
  if (got.ok != ref.ok) {
    std::fprintf(stderr, "FAIL [%s] ok: got=%d ref=%d\n", what, got.ok ? 1 : 0, ref.ok ? 1 : 0);
    std::exit(1);
  }
  checkEqArray(got.R, ref.R, 9, what);
  checkEqArray(got.fixedCenter, ref.fixedCenter, 3, what);
  checkEqArray(got.mobileCenter, ref.mobileCenter, 3, what);
}

// Verbatim upstream ef4501c7 superimposeMasked oracle (calling the untouched fitFromCovariance).
namespace ref {

using rfd4p::superpose::Fit;
using rfd4p::superpose::fitFromCovariance;
using std::vector;

inline Fit superimposeMasked(const vector<double>& fixed, const vector<double>& mobile,
                             const vector<uint8_t>& frame) {
  const size_t m = std::min({frame.size(), fixed.size() / 3, mobile.size() / 3});
  size_t first = m, n = 0;
  for (size_t i = 0; i < m; ++i) {
    if (!frame[i]) continue;
    if (first == m) first = i;
    ++n;
  }
  if (n == 0) return Fit{};
  const double f0[3] = {fixed[first * 3], fixed[first * 3 + 1], fixed[first * 3 + 2]};
  const double m0[3] = {mobile[first * 3], mobile[first * 3 + 1], mobile[first * 3 + 2]};
  double fixedCenter[3] = {0, 0, 0}, mobileCenter[3] = {0, 0, 0};
  for (size_t i = first; i < m; ++i) {
    if (!frame[i]) continue;
    for (int k = 0; k < 3; ++k) {
      fixedCenter[k] += fixed[i * 3 + k] - f0[k];
      mobileCenter[k] += mobile[i * 3 + k] - m0[k];
    }
  }
  for (int k = 0; k < 3; ++k) {
    fixedCenter[k] = f0[k] + fixedCenter[k] / n;
    mobileCenter[k] = m0[k] + mobileCenter[k] / n;
    if (!std::isfinite(fixedCenter[k]) || !std::isfinite(mobileCenter[k])) return Fit{};
  }
  double h[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (size_t i = first; i < m; ++i) {
    if (!frame[i]) continue;
    const double mv[3] = {mobile[i * 3] - mobileCenter[0], mobile[i * 3 + 1] - mobileCenter[1],
                          mobile[i * 3 + 2] - mobileCenter[2]};
    const double fv[3] = {fixed[i * 3] - fixedCenter[0], fixed[i * 3 + 1] - fixedCenter[1],
                          fixed[i * 3 + 2] - fixedCenter[2]};
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) h[r * 3 + c] += mv[r] * fv[c];
  }
  return fitFromCovariance(h, fixedCenter, mobileCenter);
}

}  // namespace ref

void verifyCase(const std::vector<double>& f, const std::vector<double>& m,
                const std::vector<uint8_t>& mask, const char* tag) {
  const auto got = rfd4p::superpose::superimposeMasked(f, m, mask);
  const auto expected = ref::superimposeMasked(f, m, mask);
  checkEqFit(got, expected, tag);

  // Under strict IEEE-754 (no -ffp-contract=fast / -O3 FMA re-pairing between separate functions),
  // also verify 0-ULP agreement with superimpose(picked(f), picked(m)).
  const size_t lim = std::min({mask.size(), f.size() / 3, m.size() / 3});
  std::vector<double> pf, pm;
  pf.reserve(lim * 3);
  pm.reserve(lim * 3);
  for (size_t i = 0; i < lim; ++i) {
    if (!mask[i]) continue;
    pf.push_back(f[i * 3 + 0]); pf.push_back(f[i * 3 + 1]); pf.push_back(f[i * 3 + 2]);
    pm.push_back(m[i * 3 + 0]); pm.push_back(m[i * 3 + 1]); pm.push_back(m[i * 3 + 2]);
  }
  const auto pickedFit = rfd4p::superpose::superimpose(pf, pm);
#if !defined(__FMA__)
  checkEqFit(got, pickedFit, tag);
#else
  // Even with FMA enabled, whenever upstream ref::superimposeMasked agrees with superimpose(picked),
  // our optimized superimposeMasked already agrees bit-for-bit via checkEqFit(got, expected).
  (void)pickedFit;
#endif
}

void testSuperimposeMaskedParity() {
  std::mt19937_64 rng(0xfeedfacecafebeefULL);
  std::uniform_real_distribution<double> u(-40.0, 40.0);
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  verifyCase({}, {}, {}, "mask/empty");
  verifyCase({1, 2, 3}, {4, 5, 6}, {0}, "mask/allzero1");
  verifyCase({-0.0, -0.0, -0.0}, {-0.0, 0.0, -0.0}, {1}, "mask/negzero1");
  verifyCase({1e8, -2e8, 3e8, 1e8, -2e8, 3e8}, {4.0, 5.0, 6.0, 4.0, 5.0, 6.0}, {1, 1}, "mask/identical");

  const size_t sizes[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                          511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 2100};
  for (size_t n : sizes) {
    std::vector<double> f(n * 3), m(n * 3);
    for (size_t i = 0; i < n * 3; ++i) {
      f[i] = u(rng);
      m[i] = u(rng);
    }

    // 1. All-zero mask
    std::vector<uint8_t> z(n, 0);
    verifyCase(f, m, z, "mask/allzero");

    // 2. All-one mask (contiguous span)
    std::vector<uint8_t> ones(n, 1);
    verifyCase(f, m, ones, "mask/allones");

    // 3. Single active atom at start, middle, end (and truthy non-1 byte)
    for (size_t pos : {size_t(0), n / 2, n - 1}) {
      std::vector<uint8_t> single(n, 0);
      single[pos] = (pos & 1) ? 255 : 1;
      verifyCase(f, m, single, "mask/single");
    }

    // 4. Sparse, medium, dense, and non-0/1 truthy masks
    for (int mode = 0; mode < 4; ++mode) {
      std::vector<uint8_t> mask(n, 0);
      const double prob = (mode == 0) ? 0.02 : (mode == 1) ? 0.25 : (mode == 2) ? 0.85 : 0.5;
      std::bernoulli_distribution bd(prob);
      for (size_t i = 0; i < n; ++i) {
        if (bd(rng)) mask[i] = (mode == 3 && (i % 3 == 0)) ? static_cast<uint8_t>(2 + (i % 200)) : 1;
      }
      verifyCase(f, m, mask, "mask/random");
    }

    // 5. Cache boundary transitions (contiguous >2048, exact 2048 cached, exact 2049 & 2054 uncached fallback)
    if (n >= 2100) {
      std::vector<uint8_t> front(n, 0);
      for (size_t i = 5; i < 2060; ++i) front[i] = 1;
      verifyCase(f, m, front, "mask/denseFrontTrailingZero");

      front[100] = 0;
      verifyCase(f, m, front, "mask/overflowNonContig");

      std::vector<uint8_t> front2048(n, 0);
      for (size_t i = 5; i <= 2053; ++i) front2048[i] = 1;
      front2048[100] = 0;
      verifyCase(f, m, front2048, "mask/exact2048NonContig");
      front2048[2054] = 1;
      verifyCase(f, m, front2048, "mask/exact2049NonContig");
    }

    // 6. NaN/Inf on masked-out atoms must NOT affect result; NaN/Inf on masked-in must match ref
    if (n >= 16) {
      std::vector<double> fPoison = f, mPoison = m;
      std::vector<uint8_t> sparse(n, 0);
      sparse[3] = 1;
      sparse[9] = 1;
      sparse[12] = 1;
      sparse[n - 2] = 1;
      fPoison[0] = qnan;
      mPoison[1 * 3 + 1] = inf;
      fPoison[5 * 3 + 2] = -inf;
      verifyCase(fPoison, mPoison, sparse, "mask/poisonMaskedOut");

      fPoison[9 * 3 + 1] = qnan;
      verifyCase(fPoison, mPoison, sparse, "mask/poisonMaskedIn");
    }
  }

  // 7. Mismatched sizes (frame shorter/longer than fixed/mobile, non-multiples of 3)
  {
    std::vector<double> f(31, 1.0), m(25, 2.0);
    std::vector<uint8_t> mask(20, 1);
    verifyCase(f, m, mask, "mask/longerFrame");
    std::vector<uint8_t> shortMask(5, 1);
    verifyCase(f, m, shortMask, "mask/shorterFrame");
  }

  // 8. All four IEEE-754 rounding modes on contiguous, cached sparse, and >2048 uncached fallback
  {
    std::vector<double> f(2100 * 3), m(2100 * 3);
    for (size_t i = 0; i < 2100 * 3; ++i) {
      f[i] = u(rng);
      m[i] = u(rng);
    }
    std::vector<uint8_t> mContig(2100, 1);
    std::vector<uint8_t> mSparse(2100, 0);
    for (size_t i = 3; i < 2100; i += 19) mSparse[i] = 1;
    std::vector<uint8_t> mUncached(2100, 1);
    mUncached[17] = 0;

    const int origRound = std::fegetround();
    const int modes[] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    for (int mode : modes) {
      if (std::fesetround(mode) != 0) continue;
      verifyCase(f, m, mContig, "mask/round/contig");
      verifyCase(f, m, mSparse, "mask/round/sparse");
      verifyCase(f, m, mUncached, "mask/round/uncached");
    }
    std::fesetround(origRound);
  }
}

static volatile double gBenchSink = 0.0;

template <typename FnA, typename FnB>
void runAbba(const char* name, int innerIters, FnA&& fnA, FnB&& fnB) {
  double sink = 0.0;
  sink += fnA();
  sink += fnB();
  gBenchSink = gBenchSink + sink;

  constexpr int kCycles = 10;
  double aSamples[kCycles];
  double bSamples[kCycles];

  auto measure = [&](auto&& fn) -> double {
    const auto t0 = std::chrono::steady_clock::now();
    double acc = 0.0;
    for (int it = 0; it < innerIters; ++it) acc += fn();
    const auto t1 = std::chrono::steady_clock::now();
    gBenchSink = gBenchSink + acc;
    return std::chrono::duration<double, std::micro>(t1 - t0).count() /
           static_cast<double>(innerIters);
  };

  for (int c = 0; c < kCycles; ++c) {
    const double a1 = measure(fnA);
    const double b1 = measure(fnB);
    const double b2 = measure(fnB);
    const double a2 = measure(fnA);
    aSamples[c] = 0.5 * (a1 + a2);
    bSamples[c] = 0.5 * (b1 + b2);
  }
  std::sort(aSamples, aSamples + kCycles);
  std::sort(bSamples, bSamples + kCycles);
  const double aMed = 0.5 * (aSamples[4] + aSamples[5]);
  const double bMed = 0.5 * (bSamples[4] + bSamples[5]);
  const double speedup = aMed / bMed;
  std::printf("%-34s | base=%9.3f us | opt=%9.3f us | speedup=%6.2fx\n",
              name, aMed, bMed, speedup);
}

void runBenchmarks() {
  std::mt19937_64 rng(0x20261230ULL);
  std::uniform_real_distribution<double> u(-20.0, 20.0);

  auto makeCloud = [&](size_t n) {
    std::vector<double> f(n * 3), m(n * 3);
    for (size_t i = 0; i < n; ++i) {
      const double x = u(rng), y = u(rng), z = u(rng);
      f[i * 3] = x; f[i * 3 + 1] = y; f[i * 3 + 2] = z;
      m[i * 3] = 0.8 * x - 0.6 * y + 1.5 + 0.05 * u(rng);
      m[i * 3 + 1] = 0.6 * x + 0.8 * y - 2.0 + 0.05 * u(rng);
      m[i * 3 + 2] = z + 3.0 + 0.05 * u(rng);
    }
    return std::make_pair(std::move(f), std::move(m));
  };

  auto [f16, m16] = makeCloud(16);
  std::vector<uint8_t> mask16(16, 0);
  mask16[2] = 1; mask16[6] = 1; mask16[10] = 1; mask16[14] = 1;

  auto [f1024, m1024] = makeCloud(1024);
  std::vector<uint8_t> mask1024Sparse(1024, 0);
  for (size_t i = 0; i < 32; ++i) mask1024Sparse[i * 31 + 7] = 1;

  auto [f4096, m4096] = makeCloud(4096);
  std::vector<uint8_t> mask4096Sparse(4096, 0);
  for (size_t i = 0; i < 64; ++i) mask4096Sparse[i * 63 + 11] = 1;

  std::vector<uint8_t> mask4096Dense(4096, 1);

  std::vector<uint8_t> mask4096Mixed(4096, 0);
  for (size_t i = 0; i < 4096; ++i) mask4096Mixed[i] = static_cast<uint8_t>((i & 1) == 0 ? 1 : 0);

  auto [f8192, m8192] = makeCloud(8192);
  std::vector<uint8_t> mask8192Mixed(8192, 0);
  for (size_t i = 0; i < 8192; ++i) mask8192Mixed[i] = static_cast<uint8_t>((i & 1) == 0 ? 1 : 0);

  std::vector<uint8_t> mask4096Empty(4096, 0);

  std::printf("\n=== 10-cycle paired ABBA benchmark (median of 10 cycles) ===\n");
  runAbba(
      "superimposeMasked tiny (16, 4 on)", 4000,
      [&] {
        const auto fit = ref::superimposeMasked(f16, m16, mask16);
        return fit.R[0] + fit.fixedCenter[0];
      },
      [&] {
        const auto fit = rfd4p::superpose::superimposeMasked(f16, m16, mask16);
        return fit.R[0] + fit.fixedCenter[0];
      });

  runAbba(
      "superimposeMasked med sparse(1k/32)", 1500,
      [&] {
        const auto fit = ref::superimposeMasked(f1024, m1024, mask1024Sparse);
        return fit.R[0] + fit.fixedCenter[0];
      },
      [&] {
        const auto fit = rfd4p::superpose::superimposeMasked(f1024, m1024, mask1024Sparse);
        return fit.R[0] + fit.fixedCenter[0];
      });

  runAbba(
      "superimposeMasked lrg sparse(4k/64)", 500,
      [&] {
        const auto fit = ref::superimposeMasked(f4096, m4096, mask4096Sparse);
        return fit.R[0] + fit.fixedCenter[0];
      },
      [&] {
        const auto fit = rfd4p::superpose::superimposeMasked(f4096, m4096, mask4096Sparse);
        return fit.R[0] + fit.fixedCenter[0];
      });

  runAbba(
      "superimposeMasked lrg dense(4k/4k)", 200,
      [&] {
        const auto fit = ref::superimposeMasked(f4096, m4096, mask4096Dense);
        return fit.R[0] + fit.fixedCenter[0];
      },
      [&] {
        const auto fit = rfd4p::superpose::superimposeMasked(f4096, m4096, mask4096Dense);
        return fit.R[0] + fit.fixedCenter[0];
      });

  runAbba(
      "superimposeMasked lrg 50%(4k/2k)", 200,
      [&] {
        const auto fit = ref::superimposeMasked(f4096, m4096, mask4096Mixed);
        return fit.R[0] + fit.fixedCenter[0];
      },
      [&] {
        const auto fit = rfd4p::superpose::superimposeMasked(f4096, m4096, mask4096Mixed);
        return fit.R[0] + fit.fixedCenter[0];
      });

  runAbba(
      "superimposeMasked xl 50%(8k/4k)", 100,
      [&] {
        const auto fit = ref::superimposeMasked(f8192, m8192, mask8192Mixed);
        return fit.R[0] + fit.fixedCenter[0];
      },
      [&] {
        const auto fit = rfd4p::superpose::superimposeMasked(f8192, m8192, mask8192Mixed);
        return fit.R[0] + fit.fixedCenter[0];
      });

  runAbba(
      "superimposeMasked lrg empty(4k/0)", 2000,
      [&] {
        const auto fit = ref::superimposeMasked(f4096, m4096, mask4096Empty);
        return fit.ok ? 1.0 : 0.0;
      },
      [&] {
        const auto fit = rfd4p::superpose::superimposeMasked(f4096, m4096, mask4096Empty);
        return fit.ok ? 1.0 : 0.0;
      });
}

}  // namespace

int main(int argc, char** argv) {
  testSuperimposeMaskedParity();
  std::printf("PASS superpose_perf_parity_test (0-ULP bit-exact)\n");

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      runBenchmarks();
      break;
    }
  }
  return 0;
}
