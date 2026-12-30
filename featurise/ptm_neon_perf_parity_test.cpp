/* Bit-exact 0-ULP parity and paired ABBA benchmark for ARM64 NEON span
 * accumulators in featurise/ptm.h (accumSpan16Neon, accumSpan8Neon, accumSpan4Neon).
 *
 * Compile & run:
 *   c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -ffp-contract=off -Ifeaturise \
 *     featurise/ptm_neon_perf_parity_test.cpp -o /tmp/ptm_neon && /tmp/ptm_neon
 */
#include "ptm.h"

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
#include <vector>

namespace {

#if LF_PTM_ARM64_NEON && !defined(__CUDACC__)
void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

void requireBitExact(const double* a, const double* b, int n, const char* msg) {
  for (int i = 0; i < n; ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], sizeof ua);
    std::memcpy(&ub, &b[i], sizeof ub);
    if (ua != ub) {
      std::cerr << "FAIL (" << msg << ") at lane " << i << ": " << a[i] << " vs " << b[i] << "\n";
      std::exit(1);
    }
  }
}
#endif

}  // namespace

int main() {
#if LF_PTM_ARM64_NEON && !defined(__CUDACC__)
  std::mt19937 rng(20261230u);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  // 1. 0-ULP bit-exact parity across all 4 IEEE-754 rounding modes, tail lengths 0..67,
  //    subnormals, -0.0, +/-Inf, and NaN.
  const int roundModes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const int lengths[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 67};
  for (int rm : roundModes) {
    std::fesetround(rm);
    for (int len : lengths) {
      std::vector<float> buf((size_t)16 * (size_t)std::max(len, 1));
      for (float& x : buf) x = dist(rng);
      if (len >= 5) {
        buf[0] = -0.0f;
        buf[1] = std::numeric_limits<float>::denorm_min();
        buf[2] = 1e-30f;
        buf[3] = 1e20f;
        buf[4] = -1e20f;
      }
      if (len >= 9) {
        buf[(size_t)3 * (size_t)len + 5] = std::numeric_limits<float>::infinity();
        buf[(size_t)7 * (size_t)len + 6] = -std::numeric_limits<float>::infinity();
        buf[(size_t)11 * (size_t)len + 7] = std::numeric_limits<float>::quiet_NaN();
      }
      const float* p16[16];
      for (int r = 0; r < 16; ++r) p16[r] = buf.data() + (size_t)r * (size_t)len;

      double s16[16], n16[16];
      for (int r = 0; r < 16; ++r) s16[r] = n16[r] = (r == 0 ? -0.0 : (double)dist(rng));
      ptm::detail::accumSpan16Scalar(p16, len, s16);
      ptm::detail::accumSpan16Neon(p16, len, n16);
      requireBitExact(s16, n16, 16, "accumSpan16Neon");

      double s8[8], n8[8];
      for (int r = 0; r < 8; ++r) s8[r] = n8[r] = (double)dist(rng);
      ptm::detail::accumSpan8Scalar(p16, len, s8);
      ptm::detail::accumSpan8Neon(p16, len, n8);
      requireBitExact(s8, n8, 8, "accumSpan8Neon");

      double s4[4], n4[4];
      for (int r = 0; r < 4; ++r) s4[r] = n4[r] = (double)dist(rng);
      ptm::detail::accumSpan4Scalar(p16, len, s4);
      ptm::detail::accumSpan4Neon(p16, len, n4);
      requireBitExact(s4, n4, 4, "accumSpan4Neon");
    }
  }
  std::fesetround(FE_TONEAREST);
  std::printf("PTM NEON 0-ULP parity (16/8/4 rows x 16 lengths x 4 rounding modes + specials): 0 DIFFS\n");

  // 2. Paired ABBA benchmark on 4-chain NxN matrices (N = 512, 1024, 2048).
  for (int N : {512, 1024, 2048}) {
    std::vector<float> term((size_t)N * (size_t)N);
    for (float& x : term) x = dist(rng);
    std::vector<int> rowIdx((size_t)N);
    for (int i = 0; i < N; ++i) rowIdx[(size_t)i] = i;
    const int cLen = N / 4;
    const ptm::detail::ChainSpan spans[4] = {
        {0, 0, cLen}, {1, cLen, 2 * cLen}, {2, 2 * cLen, 3 * cLen}, {3, 3 * cLen, N}};

    std::vector<double> outRef((size_t)N * 4, 0.0), outOpt((size_t)N * 4, 0.0);
    const int iters = (N == 512) ? 60 : (N == 1024 ? 20 : 6);

    auto runScalar = [&]() {
      auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; ++it) {
        std::fill(outRef.begin(), outRef.end(), 0.0);
        for (int b = 0; b + 16 <= N; b += 16) {
          for (int s = 0; s < 4; ++s) {
            const float* ptrs[16];
            double acc[16];
            for (int k = 0; k < 16; ++k) {
              ptrs[k] = term.data() + (size_t)(b + k) * (size_t)N + spans[s].beg;
              acc[k] = outRef[(size_t)(b + k) * 4 + (size_t)spans[s].chain];
            }
            ptm::detail::accumSpan16Scalar(ptrs, spans[s].end - spans[s].beg, acc);
            for (int k = 0; k < 16; ++k) outRef[(size_t)(b + k) * 4 + (size_t)spans[s].chain] = acc[k];
          }
        }
      }
      auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)iters;
    };
    auto runNeon = [&]() {
      auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; ++it) {
        std::fill(outOpt.begin(), outOpt.end(), 0.0);
        for (int b = 0; b + 16 <= N; b += 16) {
          ptm::detail::accumBlock(term.data(), N, 4, rowIdx.data() + b, 16,
                                  spans, 4, outOpt.data() + (size_t)b * 4, 4, false);
        }
      }
      auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)iters;
    };
    (void)runScalar(); (void)runNeon();
    require(std::memcmp(outRef.data(), outOpt.data(), outRef.size() * sizeof(double)) == 0,
            "ABBA matrix output must be bit-exact memcmp==0");
    const double a1 = runScalar(), b1 = runNeon(), b2 = runNeon(), a2 = runScalar();
    std::printf("PTM 16-row accumBlock [N=%4d, 4 chains]: scalar=%.3f ms  neon=%.3f ms  speedup=%.2fx (memcmp=0)\n",
                N, 0.5 * (a1 + a2), 0.5 * (b1 + b2), (a1 + a2) / (b1 + b2));
  }
#endif

  std::printf("PASS ptm_neon_perf_parity_test\n");
  return 0;
}
