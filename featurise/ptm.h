// The pTM family as AlphaFold 3 defines it - ONE definition for every native port (af3, ef2, metal/af3,
// metal/ef2, ...), so a chain's pTM means the same thing whichever model and backend wrote it. Host C++ over plain
// arrays: nothing here knows a model, a bundle or a device. shared/heads/tm-score.js is the page's twin.
//
// Reported by Yeqing Lin (2026-11-07): the chain-level scores were reduced from the GLOBAL TM term, d0 from every token,
// so a short binder in a large complex read ~0.10 high. AF3 (af3-any-model: confidence_head.py, confidences.py,
// model.py) takes
//   * pTM / ipTM off the global term (d0 from every token), anchored on the tokens WITH FRAMES (pae_single_mask);
//   * chain_pair_iptm off the INTERFACE term (tmscore_adjusted_pae with num_interface_tokens: d0 from the chain's own
//     tokens on the diagonal, the two chains' summed off it), the same anchors; chain_ptm its diagonal;
//   * chain_iptm as iptm_xchain: the mean of a chain's row of chain_pair_iptm off the diagonal.
// A port whose model's vendor defines pTM / ipTM otherwise (ESMFold2: every token an anchor) keeps the vendor's two
// global numbers; the chain-level fields - AF3's names - are AF3's everywhere.
#pragma once
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_PTM_X86_AVX2
#define LF_PTM_X86_AVX2 0
#elif !defined(LF_PTM_X86_AVX2)
#define LF_PTM_X86_AVX2 1
#endif
#if LF_PTM_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif
#if !defined(LF_PTM_ARM64_NEON)
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__) && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define LF_PTM_ARM64_NEON 1
#else
#define LF_PTM_ARM64_NEON 0
#endif
#endif
#if LF_PTM_ARM64_NEON && !defined(__CUDACC__)
#include <arm_neon.h>
#endif

namespace ptm {

namespace detail {

struct ChainSpan { int chain, beg, end; };

inline std::vector<ChainSpan> chainSpans(const int* of, int n, int nc, const int* requiredCount = nullptr) {
  std::vector<ChainSpan> spans;
  if (n <= 0 || nc <= 0) return spans;
  spans.reserve((size_t)std::min(nc, n) + 4);
  for (int j = 0; j < n;) {
    const int c = of[j];
    if (c < 0 || c >= nc || (requiredCount && !requiredCount[c])) { ++j; continue; }
    int end = j + 1;
    while (end < n && of[end] == c) ++end;
    spans.push_back({c, j, end});
    j = end;
  }
  return spans;
}

#if LF_PTM_X86_AVX2 && !defined(__CUDACC__)
inline bool hasAvx2() noexcept { return lf::detail::hasAvx2(); }

// Accumulate 8 rows over one contiguous span [0, len) in exact left-to-right IEEE-754 double order per row.
__attribute__((target("avx2")))
inline void accumSpan8Avx2(const float* const p[8], int len, double acc[8]) noexcept {
  __m256d a0 = _mm256_loadu_pd(acc);
  __m256d a1 = _mm256_loadu_pd(acc + 4);
  const float *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3];
  const float *p4 = p[4], *p5 = p[5], *p6 = p[6], *p7 = p[7];
  int j = 0;
  for (; j + 4 <= len; j += 4) {
    const __m128 r0 = _mm_loadu_ps(p0 + j), r1 = _mm_loadu_ps(p1 + j);
    const __m128 r2 = _mm_loadu_ps(p2 + j), r3 = _mm_loadu_ps(p3 + j);
    const __m128 t0 = _mm_unpacklo_ps(r0, r1), t1 = _mm_unpackhi_ps(r0, r1);
    const __m128 t2 = _mm_unpacklo_ps(r2, r3), t3 = _mm_unpackhi_ps(r2, r3);
    const __m128 c0 = _mm_movelh_ps(t0, t2), c1 = _mm_movehl_ps(t2, t0);
    const __m128 c2 = _mm_movelh_ps(t1, t3), c3 = _mm_movehl_ps(t3, t1);

    const __m128 q0 = _mm_loadu_ps(p4 + j), q1 = _mm_loadu_ps(p5 + j);
    const __m128 q2 = _mm_loadu_ps(p6 + j), q3 = _mm_loadu_ps(p7 + j);
    const __m128 u0 = _mm_unpacklo_ps(q0, q1), u1 = _mm_unpackhi_ps(q0, q1);
    const __m128 u2 = _mm_unpacklo_ps(q2, q3), u3 = _mm_unpackhi_ps(q2, q3);
    const __m128 d0 = _mm_movelh_ps(u0, u2), d1 = _mm_movehl_ps(u2, u0);
    const __m128 d2 = _mm_movelh_ps(u1, u3), d3 = _mm_movehl_ps(u3, u1);

    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(c0));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(d0));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(c1));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(d1));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(c2));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(d2));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(c3));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(d3));
  }
  _mm256_storeu_pd(acc, a0);
  _mm256_storeu_pd(acc + 4, a1);
  for (; j < len; ++j) {
    acc[0] += (double)p0[j]; acc[1] += (double)p1[j]; acc[2] += (double)p2[j]; acc[3] += (double)p3[j];
    acc[4] += (double)p4[j]; acc[5] += (double)p5[j]; acc[6] += (double)p6[j]; acc[7] += (double)p7[j];
  }
}

__attribute__((target("avx2")))
inline void accumSpan4Avx2(const float* const p[4], int len, double acc[4]) noexcept {
  __m256d a0 = _mm256_loadu_pd(acc);
  const float *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3];
  int j = 0;
  for (; j + 4 <= len; j += 4) {
    const __m128 r0 = _mm_loadu_ps(p0 + j), r1 = _mm_loadu_ps(p1 + j);
    const __m128 r2 = _mm_loadu_ps(p2 + j), r3 = _mm_loadu_ps(p3 + j);
    const __m128 t0 = _mm_unpacklo_ps(r0, r1), t1 = _mm_unpackhi_ps(r0, r1);
    const __m128 t2 = _mm_unpacklo_ps(r2, r3), t3 = _mm_unpackhi_ps(r2, r3);
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movelh_ps(t0, t2)));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movehl_ps(t2, t0)));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movelh_ps(t1, t3)));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movehl_ps(t3, t1)));
  }
  _mm256_storeu_pd(acc, a0);
  for (; j < len; ++j) {
    acc[0] += (double)p0[j]; acc[1] += (double)p1[j]; acc[2] += (double)p2[j]; acc[3] += (double)p3[j];
  }
}
#endif

#if LF_PTM_ARM64_NEON && !defined(__CUDACC__)
// Accumulate 2 rows over [0, len) in exact left-to-right IEEE-754 double order per row via float64x2_t.
inline void accumSpanPairNeonStep(const float* p0, const float* p1, int j, float64x2_t& a) noexcept {
  const float32x4_t r0 = vld1q_f32(p0 + j);
  const float32x4_t r1 = vld1q_f32(p1 + j);
  const float32x4_t z0 = vzip1q_f32(r0, r1);
  const float32x4_t z1 = vzip2q_f32(r0, r1);
  a = vaddq_f64(a, vcvt_f64_f32(vget_low_f32(z0)));
  a = vaddq_f64(a, vcvt_high_f64_f32(z0));
  a = vaddq_f64(a, vcvt_f64_f32(vget_low_f32(z1)));
  a = vaddq_f64(a, vcvt_high_f64_f32(z1));
}

inline void accumSpan16Neon(const float* const p[16], int len, double acc[16]) noexcept {
  float64x2_t a0 = vld1q_f64(acc + 0), a1 = vld1q_f64(acc + 2);
  float64x2_t a2 = vld1q_f64(acc + 4), a3 = vld1q_f64(acc + 6);
  float64x2_t a4 = vld1q_f64(acc + 8), a5 = vld1q_f64(acc + 10);
  float64x2_t a6 = vld1q_f64(acc + 12), a7 = vld1q_f64(acc + 14);
  const float *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3];
  const float *p4 = p[4], *p5 = p[5], *p6 = p[6], *p7 = p[7];
  const float *p8 = p[8], *p9 = p[9], *p10 = p[10], *p11 = p[11];
  const float *p12 = p[12], *p13 = p[13], *p14 = p[14], *p15 = p[15];
  int j = 0;
  for (; j + 4 <= len; j += 4) {
    accumSpanPairNeonStep(p0, p1, j, a0);
    accumSpanPairNeonStep(p2, p3, j, a1);
    accumSpanPairNeonStep(p4, p5, j, a2);
    accumSpanPairNeonStep(p6, p7, j, a3);
    accumSpanPairNeonStep(p8, p9, j, a4);
    accumSpanPairNeonStep(p10, p11, j, a5);
    accumSpanPairNeonStep(p12, p13, j, a6);
    accumSpanPairNeonStep(p14, p15, j, a7);
  }
  vst1q_f64(acc + 0, a0); vst1q_f64(acc + 2, a1);
  vst1q_f64(acc + 4, a2); vst1q_f64(acc + 6, a3);
  vst1q_f64(acc + 8, a4); vst1q_f64(acc + 10, a5);
  vst1q_f64(acc + 12, a6); vst1q_f64(acc + 14, a7);
  for (; j < len; ++j) {
    acc[0] += (double)p0[j]; acc[1] += (double)p1[j]; acc[2] += (double)p2[j]; acc[3] += (double)p3[j];
    acc[4] += (double)p4[j]; acc[5] += (double)p5[j]; acc[6] += (double)p6[j]; acc[7] += (double)p7[j];
    acc[8] += (double)p8[j]; acc[9] += (double)p9[j]; acc[10] += (double)p10[j]; acc[11] += (double)p11[j];
    acc[12] += (double)p12[j]; acc[13] += (double)p13[j]; acc[14] += (double)p14[j]; acc[15] += (double)p15[j];
  }
}

inline void accumSpan8Neon(const float* const p[8], int len, double acc[8]) noexcept {
  float64x2_t a0 = vld1q_f64(acc + 0), a1 = vld1q_f64(acc + 2);
  float64x2_t a2 = vld1q_f64(acc + 4), a3 = vld1q_f64(acc + 6);
  const float *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3];
  const float *p4 = p[4], *p5 = p[5], *p6 = p[6], *p7 = p[7];
  int j = 0;
  for (; j + 4 <= len; j += 4) {
    accumSpanPairNeonStep(p0, p1, j, a0);
    accumSpanPairNeonStep(p2, p3, j, a1);
    accumSpanPairNeonStep(p4, p5, j, a2);
    accumSpanPairNeonStep(p6, p7, j, a3);
  }
  vst1q_f64(acc + 0, a0); vst1q_f64(acc + 2, a1);
  vst1q_f64(acc + 4, a2); vst1q_f64(acc + 6, a3);
  for (; j < len; ++j) {
    acc[0] += (double)p0[j]; acc[1] += (double)p1[j]; acc[2] += (double)p2[j]; acc[3] += (double)p3[j];
    acc[4] += (double)p4[j]; acc[5] += (double)p5[j]; acc[6] += (double)p6[j]; acc[7] += (double)p7[j];
  }
}

inline void accumSpan4Neon(const float* const p[4], int len, double acc[4]) noexcept {
  float64x2_t a0 = vld1q_f64(acc + 0), a1 = vld1q_f64(acc + 2);
  const float *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3];
  int j = 0;
  for (; j + 4 <= len; j += 4) {
    accumSpanPairNeonStep(p0, p1, j, a0);
    accumSpanPairNeonStep(p2, p3, j, a1);
  }
  vst1q_f64(acc + 0, a0); vst1q_f64(acc + 2, a1);
  for (; j < len; ++j) {
    acc[0] += (double)p0[j]; acc[1] += (double)p1[j]; acc[2] += (double)p2[j]; acc[3] += (double)p3[j];
  }
}
#endif

// Portable scalar 8-row / 4-row vertical accumulators (breaks addsd dependency chain under nvcc/ARM64/scalar builds)
// while preserving strict left-to-right IEEE-754 addition order per row.
// On AArch64 (32 FP registers), a 16-row unrolled kernel keeps all 16 accumulators live without spilling.
#if defined(__aarch64__) || defined(_M_ARM64)
#define LF_PTM_SCALAR_MAX_BATCH 16
inline void accumSpan16Scalar(const float* const p[16], int len, double acc[16]) noexcept {
  double s0 = acc[0], s1 = acc[1], s2 = acc[2], s3 = acc[3];
  double s4 = acc[4], s5 = acc[5], s6 = acc[6], s7 = acc[7];
  double s8 = acc[8], s9 = acc[9], s10 = acc[10], s11 = acc[11];
  double s12 = acc[12], s13 = acc[13], s14 = acc[14], s15 = acc[15];
  const float *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3];
  const float *p4 = p[4], *p5 = p[5], *p6 = p[6], *p7 = p[7];
  const float *p8 = p[8], *p9 = p[9], *p10 = p[10], *p11 = p[11];
  const float *p12 = p[12], *p13 = p[13], *p14 = p[14], *p15 = p[15];
  int j = 0;
  for (; j + 4 <= len; j += 4) {
    for (int t = 0; t < 4; ++t) {
      const int jj = j + t;
      s0 += (double)p0[jj]; s1 += (double)p1[jj]; s2 += (double)p2[jj]; s3 += (double)p3[jj];
      s4 += (double)p4[jj]; s5 += (double)p5[jj]; s6 += (double)p6[jj]; s7 += (double)p7[jj];
      s8 += (double)p8[jj]; s9 += (double)p9[jj]; s10 += (double)p10[jj]; s11 += (double)p11[jj];
      s12 += (double)p12[jj]; s13 += (double)p13[jj]; s14 += (double)p14[jj]; s15 += (double)p15[jj];
    }
  }
  for (; j < len; ++j) {
    s0 += (double)p0[j]; s1 += (double)p1[j]; s2 += (double)p2[j]; s3 += (double)p3[j];
    s4 += (double)p4[j]; s5 += (double)p5[j]; s6 += (double)p6[j]; s7 += (double)p7[j];
    s8 += (double)p8[j]; s9 += (double)p9[j]; s10 += (double)p10[j]; s11 += (double)p11[j];
    s12 += (double)p12[j]; s13 += (double)p13[j]; s14 += (double)p14[j]; s15 += (double)p15[j];
  }
  acc[0] = s0; acc[1] = s1; acc[2] = s2; acc[3] = s3;
  acc[4] = s4; acc[5] = s5; acc[6] = s6; acc[7] = s7;
  acc[8] = s8; acc[9] = s9; acc[10] = s10; acc[11] = s11;
  acc[12] = s12; acc[13] = s13; acc[14] = s14; acc[15] = s15;
}
#else
#define LF_PTM_SCALAR_MAX_BATCH 8
#endif

inline void accumSpan8Scalar(const float* const p[8], int len, double acc[8]) noexcept {
  double s0 = acc[0], s1 = acc[1], s2 = acc[2], s3 = acc[3];
  double s4 = acc[4], s5 = acc[5], s6 = acc[6], s7 = acc[7];
  const float *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3];
  const float *p4 = p[4], *p5 = p[5], *p6 = p[6], *p7 = p[7];
  for (int j = 0; j < len; ++j) {
    s0 += (double)p0[j]; s1 += (double)p1[j]; s2 += (double)p2[j]; s3 += (double)p3[j];
    s4 += (double)p4[j]; s5 += (double)p5[j]; s6 += (double)p6[j]; s7 += (double)p7[j];
  }
  acc[0] = s0; acc[1] = s1; acc[2] = s2; acc[3] = s3;
  acc[4] = s4; acc[5] = s5; acc[6] = s6; acc[7] = s7;
}

inline void accumSpan4Scalar(const float* const p[4], int len, double acc[4]) noexcept {
  double s0 = acc[0], s1 = acc[1], s2 = acc[2], s3 = acc[3];
  const float *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3];
  for (int j = 0; j < len; ++j) {
    s0 += (double)p0[j]; s1 += (double)p1[j]; s2 += (double)p2[j]; s3 += (double)p3[j];
  }
  acc[0] = s0; acc[1] = s1; acc[2] = s2; acc[3] = s3;
}

inline void accumBlock(const float* term, int n, int nc, const int* rowIdx, int count,
                       const ChainSpan* spans, size_t nSpans, double* outRows, size_t outStride, bool useAvx2) noexcept {
  (void)useAvx2;
  (void)nc;
#if LF_PTM_SCALAR_MAX_BATCH == 16
  if (count == 16) {
    for (size_t s = 0; s < nSpans; ++s) {
      const int c = spans[s].chain, beg = spans[s].beg, len = spans[s].end - beg;
      const float* ptrs[16];
      double acc[16];
      for (int k = 0; k < 16; ++k) {
        ptrs[k] = term + (size_t)rowIdx[k] * n + beg;
        acc[k] = outRows[(size_t)k * outStride + c];
      }
#if LF_PTM_ARM64_NEON && !defined(__CUDACC__)
      if (len >= 4) accumSpan16Neon(ptrs, len, acc);
      else
#endif
        accumSpan16Scalar(ptrs, len, acc);
      for (int k = 0; k < 16; ++k) outRows[(size_t)k * outStride + c] = acc[k];
    }
    return;
  }
#endif
  if (count == 8) {
    for (size_t s = 0; s < nSpans; ++s) {
      const int c = spans[s].chain, beg = spans[s].beg, len = spans[s].end - beg;
      const float* ptrs[8] = {
        term + (size_t)rowIdx[0] * n + beg, term + (size_t)rowIdx[1] * n + beg,
        term + (size_t)rowIdx[2] * n + beg, term + (size_t)rowIdx[3] * n + beg,
        term + (size_t)rowIdx[4] * n + beg, term + (size_t)rowIdx[5] * n + beg,
        term + (size_t)rowIdx[6] * n + beg, term + (size_t)rowIdx[7] * n + beg,
      };
      double acc[8] = {
        outRows[0 * outStride + c], outRows[1 * outStride + c], outRows[2 * outStride + c], outRows[3 * outStride + c],
        outRows[4 * outStride + c], outRows[5 * outStride + c], outRows[6 * outStride + c], outRows[7 * outStride + c],
      };
#if LF_PTM_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2 && len >= 4) accumSpan8Avx2(ptrs, len, acc);
      else
#elif LF_PTM_ARM64_NEON && !defined(__CUDACC__)
      if (len >= 4) accumSpan8Neon(ptrs, len, acc);
      else
#endif
        accumSpan8Scalar(ptrs, len, acc);
      for (int k = 0; k < 8; ++k) outRows[(size_t)k * outStride + c] = acc[k];
    }
    return;
  }
  if (count == 4) {
    for (size_t s = 0; s < nSpans; ++s) {
      const int c = spans[s].chain, beg = spans[s].beg, len = spans[s].end - beg;
      const float* ptrs[4] = {
        term + (size_t)rowIdx[0] * n + beg, term + (size_t)rowIdx[1] * n + beg,
        term + (size_t)rowIdx[2] * n + beg, term + (size_t)rowIdx[3] * n + beg,
      };
      double acc[4] = {
        outRows[0 * outStride + c], outRows[1 * outStride + c], outRows[2 * outStride + c], outRows[3 * outStride + c],
      };
#if LF_PTM_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2 && len >= 4) accumSpan4Avx2(ptrs, len, acc);
      else
#elif LF_PTM_ARM64_NEON && !defined(__CUDACC__)
      if (len >= 4) accumSpan4Neon(ptrs, len, acc);
      else
#endif
        accumSpan4Scalar(ptrs, len, acc);
      for (int k = 0; k < 4; ++k) outRows[(size_t)k * outStride + c] = acc[k];
    }
    return;
  }
  for (int k = 0; k < count; ++k) {
    const float* row = term + (size_t)rowIdx[k] * n;
    double* dst = outRows + (size_t)k * outStride;
    for (size_t s = 0; s < nSpans; ++s) {
      const int c = spans[s].chain, beg = spans[s].beg, end = spans[s].end;
      double acc = dst[c];
      for (int j = beg; j < end; ++j) acc += (double)row[j];
      dst[c] = acc;
    }
  }
}


// Bit-exact single-precision expf fast path for interfaceTerm softmax (x <= 0):
// evaluates 2^(n/16) * poly6(r) in IEEE-754 double (~2e-15 rel error) and certifies
// the double->float rounding distance directly from the low 29 mantissa bits of y
// (rejecting lanes within +-0.0039 ULP of a float32 midpoint, >1.7x glibc >= 2.27 /
// Apple libm max 0.5023 ULP error), falling back to scalar std::exp(float) on
// near-midpoints, subnormals, NaN/Inf, or non-FE_TONEAREST rounding.
#if (defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 27))) || defined(__APPLE__)
#define LF_PTM_ZIV_EXPF 1
#else
#define LF_PTM_ZIV_EXPF 0
#endif

#if LF_PTM_ZIV_EXPF && LF_PTM_X86_AVX2 && !defined(__CUDACC__)
// Keep all the target helpers under the same contraction options as their
// callers, including the standalone exp checks. Explicit FMAs are intentional.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
inline bool isRoundNearest() noexcept {
#if defined(__SSE2__) && !defined(__CUDACC__)
  return (_mm_getcsr() & _MM_ROUND_MASK) == _MM_ROUND_NEAREST;
#else
  return std::fegetround() == FE_TONEAREST;
#endif
}

alignas(64) inline constexpr double kExp2Tab16[16] = {
  0x1.0000000000000p+0, 0x1.0b5586cf9890fp+0, 0x1.172b83c7d517bp+0, 0x1.2387a6e756238p+0,
  0x1.306fe0a31b715p+0, 0x1.3dea64c123422p+0, 0x1.4bfdad5362a27p+0, 0x1.5ab07dd485429p+0,
  0x1.6a09e667f3bcdp+0, 0x1.7a11473eb0187p+0, 0x1.8ace5422aa0dbp+0, 0x1.9c49182a3f090p+0,
  0x1.ae89f995ad3adp+0, 0x1.c199bdd85529cp+0, 0x1.d5818dcfba487p+0, 0x1.ea4afa2a490dap+0,
};
inline constexpr double kInvLn2_16 = 0x1.71547652b82fep+4;
inline constexpr double kLn2_16Hi  = 0x1.62e42fee00000p-5;
inline constexpr double kLn2_16Lo  = 0x1.a39ef00000000p-37;

inline int expSimdLevel() noexcept {
  static const int lvl = []() noexcept -> int {
#if LF_SIMD_X86_AVX512_CAPABLE
    if (lf::detail::hasAvx512F() && __builtin_cpu_supports("fma") != 0) return 2;
#endif
    if (lf::detail::hasAvx2() && __builtin_cpu_supports("fma") != 0) return 1;
    return 0;
  }();
  return lvl;
}

#if LF_SIMD_X86_AVX512_CAPABLE
__attribute__((target("avx512f,fma"), always_inline))
inline float rowMaxAvx512Inline(const float* l, int bins) noexcept {
  int k = 0;
  if (bins >= 16) {
    __m512 vmax = _mm512_set1_ps(-INFINITY);
    for (; k + 16 <= bins; k += 16) vmax = _mm512_max_ps(_mm512_loadu_ps(l + k), vmax);
    const __m256 vHi8 = _mm256_castsi256_ps(_mm512_extracti64x4_epi64(_mm512_castps_si512(vmax), 1));
    const __m256 v8 = _mm256_max_ps(vHi8, _mm512_castps512_ps256(vmax));
    const __m128 v4 = _mm_max_ps(_mm256_extractf128_ps(v8, 1), _mm256_castps256_ps128(v8));
    const __m128 v2 = _mm_max_ps(_mm_movehl_ps(v4, v4), v4);
    float mx = _mm_cvtss_f32(_mm_max_ss(_mm_shuffle_ps(v2, v2, 1), v2));
    for (; k < bins; ++k) mx = std::max(mx, l[k]);
    return mx;
  }
  float mx = -INFINITY;
  for (; k < bins; ++k) mx = std::max(mx, l[k]);
  return mx;
}

__attribute__((target("avx512f,fma"), always_inline))
inline __m256 exp8Avx512ZivReg(__m256 xf, __m512d tLo, __m512d tHi) noexcept {
  const __m256 vMinX = _mm256_set1_ps(-87.0f);
  const __m256 vMaxX = _mm256_set1_ps(0.0f);
  // Invalid lanes are recomputed below. Keep them out of the polynomial
  // and integer conversion even when another lane can use the fast path.
  const __m256 valid = _mm256_and_ps(_mm256_cmp_ps(xf, vMinX, _CMP_GE_OQ),
                               _mm256_cmp_ps(xf, vMaxX, _CMP_LE_OQ));
  const int inRangeM = _mm256_movemask_ps(valid);
  const __m512d xd = _mm512_cvtps_pd(_mm256_and_ps(valid, xf));
  const __m512d n = _mm512_roundscale_pd(_mm512_mul_pd(xd, _mm512_set1_pd(kInvLn2_16)),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512d r = _mm512_fnmadd_pd(n, _mm512_set1_pd(kLn2_16Lo),
                                     _mm512_fnmadd_pd(n, _mm512_set1_pd(kLn2_16Hi), xd));
  __m512d p = _mm512_fmadd_pd(_mm512_set1_pd(1.0 / 720.0), r, _mm512_set1_pd(1.0 / 120.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
  const __m512d vOne = _mm512_set1_pd(1.0);
  p = _mm512_fmadd_pd(p, r, vOne);
  p = _mm512_fmadd_pd(p, r, vOne);
  const __m512i ni = _mm512_cvtepi32_epi64(_mm512_cvtpd_epi32(n));
  const __m512i j = _mm512_and_si512(ni, _mm512_set1_epi64(15));
  const __m512i kShift = _mm512_slli_epi64(_mm512_srai_epi64(ni, 4), 52);
  const __m512d tab = _mm512_permutex2var_pd(tLo, j, tHi);
  const __m512d tp = _mm512_mul_pd(tab, p);
  const __m512i yBits = _mm512_add_epi64(_mm512_castpd_si512(tp), kShift);
  const __m256 yf = _mm512_cvtpd_ps(_mm512_castsi512_pd(yBits));
  // Float32 midpoint in double mantissa is low 29 bits == 0x10000000.
  // Reject lanes inside [0x0FE00000, 0x10200000) (+-0.0039 ULP around midpoint).
  const __m512i dMid = _mm512_and_si512(_mm512_sub_epi64(yBits, _mm512_set1_epi64(0x0FE00000LL)),
                                        _mm512_set1_epi64(0x1FFFFFFFLL));
  const int safeM = (int)_mm512_cmpge_epu64_mask(dMid, _mm512_set1_epi64(0x00400000LL));
  const int okM = inRangeM & safeM;
  if (__builtin_expect(okM == 0xFF, 1)) return yf;
  alignas(32) float xb[8], yb[8];
  _mm256_store_ps(xb, xf);
  _mm256_store_ps(yb, yf);
  unsigned bad = (unsigned)(~okM) & 0xFFu;
  while (bad) {
    const int b = __builtin_ctz(bad);
    bad &= bad - 1u;
    yb[b] = std::exp(xb[b]);
  }
  return _mm256_load_ps(yb);
}

// Standalone helper for exhaustive verification
__attribute__((target("avx512f,fma")))
inline void expSubAvx512Ziv(const float* __restrict__ l, int len, float mx, float* __restrict__ out) noexcept {
  const __m256 vMx = _mm256_set1_ps(mx);
  const __m512d tLo = _mm512_load_pd(kExp2Tab16);
  const __m512d tHi = _mm512_load_pd(kExp2Tab16 + 8);
  int k = 0;
  for (; k + 8 <= len; k += 8) {
    _mm256_storeu_ps(out + k, exp8Avx512ZivReg(_mm256_sub_ps(_mm256_loadu_ps(l + k), vMx), tLo, tHi));
  }
  for (; k < len; ++k) out[k] = std::exp(l[k] - mx);
}

__attribute__((target("avx512f,fma"), always_inline))
inline void transpose8x8(__m256& r0, __m256& r1, __m256& r2, __m256& r3,
                         __m256& r4, __m256& r5, __m256& r6, __m256& r7) noexcept {
  const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
  const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
  const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
  const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
  const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
  r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
  r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
  r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
  r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
  r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
  r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
  r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
  r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// Entire span processed in vertical 8-row SIMD with exact non-FMA w += e * t[k] in k = 0..bins-1 order.
__attribute__((target("avx512f,fma")))
inline void interfaceSpanAvx512(const float* __restrict__ logits, size_t rowBase, int bins,
                                const float* __restrict__ t, int beg, int end,
                                float* __restrict__ outRow) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d tLo = _mm512_load_pd(kExp2Tab16);
  const __m512d tHi = _mm512_load_pd(kExp2Tab16 + 8);
  int j = beg;
  for (; j + 8 <= end; j += 8) {
    const float* l0 = logits + (rowBase + (size_t)(j + 0)) * bins;
    const float* l1 = logits + (rowBase + (size_t)(j + 1)) * bins;
    const float* l2 = logits + (rowBase + (size_t)(j + 2)) * bins;
    const float* l3 = logits + (rowBase + (size_t)(j + 3)) * bins;
    const float* l4 = logits + (rowBase + (size_t)(j + 4)) * bins;
    const float* l5 = logits + (rowBase + (size_t)(j + 5)) * bins;
    const float* l6 = logits + (rowBase + (size_t)(j + 6)) * bins;
    const float* l7 = logits + (rowBase + (size_t)(j + 7)) * bins;
    const __m256 vMx = _mm256_set_ps(
        rowMaxAvx512Inline(l7, bins), rowMaxAvx512Inline(l6, bins),
        rowMaxAvx512Inline(l5, bins), rowMaxAvx512Inline(l4, bins),
        rowMaxAvx512Inline(l3, bins), rowMaxAvx512Inline(l2, bins),
        rowMaxAvx512Inline(l1, bins), rowMaxAvx512Inline(l0, bins));
    __m256 vTot = _mm256_setzero_ps();
    __m256 vW = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= bins; k += 8) {
      __m256 r0 = _mm256_loadu_ps(l0 + k), r1 = _mm256_loadu_ps(l1 + k);
      __m256 r2 = _mm256_loadu_ps(l2 + k), r3 = _mm256_loadu_ps(l3 + k);
      __m256 r4 = _mm256_loadu_ps(l4 + k), r5 = _mm256_loadu_ps(l5 + k);
      __m256 r6 = _mm256_loadu_ps(l6 + k), r7 = _mm256_loadu_ps(l7 + k);
      transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7);
      const __m256 e0 = exp8Avx512ZivReg(_mm256_sub_ps(r0, vMx), tLo, tHi);
      vTot = _mm256_add_ps(vTot, e0);
      vW = _mm256_add_ps(vW, _mm256_mul_ps(e0, _mm256_set1_ps(t[k + 0])));
      const __m256 e1 = exp8Avx512ZivReg(_mm256_sub_ps(r1, vMx), tLo, tHi);
      vTot = _mm256_add_ps(vTot, e1);
      vW = _mm256_add_ps(vW, _mm256_mul_ps(e1, _mm256_set1_ps(t[k + 1])));
      const __m256 e2 = exp8Avx512ZivReg(_mm256_sub_ps(r2, vMx), tLo, tHi);
      vTot = _mm256_add_ps(vTot, e2);
      vW = _mm256_add_ps(vW, _mm256_mul_ps(e2, _mm256_set1_ps(t[k + 2])));
      const __m256 e3 = exp8Avx512ZivReg(_mm256_sub_ps(r3, vMx), tLo, tHi);
      vTot = _mm256_add_ps(vTot, e3);
      vW = _mm256_add_ps(vW, _mm256_mul_ps(e3, _mm256_set1_ps(t[k + 3])));
      const __m256 e4 = exp8Avx512ZivReg(_mm256_sub_ps(r4, vMx), tLo, tHi);
      vTot = _mm256_add_ps(vTot, e4);
      vW = _mm256_add_ps(vW, _mm256_mul_ps(e4, _mm256_set1_ps(t[k + 4])));
      const __m256 e5 = exp8Avx512ZivReg(_mm256_sub_ps(r5, vMx), tLo, tHi);
      vTot = _mm256_add_ps(vTot, e5);
      vW = _mm256_add_ps(vW, _mm256_mul_ps(e5, _mm256_set1_ps(t[k + 5])));
      const __m256 e6 = exp8Avx512ZivReg(_mm256_sub_ps(r6, vMx), tLo, tHi);
      vTot = _mm256_add_ps(vTot, e6);
      vW = _mm256_add_ps(vW, _mm256_mul_ps(e6, _mm256_set1_ps(t[k + 6])));
      const __m256 e7 = exp8Avx512ZivReg(_mm256_sub_ps(r7, vMx), tLo, tHi);
      vTot = _mm256_add_ps(vTot, e7);
      vW = _mm256_add_ps(vW, _mm256_mul_ps(e7, _mm256_set1_ps(t[k + 7])));
    }
    for (; k < bins; ++k) {
      const __m256 rk = _mm256_set_ps(l7[k], l6[k], l5[k], l4[k], l3[k], l2[k], l1[k], l0[k]);
      const __m256 ek = exp8Avx512ZivReg(_mm256_sub_ps(rk, vMx), tLo, tHi);
      vTot = _mm256_add_ps(vTot, ek);
      vW = _mm256_add_ps(vW, _mm256_mul_ps(ek, _mm256_set1_ps(t[k])));
    }
    _mm256_storeu_ps(outRow + j, _mm256_div_ps(vW, vTot));
  }
  for (; j < end; ++j) {
    const float* l = logits + (rowBase + (size_t)j) * bins;
    const float mx = rowMaxAvx512Inline(l, bins);
    const __m256 vMx = _mm256_set1_ps(mx);
    float total = 0.f, w = 0.f;
    int k = 0;
    alignas(32) float eb[8];
    for (; k + 8 <= bins; k += 8) {
      _mm256_store_ps(eb, exp8Avx512ZivReg(_mm256_sub_ps(_mm256_loadu_ps(l + k), vMx), tLo, tHi));
      for (int m = 0; m < 8; ++m) { const float e = eb[m]; total += e; w += e * t[k + m]; }
    }
    for (; k < bins; ++k) { const float e = std::exp(l[k] - mx); total += e; w += e * t[k]; }
    outRow[j] = w / total;
  }
}
#endif

__attribute__((target("avx2,fma"), always_inline))
inline float rowMaxAvx2Inline(const float* l, int bins) noexcept {
  int k = 0;
  if (bins >= 8) {
    __m256 vmax = _mm256_set1_ps(-INFINITY);
    for (; k + 8 <= bins; k += 8) vmax = _mm256_max_ps(_mm256_loadu_ps(l + k), vmax);
    const __m128 v4 = _mm_max_ps(_mm256_extractf128_ps(vmax, 1), _mm256_castps256_ps128(vmax));
    const __m128 v2 = _mm_max_ps(_mm_movehl_ps(v4, v4), v4);
    float mx = _mm_cvtss_f32(_mm_max_ss(_mm_shuffle_ps(v2, v2, 1), v2));
    for (; k < bins; ++k) mx = std::max(mx, l[k]);
    return mx;
  }
  float mx = -INFINITY;
  for (; k < bins; ++k) mx = std::max(mx, l[k]);
  return mx;
}

__attribute__((target("avx2,fma"), always_inline))
inline __m128 exp4Avx2ZivReg(__m128 xf) noexcept {
  const __m128 vMinX = _mm_set1_ps(-87.0f);
  const __m128 vMaxX = _mm_set1_ps(0.0f);
  // Invalid lanes are recomputed below. Keep them out of the polynomial
  // and integer conversion even when another lane can use the fast path.
  const __m128 valid = _mm_and_ps(_mm_cmp_ps(xf, vMinX, _CMP_GE_OQ),
                               _mm_cmp_ps(xf, vMaxX, _CMP_LE_OQ));
  const int inRangeM = _mm_movemask_ps(valid);
  const __m256d xd = _mm256_cvtps_pd(_mm_and_ps(valid, xf));
  const __m256d n = _mm256_round_pd(_mm256_mul_pd(xd, _mm256_set1_pd(kInvLn2_16)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d r = _mm256_fnmadd_pd(n, _mm256_set1_pd(kLn2_16Lo),
                                     _mm256_fnmadd_pd(n, _mm256_set1_pd(kLn2_16Hi), xd));
  __m256d p = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 720.0), r, _mm256_set1_pd(1.0 / 120.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
  const __m256d vOne = _mm256_set1_pd(1.0);
  p = _mm256_fmadd_pd(p, r, vOne);
  p = _mm256_fmadd_pd(p, r, vOne);
  const __m128i ni32 = _mm256_cvtpd_epi32(n);
  const __m128i j32 = _mm_and_si128(ni32, _mm_set1_epi32(15));
  const __m256i kShift = _mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm_srai_epi32(ni32, 4)), 52);
  alignas(16) int32_t jarr[4];
  _mm_store_si128(reinterpret_cast<__m128i*>(jarr), j32);
  const __m256d tab = _mm256_set_pd(kExp2Tab16[jarr[3]], kExp2Tab16[jarr[2]], kExp2Tab16[jarr[1]], kExp2Tab16[jarr[0]]);
  const __m256d tp = _mm256_mul_pd(tab, p);
  const __m256i yBits = _mm256_add_epi64(_mm256_castpd_si256(tp), kShift);
  const __m128 yf = _mm256_cvtpd_ps(_mm256_castsi256_pd(yBits));
  // Signed compare on [0, 2^29-1] works identically to unsigned since bit 63 is 0 after & 0x1FFFFFFF.
  const __m256i dMid = _mm256_and_si256(_mm256_sub_epi64(yBits, _mm256_set1_epi64x(0x0FE00000LL)),
                                        _mm256_set1_epi64x(0x1FFFFFFFLL));
  const __m256i safeV = _mm256_cmpgt_epi64(dMid, _mm256_set1_epi64x(0x003FFFFFLL));
  const int safeM = _mm256_movemask_pd(_mm256_castsi256_pd(safeV));
  const int okM = inRangeM & safeM;
  if (__builtin_expect(okM == 0xF, 1)) return yf;
  alignas(16) float xb[4], yb[4];
  _mm_store_ps(xb, xf);
  _mm_store_ps(yb, yf);
  unsigned bad = (unsigned)(~okM) & 0xFu;
  while (bad) {
    const int b = __builtin_ctz(bad);
    bad &= bad - 1u;
    yb[b] = std::exp(xb[b]);
  }
  return _mm_load_ps(yb);
}

__attribute__((target("avx2,fma")))
inline void expSubAvx2Ziv(const float* __restrict__ l, int len, float mx, float* __restrict__ out) noexcept {
  const __m128 vMx = _mm_set1_ps(mx);
  int k = 0;
  for (; k + 4 <= len; k += 4) {
    _mm_storeu_ps(out + k, exp4Avx2ZivReg(_mm_sub_ps(_mm_loadu_ps(l + k), vMx)));
  }
  for (; k < len; ++k) out[k] = std::exp(l[k] - mx);
}

__attribute__((target("avx2,fma")))
inline void interfaceSpanAvx2(const float* __restrict__ logits, size_t rowBase, int bins,
                              const float* __restrict__ t, int beg, int end,
                              float* __restrict__ outRow) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  int j = beg;
  for (; j + 4 <= end; j += 4) {
    const float* l0 = logits + (rowBase + (size_t)(j + 0)) * bins;
    const float* l1 = logits + (rowBase + (size_t)(j + 1)) * bins;
    const float* l2 = logits + (rowBase + (size_t)(j + 2)) * bins;
    const float* l3 = logits + (rowBase + (size_t)(j + 3)) * bins;
    const __m128 vMx = _mm_set_ps(
        rowMaxAvx2Inline(l3, bins), rowMaxAvx2Inline(l2, bins),
        rowMaxAvx2Inline(l1, bins), rowMaxAvx2Inline(l0, bins));
    __m128 vTot = _mm_setzero_ps();
    __m128 vW = _mm_setzero_ps();
    int k = 0;
    for (; k + 4 <= bins; k += 4) {
      __m128 r0 = _mm_loadu_ps(l0 + k), r1 = _mm_loadu_ps(l1 + k);
      __m128 r2 = _mm_loadu_ps(l2 + k), r3 = _mm_loadu_ps(l3 + k);
      _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
      const __m128 e0 = exp4Avx2ZivReg(_mm_sub_ps(r0, vMx));
      vTot = _mm_add_ps(vTot, e0);
      vW = _mm_add_ps(vW, _mm_mul_ps(e0, _mm_set1_ps(t[k + 0])));
      const __m128 e1 = exp4Avx2ZivReg(_mm_sub_ps(r1, vMx));
      vTot = _mm_add_ps(vTot, e1);
      vW = _mm_add_ps(vW, _mm_mul_ps(e1, _mm_set1_ps(t[k + 1])));
      const __m128 e2 = exp4Avx2ZivReg(_mm_sub_ps(r2, vMx));
      vTot = _mm_add_ps(vTot, e2);
      vW = _mm_add_ps(vW, _mm_mul_ps(e2, _mm_set1_ps(t[k + 2])));
      const __m128 e3 = exp4Avx2ZivReg(_mm_sub_ps(r3, vMx));
      vTot = _mm_add_ps(vTot, e3);
      vW = _mm_add_ps(vW, _mm_mul_ps(e3, _mm_set1_ps(t[k + 3])));
    }
    for (; k < bins; ++k) {
      const __m128 rk = _mm_set_ps(l3[k], l2[k], l1[k], l0[k]);
      const __m128 ek = exp4Avx2ZivReg(_mm_sub_ps(rk, vMx));
      vTot = _mm_add_ps(vTot, ek);
      vW = _mm_add_ps(vW, _mm_mul_ps(ek, _mm_set1_ps(t[k])));
    }
    _mm_storeu_ps(outRow + j, _mm_div_ps(vW, vTot));
  }
  for (; j < end; ++j) {
    const float* l = logits + (rowBase + (size_t)j) * bins;
    const float mx = rowMaxAvx2Inline(l, bins);
    const __m128 vMx = _mm_set1_ps(mx);
    float total = 0.f, w = 0.f;
    int k = 0;
    alignas(16) float eb[4];
    for (; k + 4 <= bins; k += 4) {
      _mm_store_ps(eb, exp4Avx2ZivReg(_mm_sub_ps(_mm_loadu_ps(l + k), vMx)));
      for (int m = 0; m < 4; ++m) { const float e = eb[m]; total += e; w += e * t[k + m]; }
    }
    for (; k < bins; ++k) { const float e = std::exp(l[k] - mx); total += e; w += e * t[k]; }
    outRow[j] = w / total;
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif

}  // namespace detail

// TM-score's d0 for a token count (clipped at 19, as AF3's - below 15 it is undefined)
inline double d0(int tokens) { return 1.24 * std::cbrt(std::max(tokens, 19) - 15.0) - 1.8; }
// ...and US-align's for RNA (its -mol RNA), over the RNA tokens: Nucleo's ptm_rna (sample_confidence.py)
inline double d0Rna(int tokens) {
  return tokens < 12 ? 0.3 : tokens < 16 ? 0.4 : tokens < 20 ? 0.5 : tokens < 24 ? 0.6 : tokens < 30 ? 0.7 : 0.6 * std::sqrt(tokens - 0.5) - 2.5;
}

// the chains of a fold: their ids sorted, each token's dense index among them (-1: no chain, or not live), and how many
// tokens each holds - counted over `countOf`/`countLive` where d0 counts other tokens than the ones indexed (OpenDDE:
// the scores' pairs are structural tokens, its d0 the residues'); nullptr: the same tokens
struct Layout { std::vector<int> ids, of, count; int nc() const { return (int)ids.size(); } };
inline Layout layout(const int* chainOf, const float* live, int n, const int* countOf = nullptr,
                     const float* countLive = nullptr, int countN = -1) {
  const bool sameInput = !countOf;
  if (sameInput) { countOf = chainOf; countLive = live; countN = n; }
  auto on = [](const float* m, int i) { return !m || m[i] > 0; };
  Layout L;
  bool needsUnique = false;
  bool needSort = false;
  int lastId = -1;
  for (int i = 0; i < countN; ++i) {
    if (!on(countLive, i)) continue;
    const int id = countOf[i];
    if (id < 0 || id == lastId) continue;
    lastId = id;
    if (!needsUnique) {
      if (std::find(L.ids.begin(), L.ids.end(), id) != L.ids.end()) continue;
      if (!L.ids.empty() && id < L.ids.back()) needSort = true;
      L.ids.push_back(id);
      if (L.ids.size() > 32) needsUnique = true;
    } else {
      if (!L.ids.empty() && id < L.ids.back()) needSort = true;
      L.ids.push_back(id);
    }
  }
  if (needSort) std::sort(L.ids.begin(), L.ids.end());
  if (needsUnique) L.ids.erase(std::unique(L.ids.begin(), L.ids.end()), L.ids.end());
  const int nc = L.nc();
  L.count.assign((size_t)nc, 0);
  L.of.assign(n > 0 ? (size_t)n : 0, -1);
  if (nc == 0) return L;
  auto denseOf = [&](int id, int& cacheId, int& cacheIdx) noexcept -> int {
    if (id == cacheId) return cacheIdx;
    auto it = std::lower_bound(L.ids.begin(), L.ids.end(), id);
    const int idx = (it != L.ids.end() && *it == id) ? (int)(it - L.ids.begin()) : -1;
    cacheId = id;
    cacheIdx = idx;
    return idx;
  };
  if (sameInput) {
    int cId = -1, cIdx = -1;
    for (int i = 0; i < n; ++i) {
      if (!on(live, i)) continue;
      const int id = chainOf[i];
      if (id < 0) continue;
      const int idx = denseOf(id, cId, cIdx);
      if (idx >= 0) { L.of[i] = idx; ++L.count[idx]; }
    }
    return L;
  }
  {
    int cId = -1, cIdx = -1;
    for (int i = 0; i < countN; ++i) {
      if (!on(countLive, i)) continue;
      const int id = countOf[i];
      if (id < 0) continue;
      const int idx = denseOf(id, cId, cIdx);
      if (idx >= 0) ++L.count[idx];
    }
  }
  {
    int cId = -1, cIdx = -1;
    for (int i = 0; i < n; ++i) {
      if (!on(live, i)) continue;
      const int id = chainOf[i];
      if (id < 0) continue;
      const int idx = denseOf(id, cId, cIdx);
      if (idx >= 0) L.of[i] = idx;
    }
  }
  return L;
}

// the interface term's weights [nc][nc][bins]: 1 / (1 + centre^2 / d0^2) at d0 of the chain pair's tokens
// (otherChains: at d0 of the tokens outside the anchor's chain, chai-1's ipTM)
inline std::vector<float> tables(const Layout& L, const float* centres, int bins, bool otherChains = false) {
  if (bins < 0) throw std::out_of_range("ptm::tables: negative bins");
  if (L.ids.size() > (size_t)std::numeric_limits<int>::max())
    throw std::out_of_range("ptm::tables: chain count exceeds INT_MAX");
  const int nc = L.nc();
  if (L.count.size() != (size_t)nc)
    throw std::out_of_range("ptm::tables: L.count size does not match L.nc()");
  if (nc > 0 && bins > 0 && !centres)
    throw std::invalid_argument("ptm::tables: null centres pointer");
  int64_t total = 0;
  for (int a = 0; a < nc; ++a) {
    if (L.count[a] < 0) throw std::out_of_range("ptm::tables: negative chain token count");
    if (total > std::numeric_limits<int64_t>::max() - (int64_t)L.count[a])
      throw std::overflow_error("ptm::tables: total token count overflow");
    total += (int64_t)L.count[a];
  }
  const size_t dim = (size_t)std::max(nc, 1);
  if (bins > 0 && (dim > std::numeric_limits<size_t>::max() / dim ||
                   dim * dim > std::numeric_limits<size_t>::max() / (size_t)bins)) {
    throw std::overflow_error("ptm::tables: table size overflow");
  }
  std::vector<float> tab(dim * dim * (size_t)bins, 0.f);
  for (int a = 0; a < nc; ++a)
    for (int b = 0; b < nc; ++b) {
      const int64_t pairTokens = otherChains
          ? total - (int64_t)L.count[a]
          : (a == b ? (int64_t)L.count[a] : (int64_t)L.count[a] + (int64_t)L.count[b]);
      if (pairTokens < 0 || pairTokens > std::numeric_limits<int>::max())
        throw std::overflow_error("ptm::tables: chain pair token count overflow");
      const double d = d0((int)pairTokens);
      for (int k = 0; k < bins; ++k) tab[((size_t)a * nc + b) * bins + k] = (float)(1 / (1 + (double)centres[k] * centres[k] / (d * d)));
    }
  return tab;
}

// the interface term on the host off PAE logits [n x n, bins] (each pair's softmax against its chain pair's table);
// 0 where either token has no chain. The devices' kernels compute the same (af3 tmChainK, ef2 tmInterfaceK)
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
__attribute__((optimize("fp-contract=off")))
#endif
inline std::vector<float> interfaceTerm(const float* logits, int n, int bins, const Layout& L, const std::vector<float>& tab) {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  if (n < 0) throw std::out_of_range("ptm::interfaceTerm: negative n");
  if (bins < 0) throw std::out_of_range("ptm::interfaceTerm: negative bins");
  if (L.ids.size() > (size_t)std::numeric_limits<int>::max())
    throw std::out_of_range("ptm::interfaceTerm: chain count exceeds INT_MAX");
  const int nc = L.nc();
  if (n == 0) return {};
  if ((size_t)n > std::numeric_limits<size_t>::max() / (size_t)n)
    throw std::overflow_error("ptm::interfaceTerm: output size overflow");
  std::vector<float> out((size_t)n * n, 0.f);
  if (nc <= 0) return out;
  if (L.of.size() < (size_t)n)
    throw std::out_of_range("ptm::interfaceTerm: L.of shorter than n");
  if (bins == 0) throw std::out_of_range("ptm::interfaceTerm: bins must be positive");
  const size_t unc = (size_t)nc;
  if (unc > std::numeric_limits<size_t>::max() / unc ||
      unc * unc > std::numeric_limits<size_t>::max() / (size_t)bins) {
    throw std::overflow_error("ptm::interfaceTerm: table size overflow");
  }
  const size_t needTab = unc * unc * (size_t)bins;
  if (tab.size() < needTab)
    throw std::out_of_range("ptm::interfaceTerm: tab shorter than nc*nc*bins");
  if (!logits) throw std::invalid_argument("ptm::interfaceTerm: null logits pointer");
  const auto spans = detail::chainSpans(L.of.data(), n, nc);
  if (spans.empty()) return out;
#if LF_PTM_ZIV_EXPF && LF_PTM_X86_AVX2 && !defined(__CUDACC__)
  const int simdLvl = (bins >= 4 && detail::isRoundNearest()) ? detail::expSimdLevel() : 0;
  if (simdLvl > 0) {
    for (int i = 0; i < n; ++i) {
      const int a = L.of[i];
      if (a < 0 || a >= nc) continue;
      const size_t rowBase = (size_t)i * n;
      const float* tabRow = tab.data() + (size_t)a * nc * bins;
      float* outRow = out.data() + rowBase;
      for (const auto& sp : spans) {
        const float* t = tabRow + (size_t)sp.chain * bins;
#if LF_SIMD_X86_AVX512_CAPABLE
        if (simdLvl == 2) detail::interfaceSpanAvx512(logits, rowBase, bins, t, sp.beg, sp.end, outRow);
        else
#endif
          detail::interfaceSpanAvx2(logits, rowBase, bins, t, sp.beg, sp.end, outRow);
      }
    }
    return out;
  }
#endif
  for (int i = 0; i < n; ++i) {
    const int a = L.of[i];
    if (a < 0 || a >= nc) continue;
    const size_t rowBase = (size_t)i * n;
    const float* tabRow = tab.data() + (size_t)a * nc * bins;
    for (const auto& sp : spans) {
      const float* t = tabRow + (size_t)sp.chain * bins;
      for (int j = sp.beg; j < sp.end; ++j) {
        const float* l = logits + (rowBase + (size_t)j) * bins;
        float mx = -INFINITY;
        for (int k = 0; k < bins; ++k) mx = std::max(mx, l[k]);
        float total = 0.f, w = 0.f;
        for (int k = 0; k < bins; ++k) { const float e = std::exp(l[k] - mx); total += e; w += e * t[k]; }
        out[rowBase + (size_t)j] = w / total;
      }
    }
  }
  return out;
}

// AlphaFold 3's token frames' validity (features.py, Frames.compute_features), the pTM anchors' mask: every polymer
// token has a frame; a ligand token one only where its residue (asym, residue index) has three tokens or more and the
// token with its two nearest (by the reference conformer) is not within 25 degrees of colinear (1 - |cos| < 0.0937, or
// two at one place). pos [n][3]: a token's reference position, live whether it has one (a ligand token is one atom)
inline std::vector<char> frameMask(int n, const int* isLigand, const int* asym, const int* res, const float* pos, const char* live) {
  if (n <= 0) return {};
  std::vector<char> ok((size_t)n, 1);
  std::vector<int> ligs;
  bool needSort = false;
  int prevA = 0, prevR = 0;
  for (int t = 0; t < n; ++t) {
    if (!isLigand[t]) continue;
    if (!ligs.empty() && (asym[t] < prevA || (asym[t] == prevA && res[t] < prevR))) needSort = true;
    prevA = asym[t];
    prevR = res[t];
    ligs.push_back(t);
  }
  if (ligs.empty()) return ok;
  if (needSort) {
    std::sort(ligs.begin(), ligs.end(), [&](int a, int b) {
      if (asym[a] != asym[b]) return asym[a] < asym[b];
      if (res[a] != res[b]) return res[a] < res[b];
      return a < b;
    });
  }
  std::vector<double> gx, gy, gz, best0, best1, limSq;
  std::vector<size_t> idx0, idx1;
  std::vector<uint8_t> gLive;
  // Conservative upper bound on b1^2 so finite d2 > limSq => sqrt(d2) >= b1 under all 4 IEEE-754 rounding modes.
  auto upperSq = [](double b1) noexcept -> double {
    return b1 < 1e150 ? b1 * b1 * (1.0 + 1e-12) + 1e-300 : INFINITY;
  };
  auto pushBest = [](double d, size_t b, double& b0, double& b1, size_t& i0, size_t& i1) noexcept -> bool {
    if (d < b0) { b1 = b0; i1 = i0; b0 = d; i0 = b; return true; }
    if (d < b1) { b1 = d; i1 = b; return true; }
    return false;
  };
  // Directed rounding can give a-b and b-a different magnitudes.
  const bool symmetric = std::fegetround() == FE_TONEAREST;
  const size_t totalLigs = ligs.size();
  for (size_t gBeg = 0; gBeg < totalLigs;) {
    const int ga = asym[ligs[gBeg]], gr = res[ligs[gBeg]];
    size_t gEnd = gBeg + 1;
    while (gEnd < totalLigs && asym[ligs[gEnd]] == ga && res[ligs[gEnd]] == gr) ++gEnd;
    const size_t k = gEnd - gBeg;
    if (k < 3) {
      for (size_t i = gBeg; i < gEnd; ++i) ok[ligs[i]] = 0;
      gBeg = gEnd;
      continue;
    }
    gx.resize(k); gy.resize(k); gz.resize(k); gLive.resize(k);
    size_t liveCount = 0;
    for (size_t a = 0; a < k; ++a) {
      const int u = ligs[gBeg + a];
      if (!live[u]) {
        gx[a] = gy[a] = gz[a] = 0.0;
        gLive[a] = 0;
        continue;
      }
      const double x0 = pos[(size_t)u * 3 + 0], x1 = pos[(size_t)u * 3 + 1], x2 = pos[(size_t)u * 3 + 2];
      if (!std::isfinite(x0) || !std::isfinite(x1) || !std::isfinite(x2)) {
        gx[a] = gy[a] = gz[a] = 0.0;
        gLive[a] = 0;
      } else {
        gx[a] = x0; gy[a] = x1; gz[a] = x2;
        gLive[a] = 1;
        ++liveCount;
      }
    }
    if (liveCount < 3) {
      for (size_t i = gBeg; i < gEnd; ++i) ok[ligs[i]] = 0;
      gBeg = gEnd;
      continue;
    }
    // the two nearest of the residue's other live tokens (a dead one, or the token itself, at +1e8 as AF3 costs them).
    // When all atoms in the residue are live, the symmetric upper-triangle pass halves sqrt calls while preserving exact
    // ascending-b tie-breaking; otherwise fall back to the direct scan so dead-atom 1e8 ties match verbatim.
    best0.assign(k, INFINITY);
    best1.assign(k, INFINITY);
    limSq.assign(k, INFINITY);
    idx0.assign(k, 0);
    idx1.assign(k, 0);
    if (symmetric && liveCount == k) {
      for (size_t a = 0; a < k; ++a) {
        // Process self-cost (b == a) before b > a so ties against 1e8 match ascending-b stable_sort order.
        if (pushBest(1e8, a, best0[a], best1[a], idx0[a], idx1[a])) limSq[a] = upperSq(best1[a]);
        const double xt = gx[a], yt = gy[a], zt = gz[a];
        double limA = limSq[a];
        for (size_t b = a + 1; b < k; ++b) {
          const double dx = gx[b] - xt, dy = gy[b] - yt, dz = gz[b] - zt;
          const double d2 = dx * dx + dy * dy + dz * dz;
          const double thresh = limA > limSq[b] ? limA : limSq[b];
          if (d2 > thresh && d2 <= 1e300) continue;
          double d = std::sqrt(d2);
          if (!std::isfinite(d)) d = 1e8;
          if (pushBest(d, b, best0[a], best1[a], idx0[a], idx1[a])) { limA = upperSq(best1[a]); limSq[a] = limA; }
          if (pushBest(d, a, best0[b], best1[b], idx0[b], idx1[b])) limSq[b] = upperSq(best1[b]);
        }
      }
    } else {
      for (size_t a = 0; a < k; ++a) {
        if (!gLive[a]) continue;
        const double xt = gx[a], yt = gy[a], zt = gz[a];
        double limA = INFINITY;
        for (size_t b = 0; b < k; ++b) {
          double d = 1e8;
          if (gLive[b] && b != a) {
            const double dx = gx[b] - xt, dy = gy[b] - yt, dz = gz[b] - zt;
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > limA && d2 <= 1e300) continue;
            d = std::sqrt(d2);
            if (!std::isfinite(d)) d = 1e8;
          }
          if (pushBest(d, b, best0[a], best1[a], idx0[a], idx1[a])) limA = upperSq(best1[a]);
        }
      }
    }
    for (size_t a = 0; a < k; ++a) {
      const int t = ligs[gBeg + a];
      if (!gLive[a] || !gLive[idx0[a]] || !gLive[idx1[a]]) { ok[t] = 0; continue; }
      const double xt = gx[a], yt = gy[a], zt = gz[a];
      const double v1x = gx[idx0[a]] - xt, v1y = gy[idx0[a]] - yt, v1z = gz[idx0[a]] - zt;
      const double v2x = gx[idx1[a]] - xt, v2y = gy[idx1[a]] - yt, v2z = gz[idx1[a]] - zt;
      const double n1 = std::sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
      const double n2 = std::sqrt(v2x * v2x + v2y * v2y + v2z * v2z);
      if (!std::isfinite(n1) || !std::isfinite(n2) || !(n1 >= 1e-8) || !(n2 >= 1e-8)) { ok[t] = 0; continue; }   // (np.isclose(norm, 0): identical coordinates, colinear)
      const double dot = v1x / n1 * v2x / n2 + v1y / n1 * v2y / n2 + v1z / n1 * v2z / n2;
      ok[t] = std::isfinite(dot) && (1.0 - std::fabs(dot) >= 0.0937);
    }
    gBeg = gEnd;
  }
  return ok;
}

// The chain-level scores, in L's chain order: pair [nc][nc] (chain_pair_iptm: on the diagonal the chain's pTM, off it
// the pair's ipTM - anchors in either chain over the other), ptm its diagonal (chain_ptm), iptm (chain_iptm,
// iptm_xchain) the mean of a chain's row off the diagonal; NaN where nothing is selected. Every one is a max over
// anchors i of the mean of the term over the j it selects, so each anchor's row summed per chain - rowSum [n][nc], in
// j order - answers them all (a device can hand back just that: ef2's tmChainRowsK). frame: the anchors (nullptr:
// every live token)
struct Chains { std::vector<double> pair, ptm, iptm; };
inline Chains reduceRows(const double* rowSum, int n, const Layout& L, const char* frame) {
  if (L.ids.size() > (size_t)std::numeric_limits<int>::max())
    throw std::out_of_range("ptm::reduceRows: chain count exceeds INT_MAX");
  const int nc = L.nc();
  if (!nc) return {};
  if (n < 0) throw std::out_of_range("ptm::reduceRows: negative n");
  if (L.count.size() < (size_t)nc)
    throw std::out_of_range("ptm::reduceRows: L.count shorter than L.nc()");
  if (n > 0) {
    if (L.of.size() < (size_t)n)
      throw std::out_of_range("ptm::reduceRows: L.of shorter than n");
    if (!rowSum) throw std::invalid_argument("ptm::reduceRows: null rowSum pointer");
  }
  auto score = [](double x, double y) {
    if (std::isnan(x) || std::isnan(y)) return (double)NAN;
    const double v = std::max(x, y);
    return v == -INFINITY ? (double)NAN : v;
  };
  // A single chain already needs just one scan. Keep its maximum in a scalar.
  if (nc == 1) {
    double top = -INFINITY;
    const int count = L.count[0];
    if (count) {
      for (int i = 0; i < n; ++i) {
        if (L.of[i] != 0 || (frame && !frame[i])) continue;
        const double v = rowSum[i] / count;
        if (std::isnan(v)) { top = v; break; }
        top = std::max(top, v);
      }
    }
    const double s = score(top, -INFINITY);
    return {{s}, {s}, {NAN}};
  }
  Chains c;
  c.pair.assign((size_t)nc * nc, -INFINITY); c.ptm.assign(nc, NAN); c.iptm.assign(nc, NAN);
  // Keep the directed maxima in pair until both directions are known. Each anchor
  // contributes to just one row, in token order. -inf marks no selection and a
  // NaN invalidates that direction even if a later anchor has a finite score.
  for (int i = 0; i < n; ++i) {
    const int a = L.of[i];
    if (a < 0 || a >= nc || (frame && !frame[i])) continue;
    double* top = c.pair.data() + (size_t)a * nc;
    for (int b = 0; b < nc; ++b) {
      if (!L.count[b] || std::isnan(top[b])) continue;
      const double v = rowSum[(size_t)i * nc + b] / L.count[b];
      if (std::isnan(v) || v > top[b]) top[b] = v;
    }
  }
  for (int a = 0; a < nc; ++a) {
    for (int b = a; b < nc; ++b) {
      const size_t ab = (size_t)a * nc + b, ba = (size_t)b * nc + a;
      const double x = c.pair[ab], y = c.pair[ba];
      // Each direction wins its own ties, including opposite signed zeros.
      c.pair[ab] = score(x, y);
      if (a != b) c.pair[ba] = score(y, x);
    }
    c.ptm[a] = c.pair[(size_t)a * nc + a];
    double sum = 0; int cnt = 0;
    for (int b = 0; b < nc; ++b) if (b != a && std::isfinite(c.pair[(size_t)a * nc + b])) { sum += c.pair[(size_t)a * nc + b]; ++cnt; }
    c.iptm[a] = cnt ? sum / cnt : NAN;
  }
  return c;
}
// ...off the whole interface term [n x n]
inline std::vector<double> rowSums(const float* term, int n, const Layout& L) {
  if (L.ids.size() > (size_t)std::numeric_limits<int>::max())
    throw std::out_of_range("ptm::rowSums: chain count exceeds INT_MAX");
  if (n < 0) throw std::out_of_range("ptm::rowSums: negative n");
  const int nc = L.nc();
  if (n == 0 || nc == 0) return {};
  if (L.of.size() < (size_t)n)
    throw std::out_of_range("ptm::rowSums: L.of shorter than n");
  if (!term) throw std::invalid_argument("ptm::rowSums: null term pointer");
  std::vector<double> rows((size_t)n * nc, 0.0);
  const auto spans = detail::chainSpans(L.of.data(), n, nc);
  if (spans.empty()) return rows;
  if (spans.size() > (size_t)n / 2 && n >= 16) {
    const int* of = L.of.data();
    for (int i = 0; i < n; ++i) {
      if (of[i] < 0 || of[i] >= nc) continue;
      double* r = rows.data() + (size_t)i * nc;
      const float* row = term + (size_t)i * n;
      for (int j = 0; j < n; ++j) if (of[j] >= 0 && of[j] < nc) r[of[j]] += (double)row[j];
    }
    return rows;
  }
  std::vector<int> active;
  active.reserve((size_t)n);
  for (int i = 0; i < n; ++i) if (L.of[i] >= 0 && L.of[i] < nc) active.push_back(i);
  if (active.empty()) return rows;
#if LF_PTM_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = detail::hasAvx2();
#else
  const bool useAvx2 = false;
#endif
  const size_t nActive = active.size();
  const int maxBatch = useAvx2 ? 8 : LF_PTM_SCALAR_MAX_BATCH;
  std::vector<double> strip(std::min<size_t>(nActive, (size_t)maxBatch) * (size_t)nc, 0.0);
  size_t pos = 0;
  while (pos < nActive) {
    const int cnt = (maxBatch == 16 && pos + 16 <= nActive) ? 16 : (pos + 8 <= nActive) ? 8 : (pos + 4 <= nActive) ? 4 : (int)(nActive - pos);
    std::fill_n(strip.data(), (size_t)cnt * nc, 0.0);
    detail::accumBlock(term, n, nc, active.data() + pos, cnt, spans.data(), spans.size(), strip.data(), (size_t)nc, useAvx2);
    for (int k = 0; k < cnt; ++k) {
      std::copy_n(strip.data() + (size_t)k * nc, (size_t)nc, rows.data() + (size_t)active[pos + (size_t)k] * nc);
    }
    pos += (size_t)cnt;
  }
  return rows;
}
inline Chains chainScores(const float* term, int n, const Layout& L, const char* frame) {
  if (L.ids.size() > (size_t)std::numeric_limits<int>::max())
    throw std::out_of_range("ptm::chainScores: chain count exceeds INT_MAX");
  const int nc = L.nc();
  if (!nc) return {};
  if (n < 0) throw std::out_of_range("ptm::chainScores: negative n");
  if (L.count.size() < (size_t)nc)
    throw std::out_of_range("ptm::chainScores: L.count shorter than L.nc()");
  if (n == 0) return reduceRows(nullptr, 0, L, frame);
  if (L.of.size() < (size_t)n)
    throw std::out_of_range("ptm::chainScores: L.of shorter than n");
  if (!term) throw std::invalid_argument("ptm::chainScores: null term pointer");
  auto score = [](double x, double y) {
    if (std::isnan(x) || std::isnan(y)) return (double)NAN;
    const double v = std::max(x, y);
    return v == -INFINITY ? (double)NAN : v;
  };
  std::vector<int> active;
  active.reserve((size_t)n);
  for (int i = 0; i < n; ++i) {
    const int a = L.of[i];
    if (a >= 0 && a < nc && (!frame || frame[i])) active.push_back(i);
  }
  if (nc == 1) {
    double top = -INFINITY;
    const int count = L.count[0];
    if (count && !active.empty()) {
      const auto spans = detail::chainSpans(L.of.data(), n, 1, L.count.data());
#if LF_PTM_X86_AVX2 && !defined(__CUDACC__)
      const bool useAvx2 = detail::hasAvx2();
#else
      const bool useAvx2 = false;
#endif
      const size_t nActive = active.size();
      const bool denseSpans = spans.size() > (size_t)n / 2 && n >= 16;
      size_t pos = 0;
      bool sawNan = false;
      const int maxBatch = useAvx2 ? 8 : LF_PTM_SCALAR_MAX_BATCH;
      while (pos < nActive && !sawNan) {
        const int cnt = (maxBatch == 16 && pos + 16 <= nActive) ? 16 : (pos + 8 <= nActive) ? 8 : (pos + 4 <= nActive) ? 4 : (int)(nActive - pos);
        double acc[LF_PTM_SCALAR_MAX_BATCH] = {};
        if (denseSpans) {
          const int* of = L.of.data();
          for (int k = 0; k < cnt; ++k) {
            const float* row = term + (size_t)active[pos + (size_t)k] * n;
            double s = 0.0;
            for (int j = 0; j < n; ++j) if (of[j] == 0) s += (double)row[j];
            acc[k] = s;
          }
        } else if (!spans.empty()) {
          detail::accumBlock(term, n, 1, active.data() + pos, cnt, spans.data(), spans.size(), acc, 1, useAvx2);
        }
        for (int k = 0; k < cnt; ++k) {
          const double v = acc[k] / count;
          if (std::isnan(v)) { top = v; sawNan = true; break; }
          top = std::max(top, v);
        }
        pos += (size_t)cnt;
      }
    }
    const double s = score(top, -INFINITY);
    return {{s}, {s}, {NAN}};
  }
  Chains c;
  c.pair.assign((size_t)nc * nc, -INFINITY); c.ptm.assign((size_t)nc, NAN); c.iptm.assign((size_t)nc, NAN);
  if (!active.empty()) {
    const auto spans = detail::chainSpans(L.of.data(), n, nc, L.count.data());
#if LF_PTM_X86_AVX2 && !defined(__CUDACC__)
    const bool useAvx2 = detail::hasAvx2();
#else
    const bool useAvx2 = false;
#endif
    const bool denseSpans = spans.size() > (size_t)n / 2 && n >= 16;
    const size_t nActive = active.size();
    const int maxBatch = useAvx2 ? 8 : LF_PTM_SCALAR_MAX_BATCH;
    std::vector<double> strip(std::min<size_t>(nActive, (size_t)maxBatch) * (size_t)nc, 0.0);
    const int* of = L.of.data();
    size_t pos = 0;
    while (pos < nActive) {
      const int cnt = (maxBatch == 16 && pos + 16 <= nActive) ? 16 : (pos + 8 <= nActive) ? 8 : (pos + 4 <= nActive) ? 4 : (int)(nActive - pos);
      std::fill_n(strip.data(), (size_t)cnt * nc, 0.0);
      if (denseSpans) {
        for (int k = 0; k < cnt; ++k) {
          const float* row = term + (size_t)active[pos + (size_t)k] * n;
          double* r = strip.data() + (size_t)k * nc;
          for (int j = 0; j < n; ++j) if (of[j] >= 0 && of[j] < nc && L.count[of[j]]) r[of[j]] += (double)row[j];
        }
      } else if (!spans.empty()) {
        detail::accumBlock(term, n, nc, active.data() + pos, cnt, spans.data(), spans.size(), strip.data(), (size_t)nc, useAvx2);
      }
      for (int k = 0; k < cnt; ++k) {
        const int a = of[active[pos + (size_t)k]];
        double* top = c.pair.data() + (size_t)a * nc;
        const double* r = strip.data() + (size_t)k * nc;
        for (int b = 0; b < nc; ++b) {
          if (!L.count[b] || std::isnan(top[b])) continue;
          const double v = r[b] / L.count[b];
          if (std::isnan(v) || v > top[b]) top[b] = v;
        }
      }
      pos += (size_t)cnt;
    }
  }
  for (int a = 0; a < nc; ++a) {
    for (int b = a; b < nc; ++b) {
      const size_t ab = (size_t)a * nc + b, ba = (size_t)b * nc + a;
      const double x = c.pair[ab], y = c.pair[ba];
      // Each direction wins its own ties, including opposite signed zeros.
      c.pair[ab] = score(x, y);
      if (a != b) c.pair[ba] = score(y, x);
    }
    c.ptm[a] = c.pair[(size_t)a * nc + a];
    double sum = 0; int cnt = 0;
    for (int b = 0; b < nc; ++b) if (b != a && std::isfinite(c.pair[(size_t)a * nc + b])) { sum += c.pair[(size_t)a * nc + b]; ++cnt; }
    c.iptm[a] = cnt ? sum / cnt : NAN;
  }
  return c;
}

}  // namespace ptm
