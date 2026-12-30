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
  const int nc = L.nc();
  int total = 0; for (int c : L.count) total += c;
  std::vector<float> tab((size_t)std::max(nc, 1) * std::max(nc, 1) * bins, 0.f);
  for (int a = 0; a < nc; ++a)
    for (int b = 0; b < nc; ++b) {
      const double d = d0(otherChains ? total - L.count[a] : a == b ? L.count[a] : L.count[a] + L.count[b]);
      for (int k = 0; k < bins; ++k) tab[((size_t)a * nc + b) * bins + k] = (float)(1 / (1 + (double)centres[k] * centres[k] / (d * d)));
    }
  return tab;
}

// the interface term on the host off PAE logits [n x n, bins] (each pair's softmax against its chain pair's table);
// 0 where either token has no chain. The devices' kernels compute the same (af3 tmChainK, ef2 tmInterfaceK)
inline std::vector<float> interfaceTerm(const float* logits, int n, int bins, const Layout& L, const std::vector<float>& tab) {
  const int nc = L.nc();
  if (n <= 0) return {};
  std::vector<float> out((size_t)n * n, 0.f);
  if (nc <= 0) return out;
  const auto spans = detail::chainSpans(L.of.data(), n, nc);
  if (spans.empty()) return out;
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
  const int nc = L.nc();
  if (!nc) return {};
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
  const int nc = L.nc();
  if (n <= 0 || nc <= 0) return {};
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
  const int nc = L.nc();
  if (!nc) return {};
  if (n <= 0) return reduceRows(nullptr, 0, L, frame);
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
