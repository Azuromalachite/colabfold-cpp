// The linear sum assignment (`scipy.optimize.linear_sum_assignment`), as `output.js` has it.
//
// 🔴 IT DECIDES WHERE AN UNINDEXED MOTIF GOES, so a wrong answer is a plausible structure with
// the motif in the wrong place - not a crash and not a number anybody reads. That is why it is
// ported exactly rather than replaced by something greedy that agrees on easy inputs.
//
// 🔴 AND IT IS JONKER-VOLGENANT WITH POTENTIALS, NOT THE O(n^4) TEXTBOOK HUNGARIAN. The two
// agree on the optimum where it is unique and may differ where it is NOT - a tie is broken by
// the order the algorithm happens to reach it - so a different solver is a different answer on
// exactly the inputs where it matters least and is hardest to notice.
#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../featurise/simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#  undef RFD4P_ASSIGN_X86_AVX2
#  define RFD4P_ASSIGN_X86_AVX2 0
#elif !defined(RFD4P_ASSIGN_X86_AVX2)
#  define RFD4P_ASSIGN_X86_AVX2 1
#endif

#if !LF_SIMD_X86_AVX512_CAPABLE || !RFD4P_ASSIGN_X86_AVX2 || defined(__CUDACC__)
#  undef RFD4P_ASSIGN_X86_AVX512F
#  define RFD4P_ASSIGN_X86_AVX512F 0
#elif !defined(RFD4P_ASSIGN_X86_AVX512F)
#  define RFD4P_ASSIGN_X86_AVX512F 1
#endif

#if RFD4P_ASSIGN_X86_AVX2 && !defined(__CUDACC__)
#  include <immintrin.h>
#endif

namespace rfd4p {
namespace assign {

using std::vector;

struct Assignment {
  vector<int> row, col;
};

namespace detail {

// First step of each augmenting row (j0 == 0): all columns 0..nCols-1 are unused and minv starts
// at +INF, so no prior minv load, prevDelta subtraction, or used-column mask is needed.
inline void scanStep0Scalar(const double* __restrict rowPtr, double ui0, int nCols,
                            const double* __restrict vPtr, double* __restrict minvPtr,
                            int* __restrict wayPtr, double& outDelta, int& outJ1) noexcept {
  const double INF = std::numeric_limits<double>::infinity();
  double delta = INF;
  int j1 = 0;
  for (int c = 0; c < nCols; ++c) {
    const double cur = (rowPtr[c] - ui0) - vPtr[c];
    if (cur < INF) {
      minvPtr[c] = cur;
      wayPtr[c] = 0;
      if (cur < delta) {
        delta = cur;
        j1 = c + 1;
      }
    } else {
      minvPtr[c] = INF;
    }
  }
  outDelta = delta;
  outJ1 = j1;
}

// Subsequent steps (j0 > 0): fuses the previous iteration's `minv[j] -= prevDelta` for unused
// columns into the scan and finds the minimum `minv[j]` with exact ascending-column tie-breaking.
inline void scanStepNScalar(const double* __restrict rowPtr, double ui0, double prevDelta, int j0,
                            int nCols, const double* __restrict vPtr, double* __restrict minvPtr,
                            int* __restrict wayPtr, const uint64_t* __restrict unusedBits,
                            double& outDelta, int& outJ1) noexcept {
  const double INF = std::numeric_limits<double>::infinity();
  double delta = INF;
  int j1 = 0;
  // A final partial word can end at INT_MAX-1. Avoid rounding that up in int.
  const int nWords = (nCols >> 6) + ((nCols & 63) != 0);
  for (int w = 0; w < nWords; ++w) {
    uint64_t bits = unusedBits[w];
    if (bits == 0) continue;
    const int base = w << 6;
    const int end = nCols - base < 64 ? nCols : base + 64;
    if (bits == ~0ULL) {
      for (int c = base; c < end; ++c) {
        double mv = minvPtr[c] - prevDelta;
        const double cur = (rowPtr[c] - ui0) - vPtr[c];
        if (cur < mv) {
          mv = cur;
          wayPtr[c] = j0;
        }
        minvPtr[c] = mv;
        if (mv < delta) {
          delta = mv;
          j1 = c + 1;
        }
      }
    } else {
      for (int c = base; c < end; ++c, bits >>= 1) {
        if (!(bits & 1ULL)) continue;
        double mv = minvPtr[c] - prevDelta;
        const double cur = (rowPtr[c] - ui0) - vPtr[c];
        if (cur < mv) {
          mv = cur;
          wayPtr[c] = j0;
        }
        minvPtr[c] = mv;
        if (mv < delta) {
          delta = mv;
          j1 = c + 1;
        }
      }
    }
  }
  outDelta = delta;
  outJ1 = j1;
}

#if RFD4P_ASSIGN_X86_AVX2
alignas(32) inline constexpr uint64_t MASK4_LUT[16][4] = {
    {0ULL, 0ULL, 0ULL, 0ULL},         {~0ULL, 0ULL, 0ULL, 0ULL},
    {0ULL, ~0ULL, 0ULL, 0ULL},        {~0ULL, ~0ULL, 0ULL, 0ULL},
    {0ULL, 0ULL, ~0ULL, 0ULL},        {~0ULL, 0ULL, ~0ULL, 0ULL},
    {0ULL, ~0ULL, ~0ULL, 0ULL},       {~0ULL, ~0ULL, ~0ULL, 0ULL},
    {0ULL, 0ULL, 0ULL, ~0ULL},        {~0ULL, 0ULL, 0ULL, ~0ULL},
    {0ULL, ~0ULL, 0ULL, ~0ULL},       {~0ULL, ~0ULL, 0ULL, ~0ULL},
    {0ULL, 0ULL, ~0ULL, ~0ULL},       {~0ULL, 0ULL, ~0ULL, ~0ULL},
    {0ULL, ~0ULL, ~0ULL, ~0ULL},      {~0ULL, ~0ULL, ~0ULL, ~0ULL},
};

__attribute__((target("avx2"), always_inline))
inline void scanStep0Avx2(const double* __restrict rowPtr, double ui0, int nCols,
                          const double* __restrict vPtr, double* __restrict minvPtr,
                          int* __restrict wayPtr, double& outDelta, int& outJ1) noexcept {
  const double INF = std::numeric_limits<double>::infinity();
  const __m256d vUi0 = _mm256_set1_pd(ui0);
  const __m256d vInf = _mm256_set1_pd(INF);
  const __m128i vZero128 = _mm_setzero_si128();
  __m256d vBestVal = vInf;
  __m256i vBestIdx = _mm256_setzero_si256();
  __m256i vIdx = _mm256_set_epi64x(4, 3, 2, 1);
  const __m256i vStep = _mm256_set1_epi64x(4);
  int c = 0;
  for (; c < (nCols & ~3); c += 4) {
    const __m256d cur = _mm256_sub_pd(_mm256_sub_pd(_mm256_loadu_pd(rowPtr + c), vUi0),
                                      _mm256_loadu_pd(vPtr + c));
    const __m256d lt = _mm256_cmp_pd(cur, vInf, _CMP_LT_OQ);
    const __m256d mv = _mm256_blendv_pd(vInf, cur, lt);
    _mm256_storeu_pd(minvPtr + c, mv);
    const int ltMask = _mm256_movemask_pd(lt);
    if (__builtin_expect(ltMask == 0xF, 1)) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(wayPtr + c), vZero128);
    } else if (ltMask) {
      const __m128i ltLo = _mm256_castsi256_si128(_mm256_castpd_si256(lt));
      const __m128i ltHi = _mm256_extracti128_si256(_mm256_castpd_si256(lt), 1);
      const __m128i wMask = _mm_castps_si128(
          _mm_shuffle_ps(_mm_castsi128_ps(ltLo), _mm_castsi128_ps(ltHi), _MM_SHUFFLE(2, 0, 2, 0)));
      const __m128i wOld = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wayPtr + c));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(wayPtr + c),
                       _mm_blendv_epi8(wOld, vZero128, wMask));
    }
    const __m256d better = _mm256_cmp_pd(mv, vBestVal, _CMP_LT_OQ);
    vBestVal = _mm256_blendv_pd(vBestVal, mv, better);
    vBestIdx = _mm256_castpd_si256(
        _mm256_blendv_pd(_mm256_castsi256_pd(vBestIdx), _mm256_castsi256_pd(vIdx), better));
    vIdx = _mm256_add_epi64(vIdx, vStep);
  }
  alignas(32) double bVal[4];
  alignas(32) int64_t bIdx[4];
  _mm256_store_pd(bVal, vBestVal);
  _mm256_store_si256(reinterpret_cast<__m256i*>(bIdx), vBestIdx);
  double delta = INF;
  int j1 = 0;
  for (int k = 0; k < 4; ++k) {
    const double bv = bVal[k];
    const int bi = (int)bIdx[k];
    if (bv < delta || (bv == delta && bi < j1)) {
      delta = bv;
      j1 = bi;
    }
  }
  for (; c < nCols; ++c) {
    const double cur = (rowPtr[c] - ui0) - vPtr[c];
    if (cur < INF) {
      minvPtr[c] = cur;
      wayPtr[c] = 0;
      if (cur < delta) {
        delta = cur;
        j1 = c + 1;
      }
    } else {
      minvPtr[c] = INF;
    }
  }
  outDelta = delta;
  outJ1 = j1;
}

__attribute__((target("avx2"), always_inline))
inline void scanStepNAvx2(const double* __restrict rowPtr, double ui0, double prevDelta, int j0,
                          int nCols, const double* __restrict vPtr, double* __restrict minvPtr,
                          int* __restrict wayPtr, const uint64_t* __restrict unusedBits,
                          double& outDelta, int& outJ1) noexcept {
  const double INF = std::numeric_limits<double>::infinity();
  const __m256d vUi0 = _mm256_set1_pd(ui0);
  const __m256d vPrevDelta = _mm256_set1_pd(prevDelta);
  const __m128i vJ0_128 = _mm_set1_epi32(j0);
  __m256d vBestVal = _mm256_set1_pd(INF);
  __m256i vBestIdx = _mm256_setzero_si256();
  const __m256i vBaseLane = _mm256_set_epi64x(4, 3, 2, 1);
  const __m256i vStep = _mm256_set1_epi64x(4);

  const int vecEnd = nCols & ~3;
  const int fullWords = vecEnd >> 6;
  int c = 0;
  for (int w = 0; w < fullWords; ++w, c += 64) {
    const uint64_t word = unusedBits[w];
    if (word == 0) continue;
    __m256i vIdx = _mm256_add_epi64(vBaseLane, _mm256_set1_epi64x((int64_t)c));
    if (word == ~0ULL) {
      for (int off = 0; off < 64; off += 4) {
        const int col = c + off;
        const __m256d mv0 = _mm256_sub_pd(_mm256_loadu_pd(minvPtr + col), vPrevDelta);
        const __m256d cur = _mm256_sub_pd(_mm256_sub_pd(_mm256_loadu_pd(rowPtr + col), vUi0),
                                          _mm256_loadu_pd(vPtr + col));
        const __m256d lt = _mm256_cmp_pd(cur, mv0, _CMP_LT_OQ);
        const __m256d mv = _mm256_blendv_pd(mv0, cur, lt);
        _mm256_storeu_pd(minvPtr + col, mv);
        const __m128i ltLo = _mm256_castsi256_si128(_mm256_castpd_si256(lt));
        const __m128i ltHi = _mm256_extracti128_si256(_mm256_castpd_si256(lt), 1);
        const __m128i wMask = _mm_castps_si128(
            _mm_shuffle_ps(_mm_castsi128_ps(ltLo), _mm_castsi128_ps(ltHi), _MM_SHUFFLE(2, 0, 2, 0)));
        const __m128i wOld = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wayPtr + col));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(wayPtr + col),
                         _mm_blendv_epi8(wOld, vJ0_128, wMask));
        const __m256d better = _mm256_cmp_pd(mv, vBestVal, _CMP_LT_OQ);
        vBestVal = _mm256_blendv_pd(vBestVal, mv, better);
        vBestIdx = _mm256_castpd_si256(
            _mm256_blendv_pd(_mm256_castsi256_pd(vBestIdx), _mm256_castsi256_pd(vIdx), better));
        vIdx = _mm256_add_epi64(vIdx, vStep);
      }
    } else {
      for (int off = 0; off < 64; off += 4) {
        const unsigned active4 = (unsigned)((word >> off) & 0xFu);
        if (active4) {
          const int col = c + off;
          const __m256d activeMask =
              _mm256_load_pd(reinterpret_cast<const double*>(MASK4_LUT[active4]));
          const __m256d mv0 = _mm256_sub_pd(_mm256_loadu_pd(minvPtr + col), vPrevDelta);
          const __m256d cur = _mm256_sub_pd(_mm256_sub_pd(_mm256_loadu_pd(rowPtr + col), vUi0),
                                            _mm256_loadu_pd(vPtr + col));
          const __m256d lt = _mm256_and_pd(_mm256_cmp_pd(cur, mv0, _CMP_LT_OQ), activeMask);
          const __m256d mv = _mm256_blendv_pd(mv0, cur, lt);
          _mm256_storeu_pd(minvPtr + col, mv);
          const __m128i ltLo = _mm256_castsi256_si128(_mm256_castpd_si256(lt));
          const __m128i ltHi = _mm256_extracti128_si256(_mm256_castpd_si256(lt), 1);
          const __m128i wMask = _mm_castps_si128(
              _mm_shuffle_ps(_mm_castsi128_ps(ltLo), _mm_castsi128_ps(ltHi), _MM_SHUFFLE(2, 0, 2, 0)));
          const __m128i wOld = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wayPtr + col));
          _mm_storeu_si128(reinterpret_cast<__m128i*>(wayPtr + col),
                           _mm_blendv_epi8(wOld, vJ0_128, wMask));
          const __m256d better =
              _mm256_and_pd(_mm256_cmp_pd(mv, vBestVal, _CMP_LT_OQ), activeMask);
          vBestVal = _mm256_blendv_pd(vBestVal, mv, better);
          vBestIdx = _mm256_castpd_si256(
              _mm256_blendv_pd(_mm256_castsi256_pd(vBestIdx), _mm256_castsi256_pd(vIdx), better));
        }
        vIdx = _mm256_add_epi64(vIdx, vStep);
      }
    }
  }
  if (c < vecEnd) {
    const uint64_t word = unusedBits[fullWords];
    if (word != 0) {
      __m256i vIdx = _mm256_add_epi64(vBaseLane, _mm256_set1_epi64x((int64_t)c));
      for (int off = 0; c + off < vecEnd; off += 4) {
        const unsigned active4 = (unsigned)((word >> off) & 0xFu);
        if (active4) {
          const int col = c + off;
          const __m256d activeMask =
              _mm256_load_pd(reinterpret_cast<const double*>(MASK4_LUT[active4]));
          const __m256d mv0 = _mm256_sub_pd(_mm256_loadu_pd(minvPtr + col), vPrevDelta);
          const __m256d cur = _mm256_sub_pd(_mm256_sub_pd(_mm256_loadu_pd(rowPtr + col), vUi0),
                                            _mm256_loadu_pd(vPtr + col));
          const __m256d lt = _mm256_and_pd(_mm256_cmp_pd(cur, mv0, _CMP_LT_OQ), activeMask);
          const __m256d mv = _mm256_blendv_pd(mv0, cur, lt);
          _mm256_storeu_pd(minvPtr + col, mv);
          const __m128i ltLo = _mm256_castsi256_si128(_mm256_castpd_si256(lt));
          const __m128i ltHi = _mm256_extracti128_si256(_mm256_castpd_si256(lt), 1);
          const __m128i wMask = _mm_castps_si128(
              _mm_shuffle_ps(_mm_castsi128_ps(ltLo), _mm_castsi128_ps(ltHi), _MM_SHUFFLE(2, 0, 2, 0)));
          const __m128i wOld = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wayPtr + col));
          _mm_storeu_si128(reinterpret_cast<__m128i*>(wayPtr + col),
                           _mm_blendv_epi8(wOld, vJ0_128, wMask));
          const __m256d better =
              _mm256_and_pd(_mm256_cmp_pd(mv, vBestVal, _CMP_LT_OQ), activeMask);
          vBestVal = _mm256_blendv_pd(vBestVal, mv, better);
          vBestIdx = _mm256_castpd_si256(
              _mm256_blendv_pd(_mm256_castsi256_pd(vBestIdx), _mm256_castsi256_pd(vIdx), better));
        }
        vIdx = _mm256_add_epi64(vIdx, vStep);
      }
    }
  }
  alignas(32) double bVal[4];
  alignas(32) int64_t bIdx[4];
  _mm256_store_pd(bVal, vBestVal);
  _mm256_store_si256(reinterpret_cast<__m256i*>(bIdx), vBestIdx);
  double delta = INF;
  int j1 = 0;
  for (int k = 0; k < 4; ++k) {
    const double bv = bVal[k];
    const int bi = (int)bIdx[k];
    if (bv < delta || (bv == delta && bi < j1)) {
      delta = bv;
      j1 = bi;
    }
  }
  if (vecEnd < nCols) {
    uint64_t tailBits = unusedBits[vecEnd >> 6] >> (vecEnd & 63);
    for (int col = vecEnd; col < nCols; ++col, tailBits >>= 1) {
      if (!(tailBits & 1ULL)) continue;
      double mv = minvPtr[col] - prevDelta;
      const double cur = (rowPtr[col] - ui0) - vPtr[col];
      if (cur < mv) {
        mv = cur;
        wayPtr[col] = j0;
      }
      minvPtr[col] = mv;
      if (mv < delta) {
        delta = mv;
        j1 = col + 1;
      }
    }
  }
  outDelta = delta;
  outJ1 = j1;
}

__attribute__((target("avx2"), noinline))
inline void solveAvx2(const double* __restrict cMat, int nRows, int nCols,
                      double* __restrict uPtr, double* __restrict vPtr, double* __restrict minvPtr,
                      int* __restrict pPtr, int* __restrict wayPtr, int* __restrict usedColsPtr,
                      int* __restrict usedRowsPtr, uint64_t* __restrict bitsPtr) noexcept {
  for (int i = 1; i <= nRows; ++i) {
    pPtr[0] = i;
    double delta = 0.0;
    int j1 = 0;
    scanStep0Avx2(cMat + (size_t)(i - 1) * (size_t)nCols, uPtr[i], nCols, vPtr, minvPtr, wayPtr,
                  delta, j1);
    uPtr[i] += delta;
    int j0 = j1;
    int nUsed = 0;
    double prevDelta = delta;
    while (j0 > 0 && pPtr[j0] != 0) {
      const int c0 = j0 - 1;
      const int i0 = pPtr[j0];
      usedColsPtr[nUsed] = c0;
      usedRowsPtr[nUsed] = i0;
      ++nUsed;
      bitsPtr[(size_t)c0 >> 6] &= ~(1ULL << (c0 & 63));
      scanStepNAvx2(cMat + (size_t)(i0 - 1) * (size_t)nCols, uPtr[i0], prevDelta, j0, nCols, vPtr,
                    minvPtr, wayPtr, bitsPtr, delta, j1);
      uPtr[i] += delta;
      for (int k = 0; k < nUsed; ++k) {
        uPtr[usedRowsPtr[k]] += delta;
        vPtr[usedColsPtr[k]] -= delta;
      }
      prevDelta = delta;
      j0 = j1;
    }
    for (int k = 0; k < nUsed; ++k) {
      const int c0 = usedColsPtr[k];
      bitsPtr[(size_t)c0 >> 6] |= (1ULL << (c0 & 63));
    }
    while (j0 != 0) {
      const int jPrev = wayPtr[j0 - 1];
      pPtr[j0] = pPtr[jPrev];
      j0 = jPrev;
    }
  }
}
#endif

#if RFD4P_ASSIGN_X86_AVX512F
__attribute__((target("avx512f"), always_inline))
inline void scanStep0Avx512F(const double* __restrict rowPtr, double ui0, int nCols,
                             const double* __restrict vPtr, double* __restrict minvPtr,
                             int* __restrict wayPtr, double& outDelta, int& outJ1) noexcept {
  const double INF = std::numeric_limits<double>::infinity();
  const __m512d vUi0 = _mm512_set1_pd(ui0);
  const __m512d vInf = _mm512_set1_pd(INF);
  const __m512i vZero = _mm512_setzero_si512();
  const __m256i vZero256 = _mm256_setzero_si256();
  __m512d vBestVal = vInf;
  __m512i vBestIdx = _mm512_setzero_si512();
  __m512i vIdx = _mm512_set_epi64(8, 7, 6, 5, 4, 3, 2, 1);
  const __m512i vStep = _mm512_set1_epi64(8);
  int c = 0;
  for (; c < (nCols & ~7); c += 8) {
    const __m512d cur = _mm512_sub_pd(_mm512_sub_pd(_mm512_loadu_pd(rowPtr + c), vUi0),
                                      _mm512_loadu_pd(vPtr + c));
    const __mmask8 lt = _mm512_cmp_pd_mask(cur, vInf, _CMP_LT_OQ);
    const __m512d mv = _mm512_mask_mov_pd(vInf, lt, cur);
    _mm512_storeu_pd(minvPtr + c, mv);
    if (__builtin_expect(lt == (__mmask8)0xFFu, 1)) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(wayPtr + c), vZero256);
    } else if (lt) {
      _mm512_mask_cvtepi64_storeu_epi32(wayPtr + c, lt, vZero);
    }
    const __mmask8 better = _mm512_cmp_pd_mask(mv, vBestVal, _CMP_LT_OQ);
    vBestVal = _mm512_mask_mov_pd(vBestVal, better, mv);
    vBestIdx = _mm512_mask_mov_epi64(vBestIdx, better, vIdx);
    vIdx = _mm512_add_epi64(vIdx, vStep);
  }
  alignas(64) double bVal[8];
  alignas(64) int64_t bIdx[8];
  _mm512_store_pd(bVal, vBestVal);
  _mm512_store_si512(bIdx, vBestIdx);
  double delta = INF;
  int j1 = 0;
  for (int k = 0; k < 8; ++k) {
    const double bv = bVal[k];
    const int bi = (int)bIdx[k];
    if (bv < delta || (bv == delta && bi < j1)) {
      delta = bv;
      j1 = bi;
    }
  }
  for (; c < nCols; ++c) {
    const double cur = (rowPtr[c] - ui0) - vPtr[c];
    if (cur < INF) {
      minvPtr[c] = cur;
      wayPtr[c] = 0;
      if (cur < delta) {
        delta = cur;
        j1 = c + 1;
      }
    } else {
      minvPtr[c] = INF;
    }
  }
  outDelta = delta;
  outJ1 = j1;
}

__attribute__((target("avx512f"), always_inline))
inline void scanStepNAvx512F(const double* __restrict rowPtr, double ui0, double prevDelta, int j0,
                             int nCols, const double* __restrict vPtr, double* __restrict minvPtr,
                             int* __restrict wayPtr, const uint64_t* __restrict unusedBits,
                             double& outDelta, int& outJ1) noexcept {
  const double INF = std::numeric_limits<double>::infinity();
  const __m512d vUi0 = _mm512_set1_pd(ui0);
  const __m512d vPrevDelta = _mm512_set1_pd(prevDelta);
  const __m512i vJ0 = _mm512_set1_epi64((int64_t)j0);
  __m512d vBestVal = _mm512_set1_pd(INF);
  __m512i vBestIdx = _mm512_setzero_si512();
  const __m512i vBaseLane = _mm512_set_epi64(8, 7, 6, 5, 4, 3, 2, 1);
  const __m512i vStep = _mm512_set1_epi64(8);

  const int vecEnd = nCols & ~7;
  const int fullWords = vecEnd >> 6;
  int c = 0;
  for (int w = 0; w < fullWords; ++w, c += 64) {
    const uint64_t word = unusedBits[w];
    if (word == 0) continue;
    __m512i vIdx = _mm512_add_epi64(vBaseLane, _mm512_set1_epi64((int64_t)c));
    if (word == ~0ULL) {
      for (int off = 0; off < 64; off += 8) {
        const int col = c + off;
        const __m512d mv0 = _mm512_sub_pd(_mm512_loadu_pd(minvPtr + col), vPrevDelta);
        const __m512d cur = _mm512_sub_pd(_mm512_sub_pd(_mm512_loadu_pd(rowPtr + col), vUi0),
                                          _mm512_loadu_pd(vPtr + col));
        const __mmask8 lt = _mm512_cmp_pd_mask(cur, mv0, _CMP_LT_OQ);
        const __m512d mv = _mm512_mask_mov_pd(mv0, lt, cur);
        _mm512_storeu_pd(minvPtr + col, mv);
        _mm512_mask_cvtepi64_storeu_epi32(wayPtr + col, lt, vJ0);
        const __mmask8 better = _mm512_cmp_pd_mask(mv, vBestVal, _CMP_LT_OQ);
        vBestVal = _mm512_mask_mov_pd(vBestVal, better, mv);
        vBestIdx = _mm512_mask_mov_epi64(vBestIdx, better, vIdx);
        vIdx = _mm512_add_epi64(vIdx, vStep);
      }
    } else {
      for (int off = 0; off < 64; off += 8) {
        const __mmask8 active = (__mmask8)(word >> off);
        if (active) {
          const int col = c + off;
          const __m512d mv0 = _mm512_sub_pd(_mm512_loadu_pd(minvPtr + col), vPrevDelta);
          const __m512d cur = _mm512_sub_pd(_mm512_sub_pd(_mm512_loadu_pd(rowPtr + col), vUi0),
                                            _mm512_loadu_pd(vPtr + col));
          const __mmask8 lt = _mm512_mask_cmp_pd_mask(active, cur, mv0, _CMP_LT_OQ);
          const __m512d mv = _mm512_mask_mov_pd(mv0, lt, cur);
          _mm512_storeu_pd(minvPtr + col, mv);
          _mm512_mask_cvtepi64_storeu_epi32(wayPtr + col, lt, vJ0);
          const __mmask8 better = _mm512_mask_cmp_pd_mask(active, mv, vBestVal, _CMP_LT_OQ);
          vBestVal = _mm512_mask_mov_pd(vBestVal, better, mv);
          vBestIdx = _mm512_mask_mov_epi64(vBestIdx, better, vIdx);
        }
        vIdx = _mm512_add_epi64(vIdx, vStep);
      }
    }
  }
  if (c < vecEnd) {
    const uint64_t word = unusedBits[fullWords];
    if (word != 0) {
      __m512i vIdx = _mm512_add_epi64(vBaseLane, _mm512_set1_epi64((int64_t)c));
      for (int off = 0; c + off < vecEnd; off += 8) {
        const __mmask8 active = (__mmask8)(word >> off);
        if (active) {
          const int col = c + off;
          const __m512d mv0 = _mm512_sub_pd(_mm512_loadu_pd(minvPtr + col), vPrevDelta);
          const __m512d cur = _mm512_sub_pd(_mm512_sub_pd(_mm512_loadu_pd(rowPtr + col), vUi0),
                                            _mm512_loadu_pd(vPtr + col));
          const __mmask8 lt = _mm512_mask_cmp_pd_mask(active, cur, mv0, _CMP_LT_OQ);
          const __m512d mv = _mm512_mask_mov_pd(mv0, lt, cur);
          _mm512_storeu_pd(minvPtr + col, mv);
          _mm512_mask_cvtepi64_storeu_epi32(wayPtr + col, lt, vJ0);
          const __mmask8 better = _mm512_mask_cmp_pd_mask(active, mv, vBestVal, _CMP_LT_OQ);
          vBestVal = _mm512_mask_mov_pd(vBestVal, better, mv);
          vBestIdx = _mm512_mask_mov_epi64(vBestIdx, better, vIdx);
        }
        vIdx = _mm512_add_epi64(vIdx, vStep);
      }
    }
  }
  alignas(64) double bVal[8];
  alignas(64) int64_t bIdx[8];
  _mm512_store_pd(bVal, vBestVal);
  _mm512_store_si512(bIdx, vBestIdx);
  double delta = INF;
  int j1 = 0;
  for (int k = 0; k < 8; ++k) {
    const double bv = bVal[k];
    const int bi = (int)bIdx[k];
    if (bv < delta || (bv == delta && bi < j1)) {
      delta = bv;
      j1 = bi;
    }
  }
  if (vecEnd < nCols) {
    uint64_t tailBits = unusedBits[vecEnd >> 6] >> (vecEnd & 63);
    for (int col = vecEnd; col < nCols; ++col, tailBits >>= 1) {
      if (!(tailBits & 1ULL)) continue;
      double mv = minvPtr[col] - prevDelta;
      const double cur = (rowPtr[col] - ui0) - vPtr[col];
      if (cur < mv) {
        mv = cur;
        wayPtr[col] = j0;
      }
      minvPtr[col] = mv;
      if (mv < delta) {
        delta = mv;
        j1 = col + 1;
      }
    }
  }
  outDelta = delta;
  outJ1 = j1;
}

__attribute__((target("avx512f"), noinline))
inline void solveAvx512F(const double* __restrict cMat, int nRows, int nCols,
                         double* __restrict uPtr, double* __restrict vPtr,
                         double* __restrict minvPtr, int* __restrict pPtr, int* __restrict wayPtr,
                         int* __restrict usedColsPtr, int* __restrict usedRowsPtr,
                         uint64_t* __restrict bitsPtr) noexcept {
  for (int i = 1; i <= nRows; ++i) {
    pPtr[0] = i;
    double delta = 0.0;
    int j1 = 0;
    scanStep0Avx512F(cMat + (size_t)(i - 1) * (size_t)nCols, uPtr[i], nCols, vPtr, minvPtr, wayPtr,
                     delta, j1);
    uPtr[i] += delta;
    int j0 = j1;
    int nUsed = 0;
    double prevDelta = delta;
    while (j0 > 0 && pPtr[j0] != 0) {
      const int c0 = j0 - 1;
      const int i0 = pPtr[j0];
      usedColsPtr[nUsed] = c0;
      usedRowsPtr[nUsed] = i0;
      ++nUsed;
      bitsPtr[(size_t)c0 >> 6] &= ~(1ULL << (c0 & 63));
      scanStepNAvx512F(cMat + (size_t)(i0 - 1) * (size_t)nCols, uPtr[i0], prevDelta, j0, nCols,
                       vPtr, minvPtr, wayPtr, bitsPtr, delta, j1);
      uPtr[i] += delta;
      for (int k = 0; k < nUsed; ++k) {
        uPtr[usedRowsPtr[k]] += delta;
        vPtr[usedColsPtr[k]] -= delta;
      }
      prevDelta = delta;
      j0 = j1;
    }
    for (int k = 0; k < nUsed; ++k) {
      const int c0 = usedColsPtr[k];
      bitsPtr[(size_t)c0 >> 6] |= (1ULL << (c0 & 63));
    }
    while (j0 != 0) {
      const int jPrev = wayPtr[j0 - 1];
      pPtr[j0] = pPtr[jPrev];
      j0 = jPrev;
    }
  }
}
#endif

inline void solveScalar(const double* __restrict cMat, int nRows, int nCols,
                        double* __restrict uPtr, double* __restrict vPtr,
                        double* __restrict minvPtr, int* __restrict pPtr, int* __restrict wayPtr,
                        int* __restrict usedColsPtr, int* __restrict usedRowsPtr,
                        uint64_t* __restrict bitsPtr) noexcept {
  for (int i = 1; i <= nRows; ++i) {
    pPtr[0] = i;
    double delta = 0.0;
    int j1 = 0;
    scanStep0Scalar(cMat + (size_t)(i - 1) * (size_t)nCols, uPtr[i], nCols, vPtr, minvPtr, wayPtr,
                    delta, j1);
    uPtr[i] += delta;
    int j0 = j1;
    int nUsed = 0;
    double prevDelta = delta;
    while (j0 > 0 && pPtr[j0] != 0) {
      const int c0 = j0 - 1;
      const int i0 = pPtr[j0];
      usedColsPtr[nUsed] = c0;
      usedRowsPtr[nUsed] = i0;
      ++nUsed;
      bitsPtr[(size_t)c0 >> 6] &= ~(1ULL << (c0 & 63));
      scanStepNScalar(cMat + (size_t)(i0 - 1) * (size_t)nCols, uPtr[i0], prevDelta, j0, nCols, vPtr,
                      minvPtr, wayPtr, bitsPtr, delta, j1);
      uPtr[i] += delta;
      for (int k = 0; k < nUsed; ++k) {
        uPtr[usedRowsPtr[k]] += delta;
        vPtr[usedColsPtr[k]] -= delta;
      }
      prevDelta = delta;
      j0 = j1;
    }
    for (int k = 0; k < nUsed; ++k) {
      const int c0 = usedColsPtr[k];
      bitsPtr[(size_t)c0 >> 6] |= (1ULL << (c0 & 63));
    }
    while (j0 != 0) {
      const int jPrev = wayPtr[j0 - 1];
      pPtr[j0] = pPtr[jPrev];
      j0 = jPrev;
    }
  }
}

}  // namespace detail

/**
 * The minimum-cost assignment of `nRows` rows to `nCols` columns, row-major cost.
 *
 * 🔴 A NON-FINITE COST BECOMES A LARGE FINITE PENALTY rather than an infinity, because the dual
 * potentials have to stay finite for the algorithm to terminate - and the caller then checks
 * whether the chosen cell was one of them. Leaving infinities in makes `delta` infinite and the
 * potentials NaN, which fails silently as an arbitrary assignment.
 */
inline Assignment minimize(const vector<double>& cost, int nRows, int nCols) {
  Assignment out;
  if (nRows <= 0 || nCols <= 0) return out;
  if (nRows == INT_MAX || nCols == INT_MAX || (size_t)nCols > SIZE_MAX / (size_t)nRows) {
    throw std::invalid_argument("rfd4p::assign::minimize: dimensions overflow");
  }
  const size_t total = (size_t)nRows * (size_t)nCols;
  if (cost.size() < total) {
    throw std::invalid_argument("rfd4p::assign::minimize: cost buffer smaller than nRows * nCols");
  }
  // 🔴 MORE ROWS THAN COLUMNS IS SOLVED TRANSPOSED, AND THAT HALF IS LOAD-BEARING: the loop
  // below assumes every row can be matched, and without the transpose it does not TERMINATE -
  // the augmenting walk never reaches an unmatched column. (The sort afterwards keeps the pairs
  // in row order; measured, removing it changed nothing on any shape tried, so it is the
  // reference's shape rather than a rule.)
  if (nRows > nCols) {
    vector<double> t(total);
    for (int r = 0; r < nRows; ++r) {
      for (int c = 0; c < nCols; ++c) t[(size_t)c * (size_t)nRows + (size_t)r] = cost[(size_t)r * (size_t)nCols + (size_t)c];
    }
    const Assignment flipped = minimize(t, nCols, nRows);
    vector<std::pair<int, int>> pairs;
    pairs.reserve(flipped.row.size());
    for (size_t k = 0; k < flipped.row.size(); ++k) {
      pairs.push_back({flipped.col[k], flipped.row[k]});
    }
    std::sort(pairs.begin(), pairs.end());
    out.row.reserve(pairs.size());
    out.col.reserve(pairs.size());
    for (const auto& [r, c] : pairs) { out.row.push_back(r); out.col.push_back(c); }
    return out;
  }

  double maxFinite = 0.0;
  bool allFinite = true;
  const double* const costData = cost.data();
  for (size_t i = 0; i < total; ++i) {
    const double val = costData[i];
    if (std::isfinite(val)) {
      const double a = std::fabs(val);
      if (a > maxFinite) maxFinite = a;
    } else {
      allFinite = false;
    }
  }
  double scale = 1.0;
  double infPenalty = (maxFinite + 1.0) * ((double)nRows + 1.0) * 1e6;
  if (!std::isfinite(infPenalty) || infPenalty > 1e300) {
    scale = maxFinite > 0.0 ? (1.0 / maxFinite) : 1.0;
    infPenalty = 2.0 * ((double)nRows + 1.0) * 1e6;
  }

  // Hoist `isfinite(raw) ? raw * scale : infPenalty` out of the O(nRows^2 * nCols) loop.
  // When all entries are finite and scale == 1.0, IEEE-754 `raw * 1.0` is bit-identical to `raw`
  // in every rounding mode, so read directly from `cost.data()` with zero copy.
  vector<double> sanitized;
  const double* cMat = costData;
  if (!allFinite || scale != 1.0) {
    sanitized.resize(total);
    double* const sData = sanitized.data();
    for (size_t i = 0; i < total; ++i) {
      const double raw = costData[i];
      sData[i] = std::isfinite(raw) ? (raw * scale) : infPenalty;
    }
    cMat = sData;
  }

  vector<double> u((size_t)nRows + 1, 0.0);
  vector<double> v((size_t)nCols, 0.0);
  vector<double> minv((size_t)nCols, 0.0);
  vector<int> p((size_t)nCols + 1, 0);
  vector<int> way((size_t)nCols, 0);
  vector<int> usedCols0((size_t)nRows, 0);
  vector<int> usedRows((size_t)nRows, 0);
  const size_t nWords = ((size_t)nCols + 63u) >> 6;
  vector<uint64_t> unusedBits(nWords, ~0ULL);
  const int remBits = nCols & 63;
  if (remBits != 0) unusedBits.back() = (1ULL << remBits) - 1ULL;

  double* const uPtr = u.data();
  double* const vPtr = v.data();
  double* const minvPtr = minv.data();
  int* const pPtr = p.data();
  int* const wayPtr = way.data();
  int* const usedColsPtr = usedCols0.data();
  int* const usedRowsPtr = usedRows.data();
  uint64_t* const bitsPtr = unusedBits.data();

#if RFD4P_ASSIGN_X86_AVX512F
  if (nCols >= 8 && lf::detail::hasAvx512F()) {
    detail::solveAvx512F(cMat, nRows, nCols, uPtr, vPtr, minvPtr, pPtr, wayPtr, usedColsPtr,
                         usedRowsPtr, bitsPtr);
  } else
#endif
#if RFD4P_ASSIGN_X86_AVX2
  if (nCols >= 4 && lf::detail::hasAvx2()) {
    detail::solveAvx2(cMat, nRows, nCols, uPtr, vPtr, minvPtr, pPtr, wayPtr, usedColsPtr,
                      usedRowsPtr, bitsPtr);
  } else
#endif
  {
    detail::solveScalar(cMat, nRows, nCols, uPtr, vPtr, minvPtr, pPtr, wayPtr, usedColsPtr,
                        usedRowsPtr, bitsPtr);
  }

  out.row.resize(nRows);
  out.col.assign(nRows, 0);
  for (int r = 0; r < nRows; ++r) out.row[r] = r;
  for (int j = 1; j <= nCols; ++j) {
    if (pPtr[j] > 0) out.col[pPtr[j] - 1] = j - 1;
  }
  return out;
}

/**
 * The maximum-score assignment.
 *
 * It subtracts from the maximum rather than negating, which is the reference's own
 * transformation. Measured: negating instead is INERT - adding a constant to every cost cannot
 * move the optimum - so this is the reference's shape and not a rule, and it is written down
 * that way rather than as a 🔴 nobody can falsify. What does matter is that a non-finite score
 * stays non-finite here instead of becoming a very negative number the solver would choose.
 */
inline Assignment maximize(const vector<double>& score, int nRows, int nCols) {
  if (nRows <= 0 || nCols <= 0) return {};
  if (nRows == INT_MAX || nCols == INT_MAX || (size_t)nCols > SIZE_MAX / (size_t)nRows) {
    throw std::invalid_argument("rfd4p::assign::maximize: dimensions overflow");
  }
  const size_t total = (size_t)nRows * (size_t)nCols;
  if (score.size() < total) {
    throw std::invalid_argument("rfd4p::assign::maximize: score buffer smaller than nRows * nCols");
  }
  double maxVal = -std::numeric_limits<double>::infinity();
  double minVal = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < total; ++i) {
    const double v = score[i];
    if (!std::isfinite(v)) continue;
    if (v > maxVal) maxVal = v;
    if (v < minVal) minVal = v;
  }
  if (!std::isfinite(maxVal)) maxVal = minVal = 0.0;
  // Preserve 0-ULP identical `maxVal - score[i]` when finite; scale by 0.5 only if `maxVal - minVal` overflows double.
  const bool halfScale = !std::isfinite(maxVal - minVal);
  vector<double> cost(total);
  for (size_t i = 0; i < total; ++i) {
    const double s = score[i];
    cost[i] = std::isfinite(s) ? (halfScale ? (0.5 * maxVal - 0.5 * s) : (maxVal - s))
                               : std::numeric_limits<double>::infinity();
  }
  return minimize(cost, nRows, nCols);
}

}  // namespace assign
}  // namespace rfd4p
