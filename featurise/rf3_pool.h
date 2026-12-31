// RoseTTAFold3's MSA as atomworks 2.2.1 builds it (af3-any-model's model_features._rf3_msa, held there to atomworks'
// own batch), and its residue_is_paired a cell. The port read AlphaFold 3's pool with its own profile rule and left the
// is_paired column zero but for the query - so every species-paired row of a heteromer read 0.
//
//   one a3m per protein or RNA ENTITY (its paired rows, then its unpaired rows without the query): parse_a3m keeps the first
//     10,000, no deduplication. Paired row r is keyed 900000+r - ColabFold's MMseqs2 pairing, row r one organism in
//     every chain - and an unpaired row pairs nothing: a header's `TaxID=N` is not read (every model here takes
//     ColabFold's pairs as given, 2026-12-05)
//   several entities: join_multiple_msas_by_tax_id(dense=True), left to right - each join keeps the rows whose TaxIDs
//     both sides share, ordered by (is the query's TaxID, the TaxID as a string, identity to the query) all
//     descending (ties in reverse row order: a reversed lexsort), the k-th copy of a TaxID with the other side's k-th;
//     the rows paired in any join first, then each entity's never-paired rows - less those all gap in its own columns
//     - stacked side by side, padded (gap, `padded`) to the deepest entity
//   residue_is_paired: the whole query row once any chain has an alignment, and a paired row's own unpadded residues
//   the profile and the insertion mean (raw counts) over the unpadded cells only; every row's mask on (padding is not
//     masked, only left out of the two means); an atomised residue reads no alignment
#pragma once
#include "feat_parts.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "featurise.h"
#include "chai_pool.h"
#include "jsmath.h"
#include "msa.h"
#include "simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_RF3_X86_AVX2
#define LF_RF3_X86_AVX2 0
#elif !defined(LF_RF3_X86_AVX2)
#define LF_RF3_X86_AVX2 1
#endif
#if !LF_SIMD_X86_AVX512_CAPABLE || defined(__CUDACC__)
#undef LF_RF3_X86_AVX512
#define LF_RF3_X86_AVX512 0
#elif !defined(LF_RF3_X86_AVX512)
#define LF_RF3_X86_AVX512 1
#endif
#if (LF_RF3_X86_AVX2 || LF_RF3_X86_AVX512) && !defined(__CUDACC__)
#include <immintrin.h>
#endif
#if !(defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && \
      (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && \
      (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#undef LF_RF3_ARM_NEON
#define LF_RF3_ARM_NEON 0
#elif !defined(LF_RF3_ARM_NEON)
#define LF_RF3_ARM_NEON 1
#endif
#if LF_RF3_ARM_NEON
#include <arm_neon.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace lf {

struct Rf3Msa {
  int rows = 0, width = 0;
  std::vector<int> msa, ins;          // rows x width
  std::vector<char> padded;           // rows x width
  std::vector<std::string> tax;       // rows
  std::vector<char> anyPaired;        // rows (a join's)
  std::vector<char> isPaired;         // rows x width (the dense result's)
};

namespace rf3_detail {

inline int rf3Ctz32(uint32_t x) noexcept {
#if defined(_MSC_VER)
  unsigned long idx = 0;
  _BitScanForward(&idx, x);
  return (int)idx;
#else
  return __builtin_ctz(x);
#endif
}

inline int rf3Ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long idx = 0;
  _BitScanForward64(&idx, x);
  return (int)idx;
#elif defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx = 0;
  if (_BitScanForward(&idx, (uint32_t)x)) return (int)idx;
  _BitScanForward(&idx, (uint32_t)(x >> 32));
  return (int)idx + 32;
#else
  return __builtin_ctzll(x);
#endif
}

inline const std::array<int8_t, 256>& protLut() {
  static const std::array<int8_t, 256> t = [] {
    std::array<int8_t, 256> a;
    a.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) a[c] = 20;
    const char* PROTEIN = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) a[(unsigned char)PROTEIN[i]] = (int8_t)i;
    a[(unsigned char)'-'] = (int8_t)MSA_GAP;
    return a;
  }();
  return t;
}

inline const std::array<int8_t, 256>& rnaLut() {
  static const std::array<int8_t, 256> t = [] {
    std::array<int8_t, 256> a;
    a.fill(-1);
    for (int i = 0; i < 256; ++i) {
      int code = nucleicMsaCode("rna", (char)i == 'T' ? 'U' : (char)i);
      if (code >= 0) a[i] = (int8_t)code;
    }
    return a;
  }();
  return t;
}

inline int measureWidth(const char* s, const char* e, const std::array<int8_t, 256>& pLut) {
  int w = 0;
  for (const char* p = s; p < e; ++p) {
    if (pLut[(unsigned char)*p] >= 0) ++w;
  }
  return w;
}

#if LF_RF3_X86_AVX2
inline bool rf3HasAvx2() noexcept { return lf::detail::hasAvx2(); }

__attribute__((target("avx2")))
inline bool parseProtRowAvx2(const char* p, const char* e, const std::array<int8_t, 256>& pLut,
                             int8_t* mRow, uint8_t* iRow, int curW, int& outCol,
                             bool& rowHasIns, bool lazyIns) noexcept {
  // Exact rf3_detail::protLut() mapping for 'A'..'Z' (ARNDCQEGHILKMFPSTWYV -> 0..19, others -> 20) and '-' -> MSA_GAP.
  const __m256i vLutLo = _mm256_setr_epi8(
      0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14,
      0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14);
  const __m256i vLutHi = _mm256_setr_epi8(
      5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20, 20,
      5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20, 20);
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vGap = _mm256_set1_epi8((char)MSA_GAP);
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m256i vZero = _mm256_setzero_si256();
  bool writeIns = !lazyIns;
  int col = 0, lower = 0;
  while (p < e) {
    if (lower == 0) {
      bool hitBad = false;
      while (e - p >= 32 && curW - col >= 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
        const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
        const uint32_t validMask = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(isUp, isDash));
        const __m256i idx = _mm256_sub_epi8(v, vA);
        const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
        const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
        const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
        const __m256i res = _mm256_blendv_epi8(_mm256_blendv_epi8(loRes, hiRes, isHi), vGap, isDash);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(mRow + col), res);
        if (writeIns) _mm256_storeu_si256(reinterpret_cast<__m256i*>(iRow + col), vZero);
        if (validMask == 0xFFFFFFFFu) {
          col += 32;
          p += 32;
          continue;
        }
        const int k = rf3Ctz32(~validMask);
        col += k;
        p += k;
        hitBad = true;
        break;
      }
      if (p >= e) break;
      if (!hitBad) {
        while (e - p >= 8 && curW - col >= 8) {
          const int8_t c0 = pLut[(unsigned char)p[0]];
          const int8_t c1 = pLut[(unsigned char)p[1]];
          const int8_t c2 = pLut[(unsigned char)p[2]];
          const int8_t c3 = pLut[(unsigned char)p[3]];
          const int8_t c4 = pLut[(unsigned char)p[4]];
          const int8_t c5 = pLut[(unsigned char)p[5]];
          const int8_t c6 = pLut[(unsigned char)p[6]];
          const int8_t c7 = pLut[(unsigned char)p[7]];
          if ((c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7) < 0) break;
          mRow[col + 0] = c0; mRow[col + 1] = c1; mRow[col + 2] = c2; mRow[col + 3] = c3;
          mRow[col + 4] = c4; mRow[col + 5] = c5; mRow[col + 6] = c6; mRow[col + 7] = c7;
          if (writeIns) { uint64_t z = 0; std::memcpy(iRow + col, &z, 8); }
          col += 8;
          p += 8;
        }
        if (p >= e) break;
      }
    }
    const unsigned char ch = (unsigned char)*p++;
    const int8_t pcode = pLut[ch];
    if (pcode >= 0) {
      if (col >= curW) { outCol = col + 1; return false; }
      mRow[col] = pcode;
      if (lower > 0) {
        if (!writeIns) { if (col > 0) std::memset(iRow, 0, (size_t)col); writeIns = true; }
        rowHasIns = true;
        iRow[col] = (uint8_t)(lower < 255 ? lower : 255);
        lower = 0;
      } else if (writeIns) {
        iRow[col] = 0;
      }
      ++col;
    } else if ((unsigned)(ch - 'a') < 26u) {
      ++lower;
      while (p < e && (unsigned)((unsigned char)*p - 'a') < 26u) { ++lower; ++p; }
    }
  }
  outCol = col;
  return true;
}

__attribute__((target("avx2")))
inline void packRf3RunAvx2(int* dst, const int8_t* mSrc, const uint8_t* iSrc, size_t n, int flags) noexcept {
  const __m256i vFlags = _mm256_set1_epi32(flags);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m128i m16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mSrc + k));
    const __m128i d16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iSrc + k));
    const __m256i r0 = _mm256_or_si256(_mm256_or_si256(_mm256_cvtepu8_epi32(m16),
        _mm256_slli_epi32(_mm256_cvtepu8_epi32(d16), 8)), vFlags);
    const __m256i r1 = _mm256_or_si256(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(m16, 8)),
        _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(d16, 8)), 8)), vFlags);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), r0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k + 8), r1);
  }
  for (; k + 8 <= n; k += 8) {
    const __m256i vM = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mSrc + k)));
    const __m256i vD = _mm256_slli_epi32(
        _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(iSrc + k))), 8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_or_si256(_mm256_or_si256(vM, vD), vFlags));
  }
  for (; k < n; ++k) dst[k] = ((int)(uint8_t)mSrc[k]) | ((int)iSrc[k] << 8) | flags;
}

__attribute__((target("avx2")))
inline void packRf3NoInsAvx2(int* dst, const int8_t* mSrc, size_t n, int flags) noexcept {
  const __m256i vFlags = _mm256_set1_epi32(flags);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m128i m16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mSrc + k));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k),
                        _mm256_or_si256(_mm256_cvtepu8_epi32(m16), vFlags));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k + 8),
                        _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(m16, 8)), vFlags));
  }
  for (; k + 8 <= n; k += 8) {
    const __m256i vM = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mSrc + k)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_or_si256(vM, vFlags));
  }
  for (; k < n; ++k) dst[k] = ((int)(uint8_t)mSrc[k]) | flags;
}

__attribute__((target("avx2")))
inline void fillInt32Rf3Avx2(int* dst, size_t n, int val) noexcept {
  const __m256i v = _mm256_set1_epi32(val);
  size_t k = 0;
  for (; k + 32 <= n; k += 32) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k + 0), v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k + 8), v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k + 16), v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k + 24), v);
  }
  for (; k + 8 <= n; k += 8) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), v);
  for (; k < n; ++k) dst[k] = val;
}

__attribute__((target("avx2")))
inline bool hasUpperSliceAvx2(const char* p, const char* e) noexcept {
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  while (e - p >= 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    if (_mm256_movemask_epi8(isUp) != 0) return true;
    p += 32;
  }
  for (; p < e; ++p) if ((unsigned)((unsigned char)*p - 'A') < 26u) return true;
  return false;
}

__attribute__((target("avx2")))
inline void addInsTileAvx2(uint16_t* dTile, const uint8_t* is, int len) noexcept {
  int k = 0;
  for (; k + 16 <= len; k += 16) {
    const __m256i v = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(is + k)));
    const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dTile + k));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dTile + k), _mm256_add_epi16(cur, v));
  }
  for (; k < len; ++k) dTile[k] += is[k];
}

__attribute__((target("avx2,popcnt")))
inline int countEqualI8Avx2(const int8_t* a, const int8_t* b, int w) noexcept {
  int same = 0, k = 0;
  for (; k + 32 <= w; k += 32) {
    const __m256i eq = _mm256_cmpeq_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k)));
    same += __builtin_popcount((uint32_t)_mm256_movemask_epi8(eq));
  }
  for (; k < w; ++k) same += (a[k] == b[k]);
  return same;
}

__attribute__((target("avx2")))
inline int countEqualI32Avx2(const int* a, const int* b, int w) noexcept {
  __m256i acc = _mm256_setzero_si256();
  int k = 0;
  for (; k + 8 <= w; k += 8) {
    const __m256i eq = _mm256_cmpeq_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k)));
    acc = _mm256_sub_epi32(acc, eq);
  }
  int tmp[8];
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), acc);
  int same = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
  for (; k < w; ++k) same += (a[k] == b[k]);
  return same;
}

__attribute__((target("avx2")))
inline bool isAllGapI8Avx2(const int8_t* row, int w) noexcept {
  const __m256i vGap = _mm256_set1_epi8((char)MSA_GAP);
  int k = 0;
  for (; k + 32 <= w; k += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vGap)) != -1) return false;
  }
  for (; k < w; ++k) if (row[k] != (int8_t)MSA_GAP) return false;
  return true;
}

__attribute__((target("avx2")))
inline bool isAllGapI32Avx2(const int* row, int w) noexcept {
  const __m256i vGap = _mm256_set1_epi32(MSA_GAP);
  int k = 0;
  for (; k + 8 <= w; k += 8) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(v, vGap)) != -1) return false;
  }
  for (; k < w; ++k) if (row[k] != MSA_GAP) return false;
  return true;
}

__attribute__((target("avx2")))
inline void invertBoolBytesAvx2(char* dst, const char* src, int n) noexcept {
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vOne = _mm256_set1_epi8(1);
  int k = 0;
  for (; k + 32 <= n; k += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k),
                        _mm256_and_si256(_mm256_cmpeq_epi8(v, vZero), vOne));
  }
  for (; k < n; ++k) dst[k] = !src[k];
}
#endif

#if LF_RF3_X86_AVX512
inline bool rf3HasAvx512Bw() noexcept { return lf::detail::hasAvx512BwVl(); }
inline bool rf3HasAvx512BwPopcnt() noexcept { return lf::detail::hasAvx512BwVlPopcnt(); }

__attribute__((target("avx512bw,avx512vl")))
inline bool parseProtRowAvx512(const char* p, const char* e, const std::array<int8_t, 256>& pLut,
                               int8_t* mRow, uint8_t* iRow, int curW, int& outCol,
                               bool& rowHasIns, bool lazyIns) noexcept {
  const __m128i lutLo128 = _mm_setr_epi8(0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14);
  const __m128i lutHi128 = _mm_setr_epi8(5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20, 20);
  const __m512i vLutLo = _mm512_broadcast_i32x4(lutLo128);
  const __m512i vLutHi = _mm512_broadcast_i32x4(lutHi128);
  const __m512i vA = _mm512_set1_epi8('A');
  const __m512i v26 = _mm512_set1_epi8(26);
  const __m512i vDash = _mm512_set1_epi8('-');
  const __m512i vGap = _mm512_set1_epi8((char)MSA_GAP);
  const __m512i v15 = _mm512_set1_epi8(15);
  const __m512i v16 = _mm512_set1_epi8(16);
  const __m512i vZero = _mm512_setzero_si512();
  const __m256i vLutLo256 = _mm512_castsi512_si256(vLutLo);
  const __m256i vLutHi256 = _mm512_castsi512_si256(vLutHi);
  const __m256i vA256 = _mm512_castsi512_si256(vA);
  const __m256i v26_256 = _mm512_castsi512_si256(v26);
  const __m256i vDash256 = _mm512_castsi512_si256(vDash);
  const __m256i vGap256 = _mm512_castsi512_si256(vGap);
  const __m256i v15_256 = _mm512_castsi512_si256(v15);
  const __m256i v16_256 = _mm512_castsi512_si256(v16);
  const __m256i vZero256 = _mm256_setzero_si256();
  bool writeIns = !lazyIns;
  int col = 0, lower = 0;
  while (p < e) {
    if (lower == 0) {
      bool hitBad = false;
      while (e - p >= 64 && curW - col >= 64) {
        const __m512i v = _mm512_loadu_si512(p);
        const __m512i idx = _mm512_sub_epi8(v, vA);
        const __mmask64 isUp = _mm512_cmplt_epu8_mask(idx, v26);
        const __mmask64 isDash = _mm512_cmpeq_epi8_mask(v, vDash);
        const __mmask64 valid = isUp | isDash;
        const __mmask64 isHi = _mm512_cmpgt_epu8_mask(idx, v15);
        const __m512i loRes = _mm512_shuffle_epi8(vLutLo, idx);
        __m512i res = _mm512_mask_shuffle_epi8(loRes, isHi, vLutHi, _mm512_sub_epi8(idx, v16));
        res = _mm512_mask_mov_epi8(res, isDash, vGap);
        _mm512_storeu_si512(mRow + col, res);
        if (writeIns) _mm512_storeu_si512(iRow + col, vZero);
        if (valid == ~uint64_t(0)) {
          col += 64;
          p += 64;
          continue;
        }
        const int k = rf3Ctz64(~(uint64_t)valid);
        col += k;
        p += k;
        hitBad = true;
        break;
      }
      if (!hitBad && e - p >= 32 && curW - col >= 32) {
        while (e - p >= 32 && curW - col >= 32) {
          const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
          const __m256i idx = _mm256_sub_epi8(v, vA256);
          const __mmask32 isUp = _mm256_cmplt_epu8_mask(idx, v26_256);
          const __mmask32 isDash = _mm256_cmpeq_epi8_mask(v, vDash256);
          const __mmask32 valid = isUp | isDash;
          const __mmask32 isHi = _mm256_cmpgt_epu8_mask(idx, v15_256);
          const __m256i loRes = _mm256_shuffle_epi8(vLutLo256, idx);
          __m256i res = _mm256_mask_shuffle_epi8(loRes, isHi, vLutHi256, _mm256_sub_epi8(idx, v16_256));
          res = _mm256_mask_mov_epi8(res, isDash, vGap256);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(mRow + col), res);
          if (writeIns) _mm256_storeu_si256(reinterpret_cast<__m256i*>(iRow + col), vZero256);
          if (valid == 0xFFFFFFFFu) {
            col += 32;
            p += 32;
            continue;
          }
          const int k = rf3Ctz32(~(uint32_t)valid);
          col += k;
          p += k;
          hitBad = true;
          break;
        }
      }
      if (p >= e) break;
      if (!hitBad) {
        while (e - p >= 8 && curW - col >= 8) {
          const int8_t c0 = pLut[(unsigned char)p[0]];
          const int8_t c1 = pLut[(unsigned char)p[1]];
          const int8_t c2 = pLut[(unsigned char)p[2]];
          const int8_t c3 = pLut[(unsigned char)p[3]];
          const int8_t c4 = pLut[(unsigned char)p[4]];
          const int8_t c5 = pLut[(unsigned char)p[5]];
          const int8_t c6 = pLut[(unsigned char)p[6]];
          const int8_t c7 = pLut[(unsigned char)p[7]];
          if ((c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7) < 0) break;
          mRow[col + 0] = c0; mRow[col + 1] = c1; mRow[col + 2] = c2; mRow[col + 3] = c3;
          mRow[col + 4] = c4; mRow[col + 5] = c5; mRow[col + 6] = c6; mRow[col + 7] = c7;
          if (writeIns) { uint64_t z = 0; std::memcpy(iRow + col, &z, 8); }
          col += 8;
          p += 8;
        }
        if (p >= e) break;
      }
    }
    const unsigned char ch = (unsigned char)*p++;
    const int8_t pcode = pLut[ch];
    if (pcode >= 0) {
      if (col >= curW) { outCol = col + 1; return false; }
      mRow[col] = pcode;
      if (lower > 0) {
        if (!writeIns) { if (col > 0) std::memset(iRow, 0, (size_t)col); writeIns = true; }
        rowHasIns = true;
        iRow[col] = (uint8_t)(lower < 255 ? lower : 255);
        lower = 0;
      } else if (writeIns) {
        iRow[col] = 0;
      }
      ++col;
    } else if ((unsigned)(ch - 'a') < 26u) {
      ++lower;
      while (p < e && (unsigned)((unsigned char)*p - 'a') < 26u) { ++lower; ++p; }
    }
  }
  outCol = col;
  return true;
}

__attribute__((target("avx512bw,avx512vl")))
inline void packRf3RunAvx512(int* dst, const int8_t* mSrc, const uint8_t* iSrc, size_t n, int flags) noexcept {
  const __m512i vFlags = _mm512_set1_epi32(flags);
  size_t k = 0;
  for (; k + 32 <= n; k += 32) {
    const __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mSrc + k));
    const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iSrc + k));
    const __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mSrc + k + 16));
    const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iSrc + k + 16));
    const __m512i r0 = _mm512_or_si512(_mm512_or_si512(_mm512_cvtepu8_epi32(m0),
        _mm512_slli_epi32(_mm512_cvtepu8_epi32(d0), 8)), vFlags);
    const __m512i r1 = _mm512_or_si512(_mm512_or_si512(_mm512_cvtepu8_epi32(m1),
        _mm512_slli_epi32(_mm512_cvtepu8_epi32(d1), 8)), vFlags);
    _mm512_storeu_si512(dst + k, r0);
    _mm512_storeu_si512(dst + k + 16, r1);
  }
  for (; k + 16 <= n; k += 16) {
    const __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mSrc + k));
    const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iSrc + k));
    _mm512_storeu_si512(dst + k, _mm512_or_si512(_mm512_or_si512(_mm512_cvtepu8_epi32(m0),
        _mm512_slli_epi32(_mm512_cvtepu8_epi32(d0), 8)), vFlags));
  }
  for (; k < n; ++k) dst[k] = ((int)(uint8_t)mSrc[k]) | ((int)iSrc[k] << 8) | flags;
}

__attribute__((target("avx512bw,avx512vl")))
inline void packRf3NoInsAvx512(int* dst, const int8_t* mSrc, size_t n, int flags) noexcept {
  const __m512i vFlags = _mm512_set1_epi32(flags);
  size_t k = 0;
  for (; k + 32 <= n; k += 32) {
    const __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mSrc + k));
    const __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mSrc + k + 16));
    _mm512_storeu_si512(dst + k, _mm512_or_si512(_mm512_cvtepu8_epi32(m0), vFlags));
    _mm512_storeu_si512(dst + k + 16, _mm512_or_si512(_mm512_cvtepu8_epi32(m1), vFlags));
  }
  for (; k + 16 <= n; k += 16) {
    const __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mSrc + k));
    _mm512_storeu_si512(dst + k, _mm512_or_si512(_mm512_cvtepu8_epi32(m0), vFlags));
  }
  for (; k < n; ++k) dst[k] = ((int)(uint8_t)mSrc[k]) | flags;
}

__attribute__((target("avx512bw,avx512vl")))
inline void fillInt32Rf3Avx512(int* dst, size_t n, int val) noexcept {
  const __m512i v = _mm512_set1_epi32(val);
  size_t k = 0;
  for (; k + 64 <= n; k += 64) {
    _mm512_storeu_si512(dst + k + 0, v);
    _mm512_storeu_si512(dst + k + 16, v);
    _mm512_storeu_si512(dst + k + 32, v);
    _mm512_storeu_si512(dst + k + 48, v);
  }
  for (; k + 16 <= n; k += 16) _mm512_storeu_si512(dst + k, v);
  for (; k < n; ++k) dst[k] = val;
}

__attribute__((target("avx512bw,avx512vl")))
inline bool hasUpperSliceAvx512(const char* p, const char* e) noexcept {
  const __m512i vA = _mm512_set1_epi8('A');
  const __m512i v26 = _mm512_set1_epi8(26);
  while (e - p >= 64) {
    const __m512i idx = _mm512_sub_epi8(_mm512_loadu_si512(p), vA);
    if (_mm512_cmplt_epu8_mask(idx, v26) != 0) return true;
    p += 64;
  }
  for (; p < e; ++p) if ((unsigned)((unsigned char)*p - 'A') < 26u) return true;
  return false;
}

__attribute__((target("avx512bw,avx512vl")))
inline void addInsTileAvx512(uint16_t* dTile, const uint8_t* is, int len) noexcept {
  int k = 0;
  for (; k + 32 <= len; k += 32) {
    const __m512i v = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(is + k)));
    const __m512i cur = _mm512_loadu_si512(dTile + k);
    _mm512_storeu_si512(dTile + k, _mm512_add_epi16(cur, v));
  }
  for (; k < len; ++k) dTile[k] += is[k];
}

__attribute__((target("avx512bw,avx512vl,popcnt")))
inline int countEqualI8Avx512(const int8_t* a, const int8_t* b, int w) noexcept {
  int same = 0, k = 0;
  for (; k + 64 <= w; k += 64) {
    const __mmask64 eq = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(a + k), _mm512_loadu_si512(b + k));
    same += __builtin_popcountll((uint64_t)eq);
  }
  for (; k < w; ++k) same += (a[k] == b[k]);
  return same;
}

__attribute__((target("avx512bw,avx512vl,popcnt")))
inline int countEqualI32Avx512(const int* a, const int* b, int w) noexcept {
  int same = 0, k = 0;
  for (; k + 16 <= w; k += 16) {
    const __mmask16 eq = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(a + k), _mm512_loadu_si512(b + k));
    same += __builtin_popcount((uint32_t)eq);
  }
  for (; k < w; ++k) same += (a[k] == b[k]);
  return same;
}

__attribute__((target("avx512bw,avx512vl")))
inline bool isAllGapI8Avx512(const int8_t* row, int w) noexcept {
  const __m512i vGap = _mm512_set1_epi8((char)MSA_GAP);
  int k = 0;
  for (; k + 64 <= w; k += 64) {
    if (_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(row + k), vGap) != ~uint64_t(0)) return false;
  }
  for (; k < w; ++k) if (row[k] != (int8_t)MSA_GAP) return false;
  return true;
}

__attribute__((target("avx512bw,avx512vl")))
inline bool isAllGapI32Avx512(const int* row, int w) noexcept {
  const __m512i vGap = _mm512_set1_epi32(MSA_GAP);
  int k = 0;
  for (; k + 16 <= w; k += 16) {
    if (_mm512_cmpeq_epi32_mask(_mm512_loadu_si512(row + k), vGap) != 0xFFFFu) return false;
  }
  for (; k < w; ++k) if (row[k] != MSA_GAP) return false;
  return true;
}

__attribute__((target("avx512bw,avx512vl")))
inline void invertBoolBytesAvx512(char* dst, const char* src, int n) noexcept {
  const __m512i vZero = _mm512_setzero_si512();
  const __m512i vOne = _mm512_set1_epi8(1);
  int k = 0;
  for (; k + 64 <= n; k += 64) {
    const __mmask64 m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(src + k), vZero);
    _mm512_storeu_si512(dst + k, _mm512_maskz_mov_epi8(m, vOne));
  }
  for (; k < n; ++k) dst[k] = !src[k];
}
#endif

#if LF_RF3_ARM_NEON
inline bool parseProtRowNeon(const char* p, const char* e, const std::array<int8_t, 256>& pLut,
                             int8_t* mRow, uint8_t* iRow, int curW, int& outCol,
                             bool& rowHasIns, bool lazyIns) noexcept {
  static constexpr int8_t kLut0[16] = {0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14};
  static constexpr int8_t kLut1[16] = {5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20, 20};
  const int8x16x2_t lut = {{vld1q_s8(kLut0), vld1q_s8(kLut1)}};
  const uint8x16_t vA = vdupq_n_u8('A');
  const uint8x16_t v26 = vdupq_n_u8(26);
  const uint8x16_t vDash = vdupq_n_u8('-');
  const int8x16_t vGap = vdupq_n_s8((int8_t)MSA_GAP);
  const uint8x16_t vZero = vdupq_n_u8(0);
  bool writeIns = !lazyIns;
  int col = 0, lower = 0;
  while (p < e) {
    if (lower == 0) {
      bool hitBad = false;
      while (e - p >= 32 && curW - col >= 32) {
        const uint8x16_t v0 = vld1q_u8(reinterpret_cast<const uint8_t*>(p));
        const uint8x16_t v1 = vld1q_u8(reinterpret_cast<const uint8_t*>(p + 16));
        const uint8x16_t idx0 = vsubq_u8(v0, vA);
        const uint8x16_t idx1 = vsubq_u8(v1, vA);
        const uint8x16_t isDash0 = vceqq_u8(v0, vDash);
        const uint8x16_t isDash1 = vceqq_u8(v1, vDash);
        const uint8x16_t valid0 = vorrq_u8(vcltq_u8(idx0, v26), isDash0);
        const uint8x16_t valid1 = vorrq_u8(vcltq_u8(idx1, v26), isDash1);
        const int8x16_t res0 = vbslq_s8(isDash0, vGap, vqtbl2q_s8(lut, idx0));
        if (vminvq_u8(vandq_u8(valid0, valid1)) == 0xFFu) {
          const int8x16_t res1 = vbslq_s8(isDash1, vGap, vqtbl2q_s8(lut, idx1));
          vst1q_s8(mRow + col, res0);
          vst1q_s8(mRow + col + 16, res1);
          if (writeIns) {
            vst1q_u8(iRow + col, vZero);
            vst1q_u8(iRow + col + 16, vZero);
          }
          col += 32;
          p += 32;
          continue;
        }
        if (vminvq_u8(valid0) == 0xFFu) {
          const int8x16_t res1 = vbslq_s8(isDash1, vGap, vqtbl2q_s8(lut, idx1));
          vst1q_s8(mRow + col, res0);
          vst1q_s8(mRow + col + 16, res1);
          if (writeIns) {
            vst1q_u8(iRow + col, vZero);
            vst1q_u8(iRow + col + 16, vZero);
          }
          const uint64_t bad = vget_lane_u64(
              vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vmvnq_u8(valid1)), 4)), 0);
          const int k = 16 + (rf3Ctz64(bad) >> 2);
          col += k;
          p += k;
        } else {
          vst1q_s8(mRow + col, res0);
          if (writeIns) vst1q_u8(iRow + col, vZero);
          const uint64_t bad = vget_lane_u64(
              vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vmvnq_u8(valid0)), 4)), 0);
          const int k = rf3Ctz64(bad) >> 2;
          col += k;
          p += k;
        }
        hitBad = true;
        break;
      }
      if (!hitBad) {
        while (e - p >= 16 && curW - col >= 16) {
          const uint8x16_t v0 = vld1q_u8(reinterpret_cast<const uint8_t*>(p));
          const uint8x16_t idx0 = vsubq_u8(v0, vA);
          const uint8x16_t isDash0 = vceqq_u8(v0, vDash);
          const uint8x16_t valid0 = vorrq_u8(vcltq_u8(idx0, v26), isDash0);
          const int8x16_t res0 = vbslq_s8(isDash0, vGap, vqtbl2q_s8(lut, idx0));
          vst1q_s8(mRow + col, res0);
          if (writeIns) vst1q_u8(iRow + col, vZero);
          if (vminvq_u8(valid0) == 0xFFu) {
            col += 16;
            p += 16;
            continue;
          }
          const uint64_t bad = vget_lane_u64(
              vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vmvnq_u8(valid0)), 4)), 0);
          const int k = rf3Ctz64(bad) >> 2;
          col += k;
          p += k;
          hitBad = true;
          break;
        }
      }
      if (p >= e) break;
      if (!hitBad) {
        while (e - p >= 8 && curW - col >= 8) {
          const int8_t c0 = pLut[(unsigned char)p[0]];
          const int8_t c1 = pLut[(unsigned char)p[1]];
          const int8_t c2 = pLut[(unsigned char)p[2]];
          const int8_t c3 = pLut[(unsigned char)p[3]];
          const int8_t c4 = pLut[(unsigned char)p[4]];
          const int8_t c5 = pLut[(unsigned char)p[5]];
          const int8_t c6 = pLut[(unsigned char)p[6]];
          const int8_t c7 = pLut[(unsigned char)p[7]];
          if ((c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7) < 0) break;
          mRow[col + 0] = c0; mRow[col + 1] = c1; mRow[col + 2] = c2; mRow[col + 3] = c3;
          mRow[col + 4] = c4; mRow[col + 5] = c5; mRow[col + 6] = c6; mRow[col + 7] = c7;
          if (writeIns) { uint64_t z = 0; std::memcpy(iRow + col, &z, 8); }
          col += 8;
          p += 8;
        }
        if (p >= e) break;
      }
    }
    const unsigned char ch = (unsigned char)*p++;
    const int8_t pcode = pLut[ch];
    if (pcode >= 0) {
      if (col >= curW) { outCol = col + 1; return false; }
      mRow[col] = pcode;
      if (lower > 0) {
        if (!writeIns) { if (col > 0) std::memset(iRow, 0, (size_t)col); writeIns = true; }
        rowHasIns = true;
        iRow[col] = (uint8_t)(lower < 255 ? lower : 255);
        lower = 0;
      } else if (writeIns) {
        iRow[col] = 0;
      }
      ++col;
    } else if ((unsigned)(ch - 'a') < 26u) {
      ++lower;
      while (p < e && (unsigned)((unsigned char)*p - 'a') < 26u) { ++lower; ++p; }
    }
  }
  outCol = col;
  return true;
}

inline void packRf3RunNeon(int* dst, const int8_t* mSrc, const uint8_t* iSrc, size_t n, int flags) noexcept {
  const uint32x4_t vFlags = vdupq_n_u32((uint32_t)flags);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const uint8x16_t m16 = vld1q_u8(reinterpret_cast<const uint8_t*>(mSrc + k));
    const uint8x16_t d16 = vld1q_u8(iSrc + k);
    const uint16x8_t lo16 = vorrq_u16(vmovl_u8(vget_low_u8(m16)), vshlq_n_u16(vmovl_u8(vget_low_u8(d16)), 8));
    const uint16x8_t hi16 = vorrq_u16(vmovl_u8(vget_high_u8(m16)), vshlq_n_u16(vmovl_u8(vget_high_u8(d16)), 8));
    vst1q_u32(reinterpret_cast<uint32_t*>(dst + k + 0), vorrq_u32(vmovl_u16(vget_low_u16(lo16)), vFlags));
    vst1q_u32(reinterpret_cast<uint32_t*>(dst + k + 4), vorrq_u32(vmovl_u16(vget_high_u16(lo16)), vFlags));
    vst1q_u32(reinterpret_cast<uint32_t*>(dst + k + 8), vorrq_u32(vmovl_u16(vget_low_u16(hi16)), vFlags));
    vst1q_u32(reinterpret_cast<uint32_t*>(dst + k + 12), vorrq_u32(vmovl_u16(vget_high_u16(hi16)), vFlags));
  }
  for (; k < n; ++k) dst[k] = ((int)(uint8_t)mSrc[k]) | ((int)iSrc[k] << 8) | flags;
}

inline void packRf3NoInsNeon(int* dst, const int8_t* mSrc, size_t n, int flags) noexcept {
  const uint32x4_t vFlags = vdupq_n_u32((uint32_t)flags);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const uint8x16_t m16 = vld1q_u8(reinterpret_cast<const uint8_t*>(mSrc + k));
    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(m16));
    const uint16x8_t hi16 = vmovl_u8(vget_high_u8(m16));
    vst1q_u32(reinterpret_cast<uint32_t*>(dst + k + 0), vorrq_u32(vmovl_u16(vget_low_u16(lo16)), vFlags));
    vst1q_u32(reinterpret_cast<uint32_t*>(dst + k + 4), vorrq_u32(vmovl_u16(vget_high_u16(lo16)), vFlags));
    vst1q_u32(reinterpret_cast<uint32_t*>(dst + k + 8), vorrq_u32(vmovl_u16(vget_low_u16(hi16)), vFlags));
    vst1q_u32(reinterpret_cast<uint32_t*>(dst + k + 12), vorrq_u32(vmovl_u16(vget_high_u16(hi16)), vFlags));
  }
  for (; k < n; ++k) dst[k] = ((int)(uint8_t)mSrc[k]) | flags;
}

inline void fillInt32Rf3Neon(int* dst, size_t n, int val) noexcept {
  const int32x4_t v = vdupq_n_s32(val);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    vst1q_s32(dst + k + 0, v);
    vst1q_s32(dst + k + 4, v);
    vst1q_s32(dst + k + 8, v);
    vst1q_s32(dst + k + 12, v);
  }
  for (; k + 4 <= n; k += 4) vst1q_s32(dst + k, v);
  for (; k < n; ++k) dst[k] = val;
}

inline bool hasUpperSliceNeon(const char* p, const char* e) noexcept {
  const uint8x16_t vA = vdupq_n_u8('A');
  const uint8x16_t v26 = vdupq_n_u8(26);
  while (e - p >= 16) {
    const uint8x16_t idx = vsubq_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(p)), vA);
    if (vmaxvq_u8(vcltq_u8(idx, v26)) != 0) return true;
    p += 16;
  }
  for (; p < e; ++p) if ((unsigned)((unsigned char)*p - 'A') < 26u) return true;
  return false;
}

inline void addInsTileNeon(uint16_t* dTile, const uint8_t* is, int len) noexcept {
  int k = 0;
  for (; k + 16 <= len; k += 16) {
    const uint8x16_t v = vld1q_u8(is + k);
    vst1q_u16(dTile + k, vaddw_u8(vld1q_u16(dTile + k), vget_low_u8(v)));
    vst1q_u16(dTile + k + 8, vaddw_u8(vld1q_u16(dTile + k + 8), vget_high_u8(v)));
  }
  for (; k < len; ++k) dTile[k] += is[k];
}

inline int countEqualI8Neon(const int8_t* a, const int8_t* b, int w) noexcept {
  int same = 0, k = 0;
  while (k + 16 <= w) {
    uint8x16_t acc = vdupq_n_u8(0);
    const int stop = std::min(w - 15, k + 255 * 16);
    for (; k < stop; k += 16) {
      const uint8x16_t eq = vceqq_s8(vld1q_s8(a + k), vld1q_s8(b + k));
      acc = vsubq_u8(acc, eq);
    }
    same += (int)vaddlvq_u8(acc);
  }
  for (; k < w; ++k) same += (a[k] == b[k]);
  return same;
}

inline int countEqualI32Neon(const int* a, const int* b, int w) noexcept {
  uint32x4_t acc = vdupq_n_u32(0);
  int k = 0;
  for (; k + 4 <= w; k += 4) {
    const uint32x4_t eq = vceqq_s32(vld1q_s32(a + k), vld1q_s32(b + k));
    acc = vsubq_u32(acc, eq);
  }
  int same = (int)vaddvq_u32(acc);
  for (; k < w; ++k) same += (a[k] == b[k]);
  return same;
}

inline bool isAllGapI8Neon(const int8_t* row, int w) noexcept {
  const int8x16_t vGap = vdupq_n_s8((int8_t)MSA_GAP);
  int k = 0;
  for (; k + 16 <= w; k += 16) {
    if (vminvq_u8(vceqq_s8(vld1q_s8(row + k), vGap)) != 0xFFu) return false;
  }
  for (; k < w; ++k) if (row[k] != (int8_t)MSA_GAP) return false;
  return true;
}

inline bool isAllGapI32Neon(const int* row, int w) noexcept {
  const int32x4_t vGap = vdupq_n_s32(MSA_GAP);
  int k = 0;
  for (; k + 4 <= w; k += 4) {
    if (vminvq_u32(vceqq_s32(vld1q_s32(row + k), vGap)) != 0xFFFFFFFFu) return false;
  }
  for (; k < w; ++k) if (row[k] != MSA_GAP) return false;
  return true;
}

inline void invertBoolBytesNeon(char* dst, const char* src, int n) noexcept {
  const uint8x16_t vZero = vdupq_n_u8(0);
  const uint8x16_t vOne = vdupq_n_u8(1);
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(src + k));
    vst1q_u8(reinterpret_cast<uint8_t*>(dst + k), vandq_u8(vceqq_u8(v, vZero), vOne));
  }
  for (; k < n; ++k) dst[k] = !src[k];
}
#endif

inline bool hasUpperSlice(const char* p, const char* e) noexcept {
  if (p < e && (unsigned)((unsigned char)*p - 'A') < 26u) return true;
#if LF_RF3_X86_AVX512
  if (e - p >= 64 && rf3HasAvx512Bw()) return hasUpperSliceAvx512(p, e);
#endif
#if LF_RF3_X86_AVX2
  if (e - p >= 32 && rf3HasAvx2()) return hasUpperSliceAvx2(p, e);
#endif
#if LF_RF3_ARM_NEON
  if (e - p >= 16) return hasUpperSliceNeon(p, e);
#endif
  for (; p < e; ++p) if ((unsigned)((unsigned char)*p - 'A') < 26u) return true;
  return false;
}

inline void fillInt32Rf3(int* dst, size_t n, int val) noexcept {
#if LF_RF3_X86_AVX512
  if (n >= 16 && rf3HasAvx512Bw()) { fillInt32Rf3Avx512(dst, n, val); return; }
#endif
#if LF_RF3_X86_AVX2
  if (n >= 8 && rf3HasAvx2()) { fillInt32Rf3Avx2(dst, n, val); return; }
#endif
#if LF_RF3_ARM_NEON
  if (n >= 4) { fillInt32Rf3Neon(dst, n, val); return; }
#endif
  std::fill_n(dst, n, val);
}

inline void invertBoolBytes(char* dst, const char* src, int n,
                            bool use512 =
#if LF_RF3_X86_AVX512
                                rf3HasAvx512Bw()
#else
                                false
#endif
                            , bool use256 =
#if LF_RF3_X86_AVX2
                                rf3HasAvx2()
#else
                                false
#endif
) noexcept {
#if LF_RF3_X86_AVX512
  if (n >= 64 && use512) { invertBoolBytesAvx512(dst, src, n); return; }
#else
  (void)use512;
#endif
#if LF_RF3_X86_AVX2
  if (n >= 32 && use256) { invertBoolBytesAvx2(dst, src, n); return; }
#else
  (void)use256;
#endif
#if LF_RF3_ARM_NEON
  if (n >= 16) { invertBoolBytesNeon(dst, src, n); return; }
#endif
  for (int k = 0; k < n; ++k) dst[k] = !src[k];
}

template <class MsaT, class InsT>
inline bool parseRowInto(const char* s, const char* e, const std::array<int8_t, 256>& pLut,
                         const std::array<int8_t, 256>& tLut, MsaT* mRow, InsT* iRow, int curW, int& outCol,
                         bool* outRowHasIns = nullptr, bool lazyIns = false) {
  if (s == e) { outCol = 0; if (outRowHasIns) *outRowHasIns = false; return true; }
  while (e > s && (e[-1] == '\n' || e[-1] == '\r')) --e;
  const bool sameLut = (&pLut == &tLut);
  if constexpr (std::is_same_v<MsaT, int8_t> && std::is_same_v<InsT, uint8_t>) {
    if (sameLut && &pLut == &protLut()) {
      bool hasIns = false;
#if LF_RF3_X86_AVX512
      if (rf3HasAvx512Bw() && e - s >= 32 && curW >= 32) {
        const bool ok = parseProtRowAvx512(s, e, pLut, mRow, iRow, curW, outCol, hasIns, lazyIns);
        if (outRowHasIns) *outRowHasIns = hasIns;
        return ok;
      }
#endif
#if LF_RF3_X86_AVX2
      if (rf3HasAvx2() && e - s >= 32 && curW >= 32) {
        const bool ok = parseProtRowAvx2(s, e, pLut, mRow, iRow, curW, outCol, hasIns, lazyIns);
        if (outRowHasIns) *outRowHasIns = hasIns;
        return ok;
      }
#endif
#if LF_RF3_ARM_NEON
      if (e - s >= 16 && curW >= 16) {
        const bool ok = parseProtRowNeon(s, e, pLut, mRow, iRow, curW, outCol, hasIns, lazyIns);
        if (outRowHasIns) *outRowHasIns = hasIns;
        return ok;
      }
#endif
    }
  }
  bool writeIns = !lazyIns;
  bool hasIns = false;
  int col = 0, lower = 0;
  const char* p = s;
  while (p < e) {
    if (sameLut && lower == 0) {
      // Fast 8-byte chunk path: valid aligned protein residues ('A'-'Z', '-') all have pLut[ch] >= 0.
      while (e - p >= 8 && curW - col >= 8) {
        const int8_t c0 = pLut[(unsigned char)p[0]];
        const int8_t c1 = pLut[(unsigned char)p[1]];
        const int8_t c2 = pLut[(unsigned char)p[2]];
        const int8_t c3 = pLut[(unsigned char)p[3]];
        const int8_t c4 = pLut[(unsigned char)p[4]];
        const int8_t c5 = pLut[(unsigned char)p[5]];
        const int8_t c6 = pLut[(unsigned char)p[6]];
        const int8_t c7 = pLut[(unsigned char)p[7]];
        if ((c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7) < 0) break;
        if constexpr (std::is_same_v<MsaT, int8_t> && std::is_same_v<InsT, uint8_t>) {
          mRow[col + 0] = c0; mRow[col + 1] = c1; mRow[col + 2] = c2; mRow[col + 3] = c3;
          mRow[col + 4] = c4; mRow[col + 5] = c5; mRow[col + 6] = c6; mRow[col + 7] = c7;
          if (writeIns) { uint64_t zero = 0; std::memcpy(iRow + col, &zero, 8); }
        } else {
          mRow[col + 0] = (MsaT)c0; mRow[col + 1] = (MsaT)c1; mRow[col + 2] = (MsaT)c2; mRow[col + 3] = (MsaT)c3;
          mRow[col + 4] = (MsaT)c4; mRow[col + 5] = (MsaT)c5; mRow[col + 6] = (MsaT)c6; mRow[col + 7] = (MsaT)c7;
          if (writeIns) {
            iRow[col + 0] = 0; iRow[col + 1] = 0; iRow[col + 2] = 0; iRow[col + 3] = 0;
            iRow[col + 4] = 0; iRow[col + 5] = 0; iRow[col + 6] = 0; iRow[col + 7] = 0;
          }
        }
        col += 8;
        p += 8;
      }
      if (p >= e) break;
    }
    const unsigned char ch = (unsigned char)*p++;
    const int8_t pcode = pLut[ch];
    if (pcode >= 0) {
      if (col >= curW) { outCol = col + 1; if (outRowHasIns) *outRowHasIns = hasIns; return false; }
      mRow[col] = (MsaT)(sameLut ? pcode : tLut[ch]);
      if (lower > 0) {
        if (!writeIns) {
          if (col > 0) std::memset(iRow, 0, (size_t)col * sizeof(InsT));
          writeIns = true;
        }
        hasIns = true;
        iRow[col] = (InsT)(lower < 255 ? lower : 255);
        lower = 0;
      } else if (writeIns) {
        iRow[col] = 0;
      }
      ++col;
    } else if ((unsigned)(ch - 'a') < 26u) {
      ++lower;
      while (p < e && (unsigned)((unsigned char)*p - 'a') < 26u) { ++lower; ++p; }
    }
  }
  outCol = col;
  if (outRowHasIns) *outRowHasIns = hasIns;
  return true;
}

inline bool hasTwoRecords(std::string_view text) {
  const char* data = text.data();
  const size_t total = text.size();
  size_t pos = 0;
  int count = 0;
  while (pos < total) {
    if (data[pos] == '>') {
      if (++count >= 2) return true;
    }
    const void* nl = std::memchr(data + pos, '\n', total - pos);
    if (!nl) break;
    pos = (size_t)((const char*)nl - data) + 1;
  }
  return false;
}

struct RecSlice {
  size_t begin = 0, end = 0;
  int32_t pairedIdx = -1;  // >= 0 for paired record index r, -1 for unpaired or fallback
};

// Zero-copy line scanner matching chaiFasta's record boundaries (lines starting with '>')
// and whitespace stripping (detail::isWsChar) without allocating per-record strings.
inline void scanA3mRange(const char* data, size_t rangeBegin, size_t rangeEnd, bool isPaired,
                         size_t limit, std::vector<RecSlice>& out, bool& hadPaired,
                         int64_t& totalRecs, bool tagFirstUnpaired = false,
                         bool skipFirstUnpaired = false) {
  size_t pos = rangeBegin;
  if (rangeBegin == 0) {
    while (pos < rangeEnd) {
      if (data[pos] == '>') break;
      const void* nl = std::memchr(data + pos, '\n', rangeEnd - pos);
      if (!nl) { totalRecs = 0; return; }
      pos = (size_t)((const char*)nl - data) + 1;
    }
  }
  int64_t r = 0;
  while (pos < rangeEnd && out.size() < limit) {
    const void* hnl = std::memchr(data + pos, '\n', rangeEnd - pos);
    const size_t seqBegin = hnl ? (size_t)((const char*)hnl - data) + 1 : rangeEnd;
    size_t scan = seqBegin;
    while (scan < rangeEnd && data[scan] != '>') {
      const void* snl = std::memchr(data + scan, '\n', rangeEnd - scan);
      if (!snl) { scan = rangeEnd; break; }
      scan = (size_t)((const char*)snl - data) + 1;
    }
    const size_t seqEnd = scan;
    if (isPaired) {
      if (hasUpperSlice(data + seqBegin, data + seqEnd)) {
        hadPaired = true;
        out.push_back({seqBegin, seqEnd, (int32_t)r});
      }
    } else if (!(skipFirstUnpaired && r == 0)) {
      bool nonEmpty = false;
      for (size_t i = seqBegin; i < seqEnd; ++i) {
        if (!detail::isWsChar((unsigned char)data[i])) { nonEmpty = true; break; }
      }
      if (nonEmpty) out.push_back({seqBegin, seqEnd, (tagFirstUnpaired && r == 0) ? -2 : -1});
    }
    ++r;
    pos = seqEnd;
  }
  totalRecs = r;
}

inline void scanA3mRecords(std::string_view text, bool isPaired, size_t limit,
                           std::vector<RecSlice>& out, bool& hadPaired) {
  int64_t totalRecs = 0;
  scanA3mRange(text.data(), 0, text.size(), isPaired, limit, out, hadPaired, totalRecs,
               /*tagFirstUnpaired=*/false, /*skipFirstUnpaired=*/(!isPaired && hadPaired));
}

struct EntityScanSpec {
  std::string_view paired, unpaired, seq;
  bool rna = false;
};

// Parallel zero-copy A3M scanner across all entities, splitting paired/unpaired and chunking
// large single files at "\n>" boundaries when total tasks < available threads.
inline void scanEntitiesParallel(const std::vector<EntityScanSpec>& specs,
                                 std::vector<std::vector<RecSlice>>& entityKept) {
  const size_t nEnt = specs.size();
  entityKept.assign(nEnt, {});
  if (nEnt == 0) return;

  size_t totalBytes = 0;
  for (const auto& sp : specs) totalBytes += sp.paired.size() + sp.unpaired.size();
  if (totalBytes < (size_t)262144) {
    for (size_t ei = 0; ei < nEnt; ++ei) {
      bool hadPaired = false;
      if (!specs[ei].paired.empty()) scanA3mRecords(specs[ei].paired, true, 10000, entityKept[ei], hadPaired);
      if (!specs[ei].unpaired.empty() && entityKept[ei].size() < 10000)
        scanA3mRecords(specs[ei].unpaired, false, 10000, entityKept[ei], hadPaired);
    }
    return;
  }

  struct ScanTask {
    size_t entity = 0;
    bool isPaired = false;
    bool isFirstChunk = false;
    const char* data = nullptr;
    size_t begin = 0, end = 0;
    size_t limit = 10000;
    std::vector<RecSlice> slices;
    bool hadPaired = false;
    int64_t totalRecs = 0;
  };

  auto addTextTasks = [&](std::vector<ScanTask>& tasks, size_t ei, std::string_view text,
                          bool isPaired, size_t maxChunks) {
    if (text.empty()) return;
    const char* data = text.data();
    const size_t total = text.size();
    const size_t lim = isPaired ? 10000 : 10001;
    size_t nChunks = 1;
    size_t firstPos = 0;
    if (maxChunks > 1 && total >= (size_t)524288) {
      // Only chunk when file size is reasonably close to 10k records (avoid scanning 500k records past cap).
      while (firstPos < total && data[firstPos] != '>') {
        const void* nl = std::memchr(data + firstPos, '\n', total - firstPos);
        if (!nl) { firstPos = total; break; }
        firstPos = (size_t)((const char*)nl - data) + 1;
      }
      size_t firstRecLen = 64;
      if (firstPos < total) {
        const void* hnl = std::memchr(data + firstPos, '\n', total - firstPos);
        if (hnl) {
          size_t s = (size_t)((const char*)hnl - data) + 1;
          const void* snl = (s < total) ? std::memchr(data + s, '\n', total - s) : nullptr;
          if (snl) firstRecLen = (size_t)((const char*)snl - data) + 1 - firstPos;
        }
      }
      if (total <= lim * (std::max<size_t>(firstRecLen, 16) + 64) * 3) {
        nChunks = std::min(maxChunks, total / (size_t)262144);
        if (nChunks < 1) nChunks = 1;
      }
    }
    if (nChunks == 1) {
      tasks.push_back({ei, isPaired, true, data, 0, total, lim, {}, false, 0});
      return;
    }
    if (firstPos >= total) return;
    std::vector<size_t> cuts;
    cuts.reserve(nChunks + 1);
    cuts.push_back(firstPos);
    for (size_t c = 1; c < nChunks; ++c) {
      size_t p = (total * c) / nChunks;
      if (p <= cuts.back()) continue;
      const void* nl = std::memchr(data + p, '\n', total - p);
      if (!nl) break;
      p = (size_t)((const char*)nl - data) + 1;
      while (p < total && data[p] != '>') {
        const void* nl2 = std::memchr(data + p, '\n', total - p);
        if (!nl2) { p = total; break; }
        p = (size_t)((const char*)nl2 - data) + 1;
      }
      if (p < total && p > cuts.back()) cuts.push_back(p);
    }
    cuts.push_back(total);
    for (size_t c = 0; c + 1 < cuts.size(); ++c) {
      tasks.push_back({ei, isPaired, c == 0, data, cuts[c], cuts[c + 1], lim, {}, false, 0});
    }
  };

  const size_t maxT = detail::maxParallelThreads();
  size_t nonEmptyInputs = 0;
  for (const auto& sp : specs) {
    if (!sp.paired.empty()) ++nonEmptyInputs;
    if (!sp.unpaired.empty()) ++nonEmptyInputs;
  }
  const size_t chunksPerInput = (nonEmptyInputs > 0 && nonEmptyInputs < maxT)
      ? std::min<size_t>(maxT, (maxT + nonEmptyInputs - 1) / nonEmptyInputs) : 1;

  std::vector<ScanTask> tasks;
  tasks.reserve(nonEmptyInputs * chunksPerInput);
  for (size_t ei = 0; ei < nEnt; ++ei) {
    addTextTasks(tasks, ei, specs[ei].paired, true, chunksPerInput);
    addTextTasks(tasks, ei, specs[ei].unpaired, false, chunksPerInput);
  }
  if (tasks.size() >= 2) {
    std::atomic<size_t> nextTask{0};
    const size_t nWorkers = std::min(tasks.size(), maxT);
    detail::parallelFor(nWorkers, 1, [&](size_t, size_t, size_t) {
      for (;;) {
        const size_t ti = nextTask.fetch_add(1, std::memory_order_relaxed);
        if (ti >= tasks.size()) break;
        auto& tk = tasks[ti];
        scanA3mRange(tk.data, tk.begin, tk.end, tk.isPaired, tk.limit, tk.slices,
                     tk.hadPaired, tk.totalRecs, /*tagFirstUnpaired=*/(!tk.isPaired && tk.isFirstChunk),
                     /*skipFirstUnpaired=*/false);
      }
    });
  } else if (tasks.size() == 1) {
    auto& tk = tasks[0];
    scanA3mRange(tk.data, tk.begin, tk.end, tk.isPaired, tk.limit, tk.slices,
                 tk.hadPaired, tk.totalRecs, /*tagFirstUnpaired=*/(!tk.isPaired && tk.isFirstChunk),
                 /*skipFirstUnpaired=*/false);
  }

  // Assemble exact per-entity kept slices in deterministic order.
  std::vector<int64_t> pairedOffset(nEnt, 0);
  std::vector<uint8_t> entHadPaired(nEnt, 0);
  for (const auto& tk : tasks) {
    if (!tk.isPaired) continue;
    auto& dst = entityKept[tk.entity];
    const int64_t off = pairedOffset[tk.entity];
    pairedOffset[tk.entity] += tk.totalRecs;
    if (tk.hadPaired) entHadPaired[tk.entity] = 1;
    if (dst.size() >= 10000 || tk.slices.empty()) continue;
    const size_t take = std::min(tk.slices.size(), 10000 - dst.size());
    const size_t oldSz = dst.size();
    dst.resize(oldSz + take);
    for (size_t i = 0; i < take; ++i) {
      RecSlice rs = tk.slices[i];
      rs.pairedIdx = (int32_t)(off + (int64_t)rs.pairedIdx);
      dst[oldSz + i] = rs;
    }
  }
  for (const auto& tk : tasks) {
    if (tk.isPaired) continue;
    auto& dst = entityKept[tk.entity];
    if (dst.size() >= 10000 || tk.slices.empty()) continue;
    const bool skip0 = (entHadPaired[tk.entity] != 0);
    size_t start = 0;
    if (skip0 && tk.slices[0].pairedIdx == -2) start = 1;
    if (start >= tk.slices.size()) continue;
    const size_t take = std::min(tk.slices.size() - start, 10000 - dst.size());
    const size_t oldSz = dst.size();
    dst.resize(oldSz + take);
    for (size_t i = 0; i < take; ++i) {
      RecSlice rs = tk.slices[start + i];
      rs.pairedIdx = -1;
      dst[oldSz + i] = rs;
    }
  }
}

struct CompactMsa {
  int rows = 0, width = 0;
  std::unique_ptr<int8_t[]> msa;     // rows x width (uninitialized alloc; fully populated on parse)
  std::unique_ptr<uint8_t[]> ins;    // rows x width (lazy when rowHasIns[r]==0 & parsed with lazyIns=true)
  std::unique_ptr<uint8_t[]> rowHasIns; // rows (1 iff row has >=1 insertion; nullptr => treat all as 1)
  std::vector<uint32_t> taxKey;      // 0 = "", 1 = "query", else 900000 + pairedIdx
  bool sixDigitFast = true;          // true iff every taxKey >= 2 is in [900000, 999999]
  bool msaInRange = true;            // true iff every entry in msa is in [0, RESTYPES)
  bool anyIns = true;                // true iff any row may have non-zero insertions
};

inline void finishCompactEntitySequential(CompactMsa& m, std::string_view paired, std::string_view unpaired,
                                          std::string_view sequence, bool rna,
                                          const std::vector<RecSlice>& kept, int curW, bool lazyIns) {
  const auto& pLut = protLut();
  const auto& tLut = rna ? rnaLut() : pLut;
  const bool useFallback = kept.empty();
  const int rows = m.rows;
  auto slicePtrs = [&](int r) -> std::pair<const char*, const char*> {
    if (useFallback) return {sequence.data(), sequence.data() + sequence.size()};
    const RecSlice& rs = kept[(size_t)r];
    const char* base = rs.pairedIdx >= 0 ? paired.data() : unpaired.data();
    return {base + rs.begin, base + rs.end};
  };
  bool anyIns = false;
  for (int r = 0; r < rows; ++r) {
    auto [sr, er] = slicePtrs(r);
    int col = 0;
    bool rIns = false;
    int8_t* mRow = curW > 0 ? (m.msa.get() + (size_t)r * (size_t)curW) : nullptr;
    uint8_t* iRow = curW > 0 ? (m.ins.get() + (size_t)r * (size_t)curW) : nullptr;
    if (!parseRowInto(sr, er, pLut, tLut, mRow, iRow, curW, col, &rIns, lazyIns)) {
      int maxW = col;
      for (int rr = r; rr < rows; ++rr) {
        auto [sx, ex] = slicePtrs(rr);
        const int w = measureWidth(sx, ex, pLut);
        if (w > maxW) maxW = w;
      }
      const size_t newTotal = (size_t)rows * (size_t)maxW;
      std::unique_ptr<int8_t[]> newMsa(new int8_t[newTotal]);
      std::unique_ptr<uint8_t[]> newIns(new uint8_t[newTotal]);
      for (int rr = 0; rr < r; ++rr) {
        const bool copyIns = !lazyIns || m.rowHasIns[(size_t)rr] != 0;
        if (curW > 0) {
          std::memcpy(newMsa.get() + (size_t)rr * (size_t)maxW,
                      m.msa.get() + (size_t)rr * (size_t)curW, (size_t)curW);
          if (copyIns) {
            std::memcpy(newIns.get() + (size_t)rr * (size_t)maxW,
                        m.ins.get() + (size_t)rr * (size_t)curW, (size_t)curW);
          }
        }
        // (rows of no width too: a first record without a residue leaves them wholly unwritten)
        std::memset(newMsa.get() + (size_t)rr * (size_t)maxW + curW, MSA_GAP, (size_t)(maxW - curW));
        if (copyIns) {
          std::memset(newIns.get() + (size_t)rr * (size_t)maxW + curW, 0, (size_t)(maxW - curW));
        }
      }
      m.msa = std::move(newMsa);
      m.ins = std::move(newIns);
      curW = maxW;
      for (int rr = r; rr < rows; ++rr) {
        auto [sx, ex] = slicePtrs(rr);
        int c2 = 0;
        bool rIns2 = false;
        int8_t* mr = m.msa.get() + (size_t)rr * (size_t)curW;
        uint8_t* ir = m.ins.get() + (size_t)rr * (size_t)curW;
        parseRowInto(sx, ex, pLut, tLut, mr, ir, curW, c2, &rIns2, lazyIns);
        m.rowHasIns[(size_t)rr] = rIns2 ? 1 : 0;
        if (rIns2) anyIns = true;
        if (c2 < curW) {
          std::memset(mr + c2, MSA_GAP, (size_t)(curW - c2));
          if (!lazyIns || rIns2) std::memset(ir + c2, 0, (size_t)(curW - c2));
        }
      }
      break;
    }
    m.rowHasIns[(size_t)r] = rIns ? 1 : 0;
    if (rIns) anyIns = true;
    if (col < curW) {
      std::memset(mRow + col, MSA_GAP, (size_t)(curW - col));
      if (!lazyIns || rIns) std::memset(iRow + col, 0, (size_t)(curW - col));
    }
  }
  m.width = curW;
  m.anyIns = anyIns;
}

inline void initCompactEntityMeta(CompactMsa& m, std::string_view paired, std::string_view unpaired,
                                  std::string_view sequence, bool rna,
                                  const std::vector<RecSlice>& kept, int& curW) {
  const auto& pLut = protLut();
  const auto& tLut = rna ? rnaLut() : pLut;
  const bool useFallback = kept.empty();
  const int rows = useFallback ? 1 : (int)kept.size();

  m.rows = rows;
  m.anyIns = false;
  m.msaInRange = !rna;
  if (rna) {
    bool ok = true;
    for (int i = 'A'; i <= 'Z'; ++i) if (tLut[(unsigned)i] < 0 || tLut[(unsigned)i] >= RESTYPES) ok = false;
    if (tLut[(unsigned)'-'] < 0 || tLut[(unsigned)'-'] >= RESTYPES) ok = false;
    m.msaInRange = ok;
  }
  m.taxKey.assign((size_t)rows, 0);
  m.taxKey[0] = 1;  // "query"
  for (int r = 1; r < rows; ++r) {
    const int32_t pidx = kept[(size_t)r].pairedIdx;
    if (pidx > 0) {
      const uint32_t tk = 900000u + (uint32_t)pidx;
      m.taxKey[(size_t)r] = tk;
      if (pidx > 99999) m.sixDigitFast = false;
    }
  }
  m.rowHasIns.reset(new uint8_t[(size_t)rows]);

  const char* s0 = useFallback ? sequence.data()
                               : ((kept[0].pairedIdx >= 0 ? paired.data() : unpaired.data()) + kept[0].begin);
  const char* e0 = useFallback ? (sequence.data() + sequence.size())
                               : ((kept[0].pairedIdx >= 0 ? paired.data() : unpaired.data()) + kept[0].end);
  curW = measureWidth(s0, e0, pLut);
  if (curW > 0) {
    const size_t total = (size_t)rows * (size_t)curW;
    m.msa.reset(new int8_t[total]);
    m.ins.reset(new uint8_t[total]);
  }
}

inline CompactMsa parseCompactEntityFromKept(std::string_view paired, std::string_view unpaired,
                                             std::string_view sequence, bool rna,
                                             const std::vector<RecSlice>& kept, bool lazyIns = false) {
  const auto& pLut = protLut();
  const auto& tLut = rna ? rnaLut() : pLut;
  CompactMsa m;
  int curW = 0;
  initCompactEntityMeta(m, paired, unpaired, sequence, rna, kept, curW);
  const int rows = m.rows;
  const bool useFallback = kept.empty();

  // Speculative parallel decode for large uniform-width alignments; falls back to sequential widening on overflow.
  if (curW > 0 && rows >= 256 && (size_t)rows * (size_t)curW >= (size_t)131072) {
    std::atomic<bool> overflow{false};
    std::atomic<bool> anyInsAtomic{false};
    detail::parallelFor((size_t)rows, 128, [&](size_t lo, size_t hi, size_t) {
      bool localIns = false;
      for (size_t ru = lo; ru < hi; ++ru) {
        if (overflow.load(std::memory_order_relaxed)) return;
        const char* sr = useFallback ? sequence.data()
                                     : ((kept[ru].pairedIdx >= 0 ? paired.data() : unpaired.data()) + kept[ru].begin);
        const char* er = useFallback ? (sequence.data() + sequence.size())
                                     : ((kept[ru].pairedIdx >= 0 ? paired.data() : unpaired.data()) + kept[ru].end);
        int col = 0;
        bool rIns = false;
        int8_t* mRow = m.msa.get() + ru * (size_t)curW;
        uint8_t* iRow = m.ins.get() + ru * (size_t)curW;
        if (!parseRowInto(sr, er, pLut, tLut, mRow, iRow, curW, col, &rIns, lazyIns)) {
          overflow.store(true, std::memory_order_relaxed);
          return;
        }
        m.rowHasIns[ru] = rIns ? 1 : 0;
        if (rIns) localIns = true;
        if (col < curW) {
          std::memset(mRow + col, MSA_GAP, (size_t)(curW - col));
          if (!lazyIns || rIns) std::memset(iRow + col, 0, (size_t)(curW - col));
        }
      }
      if (localIns) anyInsAtomic.store(true, std::memory_order_relaxed);
    });
    if (!overflow.load(std::memory_order_relaxed)) {
      m.width = curW;
      m.anyIns = anyInsAtomic.load(std::memory_order_relaxed);
      return m;
    }
  }

  finishCompactEntitySequential(m, paired, unpaired, sequence, rna, kept, curW, lazyIns);
  return m;
}

// Flattened multi-entity speculative parallel decode (1 barrier across all entities instead of nEnt barriers).
inline void parseCompactEntitiesParallel(const std::vector<EntityScanSpec>& specs,
                                         std::vector<std::vector<RecSlice>>& entityKept,
                                         std::vector<CompactMsa>& entities, bool lazyIns) {
  const size_t nEnt = specs.size();
  entities.resize(nEnt);
  if (nEnt == 1) {
    entities[0] = parseCompactEntityFromKept(specs[0].paired, specs[0].unpaired, specs[0].seq,
                                             specs[0].rna, entityKept[0], lazyIns);
    std::vector<RecSlice>{}.swap(entityKept[0]);
    return;
  }

  std::vector<int> curW(nEnt, 0);
  size_t totalCells = 0;
  struct RowBlock { size_t ei, lo, hi; };
  std::vector<RowBlock> blocks;
  for (size_t ei = 0; ei < nEnt; ++ei) {
    initCompactEntityMeta(entities[ei], specs[ei].paired, specs[ei].unpaired, specs[ei].seq,
                          specs[ei].rna, entityKept[ei], curW[ei]);
    if (curW[ei] > 0) {
      totalCells += (size_t)entities[ei].rows * (size_t)curW[ei];
      for (size_t r = 0; r < (size_t)entities[ei].rows; r += 256)
        blocks.push_back({ei, r, std::min<size_t>((size_t)entities[ei].rows, r + 256)});
    }
  }

  if (blocks.size() >= 2 && totalCells >= (size_t)131072) {
    const auto& pLut = protLut();
    const auto& rLut = rnaLut();
    std::vector<std::atomic<uint8_t>> overflow(nEnt);
    std::vector<std::atomic<uint8_t>> anyIns(nEnt);
    for (size_t ei = 0; ei < nEnt; ++ei) {
      overflow[ei].store(0, std::memory_order_relaxed);
      anyIns[ei].store(0, std::memory_order_relaxed);
    }
    std::atomic<size_t> nextBlock{0};
    const size_t nWorkers = std::min(blocks.size(), detail::maxParallelThreads());
    detail::parallelFor(nWorkers, 1, [&](size_t, size_t, size_t) {
      for (;;) {
        const size_t bi = nextBlock.fetch_add(1, std::memory_order_relaxed);
        if (bi >= blocks.size()) break;
        const size_t ei = blocks[bi].ei;
        if (overflow[ei].load(std::memory_order_relaxed)) continue;
        CompactMsa& m = entities[ei];
        const auto& sp = specs[ei];
        const auto& kept = entityKept[ei];
        const bool useFallback = kept.empty();
        const int w = curW[ei];
        const auto& tLut = sp.rna ? rLut : pLut;
        bool localIns = false;
        for (size_t ru = blocks[bi].lo; ru < blocks[bi].hi; ++ru) {
          if (overflow[ei].load(std::memory_order_relaxed)) break;
          const char* sr = useFallback ? sp.seq.data()
                                       : ((kept[ru].pairedIdx >= 0 ? sp.paired.data() : sp.unpaired.data()) + kept[ru].begin);
          const char* er = useFallback ? (sp.seq.data() + sp.seq.size())
                                       : ((kept[ru].pairedIdx >= 0 ? sp.paired.data() : sp.unpaired.data()) + kept[ru].end);
          int col = 0;
          bool rIns = false;
          int8_t* mRow = m.msa.get() + ru * (size_t)w;
          uint8_t* iRow = m.ins.get() + ru * (size_t)w;
          if (!parseRowInto(sr, er, pLut, tLut, mRow, iRow, w, col, &rIns, lazyIns)) {
            overflow[ei].store(1, std::memory_order_relaxed);
            break;
          }
          m.rowHasIns[ru] = rIns ? 1 : 0;
          if (rIns) localIns = true;
          if (col < w) {
            std::memset(mRow + col, MSA_GAP, (size_t)(w - col));
            if (!lazyIns || rIns) std::memset(iRow + col, 0, (size_t)(w - col));
          }
        }
        if (localIns) anyIns[ei].store(1, std::memory_order_relaxed);
      }
    });
    for (size_t ei = 0; ei < nEnt; ++ei) {
      if (curW[ei] > 0 && !overflow[ei].load(std::memory_order_relaxed)) {
        entities[ei].width = curW[ei];
        entities[ei].anyIns = anyIns[ei].load(std::memory_order_relaxed) != 0;
      } else {
        finishCompactEntitySequential(entities[ei], specs[ei].paired, specs[ei].unpaired,
                                      specs[ei].seq, specs[ei].rna, entityKept[ei], curW[ei], lazyIns);
      }
      std::vector<RecSlice>{}.swap(entityKept[ei]);
    }
    return;
  }

  for (size_t ei = 0; ei < nEnt; ++ei) {
    finishCompactEntitySequential(entities[ei], specs[ei].paired, specs[ei].unpaired,
                                  specs[ei].seq, specs[ei].rna, entityKept[ei], curW[ei], lazyIns);
    std::vector<RecSlice>{}.swap(entityKept[ei]);
  }
}

inline CompactMsa parseCompactEntity(std::string_view paired, std::string_view unpaired,
                                     std::string_view sequence, bool rna) {
  std::vector<RecSlice> kept;
  kept.reserve(10000);
  bool hadPaired = false;
  if (!paired.empty()) scanA3mRecords(paired, true, 10000, kept, hadPaired);
  if (!unpaired.empty() && kept.size() < 10000) scanA3mRecords(unpaired, false, 10000, kept, hadPaired);
  return parseCompactEntityFromKept(paired, unpaired, sequence, rna, kept, /*lazyIns=*/false);
}

template <class SimFn>
inline void sortBucketBySimDesc(int* buf, int n, SimFn&& simFn) {
  if (n <= 1) return;
  std::vector<std::pair<int, int>> tmp((size_t)n);
  for (int i = 0; i < n; ++i) tmp[(size_t)i] = {simFn(buf[i]), buf[i]};
  std::sort(tmp.begin(), tmp.end(), [](const auto& x, const auto& y) {
    if (x.first != y.first) return x.first > y.first;
    return x.second > y.second;
  });
  for (int i = 0; i < n; ++i) buf[i] = tmp[(size_t)i].second;
}

// Compute CSR-grouped matched index lists ia2/ib2 given per-row shared tax rank in [0, S),
// where ranks 0..S-1 are sorted strictly ascending by tax string.
// Returns ia2/ib2 ordered (isQueryTax, taxString, simToQuery, rowIndex) all descending.
template <class SimAFn, class SimBFn>
inline void buildMatchedPairs(int rowsA, const std::vector<int32_t>& rankA, int32_t qRankA,
                              int rowsB, const std::vector<int32_t>& rankB, int32_t qRankB,
                              const std::vector<int32_t>& countA, const std::vector<int32_t>& countB,
                              SimAFn&& simA, SimBFn&& simB,
                              std::vector<int32_t>& ia2, std::vector<int32_t>& ib2) {
  const int S = (int)countA.size();
  if (S == 0) { ia2.clear(); ib2.clear(); return; }

  std::vector<int32_t> offA((size_t)S + 1, 0), offB((size_t)S + 1, 0);
  size_t totalKeep = 0;
  for (int s = 0; s < S; ++s) {
    offA[(size_t)s + 1] = offA[(size_t)s] + countA[(size_t)s];
    offB[(size_t)s + 1] = offB[(size_t)s] + countB[(size_t)s];
    totalKeep += (size_t)std::min(countA[(size_t)s], countB[(size_t)s]);
  }
  std::vector<int32_t> rowsByA((size_t)offA[(size_t)S]);
  std::vector<int32_t> rowsByB((size_t)offB[(size_t)S]);
  std::vector<int32_t> curA = offA, curB = offB;
  for (int r = 0; r < rowsA; ++r) {
    const int32_t s = rankA[(size_t)r];
    if (s >= 0) rowsByA[(size_t)curA[(size_t)s]++] = r;
  }
  for (int r = 0; r < rowsB; ++r) {
    const int32_t s = rankB[(size_t)r];
    if (s >= 0) rowsByB[(size_t)curB[(size_t)s]++] = r;
  }

  // Within each bucket, rows were inserted in ascending row index order.
  // For unique buckets (count == 1) no sim or sort is needed.
  // For duplicate buckets, sort by (sim DESC, rowIdx DESC).
  for (int s = 0; s < S; ++s) {
    const int na = countA[(size_t)s];
    if (na > 1) sortBucketBySimDesc(rowsByA.data() + offA[(size_t)s], na, simA);
    const int nb = countB[(size_t)s];
    if (nb > 1) sortBucketBySimDesc(rowsByB.data() + offB[(size_t)s], nb, simB);
  }

  ia2.clear(); ib2.clear();
  ia2.reserve(totalKeep); ib2.reserve(totalKeep);
  auto emitSide = [&](std::vector<int32_t>& out, int32_t qRank,
                      const std::vector<int32_t>& off, const std::vector<int32_t>& rowsBy) {
    auto emitBucket = [&](int s) {
      const int k = std::min(countA[(size_t)s], countB[(size_t)s]);
      const int32_t* p = rowsBy.data() + off[(size_t)s];
      out.insert(out.end(), p, p + k);
    };
    if (qRank >= 0) emitBucket(qRank);
    for (int s = S - 1; s >= 0; --s) {
      if (s != qRank) emitBucket(s);
    }
  };
  emitSide(ia2, qRankA, offA, rowsByA);
  emitSide(ib2, qRankB, offB, rowsByB);
}

inline uint64_t hashSv64(std::string_view sv) noexcept {
  const char* p = sv.data();
  size_t n = sv.size();
  uint64_t h = 0xcbf29ce484222325ULL ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL);
  while (n >= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h = (h ^ w) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 31;
    p += 8;
    n -= 8;
  }
  if (n > 0) {
    uint64_t w = 0;
    std::memcpy(&w, p, n);
    h = (h ^ w) * 0x94d049bb133111ebULL;
  }
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  return h;
}

// Compute shared tax ranks (0..S-1 in strictly ascending string order) for two string_view tax arrays.
// Uses a flat open-addressed hash table (zero per-entry heap allocations).
inline void computeSharedStringRanks(const std::vector<std::string_view>& taxA,
                                     const std::vector<std::string_view>& taxB,
                                     std::vector<int32_t>& rankA, std::vector<int32_t>& rankB,
                                     std::vector<int32_t>& countA, std::vector<int32_t>& countB,
                                     int32_t& qRankA, int32_t& qRankB) {
  const int rowsA = (int)taxA.size();
  const int rowsB = (int)taxB.size();
  rankA.assign((size_t)rowsA, -1);
  rankB.assign((size_t)rowsB, -1);
  countA.clear(); countB.clear();
  qRankA = -1; qRankB = -1;
  if (rowsA == 0 || rowsB == 0) return;

  size_t cap = 16;
  const size_t minCap = std::max<size_t>(16, (size_t)rowsB * 2);
  while (cap < minCap) cap <<= 1;
  const size_t mask = cap - 1;
  struct Slot { uint64_t hash; int32_t id; };
  std::vector<Slot> table(cap, {0, -1});

  std::vector<int32_t> rawB((size_t)rowsB, -1);
  std::vector<std::string_view> uniqB;
  uniqB.reserve((size_t)rowsB);
  for (int r = 0; r < rowsB; ++r) {
    const std::string_view t = taxB[(size_t)r];
    if (t.empty()) continue;
    const uint64_t h = hashSv64(t);
    size_t idx = (size_t)h & mask;
    for (;;) {
      const int32_t id = table[idx].id;
      if (id < 0) {
        const int32_t nid = (int32_t)uniqB.size();
        table[idx] = {h, nid};
        uniqB.push_back(t);
        rawB[(size_t)r] = nid;
        break;
      }
      if (table[idx].hash == h && uniqB[(size_t)id] == t) {
        rawB[(size_t)r] = id;
        break;
      }
      idx = (idx + 1) & mask;
    }
  }
  if (uniqB.empty()) return;

  std::vector<uint8_t> isShared(uniqB.size(), 0);
  std::vector<int32_t> rawA((size_t)rowsA, -1);
  for (int r = 0; r < rowsA; ++r) {
    const std::string_view t = taxA[(size_t)r];
    if (t.empty()) continue;
    const uint64_t h = hashSv64(t);
    size_t idx = (size_t)h & mask;
    for (;;) {
      const int32_t id = table[idx].id;
      if (id < 0) break;
      if (table[idx].hash == h && uniqB[(size_t)id] == t) {
        rawA[(size_t)r] = id;
        isShared[(size_t)id] = 1;
        break;
      }
      idx = (idx + 1) & mask;
    }
  }

  std::vector<int32_t> sharedRawIds;
  sharedRawIds.reserve(uniqB.size());
  for (size_t i = 0; i < uniqB.size(); ++i) {
    if (isShared[i]) sharedRawIds.push_back((int32_t)i);
  }
  if (sharedRawIds.empty()) return;

  std::sort(sharedRawIds.begin(), sharedRawIds.end(), [&](int32_t x, int32_t y) {
    return uniqB[(size_t)x] < uniqB[(size_t)y];
  });
  std::vector<int32_t> rawToRank(uniqB.size(), -1);
  const int S = (int)sharedRawIds.size();
  for (int s = 0; s < S; ++s) rawToRank[(size_t)sharedRawIds[(size_t)s]] = s;

  countA.assign((size_t)S, 0);
  countB.assign((size_t)S, 0);
  for (int r = 0; r < rowsA; ++r) {
    const int32_t raw = rawA[(size_t)r];
    if (raw >= 0) {
      const int32_t s = rawToRank[(size_t)raw];
      rankA[(size_t)r] = s;
      ++countA[(size_t)s];
    }
  }
  for (int r = 0; r < rowsB; ++r) {
    const int32_t raw = rawB[(size_t)r];
    if (raw >= 0) {
      const int32_t s = rawToRank[(size_t)raw];
      if (s >= 0) {
        rankB[(size_t)r] = s;
        ++countB[(size_t)s];
      }
    }
  }
  if (rowsA > 0) qRankA = rankA[0];
  if (rowsB > 0) qRankB = rankB[0];
}

// Fast direct-mapped shared tax rank builder for compact uint32_t keys (0="", 1="query",
// else 6-digit 900000..999999 where ASCII string order == numeric order, and 'q' > '9').
inline bool computeSharedCompactRanks(const std::vector<uint32_t>& taxA,
                                      const std::vector<uint32_t>& taxB,
                                      std::vector<int32_t>& rankA, std::vector<int32_t>& rankB,
                                      std::vector<int32_t>& countA, std::vector<int32_t>& countB,
                                      int32_t& qRankA, int32_t& qRankB) {
  const int rowsA = (int)taxA.size();
  const int rowsB = (int)taxB.size();
  uint32_t minK = std::numeric_limits<uint32_t>::max(), maxK = 0;
  bool anyNumA = false, anyNumB = false;
  for (uint32_t k : taxA) {
    if (k >= 900000u) { if (k < minK) minK = k; if (k > maxK) maxK = k; anyNumA = true; }
  }
  for (uint32_t k : taxB) {
    if (k >= 900000u) { if (k < minK) minK = k; if (k > maxK) maxK = k; anyNumB = true; }
  }
  const bool hasQueryA = rowsA > 0 && taxA[0] == 1u;
  const bool hasQueryB = rowsB > 0 && taxB[0] == 1u;
  const uint32_t spanNum = (anyNumA && anyNumB) ? (maxK - minK + 1u) : 0u;
  if (spanNum > 131072u) return false;  // sparse range: fall back to string hash map

  const uint32_t span = spanNum + 1u;  // +1 slot at index spanNum for "query" (key == 1, > "999999")
  std::vector<uint8_t> seenB(span, 0), shared(span, 0);
  if (hasQueryB) seenB[spanNum] = 1;
  if (spanNum > 0) {
    for (uint32_t k : taxB) if (k >= minK && k <= maxK) seenB[k - minK] = 1;
  }
  if (hasQueryA && seenB[spanNum]) shared[spanNum] = 1;
  if (spanNum > 0) {
    for (uint32_t k : taxA) if (k >= minK && k <= maxK && seenB[k - minK]) shared[k - minK] = 1;
  }
  // Map dense slots to 0..S-1 in ascending ASCII string order (900000..999999 < "query")
  std::vector<int32_t> slotToRank(span, -1);
  int32_t S = 0;
  for (uint32_t i = 0; i < span; ++i) {
    if (shared[i]) slotToRank[i] = S++;
  }
  rankA.assign((size_t)rowsA, -1);
  rankB.assign((size_t)rowsB, -1);
  countA.assign((size_t)S, 0);
  countB.assign((size_t)S, 0);
  qRankA = -1; qRankB = -1;
  if (S == 0) return true;

  for (int r = 0; r < rowsA; ++r) {
    const uint32_t k = taxA[(size_t)r];
    int32_t s = -1;
    if (k == 1u) s = slotToRank[spanNum];
    else if (spanNum > 0 && k >= minK && k <= maxK) s = slotToRank[k - minK];
    if (s >= 0) { rankA[(size_t)r] = s; ++countA[(size_t)s]; }
  }
  for (int r = 0; r < rowsB; ++r) {
    const uint32_t k = taxB[(size_t)r];
    int32_t s = -1;
    if (k == 1u) s = slotToRank[spanNum];
    else if (spanNum > 0 && k >= minK && k <= maxK) s = slotToRank[k - minK];
    if (s >= 0) { rankB[(size_t)r] = s; ++countB[(size_t)s]; }
  }
  if (rowsA > 0) qRankA = rankA[0];
  if (rowsB > 0) qRankB = rankB[0];
  return true;
}

template <class T>
inline int countEqualRow(const T* a, const T* b, int w) {
  if constexpr (std::is_same_v<T, int8_t>) {
#if LF_RF3_X86_AVX512
    if (w >= 64 && rf3HasAvx512BwPopcnt()) return countEqualI8Avx512(a, b, w);
#endif
#if LF_RF3_X86_AVX2
    if (w >= 32 && lf::detail::hasAvx2Popcnt()) return countEqualI8Avx2(a, b, w);
#endif
#if LF_RF3_ARM_NEON
    if (w >= 16) return countEqualI8Neon(a, b, w);
#endif
  } else if constexpr (std::is_same_v<T, int>) {
#if LF_RF3_X86_AVX512
    if (w >= 16 && rf3HasAvx512BwPopcnt()) return countEqualI32Avx512(a, b, w);
#endif
#if LF_RF3_X86_AVX2
    if (w >= 8 && rf3HasAvx2()) return countEqualI32Avx2(a, b, w);
#endif
#if LF_RF3_ARM_NEON
    if (w >= 4) return countEqualI32Neon(a, b, w);
#endif
  }
  int same = 0;
  for (int k = 0; k < w; ++k) same += (a[k] == b[k]);
  return same;
}

template <class T>
inline bool isAllGapRow(const T* row, int w) {
  if constexpr (std::is_same_v<T, int8_t>) {
#if LF_RF3_X86_AVX512
    if (w >= 64 && rf3HasAvx512Bw()) return isAllGapI8Avx512(row, w);
#endif
#if LF_RF3_X86_AVX2
    if (w >= 32 && rf3HasAvx2()) return isAllGapI8Avx2(row, w);
#endif
#if LF_RF3_ARM_NEON
    if (w >= 16) return isAllGapI8Neon(row, w);
#endif
  } else if constexpr (std::is_same_v<T, int>) {
#if LF_RF3_X86_AVX512
    if (w >= 16 && rf3HasAvx512Bw()) return isAllGapI32Avx512(row, w);
#endif
#if LF_RF3_X86_AVX2
    if (w >= 8 && rf3HasAvx2()) return isAllGapI32Avx2(row, w);
#endif
#if LF_RF3_ARM_NEON
    if (w >= 4) return isAllGapI32Neon(row, w);
#endif
  }
  for (int k = 0; k < w; ++k) if (row[k] != (T)MSA_GAP) return false;
  return true;
}

// Result of index-only dense multi-entity join (no wide msa/ins/padded matrices allocated).
struct JoinIndexResult {
  std::vector<int32_t> pairedRows;               // row indices in final joined order where anyPaired != 0
  std::vector<std::vector<int32_t>> cols;        // cols[e][r] = source row in entity e, or -1 if padded
  std::vector<std::vector<int32_t>> keep;        // keep[e] = row indices (into cols) of entity e's unpaired non-gap rows
  size_t depth = 0;
};

template <class MsaVec>
inline const auto* msaDataPtr(const MsaVec& m) {
  if constexpr (std::is_same_v<MsaVec, CompactMsa>) return m.msa.get();
  else return m.msa.data();
}

template <class MsaVec, class TaxMode>
inline JoinIndexResult joinEntitiesByIndex(const std::vector<MsaVec>& entities, TaxMode /*tag*/,
                                           bool useCompactFast) {
  const size_t E = entities.size();
  JoinIndexResult res;
  if (E == 0) return res;

  struct State {
    int rows = 0;
    std::vector<std::vector<int32_t>> cols;
    std::vector<uint8_t> anyPaired;
    std::vector<uint32_t> taxKey;          // used when useCompactFast
    std::vector<std::string_view> taxStr;  // used when !useCompactFast
  } st;

  // String storage when falling back to string tax keys on compact entities
  std::vector<std::vector<std::string>> synthTax;
  if (!useCompactFast) {
    if constexpr (std::is_same_v<TaxMode, uint32_t>) {
      synthTax.resize(E);
      for (size_t e = 0; e < E; ++e) {
        const auto& tk = entities[e].taxKey;
        synthTax[e].resize(tk.size());
        for (size_t r = 0; r < tk.size(); ++r) {
          if (tk[r] == 1u) synthTax[e][r] = "query";
          else if (tk[r] >= 2u) synthTax[e][r] = std::to_string(tk[r]);
        }
      }
    }
  }
  auto entityTaxStr = [&](size_t e) -> std::vector<std::string_view> {
    std::vector<std::string_view> out;
    if constexpr (std::is_same_v<TaxMode, uint32_t>) {
      out.reserve(synthTax[e].size());
      for (const auto& s : synthTax[e]) out.emplace_back(s);
    } else {
      out.reserve(entities[e].tax.size());
      for (const auto& s : entities[e].tax) out.emplace_back(s);
    }
    return out;
  };

  st.rows = entities[0].rows;
  st.cols.resize(1);
  st.cols[0].resize((size_t)st.rows);
  std::iota(st.cols[0].begin(), st.cols[0].end(), 0);
  if constexpr (std::is_same_v<TaxMode, uint32_t>) {
    st.anyPaired.assign((size_t)st.rows, 0);
    if (useCompactFast) st.taxKey = entities[0].taxKey;
    else st.taxStr = entityTaxStr(0);
  } else {
    if (entities[0].anyPaired.empty()) st.anyPaired.assign((size_t)st.rows, 0);
    else st.anyPaired.assign(entities[0].anyPaired.begin(), entities[0].anyPaired.end());
    st.taxStr = entityTaxStr(0);
  }

  std::vector<int32_t> rankA, rankB, countA, countB, ia2, ib2, ua, ub;
  std::vector<uint8_t> usedA, usedB;

  for (size_t e = 1; e < E; ++e) {
    const auto& right = entities[e];
    int32_t qRankA = -1, qRankB = -1;
    std::vector<std::string_view> rTaxStr;

    bool didFast = false;
    if constexpr (std::is_same_v<TaxMode, uint32_t>) {
      if (useCompactFast) {
        didFast = computeSharedCompactRanks(st.taxKey, right.taxKey, rankA, rankB, countA, countB, qRankA, qRankB);
      }
    }
    if (!didFast) {
      if constexpr (std::is_same_v<TaxMode, uint32_t>) {
        if (st.taxStr.empty() && !st.taxKey.empty()) {
          // Rare switch from compact fast to string fallback mid-join
          synthTax.resize(E);
          for (size_t ee = 0; ee < E; ++ee) {
            const auto& tk = entities[ee].taxKey;
            synthTax[ee].resize(tk.size());
            for (size_t r = 0; r < tk.size(); ++r) {
              if (tk[r] == 1u) synthTax[ee][r] = "query";
              else if (tk[r] >= 2u) synthTax[ee][r] = std::to_string(tk[r]);
            }
          }
          st.taxStr.resize((size_t)st.rows);
          for (int r = 0; r < st.rows; ++r) {
            const uint32_t k = st.taxKey[(size_t)r];
            if (k == 1u) st.taxStr[(size_t)r] = "query";
            else if (k >= 2u) {
              for (size_t ee = 0; ee < e; ++ee) {
                const int32_t sr = st.cols[ee][(size_t)r];
                if (sr >= 0 && entities[ee].taxKey[(size_t)sr] == k) {
                  st.taxStr[(size_t)r] = synthTax[ee][(size_t)sr];
                  break;
                }
              }
            }
          }
          useCompactFast = false;
        }
      }
      rTaxStr = entityTaxStr(e);
      computeSharedStringRanks(st.taxStr, rTaxStr, rankA, rankB, countA, countB, qRankA, qRankB);
    }

    auto simLeft = [&](int r) -> int {
      int same = 0;
      for (size_t k = 0; k < e; ++k) {
        const auto& ek = entities[k];
        const auto* ekData = msaDataPtr(ek);
        const int32_t sr = st.cols[k][(size_t)r];
        const int32_t sq = st.cols[k][0];
        if (sr >= 0 && sq >= 0) {
          same += countEqualRow(ekData + (size_t)sr * (size_t)ek.width,
                                ekData + (size_t)sq * (size_t)ek.width, ek.width);
        } else if (sr < 0 && sq < 0) {
          same += ek.width;
        } else {
          const int32_t live = sr >= 0 ? sr : sq;
          const auto* row = ekData + (size_t)live * (size_t)ek.width;
          for (int c = 0; c < ek.width; ++c) same += (row[c] == MSA_GAP);
        }
      }
      return same;
    };
    auto simRight = [&](int r) -> int {
      const auto* rData = msaDataPtr(right);
      return countEqualRow(rData + (size_t)r * (size_t)right.width, rData, right.width);
    };

    buildMatchedPairs(st.rows, rankA, qRankA, right.rows, rankB, qRankB,
                      countA, countB, simLeft, simRight, ia2, ib2);

    usedA.assign((size_t)st.rows, 0);
    usedB.assign((size_t)right.rows, 0);
    for (int32_t r : ia2) usedA[(size_t)r] = 1;
    for (int32_t r : ib2) usedB[(size_t)r] = 1;
    ua.clear(); ub.clear();
    ua.reserve((size_t)st.rows - ia2.size());
    ub.reserve((size_t)right.rows - ib2.size());
    for (int r = 0; r < st.rows; ++r) if (!usedA[(size_t)r]) ua.push_back(r);
    for (int r = 0; r < right.rows; ++r) if (!usedB[(size_t)r]) ub.push_back(r);

    const int nPaired = (int)ia2.size();
    const int nUa = (int)ua.size();
    const int nUb = (int)ub.size();
    const int newRows = nPaired + nUa + nUb;

    std::vector<std::vector<int32_t>> newCols(e + 1);
    for (size_t k = 0; k < e; ++k) {
      auto& dst = newCols[k];
      const auto& src = st.cols[k];
      dst.resize((size_t)newRows);
      int pos = 0;
      for (int i = 0; i < nPaired; ++i, ++pos) dst[(size_t)pos] = src[(size_t)ia2[(size_t)i]];
      for (int i = 0; i < nUa; ++i, ++pos) dst[(size_t)pos] = src[(size_t)ua[(size_t)i]];
      for (int i = 0; i < nUb; ++i, ++pos) dst[(size_t)pos] = -1;
    }
    {
      auto& dst = newCols[e];
      dst.resize((size_t)newRows);
      int pos = 0;
      for (int i = 0; i < nPaired; ++i, ++pos) dst[(size_t)pos] = ib2[(size_t)i];
      for (int i = 0; i < nUa; ++i, ++pos) dst[(size_t)pos] = -1;
      for (int i = 0; i < nUb; ++i, ++pos) dst[(size_t)pos] = ub[(size_t)i];
    }

    std::vector<uint8_t> newAp((size_t)newRows, 0);
    if (nPaired > 0) std::memset(newAp.data(), 1, (size_t)nPaired);
    for (int i = 0; i < nUa; ++i) newAp[(size_t)(nPaired + i)] = st.anyPaired[(size_t)ua[(size_t)i]];

    if constexpr (std::is_same_v<TaxMode, uint32_t>) {
      if (useCompactFast) {
        std::vector<uint32_t> newTax((size_t)newRows, 0);
        int pos = 0;
        for (int i = 0; i < nPaired; ++i, ++pos) newTax[(size_t)pos] = st.taxKey[(size_t)ia2[(size_t)i]];
        for (int i = 0; i < nUa; ++i, ++pos) newTax[(size_t)pos] = st.taxKey[(size_t)ua[(size_t)i]];
        for (int i = 0; i < nUb; ++i, ++pos) newTax[(size_t)pos] = right.taxKey[(size_t)ub[(size_t)i]];
        st.taxKey.swap(newTax);
      } else {
        std::vector<std::string_view> newTax((size_t)newRows);
        int pos = 0;
        for (int i = 0; i < nPaired; ++i, ++pos) newTax[(size_t)pos] = st.taxStr[(size_t)ia2[(size_t)i]];
        for (int i = 0; i < nUa; ++i, ++pos) newTax[(size_t)pos] = st.taxStr[(size_t)ua[(size_t)i]];
        for (int i = 0; i < nUb; ++i, ++pos) newTax[(size_t)pos] = rTaxStr[(size_t)ub[(size_t)i]];
        st.taxStr.swap(newTax);
      }
    } else {
      std::vector<std::string_view> newTax((size_t)newRows);
      int pos = 0;
      for (int i = 0; i < nPaired; ++i, ++pos) newTax[(size_t)pos] = st.taxStr[(size_t)ia2[(size_t)i]];
      for (int i = 0; i < nUa; ++i, ++pos) newTax[(size_t)pos] = st.taxStr[(size_t)ua[(size_t)i]];
      for (int i = 0; i < nUb; ++i, ++pos) newTax[(size_t)pos] = rTaxStr[(size_t)ub[(size_t)i]];
      st.taxStr.swap(newTax);
    }

    st.rows = newRows;
    st.cols.swap(newCols);
    st.anyPaired.swap(newAp);
  }

  std::vector<int32_t> unpairedRows;
  res.pairedRows.reserve((size_t)st.rows);
  unpairedRows.reserve((size_t)st.rows);
  for (int r = 0; r < st.rows; ++r) {
    (st.anyPaired[(size_t)r] ? res.pairedRows : unpairedRows).push_back(r);
  }
  res.keep.resize(E);
  auto filterEntity = [&](size_t e) {
    const auto& ent = entities[e];
    const auto& col = st.cols[e];
    std::vector<uint8_t> gapCache((size_t)ent.rows, 2);  // 2 = unknown, 1 = all gap, 0 = non-gap
    auto& dst = res.keep[e];
    dst.reserve(unpairedRows.size());
    for (int32_t r : unpairedRows) {
      const int32_t sr = col[(size_t)r];
      if (sr < 0) continue;
      uint8_t g = gapCache[(size_t)sr];
      if (g == 2) {
        g = isAllGapRow(msaDataPtr(ent) + (size_t)sr * (size_t)ent.width, ent.width) ? 1 : 0;
        gapCache[(size_t)sr] = g;
      }
      if (!g) dst.push_back(r);
    }
  };
  if (E >= 2 && unpairedRows.size() >= 1024) {
    detail::parallelFor(E, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t e = lo; e < hi; ++e) filterEntity(e);
    });
  } else {
    for (size_t e = 0; e < E; ++e) filterEntity(e);
  }
  size_t depth = 0;
  for (size_t e = 0; e < E; ++e) depth = std::max(depth, res.keep[e].size());
  res.depth = depth;
  res.cols.swap(st.cols);
  return res;
}

}  // namespace rf3_detail

// one entity's a3m rows, parsed (AF3's a3m parser: capitals and '-' columns, the lower-case before a column its count)
inline Rf3Msa rf3EntityMsaFromRecords(const std::vector<std::pair<std::string, std::string>>& P,
                                      const std::vector<std::pair<std::string, std::string>>& U,
                                      const std::string& sequence, bool rna) {
  std::vector<std::pair<std::string_view, std::string>> kept;
  kept.reserve(std::min<size_t>(P.size() + U.size() + 1, 10000));
  auto stripView = [](const std::string& s) -> std::string_view {
    size_t a = s.find_first_not_of(" \t\r");
    if (a == std::string::npos) return {};
    size_t z = s.find_last_not_of(" \t\r");
    return std::string_view(s.data() + a, z - a + 1);
  };
  bool hadPaired = false;
  for (size_t r = 0; r < P.size() && kept.size() < 10000; ++r) {
    if (std::any_of(P[r].second.begin(), P[r].second.end(), [](char ch) { return ch >= 'A' && ch <= 'Z'; })) {
      hadPaired = true;
      std::string_view sv = stripView(P[r].second);
      if (!sv.empty()) kept.push_back({sv, r ? std::to_string(900000 + (long)r) : std::string()});
    }
  }
  for (size_t r = hadPaired ? 1 : 0; r < U.size() && kept.size() < 10000; ++r) {
    std::string_view sv = stripView(U[r].second);
    if (!sv.empty()) kept.push_back({sv, std::string()});
  }
  if (kept.empty()) kept.push_back({sequence, ""});
  const auto& pLut = rf3_detail::protLut();
  const auto& tokLut = rna ? rf3_detail::rnaLut() : pLut;
  Rf3Msa m;
  m.rows = (int)kept.size();
  int curW = rf3_detail::measureWidth(kept[0].first.data(), kept[0].first.data() + kept[0].first.size(), pLut);
  m.msa.resize((size_t)m.rows * (size_t)curW);
  m.ins.resize((size_t)m.rows * (size_t)curW);
  m.anyPaired.assign((size_t)m.rows, 0);
  for (int r = 0; r < m.rows; ++r) {
    const std::string_view sv = kept[(size_t)r].first;
    int col = 0;
    int* mRow = m.msa.data() + (size_t)r * (size_t)curW;
    int* iRow = m.ins.data() + (size_t)r * (size_t)curW;
    if (!rf3_detail::parseRowInto(sv.data(), sv.data() + sv.size(), pLut, tokLut, mRow, iRow, curW, col)) {
      int maxW = col;
      for (int rr = r; rr < m.rows; ++rr) {
        const std::string_view sx = kept[(size_t)rr].first;
        const int w = rf3_detail::measureWidth(sx.data(), sx.data() + sx.size(), pLut);
        if (w > maxW) maxW = w;
      }
      std::vector<int> newMsa((size_t)m.rows * (size_t)maxW, MSA_GAP);
      std::vector<int> newIns((size_t)m.rows * (size_t)maxW, 0);
      if (curW > 0) {
        for (int rr = 0; rr < r; ++rr) {
          std::memcpy(newMsa.data() + (size_t)rr * (size_t)maxW,
                      m.msa.data() + (size_t)rr * (size_t)curW, (size_t)curW * sizeof(int));
          std::memcpy(newIns.data() + (size_t)rr * (size_t)maxW,
                      m.ins.data() + (size_t)rr * (size_t)curW, (size_t)curW * sizeof(int));
        }
      }
      m.msa.swap(newMsa);
      m.ins.swap(newIns);
      curW = maxW;
      for (int rr = r; rr < m.rows; ++rr) {
        const std::string_view sx = kept[(size_t)rr].first;
        int c2 = 0;
        rf3_detail::parseRowInto(sx.data(), sx.data() + sx.size(), pLut, tokLut,
                                 m.msa.data() + (size_t)rr * (size_t)curW,
                                 m.ins.data() + (size_t)rr * (size_t)curW, curW, c2);
      }
      break;
    }
    if (col < curW) {
      std::fill(mRow + col, mRow + curW, MSA_GAP);
    }
  }
  m.width = curW;
  m.padded.assign((size_t)m.rows * (size_t)m.width, 0);
  m.tax.reserve((size_t)m.rows);
  m.tax.push_back("query");
  for (int r = 1; r < m.rows; ++r) m.tax.push_back(std::move(kept[(size_t)r].second));
  return m;
}
inline Rf3Msa rf3EntityMsa(const std::string& paired, const std::string& unpaired, const std::string& sequence, bool rna) {
  auto P = chaiFasta(paired), U = chaiFasta(unpaired);
  return rf3EntityMsaFromRecords(P, U, sequence, rna);
}

inline void validateRf3Msa(const Rf3Msa& m, const char* context = "rf3") {
  if (m.rows < 0 || m.width < 0)
    throw std::runtime_error(std::string(context) + ": negative Rf3Msa dimensions");
  const size_t r = (size_t)m.rows, w = (size_t)m.width;
  if (r > 0 && w > std::numeric_limits<size_t>::max() / r)
    throw std::runtime_error(std::string(context) + ": Rf3Msa dimensions overflow");
  const size_t cells = r * w;
  if (m.msa.size() != cells || m.ins.size() != cells || m.padded.size() != cells)
    throw std::runtime_error(std::string(context) + ": Rf3Msa matrix buffer size mismatch");
  if (m.tax.size() != r)
    throw std::runtime_error(std::string(context) + ": Rf3Msa tax size mismatch");
  if (!m.anyPaired.empty() && m.anyPaired.size() != r)
    throw std::runtime_error(std::string(context) + ": Rf3Msa anyPaired size mismatch");
}

inline Rf3Msa rf3Join(const Rf3Msa& a, const Rf3Msa& b) {
  validateRf3Msa(a, "rf3Join");
  validateRf3Msa(b, "rf3Join");
  if ((int64_t)a.width + (int64_t)b.width > INT_MAX)
    throw std::runtime_error("rf3Join: combined width overflows int");
  if ((int64_t)a.rows + (int64_t)b.rows > INT_MAX)
    throw std::runtime_error("rf3Join: combined rows overflow int");
  std::vector<std::string_view> taxA, taxB;
  taxA.reserve(a.tax.size());
  taxB.reserve(b.tax.size());
  for (const auto& t : a.tax) taxA.emplace_back(t);
  for (const auto& t : b.tax) taxB.emplace_back(t);

  // the rows whose TaxIDs are shared, sorted (is the query's TaxID, TaxID, identity to the query) descending - np.lexsort
  // is stable, so equal keys keep row order, and the reversal puts them last-first
  std::vector<int32_t> rankA, rankB, countA, countB, ia2, ib2;
  int32_t qRankA = -1, qRankB = -1;
  rf3_detail::computeSharedStringRanks(taxA, taxB, rankA, rankB, countA, countB, qRankA, qRankB);
  auto simA = [&](int r) {
    return rf3_detail::countEqualRow(a.msa.data() + (size_t)r * (size_t)a.width, a.msa.data(), a.width);
  };
  auto simB = [&](int r) {
    return rf3_detail::countEqualRow(b.msa.data() + (size_t)r * (size_t)b.width, b.msa.data(), b.width);
  };
  rf3_detail::buildMatchedPairs(a.rows, rankA, qRankA, b.rows, rankB, qRankB,
                                countA, countB, simA, simB, ia2, ib2);

  std::vector<uint8_t> usedA((size_t)a.rows, 0), usedB((size_t)b.rows, 0);
  for (int32_t r : ia2) usedA[(size_t)r] = 1;
  for (int32_t r : ib2) usedB[(size_t)r] = 1;
  std::vector<int32_t> ua, ub;
  ua.reserve((size_t)a.rows - ia2.size());
  ub.reserve((size_t)b.rows - ib2.size());
  for (int r = 0; r < a.rows; ++r) if (!usedA[(size_t)r]) ua.push_back(r);
  for (int r = 0; r < b.rows; ++r) if (!usedB[(size_t)r]) ub.push_back(r);

  Rf3Msa o;
  o.width = a.width + b.width;
  const size_t outRowsSz = ia2.size() + ua.size() + ub.size();
  if (outRowsSz > (size_t)INT_MAX)
    throw std::runtime_error("rf3Join: output rows overflow int");
  o.rows = (int)outRowsSz;
  if (o.rows > 0 && (size_t)o.width > std::numeric_limits<size_t>::max() / (size_t)o.rows)
    throw std::runtime_error("rf3Join: output cell count overflows size_t");
  const size_t totalCells = (size_t)o.rows * (size_t)o.width;
  o.msa.resize(totalCells);
  o.ins.resize(totalCells);
  o.padded.resize(totalCells);
  o.tax.reserve((size_t)o.rows);
  o.anyPaired.reserve((size_t)o.rows);
  auto put = [&](int to, const Rf3Msa& m, int from, int off) {
    if (m.width <= 0) return;
    const size_t d = (size_t)to * (size_t)o.width + (size_t)off;
    const size_t s = (size_t)from * (size_t)m.width;
    std::memcpy(o.msa.data() + d, m.msa.data() + s, (size_t)m.width * sizeof(int));
    std::memcpy(o.ins.data() + d, m.ins.data() + s, (size_t)m.width * sizeof(int));
    std::memcpy(o.padded.data() + d, m.padded.data() + s, (size_t)m.width);
  };
  auto fillGap = [&](int to, int off, int len) {
    if (len <= 0) return;
    const size_t d = (size_t)to * (size_t)o.width + (size_t)off;
    std::fill(o.msa.data() + d, o.msa.data() + d + len, MSA_GAP);
    std::memset(o.ins.data() + d, 0, (size_t)len * sizeof(int));
    std::memset(o.padded.data() + d, 1, (size_t)len);
  };
  int r = 0;
  for (size_t i = 0; i < ia2.size(); ++i, ++r) {
    put(r, a, ia2[i], 0);
    put(r, b, ib2[i], a.width);
    o.tax.push_back(a.tax[(size_t)ia2[i]]);
    o.anyPaired.push_back(1);
  }
  for (int32_t u : ua) {
    put(r, a, u, 0);
    fillGap(r, a.width, b.width);
    o.tax.push_back(a.tax[(size_t)u]);
    o.anyPaired.push_back(a.anyPaired.empty() ? 0 : a.anyPaired[(size_t)u]);
    ++r;
  }
  for (int32_t u : ub) {
    fillGap(r, 0, a.width);
    put(r, b, u, a.width);
    o.tax.push_back(b.tax[(size_t)u]);
    o.anyPaired.push_back(0);
    ++r;
  }
  return o;
}

// the dense join over the entities, back into each entity's own columns (with its isPaired)
inline std::vector<Rf3Msa> rf3JoinByTaxId(const std::vector<Rf3Msa>& msas) {
  if (msas.empty()) return {};
  for (const auto& m : msas) validateRf3Msa(m, "rf3JoinByTaxId");
  const auto plan = rf3_detail::joinEntitiesByIndex(msas, char{}, false);
  const size_t nPaired = plan.pairedRows.size();
  if (nPaired > (size_t)INT_MAX || plan.depth > (size_t)INT_MAX - nPaired)
    throw std::runtime_error("rf3JoinByTaxId: output rows overflow int");
  const int outRows = (int)(nPaired + plan.depth);
  std::vector<Rf3Msa> result;
  result.reserve(msas.size());
  const bool use512Inv =
#if LF_RF3_X86_AVX512
      rf3_detail::rf3HasAvx512Bw();
#else
      false;
#endif
  const bool use256Inv =
#if LF_RF3_X86_AVX2
      rf3_detail::rf3HasAvx2();
#else
      false;
#endif
  for (size_t e = 0; e < msas.size(); ++e) {
    const Rf3Msa& src = msas[e];
    const auto& col = plan.cols[e];
    Rf3Msa m;
    m.width = src.width;
    m.rows = outRows;
    if (m.rows > 0 && (size_t)m.width > std::numeric_limits<size_t>::max() / (size_t)m.rows)
      throw std::runtime_error("rf3JoinByTaxId: output cell count overflows size_t");
    const size_t total = (size_t)m.rows * (size_t)m.width;
    m.msa.resize(total);
    m.ins.resize(total);
    m.padded.resize(total);
    m.isPaired.assign(total, 0);
    if (m.width > 0) {
      int r = 0;
      for (int32_t p : plan.pairedRows) {
        const size_t d = (size_t)r * (size_t)m.width;
        const int32_t sr = col[(size_t)p];
        if (sr >= 0) {
          const size_t s = (size_t)sr * (size_t)src.width;
          std::memcpy(m.msa.data() + d, src.msa.data() + s, (size_t)m.width * sizeof(int));
          std::memcpy(m.ins.data() + d, src.ins.data() + s, (size_t)m.width * sizeof(int));
          std::memcpy(m.padded.data() + d, src.padded.data() + s, (size_t)m.width);
          rf3_detail::invertBoolBytes(m.isPaired.data() + d, src.padded.data() + s, m.width, use512Inv, use256Inv);
        } else {
          std::fill(m.msa.data() + d, m.msa.data() + d + m.width, MSA_GAP);
          std::memset(m.ins.data() + d, 0, (size_t)m.width * sizeof(int));
          std::memset(m.padded.data() + d, 1, (size_t)m.width);
        }
        ++r;
      }
      for (int32_t u : plan.keep[e]) {
        const size_t d = (size_t)r * (size_t)m.width;
        const size_t s = (size_t)col[(size_t)u] * (size_t)src.width;
        std::memcpy(m.msa.data() + d, src.msa.data() + s, (size_t)m.width * sizeof(int));
        std::memcpy(m.ins.data() + d, src.ins.data() + s, (size_t)m.width * sizeof(int));
        std::memset(m.padded.data() + d, 0, (size_t)m.width);
        ++r;
      }
      if (r < m.rows) {
        const size_t d = (size_t)r * (size_t)m.width;
        const size_t rem = (size_t)(m.rows - r) * (size_t)m.width;
        std::fill(m.msa.data() + d, m.msa.data() + d + rem, MSA_GAP);
        std::memset(m.ins.data() + d, 0, rem * sizeof(int));
        std::memset(m.padded.data() + d, 1, rem);
      }
    }
    result.push_back(std::move(m));
  }
  return result;
}

// each fold chain's modifications as an entity key: (position, code) pairs in position order
template <class Mods>
inline std::vector<std::string> rf3ModificationKeys(const Mods& modifications, size_t chains) {
  std::vector<std::vector<std::pair<int, std::string>>> per(chains);
  for (auto& m : modifications)
    if (m.chain >= 0 && (size_t)m.chain < chains) per[m.chain].push_back({m.position, m.component.code});
  std::vector<std::string> out(chains);
  for (size_t c = 0; c < chains; ++c) {
    std::sort(per[c].begin(), per[c].end());
    for (auto& [position, code] : per[c]) out[c] += std::to_string(position) + ":" + code + ";";
  }
  return out;
}

// replaces the batch's MSA with RoseTTAFold3's (b.msaPaired, packed with the rows); `paired`/`unpaired` one per fold
// chain. False, the batch untouched, when no protein or RNA chain has an alignment. `modified` is each fold chain's
// modifications, written as a key (rf3ModificationKeys)
LF_PART_FN(6) bool applyRf3Msa(Batch& b, const std::vector<std::string>& sequences, const std::vector<std::string>& kinds,
                        const std::vector<std::string>& paired, const std::vector<std::string>& unpaired,
                        const std::vector<std::string>& modified,
                        const std::function<int*(size_t)>& allocPacked = {})
#if LF_PART_HAS(6)
{
  const int T = b.tokens;
  if (T < 0) throw std::runtime_error("applyRf3Msa: negative batch token count");
  using EntKey = std::tuple<std::string_view, std::string_view, std::string_view, std::string_view, std::string_view>;
  std::vector<EntKey> keys;
  std::vector<rf3_detail::CompactMsa> entities;
  std::vector<std::pair<int, int>> chainEntity;       // fold chain -> entity (ascending c)
  std::vector<rf3_detail::EntityScanSpec> entitySpecs;
  static const std::string_view kProtein("protein"), kRna("rna"), kEmpty;
  bool allSixDigit = true;
  for (size_t c = 0; c < sequences.size(); ++c) {
    const std::string_view kind = c < kinds.size() ? std::string_view(kinds[c]) : kProtein;
    if (kind != kProtein && kind != kRna) continue;
    const std::string_view pp = c < paired.size() ? std::string_view(paired[c]) : kEmpty;
    const std::string_view up = c < unpaired.size() ? std::string_view(unpaired[c]) : kEmpty;
    if (!rf3_detail::hasTwoRecords(pp) && !rf3_detail::hasTwoRecords(up)) continue;
    // (atomworks' entity is the chain's residue NAMES: a copy carrying a modified residue is an entity of its own,
    // which pairs with its unmodified copies, and a protein never shares one with an RNA chain of the same letters)
    const std::string_view mod = c < modified.size() ? std::string_view(modified[c]) : kEmpty;
    const EntKey key(kind, sequences[c], mod, pp, up);
    int eIdx = -1;
    for (size_t i = 0; i < keys.size(); ++i) {
      if (keys[i] == key) { eIdx = (int)i; break; }
    }
    if (eIdx < 0) {
      keys.push_back(key);
      entitySpecs.push_back({pp, up, sequences[c], kind == kRna});
      eIdx = (int)entitySpecs.size() - 1;
    }
    chainEntity.push_back({(int)c, eIdx});
  }
  if (entitySpecs.empty()) return false;
  const size_t tSz = (size_t)T;
  if (b.msa.size() < tSz || b.aatype.size() < tSz || b.asymId.size() < tSz ||
      b.residueIndex.size() < tSz || b.seqMask.size() < tSz ||
      b.profile.size() < tSz * RESTYPES || b.deletionMean.size() < tSz)
    throw std::runtime_error("applyRf3Msa: batch parallel arrays shorter than token count");
  const size_t nEnt = entitySpecs.size();
  {
    std::vector<std::vector<rf3_detail::RecSlice>> entityKept;
    rf3_detail::scanEntitiesParallel(entitySpecs, entityKept);
    rf3_detail::parseCompactEntitiesParallel(entitySpecs, entityKept, entities, /*lazyIns=*/true);
    for (size_t ei = 0; ei < nEnt; ++ei) {
      if (!entities[ei].sixDigitFast) allSixDigit = false;
    }
  }

  const bool singleEntity = (entities.size() == 1);
  rf3_detail::JoinIndexResult plan;
  int rows = 1;
  int nPaired = 0;
  if (singleEntity) {
    rows = std::max(1, entities[0].rows);                    // (1 + the rows past each query)
  } else {
    plan = rf3_detail::joinEntitiesByIndex(entities, uint32_t{}, allSixDigit);
    nPaired = (int)plan.pairedRows.size();
    rows = std::max(1, nPaired + (int)plan.depth);
  }

  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  for (int t = 0; t < T; ++t) if (query[(size_t)t] == MSA_GAP) query[(size_t)t] = (int8_t)b.aatype[(size_t)t];
  // an atomised residue (several tokens on one residue) reads no alignment
  std::vector<uint8_t> atomised((size_t)T, 0);
  if (T > 0) {
    size_t cap = 16;
    while (cap < (size_t)T * 2) cap <<= 1;
    const size_t mask = cap - 1;
    struct ResSlot { uint64_t key; int cnt; };
    std::vector<ResSlot> tab(cap, {0, 0});
    auto hashRes = [](uint64_t k) noexcept -> size_t {
      k ^= k >> 33;
      k *= 0xff51afd7ed558ccdULL;
      k ^= k >> 33;
      k *= 0xc4ceb9fe1a85ec53ULL;
      k ^= k >> 33;
      return (size_t)k;
    };
    auto resKey = [&](int t) noexcept -> uint64_t {
      return ((uint64_t)(uint32_t)b.asymId[(size_t)t] << 32) | (uint32_t)b.residueIndex[(size_t)t];
    };
    for (int t = 0; t < T; ++t) {
      const uint64_t k = resKey(t);
      size_t idx = hashRes(k) & mask;
      for (;;) {
        if (tab[idx].cnt == 0) { tab[idx] = {k, 1}; break; }
        if (tab[idx].key == k) { ++tab[idx].cnt; break; }
        idx = (idx + 1) & mask;
      }
    }
    for (int t = 0; t < T; ++t) {
      if (!(b.seqMask[(size_t)t] > 0)) continue;
      const uint64_t k = resKey(t);
      size_t idx = hashRes(k) & mask;
      for (;;) {
        if (tab[idx].key == k) { atomised[(size_t)t] = tab[idx].cnt > 1 ? 1 : 0; break; }
        idx = (idx + 1) & mask;
      }
    }
  }

  b.sequences = rows;
  const size_t totalCells = (size_t)rows * (size_t)T;

  // the profile and the insertion mean over the unpadded cells (row-major accumulation for cache locality;
  // m.ins is already clipped to [0, 255] in rf3EntityMsa, so b.deletionMatrix holds exact insertion counts)
  std::vector<int> counts((size_t)T * RESTYPES, 0);
  std::vector<uint64_t> delSums((size_t)T, 0);
  std::vector<int> liveCounts((size_t)T, 0);

  auto clampRestype = [](int v) -> int {
    return v <= 0 ? 0 : (v >= RESTYPES ? RESTYPES - 1 : v);
  };

  bool allMaskOn = true;
  for (int t = 0; t < T; ++t) {
    const int8_t qv = query[(size_t)t];
    if (!(b.seqMask[(size_t)t] > 0)) allMaskOn = false;
    liveCounts[(size_t)t] = 1;
    counts[(size_t)t * RESTYPES + clampRestype((int)qv)] = 1;
  }
  const bool usePrepack = (bool)allocPacked;
  int* pkDst = nullptr;
  std::vector<int> baseRow, queryRow;
  if (usePrepack) {
    baseRow.resize((size_t)T);
    queryRow.resize((size_t)T);
    for (int t = 0; t < T; ++t) {
      const int maskBit = b.seqMask[(size_t)t] > 0 ? (1 << 16) : 0;
      baseRow[(size_t)t] = (int)MSA_GAP | maskBit;
      queryRow[(size_t)t] = ((int)(uint8_t)query[(size_t)t]) | maskBit | (1 << 17);
    }
    std::vector<int8_t>{}.swap(b.msa);
    std::vector<uint8_t>{}.swap(b.deletionMatrix);
    std::vector<uint8_t>{}.swap(b.msaMask);
    std::vector<int>{}.swap(b.msaPaired);
    if (totalCells > 0 && !(pkDst = allocPacked(totalCells))) throw std::runtime_error("no room for the packed alignment");
  } else {
    auto initMask = [&]() {
      if (allMaskOn) {
        b.msaMask.assign(totalCells, 1);
      } else {
        b.msaMask.resize(totalCells);
        for (int t = 0; t < T; ++t) b.msaMask[(size_t)t] = b.seqMask[(size_t)t] > 0 ? 1 : 0;
        for (int r = 1; r < rows; ++r)
          std::memcpy(b.msaMask.data() + (size_t)r * (size_t)T, b.msaMask.data(), (size_t)T);
      }
    };
    if (totalCells >= (size_t)262144) {
      detail::parallelFor(4, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t k = lo; k < hi; ++k) {
          if (k == 0) b.msaPaired.assign(totalCells, 0);
          else if (k == 1) b.msa.assign(totalCells, MSA_GAP);
          else if (k == 2) b.deletionMatrix.assign(totalCells, 0);
          else initMask();
        }
      });
    } else {
      b.msa.assign(totalCells, MSA_GAP);
      b.deletionMatrix.assign(totalCells, 0);
      b.msaPaired.assign(totalCells, 0);
      initMask();
    }
    for (int t = 0; t < T; ++t) {
      b.msa[(size_t)t] = query[(size_t)t];
      b.msaPaired[(size_t)t] = 1;
    }
  }

  // (a fold chain's tokens by their ORIGINAL chain: rf3's asym_id ranks the units by their ids as text, so chain c is
  // not asym c + 1 when the ids are out of order - featurise.h)
  const std::vector<int>& chainOf = b.outputAsymId.size() >= (size_t)T ? b.outputAsymId : b.asymId;
  struct Rf3Span { int t0, c0, len, selOff; };
  struct ChainScatterPlan { int e; std::vector<Rf3Span> spans; };
  std::vector<ChainScatterPlan> scatterPlans;
  scatterPlans.reserve(chainEntity.size());
  int coveredTokens = 0;
  struct EntStatsCache {
    int entity = -1, nSel = 0, liveRows = 0;
    std::vector<int> selCols;
    std::vector<int> counts;
    std::vector<uint64_t> del64;
  };
  std::vector<EntStatsCache> statsCache;
  std::vector<int> sel, selCols;
  std::vector<int> localCounts;
  std::vector<uint64_t> localDel64;

  // Build per-chain contiguous spans (handles PTMs/atomised residues as multiple spans instead of scalar fallback)
  // and compute per-entity profile/deletion stats once per unique (entity, selCols) in 32-stride L1-hot tiles.
  for (const auto& [c, e] : chainEntity) {
    const rf3_detail::CompactMsa& m = entities[(size_t)e];
    sel.clear();
    selCols.clear();
    int colMax = -1;
    for (int t = 0; t < T; ++t) {
      if (b.seqMask[(size_t)t] > 0 && chainOf[(size_t)t] == c + 1 && !atomised[(size_t)t]) {
        const int64_t col64 = (int64_t)b.residueIndex[(size_t)t] - 1;
        const int col = (col64 >= 0 && col64 <= INT_MAX) ? (int)col64 : -1;
        sel.push_back(t);
        selCols.push_back(col);
        if (col > colMax) colMax = col;
      }
    }
    const int nSel = (int)sel.size();
    if (nSel == 0) continue;

    const int mRows = singleEntity ? m.rows : (nPaired + (int)plan.depth);
    if (m.width <= colMax) {
      const int add = mRows - 1;
      if (add > 0) {
        for (int t : sel) {
          liveCounts[(size_t)t] += add;
          counts[(size_t)t * RESTYPES + MSA_GAP] += add;
        }
      }
      continue;
    }

    std::vector<Rf3Span> spans;
    for (int i = 0; i < nSel; ++i) {
      const int col = selCols[(size_t)i];
      if (col < 0 || col >= m.width) continue;
      const int t = sel[(size_t)i];
      if (!spans.empty() && t == spans.back().t0 + spans.back().len &&
          col == spans.back().c0 + spans.back().len) {
        ++spans.back().len;
      } else {
        spans.push_back({t, col, 1, i});
      }
      ++coveredTokens;
    }
    scatterPlans.push_back({e, spans});

    const EntStatsCache* cached = nullptr;
    for (const auto& sc : statsCache) {
      if (sc.entity == e && sc.nSel == nSel && sc.selCols == selCols) { cached = &sc; break; }
    }
    if (cached) {
      for (int i = 0; i < nSel; ++i) {
        const int t = sel[(size_t)i];
        liveCounts[(size_t)t] += cached->liveRows;
        delSums[(size_t)t] += cached->del64[(size_t)i];
        int* cDst = counts.data() + (size_t)t * RESTYPES;
        const int* cSrc = cached->counts.data() + (size_t)i * RESTYPES;
        for (int k = 0; k < RESTYPES; ++k) cDst[k] += cSrc[k];
      }
      continue;
    }

    std::vector<int32_t> liveSrcRows;
    if (singleEntity) {
      if (mRows > 1) {
        liveSrcRows.resize((size_t)(mRows - 1));
        for (int r = 1; r < mRows; ++r) liveSrcRows[(size_t)(r - 1)] = r;
      }
    } else {
      const auto& colIdx = plan.cols[(size_t)e];
      const auto& keepE = plan.keep[(size_t)e];
      liveSrcRows.reserve((size_t)std::max(0, nPaired - 1) + keepE.size());
      for (int r = 1; r < nPaired; ++r) {
        const int32_t sr = colIdx[(size_t)plan.pairedRows[(size_t)r]];
        if (sr >= 0) liveSrcRows.push_back(sr);
      }
      for (size_t j = 0; j < keepE.size(); ++j) {
        if (nPaired + (int)j < 1) continue;
        const int32_t sr = colIdx[(size_t)keepE[j]];
        if (sr >= 0) liveSrcRows.push_back(sr);
      }
    }
    const int liveRows = (int)liveSrcRows.size();
    localCounts.assign((size_t)nSel * RESTYPES, 0);
    localDel64.assign((size_t)nSel, 0);
    if (liveRows > 0) {
      constexpr int kTile = 64;
      struct StatTile { int c0, len, selOff; };
      std::vector<StatTile> tiles;
      for (const auto& sp : spans) {
        for (int off = 0; off < sp.len; off += kTile)
          tiles.push_back({sp.c0 + off, std::min(kTile, sp.len - off), sp.selOff + off});
      }
      const bool inRange = m.msaInRange;
      const bool entAnyIns = m.anyIns;
      const uint8_t* entRowHasIns = m.rowHasIns.get();
      const size_t nLive = liveSrcRows.size();
      const size_t mw = (size_t)m.width;
      const bool use512Stat =
#if LF_RF3_X86_AVX512
          rf3_detail::rf3HasAvx512Bw();
#else
          false;
#endif
      const bool use256Stat =
#if LF_RF3_X86_AVX2
          rf3_detail::rf3HasAvx2();
#else
          false;
#endif
      auto addIns = [&](uint16_t* dTile, const uint8_t* is, int len) {
#if LF_RF3_X86_AVX512
        if (use512Stat && len >= 32) { rf3_detail::addInsTileAvx512(dTile, is, len); return; }
#else
        (void)use512Stat;
#endif
#if LF_RF3_X86_AVX2
        if (use256Stat && len >= 16) { rf3_detail::addInsTileAvx2(dTile, is, len); return; }
#else
        (void)use256Stat;
#endif
#if LF_RF3_ARM_NEON
        if (len >= 8) { rf3_detail::addInsTileNeon(dTile, is, len); return; }
#endif
        for (int k = 0; k < len; ++k) dTile[k] += is[k];
      };
      auto runTiles = [&](size_t tLo, size_t tHi, size_t) {
        for (size_t ti = tLo; ti < tHi; ++ti) {
          const int col0 = tiles[ti].c0, len = tiles[ti].len, sOff = tiles[ti].selOff;
          uint32_t colCnt[kTile][32] = {};
          uint64_t colDel[kTile] = {};
          for (size_t r0 = 0; r0 < nLive; r0 += 255) {
            const size_t rEnd = std::min(nLive, r0 + 255);
            uint8_t tile[kTile][32] = {};
            uint16_t dTile[kTile] = {};
            for (size_t ri = r0; ri < rEnd; ++ri) {
              const int32_t sr = liveSrcRows[ri];
              const size_t mOff = (size_t)sr * mw + (size_t)col0;
              const uint8_t* ms = reinterpret_cast<const uint8_t*>(m.msa.get() + mOff);
              uint8_t (*tc)[32] = tile;
              int k = 0;
              if (inRange) {
                for (; k + 4 <= len; k += 4, tc += 4) {
                  ++tc[0][ms[k + 0]]; ++tc[1][ms[k + 1]]; ++tc[2][ms[k + 2]]; ++tc[3][ms[k + 3]];
                }
                for (; k < len; ++k, ++tc) ++tc[0][ms[k]];
              } else {
                for (; k < len; ++k, ++tc) ++tc[0][clampRestype((int)(int8_t)ms[k])];
              }
              if (entAnyIns && entRowHasIns[(size_t)sr] != 0) {
                addIns(dTile, m.ins.get() + mOff, len);
              }
            }
            for (int k = 0; k < len; ++k) {
              colDel[k] += dTile[k];
              for (int q = 0; q < RESTYPES; ++q) colCnt[k][q] += tile[k][q];
            }
          }
          for (int k = 0; k < len; ++k) {
            localDel64[(size_t)(sOff + k)] = colDel[k];
            int* dst = localCounts.data() + (size_t)(sOff + k) * RESTYPES;
            for (int q = 0; q < RESTYPES; ++q) dst[q] = (int)colCnt[k][q];
          }
        }
      };
      if (tiles.size() >= 2 && nLive * (size_t)nSel >= (size_t)131072)
        detail::parallelFor(tiles.size(), 1, runTiles);
      else
        runTiles(0, tiles.size(), 0);
      for (int i = 0; i < nSel; ++i) {
        if (selCols[(size_t)i] < 0 || selCols[(size_t)i] >= m.width)
          localCounts[(size_t)i * RESTYPES + MSA_GAP] += liveRows;
      }
    }
    for (int i = 0; i < nSel; ++i) {
      const int t = sel[(size_t)i];
      liveCounts[(size_t)t] += liveRows;
      delSums[(size_t)t] += localDel64[(size_t)i];
      int* cDst = counts.data() + (size_t)t * RESTYPES;
      const int* cSrc = localCounts.data() + (size_t)i * RESTYPES;
      for (int k = 0; k < RESTYPES; ++k) cDst[k] += cSrc[k];
    }
    bool reusedLater = false;
    for (const auto& [c2, e2] : chainEntity) if (c2 > c && e2 == e) { reusedLater = true; break; }
    if (reusedLater) {
      statsCache.push_back({e, nSel, liveRows, selCols, localCounts, localDel64});
    }
  }

  // Single row-outer, chain-inner parallel scatter across all chains (packs directly into RawWords when prepacking).
  if (rows > 0 && T > 0) {
    const bool allCovered = (coveredTokens == T);
    const bool use512Pk =
#if LF_RF3_X86_AVX512
        pkDst != nullptr && rf3_detail::rf3HasAvx512Bw();
#else
        false;
#endif
    const bool use256Pk =
#if LF_RF3_X86_AVX2
        pkDst != nullptr && rf3_detail::rf3HasAvx2();
#else
        false;
#endif
    auto packRun = [&](int* dst, const int8_t* mSrc, const uint8_t* iSrc, size_t n, int flags) {
#if LF_RF3_X86_AVX512
      if (use512Pk && n >= 16) { rf3_detail::packRf3RunAvx512(dst, mSrc, iSrc, n, flags); return; }
#else
      (void)use512Pk;
#endif
#if LF_RF3_X86_AVX2
      if (use256Pk && n >= 8) { rf3_detail::packRf3RunAvx2(dst, mSrc, iSrc, n, flags); return; }
#else
      (void)use256Pk;
#endif
#if LF_RF3_ARM_NEON
      if (n >= 16) { rf3_detail::packRf3RunNeon(dst, mSrc, iSrc, n, flags); return; }
#endif
      for (size_t k = 0; k < n; ++k) dst[k] = ((int)(uint8_t)mSrc[k]) | ((int)iSrc[k] << 8) | flags;
    };
    auto packRunNoIns = [&](int* dst, const int8_t* mSrc, size_t n, int flags) {
#if LF_RF3_X86_AVX512
      if (use512Pk && n >= 16) { rf3_detail::packRf3NoInsAvx512(dst, mSrc, n, flags); return; }
#else
      (void)use512Pk;
#endif
#if LF_RF3_X86_AVX2
      if (use256Pk && n >= 8) { rf3_detail::packRf3NoInsAvx2(dst, mSrc, n, flags); return; }
#else
      (void)use256Pk;
#endif
#if LF_RF3_ARM_NEON
      if (n >= 16) { rf3_detail::packRf3NoInsNeon(dst, mSrc, n, flags); return; }
#endif
      for (size_t k = 0; k < n; ++k) dst[k] = ((int)(uint8_t)mSrc[k]) | flags;
    };
    auto fillGap = [&](int* dst, size_t n) {
      constexpr int kGapWord = (int)MSA_GAP | (1 << 16);
#if LF_RF3_X86_AVX512
      if (use512Pk && n >= 16) { rf3_detail::fillInt32Rf3Avx512(dst, n, kGapWord); return; }
#endif
#if LF_RF3_X86_AVX2
      if (use256Pk && n >= 8) { rf3_detail::fillInt32Rf3Avx2(dst, n, kGapWord); return; }
#endif
#if LF_RF3_ARM_NEON
      if (n >= 4) { rf3_detail::fillInt32Rf3Neon(dst, n, kGapWord); return; }
#endif
      std::fill_n(dst, n, kGapWord);
    };
    auto scatterRows = [&](size_t lo, size_t hi, size_t) {
      for (size_t ur = lo; ur < hi; ++ur) {
        const int r = (int)ur;
        const size_t rOff = ur * (size_t)T;
        if (pkDst) {
          int* pkRow = pkDst + rOff;
          if (r == 0) { std::memcpy(pkRow, queryRow.data(), (size_t)T * sizeof(int)); continue; }
          if (!allCovered) std::memcpy(pkRow, baseRow.data(), (size_t)T * sizeof(int));
          for (const auto& cp : scatterPlans) {
            const rf3_detail::CompactMsa& m = entities[(size_t)cp.e];
            int32_t srcRow = -1;
            bool isPairedCell = false;
            if (singleEntity) {
              if (r < m.rows) srcRow = r;
            } else if (r < nPaired) {
              srcRow = plan.cols[(size_t)cp.e][(size_t)plan.pairedRows[(size_t)r]];
              isPairedCell = true;
            } else {
              const size_t j = (size_t)(r - nPaired);
              if (j < plan.keep[(size_t)cp.e].size()) srcRow = plan.cols[(size_t)cp.e][(size_t)plan.keep[(size_t)cp.e][j]];
            }
            if (srcRow < 0) {
              if (allCovered) for (const auto& sp : cp.spans) fillGap(pkRow + sp.t0, (size_t)sp.len);
              continue;
            }
            const size_t mOff = (size_t)srcRow * (size_t)m.width;
            const int8_t* mSrc = m.msa.get() + mOff;
            const bool hasInsRow = m.anyIns && m.rowHasIns[(size_t)srcRow] != 0;
            const int flags = (1 << 16) | (isPairedCell ? (1 << 17) : 0);
            if (hasInsRow) {
              const uint8_t* iSrc = m.ins.get() + mOff;
              for (const auto& sp : cp.spans) packRun(pkRow + sp.t0, mSrc + sp.c0, iSrc + sp.c0, (size_t)sp.len, flags);
            } else {
              for (const auto& sp : cp.spans) packRunNoIns(pkRow + sp.t0, mSrc + sp.c0, (size_t)sp.len, flags);
            }
          }
          continue;
        }
        if (r == 0) continue;
        int8_t* mDst = b.msa.data() + rOff;
        uint8_t* dDst = b.deletionMatrix.data() + rOff;
        int* pDst = b.msaPaired.data() + rOff;
        for (const auto& cp : scatterPlans) {
          const rf3_detail::CompactMsa& m = entities[(size_t)cp.e];
          int32_t srcRow = -1;
          bool isPairedCell = false;
          if (singleEntity) {
            if (r < m.rows) srcRow = r;
          } else if (r < nPaired) {
            srcRow = plan.cols[(size_t)cp.e][(size_t)plan.pairedRows[(size_t)r]];
            isPairedCell = true;
          } else {
            const size_t j = (size_t)(r - nPaired);
            if (j < plan.keep[(size_t)cp.e].size()) srcRow = plan.cols[(size_t)cp.e][(size_t)plan.keep[(size_t)cp.e][j]];
          }
          if (srcRow < 0) continue;
          const size_t mOff = (size_t)srcRow * (size_t)m.width;
          const int8_t* mSrc = m.msa.get() + mOff;
          const bool hasInsRow = m.anyIns && m.rowHasIns[(size_t)srcRow] != 0;
          if (hasInsRow) {
            const uint8_t* iSrc = m.ins.get() + mOff;
            for (const auto& sp : cp.spans) {
              std::memcpy(mDst + sp.t0, mSrc + sp.c0, (size_t)sp.len);
              std::memcpy(dDst + sp.t0, iSrc + sp.c0, (size_t)sp.len);
              if (isPairedCell) std::fill_n(pDst + sp.t0, sp.len, 1);
            }
          } else {
            for (const auto& sp : cp.spans) {
              std::memcpy(mDst + sp.t0, mSrc + sp.c0, (size_t)sp.len);
              if (isPairedCell) std::fill_n(pDst + sp.t0, sp.len, 1);
            }
          }
        }
      }
    };
    if (totalCells >= (size_t)262144 && rows >= 256)
      detail::parallelFor((size_t)rows, 128, scatterRows);
    else
      scatterRows(0, (size_t)rows, 0);
  }

  for (int t = 0; t < T; ++t) {
    const int live = std::max(liveCounts[(size_t)t], 1);
    const int* col = counts.data() + (size_t)t * RESTYPES;
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = (float)((double)col[k] / live);
    // (atomworks transforms the mean as it does each cell's count - msa.py featurize_msa_like_af3:
    // `ins_mean = transform_ins_counts(ins_mean)`, 2/pi atan(m/3); RF3 reads deletion_mean that way)
    b.deletionMean[(size_t)t] = (float)(2 / 3.141592653589793 * jsmath::atan((double)delSums[(size_t)t] / live / 3));   // (Math.PI, Math.atan)
  }
  b.msaPairedBits = true;
  b.pairedRows = 0;
  return true;
}
#else
;
#endif

}  // namespace lf
