// af2/export_input.mjs, natively: AlphaFold 2's input for the CUDA port - the page's own features
// (shared/input/a3m-features.js makeA3mFeatures: the deduplicated alignment, a seeded choice of cluster centres and
// extra rows each pass, the masked centres, nearest-centre assignment, cluster profiles; query-only-features.js for
// the residue numbering and chain identity), one set a pass, and the atom37 template slots.
//
//   af2-featurise <out dir> --weights=<checkpoint or export dir> (--job=<AF3 job> | --sequence=A:B)
//                 [--a3m=<one or one a chain> [--paired-a3m=...] | --search] [--recycles=3] [--max-msa=512]
//                 [--max-extra=1024] [--seed=0] [--use-dropout] [--msa-mask=0.15] [--template-pad=zero|gap] [--template=<file>:<chain>[@<chain>][+...][,...]] [--template-search-chains=]
#pragma once
#include "feat_parts.h"
#include <array>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_AF2_X86_AVX2
#define LF_AF2_X86_AVX2 0
#elif !defined(LF_AF2_X86_AVX2)
#define LF_AF2_X86_AVX2 1
#endif
#if LF_AF2_X86_AVX2
#include <immintrin.h>
#endif
#if LF_AF2_X86_AVX2 && (defined(__GNUC__) || defined(__clang__)) && !defined(LF_AF2_X86_AVX512)
#define LF_AF2_X86_AVX512 1
#elif !LF_AF2_X86_AVX2
#undef LF_AF2_X86_AVX512
#define LF_AF2_X86_AVX512 0
#endif

#if defined(__aarch64__) && !defined(__CUDACC__) && !defined(LF_AF2_ARM_NEON)
#define LF_AF2_ARM_NEON 1
#elif !defined(__aarch64__) || defined(__CUDACC__)
#undef LF_AF2_ARM_NEON
#define LF_AF2_ARM_NEON 0
#endif
#if LF_AF2_ARM_NEON
#include <arm_neon.h>
#endif

#include "af2_seed.h"
#include "af3_export.h"
#include "checkpoint.h"
#include "weights_dir.h"
#include "jsmath.h"
#include "search.h"
#include "templates.h"

namespace lf {

// generator(seed) / randomGenerator: mulberry32
struct Mulberry {
  uint32_t state;
  explicit Mulberry(uint32_t seed) : state(seed) {}
  uint32_t nextU32() noexcept {
    state += 0x6d2b79f5u;
    uint32_t v = state;
    v = (uint32_t)((int64_t)(int32_t)(v ^ (v >> 15)) * (int64_t)(int32_t)(v | 1u));
    v ^= v + (uint32_t)((int64_t)(int32_t)(v ^ (v >> 7)) * (int64_t)(int32_t)(v | 61u));
    return v ^ (v >> 14);
  }
  double operator()() noexcept {
    return (double)nextU32() * (1.0 / 4294967296.0);
  }
};

struct Af2Pass {
  int centres = 0, extras = 0;      // msaSequences, extraSequences
  std::vector<float> msaFeat, msaMask, extraMsa, extraHasDeletion, extraDeletionValue, extraMsaMask;
};
struct Af2Features {
  int length = 0;
  std::vector<int> aatype, residueIndex, asymId, entityId, symId;
  std::vector<float> seqMask;
  bool chainAware = false;
  std::vector<Af2Pass> passes;
};

struct Af2RawPass {
  int centres = 0, extras = 0;
  RawWords msaFeat, msaMask, extraMsa, extraHasDeletion, extraDeletionValue, extraMsaMask;
};
struct Af2RawFeatures {
  int length = 0;
  std::vector<int> aatype, residueIndex, asymId, entityId, symId;
  std::vector<float> seqMask;
  bool chainAware = false;
  std::vector<Af2RawPass> passes;
};

struct Af2Options {
  bool chainAware = false;
  std::vector<int> chainLengths;
  std::vector<std::string> chainSequences;
  int recycles = 3, maxMsa = 508, maxExtra = 1024;
  double seed = 0;
  double maskFraction = 0.15;         // AF2's masked_msa replace fraction (a3m-features.js: maskFraction)
  bool multimerClustering = false;    // AF-Multimer's cluster profile: tied rows split, the centre weighed 1/L
};

namespace af2_detail {

inline uint64_t hashSeq(const char* data, size_t len) {
  const auto* p = (const uint8_t*)data;
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)len * 0xbf58476d1ce4e5b9ULL;
  while (len >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    h ^= v;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    p += 8;
    len -= 8;
  }
  if (len) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, len);
    h ^= tail;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
  }
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return h ? h : 1ULL;
}

inline int ctz32(uint32_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(x);
#else
  int n = 0;
  while ((x & 1u) == 0u) { x >>= 1; ++n; }
  return n;
#endif
}

inline int ctz64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(x);
#else
  int n = 0;
  while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
  return n;
#endif
}

inline int popcnt64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcountll(x);
#else
  int c = 0;
  while (x) { x &= x - 1ULL; ++c; }
  return c;
#endif
}

inline uint64_t lowBitsMask64(int n) noexcept {
  if (n <= 0) return 0ULL;
  if (n >= 64) return ~0ULL;
  return (1ULL << n) - 1ULL;
}

// 64-byte aligned RAII buffer of uint64_t words (avoids std::vector<__m256i> -Wignored-attributes warnings
// and guarantees 32/64-byte alignment for AVX2 aligned loads across all C++17+ toolchains).
struct AlignedU64Buf {
  uint64_t* ptr = nullptr;
  size_t count = 0;
  AlignedU64Buf() = default;
  explicit AlignedU64Buf(size_t n) { allocate(n); }
  AlignedU64Buf(const AlignedU64Buf&) = delete;
  AlignedU64Buf& operator=(const AlignedU64Buf&) = delete;
  AlignedU64Buf(AlignedU64Buf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
  AlignedU64Buf& operator=(AlignedU64Buf&& o) noexcept {
    if (this != &o) { reset(); ptr = o.ptr; count = o.count; o.ptr = nullptr; o.count = 0; }
    return *this;
  }
  ~AlignedU64Buf() { reset(); }
  void allocate(size_t n) {
    reset();
    if (n == 0) return;
    if (n > std::numeric_limits<size_t>::max() / sizeof(uint64_t)) throw std::bad_alloc();
    ptr = static_cast<uint64_t*>(::operator new(n * sizeof(uint64_t), std::align_val_t(64)));
    count = n;
  }
  void reset() noexcept {
    if (ptr) {
      ::operator delete(ptr, std::align_val_t(64));
      ptr = nullptr;
      count = 0;
    }
  }
  uint64_t* data() noexcept { return ptr; }
  const uint64_t* data() const noexcept { return ptr; }
};

// Scalar 64-centre bit-sliced Harley-Seal Carry-Save Adder (CSA) + MSB-first bitplane argmax.
// Computes exact Hamming similarity against 64 centres simultaneously in general-purpose registers,
// skipping all-gap 16-column blocks in two 64-bit comparisons and extracting exact argmax + ties
// directly in bitplanes without transposing.
inline void csa64(uint64_t& h, uint64_t& l, uint64_t a, uint64_t b, uint64_t c) noexcept {
  const uint64_t u = a ^ b;
  l = u ^ c;
  h = (a & b) | (u & c);
}

inline void rippleCarry64(uint64_t* planes, int fromBit, int nPlanes, uint64_t carry) noexcept {
  for (int b = fromBit; b < nPlanes && carry; ++b) {
    const uint64_t cur = planes[b];
    planes[b] = cur ^ carry;
    carry = cur & carry;
  }
}

inline void evalStrip16_64(const uint8_t* row, int len, const uint64_t* maskTable,
                           int nPlanes, uint64_t* planes) noexcept {
  uint64_t b0 = planes[0], b1 = planes[1], b2 = planes[2], b3 = planes[3];
  int r = 0;
  for (; r + 15 < len; r += 16) {
    uint64_t w0 = 0, w1 = 0;
    std::memcpy(&w0, row + r, 8);
    std::memcpy(&w1, row + r + 8, 8);
    if (w0 == 0x1515151515151515ULL && w1 == 0x1515151515151515ULL) continue;
    const uint64_t* m = maskTable + (size_t)r * 22;
    uint64_t t0, t1, f0, f1, e0, e1, c16;
    csa64(t0, b0, b0, m[0 * 22 + row[r + 0]],  m[1 * 22 + row[r + 1]]);
    csa64(t1, b0, b0, m[2 * 22 + row[r + 2]],  m[3 * 22 + row[r + 3]]);
    csa64(f0, b1, b1, t0, t1);
    csa64(t0, b0, b0, m[4 * 22 + row[r + 4]],  m[5 * 22 + row[r + 5]]);
    csa64(t1, b0, b0, m[6 * 22 + row[r + 6]],  m[7 * 22 + row[r + 7]]);
    csa64(f1, b1, b1, t0, t1);
    csa64(e0, b2, b2, f0, f1);

    csa64(t0, b0, b0, m[8 * 22 + row[r + 8]],   m[9 * 22 + row[r + 9]]);
    csa64(t1, b0, b0, m[10 * 22 + row[r + 10]], m[11 * 22 + row[r + 11]]);
    csa64(f0, b1, b1, t0, t1);
    csa64(t0, b0, b0, m[12 * 22 + row[r + 12]], m[13 * 22 + row[r + 13]]);
    csa64(t1, b0, b0, m[14 * 22 + row[r + 14]], m[15 * 22 + row[r + 15]]);
    csa64(f1, b1, b1, t0, t1);
    csa64(e1, b2, b2, f0, f1);

    csa64(c16, b3, b3, e0, e1);
    if (c16) rippleCarry64(planes, 4, nPlanes, c16);
  }
  planes[0] = b0; planes[1] = b1; planes[2] = b2; planes[3] = b3;
  for (; r < len; ++r) {
    const uint8_t aa = row[r];
    if (aa < 21) {
      const uint64_t x = maskTable[(size_t)r * 22 + aa];
      if (x) rippleCarry64(planes, 0, nPlanes, x);
    }
  }
}

inline int argmaxBitplanes64(const uint64_t* planes, int nPlanes, uint64_t validMask,
                             int& outScore, uint64_t& outMask) noexcept {
  uint64_t alive = validMask;
  int score = 0;
  for (int b = nPlanes - 1; b >= 0; --b) {
    const uint64_t cand = alive & planes[b];
    if (cand) {
      alive = cand;
      score |= (1 << b);
    }
  }
  outScore = score;
  outMask = alive;
  return alive ? ctz64(alive) : 0;
}

inline uint64_t eqBitplanes64(const uint64_t* planes, int nPlanes, uint64_t validMask, int target) noexcept {
  uint64_t eq = validMask;
  for (int b = 0; b < nPlanes && eq; ++b) {
    eq &= ((target >> b) & 1) ? planes[b] : ~planes[b];
  }
  return eq;
}

#if LF_AF2_X86_AVX2
inline bool af2HasAvx2() noexcept { return lf::detail::hasAvx2(); }

__attribute__((target("avx2")))
inline void csa256(__m256i& h, __m256i& l, __m256i a, __m256i b, __m256i c) noexcept {
  const __m256i u = _mm256_xor_si256(a, b);
  l = _mm256_xor_si256(u, c);
  h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
}

__attribute__((target("avx2")))
inline void rippleCarry256(__m256i* planes, int fromBit, int nPlanes, __m256i carry) noexcept {
  for (int b = fromBit; b < nPlanes; ++b) {
    if (_mm256_testz_si256(carry, carry)) return;
    const __m256i cur = planes[b];
    planes[b] = _mm256_xor_si256(cur, carry);
    carry = _mm256_and_si256(cur, carry);
  }
}

__attribute__((target("avx2"), always_inline))
inline __m256i csaBlock16_256(const uint8_t* rp, const __m256i* m,
                              __m256i& b0, __m256i& b1, __m256i& b2, __m256i& b3) noexcept {
  __m256i t0, t1, f0, f1, e0, e1, c16;
  csa256(t0, b0, b0, _mm256_load_si256(m + 0 * 22 + rp[0]),   _mm256_load_si256(m + 1 * 22 + rp[1]));
  csa256(t1, b0, b0, _mm256_load_si256(m + 2 * 22 + rp[2]),   _mm256_load_si256(m + 3 * 22 + rp[3]));
  csa256(f0, b1, b1, t0, t1);
  csa256(t0, b0, b0, _mm256_load_si256(m + 4 * 22 + rp[4]),   _mm256_load_si256(m + 5 * 22 + rp[5]));
  csa256(t1, b0, b0, _mm256_load_si256(m + 6 * 22 + rp[6]),   _mm256_load_si256(m + 7 * 22 + rp[7]));
  csa256(f1, b1, b1, t0, t1);
  csa256(e0, b2, b2, f0, f1);

  csa256(t0, b0, b0, _mm256_load_si256(m + 8 * 22 + rp[8]),   _mm256_load_si256(m + 9 * 22 + rp[9]));
  csa256(t1, b0, b0, _mm256_load_si256(m + 10 * 22 + rp[10]), _mm256_load_si256(m + 11 * 22 + rp[11]));
  csa256(f0, b1, b1, t0, t1);
  csa256(t0, b0, b0, _mm256_load_si256(m + 12 * 22 + rp[12]), _mm256_load_si256(m + 13 * 22 + rp[13]));
  csa256(t1, b0, b0, _mm256_load_si256(m + 14 * 22 + rp[14]), _mm256_load_si256(m + 15 * 22 + rp[15]));
  csa256(f1, b1, b1, t0, t1);
  csa256(e1, b2, b2, f0, f1);

  csa256(c16, b3, b3, e0, e1);
  return c16;
}

// Streaming 32-input AVX2 Harley-Seal CSA over 256 centres simultaneously.
// Keeps b0..b4 live in YMM registers (zero spills) so carry checks only fire once per 32 columns.
__attribute__((target("avx2")))
inline void evalStrip256(const uint8_t* row, int len, const uint64_t* maskTableU64,
                         int nPlanes, uint64_t* planesU64) noexcept {
  const __m256i* maskTable = reinterpret_cast<const __m256i*>(maskTableU64);
  __m256i* planes = reinterpret_cast<__m256i*>(planesU64);
  __m256i b0 = planes[0], b1 = planes[1], b2 = planes[2], b3 = planes[3], b4 = planes[4];
  const __m128i vGap = _mm_set1_epi8(21);
  int r = 0;
  for (; r + 31 < len; r += 32) {
    const bool g0 = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + r)), vGap)) == 0xFFFF;
    const bool g1 = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + r + 16)), vGap)) == 0xFFFF;
    if (g0 && g1) continue;
    __m256i c32;
    if (!g0 && !g1) {
      const __m256i c16a = csaBlock16_256(row + r, maskTable + (size_t)r * 22, b0, b1, b2, b3);
      const __m256i c16b = csaBlock16_256(row + r + 16, maskTable + (size_t)(r + 16) * 22, b0, b1, b2, b3);
      csa256(c32, b4, b4, c16a, c16b);
    } else if (!g0) {
      const __m256i c16a = csaBlock16_256(row + r, maskTable + (size_t)r * 22, b0, b1, b2, b3);
      c32 = _mm256_and_si256(b4, c16a);
      b4 = _mm256_xor_si256(b4, c16a);
    } else {
      const __m256i c16b = csaBlock16_256(row + r + 16, maskTable + (size_t)(r + 16) * 22, b0, b1, b2, b3);
      c32 = _mm256_and_si256(b4, c16b);
      b4 = _mm256_xor_si256(b4, c16b);
    }
    if (!_mm256_testz_si256(c32, c32)) rippleCarry256(planes, 5, nPlanes, c32);
  }
  if (r + 15 < len) {
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + r)), vGap)) != 0xFFFF) {
      const __m256i c16 = csaBlock16_256(row + r, maskTable + (size_t)r * 22, b0, b1, b2, b3);
      const __m256i c32 = _mm256_and_si256(b4, c16);
      b4 = _mm256_xor_si256(b4, c16);
      if (!_mm256_testz_si256(c32, c32)) rippleCarry256(planes, 5, nPlanes, c32);
    }
    r += 16;
  }
  planes[0] = b0; planes[1] = b1; planes[2] = b2; planes[3] = b3; planes[4] = b4;
  for (; r < len; ++r) {
    const uint8_t aa = row[r];
    if (aa < 21) {
      const __m256i x = _mm256_load_si256(maskTable + (size_t)r * 22 + aa);
      if (!_mm256_testz_si256(x, x)) rippleCarry256(planes, 0, nPlanes, x);
    }
  }
}

__attribute__((target("avx2")))
inline int argmaxBitplanes256(const uint64_t* planesU64, int nPlanes, const uint64_t validU64[4],
                              int& outScore, uint64_t outMask[4]) noexcept {
  const __m256i* planes = reinterpret_cast<const __m256i*>(planesU64);
  __m256i alive = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(validU64));
  int score = 0;
  for (int b = nPlanes - 1; b >= 0; --b) {
    const __m256i cand = _mm256_and_si256(alive, planes[b]);
    if (!_mm256_testz_si256(cand, cand)) {
      alive = cand;
      score |= (1 << b);
    }
  }
  outScore = score;
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(outMask), alive);
  for (int w = 0; w < 4; ++w) {
    if (outMask[w]) return w * 64 + ctz64(outMask[w]);
  }
  return 0;
}

__attribute__((target("avx2")))
inline void eqBitplanes256(const uint64_t* planesU64, int nPlanes, const uint64_t validU64[4],
                           int target, uint64_t outMask[4]) noexcept {
  const __m256i* planes = reinterpret_cast<const __m256i*>(planesU64);
  const __m256i allOnes = _mm256_set1_epi64x(-1LL);
  __m256i eq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(validU64));
  for (int b = 0; b < nPlanes; ++b) {
    if (_mm256_testz_si256(eq, eq)) break;
    const __m256i want = ((target >> b) & 1) ? planes[b] : _mm256_andnot_si256(planes[b], allOnes);
    eq = _mm256_and_si256(eq, want);
  }
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(outMask), eq);
}

__attribute__((target("avx2")))
inline void fillExtraRowAvx2(const uint8_t* er, const uint8_t* d8, int length,
                             bool rowOv, size_t baseCell,
                             const std::vector<std::pair<size_t, int>>& ov,
                             const float* delValLut255,
                             float* dstMsa, float* dstHasDel, float* dstDelVal) noexcept {
  const __m256i vZero = _mm256_setzero_si256();
  int r = 0;
  for (; r + 31 < length; r += 32) {
    const __m128i eLo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(er + r));
    const __m128i eHi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(er + r + 16));
    _mm256_storeu_ps(dstMsa + r + 0,  _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(eLo)));
    _mm256_storeu_ps(dstMsa + r + 8,  _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(eLo, 8))));
    _mm256_storeu_ps(dstMsa + r + 16, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(eHi)));
    _mm256_storeu_ps(dstMsa + r + 24, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(eHi, 8))));

    const __m256i vd = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d8 + r));
    if (!_mm256_testz_si256(vd, vd)) {
      uint32_t nz = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(vd, vZero));
      while (nz) {
        const int off = ctz32(nz);
        nz &= nz - 1u;
        const int col = r + off;
        const uint8_t dv = d8[col];
        dstHasDel[col] = 1.0f;
        if (dv < 255 || !rowOv) {
          dstDelVal[col] = delValLut255[dv];
        } else {
          const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)col);
          dstDelVal[col] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
        }
      }
    }
  }
  for (; r < length; ++r) {
    dstMsa[r] = (float)er[r];
    const uint8_t dv = d8[r];
    if (dv != 0) {
      dstHasDel[r] = 1.0f;
      if (dv < 255 || !rowOv) {
        dstDelVal[r] = delValLut255[dv];
      } else {
        const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)r);
        dstDelVal[r] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
      }
    }
  }
}

__attribute__((target("avx2")))
inline void fillFloatAvx2(float* dst, size_t n, float val) noexcept {
  const __m256 vv = _mm256_set1_ps(val);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm256_storeu_ps(dst + i + 0, vv);
    _mm256_storeu_ps(dst + i + 8, vv);
    _mm256_storeu_ps(dst + i + 16, vv);
    _mm256_storeu_ps(dst + i + 24, vv);
  }
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, vv);
  for (; i < n; ++i) dst[i] = val;
}

__attribute__((target("avx2")))
inline void fillExtraRowIntAvx2(const uint8_t* er, const uint8_t* d8, int length,
                                bool rowOv, size_t baseCell,
                                const std::vector<std::pair<size_t, int>>& ov,
                                const float* delValLut255,
                                int* dstMsa, float* dstHasDel, float* dstDelVal) noexcept {
  const __m256i vZero = _mm256_setzero_si256();
  int r = 0;
  for (; r + 31 < length; r += 32) {
    const __m128i eLo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(er + r));
    const __m128i eHi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(er + r + 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dstMsa + r + 0),  _mm256_cvtepu8_epi32(eLo));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dstMsa + r + 8),  _mm256_cvtepu8_epi32(_mm_srli_si128(eLo, 8)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dstMsa + r + 16), _mm256_cvtepu8_epi32(eHi));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dstMsa + r + 24), _mm256_cvtepu8_epi32(_mm_srli_si128(eHi, 8)));

    const __m256i vd = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d8 + r));
    if (!_mm256_testz_si256(vd, vd)) {
      uint32_t nz = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(vd, vZero));
      while (nz) {
        const int off = ctz32(nz);
        nz &= nz - 1u;
        const int col = r + off;
        const uint8_t dv = d8[col];
        dstHasDel[col] = 1.0f;
        if (dv < 255 || !rowOv) {
          dstDelVal[col] = delValLut255[dv];
        } else {
          const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)col);
          dstDelVal[col] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
        }
      }
    }
  }
  for (; r < length; ++r) {
    dstMsa[r] = (int)er[r];
    const uint8_t dv = d8[r];
    if (dv != 0) {
      dstHasDel[r] = 1.0f;
      if (dv < 255 || !rowOv) {
        dstDelVal[r] = delValLut255[dv];
      } else {
        const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)r);
        dstDelVal[r] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
      }
    }
  }
}

__attribute__((target("avx2")))
inline void flushProf8Avx2(const uint8_t* pr32, const float* divLut, float* dst25) noexcept {
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(pr32));
  uint32_t nz = (~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vZero))) & 0x7FFFFFu;
  while (nz) {
    const int code = ctz32(nz);
    nz &= nz - 1u;
    dst25[code] = divLut[pr32[code]];
  }
}

__attribute__((target("avx2")))
inline void flushProf16Avx2(const uint16_t* pr32, const float* divLut, size_t lutLen, float count, float* dst25) noexcept {
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pr32));
  uint32_t nz0 = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi16(v0, vZero));
  while (nz0) {
    const int code = ctz32(nz0) >> 1;
    nz0 &= ~(3u << (code * 2));
    const uint16_t cnt = pr32[code];
    dst25[code] = cnt < lutLen ? divLut[cnt] : (float)((double)(float)cnt / (double)count);
  }
  const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pr32 + 16));
  uint32_t nz1 = (~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi16(v1, vZero))) & 0x3FFFu;
  while (nz1) {
    const int j = ctz32(nz1) >> 1;
    nz1 &= ~(3u << (j * 2));
    const int code = 16 + j;
    const uint16_t cnt = pr32[code];
    dst25[code] = cnt < lutLen ? divLut[cnt] : (float)((double)(float)cnt / (double)count);
  }
}

__attribute__((target("avx2")))
inline void flushMultimerProfNzAvx2(const float* pr24, uint8_t cc, double lenD, double denom, float* dst25) noexcept {
  const __m256 vZero = _mm256_setzero_ps();
  const uint32_t m0 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(pr24 + 0), vZero, _CMP_NEQ_OQ));
  const uint32_t m1 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(pr24 + 8), vZero, _CMP_NEQ_OQ));
  const uint32_t m2 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(pr24 + 16), vZero, _CMP_NEQ_OQ));
  uint32_t nz = ((m0) | (m1 << 8) | (m2 << 16)) & 0x7FFFFFu;
  nz |= (1u << cc);
  while (nz) {
    const int code = ctz32(nz);
    nz &= nz - 1u;
    dst25[code] = (float)((lenD * (double)pr24[code] + (code == cc ? 1.0 : 0.0)) / denom);
  }
}

// Writes 24 floats (indices 0..23); dst25[23] is o49[48] (deletionMean), which is overwritten below.
__attribute__((target("avx2")))
inline void writeMultimerProfAvx2(const float* pr, uint8_t cc, double lenD, double denom, float* dst25) noexcept {
  const __m256d vLen = _mm256_set1_pd(lenD);
  const __m256d vDen = _mm256_set1_pd(denom);
  for (int g = 0; g < 24; g += 4) {
    const __m256d p = _mm256_cvtps_pd(_mm_loadu_ps(pr + g));
    const __m256d q = _mm256_div_pd(_mm256_mul_pd(vLen, p), vDen);
    _mm_storeu_ps(dst25 + g, _mm256_cvtpd_ps(q));
  }
  dst25[cc] = (float)((lenD * (double)pr[cc] + 1.0) / denom);
}

__attribute__((target("avx2")))
inline void floatToIntAvx2(const float* src, int* dst, size_t n) noexcept {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvttps_epi32(_mm256_loadu_ps(src + i)));
  }
  for (; i < n; ++i) dst[i] = (int)src[i];
}

// 8-centre SIMD accumulator for dense multimer ties: updates 8 centres simultaneously in L1D
// with exact ascending-e float32 rounding order (inactive lanes add +0.0f -> 0-ULP bit-exact).
__attribute__((target("avx2")))
inline void accumDenseBatch8Avx2(int members, int w, bool packed, int r0, int length,
                                 const uint8_t* batchMasks, const float* rowWeight,
                                 const uint8_t* encSrc, const uint8_t* delSrc,
                                 const uint8_t* ovFlags, const int* poolPtr,
                                 const int* delRowMap, const uint8_t* delBase,
                                 const uint8_t* rowHasOv, bool hasOv,
                                 const std::vector<std::pair<size_t, int>>& delOv,
                                 float* prof8, float* del8) noexcept {
  const __m256i bitPos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  for (int e = 0; e < members; ++e) {
    const uint8_t m8 = batchMasks[e];
    if (!m8) continue;
    const __m256i mVec = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)m8), bitPos), bitPos);
    const __m256 wvec = _mm256_and_ps(_mm256_set1_ps(rowWeight[e]), _mm256_castsi256_ps(mVec));
    const uint8_t* er = nullptr;
    const uint8_t* md8 = nullptr;
    bool mOv = false;
    size_t mBase = 0;
    if (packed) {
      er = encSrc + (size_t)e * (size_t)w;
      md8 = delSrc + (size_t)e * (size_t)w;
      mOv = hasOv && ovFlags[e] != 0;
      if (mOv) {
        const int row = poolPtr[e];
        const int dRow = delRowMap ? delRowMap[row] : row;
        mBase = (size_t)dRow * (size_t)length + (size_t)r0;
      }
    } else {
      const int row = poolPtr[e];
      er = encSrc + (size_t)row * (size_t)length + r0;
      const int dRow = delRowMap ? delRowMap[row] : row;
      md8 = delBase + (size_t)dRow * (size_t)length + r0;
      mOv = hasOv && rowHasOv[dRow] != 0;
      mBase = (size_t)dRow * (size_t)length + (size_t)r0;
    }
    for (int k = 0; k < w; ++k) {
      float* pDst = prof8 + ((size_t)k * 24 + er[k]) * 8;
      _mm256_store_ps(pDst, _mm256_add_ps(_mm256_load_ps(pDst), wvec));
    }
    if (!mOv) {
      int k = 0;
      for (; k + 7 < w; k += 8) {
        uint64_t dw = 0;
        std::memcpy(&dw, md8 + k, 8);
        if (dw != 0) {
          for (int q = 0; q < 8; ++q) {
            const uint8_t dv = md8[k + q];
            if (dv) {
              float* dDst = del8 + (size_t)(k + q) * 8;
              _mm256_store_ps(dDst, _mm256_add_ps(_mm256_load_ps(dDst), _mm256_mul_ps(wvec, _mm256_set1_ps((float)dv))));
            }
          }
        }
      }
      for (; k < w; ++k) {
        const uint8_t dv = md8[k];
        if (dv) {
          float* dDst = del8 + (size_t)k * 8;
          _mm256_store_ps(dDst, _mm256_add_ps(_mm256_load_ps(dDst), _mm256_mul_ps(wvec, _mm256_set1_ps((float)dv))));
        }
      }
    } else {
      for (int k = 0; k < w; ++k) {
        const uint8_t dv = md8[k];
        if (dv) {
          const float v = dv == 255 ? (float)detail::lookupOverflow(delOv, mBase + (size_t)k) : (float)dv;
          float* dDst = del8 + (size_t)k * 8;
          _mm256_store_ps(dDst, _mm256_add_ps(_mm256_load_ps(dDst), _mm256_mul_ps(wvec, _mm256_set1_ps(v))));
        }
      }
    }
  }
}

__attribute__((target("avx2")))
inline void encodeSeqAvx2(const char* seq, uint8_t* dst, int length, const uint8_t* codeLut) noexcept {
  // Exact 256-entry ASCII -> AF2 code map: all non-20 codes lie in 0x40..0x5F ('A'..'Y') or '-' (0x2D -> 21).
  const __m256i lutLo = _mm256_broadcastsi128_si256(_mm_setr_epi8(
      20, 0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20));
  const __m256i lutHi = _mm256_broadcastsi128_si256(_mm_setr_epi8(
      14, 5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20));
  const __m256i mE0 = _mm256_set1_epi8((char)0xE0);
  const __m256i v40 = _mm256_set1_epi8(0x40);
  const __m256i m0F = _mm256_set1_epi8(0x0F);
  const __m256i m10 = _mm256_set1_epi8(0x10);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i v20 = _mm256_set1_epi8(20);
  const __m256i v21 = _mm256_set1_epi8(21);
  int r = 0;
  for (; r + 32 <= length; r += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seq + r));
    const __m256i in40 = _mm256_cmpeq_epi8(_mm256_and_si256(v, mE0), v40);
    const __m256i low = _mm256_and_si256(v, m0F);
    const __m256i isHi = _mm256_cmpeq_epi8(_mm256_and_si256(v, m10), m10);
    const __m256i c40 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lutLo, low), _mm256_shuffle_epi8(lutHi, low), isHi);
    const __m256i cBase = _mm256_blendv_epi8(v20, c40, in40);
    const __m256i res = _mm256_blendv_epi8(cBase, v21, _mm256_cmpeq_epi8(v, vDash));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + r), res);
  }
  for (; r < length; ++r) dst[r] = codeLut[(unsigned char)seq[r]];
}
#endif

#if LF_AF2_X86_AVX512
inline bool af2HasAvx512() noexcept {
  static const bool ok = []() noexcept {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") != 0 &&
           __builtin_cpu_supports("avx512bw") != 0 &&
           __builtin_cpu_supports("avx512vl") != 0;
  }();
  return ok;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void csa512(__m512i& h, __m512i& l, __m512i a, __m512i b, __m512i c) noexcept {
  l = _mm512_ternarylogic_epi64(a, b, c, 0x96);  // a ^ b ^ c
  h = _mm512_ternarylogic_epi64(a, b, c, 0xE8);  // (a & b) | (a & c) | (b & c)
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void rippleCarry512(__m512i* planes, int fromBit, int nPlanes, __m512i carry) noexcept {
  for (int b = fromBit; b < nPlanes; ++b) {
    if (_mm512_test_epi64_mask(carry, carry) == 0) return;
    const __m512i cur = planes[b];
    planes[b] = _mm512_xor_si512(cur, carry);
    carry = _mm512_and_si512(cur, carry);
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl"), always_inline))
inline __m512i csaBlock16_512(const uint8_t* rp, const __m512i* m,
                              __m512i& b0, __m512i& b1, __m512i& b2, __m512i& b3) noexcept {
  __m512i t0, t1, f0, f1, e0, e1, c16;
  csa512(t0, b0, b0, _mm512_load_si512(m + 0 * 22 + rp[0]),   _mm512_load_si512(m + 1 * 22 + rp[1]));
  csa512(t1, b0, b0, _mm512_load_si512(m + 2 * 22 + rp[2]),   _mm512_load_si512(m + 3 * 22 + rp[3]));
  csa512(f0, b1, b1, t0, t1);
  csa512(t0, b0, b0, _mm512_load_si512(m + 4 * 22 + rp[4]),   _mm512_load_si512(m + 5 * 22 + rp[5]));
  csa512(t1, b0, b0, _mm512_load_si512(m + 6 * 22 + rp[6]),   _mm512_load_si512(m + 7 * 22 + rp[7]));
  csa512(f1, b1, b1, t0, t1);
  csa512(e0, b2, b2, f0, f1);

  csa512(t0, b0, b0, _mm512_load_si512(m + 8 * 22 + rp[8]),   _mm512_load_si512(m + 9 * 22 + rp[9]));
  csa512(t1, b0, b0, _mm512_load_si512(m + 10 * 22 + rp[10]), _mm512_load_si512(m + 11 * 22 + rp[11]));
  csa512(f0, b1, b1, t0, t1);
  csa512(t0, b0, b0, _mm512_load_si512(m + 12 * 22 + rp[12]), _mm512_load_si512(m + 13 * 22 + rp[13]));
  csa512(t1, b0, b0, _mm512_load_si512(m + 14 * 22 + rp[14]), _mm512_load_si512(m + 15 * 22 + rp[15]));
  csa512(f1, b1, b1, t0, t1);
  csa512(e1, b2, b2, f0, f1);

  csa512(c16, b3, b3, e0, e1);
  return c16;
}

// 512-centre single-block AVX-512 Harley-Seal CSA using 2-instruction vpternlogq full adders and b0..b4 in ZMMs.
__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void evalStrip512(const uint8_t* row, int len, const uint64_t* maskTableU64,
                         int nPlanes, uint64_t* planesU64) noexcept {
  const __m512i* maskTable = reinterpret_cast<const __m512i*>(maskTableU64);
  __m512i* planes = reinterpret_cast<__m512i*>(planesU64);
  __m512i b0 = planes[0], b1 = planes[1], b2 = planes[2], b3 = planes[3], b4 = planes[4];
  const __m128i vGap = _mm_set1_epi8(21);
  int r = 0;
  for (; r + 31 < len; r += 32) {
    const bool g0 = _mm_cmpeq_epi8_mask(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + r)), vGap) == 0xFFFF;
    const bool g1 = _mm_cmpeq_epi8_mask(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + r + 16)), vGap) == 0xFFFF;
    if (g0 && g1) continue;
    __m512i c32;
    if (!g0 && !g1) {
      const __m512i c16a = csaBlock16_512(row + r, maskTable + (size_t)r * 22, b0, b1, b2, b3);
      const __m512i c16b = csaBlock16_512(row + r + 16, maskTable + (size_t)(r + 16) * 22, b0, b1, b2, b3);
      csa512(c32, b4, b4, c16a, c16b);
    } else if (!g0) {
      const __m512i c16a = csaBlock16_512(row + r, maskTable + (size_t)r * 22, b0, b1, b2, b3);
      c32 = _mm512_and_si512(b4, c16a);
      b4 = _mm512_xor_si512(b4, c16a);
    } else {
      const __m512i c16b = csaBlock16_512(row + r + 16, maskTable + (size_t)(r + 16) * 22, b0, b1, b2, b3);
      c32 = _mm512_and_si512(b4, c16b);
      b4 = _mm512_xor_si512(b4, c16b);
    }
    if (_mm512_test_epi64_mask(c32, c32) != 0) rippleCarry512(planes, 5, nPlanes, c32);
  }
  if (r + 15 < len) {
    if (_mm_cmpeq_epi8_mask(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + r)), vGap) != 0xFFFF) {
      const __m512i c16 = csaBlock16_512(row + r, maskTable + (size_t)r * 22, b0, b1, b2, b3);
      const __m512i c32 = _mm512_and_si512(b4, c16);
      b4 = _mm512_xor_si512(b4, c16);
      if (_mm512_test_epi64_mask(c32, c32) != 0) rippleCarry512(planes, 5, nPlanes, c32);
    }
    r += 16;
  }
  planes[0] = b0; planes[1] = b1; planes[2] = b2; planes[3] = b3; planes[4] = b4;
  for (; r < len; ++r) {
    const uint8_t aa = row[r];
    if (aa < 21) {
      const __m512i x = _mm512_load_si512(maskTable + (size_t)r * 22 + aa);
      if (_mm512_test_epi64_mask(x, x) != 0) rippleCarry512(planes, 0, nPlanes, x);
    }
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline int argmaxBitplanes512(const uint64_t* planesU64, int nPlanes, const uint64_t validU64[8],
                              int& outScore, uint64_t outMask[8]) noexcept {
  const __m512i* planes = reinterpret_cast<const __m512i*>(planesU64);
  __m512i alive = _mm512_loadu_si512(validU64);
  int score = 0;
  for (int b = nPlanes - 1; b >= 0; --b) {
    const __m512i p = planes[b];
    if (_mm512_test_epi64_mask(alive, p) != 0) {
      alive = _mm512_and_si512(alive, p);
      score |= (1 << b);
    }
  }
  outScore = score;
  _mm512_storeu_si512(outMask, alive);
  for (int w = 0; w < 8; ++w) {
    if (outMask[w]) return w * 64 + ctz64(outMask[w]);
  }
  return 0;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void eqBitplanes512(const uint64_t* planesU64, int nPlanes, const uint64_t validU64[8],
                           int target, uint64_t outMask[8]) noexcept {
  const __m512i* planes = reinterpret_cast<const __m512i*>(planesU64);
  __m512i eq = _mm512_loadu_si512(validU64);
  for (int b = 0; b < nPlanes; ++b) {
    if (_mm512_test_epi64_mask(eq, eq) == 0) break;
    eq = ((target >> b) & 1) ? _mm512_and_si512(eq, planes[b]) : _mm512_andnot_si512(planes[b], eq);
  }
  _mm512_storeu_si512(outMask, eq);
}
#endif

#if LF_AF2_ARM_NEON
inline void csa128Neon(uint64x2_t& h, uint64x2_t& l, uint64x2_t a, uint64x2_t b, uint64x2_t c) noexcept {
  const uint64x2_t u = veorq_u64(a, b);
  l = veorq_u64(u, c);
  h = vbslq_u64(u, c, a);  // majority(a, b, c) in a single BSL instruction
}

inline bool nonZero128Neon(uint64x2_t v) noexcept {
  return vmaxvq_u32(vreinterpretq_u32_u64(v)) != 0u;
}

inline void rippleCarry128Neon(uint64_t* planesU64, int fromBit, int nPlanes, uint64x2_t carry) noexcept {
  for (int b = fromBit; b < nPlanes; ++b) {
    if (!nonZero128Neon(carry)) return;
    uint64_t* p = planesU64 + (size_t)b * 2;
    const uint64x2_t cur = vld1q_u64(p);
    vst1q_u64(p, veorq_u64(cur, carry));
    carry = vandq_u64(cur, carry);
  }
}

__attribute__((always_inline))
inline bool isGap16Scalar(const uint8_t* rp) noexcept {
  uint64_t rw0 = 0, rw1 = 0;
  std::memcpy(&rw0, rp, 8);
  std::memcpy(&rw1, rp + 8, 8);
  return rw0 == 0x1515151515151515ULL && rw1 == 0x1515151515151515ULL;
}

__attribute__((always_inline))
inline uint64x2_t csaBlock16_128Neon(const uint8_t* rp, const uint64_t* m,
                                     uint64x2_t& b0, uint64x2_t& b1, uint64x2_t& b2, uint64x2_t& b3) noexcept {
  uint64x2_t t0, t1, f0, f1, e0, e1, c16;
  csa128Neon(t0, b0, b0, vld1q_u64(m + (0 * 22 + rp[0]) * 2),   vld1q_u64(m + (1 * 22 + rp[1]) * 2));
  csa128Neon(t1, b0, b0, vld1q_u64(m + (2 * 22 + rp[2]) * 2),   vld1q_u64(m + (3 * 22 + rp[3]) * 2));
  csa128Neon(f0, b1, b1, t0, t1);
  csa128Neon(t0, b0, b0, vld1q_u64(m + (4 * 22 + rp[4]) * 2),   vld1q_u64(m + (5 * 22 + rp[5]) * 2));
  csa128Neon(t1, b0, b0, vld1q_u64(m + (6 * 22 + rp[6]) * 2),   vld1q_u64(m + (7 * 22 + rp[7]) * 2));
  csa128Neon(f1, b1, b1, t0, t1);
  csa128Neon(e0, b2, b2, f0, f1);

  csa128Neon(t0, b0, b0, vld1q_u64(m + (8 * 22 + rp[8]) * 2),   vld1q_u64(m + (9 * 22 + rp[9]) * 2));
  csa128Neon(t1, b0, b0, vld1q_u64(m + (10 * 22 + rp[10]) * 2), vld1q_u64(m + (11 * 22 + rp[11]) * 2));
  csa128Neon(f0, b1, b1, t0, t1);
  csa128Neon(t0, b0, b0, vld1q_u64(m + (12 * 22 + rp[12]) * 2), vld1q_u64(m + (13 * 22 + rp[13]) * 2));
  csa128Neon(t1, b0, b0, vld1q_u64(m + (14 * 22 + rp[14]) * 2), vld1q_u64(m + (15 * 22 + rp[15]) * 2));
  csa128Neon(f1, b1, b1, t0, t1);
  csa128Neon(e1, b2, b2, f0, f1);

  csa128Neon(c16, b3, b3, e0, e1);
  return c16;
}

// Streaming 32-input ARM64 NEON Harley-Seal CSA over 128 centres simultaneously.
// Keeps b0..b4 live in 5 of 32 NEON registers (zero spills), uses 3-instruction BSL adders,
// and tests carry once every 32 columns.
__attribute__((always_inline))
inline void evalStrip128Neon(const uint8_t* row, int len, const uint64_t* maskTableU64,
                             int nPlanes, uint64_t* planesU64) noexcept {
  uint64x2_t b0 = vld1q_u64(planesU64 + 0);
  uint64x2_t b1 = vld1q_u64(planesU64 + 2);
  uint64x2_t b2 = vld1q_u64(planesU64 + 4);
  uint64x2_t b3 = vld1q_u64(planesU64 + 6);
  uint64x2_t b4 = vld1q_u64(planesU64 + 8);
  int r = 0;
  for (; r + 31 < len; r += 32) {
    const bool g0 = isGap16Scalar(row + r);
    const bool g1 = isGap16Scalar(row + r + 16);
    if (g0 && g1) continue;
    uint64x2_t c32;
    if (!g0 && !g1) {
      const uint64x2_t c16a = csaBlock16_128Neon(row + r, maskTableU64 + (size_t)r * 22 * 2, b0, b1, b2, b3);
      const uint64x2_t c16b = csaBlock16_128Neon(row + r + 16, maskTableU64 + (size_t)(r + 16) * 22 * 2, b0, b1, b2, b3);
      csa128Neon(c32, b4, b4, c16a, c16b);
    } else if (!g0) {
      const uint64x2_t c16a = csaBlock16_128Neon(row + r, maskTableU64 + (size_t)r * 22 * 2, b0, b1, b2, b3);
      c32 = vandq_u64(b4, c16a);
      b4 = veorq_u64(b4, c16a);
    } else {
      const uint64x2_t c16b = csaBlock16_128Neon(row + r + 16, maskTableU64 + (size_t)(r + 16) * 22 * 2, b0, b1, b2, b3);
      c32 = vandq_u64(b4, c16b);
      b4 = veorq_u64(b4, c16b);
    }
    if (nonZero128Neon(c32)) rippleCarry128Neon(planesU64, 5, nPlanes, c32);
  }
  if (r + 15 < len) {
    if (!isGap16Scalar(row + r)) {
      const uint64x2_t c16 = csaBlock16_128Neon(row + r, maskTableU64 + (size_t)r * 22 * 2, b0, b1, b2, b3);
      const uint64x2_t c32 = vandq_u64(b4, c16);
      b4 = veorq_u64(b4, c16);
      if (nonZero128Neon(c32)) rippleCarry128Neon(planesU64, 5, nPlanes, c32);
    }
    r += 16;
  }
  vst1q_u64(planesU64 + 0, b0);
  vst1q_u64(planesU64 + 2, b1);
  vst1q_u64(planesU64 + 4, b2);
  vst1q_u64(planesU64 + 6, b3);
  vst1q_u64(planesU64 + 8, b4);
  for (; r < len; ++r) {
    const uint8_t aa = row[r];
    if (aa < 21) {
      const uint64x2_t x = vld1q_u64(maskTableU64 + ((size_t)r * 22 + aa) * 2);
      if (nonZero128Neon(x)) rippleCarry128Neon(planesU64, 0, nPlanes, x);
    }
  }
}

inline int argmaxBitplanes128Neon(const uint64_t* planesU64, int nPlanes, const uint64_t validU64[2],
                                  int& outScore, uint64_t outMask[2]) noexcept {
  uint64x2_t alive = vld1q_u64(validU64);
  int score = 0;
  for (int b = nPlanes - 1; b >= 0; --b) {
    const uint64x2_t cand = vandq_u64(alive, vld1q_u64(planesU64 + (size_t)b * 2));
    if (nonZero128Neon(cand)) {
      alive = cand;
      score |= (1 << b);
    }
  }
  outScore = score;
  vst1q_u64(outMask, alive);
  if (outMask[0]) return ctz64(outMask[0]);
  if (outMask[1]) return 64 + ctz64(outMask[1]);
  return 0;
}

inline void eqBitplanes128Neon(const uint64_t* planesU64, int nPlanes, const uint64_t validU64[2],
                               int target, uint64_t outMask[2]) noexcept {
  uint64x2_t eq = vld1q_u64(validU64);
  for (int b = 0; b < nPlanes; ++b) {
    if (!nonZero128Neon(eq)) break;
    const uint64x2_t p = vld1q_u64(planesU64 + (size_t)b * 2);
    eq = ((target >> b) & 1) ? vandq_u64(eq, p) : vbicq_u64(eq, p);
  }
  vst1q_u64(outMask, eq);
}

inline void encodeSeqNeon(const char* seq, uint8_t* dst, int length, const uint8_t* codeLut) noexcept {
  static constexpr uint8_t kLutData[32] = {
      20, 0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20,
      14, 5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20};
  uint8x16x2_t lut;
  lut.val[0] = vld1q_u8(kLutData);
  lut.val[1] = vld1q_u8(kLutData + 16);
  const uint8x16_t mE0 = vdupq_n_u8(0xE0);
  const uint8x16_t v40 = vdupq_n_u8(0x40);
  const uint8x16_t m1F = vdupq_n_u8(0x1F);
  const uint8x16_t vDash = vdupq_n_u8((uint8_t)'-');
  const uint8x16_t v20 = vdupq_n_u8(20);
  const uint8x16_t v21 = vdupq_n_u8(21);
  int r = 0;
  for (; r + 16 <= length; r += 16) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(seq + r));
    const uint8x16_t in40 = vceqq_u8(vandq_u8(v, mE0), v40);
    const uint8x16_t c40 = vqtbl2q_u8(lut, vandq_u8(v, m1F));
    const uint8x16_t res = vbslq_u8(vceqq_u8(v, vDash), v21, vbslq_u8(in40, c40, v20));
    vst1q_u8(dst + r, res);
  }
  for (; r < length; ++r) dst[r] = codeLut[(unsigned char)seq[r]];
}

inline void fillFloatNeon(float* dst, size_t n, float val) noexcept {
  const float32x4_t vv = vdupq_n_f32(val);
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    vst1q_f32(dst + i + 0, vv);
    vst1q_f32(dst + i + 4, vv);
    vst1q_f32(dst + i + 8, vv);
    vst1q_f32(dst + i + 12, vv);
  }
  for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vv);
  for (; i < n; ++i) dst[i] = val;
}

inline void fillExtraRowIntNeon(const uint8_t* er, const uint8_t* d8, int length,
                                bool rowOv, size_t baseCell,
                                const std::vector<std::pair<size_t, int>>& ov,
                                const float* delValLut255,
                                int* dstMsa, float* dstHasDel, float* dstDelVal) noexcept {
  int r = 0;
  for (; r + 15 < length; r += 16) {
    const uint8x16_t e8 = vld1q_u8(er + r);
    const uint16x8_t e16Lo = vmovl_u8(vget_low_u8(e8));
    const uint16x8_t e16Hi = vmovl_u8(vget_high_u8(e8));
    vst1q_s32(dstMsa + r + 0,  vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(e16Lo))));
    vst1q_s32(dstMsa + r + 4,  vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(e16Lo))));
    vst1q_s32(dstMsa + r + 8,  vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(e16Hi))));
    vst1q_s32(dstMsa + r + 12, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(e16Hi))));

    const uint8x16_t vd = vld1q_u8(d8 + r);
    if (vmaxvq_u8(vd) != 0) {
      for (int k = 0; k < 16; ++k) {
        const uint8_t dv = d8[r + k];
        if (dv == 0) continue;
        const int col = r + k;
        dstHasDel[col] = 1.0f;
        if (dv < 255 || !rowOv) {
          dstDelVal[col] = delValLut255[dv];
        } else {
          const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)col);
          dstDelVal[col] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
        }
      }
    }
  }
  for (; r < length; ++r) {
    dstMsa[r] = (int)er[r];
    const uint8_t dv = d8[r];
    if (dv != 0) {
      dstHasDel[r] = 1.0f;
      if (dv < 255 || !rowOv) {
        dstDelVal[r] = delValLut255[dv];
      } else {
        const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)r);
        dstDelVal[r] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
      }
    }
  }
}

inline void fillExtraRowNeon(const uint8_t* er, const uint8_t* d8, int length,
                             bool rowOv, size_t baseCell,
                             const std::vector<std::pair<size_t, int>>& ov,
                             const float* delValLut255,
                             float* dstMsa, float* dstHasDel, float* dstDelVal) noexcept {
  int r = 0;
  for (; r + 15 < length; r += 16) {
    const uint8x16_t e8 = vld1q_u8(er + r);
    const uint16x8_t e16Lo = vmovl_u8(vget_low_u8(e8));
    const uint16x8_t e16Hi = vmovl_u8(vget_high_u8(e8));
    vst1q_f32(dstMsa + r + 0,  vcvtq_f32_u32(vmovl_u16(vget_low_u16(e16Lo))));
    vst1q_f32(dstMsa + r + 4,  vcvtq_f32_u32(vmovl_u16(vget_high_u16(e16Lo))));
    vst1q_f32(dstMsa + r + 8,  vcvtq_f32_u32(vmovl_u16(vget_low_u16(e16Hi))));
    vst1q_f32(dstMsa + r + 12, vcvtq_f32_u32(vmovl_u16(vget_high_u16(e16Hi))));

    const uint8x16_t vd = vld1q_u8(d8 + r);
    if (vmaxvq_u8(vd) != 0) {
      for (int k = 0; k < 16; ++k) {
        const uint8_t dv = d8[r + k];
        if (dv == 0) continue;
        const int col = r + k;
        dstHasDel[col] = 1.0f;
        if (dv < 255 || !rowOv) {
          dstDelVal[col] = delValLut255[dv];
        } else {
          const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)col);
          dstDelVal[col] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
        }
      }
    }
  }
  for (; r < length; ++r) {
    dstMsa[r] = (float)er[r];
    const uint8_t dv = d8[r];
    if (dv != 0) {
      dstHasDel[r] = 1.0f;
      if (dv < 255 || !rowOv) {
        dstDelVal[r] = delValLut255[dv];
      } else {
        const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)r);
        dstDelVal[r] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
      }
    }
  }
}

// Little-endian 64-bit SWAR sparse non-zero flushes (zero NEON->GPR cross-domain latency, 3 loads/residue).
inline void flushProf8Neon(const uint8_t* pr32, const float* divLut, float* dst25) noexcept {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  uint64_t w0 = 0, w1 = 0, w2 = 0;
  std::memcpy(&w0, pr32 + 0, 8);
  std::memcpy(&w1, pr32 + 8, 8);
  std::memcpy(&w2, pr32 + 16, 8);
  w2 &= 0x00FFFFFFFFFFFFFFULL;
  while (w0) {
    const int sh = ctz64(w0) & ~7;
    dst25[sh >> 3] = divLut[(uint8_t)(w0 >> sh)];
    w0 &= ~(0xFFULL << sh);
  }
  while (w1) {
    const int sh = ctz64(w1) & ~7;
    dst25[8 + (sh >> 3)] = divLut[(uint8_t)(w1 >> sh)];
    w1 &= ~(0xFFULL << sh);
  }
  while (w2) {
    const int sh = ctz64(w2) & ~7;
    dst25[16 + (sh >> 3)] = divLut[(uint8_t)(w2 >> sh)];
    w2 &= ~(0xFFULL << sh);
  }
#else
  for (int code = 0; code < 23; ++code) {
    const uint8_t cnt = pr32[code];
    if (cnt) dst25[code] = divLut[cnt];
  }
#endif
}

inline void flushProf16Neon(const uint16_t* pr32, const float* divLut, size_t lutLen, float count, float* dst25) noexcept {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  for (int g = 0; g < 24; g += 4) {
    uint64_t w = 0;
    std::memcpy(&w, pr32 + g, 8);
    if (g == 20) w &= 0x0000FFFFFFFFFFFFULL;
    while (w) {
      const int sh = ctz64(w) & ~15;
      const uint16_t cnt = (uint16_t)(w >> sh);
      dst25[g + (sh >> 4)] = cnt < lutLen ? divLut[cnt] : (float)((double)(float)cnt / (double)count);
      w &= ~(0xFFFFULL << sh);
    }
  }
#else
  for (int code = 0; code < 23; ++code) {
    const uint16_t cnt = pr32[code];
    if (cnt) dst25[code] = cnt < lutLen ? divLut[cnt] : (float)((double)(float)cnt / (double)count);
  }
#endif
}

inline void flushMultimerProfNzNeon(const float* pr24, uint8_t cc, double lenD, double denom, float* dst25) noexcept {
  for (int g = 0; g < 20; g += 4) {
    if (vmaxvq_u32(vreinterpretq_u32_f32(vld1q_f32(pr24 + g))) == 0u) continue;
    for (int j = 0; j < 4; ++j) {
      const int code = g + j;
      if (pr24[code] != 0.0f) dst25[code] = (float)((lenD * (double)pr24[code]) / denom);
    }
  }
  for (int code = 20; code < 23; ++code) {
    if (pr24[code] != 0.0f) dst25[code] = (float)((lenD * (double)pr24[code]) / denom);
  }
  dst25[cc] = (float)((lenD * (double)pr24[cc] + 1.0) / denom);
}

// Writes 24 floats (indices 0..23); dst25[23] is o49[48] (deletionMean), which is overwritten below.
inline void writeMultimerProfNeon(const float* pr, uint8_t cc, double lenD, double denom, float* dst25) noexcept {
  const float64x2_t vLen = vdupq_n_f64(lenD);
  const float64x2_t vDen = vdupq_n_f64(denom);
  for (int g = 0; g < 24; g += 4) {
    const float32x4_t pf = vld1q_f32(pr + g);
    const float64x2_t qLo = vdivq_f64(vmulq_f64(vLen, vcvt_f64_f32(vget_low_f32(pf))), vDen);
    const float64x2_t qHi = vdivq_f64(vmulq_f64(vLen, vcvt_high_f64_f32(pf)), vDen);
    vst1q_f32(dst25 + g, vcombine_f32(vcvt_f32_f64(qLo), vcvt_f32_f64(qHi)));
  }
  dst25[cc] = (float)((lenD * (double)pr[cc] + 1.0) / denom);
}

// 8-centre ARM64 NEON accumulator for dense multimer ties (explicit non-FMA vaddq_f32 + vmulq_f32 -> 0-ULP bit-exact).
inline void accumDenseBatch8Neon(int members, int w, bool packed, int r0, int length,
                                 const uint8_t* batchMasks, const float* rowWeight,
                                 const uint8_t* encSrc, const uint8_t* delSrc,
                                 const uint8_t* ovFlags, const int* poolPtr,
                                 const int* delRowMap, const uint8_t* delBase,
                                 const uint8_t* rowHasOv, bool hasOv,
                                 const std::vector<std::pair<size_t, int>>& delOv,
                                 float* prof8, float* del8) noexcept {
  static constexpr uint32_t kBitsLo[4] = {1u, 2u, 4u, 8u};
  static constexpr uint32_t kBitsHi[4] = {16u, 32u, 64u, 128u};
  const uint32x4_t bitLo = vld1q_u32(kBitsLo);
  const uint32x4_t bitHi = vld1q_u32(kBitsHi);
  for (int e = 0; e < members; ++e) {
    const uint8_t m8 = batchMasks[e];
    if (!m8) continue;
    const uint32x4_t mv = vdupq_n_u32((uint32_t)m8);
    const uint32x4_t maskLo = vceqq_u32(vandq_u32(mv, bitLo), bitLo);
    const uint32x4_t maskHi = vceqq_u32(vandq_u32(mv, bitHi), bitHi);
    const uint32x4_t wBits = vreinterpretq_u32_f32(vdupq_n_f32(rowWeight[e]));
    const float32x4_t wLo = vreinterpretq_f32_u32(vandq_u32(wBits, maskLo));
    const float32x4_t wHi = vreinterpretq_f32_u32(vandq_u32(wBits, maskHi));
    const uint8_t* er = nullptr;
    const uint8_t* md8 = nullptr;
    bool mOv = false;
    size_t mBase = 0;
    if (packed) {
      er = encSrc + (size_t)e * (size_t)w;
      md8 = delSrc + (size_t)e * (size_t)w;
      mOv = hasOv && ovFlags[e] != 0;
      if (mOv) {
        const int row = poolPtr[e];
        const int dRow = delRowMap ? delRowMap[row] : row;
        mBase = (size_t)dRow * (size_t)length + (size_t)r0;
      }
    } else {
      const int row = poolPtr[e];
      er = encSrc + (size_t)row * (size_t)length + r0;
      const int dRow = delRowMap ? delRowMap[row] : row;
      md8 = delBase + (size_t)dRow * (size_t)length + r0;
      mOv = hasOv && rowHasOv[dRow] != 0;
      mBase = (size_t)dRow * (size_t)length + (size_t)r0;
    }
    for (int k = 0; k < w; ++k) {
      float* pDst = prof8 + ((size_t)k * 24 + er[k]) * 8;
      vst1q_f32(pDst, vaddq_f32(vld1q_f32(pDst), wLo));
      vst1q_f32(pDst + 4, vaddq_f32(vld1q_f32(pDst + 4), wHi));
    }
    if (!mOv) {
      int k = 0;
      for (; k + 7 < w; k += 8) {
        uint64_t dw = 0;
        std::memcpy(&dw, md8 + k, 8);
        if (dw != 0) {
          for (int q = 0; q < 8; ++q) {
            const uint8_t dv = md8[k + q];
            if (dv) {
              const float32x4_t vv = vdupq_n_f32((float)dv);
              float* dDst = del8 + (size_t)(k + q) * 8;
              vst1q_f32(dDst, vaddq_f32(vld1q_f32(dDst), vmulq_f32(wLo, vv)));
              vst1q_f32(dDst + 4, vaddq_f32(vld1q_f32(dDst + 4), vmulq_f32(wHi, vv)));
            }
          }
        }
      }
      for (; k < w; ++k) {
        const uint8_t dv = md8[k];
        if (dv) {
          const float32x4_t vv = vdupq_n_f32((float)dv);
          float* dDst = del8 + (size_t)k * 8;
          vst1q_f32(dDst, vaddq_f32(vld1q_f32(dDst), vmulq_f32(wLo, vv)));
          vst1q_f32(dDst + 4, vaddq_f32(vld1q_f32(dDst + 4), vmulq_f32(wHi, vv)));
        }
      }
    } else {
      for (int k = 0; k < w; ++k) {
        const uint8_t dv = md8[k];
        if (dv) {
          const float v = dv == 255 ? (float)detail::lookupOverflow(delOv, mBase + (size_t)k) : (float)dv;
          const float32x4_t vv = vdupq_n_f32(v);
          float* dDst = del8 + (size_t)k * 8;
          vst1q_f32(dDst, vaddq_f32(vld1q_f32(dDst), vmulq_f32(wLo, vv)));
          vst1q_f32(dDst + 4, vaddq_f32(vld1q_f32(dDst + 4), vmulq_f32(wHi, vv)));
        }
      }
    }
  }
}
#endif

// Portable 4-centre accumulator for dense multimer ties (auto-vectorizes to SSE2/NEON on non-AVX2 hosts).
inline void accumDenseBatch4Scalar(int members, int w, bool packed, int r0, int length,
                                   const uint8_t* batchMasks, const float* rowWeight,
                                   const uint8_t* encSrc, const uint8_t* delSrc,
                                   const uint8_t* ovFlags, const int* poolPtr,
                                   const int* delRowMap, const uint8_t* delBase,
                                   const uint8_t* rowHasOv, bool hasOv,
                                   const std::vector<std::pair<size_t, int>>& delOv,
                                   float* prof4, float* del4) noexcept {
  for (int e = 0; e < members; ++e) {
    const uint8_t m4 = batchMasks[e];
    if (!m4) continue;
    const float wt = rowWeight[e];
    const float w0 = (m4 & 1u) ? wt : 0.0f;
    const float w1 = (m4 & 2u) ? wt : 0.0f;
    const float w2 = (m4 & 4u) ? wt : 0.0f;
    const float w3 = (m4 & 8u) ? wt : 0.0f;
    const uint8_t* er = nullptr;
    const uint8_t* md8 = nullptr;
    bool mOv = false;
    size_t mBase = 0;
    if (packed) {
      er = encSrc + (size_t)e * (size_t)w;
      md8 = delSrc + (size_t)e * (size_t)w;
      mOv = hasOv && ovFlags[e] != 0;
      if (mOv) {
        const int row = poolPtr[e];
        const int dRow = delRowMap ? delRowMap[row] : row;
        mBase = (size_t)dRow * (size_t)length + (size_t)r0;
      }
    } else {
      const int row = poolPtr[e];
      er = encSrc + (size_t)row * (size_t)length + r0;
      const int dRow = delRowMap ? delRowMap[row] : row;
      md8 = delBase + (size_t)dRow * (size_t)length + r0;
      mOv = hasOv && rowHasOv[dRow] != 0;
      mBase = (size_t)dRow * (size_t)length + (size_t)r0;
    }
    for (int k = 0; k < w; ++k) {
      float* pDst = prof4 + ((size_t)k * 24 + er[k]) * 4;
      pDst[0] = pDst[0] + w0;
      pDst[1] = pDst[1] + w1;
      pDst[2] = pDst[2] + w2;
      pDst[3] = pDst[3] + w3;
    }
    if (!mOv) {
      int k = 0;
      for (; k + 7 < w; k += 8) {
        uint64_t dw = 0;
        std::memcpy(&dw, md8 + k, 8);
        if (dw != 0) {
          for (int q = 0; q < 8; ++q) {
            const uint8_t dv = md8[k + q];
            if (dv) {
              const float fv = (float)dv;
              float* dDst = del4 + (size_t)(k + q) * 4;
              dDst[0] = dDst[0] + w0 * fv;
              dDst[1] = dDst[1] + w1 * fv;
              dDst[2] = dDst[2] + w2 * fv;
              dDst[3] = dDst[3] + w3 * fv;
            }
          }
        }
      }
      for (; k < w; ++k) {
        const uint8_t dv = md8[k];
        if (dv) {
          const float fv = (float)dv;
          float* dDst = del4 + (size_t)k * 4;
          dDst[0] = dDst[0] + w0 * fv;
          dDst[1] = dDst[1] + w1 * fv;
          dDst[2] = dDst[2] + w2 * fv;
          dDst[3] = dDst[3] + w3 * fv;
        }
      }
    } else {
      for (int k = 0; k < w; ++k) {
        const uint8_t dv = md8[k];
        if (dv) {
          const float v = dv == 255 ? (float)detail::lookupOverflow(delOv, mBase + (size_t)k) : (float)dv;
          float* dDst = del4 + (size_t)k * 4;
          dDst[0] = dDst[0] + w0 * v;
          dDst[1] = dDst[1] + w1 * v;
          dDst[2] = dDst[2] + w2 * v;
          dDst[3] = dDst[3] + w3 * v;
        }
      }
    }
  }
}

inline void fillFloatVal(float* dst, size_t n, float val, bool useAvx2) noexcept {
  if (val == 0.0f) {
    std::memset(dst, 0, n * sizeof(float));
    return;
  }
#if LF_AF2_X86_AVX2
  if (useAvx2 && n >= 8) {
    fillFloatAvx2(dst, n, val);
    return;
  }
#else
  (void)useAvx2;
#endif
#if LF_AF2_ARM_NEON
  if (n >= 4) {
    fillFloatNeon(dst, n, val);
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) dst[i] = val;
}

inline void fillExtraRowIntScalar(const uint8_t* er, const uint8_t* d8, int length,
                                  bool rowOv, size_t baseCell,
                                  const std::vector<std::pair<size_t, int>>& ov,
                                  const float* delValLut255,
                                  int* dstMsa, float* dstHasDel, float* dstDelVal) noexcept {
  int r = 0;
  for (; r + 7 < length; r += 8) {
    for (int k = 0; k < 8; ++k) dstMsa[r + k] = (int)er[r + k];
    uint64_t w = 0;
    std::memcpy(&w, d8 + r, 8);
    if (w != 0) {
      for (int k = 0; k < 8; ++k) {
        const uint8_t dv = d8[r + k];
        if (dv == 0) continue;
        const int col = r + k;
        dstHasDel[col] = 1.0f;
        if (dv < 255 || !rowOv) {
          dstDelVal[col] = delValLut255[dv];
        } else {
          const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)col);
          dstDelVal[col] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
        }
      }
    }
  }
  for (; r < length; ++r) {
    dstMsa[r] = (int)er[r];
    const uint8_t dv = d8[r];
    if (dv != 0) {
      dstHasDel[r] = 1.0f;
      if (dv < 255 || !rowOv) {
        dstDelVal[r] = delValLut255[dv];
      } else {
        const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)r);
        dstDelVal[r] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
      }
    }
  }
}

inline void fillExtraRowScalar(const uint8_t* er, const uint8_t* d8, int length,
                               bool rowOv, size_t baseCell,
                               const std::vector<std::pair<size_t, int>>& ov,
                               const float* delValLut255,
                               float* dstMsa, float* dstHasDel, float* dstDelVal) noexcept {
  int r = 0;
  for (; r + 7 < length; r += 8) {
    for (int k = 0; k < 8; ++k) dstMsa[r + k] = (float)er[r + k];
    uint64_t w = 0;
    std::memcpy(&w, d8 + r, 8);
    if (w != 0) {
      for (int k = 0; k < 8; ++k) {
        const uint8_t dv = d8[r + k];
        if (dv == 0) continue;
        const int col = r + k;
        dstHasDel[col] = 1.0f;
        if (dv < 255 || !rowOv) {
          dstDelVal[col] = delValLut255[dv];
        } else {
          const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)col);
          dstDelVal[col] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
        }
      }
    }
  }
  for (; r < length; ++r) {
    dstMsa[r] = (float)er[r];
    const uint8_t dv = d8[r];
    if (dv != 0) {
      dstHasDel[r] = 1.0f;
      if (dv < 255 || !rowOv) {
        dstDelVal[r] = delValLut255[dv];
      } else {
        const double del = (double)(float)detail::lookupOverflow(ov, baseCell + (size_t)r);
        dstDelVal[r] = (float)(jsmath::atan(del / 3.0) * 2.0 / M_PI);
      }
    }
  }
}

struct DelStore {
  detail::RawByteBuf del8;
  std::vector<std::pair<size_t, int>> delOverflow;
  std::vector<uint8_t> rowHasOv;
  int length = 0;
  bool hasOverflow = false;
  const uint8_t* rowPtr(int delRow) const noexcept {
    return del8.data() + (size_t)delRow * (size_t)length;
  }
  bool rowOv(int delRow) const noexcept {
    return hasOverflow && rowHasOv[(size_t)delRow] != 0;
  }
  float at(int delRow, int r) const noexcept {
    const uint8_t dv = del8.data()[(size_t)delRow * (size_t)length + (size_t)r];
    if (dv == 255 && hasOverflow && rowHasOv[(size_t)delRow])
      return (float)detail::lookupOverflow(delOverflow, (size_t)delRow * (size_t)length + (size_t)r);
    return (float)dv;
  }
};

}  // namespace af2_detail

template <bool RawOut>
inline std::conditional_t<RawOut, Af2RawFeatures, Af2Features> makeA3mFeaturesImpl(const std::string& a3mText, const Af2Options& o) {
  using OutFeatures = std::conditional_t<RawOut, Af2RawFeatures, Af2Features>;
  using OutPass = std::conditional_t<RawOut, Af2RawPass, Af2Pass>;
  detail::FlatA3m flat;
  const bool usedFlat = detail::tryParseA3mFlat(a3mText, false, flat, 8);
  A3m parsed;
  if (!usedFlat) parsed = parseA3m(a3mText);
  const int rawDepth = usedFlat ? flat.depth : parsed.depth;
  const int length = usedFlat ? flat.length : parsed.length;
  static const std::string RESTYPES = "ARNDCQEGHILKMFPSTWYV";
  OutFeatures F;
  F.length = length;
  // makeQueryOnlyFeatures(alignment.query): the numbering and the identity
  {
    std::string query = trimWs(usedFlat ? std::string(flat.rowSeq(0), (size_t)length) : parsed.sequences[0]);
    for (auto& c : query) c = (char)std::toupper((unsigned char)c);
    for (char c : query) if (c != 'X' && RESTYPES.find(c) == std::string::npos)
      throw std::runtime_error("query must contain only the 20 standard amino acids or X");
    F.aatype.reserve((size_t)length);
    for (char c : query) { size_t at = RESTYPES.find(c); F.aatype.push_back(at == std::string::npos ? 20 : (int)at); }
    F.seqMask.assign(length, 1);
    std::vector<int> lengths = o.chainLengths.empty() ? std::vector<int>{length} : o.chainLengths;
    int64_t sum = 0;
    for (int l : lengths) { if (l <= 0) throw std::runtime_error("chain lengths must be positive integers"); sum += l; }
    if (sum != length) throw std::runtime_error("chain lengths sum to " + std::to_string(sum) + "; expected " + std::to_string(length));
    if (!o.chainSequences.empty() && o.chainSequences.size() != lengths.size())
      throw std::runtime_error("chain sequences count differs from chain lengths");
    F.chainAware = o.chainAware && o.chainLengths.size() > 1;
    int residue = 0;
    std::vector<std::string> entities;
    std::map<int, int> copies;
    F.residueIndex.reserve((size_t)length);
    if (F.chainAware) {
      F.asymId.reserve((size_t)length);
      F.entityId.reserve((size_t)length);
      F.symId.reserve((size_t)length);
    }
    for (size_t chain = 0; chain < lengths.size(); ++chain) {
      std::string key = o.chainSequences.empty() ? "chain-" + std::to_string(chain) : o.chainSequences[chain];
      int entity = (int)(std::find(entities.begin(), entities.end(), key) - entities.begin());
      if (entity == (int)entities.size()) entities.push_back(key);
      int copy = copies[entity]++;
      for (int w = 0; w < lengths[chain]; ++w, ++residue) {
        F.residueIndex.push_back(F.chainAware ? w : residue + (int)chain * 200);
        if (F.chainAware) { F.asymId.push_back((int)chain); F.entityId.push_back(entity); F.symId.push_back(copy); }
      }
    }
  }
  if (o.recycles < 0 || o.recycles > 1024)
    throw std::runtime_error("AlphaFold 2 --recycles must be an integer between 0 and 1024");
  if (o.maxMsa < 1) throw std::runtime_error("AlphaFold 2 --max-msa must be at least 1");
  if (o.maxExtra < 0) throw std::runtime_error("AlphaFold 2 --max-extra must be at least 0");
  if (!std::isfinite(o.maskFraction) || o.maskFraction < 0.0 || o.maskFraction > 1.0)
    throw std::runtime_error("AlphaFold 2 --msa-mask must be a finite number in [0, 1]");
  if (!std::isfinite(o.seed)) throw std::runtime_error("AlphaFold 2 --seed must be finite");

  // the alignment deduplicated, the query's first appearance kept
  std::vector<int> keep;
  keep.reserve((size_t)rawDepth);
  {
    struct Slot { uint64_t hash = 0; int row = -1; };
    size_t cap = 64;
    while (cap < (size_t)rawDepth * 2 + 1) cap <<= 1;
    std::vector<Slot> seen(cap);
    const size_t mask = cap - 1;
    if (usedFlat) {
      std::vector<uint64_t> rowHashes((size_t)rawDepth);
      auto hashRows = [&](size_t lo, size_t hi, size_t) {
        for (size_t row = lo; row < hi; ++row)
          rowHashes[row] = af2_detail::hashSeq(flat.rowSeq((int)row), (size_t)length);
      };
      if ((size_t)rawDepth * (size_t)length >= (size_t)512 * 1024) detail::parallelFor((size_t)rawDepth, 256, hashRows);
      else hashRows(0, (size_t)rawDepth, 0);
      for (int row = 0; row < rawDepth; ++row) {
        const char* seq = flat.rowSeq(row);
        const uint64_t h = rowHashes[(size_t)row];
        size_t idx = (size_t)h & mask;
        bool dup = false;
        while (seen[idx].hash) {
          if (seen[idx].hash == h && std::memcmp(flat.rowSeq(seen[idx].row), seq, (size_t)length) == 0) { dup = true; break; }
          idx = (idx + 1) & mask;
        }
        if (!dup) {
          seen[idx] = {h, row};
          keep.push_back(row);
        }
      }
    } else {
      for (int row = 0; row < rawDepth; ++row) {
        const std::string& seq = parsed.sequences[row];
        const uint64_t h = af2_detail::hashSeq(seq.data(), seq.size());
        size_t idx = (size_t)h & mask;
        bool dup = false;
        while (seen[idx].hash) {
          if (seen[idx].hash == h && parsed.sequences[seen[idx].row] == seq) { dup = true; break; }
          idx = (idx + 1) & mask;
        }
        if (!dup) {
          seen[idx] = {h, row};
          keep.push_back(row);
        }
      }
    }
  }
  const int depth = (int)keep.size();
  // Compact zero-init encoded buffer + reuse flat.del8 directly (eliminates 4x-larger dense float deletions allocation).
  std::unique_ptr<uint8_t[]> encodedBuf(new uint8_t[(size_t)depth * (size_t)length]);
  uint8_t* const encodedData = encodedBuf.get();
  af2_detail::DelStore delStore;
  delStore.length = length;
  const bool delUsesKeep = usedFlat;
  if (usedFlat) {
    delStore.del8 = std::move(flat.del8);
    delStore.delOverflow = std::move(flat.delOverflow);
    delStore.hasOverflow = !delStore.delOverflow.empty();
    if (delStore.hasOverflow && length > 0) {
      delStore.rowHasOv.assign((size_t)rawDepth, 0);
      for (const auto& kv : delStore.delOverflow) {
        const size_t r = kv.first / (size_t)length;
        if (r < delStore.rowHasOv.size()) delStore.rowHasOv[r] = 1;
      }
    }
  } else {
    const size_t nDel = (size_t)depth * (size_t)length;
    delStore.del8.reserve(nDel);
    delStore.del8.setSize(nDel);
    for (int row = 0; row < depth; ++row) {
      const std::vector<int>& del = parsed.deletions[keep[row]];
      uint8_t* dst = delStore.del8.data() + (size_t)row * (size_t)length;
      for (int r = 0; r < length; ++r) {
        const int dv = del[r];
        if (dv >= 0 && dv < 255) {
          dst[r] = (uint8_t)dv;
        } else {
          dst[r] = 255;
          delStore.delOverflow.emplace_back((size_t)row * (size_t)length + (size_t)r, dv);
        }
      }
    }
    delStore.hasOverflow = !delStore.delOverflow.empty();
    if (delStore.hasOverflow && length > 0) {
      delStore.rowHasOv.assign((size_t)depth, 0);
      for (const auto& kv : delStore.delOverflow) {
        const size_t r = kv.first / (size_t)length;
        if (r < delStore.rowHasOv.size()) delStore.rowHasOv[r] = 1;
      }
    }
  }
  auto delRowOf = [&](int row) noexcept -> int { return delUsesKeep ? keep[(size_t)row] : row; };

  static const std::array<uint8_t, 256> CODE = [] {     // (a residue's code: '-' 21, the twenty theirs, anything else 20)
    std::array<uint8_t, 256> t; t.fill(20);
    for (size_t i = 0; i < RESTYPES.size(); ++i) t[(unsigned char)RESTYPES[i]] = (uint8_t)i;
    t['-'] = 21; return t;
  }();
#if LF_AF2_X86_AVX2
  const bool useAvx2 = af2_detail::af2HasAvx2();
#else
  const bool useAvx2 = false;
#endif
#if LF_AF2_X86_AVX512
  const bool useAvx512 = useAvx2 && af2_detail::af2HasAvx512();
#else
  const bool useAvx512 = false;
#endif

  // the whole alignment's profile, float32 as the JavaScript holds it
  std::vector<float> msaProfile((size_t)length * 23, 0.0f);
  if (depth <= (1 << 24)) {
    const bool parEnc = (size_t)depth * (size_t)length >= (size_t)512 * 1024;
    const size_t nEncSlots = parEnc ? std::max<size_t>(1, detail::maxParallelThreads()) : 1;
    const size_t cntStride = (size_t)length * 32;
    struct alignas(64) EncWorkerSlot { std::vector<uint32_t> cnt; };
    std::vector<EncWorkerSlot> workerSlots(nEncSlots);
    auto encRows = [&](size_t lo, size_t hi, size_t tid) {
      std::vector<uint32_t>& localCnt = workerSlots[tid < nEncSlots ? tid : 0].cnt;
      localCnt.assign(cntStride, 0u);
      uint32_t* const lcBase = localCnt.data();
      uint8_t* encBase = encodedData;
      const uint8_t* const codeLut = CODE.data();
      for (size_t row = lo; row < hi; ++row) {
        const int srcRow = keep[row];
        uint8_t* e = encBase + row * (size_t)length;
        const char* seq = usedFlat ? flat.rowSeq(srcRow) : parsed.sequences[srcRow].data();
#if LF_AF2_X86_AVX2
        if (useAvx2 && length >= 32) {
          af2_detail::encodeSeqAvx2(seq, e, length, codeLut);
          int r = 0;
          for (; r + 4 <= length; r += 4) {
            ++lcBase[(size_t)(r + 0) * 32 + e[r + 0]];
            ++lcBase[(size_t)(r + 1) * 32 + e[r + 1]];
            ++lcBase[(size_t)(r + 2) * 32 + e[r + 2]];
            ++lcBase[(size_t)(r + 3) * 32 + e[r + 3]];
          }
          for (; r < length; ++r) ++lcBase[(size_t)r * 32 + e[r]];
          continue;
        }
#endif
#if LF_AF2_ARM_NEON
        if (length >= 16) {
          af2_detail::encodeSeqNeon(seq, e, length, codeLut);
          int r = 0;
          for (; r + 4 <= length; r += 4) {
            ++lcBase[(size_t)(r + 0) * 32 + e[r + 0]];
            ++lcBase[(size_t)(r + 1) * 32 + e[r + 1]];
            ++lcBase[(size_t)(r + 2) * 32 + e[r + 2]];
            ++lcBase[(size_t)(r + 3) * 32 + e[r + 3]];
          }
          for (; r < length; ++r) ++lcBase[(size_t)r * 32 + e[r]];
          continue;
        }
#endif
        int r = 0;
        for (; r + 4 <= length; r += 4) {
          const uint8_t c0 = codeLut[(unsigned char)seq[r + 0]];
          const uint8_t c1 = codeLut[(unsigned char)seq[r + 1]];
          const uint8_t c2 = codeLut[(unsigned char)seq[r + 2]];
          const uint8_t c3 = codeLut[(unsigned char)seq[r + 3]];
          e[r + 0] = c0; e[r + 1] = c1; e[r + 2] = c2; e[r + 3] = c3;
          ++lcBase[(size_t)(r + 0) * 32 + c0];
          ++lcBase[(size_t)(r + 1) * 32 + c1];
          ++lcBase[(size_t)(r + 2) * 32 + c2];
          ++lcBase[(size_t)(r + 3) * 32 + c3];
        }
        for (; r < length; ++r) {
          const uint8_t code = codeLut[(unsigned char)seq[r]];
          e[r] = code;
          ++lcBase[(size_t)r * 32 + code];
        }
      }
    };
    if (parEnc) detail::parallelFor((size_t)depth, 256, encRows);
    else encRows(0, (size_t)depth, 0);
    if (workerSlots[0].cnt.empty()) workerSlots[0].cnt.assign(cntStride, 0u);
    uint32_t* const baseCnt = workerSlots[0].cnt.data();
    for (size_t s = 1; s < nEncSlots; ++s) {
      if (workerSlots[s].cnt.empty()) continue;
      const uint32_t* const sc = workerSlots[s].cnt.data();
      for (size_t i = 0; i < cntStride; ++i) baseCnt[i] += sc[i];
    }
    for (int r = 0; r < length; ++r) {
      const uint32_t* src = baseCnt + (size_t)r * 32;
      float* dst = msaProfile.data() + (size_t)r * 23;
      for (int c = 0; c < 23; ++c) dst[c] = (float)((double)(float)src[c] / depth);
    }
  } else {
    uint8_t* encBase = encodedData;
    for (int row = 0; row < depth; ++row) {
      const int srcRow = keep[row];
      uint8_t* e = encBase + (size_t)row * (size_t)length;
      const char* seq = usedFlat ? flat.rowSeq(srcRow) : parsed.sequences[srcRow].data();
      for (int r = 0; r < length; ++r) {
        const uint8_t code = CODE[(unsigned char)seq[r]];
        e[r] = code;
        msaProfile[(size_t)r * 23 + code] += 1.0f;
      }
    }
    for (auto& v : msaProfile) v = (float)((double)v / depth);
  }
  // Release parsed input sequence storage before pass allocations.
  flat = detail::FlatA3m{};
  parsed = A3m{};

  // Precompute exact double cumulative distribution per residue for O(1)-overhead profile sampling.
  std::vector<double> profCdf((size_t)length * 23);
  for (int r = 0; r < length; ++r) {
    double cumulative = 0.0;
    const float* pr = msaProfile.data() + (size_t)r * 23;
    double* cd = profCdf.data() + (size_t)r * 23;
    for (int code = 0; code < 23; ++code) {
      cumulative += pr[code];
      cd[code] = cumulative;
    }
  }
  auto sampleProfile = [&](int residue, double uniform) noexcept -> int {
    const double* cd = profCdf.data() + (size_t)residue * 23;
    for (int code = 0; code < 23; ++code) {
      if (uniform < cd[code]) return code;
    }
    return 20;
  };
  const int maxMsa = std::min(o.maxMsa, depth);
  struct Plan { std::vector<int> centers, extras, pool; std::vector<uint8_t> centerCodes; };
  const size_t nPasses = (size_t)o.recycles + 1;
  std::vector<Plan> plans(nPasses);
  auto seed32 = [](double s) -> uint32_t {
    if (!std::isfinite(s) || s == 0.0) return 0u;
    double m = std::fmod(std::trunc(s), 4294967296.0);
    if (m < 0.0) m += 4294967296.0;
    return (uint32_t)m;
  };
  const uint32_t baseSeed32 = seed32(o.seed);
  const uint64_t maskThresh = o.maskFraction <= 0.0 ? 0ULL
                            : (o.maskFraction >= 1.0 ? 4294967296ULL
                                                     : (uint64_t)std::ceil(o.maskFraction * 4294967296.0));
  auto buildPlans = [&](size_t lo, size_t hi, size_t) {
    const uint8_t* encBase = encodedData;
    std::vector<int> remainder;
    remainder.reserve((size_t)std::max(0, depth - 1));
    for (size_t recycle = lo; recycle < hi; ++recycle) {
      const uint32_t seed = baseSeed32 ^ (uint32_t)((uint64_t)(uint32_t)(recycle + 1) * 0x9e3779b9u);
      Mulberry random(seed);
      auto shuffleRange = [&](int* v, int n) {
        if (n <= 2097152) {
          for (int i = n - 1; i > 0; --i) {
            const int other = (int)(((uint64_t)random.nextU32() * (uint64_t)(uint32_t)(i + 1)) >> 32);
            std::swap(v[i], v[other]);
          }
        } else {
          for (int i = n - 1; i > 0; --i) {
            const int other = (int)std::floor(random() * (i + 1));
            std::swap(v[i], v[other]);
          }
        }
      };
      const int remN = std::max(0, depth - 1);
      remainder.resize((size_t)remN);
      for (int i = 0; i < remN; ++i) remainder[(size_t)i] = i + 1;
      shuffleRange(remainder.data(), remN);
      Plan& p = plans[recycle];
      const int take = std::max(0, maxMsa - 1);
      const int nTake = std::min(take, remN);
      p.centers.resize((size_t)nTake + 1);
      p.centers[0] = 0;
      if (nTake > 0) std::memcpy(p.centers.data() + 1, remainder.data(), (size_t)nTake * sizeof(int));
      const int poolN = remN - nTake;
      p.pool.resize((size_t)poolN);
      if (poolN > 0) std::memcpy(p.pool.data(), remainder.data() + nTake, (size_t)poolN * sizeof(int));
      shuffleRange(p.pool.data(), poolN);
      const int extN = std::min(poolN, o.maxExtra);
      p.extras.assign(p.pool.begin(), p.pool.begin() + extN);
      p.centerCodes.resize(p.centers.size() * (size_t)length);
      for (size_t c = 0; c < p.centers.size(); ++c)
        std::memcpy(p.centerCodes.data() + c * (size_t)length, encBase + (size_t)p.centers[c] * (size_t)length, (size_t)length);
      if (maskThresh != 0ULL) {
        const size_t totalCodes = p.centerCodes.size();
        uint8_t* cc = p.centerCodes.data();
        int col = 0;
        for (size_t index = 0; index < totalCodes; ++index) {
          if ((uint64_t)random.nextU32() < maskThresh) {
            const uint8_t original = cc[index];
            const double draw = random();
            if (draw < 0.7) cc[index] = 22;
            else if (draw < 0.8) cc[index] = (uint8_t)sampleProfile(col, random());
            else if (draw < 0.9) cc[index] = original;
            else cc[index] = (uint8_t)std::floor(random() * 20);
          }
          if (++col == length) col = 0;
        }
      }
    }
  };
  if (nPasses > 1 && ((size_t)depth + (size_t)maxMsa * (size_t)length) * nPasses >= 131072)
    detail::parallelFor(nPasses, 1, buildPlans);
  else
    buildPlans(0, nPasses, 0);
  std::vector<double>().swap(profCdf);
  std::vector<float>().swap(msaProfile);

  auto deletionValue = [](double v) { return jsmath::atan(v / 3) * 2 / M_PI; };
  std::array<float, 256> delValLut255;
  for (int i = 0; i < 256; ++i) delValLut255[i] = (float)deletionValue((double)i);
  const float delZeroVal = delValLut255[0];
  auto fastDeletionValueF = [&](float v) -> float {
    if (v >= 0.0f && v < 255.0f) {
      const int iv = (int)v;
      if ((float)iv == v) return delValLut255[iv];
    }
    return (float)deletionValue((double)v);
  };
  F.passes.resize(nPasses);

  // Pre-allocate all passes' output buffers: for RawOut, calloc provides OS demand-zeroed pages
  // for large sparse/zero-default tensors (msaFeat, extraHasDeletion, extraDeletionValue) with
  // zero CPU zero-fill instructions, and extraMsa is allocated uninitialized for direct int32 fill.
  for (size_t k = 0; k < nPasses; ++k) {
    F.passes[k].centres = (int)plans[k].centers.size();
    F.passes[k].extras = std::max(1, (int)plans[k].extras.size());
  }
  if constexpr (RawOut) {
    // Allocate all VM mappings on the main thread first (avoids concurrent allocator/VM lock contention),
    // then run SIMD 1.0f mask fills across workers when large.
    struct FillSlice { float* dst; size_t n; float val; };
    std::vector<FillSlice> fills;
    fills.reserve(nPasses * 2);
    size_t fillElems = 0;
    for (size_t k = 0; k < nPasses; ++k) {
      OutPass& out = F.passes[k];
      const int centres = F.passes[k].centres;
      const int extraSequences = F.passes[k].extras;
      const int extras = (int)plans[k].extras.size();
      const size_t nMsaFeat = (size_t)centres * (size_t)length * 49;
      const size_t nMsaMask = (size_t)centres * (size_t)length;
      const size_t nExtra = (size_t)extraSequences * (size_t)length;
      out.msaFeat.allocateZeroed(nMsaFeat);
      out.msaMask.allocate(nMsaMask);
      if (nMsaMask > 0) { fills.push_back({out.msaMask.asFloat(), nMsaMask, 1.0f}); fillElems += nMsaMask; }
      if (extras == 0) out.extraMsa.allocateZeroed(nExtra);
      else out.extraMsa.allocate(nExtra);
      out.extraHasDeletion.allocateZeroed(nExtra);
      out.extraDeletionValue.allocateZeroed(nExtra);
      if (extras == 0) {
        out.extraMsaMask.allocateZeroed(nExtra);
      } else {
        out.extraMsaMask.allocate(nExtra);
        if (nExtra > 0) { fills.push_back({out.extraMsaMask.asFloat(), nExtra, 1.0f}); fillElems += nExtra; }
      }
    }
    if (fillElems >= 262144) {
      // On Linux (MADV_HUGEPAGE + multi-socket NUMA), keep 2 MB hugepage-aligned (524288-float) tiles
      // sorted largest-first so two threads never contend faulting the same 2 MB hugepage; on macOS
      // unified memory with P/E cores, use 256 KB (65536-float) work-stealing tiles.
#if defined(__linux__)
      constexpr size_t kFillTile = 524288;
#else
      constexpr size_t kFillTile = 65536;
#endif
      std::stable_sort(fills.begin(), fills.end(),
                       [](const FillSlice& a, const FillSlice& b) { return a.n > b.n; });
      struct FillTile { float* dst; size_t n; float val; };
      std::vector<FillTile> tiles;
      tiles.reserve(fillElems / kFillTile + fills.size());
      for (const auto& f : fills) {
        for (size_t off = 0; off < f.n; off += kFillTile) {
          tiles.push_back({f.dst + off, std::min(kFillTile, f.n - off), f.val});
        }
      }
      std::atomic<size_t> nextTile{0};
      const size_t nFillWorkers = std::min<size_t>(tiles.size(), std::max<size_t>(1, detail::maxParallelThreads()));
      detail::parallelFor(nFillWorkers, 1, [&](size_t, size_t, size_t) {
        for (;;) {
          const size_t ti = nextTile.fetch_add(1, std::memory_order_relaxed);
          if (ti >= tiles.size()) break;
          af2_detail::fillFloatVal(tiles[ti].dst, tiles[ti].n, tiles[ti].val, useAvx2);
        }
      });
    } else {
      for (const auto& f : fills) af2_detail::fillFloatVal(f.dst, f.n, f.val, useAvx2);
    }
  } else {
    struct AllocTask { size_t k; int kind; size_t n; float val; };
    std::vector<AllocTask> allocTasks;
    allocTasks.reserve(nPasses * 6);
    size_t totalOutFloats = 0;
    for (size_t k = 0; k < nPasses; ++k) {
      const int centres = F.passes[k].centres;
      const int extraSequences = F.passes[k].extras;
      const int extras = (int)plans[k].extras.size();
      const size_t nMsaFeat = (size_t)centres * (size_t)length * 49;
      const size_t nMsaMask = (size_t)centres * (size_t)length;
      const size_t nExtra = (size_t)extraSequences * (size_t)length;
      totalOutFloats += nMsaFeat + nMsaMask + 4 * nExtra;
      allocTasks.push_back({k, 0, nMsaFeat, 0.0f});
      allocTasks.push_back({k, 2, nExtra, 0.0f});
      allocTasks.push_back({k, 3, nExtra, 0.0f});
      allocTasks.push_back({k, 4, nExtra, 0.0f});
      allocTasks.push_back({k, 5, nExtra, extras > 0 ? 1.0f : 0.0f});
      allocTasks.push_back({k, 1, nMsaMask, 1.0f});
    }
    std::stable_sort(allocTasks.begin(), allocTasks.end(),
                     [](const AllocTask& a, const AllocTask& b) { return a.n > b.n; });
    auto execAlloc = [&](size_t ti) {
      const auto& t = allocTasks[ti];
      OutPass& out = F.passes[t.k];
      auto allocVec = [&](std::vector<float>& v) {
        v.resize(t.n);
        if (t.val != 0.0f) af2_detail::fillFloatVal(v.data(), t.n, t.val, useAvx2);
      };
      if (t.kind == 0) allocVec(out.msaFeat);
      else if (t.kind == 1) allocVec(out.msaMask);
      else if (t.kind == 2) allocVec(out.extraMsa);
      else if (t.kind == 3) allocVec(out.extraHasDeletion);
      else if (t.kind == 4) allocVec(out.extraDeletionValue);
      else allocVec(out.extraMsaMask);
    };
    if (totalOutFloats >= 262144) {
      std::atomic<size_t> nextAlloc{0};
      const size_t nAllocWorkers = std::min<size_t>(allocTasks.size(), 8);
      detail::parallelFor(nAllocWorkers, 1, [&](size_t, size_t, size_t) {
        for (;;) {
          const size_t ti = nextAlloc.fetch_add(1, std::memory_order_relaxed);
          if (ti >= allocTasks.size()) break;
          execAlloc(ti);
        }
      });
    } else {
      for (size_t ti = 0; ti < allocTasks.size(); ++ti) execAlloc(ti);
    }
  }

  auto msaFeatPtr = [](OutPass& pass) noexcept -> float* {
    if constexpr (RawOut) {
      return pass.msaFeat.asFloat();
    } else {
      return pass.msaFeat.data();
    }
  };

  const uint8_t* const encBase = encodedData;
  const bool multimer = o.multimerClustering;
  int nPlanes = 1;
  while (nPlanes < 31 && (1u << nPlanes) <= (unsigned)length) ++nPlanes;
  if (nPlanes < 6) nPlanes = 6;

  // Shared L1-tiled centre-range builder for centre c over columns [colBeg, colEnd) given its exact ascending
  // member list `memIdx[0..numMembers)`. Splitting huge clusters (e.g. query centre) across column ranges lets
  // all workers process them in parallel with 100% 0-ULP bit-identical per-column float32 summation order.
  auto buildCentreRange = [&](int c, int colBeg, int colEnd, const Plan& p, OutPass& out,
                              const int* memIdx, size_t numMembers, const float* rowWeightPtr,
                              float countOrShare, bool clusterOv, bool unitWeights) {
    const uint8_t* const cCodes = p.centerCodes.data() + (size_t)c * (size_t)length;
    const int cRow = p.centers[c];
    const int cDelRow = delRowOf(cRow);
    const uint8_t* const cDel8 = delStore.rowPtr(cDelRow);
    const bool cRowOv = delStore.rowOv(cDelRow);
    const size_t cBaseCell = (size_t)cDelRow * (size_t)length;
    float* const dstBase = msaFeatPtr(out) + (size_t)c * (size_t)length * 49;

    // Fast path for empty cluster (0 assigned members).
    if (numMembers == 0) {
      const float count = (float)(1 + 1e-6);
      const float singleProb = multimer ? 1.0f : (float)(1.0 / (double)count);
      for (int r = colBeg; r < colEnd; ++r) {
        float* o49 = dstBase + (size_t)r * 49;
        const uint8_t cc = cCodes[r];
        o49[cc] = 1.0f;
        o49[25 + cc] = singleProb;
        const uint8_t dv = cDel8[r];
        if (dv != 0) {
          if (dv < 255 || !cRowOv) {
            o49[23] = 1.0f;
            o49[24] = delValLut255[dv];
            o49[48] = multimer ? delValLut255[dv] : (float)deletionValue((double)dv / (double)count);
          } else {
            const float delF = (float)detail::lookupOverflow(delStore.delOverflow, cBaseCell + (size_t)r);
            const double delD = (double)delF;
            o49[23] = (float)std::min(delD, 1.0);
            o49[24] = fastDeletionValueF(delF);
            o49[48] = delF == 0.0f ? delZeroVal
                    : (multimer ? fastDeletionValueF(delF) : (float)deletionValue(delD / (double)count));
          }
        }
      }
      return;
    }

    // Small-cluster direct path (<= 24 members): accumulate directly into L1-hot o49[25..47], zero prof buffer or memset!
    if (numMembers <= 24) {
      const uint8_t* mEnc[24];
      const uint8_t* mDel[24];
      bool mOv[24];
      size_t mBase[24];
      float mW[24];
      for (size_t i = 0; i < numMembers; ++i) {
        const int e = memIdx[i];
        const int row = p.pool[e];
        mEnc[i] = encBase + (size_t)row * (size_t)length;
        const int mDelRow = delRowOf(row);
        mDel[i] = delStore.rowPtr(mDelRow);
        mOv[i] = delStore.rowOv(mDelRow);
        mBase[i] = (size_t)mDelRow * (size_t)length;
        mW[i] = multimer ? rowWeightPtr[e] : 1.0f;
      }
      if (!multimer) {
        const float count = countOrShare;
        float divLut[26];
        for (size_t m = 1; m <= numMembers + 1; ++m) divLut[m] = (float)((double)(float)m / (double)count);
        for (int r0 = colBeg; r0 < colEnd; r0 += 64) {
          const int r1 = std::min(colEnd, r0 + 64);
          for (int r = r0; r < r1; ++r) {
            float* o49 = dstBase + (size_t)r * 49;
            const uint8_t cc = cCodes[r];
            o49[cc] = 1.0f;
            uint32_t nz = 1u << cc;
            o49[25 + cc] = 1.0f;
            float ds = 0.0f;
            const uint8_t cdv = cDel8[r];
            if (cdv != 0) {
              if (cdv < 255 || !cRowOv) {
                ds = (float)cdv;
                o49[23] = 1.0f;
                o49[24] = delValLut255[cdv];
              } else {
                ds = (float)detail::lookupOverflow(delStore.delOverflow, cBaseCell + (size_t)r);
                o49[23] = (float)std::min((double)ds, 1.0);
                o49[24] = fastDeletionValueF(ds);
              }
            }
            for (size_t i = 0; i < numMembers; ++i) {
              const uint8_t code = mEnc[i][r];
              o49[25 + code] = o49[25 + code] + 1.0f;
              nz |= (1u << code);
              const uint8_t dv = mDel[i][r];
              if (dv != 0) {
                const float v = (dv == 255 && mOv[i]) ? (float)detail::lookupOverflow(delStore.delOverflow, mBase[i] + (size_t)r)
                                                      : (float)dv;
                ds = ds + v;
              }
            }
            while (nz) {
              const int code = af2_detail::ctz32(nz);
              nz &= nz - 1u;
              o49[25 + code] = divLut[(int)o49[25 + code]];
            }
            if (ds != 0.0f) o49[48] = (float)deletionValue((double)ds / (double)count);
          }
        }
      } else if (unitWeights) {
        // Untied multimer members all carry weight 1.0f: precompute exact 0-ULP division LUTs once per cluster
        // instead of executing 64-bit FDIV for every non-zero amino acid at every residue.
        const double lenD = (double)length;
        const double denominator = lenD * countOrShare + 1;
        float divLut0[26], divLut1[26];
        divLut0[0] = 0.0f;
        divLut1[0] = (float)(1.0 / denominator);
        for (size_t m = 1; m <= numMembers; ++m) {
          const double num0 = lenD * (double)(float)m;
          divLut0[m] = (float)(num0 / denominator);
          divLut1[m] = (float)((num0 + 1.0) / denominator);
        }
        for (int r0 = colBeg; r0 < colEnd; r0 += 64) {
          const int r1 = std::min(colEnd, r0 + 64);
          for (int r = r0; r < r1; ++r) {
            float* o49 = dstBase + (size_t)r * 49;
            const uint8_t cc = cCodes[r];
            o49[cc] = 1.0f;
            uint32_t nz = 1u << cc;
            double deletion = 0.0;
            const uint8_t cdv = cDel8[r];
            if (cdv != 0) {
              if (cdv < 255 || !cRowOv) {
                deletion = (double)cdv;
                o49[23] = 1.0f;
                o49[24] = delValLut255[cdv];
              } else {
                const float delVal = (float)detail::lookupOverflow(delStore.delOverflow, cBaseCell + (size_t)r);
                deletion = (double)delVal;
                o49[23] = (float)std::min(deletion, 1.0);
                o49[24] = fastDeletionValueF(delVal);
              }
            }
            float ds = 0.0f;
            for (size_t i = 0; i < numMembers; ++i) {
              const uint8_t code = mEnc[i][r];
              o49[25 + code] = o49[25 + code] + 1.0f;
              nz |= (1u << code);
              const uint8_t dv = mDel[i][r];
              if (dv != 0) {
                const float v = (dv == 255 && mOv[i]) ? (float)detail::lookupOverflow(delStore.delOverflow, mBase[i] + (size_t)r)
                                                      : (float)dv;
                ds = ds + v;
              }
            }
            while (nz) {
              const int code = af2_detail::ctz32(nz);
              nz &= nz - 1u;
              const int cnt = (int)o49[25 + code];
              o49[25 + code] = (code == cc) ? divLut1[cnt] : divLut0[cnt];
            }
            const double num = lenD * ds + deletion;
            if (num != 0.0) o49[48] = (float)deletionValue(num / denominator);
          }
        }
      } else {
        const double denominator = (double)length * countOrShare + 1;
        for (int r0 = colBeg; r0 < colEnd; r0 += 64) {
          const int r1 = std::min(colEnd, r0 + 64);
          for (int r = r0; r < r1; ++r) {
            float* o49 = dstBase + (size_t)r * 49;
            const uint8_t cc = cCodes[r];
            o49[cc] = 1.0f;
            uint32_t nz = 1u << cc;
            double deletion = 0.0;
            const uint8_t cdv = cDel8[r];
            if (cdv != 0) {
              if (cdv < 255 || !cRowOv) {
                deletion = (double)cdv;
                o49[23] = 1.0f;
                o49[24] = delValLut255[cdv];
              } else {
                const float delVal = (float)detail::lookupOverflow(delStore.delOverflow, cBaseCell + (size_t)r);
                deletion = (double)delVal;
                o49[23] = (float)std::min(deletion, 1.0);
                o49[24] = fastDeletionValueF(delVal);
              }
            }
            float ds = 0.0f;
            for (size_t i = 0; i < numMembers; ++i) {
              const uint8_t code = mEnc[i][r];
              o49[25 + code] = o49[25 + code] + mW[i];
              nz |= (1u << code);
              const uint8_t dv = mDel[i][r];
              if (dv != 0) {
                const float v = (dv == 255 && mOv[i]) ? (float)detail::lookupOverflow(delStore.delOverflow, mBase[i] + (size_t)r)
                                                      : (float)dv;
                ds = ds + mW[i] * v;
              }
            }
            while (nz) {
              const int code = af2_detail::ctz32(nz);
              nz &= nz - 1u;
              o49[25 + code] = (float)(((double)length * o49[25 + code] + (code == cc ? 1 : 0)) / denominator);
            }
            const double num = (double)length * ds + deletion;
            if (num != 0.0) o49[48] = (float)deletionValue(num / denominator);
          }
        }
      }
      return;
    }

    // Medium/large cluster path: L1-resident power-of-2-stride column strip with SIMD non-zero-only flush.
    if (!multimer) {
      constexpr int STRIP = 256;
      const float count = countOrShare;
      const size_t lutLen = std::min<size_t>(numMembers + 2, 4096);
      float divLut[4096];
      divLut[0] = 0.0f;
      for (size_t m = 1; m < lutLen; ++m) divLut[m] = (float)((double)(float)m / (double)count);

      const bool useU8Prof = (numMembers + 1) <= 255;
      const bool useU16Prof = !useU8Prof && (numMembers + 1) <= 65535;
      const bool useIntDel = (numMembers + 1) <= 65535 && !clusterOv;  // max sum <= 65536 * 254 < 2^24 (exact in float32)

      alignas(32) uint8_t prof8[STRIP][32];
      alignas(32) uint16_t prof16[STRIP][32];
      std::vector<float> profF((!useU8Prof && !useU16Prof) ? (size_t)STRIP * 32 : 0);
      uint32_t delInt[STRIP];
      float delF[STRIP];

      for (int r0 = colBeg; r0 < colEnd; r0 += STRIP) {
        const int r1 = std::min(colEnd, r0 + STRIP);
        const int w = r1 - r0;
        if (useU8Prof) {
          std::memset(prof8, 0, (size_t)w * 32 * sizeof(uint8_t));
          for (int k = 0; k < w; ++k) prof8[k][cCodes[r0 + k]] = 1;
        } else if (useU16Prof) {
          std::memset(prof16, 0, (size_t)w * 32 * sizeof(uint16_t));
          for (int k = 0; k < w; ++k) prof16[k][cCodes[r0 + k]] = 1;
        } else {
          std::memset(profF.data(), 0, (size_t)w * 32 * sizeof(float));
          for (int k = 0; k < w; ++k) profF[(size_t)k * 32 + cCodes[r0 + k]] = 1.0f;
        }
        if (useIntDel) {
          for (int k = 0; k < w; ++k) delInt[k] = cDel8[r0 + k];
        } else {
          for (int k = 0; k < w; ++k) delF[k] = delStore.at(cDelRow, r0 + k);
        }

        for (size_t i = 0; i < numMembers; ++i) {
#if defined(__GNUC__) || defined(__clang__)
          if (i + 4 < numMembers) {
            const int pfRow = p.pool[memIdx[i + 4]];
            __builtin_prefetch(encBase + (size_t)pfRow * (size_t)length + r0, 0, 1);
            __builtin_prefetch(delStore.rowPtr(delRowOf(pfRow)) + r0, 0, 1);
          }
#endif
          const int row = p.pool[memIdx[i]];
          const uint8_t* const er = encBase + (size_t)row * (size_t)length + r0;
          const int mDelRow = delRowOf(row);
          const uint8_t* const md8 = delStore.rowPtr(mDelRow) + r0;
          if (useU8Prof) {
            uint8_t (*pr)[32] = prof8;
            int k = 0;
            for (; k + 4 <= w; k += 4, pr += 4) {
              ++pr[0][er[k + 0]]; ++pr[1][er[k + 1]];
              ++pr[2][er[k + 2]]; ++pr[3][er[k + 3]];
            }
            for (; k < w; ++k, ++pr) ++pr[0][er[k]];
          } else if (useU16Prof) {
            uint16_t (*pr)[32] = prof16;
            int k = 0;
            for (; k + 4 <= w; k += 4, pr += 4) {
              ++pr[0][er[k + 0]]; ++pr[1][er[k + 1]];
              ++pr[2][er[k + 2]]; ++pr[3][er[k + 3]];
            }
            for (; k < w; ++k, ++pr) ++pr[0][er[k]];
          } else {
            float* pr = profF.data();
            for (int k = 0; k < w; ++k, pr += 32) {
              const uint8_t code = er[k];
              pr[code] = pr[code] + 1.0f;
            }
          }
          if (useIntDel) {
            int k = 0;
            for (; k + 7 < w; k += 8) {
              uint64_t dw = 0;
              std::memcpy(&dw, md8 + k, 8);
              if (dw != 0) {
                for (int q = 0; q < 8; ++q) delInt[k + q] += md8[k + q];
              }
            }
            for (; k < w; ++k) delInt[k] += md8[k];
          } else {
            const bool mOv = delStore.rowOv(mDelRow);
            if (!mOv) {
              int k = 0;
              for (; k + 7 < w; k += 8) {
                uint64_t dw = 0;
                std::memcpy(&dw, md8 + k, 8);
                if (dw != 0) {
                  for (int q = 0; q < 8; ++q) {
                    const uint8_t dv = md8[k + q];
                    if (dv) delF[k + q] = delF[k + q] + (float)dv;
                  }
                }
              }
              for (; k < w; ++k) {
                const uint8_t dv = md8[k];
                if (dv) delF[k] = delF[k] + (float)dv;
              }
            } else {
              const size_t mBase = (size_t)mDelRow * (size_t)length + (size_t)r0;
              for (int k = 0; k < w; ++k) {
                const uint8_t dv = md8[k];
                if (dv) {
                  const float v = dv == 255 ? (float)detail::lookupOverflow(delStore.delOverflow, mBase + (size_t)k)
                                            : (float)dv;
                  delF[k] = delF[k] + v;
                }
              }
            }
          }
        }

        for (int k = 0; k < w; ++k) {
          const int r = r0 + k;
          float* o49 = dstBase + (size_t)r * 49;
          o49[cCodes[r]] = 1.0f;
          const uint8_t cdv = cDel8[r];
          if (cdv != 0) {
            if (cdv < 255 || !cRowOv) {
              o49[23] = 1.0f;
              o49[24] = delValLut255[cdv];
            } else {
              const float delVal = (float)detail::lookupOverflow(delStore.delOverflow, cBaseCell + (size_t)r);
              o49[23] = (float)std::min((double)delVal, 1.0);
              o49[24] = fastDeletionValueF(delVal);
            }
          }
          if (useU8Prof) {
#if LF_AF2_X86_AVX2
            if (useAvx2) {
              af2_detail::flushProf8Avx2(prof8[k], divLut, o49 + 25);
            } else
#endif
#if LF_AF2_ARM_NEON
            {
              af2_detail::flushProf8Neon(prof8[k], divLut, o49 + 25);
            }
#else
            {
              const uint8_t* pr = prof8[k];
              for (int code = 0; code < 23; ++code) {
                const uint8_t cnt = pr[code];
                if (cnt) o49[25 + code] = divLut[cnt];
              }
            }
#endif
          } else if (useU16Prof) {
#if LF_AF2_X86_AVX2
            if (useAvx2) {
              af2_detail::flushProf16Avx2(prof16[k], divLut, lutLen, count, o49 + 25);
            } else
#endif
#if LF_AF2_ARM_NEON
            {
              af2_detail::flushProf16Neon(prof16[k], divLut, lutLen, count, o49 + 25);
            }
#else
            {
              const uint16_t* pr = prof16[k];
              for (int code = 0; code < 23; ++code) {
                const uint16_t cnt = pr[code];
                if (cnt) o49[25 + code] = cnt < lutLen ? divLut[cnt] : (float)((double)(float)cnt / (double)count);
              }
            }
#endif
          } else {
            const float* pr = profF.data() + (size_t)k * 32;
            for (int code = 0; code < 23; ++code) {
              if (pr[code] != 0.0f) o49[25 + code] = (float)((double)pr[code] / (double)count);
            }
          }
          const float ds = useIntDel ? (float)delInt[k] : delF[k];
          if (ds != 0.0f) o49[48] = (float)deletionValue((double)ds / (double)count);
        }
      }
    } else if (unitWeights && numMembers <= 4095) {
      // Untied medium/large multimer cluster: exact integer count & deletion accumulation + LUT flush (0 FDIVs/residue).
      constexpr int STRIP = 256;
      const double lenD = (double)length;
      const double denominator = lenD * countOrShare + 1;
      const size_t lutLen = numMembers + 1;
      float divLut0[4096], divLut1[4096];
      divLut0[0] = 0.0f;
      divLut1[0] = (float)(1.0 / denominator);
      for (size_t m = 1; m < lutLen; ++m) {
        const double num0 = lenD * (double)(float)m;
        divLut0[m] = (float)(num0 / denominator);
        divLut1[m] = (float)((num0 + 1.0) / denominator);
      }

      const bool useU8Prof = numMembers <= 255;
      const bool useIntDel = !clusterOv;
      alignas(32) uint8_t prof8[STRIP][32];
      alignas(32) uint16_t prof16[STRIP][32];
      uint32_t delInt[STRIP];
      float delF[STRIP];

      for (int r0 = colBeg; r0 < colEnd; r0 += STRIP) {
        const int r1 = std::min(colEnd, r0 + STRIP);
        const int w = r1 - r0;
        if (useU8Prof) std::memset(prof8, 0, (size_t)w * 32 * sizeof(uint8_t));
        else std::memset(prof16, 0, (size_t)w * 32 * sizeof(uint16_t));
        if (useIntDel) std::memset(delInt, 0, (size_t)w * sizeof(uint32_t));
        else std::memset(delF, 0, (size_t)w * sizeof(float));

        for (size_t i = 0; i < numMembers; ++i) {
#if defined(__GNUC__) || defined(__clang__)
          if (i + 4 < numMembers) {
            const int pfRow = p.pool[memIdx[i + 4]];
            __builtin_prefetch(encBase + (size_t)pfRow * (size_t)length + r0, 0, 1);
            __builtin_prefetch(delStore.rowPtr(delRowOf(pfRow)) + r0, 0, 1);
          }
#endif
          const int row = p.pool[memIdx[i]];
          const uint8_t* const er = encBase + (size_t)row * (size_t)length + r0;
          const int mDelRow = delRowOf(row);
          const uint8_t* const md8 = delStore.rowPtr(mDelRow) + r0;
          if (useU8Prof) {
            uint8_t (*pr)[32] = prof8;
            int k = 0;
            for (; k + 4 <= w; k += 4, pr += 4) {
              ++pr[0][er[k + 0]]; ++pr[1][er[k + 1]];
              ++pr[2][er[k + 2]]; ++pr[3][er[k + 3]];
            }
            for (; k < w; ++k, ++pr) ++pr[0][er[k]];
          } else {
            uint16_t (*pr)[32] = prof16;
            int k = 0;
            for (; k + 4 <= w; k += 4, pr += 4) {
              ++pr[0][er[k + 0]]; ++pr[1][er[k + 1]];
              ++pr[2][er[k + 2]]; ++pr[3][er[k + 3]];
            }
            for (; k < w; ++k, ++pr) ++pr[0][er[k]];
          }
          if (useIntDel) {
            int dk = 0;
            for (; dk + 7 < w; dk += 8) {
              uint64_t dw = 0;
              std::memcpy(&dw, md8 + dk, 8);
              if (dw != 0) {
                for (int q = 0; q < 8; ++q) delInt[dk + q] += md8[dk + q];
              }
            }
            for (; dk < w; ++dk) delInt[dk] += md8[dk];
          } else {
            const bool mOv = delStore.rowOv(mDelRow);
            if (!mOv) {
              int dk = 0;
              for (; dk + 7 < w; dk += 8) {
                uint64_t dw = 0;
                std::memcpy(&dw, md8 + dk, 8);
                if (dw != 0) {
                  for (int q = 0; q < 8; ++q) {
                    const uint8_t dv = md8[dk + q];
                    if (dv) delF[dk + q] = delF[dk + q] + (float)dv;
                  }
                }
              }
              for (; dk < w; ++dk) {
                const uint8_t dv = md8[dk];
                if (dv) delF[dk] = delF[dk] + (float)dv;
              }
            } else {
              const size_t mBase = (size_t)mDelRow * (size_t)length + (size_t)r0;
              for (int dk = 0; dk < w; ++dk) {
                const uint8_t dv = md8[dk];
                if (dv) {
                  const float v = dv == 255 ? (float)detail::lookupOverflow(delStore.delOverflow, mBase + (size_t)dk)
                                            : (float)dv;
                  delF[dk] = delF[dk] + v;
                }
              }
            }
          }
        }

        for (int k = 0; k < w; ++k) {
          const int r = r0 + k;
          float* o49 = dstBase + (size_t)r * 49;
          const uint8_t cc = cCodes[r];
          o49[cc] = 1.0f;
          double deletion = 0.0;
          const uint8_t cdv = cDel8[r];
          if (cdv != 0) {
            if (cdv < 255 || !cRowOv) {
              deletion = (double)cdv;
              o49[23] = 1.0f;
              o49[24] = delValLut255[cdv];
            } else {
              const float delVal = (float)detail::lookupOverflow(delStore.delOverflow, cBaseCell + (size_t)r);
              deletion = (double)delVal;
              o49[23] = (float)std::min(deletion, 1.0);
              o49[24] = fastDeletionValueF(delVal);
            }
          }
          if (useU8Prof) {
#if LF_AF2_X86_AVX2
            if (useAvx2) {
              af2_detail::flushProf8Avx2(prof8[k], divLut0, o49 + 25);
            } else
#endif
#if LF_AF2_ARM_NEON
            {
              af2_detail::flushProf8Neon(prof8[k], divLut0, o49 + 25);
            }
#else
            {
              const uint8_t* pr = prof8[k];
              for (int code = 0; code < 23; ++code) {
                const uint8_t cnt = pr[code];
                if (cnt) o49[25 + code] = divLut0[cnt];
              }
            }
#endif
            o49[25 + cc] = divLut1[prof8[k][cc]];
          } else {
#if LF_AF2_X86_AVX2
            if (useAvx2) {
              af2_detail::flushProf16Avx2(prof16[k], divLut0, lutLen, 1.0f, o49 + 25);
            } else
#endif
#if LF_AF2_ARM_NEON
            {
              af2_detail::flushProf16Neon(prof16[k], divLut0, lutLen, 1.0f, o49 + 25);
            }
#else
            {
              const uint16_t* pr = prof16[k];
              for (int code = 0; code < 23; ++code) {
                const uint16_t cnt = pr[code];
                if (cnt) o49[25 + code] = divLut0[cnt];
              }
            }
#endif
            o49[25 + cc] = divLut1[prof16[k][cc]];
          }
          const float mDelSum = useIntDel ? (float)delInt[k] : delF[k];
          const double num = lenD * mDelSum + deletion;
          if (num != 0.0) o49[48] = (float)deletionValue(num / denominator);
        }
      }
    } else {
      constexpr int STRIP = 256;
      const double denominator = (double)length * countOrShare + 1;
      alignas(32) float profF[STRIP][24];
      float delF[STRIP];

      for (int r0 = colBeg; r0 < colEnd; r0 += STRIP) {
        const int r1 = std::min(colEnd, r0 + STRIP);
        const int w = r1 - r0;
        std::memset(profF, 0, (size_t)w * 24 * sizeof(float));
        std::memset(delF, 0, (size_t)w * sizeof(float));

        for (size_t i = 0; i < numMembers; ++i) {
#if defined(__GNUC__) || defined(__clang__)
          if (i + 4 < numMembers) {
            const int pfRow = p.pool[memIdx[i + 4]];
            __builtin_prefetch(encBase + (size_t)pfRow * (size_t)length + r0, 0, 1);
            __builtin_prefetch(delStore.rowPtr(delRowOf(pfRow)) + r0, 0, 1);
          }
#endif
          const int e = memIdx[i];
          const int row = p.pool[e];
          const float weight = rowWeightPtr[e];
          const uint8_t* const er = encBase + (size_t)row * (size_t)length + r0;
          const int mDelRow = delRowOf(row);
          const uint8_t* const md8 = delStore.rowPtr(mDelRow) + r0;
          const bool mOv = delStore.rowOv(mDelRow);
          float (*pr)[24] = profF;
          int k = 0;
          for (; k + 4 <= w; k += 4, pr += 4) {
            const uint8_t c0 = er[k + 0], c1 = er[k + 1], c2 = er[k + 2], c3 = er[k + 3];
            pr[0][c0] = pr[0][c0] + weight;
            pr[1][c1] = pr[1][c1] + weight;
            pr[2][c2] = pr[2][c2] + weight;
            pr[3][c3] = pr[3][c3] + weight;
          }
          for (; k < w; ++k, ++pr) {
            const uint8_t c0 = er[k];
            pr[0][c0] = pr[0][c0] + weight;
          }
          if (!mOv) {
            int dk = 0;
            for (; dk + 7 < w; dk += 8) {
              uint64_t dw = 0;
              std::memcpy(&dw, md8 + dk, 8);
              if (dw != 0) {
                for (int q = 0; q < 8; ++q) {
                  const uint8_t dv = md8[dk + q];
                  if (dv) delF[dk + q] = delF[dk + q] + weight * (float)dv;
                }
              }
            }
            for (; dk < w; ++dk) {
              const uint8_t dv = md8[dk];
              if (dv) delF[dk] = delF[dk] + weight * (float)dv;
            }
          } else {
            const size_t mBase = (size_t)mDelRow * (size_t)length + (size_t)r0;
            for (int dk = 0; dk < w; ++dk) {
              const uint8_t dv = md8[dk];
              if (dv) {
                const float v = dv == 255 ? (float)detail::lookupOverflow(delStore.delOverflow, mBase + (size_t)dk)
                                          : (float)dv;
                delF[dk] = delF[dk] + weight * v;
              }
            }
          }
        }

        const double lenD = (double)length;
        for (int k = 0; k < w; ++k) {
          const int r = r0 + k;
          float* o49 = dstBase + (size_t)r * 49;
          const uint8_t cc = cCodes[r];
          o49[cc] = 1.0f;
          double deletion = 0.0;
          const uint8_t cdv = cDel8[r];
          if (cdv != 0) {
            if (cdv < 255 || !cRowOv) {
              deletion = (double)cdv;
              o49[23] = 1.0f;
              o49[24] = delValLut255[cdv];
            } else {
              const float delVal = (float)detail::lookupOverflow(delStore.delOverflow, cBaseCell + (size_t)r);
              deletion = (double)delVal;
              o49[23] = (float)std::min(deletion, 1.0);
              o49[24] = fastDeletionValueF(delVal);
            }
          }
          const float* pr = profF[k];
#if LF_AF2_X86_AVX2
          if (useAvx2) {
            af2_detail::flushMultimerProfNzAvx2(pr, cc, lenD, denominator, o49 + 25);
          } else
#endif
#if LF_AF2_ARM_NEON
          {
            af2_detail::flushMultimerProfNzNeon(pr, cc, lenD, denominator, o49 + 25);
          }
#else
          {
            for (int code = 0; code < 23; ++code) {
              if (pr[code] != 0.0f || code == cc)
                o49[25 + code] = (float)((lenD * pr[code] + (code == cc ? 1 : 0)) / denominator);
            }
          }
#endif
          const double num = lenD * delF[k] + deletion;
          if (num != 0.0) o49[48] = (float)deletionValue(num / denominator);
        }
      }
    }
  };

  auto centreScalarMeta = [&](int c, const Plan& p, const int* memIdx, size_t numMembers,
                              const float* rowWeightPtr, float& outCountOrShare,
                              bool& outClusterOv, bool& outUnitWeights) {
    outClusterOv = delStore.rowOv(delRowOf(p.centers[c]));
    if (!multimer) {
      outUnitWeights = true;
      float count = (float)(1 + 1e-6);
      for (size_t i = 0; i < numMembers; ++i) count = count + 1.0f;
      outCountOrShare = count;
      if (!outClusterOv && delStore.hasOverflow) {
        for (size_t i = 0; i < numMembers; ++i) {
          if (delStore.rowOv(delRowOf(p.pool[memIdx[i]]))) { outClusterOv = true; break; }
        }
      }
    } else {
      float share = 0.0f;
      bool unitW = (numMembers <= 4095);
      for (size_t i = 0; i < numMembers; ++i) {
        const float w = rowWeightPtr[memIdx[i]];
        if (w != 1.0f) unitW = false;
        share = share + w;
      }
      outCountOrShare = share;
      outUnitWeights = unitW;
      if (unitW && !outClusterOv && delStore.hasOverflow) {
        for (size_t i = 0; i < numMembers; ++i) {
          if (delStore.rowOv(delRowOf(p.pool[memIdx[i]]))) { outClusterOv = true; break; }
        }
      }
    }
  };

  struct ExtraTie { int e; int c; };
  struct alignas(64) ExtraTieBucket { std::vector<ExtraTie> v; };
  struct WinBlock { int blk; uint64_t m[8]; };
  struct alignas(64) AssignWorkerBuf {
    af2_detail::AlignedU64Buf planeBuf;
    std::vector<uint8_t> rowPack;
    std::vector<WinBlock> winFlat;
  };
  const size_t maxPoolThreads = std::max<size_t>(1, detail::maxParallelThreads());
  std::vector<AssignWorkerBuf> workerAssignBufs(maxPoolThreads);
  af2_detail::AlignedU64Buf maskTable;
  std::vector<int> assignments;
  std::vector<int> bestScores;
  std::vector<float> rowWeight;
  std::vector<size_t> centreOffsets;
  std::vector<int> centreMembers;
  std::vector<size_t> cursor;

  // Process each pass sequentially using all workers in parallel via detail::parallelFor:
  // keeps a single L3-resident bitplane maskTable active at a time with zero nested threads.
  for (size_t k = 0; k < nPasses; ++k) {
    Plan& p = plans[k];
    OutPass& out = F.passes[k];
    const int centres = (int)p.centers.size();
    const int members = (int)p.pool.size();

    if (members == 0) {
      auto buildEmpty = [&](size_t lo, size_t hi, size_t) {
        for (size_t c = lo; c < hi; ++c) buildCentreRange((int)c, 0, length, p, out, nullptr, 0, nullptr, 0.0f, false, true);
      };
      if ((size_t)centres * (size_t)length >= 131072) detail::parallelFor((size_t)centres, 16, buildEmpty);
      else buildEmpty(0, (size_t)centres, 0);
      std::vector<int>().swap(p.centers);
      std::vector<int>().swap(p.pool);
      std::vector<uint8_t>().swap(p.centerCodes);
      continue;
    }

    // nearestCentres: the centre agreeing with the row at the most residues (a masked centre residue agrees with none)
    // Bit-sliced Harley-Seal CSA + MSB-first bitplane argmax:
    //   512 centres/block on x86-64 AVX-512 (single block for standard AF2!),
    //   256 centres/block on x86-64 AVX2,
    //   128 centres/block on ARM64 NEON,
    //   64 centres/block on scalar fallback.
    const bool useAvx512Path = useAvx512 && centres > 256;
    const bool useAvx2Path = !useAvx512Path && useAvx2 && centres > 64;
#if LF_AF2_ARM_NEON
    const bool useNeonPath = !useAvx512Path && !useAvx2Path && centres > 64;
#else
    const bool useNeonPath = false;
#endif
    const int blkCentres = useAvx512Path ? 512 : (useAvx2Path ? 256 : (useNeonPath ? 128 : 64));
    const int wordsPerMask = blkCentres >> 6;
    const int nBlocks = (centres + blkCentres - 1) / blkCentres;
    const size_t blockStrideU64 = (size_t)length * 22 * (size_t)wordsPerMask;
    const size_t needMaskWords = (size_t)nBlocks * blockStrideU64;
    if (maskTable.count < needMaskWords) maskTable.allocate(needMaskWords);

    // L1-tiled branchless bitplane maskTable transpose from p.centerCodes (column-partitioned across workers).
    auto buildMaskCols = [&](size_t rLo, size_t rHi, size_t) {
      const uint8_t* const ccBase = p.centerCodes.data();
      uint64_t tile[16][32];
      for (int blk = 0; blk < nBlocks; ++blk) {
        const int cBeg = blk * blkCentres;
        const int cEnd = std::min(centres, cBeg + blkCentres);
        uint64_t* const blkPtr = maskTable.data() + (size_t)blk * blockStrideU64;
        for (size_t r0 = rLo; r0 < rHi; r0 += 16) {
          const size_t r1 = std::min(rHi, r0 + 16);
          const size_t rw = r1 - r0;
          std::memset(blkPtr + r0 * 22 * (size_t)wordsPerMask, 0, rw * 22 * (size_t)wordsPerMask * sizeof(uint64_t));
          for (int w = 0; w < wordsPerMask; ++w) {
            const int wcBeg = cBeg + w * 64;
            if (wcBeg >= cEnd) break;
            const int wcEnd = std::min(cEnd, wcBeg + 64);
            std::memset(tile, 0, rw * 32 * sizeof(uint64_t));
            for (int c = wcBeg; c < wcEnd; ++c) {
              const uint8_t* const cp = ccBase + (size_t)c * (size_t)length + r0;
              const uint64_t bit = 1ULL << (c - wcBeg);
              size_t k = 0;
              for (; k + 4 <= rw; k += 4) {
                tile[k + 0][cp[k + 0] & 31u] |= bit;
                tile[k + 1][cp[k + 1] & 31u] |= bit;
                tile[k + 2][cp[k + 2] & 31u] |= bit;
                tile[k + 3][cp[k + 3] & 31u] |= bit;
              }
              for (; k < rw; ++k) tile[k][cp[k] & 31u] |= bit;
            }
            for (size_t k = 0; k < rw; ++k) {
              uint64_t* const dstCol = blkPtr + ((r0 + k) * 22) * (size_t)wordsPerMask + (size_t)w;
              for (size_t aa = 0; aa <= 20; ++aa) dstCol[aa * (size_t)wordsPerMask] = tile[k][aa];
            }
          }
        }
      }
    };
    if ((size_t)centres * (size_t)length >= 131072) detail::parallelFor((size_t)length, 32, buildMaskCols);
    else buildMaskCols(0, (size_t)length, 0);

    // (nearestCentres' `ties`: with multimer clustering, every centre at the best score, a bit each)
    constexpr int RBLK = 64;
    constexpr int cStrip = 64;
    const size_t nRowBlks = ((size_t)members + RBLK - 1) / RBLK;
    const size_t targetChunks = std::min<size_t>(nRowBlks, std::max<size_t>(maxPoolThreads * 4, 16));
    const size_t blksPerChunk = (nRowBlks + std::max<size_t>(1, targetChunks) - 1) / std::max<size_t>(1, targetChunks);
    const size_t nChunks = (nRowBlks + blksPerChunk - 1) / blksPerChunk;
    const size_t totalExtraCap = multimer ? std::max<size_t>(4096u, (size_t)members * 4u) : 0;
    const size_t chunkExtraCap = multimer ? (totalExtraCap / std::max<size_t>(1, nChunks) + 1u) : 0;

    assignments.resize((size_t)members);
    if (multimer) {
      bestScores.assign((size_t)members, -1);
      rowWeight.assign((size_t)members, 1.0f);
    }
    std::vector<ExtraTieBucket> chunkExtraTies(multimer ? nChunks : 0);
    std::atomic<bool> tieOverflow{false};
    std::atomic<size_t> nextCh{0};

    auto evalBlockStrips = [&](const uint8_t* rowSrc, size_t rowStride, int e0, int rn, bool packed,
                               const uint64_t* blkMask, uint64_t* planeData, size_t rowPlaneStride) {
      for (int cs = 0; cs < length; cs += cStrip) {
        const int clen = std::min(cStrip, length - cs);
        const uint64_t* const stripMask = blkMask + (size_t)cs * 22 * (size_t)wordsPerMask;
#if LF_AF2_X86_AVX512
        if (useAvx512Path) {
          if (packed) {
            for (int i = 0; i < rn; ++i)
              af2_detail::evalStrip512(rowSrc + (size_t)i * rowStride + cs, clen, stripMask, nPlanes, planeData + (size_t)i * rowPlaneStride);
          } else {
            for (int i = 0; i < rn; ++i)
              af2_detail::evalStrip512(rowSrc + (size_t)p.pool[e0 + i] * rowStride + cs, clen, stripMask, nPlanes, planeData + (size_t)i * rowPlaneStride);
          }
          continue;
        }
#endif
#if LF_AF2_X86_AVX2
        if (useAvx2Path) {
          if (packed) {
            for (int i = 0; i < rn; ++i)
              af2_detail::evalStrip256(rowSrc + (size_t)i * rowStride + cs, clen, stripMask, nPlanes, planeData + (size_t)i * rowPlaneStride);
          } else {
            for (int i = 0; i < rn; ++i)
              af2_detail::evalStrip256(rowSrc + (size_t)p.pool[e0 + i] * rowStride + cs, clen, stripMask, nPlanes, planeData + (size_t)i * rowPlaneStride);
          }
          continue;
        }
#endif
#if LF_AF2_ARM_NEON
        if (useNeonPath) {
          if (packed) {
            for (int i = 0; i < rn; ++i)
              af2_detail::evalStrip128Neon(rowSrc + (size_t)i * rowStride + cs, clen, stripMask, nPlanes, planeData + (size_t)i * rowPlaneStride);
          } else {
            for (int i = 0; i < rn; ++i)
              af2_detail::evalStrip128Neon(rowSrc + (size_t)p.pool[e0 + i] * rowStride + cs, clen, stripMask, nPlanes, planeData + (size_t)i * rowPlaneStride);
          }
          continue;
        }
#endif
        if (packed) {
          for (int i = 0; i < rn; ++i)
            af2_detail::evalStrip16_64(rowSrc + (size_t)i * rowStride + cs, clen, stripMask, nPlanes, planeData + (size_t)i * rowPlaneStride);
        } else {
          for (int i = 0; i < rn; ++i)
            af2_detail::evalStrip16_64(rowSrc + (size_t)p.pool[e0 + i] * rowStride + cs, clen, stripMask, nPlanes, planeData + (size_t)i * rowPlaneStride);
        }
      }
    };

    auto argmaxRow = [&](const uint64_t* rowPlanes, const uint64_t validU64[8], int& sc, uint64_t um[8]) noexcept -> int {
#if LF_AF2_X86_AVX512
      if (useAvx512Path) return af2_detail::argmaxBitplanes512(rowPlanes, nPlanes, validU64, sc, um);
#endif
#if LF_AF2_X86_AVX2
      if (useAvx2Path) return af2_detail::argmaxBitplanes256(rowPlanes, nPlanes, validU64, sc, um);
#endif
#if LF_AF2_ARM_NEON
      if (useNeonPath) return af2_detail::argmaxBitplanes128Neon(rowPlanes, nPlanes, validU64, sc, um);
#endif
      return af2_detail::argmaxBitplanes64(rowPlanes, nPlanes, validU64[0], sc, um[0]);
    };

    auto runAssignWorker = [&](size_t, size_t, size_t tid) {
      AssignWorkerBuf& wb = workerAssignBufs[tid < maxPoolThreads ? tid : 0];
      const size_t rowPlaneStride = (size_t)nPlanes * (size_t)wordsPerMask;
      const size_t needPlanes = (size_t)RBLK * rowPlaneStride;
      if (wb.planeBuf.count < needPlanes) wb.planeBuf.allocate(needPlanes);
      // Gather each shuffled RBLK once into a core-local L1/L2 tile whenever multiple strips or centre blocks scan it.
      const bool packRows = (nBlocks > 1 || length > cStrip) && (size_t)RBLK * (size_t)length <= (size_t)256 * 1024;
      if (packRows && wb.rowPack.size() < (size_t)RBLK * (size_t)length)
        wb.rowPack.resize((size_t)RBLK * (size_t)length);
      if (multimer && nBlocks > 1 && wb.winFlat.size() < (size_t)RBLK * (size_t)nBlocks)
        wb.winFlat.resize((size_t)RBLK * (size_t)nBlocks);

      for (;;) {
        const size_t ch = nextCh.fetch_add(1, std::memory_order_relaxed);
        if (ch >= nChunks) break;
        const size_t rbBeg = ch * blksPerChunk;
        const size_t rbEnd = std::min(nRowBlks, rbBeg + blksPerChunk);
        auto* extraOut = multimer ? &chunkExtraTies[ch].v : nullptr;

        for (size_t rb = rbBeg; rb < rbEnd; ++rb) {
          const int e0 = (int)(rb * RBLK);
          const int e1 = std::min(members, e0 + RBLK);
          const int rn = e1 - e0;
          if (packRows) {
            for (int i = 0; i < rn; ++i)
              std::memcpy(wb.rowPack.data() + (size_t)i * (size_t)length,
                          encBase + (size_t)p.pool[e0 + i] * (size_t)length, (size_t)length);
          }

          if (nBlocks == 1) {
            uint64_t validU64[8] = {0};
            for (int w = 0; w < wordsPerMask; ++w)
              validU64[w] = af2_detail::lowBitsMask64(centres - w * 64);
            std::memset(wb.planeBuf.data(), 0, (size_t)rn * rowPlaneStride * sizeof(uint64_t));
            evalBlockStrips(packRows ? wb.rowPack.data() : encBase, (size_t)length, e0, rn, packRows,
                            maskTable.data(), wb.planeBuf.data(), rowPlaneStride);
            for (int i = 0; i < rn; ++i) {
              const int e = e0 + i;
              int sc = 0;
              uint64_t um[8] = {0};
              const int lc = argmaxRow(wb.planeBuf.data() + (size_t)i * rowPlaneStride, validU64, sc, um);
              assignments[(size_t)e] = lc;
              if (!multimer) continue;
              int cnt = 0;
              for (int w = 0; w < wordsPerMask; ++w) cnt += af2_detail::popcnt64(um[w]);
              bestScores[(size_t)e] = sc;
              rowWeight[(size_t)e] = (float)(1.0 / cnt);
              if (cnt > 1 && !tieOverflow.load(std::memory_order_relaxed)) {
                const size_t need = (size_t)(cnt - 1);
                if (need > chunkExtraCap || extraOut->size() > chunkExtraCap - need) {
                  std::vector<ExtraTie>().swap(*extraOut);
                  tieOverflow.store(true, std::memory_order_relaxed);
                } else {
                  bool skippedFirst = false;
                  for (int w = 0; w < wordsPerMask; ++w) {
                    uint64_t bits = um[w];
                    while (bits) {
                      const int bitIdx = af2_detail::ctz64(bits);
                      bits &= bits - 1ULL;
                      if (!skippedFirst) { skippedFirst = true; continue; }
                      extraOut->push_back({e, w * 64 + bitIdx});
                    }
                  }
                }
              }
            }
            continue;
          }

          int bestC[RBLK], bestS[RBLK], winCnt[RBLK];
          for (int i = 0; i < rn; ++i) {
            bestC[i] = 0;
            bestS[i] = -1;
            winCnt[i] = 0;
          }

          for (int blk = 0; blk < nBlocks; ++blk) {
            const int cBeg = blk * blkCentres;
            const int blkSize = std::min(blkCentres, centres - cBeg);
            uint64_t validU64[8] = {0};
            for (int w = 0; w < wordsPerMask; ++w)
              validU64[w] = af2_detail::lowBitsMask64(blkSize - w * 64);

            std::memset(wb.planeBuf.data(), 0, (size_t)rn * rowPlaneStride * sizeof(uint64_t));
            const uint64_t* const blkMask = maskTable.data() + (size_t)blk * blockStrideU64;
            evalBlockStrips(packRows ? wb.rowPack.data() : encBase, (size_t)length, e0, rn, packRows,
                            blkMask, wb.planeBuf.data(), rowPlaneStride);

            for (int i = 0; i < rn; ++i) {
              int sc = 0;
              uint64_t um[8] = {0};
              const int lc = argmaxRow(wb.planeBuf.data() + (size_t)i * rowPlaneStride, validU64, sc, um);
              if (sc > bestS[i]) {
                bestS[i] = sc;
                bestC[i] = cBeg + lc;
                if (multimer) {
                  winCnt[i] = 1;
                  WinBlock& dstW = wb.winFlat[(size_t)i * (size_t)nBlocks];
                  dstW.blk = blk;
                  for (int w = 0; w < wordsPerMask; ++w) dstW.m[w] = um[w];
                }
              } else if (multimer && sc == bestS[i]) {
                WinBlock& dstW = wb.winFlat[(size_t)i * (size_t)nBlocks + (size_t)(winCnt[i]++)];
                dstW.blk = blk;
                for (int w = 0; w < wordsPerMask; ++w) dstW.m[w] = um[w];
              }
            }
          }

          for (int i = 0; i < rn; ++i) {
            const int e = e0 + i;
            assignments[(size_t)e] = bestC[i];
            if (!multimer) continue;
            const WinBlock* const wbs = wb.winFlat.data() + (size_t)i * (size_t)nBlocks;
            const int nw = winCnt[i];
            int cnt = 0;
            for (int wi = 0; wi < nw; ++wi)
              for (int w = 0; w < wordsPerMask; ++w) cnt += af2_detail::popcnt64(wbs[wi].m[w]);
            bestScores[(size_t)e] = bestS[i];
            rowWeight[(size_t)e] = (float)(1.0 / cnt);
            if (cnt > 1 && !tieOverflow.load(std::memory_order_relaxed)) {
              const size_t need = (size_t)(cnt - 1);
              if (need > chunkExtraCap || extraOut->size() > chunkExtraCap - need) {
                std::vector<ExtraTie>().swap(*extraOut);
                tieOverflow.store(true, std::memory_order_relaxed);
              } else {
                bool skippedFirst = false;
                for (int wi = 0; wi < nw; ++wi) {
                  const int wbBase = wbs[wi].blk * blkCentres;
                  for (int w = 0; w < wordsPerMask; ++w) {
                    uint64_t bits = wbs[wi].m[w];
                    while (bits) {
                      const int bitIdx = af2_detail::ctz64(bits);
                      bits &= bits - 1ULL;
                      if (!skippedFirst) { skippedFirst = true; continue; }
                      extraOut->push_back({e, wbBase + w * 64 + bitIdx});
                    }
                  }
                }
              }
            }
          }
        }
      }
    };
    const size_t nAssignWorkers = std::min<size_t>(nChunks, maxPoolThreads);
    if ((size_t)members * (size_t)centres * (size_t)length >= (size_t)256 * 1024 && nAssignWorkers >= 2)
      detail::parallelFor(nAssignWorkers, 1, runAssignWorker);
    else
      runAssignWorker(0, 1, 0);

    const bool denseTies = multimer && tieOverflow.load(std::memory_order_relaxed);
    if (denseTies) {
      std::vector<ExtraTieBucket>().swap(chunkExtraTies);
      // Bounded-memory fallback for dense ties: extract exact per-block tie bitmasks via bit-sliced CSA
      // and build each centre in exact ascending member order via the L1-tiled builder.
      for (int blk = 0; blk < nBlocks; ++blk) {
        const int cBeg = blk * blkCentres;
        const int blkSize = std::min(blkCentres, centres - cBeg);
        uint64_t validU64[8] = {0};
        for (int w = 0; w < wordsPerMask; ++w)
          validU64[w] = af2_detail::lowBitsMask64(blkSize - w * 64);

        std::vector<uint64_t> blkTieMasks((size_t)members * (size_t)wordsPerMask, 0ULL);
        std::atomic<size_t> nextTieRb{0};
        auto extractBlockTies = [&](size_t, size_t, size_t tid) {
          AssignWorkerBuf& wb = workerAssignBufs[tid < maxPoolThreads ? tid : 0];
          const size_t rowPlaneStride = (size_t)nPlanes * (size_t)wordsPerMask;
          if (wb.planeBuf.count < (size_t)RBLK * rowPlaneStride) wb.planeBuf.allocate((size_t)RBLK * rowPlaneStride);
          const uint64_t* const blkMask = maskTable.data() + (size_t)blk * blockStrideU64;
          for (;;) {
            const size_t rb = nextTieRb.fetch_add(1, std::memory_order_relaxed);
            if (rb >= nRowBlks) break;
            const int e0 = (int)(rb * RBLK);
            const int e1 = std::min(members, e0 + RBLK);
            const int rn = e1 - e0;
            std::memset(wb.planeBuf.data(), 0, (size_t)rn * rowPlaneStride * sizeof(uint64_t));
            evalBlockStrips(encBase, (size_t)length, e0, rn, false, blkMask, wb.planeBuf.data(), rowPlaneStride);
            for (int i = 0; i < rn; ++i) {
              const int e = e0 + i;
              uint64_t* dst = blkTieMasks.data() + (size_t)e * (size_t)wordsPerMask;
              const uint64_t* rp = wb.planeBuf.data() + (size_t)i * rowPlaneStride;
#if LF_AF2_X86_AVX512
              if (useAvx512Path) { af2_detail::eqBitplanes512(rp, nPlanes, validU64, bestScores[(size_t)e], dst); continue; }
#endif
#if LF_AF2_X86_AVX2
              if (useAvx2Path) { af2_detail::eqBitplanes256(rp, nPlanes, validU64, bestScores[(size_t)e], dst); continue; }
#endif
#if LF_AF2_ARM_NEON
              if (useNeonPath) { af2_detail::eqBitplanes128Neon(rp, nPlanes, validU64, bestScores[(size_t)e], dst); continue; }
#endif
              dst[0] = af2_detail::eqBitplanes64(rp, nPlanes, validU64[0], bestScores[(size_t)e]);
            }
          }
        };
        const size_t nTieWorkers = std::min<size_t>(nRowBlks, maxPoolThreads);
        if ((size_t)members * (size_t)length >= 131072 && nTieWorkers >= 2)
          detail::parallelFor(nTieWorkers, 1, extractBlockTies);
        else
          extractBlockTies(0, 1, 0);

        // Exact partition-refinement equivalence-class deduplication of centre tie columns:
        // centres with identical member bit-columns share identical (share, prof, delSum) bit-for-bit.
        struct EqClass { uint64_t bits[8]; };
        std::vector<EqClass> classes;
        classes.reserve((size_t)blkSize);
        EqClass initEq{};
        for (int w = 0; w < wordsPerMask; ++w) initEq.bits[w] = validU64[w];
        classes.push_back(initEq);
        for (int e = 0; e < members && (int)classes.size() < blkSize; ++e) {
          const uint64_t* rm = blkTieMasks.data() + (size_t)e * (size_t)wordsPerMask;
          const size_t curN = classes.size();
          for (size_t g = 0; g < curN; ++g) {
            uint64_t inW[8] = {0}, outW[8] = {0};
            uint64_t anyIn = 0, anyOut = 0;
            for (int w = 0; w < wordsPerMask; ++w) {
              inW[w] = classes[g].bits[w] & rm[w];
              outW[w] = classes[g].bits[w] & ~rm[w];
              anyIn |= inW[w];
              anyOut |= outW[w];
            }
            if (anyIn && anyOut) {
              EqClass nextEq{};
              for (int w = 0; w < wordsPerMask; ++w) {
                classes[g].bits[w] = inW[w];
                nextEq.bits[w] = outW[w];
              }
              classes.push_back(nextEq);
            }
          }
        }

        const int nClasses = (int)classes.size();
        std::vector<int> classLeader((size_t)nClasses);
        std::vector<std::vector<int>> classCentres((size_t)nClasses);
        for (int g = 0; g < nClasses; ++g) {
          int lead = -1;
          for (int w = 0; w < wordsPerMask; ++w) {
            uint64_t bits = classes[(size_t)g].bits[w];
            while (bits) {
              const int lc = w * 64 + af2_detail::ctz64(bits);
              bits &= bits - 1ULL;
              if (lead < 0) lead = lc;
              classCentres[(size_t)g].push_back(cBeg + lc);
            }
          }
          classLeader[(size_t)g] = lead;
        }

#if LF_AF2_X86_AVX2
        const bool useDenseAvx2 = useAvx2 && nClasses > 4;
#else
        const bool useDenseAvx2 = false;
#endif
#if LF_AF2_ARM_NEON
        const bool useDenseNeon = !useDenseAvx2 && nClasses > 4;
#else
        const bool useDenseNeon = false;
#endif
        const bool useDense8 = useDenseAvx2 || useDenseNeon;
        const int batchW = useDense8 ? 8 : 4;
        const int nBatches = (nClasses + batchW - 1) / batchW;
        std::vector<uint8_t> batchMasks((size_t)nBatches * (size_t)members, 0);
        std::vector<float> classShare((size_t)nClasses, 0.0f);
        auto prepBatches = [&](size_t bLo, size_t bHi, size_t) {
          for (size_t bg = bLo; bg < bHi; ++bg) {
            const int g0 = (int)bg * batchW;
            const int bs = std::min(batchW, nClasses - g0);
            int lw[8] = {0};
            uint64_t lbit[8] = {0};
            float sh[8] = {0.0f};
            for (int j = 0; j < bs; ++j) {
              const int lc = classLeader[(size_t)(g0 + j)];
              lw[j] = lc >> 6;
              lbit[j] = 1ULL << (lc & 63);
            }
            uint8_t* dstM = batchMasks.data() + bg * (size_t)members;
            for (int e = 0; e < members; ++e) {
              const uint64_t* rm = blkTieMasks.data() + (size_t)e * (size_t)wordsPerMask;
              uint8_t m = 0;
              for (int j = 0; j < bs; ++j) {
                if (rm[lw[j]] & lbit[j]) m |= (uint8_t)(1u << j);
              }
              dstM[e] = m;
              if (m) {
                const float wt = rowWeight[(size_t)e];
                for (int j = 0; j < bs; ++j) {
                  if (m & (1u << j)) sh[j] = sh[j] + wt;
                }
              }
            }
            for (int j = 0; j < bs; ++j) classShare[(size_t)(g0 + j)] = sh[j];
          }
        };
        if ((size_t)nBatches * (size_t)members >= 131072 && nBatches >= 2)
          detail::parallelFor((size_t)nBatches, 1, prepBatches);
        else
          prepBatches(0, (size_t)nBatches, 0);
        std::vector<uint64_t>().swap(blkTieMasks);

        static constexpr int DSTRIP_AVX = 32;  // static: GCC 11 and 12 crash on an alignas array that a lambda sizes from a plain local
        static constexpr int DSTRIP_SCA = 64;
        const int dStrip = useDense8 ? DSTRIP_AVX : DSTRIP_SCA;
        const int nStrips = (length + dStrip - 1) / dStrip;
        const int* const delRowMapPtr = delUsesKeep ? keep.data() : nullptr;
        const uint8_t* const delBasePtr = delStore.del8.data();
        const uint8_t* const rowHasOvPtr = delStore.rowHasOv.empty() ? nullptr : delStore.rowHasOv.data();
        const double lenD = (double)length;

        auto flushDenseBatch = [&](int g0, int bs, int r0, int w, const float* profB, const float* delB, int laneW) {
          float prLocal[24];
          prLocal[23] = 0.0f;
          for (int j = 0; j < bs; ++j) {
            const int g = g0 + j;
            const double denominator = lenD * classShare[(size_t)g] + 1.0;
            for (int c : classCentres[(size_t)g]) {
              const uint8_t* const cCodes = p.centerCodes.data() + (size_t)c * (size_t)length;
              const int cRow = p.centers[(size_t)c];
              const int cDelRow = delRowOf(cRow);
              const uint8_t* const cDel8 = delStore.rowPtr(cDelRow);
              const bool cRowOv = delStore.rowOv(cDelRow);
              const size_t cBaseCell = (size_t)cDelRow * (size_t)length;
              float* const dstBase = msaFeatPtr(out) + (size_t)c * (size_t)length * 49;
              for (int k = 0; k < w; ++k) {
                const int r = r0 + k;
                float* o49 = dstBase + (size_t)r * 49;
                const uint8_t cc = cCodes[r];
                o49[cc] = 1.0f;
                double deletion = 0.0;
                const uint8_t cdv = cDel8[r];
                if (cdv != 0) {
                  if (cdv < 255 || !cRowOv) {
                    deletion = (double)cdv;
                    o49[23] = 1.0f;
                    o49[24] = delValLut255[cdv];
                  } else {
                    const float delVal = (float)detail::lookupOverflow(delStore.delOverflow, cBaseCell + (size_t)r);
                    deletion = (double)delVal;
                    o49[23] = (float)std::min(deletion, 1.0);
                    o49[24] = fastDeletionValueF(delVal);
                  }
                }
                const float* pCol = profB + (size_t)k * 24 * (size_t)laneW + j;
                for (int code = 0; code < 23; ++code) prLocal[code] = pCol[code * laneW];
#if LF_AF2_X86_AVX2
                if (useAvx2) {
                  af2_detail::writeMultimerProfAvx2(prLocal, cc, lenD, denominator, o49 + 25);
                } else
#endif
#if LF_AF2_ARM_NEON
                {
                  af2_detail::writeMultimerProfNeon(prLocal, cc, lenD, denominator, o49 + 25);
                }
#else
                {
                  for (int code = 0; code < 23; ++code) {
                    if (prLocal[code] != 0.0f || code == cc)
                      o49[25 + code] = (float)((lenD * prLocal[code] + (code == cc ? 1 : 0)) / denominator);
                  }
                }
#endif
                const double num = lenD * delB[(size_t)k * (size_t)laneW + j] + deletion;
                if (num != 0.0) o49[48] = (float)deletionValue(num / denominator);
              }
            }
          }
        };

        const bool packStrip = nBatches >= 4 && (size_t)members * (size_t)dStrip <= (size_t)4 * 1024 * 1024;
        if (packStrip) {
          std::vector<uint8_t> stripEnc((size_t)members * (size_t)dStrip);
          std::vector<uint8_t> stripDel((size_t)members * (size_t)dStrip);
          std::vector<uint8_t> stripOv(delStore.hasOverflow ? (size_t)members : 0, 0);
          for (int s = 0; s < nStrips; ++s) {
            const int r0 = s * dStrip;
            const int w = std::min(dStrip, length - r0);
            auto packRowsStrip = [&](size_t eLo, size_t eHi, size_t) {
              for (size_t e = eLo; e < eHi; ++e) {
                const int row = p.pool[e];
                std::memcpy(stripEnc.data() + e * (size_t)w, encBase + (size_t)row * (size_t)length + r0, (size_t)w);
                const int dRow = delRowOf(row);
                std::memcpy(stripDel.data() + e * (size_t)w, delBasePtr + (size_t)dRow * (size_t)length + r0, (size_t)w);
                if (delStore.hasOverflow) stripOv[e] = delStore.rowOv(dRow) ? 1 : 0;
              }
            };
            if ((size_t)members * (size_t)w >= 131072) detail::parallelFor((size_t)members, 256, packRowsStrip);
            else packRowsStrip(0, (size_t)members, 0);

            auto runBatches = [&](size_t bLo, size_t bHi, size_t) {
              alignas(32) float profB[DSTRIP_AVX * 24 * 8];
              alignas(32) float delB[DSTRIP_AVX * 8];
              for (size_t bg = bLo; bg < bHi; ++bg) {
                const int g0 = (int)bg * batchW;
                const int bs = std::min(batchW, nClasses - g0);
                std::memset(profB, 0, (size_t)w * 24 * (size_t)batchW * sizeof(float));
                std::memset(delB, 0, (size_t)w * (size_t)batchW * sizeof(float));
#if LF_AF2_X86_AVX2
                if (useDenseAvx2) {
                  af2_detail::accumDenseBatch8Avx2(members, w, true, r0, length,
                                                   batchMasks.data() + bg * (size_t)members, rowWeight.data(),
                                                   stripEnc.data(), stripDel.data(),
                                                   stripOv.empty() ? nullptr : stripOv.data(),
                                                   p.pool.data(), delRowMapPtr, delBasePtr, rowHasOvPtr,
                                                   delStore.hasOverflow, delStore.delOverflow, profB, delB);
                } else
#endif
#if LF_AF2_ARM_NEON
                if (useDenseNeon) {
                  af2_detail::accumDenseBatch8Neon(members, w, true, r0, length,
                                                   batchMasks.data() + bg * (size_t)members, rowWeight.data(),
                                                   stripEnc.data(), stripDel.data(),
                                                   stripOv.empty() ? nullptr : stripOv.data(),
                                                   p.pool.data(), delRowMapPtr, delBasePtr, rowHasOvPtr,
                                                   delStore.hasOverflow, delStore.delOverflow, profB, delB);
                } else
#endif
                {
                  af2_detail::accumDenseBatch4Scalar(members, w, true, r0, length,
                                                     batchMasks.data() + bg * (size_t)members, rowWeight.data(),
                                                     stripEnc.data(), stripDel.data(),
                                                     stripOv.empty() ? nullptr : stripOv.data(),
                                                     p.pool.data(), delRowMapPtr, delBasePtr, rowHasOvPtr,
                                                     delStore.hasOverflow, delStore.delOverflow, profB, delB);
                }
                flushDenseBatch(g0, bs, r0, w, profB, delB, batchW);
              }
            };
            detail::parallelFor((size_t)nBatches, 1, runBatches);
          }
        } else {
          const size_t nTasks = (size_t)nStrips * (size_t)nBatches;
          auto runDirectTasks = [&](size_t tLo, size_t tHi, size_t) {
            alignas(32) float profB[DSTRIP_AVX * 24 * 8];
            alignas(32) float delB[DSTRIP_AVX * 8];
            for (size_t tk = tLo; tk < tHi; ++tk) {
              const size_t bg = tk / (size_t)nStrips;
              const int s = (int)(tk % (size_t)nStrips);
              const int r0 = s * dStrip;
              const int w = std::min(dStrip, length - r0);
              const int g0 = (int)bg * batchW;
              const int bs = std::min(batchW, nClasses - g0);
              std::memset(profB, 0, (size_t)w * 24 * (size_t)batchW * sizeof(float));
              std::memset(delB, 0, (size_t)w * (size_t)batchW * sizeof(float));
#if LF_AF2_X86_AVX2
              if (useDenseAvx2) {
                af2_detail::accumDenseBatch8Avx2(members, w, false, r0, length,
                                                 batchMasks.data() + bg * (size_t)members, rowWeight.data(),
                                                 encBase, nullptr, nullptr,
                                                 p.pool.data(), delRowMapPtr, delBasePtr, rowHasOvPtr,
                                                 delStore.hasOverflow, delStore.delOverflow, profB, delB);
              } else
#endif
#if LF_AF2_ARM_NEON
              if (useDenseNeon) {
                af2_detail::accumDenseBatch8Neon(members, w, false, r0, length,
                                                 batchMasks.data() + bg * (size_t)members, rowWeight.data(),
                                                 encBase, nullptr, nullptr,
                                                 p.pool.data(), delRowMapPtr, delBasePtr, rowHasOvPtr,
                                                 delStore.hasOverflow, delStore.delOverflow, profB, delB);
              } else
#endif
              {
                af2_detail::accumDenseBatch4Scalar(members, w, false, r0, length,
                                                   batchMasks.data() + bg * (size_t)members, rowWeight.data(),
                                                   encBase, nullptr, nullptr,
                                                   p.pool.data(), delRowMapPtr, delBasePtr, rowHasOvPtr,
                                                   delStore.hasOverflow, delStore.delOverflow, profB, delB);
              }
              flushDenseBatch(g0, bs, r0, w, profB, delB, batchW);
            }
          };
          if (nTasks >= 2 && (size_t)members * (size_t)length * (size_t)nBatches >= 131072)
            detail::parallelFor(nTasks, 1, runDirectTasks);
          else
            runDirectTasks(0, nTasks, 0);
        }
      }
    } else {
      // Group assigned members per centre in exact ascending member order so L1-resident per-centre
      // profile/deletion sums preserve the exact float32 rounding order of the sequential scan.
      centreOffsets.assign((size_t)centres + 1, 0);
      for (int e = 0; e < members; ++e) ++centreOffsets[(size_t)assignments[(size_t)e] + 1];
      if (multimer) {
        for (size_t ch = 0; ch < nChunks; ++ch)
          for (const auto& t : chunkExtraTies[ch].v) ++centreOffsets[(size_t)t.c + 1];
      }
      for (int c = 0; c < centres; ++c) centreOffsets[(size_t)c + 1] += centreOffsets[(size_t)c];
      centreMembers.resize(centreOffsets[(size_t)centres]);
      cursor.assign(centreOffsets.begin(), centreOffsets.begin() + centres);
      if (!multimer) {
        for (int e = 0; e < members; ++e) centreMembers[cursor[(size_t)assignments[(size_t)e]]++] = e;
      } else {
        size_t ch = 0, ti = 0;
        for (int e = 0; e < members; ++e) {
          centreMembers[cursor[(size_t)assignments[(size_t)e]]++] = e;
          while (ch < nChunks && ti == chunkExtraTies[ch].v.size()) { ++ch; ti = 0; }
          while (ch < nChunks && chunkExtraTies[ch].v[ti].e == e) {
            centreMembers[cursor[(size_t)chunkExtraTies[ch].v[ti].c]++] = e;
            ++ti;
            while (ch < nChunks && ti == chunkExtraTies[ch].v.size()) { ++ch; ti = 0; }
          }
        }
        std::vector<ExtraTieBucket>().swap(chunkExtraTies);
      }

      // finishRecycle's two formulas: the monomer's (sum + centre) / (1e-6 + 1 + members), a count a position; the
      // multimer's (L * sum + centre) / (L * members + 1), its members' shares fractional over tied centres and every
      // sum float32 with one rounding a step, as the JavaScript keeps them
      // Decompose giant clusters (e.g. query centre with thousands of hits) into independent column ranges
      // and schedule all tasks LPT-first with atomic work-stealing across workers (0-ULP bit-exact).
      struct CentreTask { int c, colBeg, colEnd; float countOrShare; bool clusterOv; bool unitWeights; size_t work; };
      std::vector<CentreTask> tasks;
      tasks.reserve((size_t)centres + 32);
      for (int c = 0; c < centres; ++c) {
        const size_t beg = centreOffsets[(size_t)c], end = centreOffsets[(size_t)c + 1];
        const size_t numM = end - beg;
        float countOrShare = 0.0f;
        bool clusterOv = false;
        bool unitWeights = true;
        if (numM > 0) {
          centreScalarMeta(c, p, centreMembers.data() + beg, numM,
                           multimer ? rowWeight.data() : nullptr, countOrShare, clusterOv, unitWeights);
        }
        const size_t cWork = (numM + 1) * (size_t)length;
        int splits = 1;
        if (numM >= 256 && length >= 128 && cWork >= 262144) {
          splits = std::min(8, std::max(1, length / 128));
        }
        if (splits == 1) {
          tasks.push_back({c, 0, length, countOrShare, clusterOv, unitWeights, cWork});
        } else {
          for (int s = 0; s < splits; ++s) {
            const int r0 = (int)((long long)length * s / splits);
            const int r1 = (int)((long long)length * (s + 1) / splits);
            if (r1 > r0) tasks.push_back({c, r0, r1, countOrShare, clusterOv, unitWeights, (numM + 1) * (size_t)(r1 - r0)});
          }
        }
      }
      std::stable_sort(tasks.begin(), tasks.end(),
                       [](const CentreTask& a, const CentreTask& b) { return a.work > b.work; });
      size_t bigTasks = 0;
      while (bigTasks < tasks.size() && tasks[bigTasks].work >= 16384) ++bigTasks;
      const size_t totalWork = ((size_t)centres + centreMembers.size()) * (size_t)length;
      if (totalWork >= 262144 && tasks.size() >= 2) {
        std::atomic<size_t> nextBig{0}, nextSmall{bigTasks};
        const size_t nWorkers = std::min<size_t>(tasks.size(), maxPoolThreads);
        detail::parallelFor(nWorkers, 1, [&](size_t, size_t, size_t) {
          for (;;) {
            const size_t ti = nextBig.fetch_add(1, std::memory_order_relaxed);
            if (ti >= bigTasks) break;
            const auto& tk = tasks[ti];
            const size_t beg = centreOffsets[(size_t)tk.c], end = centreOffsets[(size_t)tk.c + 1];
            buildCentreRange(tk.c, tk.colBeg, tk.colEnd, p, out, centreMembers.data() + beg, end - beg,
                             multimer ? rowWeight.data() : nullptr, tk.countOrShare, tk.clusterOv, tk.unitWeights);
          }
          for (;;) {
            const size_t ti0 = nextSmall.fetch_add(8, std::memory_order_relaxed);
            if (ti0 >= tasks.size()) break;
            const size_t ti1 = std::min(tasks.size(), ti0 + 8);
            for (size_t ti = ti0; ti < ti1; ++ti) {
              const auto& tk = tasks[ti];
              const size_t beg = centreOffsets[(size_t)tk.c], end = centreOffsets[(size_t)tk.c + 1];
              buildCentreRange(tk.c, tk.colBeg, tk.colEnd, p, out, centreMembers.data() + beg, end - beg,
                               multimer ? rowWeight.data() : nullptr, tk.countOrShare, tk.clusterOv, tk.unitWeights);
            }
          }
        });
      } else {
        for (const auto& tk : tasks) {
          const size_t beg = centreOffsets[(size_t)tk.c], end = centreOffsets[(size_t)tk.c + 1];
          buildCentreRange(tk.c, tk.colBeg, tk.colEnd, p, out, centreMembers.data() + beg, end - beg,
                           multimer ? rowWeight.data() : nullptr, tk.countOrShare, tk.clusterOv, tk.unitWeights);
        }
      }
    }

    // Release pass-local clustering arrays before moving to the next pass.
    std::vector<int>().swap(p.centers);
    std::vector<int>().swap(p.pool);
    std::vector<uint8_t>().swap(p.centerCodes);
  }
  maskTable.reset();
  std::vector<AssignWorkerBuf>().swap(workerAssignBufs);

  // Fill extra MSA arrays across all passes in one parallel sweep (zero-skip on del8 + SIMD uint8->int/float).
  size_t totalExtraRows = 0;
  std::vector<size_t> extraPassOff(nPasses + 1, 0);
  for (size_t k = 0; k < nPasses; ++k) {
    totalExtraRows += plans[k].extras.size();
    extraPassOff[k + 1] = totalExtraRows;
  }
  if (totalExtraRows > 0) {
    auto fillExtras = [&](size_t lo, size_t hi, size_t) {
      size_t pk = 0;
      while (pk + 1 < nPasses && extraPassOff[pk + 1] <= lo) ++pk;
      for (size_t gi = lo; gi < hi; ++gi) {
        while (gi >= extraPassOff[pk + 1]) ++pk;
        const size_t e = gi - extraPassOff[pk];
        OutPass& out = F.passes[pk];
        const int row = plans[pk].extras[e];
        const uint8_t* const er = encBase + (size_t)row * (size_t)length;
        const int dRow = delRowOf(row);
        const uint8_t* const d8 = delStore.rowPtr(dRow);
        const bool rowOv = delStore.rowOv(dRow);
        const size_t baseCell = (size_t)dRow * (size_t)length;
        const size_t dstOff = e * (size_t)length;
        if constexpr (RawOut) {
#if LF_AF2_X86_AVX2
          if (useAvx2) {
            af2_detail::fillExtraRowIntAvx2(er, d8, length, rowOv, baseCell, delStore.delOverflow,
                                            delValLut255.data(),
                                            out.extraMsa.asInt() + dstOff,
                                            out.extraHasDeletion.asFloat() + dstOff,
                                            out.extraDeletionValue.asFloat() + dstOff);
          } else
#endif
#if LF_AF2_ARM_NEON
          {
            af2_detail::fillExtraRowIntNeon(er, d8, length, rowOv, baseCell, delStore.delOverflow,
                                            delValLut255.data(),
                                            out.extraMsa.asInt() + dstOff,
                                            out.extraHasDeletion.asFloat() + dstOff,
                                            out.extraDeletionValue.asFloat() + dstOff);
          }
#else
          {
            af2_detail::fillExtraRowIntScalar(er, d8, length, rowOv, baseCell, delStore.delOverflow,
                                              delValLut255.data(),
                                              out.extraMsa.asInt() + dstOff,
                                              out.extraHasDeletion.asFloat() + dstOff,
                                              out.extraDeletionValue.asFloat() + dstOff);
          }
#endif
        } else {
#if LF_AF2_X86_AVX2
          if (useAvx2) {
            af2_detail::fillExtraRowAvx2(er, d8, length, rowOv, baseCell, delStore.delOverflow,
                                         delValLut255.data(),
                                         out.extraMsa.data() + dstOff,
                                         out.extraHasDeletion.data() + dstOff,
                                         out.extraDeletionValue.data() + dstOff);
          } else
#endif
#if LF_AF2_ARM_NEON
          {
            af2_detail::fillExtraRowNeon(er, d8, length, rowOv, baseCell, delStore.delOverflow,
                                         delValLut255.data(),
                                         out.extraMsa.data() + dstOff,
                                         out.extraHasDeletion.data() + dstOff,
                                         out.extraDeletionValue.data() + dstOff);
          }
#else
          {
            af2_detail::fillExtraRowScalar(er, d8, length, rowOv, baseCell, delStore.delOverflow,
                                           delValLut255.data(),
                                           out.extraMsa.data() + dstOff,
                                           out.extraHasDeletion.data() + dstOff,
                                           out.extraDeletionValue.data() + dstOff);
          }
#endif
        }
      }
    };
    if (totalExtraRows * (size_t)length >= 262144)
      detail::parallelFor(totalExtraRows, 64, fillExtras);
    else
      fillExtras(0, totalExtraRows, 0);
  }
  return F;
}

inline Af2Features makeA3mFeatures(const std::string& a3mText, const Af2Options& o) {
  return makeA3mFeaturesImpl<false>(a3mText, o);
}

inline Af2RawFeatures makeA3mFeaturesRaw(const std::string& a3mText, const Af2Options& o) {
  return makeA3mFeaturesImpl<true>(a3mText, o);
}

struct Af2Export { Entries entries; std::vector<std::string> said; std::string searchA3m;
                   std::vector<std::string> chainIds; };   // (chain_ids.txt: af3_export.h's)

// Structural inputs carry observed topology, including the peptide bonds AF2
// already implies. Only those redundant edges may be omitted; absent backbone
// atoms do not declare a break. Model numbering still preserves crop gaps.
// A metalc bond is no peptide bond and no link: colabfold-jax leaves it out of covalent_bond_pairs, so a job carrying one
// folds as the job without it (af2_topology_test.py test_unsupported_topology_is_refused; Expanded::coordinationBonds).
// Ligands, the metals among them, are refused before this.
inline void checkAf2Bonds(const Expanded& request, const Json& job) {
  const auto* pairs = job.get("bondedAtomPairs");
  if (!Json::absent(pairs) && !pairs->isArray())
    throw std::runtime_error("bondedAtomPairs must be a list");
  const size_t pairCount = Json::absent(pairs) ? 0 : pairs->a.size();
  const auto* topology = job.get("_bondsAreTopology");
  if (topology && topology->kind != Json::Bool)
    throw std::runtime_error("_bondsAreTopology must be boolean");
  if (!topology || !topology->b) {
    if (!request.bonds.empty()) throw std::runtime_error("AlphaFold 2 takes no declared bond; this job has one");
    return;
  }
  const auto* types = job.get("bondedAtomTypes");
  if (!Json::absent(types) && (!types->isArray() || types->a.size() != pairCount))
    throw std::runtime_error("bondedAtomTypes must match bondedAtomPairs");
  if (const auto* orders = job.get("bondedAtomOrders"); !Json::absent(orders)) {
    if (!orders->isArray() || orders->a.size() != pairCount)
      throw std::runtime_error("bondedAtomOrders must match bondedAtomPairs");
    for (size_t i = 0; i < orders->a.size(); ++i) {
      if (!Json::absent(types)) {
        if (!types->a[i].isString()) throw std::runtime_error("bondedAtomTypes: a value that is not a string");
        if (types->a[i].s == "metalc") continue;
      }
      if (!orders->a[i].isString()) throw std::runtime_error("bondedAtomOrders: a value that is not a string");
      std::string folded = orders->a[i].s;
      for (auto& c : folded) c = (char)std::tolower((unsigned char)c);
      if (folded != "sing")
        throw std::runtime_error("AlphaFold 2 requires single peptide bonds in structural topology");
    }
  }
  const auto model = residueNumbers(job, "modelResidueNumbering");
  for (const auto& bond : request.bonds) {
    auto from = bond.from, to = bond.to;
    if (from.residue > to.residue) std::swap(from, to);
    if (from.asym != to.asym || to.residue != from.residue + 1
        || !from.hasAtom || !to.hasAtom || upper(from.atom) != "C" || upper(to.atom) != "N")
      throw std::runtime_error("AlphaFold 2 supports only adjacent peptide bonds in structural topology");
    auto numbers = model.find(from.asym + 1);
    if (numbers != model.end() && numbers->second.at(to.residue - 1) != numbers->second.at(from.residue - 1) + 1)
      throw std::runtime_error("AlphaFold 2 structural bond crosses a model residue numbering gap");
  }
}

constexpr size_t AF2_MAX_TEMPLATES = 4;

// ColabFold reserves all four template rows even for one template. --max-msa is the
// number of cluster centres requested by the caller and takes precedence.
inline int af2MsaLimit(const Args& args, bool templated) {
  const std::string raw = args.option("max-msa", templated && args.has("defaults") ? "508" : "512");
  const double asked = jsNumberOf(raw);
  if (!std::isfinite(asked) || asked < 1 || asked > INT32_MAX || asked != std::floor(asked))
    throw std::runtime_error("AlphaFold 2 --max-msa=" + raw + ": want a whole number >= 1");
  return (int)asked;
}

inline int af2ExtraLimit(const Args& args) {
  const std::string raw = args.option("max-extra", "1024");
  const double v = jsFlagNumberOf(raw);
  if (!std::isfinite(v) || v < 0 || v > INT32_MAX || v != std::floor(v))
    throw std::runtime_error("AlphaFold 2 --max-extra=" + raw + ": want a whole number >= 0");
  return (int)v;
}

inline std::vector<std::string> af2TemplateSpecs(const Args& args) {
  std::string text;
  // af2-featurise also calls this exporter directly, without the standalone CLI's duplicate-flag check.
  const std::string prefix = "--template=";
  bool seen = false;
  for (const auto& flag : args.list) {
    if (flag == "--template") throw std::runtime_error("--template takes a value");
    if (flag.compare(0, prefix.size(), prefix) == 0) {
      if (seen) throw std::runtime_error("--template is given twice; use one comma-separated list");
      seen = true;
      text = flag.substr(prefix.size());
    }
  }
  auto specs = splitNonEmpty(text, ',');
  if (specs.size() > AF2_MAX_TEMPLATES) throw std::runtime_error("AlphaFold 2 takes at most four template slots");
  return specs;
}

LF_PART_FN(4) Af2Export exportAf2(const Args& args)
#if LF_PART_HAS(4)
{
  Af2Export out;
  // af2-featurise also runs without the standalone CLI's flag checks.
  const bool dropout = args.has("use-dropout");
  long long seed = -1;
  for (const auto& flag : args.list) {
    if (flag.rfind("--use-dropout=", 0) == 0) throw std::runtime_error("--use-dropout takes no value");
    if (!dropout) continue;
    if (flag == "--seed" || (flag.rfind("--seed=", 0) == 0 && !parseAf2DropoutSeed(flag.c_str() + 7, seed)))
      throw std::runtime_error("--use-dropout takes one --seed=N between 0 and 4294967295");
  }
  // --weights= names af3-any-model's checkpoint or a float32 export (weights_dir.h; --bundle= its old name)
  std::string bundleDir, weightsDir = args.option("weights");
  if (weightsDir.empty()) throw std::runtime_error("--weights=<dir> is required");
  if (!isFloat32Export(weightsDir)) std::swap(bundleDir, weightsDir);
  bool isMultimer;
  if (!bundleDir.empty()) {
    // af3-any-model's alphafold2/<model>.int8.bin.zst (or other .bin.zst): DeepMind's checkpoint, named by its model
    const std::string name = checkpointName(bundleDir);
    if (name.compare(0, 6, "model_")) throw std::runtime_error(bundleDir + ": " + name + " is not an AlphaFold 2 checkpoint");
    isMultimer = name.find("multimer") != std::string::npos;
  } else {
    isMultimer = readFile(weightsDir + "/model.idx").find("m meta/multimer 1") != std::string::npos;
  }
  if (dropout && isMultimer) throw std::runtime_error("--use-dropout is supported only for AF2 monomers");
  std::string sequence = upper(trimWs(args.option("sequence")));
  // the templates the job carries inline, each with its mapping, lifted out before the reader sees the job
  std::vector<std::vector<JobTemplate>> jobTemplates;
  std::optional<Json> jobDoc;
  double jobSeed = 0;
  std::vector<char> polymerCyclic;     // the job's cyclic chains (cyclic.h)
  if (!args.option("job").empty()) {
    if (!sequence.empty()) throw std::runtime_error("--job and --sequence both name the input");
    const std::string jobPath = args.option("job");
    {
      detail::MappedReadFile mapped;
      if (mapped.open(jobPath)) {
        try { jobDoc = parseJobJson(mapped.view()); }
        catch (const std::exception& e) { throw Refusal(std::string("that is not JSON: ") + e.what()); }
      } else {
        const std::string text = readFile(jobPath);
        try { jobDoc = parseJobJson(text); }
        catch (const std::exception& e) { throw Refusal(std::string("that is not JSON: ") + e.what()); }
      }
    }
    // The shared job reader keeps up to the requested count. Read one extra so an oversized job is refused.
    Job job = jobFromJson(*jobDoc, &jobTemplates, AF2_MAX_TEMPLATES + 1, "", true);
    if (jobTemplates.size() > AF2_MAX_TEMPLATES) throw std::runtime_error("AlphaFold 2 takes at most four template slots");
    for (auto& note : job.notes) out.said.push_back("job: " + note);
    Expanded request = expandEntities(job.entities);
    out.chainIds = chainIdsByAsym(request);
    std::vector<std::string> other;
    for (auto& k : request.chainKinds) if (k != "protein" && std::find(other.begin(), other.end(), k) == other.end()) other.push_back(k);
    if (!other.empty()) {
      std::string list;
      for (size_t i = 0; i < other.size(); ++i) list += (i ? ", " : "") + other[i];
      throw std::runtime_error("AlphaFold 2 folds protein chains only; this job has " + list);
    }
    if (!request.ligands.empty()) throw std::runtime_error("AlphaFold 2 folds protein chains only; this job has a ligand");
    if (!request.modifications.empty()) throw std::runtime_error("AlphaFold 2 folds the standard residues only; this job has a modified residue");
    const Json& document = *jobDoc;
    const Json& spec = document.isArray() ? document.a.at(0) : document;
    checkAf2Bonds(request, spec);
    polymerCyclic = request.polymerCyclic;
    // The general job reader floors fractional seeds. Do not silently change a dropout seed.
    if (dropout && seed < 0 && job.hasSeed) {
      const Json& seeds = *spec.get("modelSeeds");
      const Json& first = seeds.isArray() ? seeds.a.at(0) : seeds;
      if (!first.isNumber() || first.n != job.seed || first.n > 4294967295.)
        throw std::runtime_error("--use-dropout expects an integer seed between 0 and 4294967295");
    }
    checkConstraints(request.constraints, "", "AlphaFold 2");
    jobSeed = job.seed;
    // the page's rule (web/app.js): a job's own alignments are AlphaFold 3's and fold only with that lineage - refused
    // here as there, where they had been dropped in silence and the fold run from one row under "the file's own
    // alignments". --a3m or --search names an alignment instead, as the page's MSA dial does
    if (job.hasAlignments && args.option("a3m").empty() && !args.has("search"))
        throw std::runtime_error("the job's own alignments are AlphaFold 3's - fold it with cf-af3, or name an alignment with --a3m or --search");
    sequence = request.sequence;
  }
  const auto specs = af2TemplateSpecs(args);
  const auto searchChains = splitNonEmpty(args.option("template-search-chains"), ',');
  for (const auto& c : searchChains) (void)templateQueryChain(c);      // (a bad index refused before anything is searched)
  if (!jobTemplates.empty() && (!specs.empty() || !searchChains.empty()))
    throw std::runtime_error("the job carries its templates; --template and --template-search-chains would add others");
  std::string a3mPath = args.option("a3m");
  if (sequence.empty() && a3mPath.empty()) throw std::runtime_error("--sequence or --a3m names the input");
  if (args.has("search") && sequence.empty()) throw std::runtime_error("--search needs --sequence");
  std::vector<std::string> chains;
  if (!sequence.empty()) {
    chains = splitOn(sequence, ':');
    for (auto& c : chains) {
      c = trimWs(c);
      if (c.empty()) throw std::runtime_error("--sequence has an empty chain");
    }
  }
  std::string a3m;
  search::Hits hits;
  bool searched = false;
  if (args.has("search")) {
    if (!a3mPath.empty()) throw std::runtime_error("--search and --a3m both name the alignment");
    if (!args.option("paired-a3m").empty()) throw std::runtime_error("--search and --paired-a3m both name the alignment");
    auto started = std::chrono::steady_clock::now();
    auto say = [&](const std::string& m) { fprintf(stderr, "search: %s\n", m.c_str()); };
    if (chains.size() == 1) { auto s = search::searchOne(chains[0], say); a3m = s.a3m; hits = s.hits; }
    else { auto s = search::searchComplex(chains, isMultimer ? "multimer" : "monomer", say); a3m = s.merged.a3m; hits = s.hits; }
    searched = true;
    char took[64];
    snprintf(took, sizeof took, "%.1f", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    out.said.push_back("search: " + std::to_string(chains.size()) + " chain(s) from api.colabfold.com in " + took + " s");
    out.searchA3m = a3m;
  } else {
    auto paths = splitNonEmpty(a3mPath, ',');
    if (paths.size() > 1 || !args.option("paired-a3m").empty()) {
      if (paths.size() != chains.size())
        throw std::runtime_error(std::to_string(paths.size()) + " alignments for " + std::to_string(chains.size()) + " chains");
      auto pairedPaths = splitOn(args.option("paired-a3m"), ',');
      if (pairedPaths.size() > chains.size())
        throw std::runtime_error(std::to_string(pairedPaths.size()) + " paired alignments for " + std::to_string(chains.size()) + " chains");
      std::vector<std::string> paired, chainA3ms;
      for (size_t i = 0; i < chains.size(); ++i) paired.push_back(i < pairedPaths.size() && !pairedPaths[i].empty() ? readAlignment(pairedPaths[i]) : "");
      for (auto& p : paths) chainA3ms.push_back(readAlignment(p));
      bool any = false;
      for (size_t i = 0; i < chains.size(); ++i) {
        validateA3mQuery(chainA3ms[i], chains[i]);
        if (!trimWs(paired[i]).empty()) {
          validateA3mQuery(paired[i], chains[i]);
          any = true;
        }
      }
      // Explicit A3Ms belong to chain copies, even when their query sequences match.
      a3m = search::mergeByChain(chainA3ms, isMultimer ? "multimer" : "monomer", any,
                                 [&](size_t c) -> const std::string& { return paired[c]; }, false).a3m;
    } else if (!a3mPath.empty()) {
      a3m = readAlignment(a3mPath);
      // ColabFold's "#<lengths>\t<copies>" line is all that tells its complex's alignment from one chain's
      int length = 0, copies = 1; char next = 0;
      if (chains.empty() && sscanf(a3m.c_str(), "#%d%c%d", &length, &next, &copies) == 3 && (next == ',' || (next == '\t' && copies > 1)))
        throw std::runtime_error("this is a ColabFold complex's alignment: add --sequence=<A>:<B> to name its chains (if a chain has "
                                 "several copies, also give one alignment per copy: --a3m=a.a3m,a.a3m)");
    } else if (chains.size() == 1) {
      a3m = ">query\n" + chains[0] + "\n";
    } else {
      // none: each chain's own row, merged as a search's (mmseqs2-api.js, singleSequenceA3m) - the monomer's copies
      // each a row of their own, as ColabFold folds a single-sequence complex
      std::vector<std::string> queryOnly;
      for (auto& c : chains) queryOnly.push_back(">101\n" + c + "\n");
      a3m = search::mergeSearchedChains(chains, queryOnly, {}, isMultimer ? "multimer" : "monomer").a3m;
    }
  }
  Af2Options o;
  if (!chains.empty()) {
    std::string query;
    for (auto& c : chains) query += c;
    validateA3mQuery(a3m, query);
  }
  if (chains.size() > 1) {
    o.chainAware = true;
    for (auto& c : chains) o.chainLengths.push_back((int)c.size());
    o.chainSequences = chains;
  }
  {
    const std::string raw = args.option("recycles", "3");
    const double v = jsFlagNumberOf(raw);
    if (!std::isfinite(v) || v < 0 || v > 1024 || v != std::floor(v))
      throw std::runtime_error("AlphaFold 2 --recycles=" + raw + ": want an integer in 0..1024");
    o.recycles = (int)v;
  }
  const size_t slotCount = std::max({specs.size(), jobTemplates.size(), size_t(!searchChains.empty())});
  o.maxMsa = af2MsaLimit(args, slotCount != 0);
  o.maxExtra = af2ExtraLimit(args);
  if (dropout) {
    o.seed = seed < 0 ? jobSeed : seed;
    out.entries.m("meta/dropout_seed", o.seed);
  } else {
    const std::string raw = args.option("seed", jsNumber(jobSeed));
    const double v = jsFlagNumberOf(raw);
    if (!std::isfinite(v)) throw std::runtime_error("AlphaFold 2 --seed=" + raw + ": want a finite number");
    o.seed = v;
  }
  {
    const std::string raw = args.option("msa-mask", "0.15");
    const double v = jsFlagNumberOf(raw);
    if (!std::isfinite(v) || v < 0.0 || v > 1.0)
      throw std::runtime_error("AlphaFold 2 --msa-mask=" + raw + ": want a finite number in [0, 1]");
    o.maskFraction = v;
  }
  o.multimerClustering = isMultimer;    // (export_input.mjs: multimerClustering)
  Af2RawFeatures F = makeA3mFeaturesRaw(a3m, o);
  const auto numbering = jobDoc ? readResidueNumbering(*jobDoc, args) : ResidueNumbering{};
  jobDoc.reset();
  std::vector<int> outputResidueIndex;
  int at = 0;
  for (size_t chain = 0; chain < chains.size(); ++chain) {
    auto model = numbering.model.find((int)chain + 1), output = numbering.output.find((int)chain + 1);
    for (size_t local = 0; local < chains[chain].size(); ++local, ++at) {
      if (model != numbering.model.end()) F.residueIndex.at(at) = model->second.at(local) - 1;
      outputResidueIndex.push_back(output == numbering.output.end() ? (int)local : output->second.at(local) - 1);
    }
  }
  int L = F.length;
  Entries& E = out.entries;
  E.i("aatype", F.aatype);
  E.i("residue_index", F.residueIndex);
  if (!chains.empty()) E.i("output_residue_index", outputResidueIndex);   // (--a3m alone names no chains)
  E.t("seq_mask", F.seqMask);
  E.i("asym_id", F.chainAware ? F.asymId : std::vector<int>(L, 0));
  E.i("entity_id", F.chainAware ? F.entityId : std::vector<int>(L, 0));
  E.i("sym_id", F.chainAware ? F.symId : std::vector<int>(L, 0));
  // a cyclic chain: ColabFold's add_cyclic_offset, written as the AF3 lineage writes it (cyclic.h) - each residue its
  // chain's period and its chain, since a monomer's chains are told apart by a residue gap and not an asym id
  if (std::find(polymerCyclic.begin(), polymerCyclic.end(), (char)1) != polymerCyclic.end()) {
    if (polymerCyclic.size() != chains.size()) throw std::runtime_error("cyclic chains: the job's chains are not the fold's");
    std::vector<int> chainOf, period;
    for (size_t chain = 0; chain < chains.size(); ++chain)
      for (size_t local = 0; local < chains[chain].size(); ++local) {
        chainOf.push_back((int)chain);
        period.push_back(polymerCyclic[chain] ? (int)chains[chain].size() : 0);
      }
    E.i("cyclic_period", period);
    E.i("cyclic_chain", chainOf);
    out.said.push_back("cyclic chains: the relative offset wraps head to tail");
  }
  for (size_t k = 0; k < F.passes.size(); ++k) {          // (each pass's arrays moved in: F is not read after)
    Af2RawPass& p = F.passes[k];
    std::string f = "f" + std::to_string(k) + "/";
    E.tRaw(f + "msa_feat", std::move(p.msaFeat));
    E.tRaw(f + "msa_mask", std::move(p.msaMask));
    E.iRaw(f + "extra_msa", std::move(p.extraMsa));
    E.tRaw(f + "extra_has_deletion", std::move(p.extraHasDeletion));
    E.tRaw(f + "extra_deletion_value", std::move(p.extraDeletionValue));
    E.tRaw(f + "extra_msa_mask", std::move(p.extraMsaMask));
  }
  // Each chain's k-th template belongs to slot k. Search hits join the first slot.
  const std::string templatePad = args.option("template-pad", "zero");
  if (templatePad != "gap" && templatePad != "zero") throw std::runtime_error("--template-pad is gap or zero, not " + templatePad);
  if (!searchChains.empty() && !searched) throw std::runtime_error("--template-search-chains needs --search: the hits come from that search");
  if (slotCount) {
    std::vector<std::string> fallbackChains;
    if (chains.empty() && !F.aatype.empty()) {
      static constexpr char kAf2Alphabet[] = "ARNDCQEGHILKMFPSTWYVX";
      std::string monomer;
      monomer.reserve(F.aatype.size());
      for (int aa : F.aatype) monomer.push_back(aa >= 0 && aa < 21 ? kAf2Alphabet[aa] : 'X');
      fallbackChains.push_back(std::move(monomer));
    }
    const auto& tplChains = chains.empty() ? fallbackChains : chains;
    std::vector<int> offsets;
    std::string joined;
    for (const auto& chain : tplChains) { offsets.push_back((int)joined.size()); joined += chain; }

    struct Af2TemplatePartTask {
      std::shared_ptr<const std::string> sharedText;
      std::string chain;
      int at = 0;
      const std::vector<std::pair<int, int>>* mapping = nullptr;
      std::exception_ptr err;
      Built built;
    };
    struct Af2TemplateSlotMeta {
      size_t partBegin = 0, partEnd = 0;
      std::set<int> taken;
      std::string described;
      std::exception_ptr slotErr;
    };

    std::unordered_map<std::string, std::pair<std::shared_ptr<const std::string>, std::exception_ptr>> fileCache;
    std::vector<std::shared_ptr<const std::string>> inlineDedup;
    auto shareFile = [&](const std::string& path) -> std::shared_ptr<const std::string> {
      auto it = fileCache.find(path);
      if (it == fileCache.end()) {
        std::shared_ptr<const std::string> sp;
        std::exception_ptr ferr;
        try { sp = std::make_shared<const std::string>(readFile(path)); }
        catch (...) { ferr = std::current_exception(); }
        it = fileCache.emplace(path, std::make_pair(std::move(sp), ferr)).first;
      }
      if (it->second.second) std::rethrow_exception(it->second.second);
      return it->second.first;
    };
    auto shareInline = [&](const std::string& txt) -> std::shared_ptr<const std::string> {
      for (const auto& prev : inlineDedup) {
        if (prev->size() == txt.size() && *prev == txt) return prev;
      }
      auto sp = std::make_shared<const std::string>(txt);
      if (inlineDedup.size() < 16) inlineDedup.push_back(sp);
      return sp;
    };

    std::vector<Af2TemplatePartTask> flatParts;
    flatParts.reserve(slotCount * std::max<size_t>(1, tplChains.size()));
    std::vector<Af2TemplateSlotMeta> slotMetas(slotCount);

    auto runPartBuild = [&](size_t i) {
      Af2TemplatePartTask& pt = flatParts[i];
      if (pt.err || !pt.built.slot.aatype.empty()) return;
      try {
        BuildOptions bo;
        bo.sharedText = pt.sharedText;
        bo.chain = pt.chain.empty() ? nullptr : &pt.chain;
        bo.query = tplChains[(size_t)pt.at];
        bo.offset = offsets[(size_t)pt.at];
        bo.tokens = L;
        bo.atom37 = true;
        bo.mapping = pt.mapping;
        pt.built = buildTemplate(bo);
      } catch (...) {
        pt.err = std::current_exception();
      }
    };

    for (size_t k = 0; k < slotCount; ++k) {
      Af2TemplateSlotMeta& sm = slotMetas[k];
      sm.partBegin = flatParts.size();
      auto queuePart = [&](std::shared_ptr<const std::string> sp, const std::string& chain, int at,
                           const std::vector<std::pair<int, int>>* mapping = nullptr) {
        if (!isMultimer && !sm.taken.empty()) throw std::runtime_error("AlphaFold 2's monomer takes one template part a slot");
        if (at < 0 || at >= (int)tplChains.size()) throw std::runtime_error("template " + std::to_string(k) + ": no query chain " + std::to_string(at));
        if (!sm.taken.insert(at).second) throw std::runtime_error("template slot " + std::to_string(k) + " has two parts for query chain " + std::to_string(at));
        Af2TemplatePartTask pt;
        pt.sharedText = std::move(sp);
        pt.chain = chain;
        pt.at = at;
        pt.mapping = mapping;
        flatParts.push_back(std::move(pt));
      };
      try {
        if (!specs.empty()) {
          const auto& spec = specs[k];
          sm.described = spec;
          if (spec.find('@') != std::string::npos) {
            for (const auto& part : splitOn(spec, '+')) {
              auto pieces = splitOn(part, '@');
              const std::string& where = pieces[0];
              if (where.empty() || pieces.size() > 2)
                throw std::runtime_error("invalid --template part: " + part);
              size_t cut = where.rfind(':');
              std::string chain = cut == std::string::npos ? "" : where.substr(cut + 1);
              queuePart(shareFile(where.substr(0, cut)), chain, pieces.size() == 2 ? templateQueryChain(pieces[1]) : 0);
            }
          } else {
            // Shorthand: file:A+B puts A on query chain 0 and B on query chain 1.
            auto halves = splitOn(spec, ':');
            if (halves.size() > 2) throw std::runtime_error("invalid --template slot: " + spec);
            auto list = splitOn(halves.size() > 1 ? halves[1] : "", '+');
            auto sp = shareFile(halves[0]);
            for (size_t at = 0; at < list.size(); ++at) queuePart(sp, list[at], (int)at);
          }
        }
        if (!jobTemplates.empty()) {
          for (const auto& t : jobTemplates[k]) {
            queuePart(shareInline(t.text), "", t.chain, t.hasMapping ? &t.mapping : nullptr);
            sm.described += (sm.described.empty() ? "" : " + ") + t.label + " of chain " + std::to_string(t.chain + 1);
          }
        }
        if (k == 0 && !searchChains.empty()) {
          // Validate/build any local slot-0 parts before hitting the network for search templates.
          for (size_t i = sm.partBegin; i < flatParts.size(); ++i) {
            runPartBuild(i);
            if (flatParts[i].err) std::rethrow_exception(flatParts[i].err);
          }
          for (const auto& c : searchChains) {
            int at = templateQueryChain(c);
            auto it = hits.find(at);
            if (it == hits.end() || it->second.empty()) throw std::runtime_error("the search found no template for chain " + std::to_string(at + 1));
            const search::Hit& best = it->second[0];
            auto structures = search::fetchTemplates({best.target});
            auto st = structures.find(best.id);
            if (st == structures.end()) throw std::runtime_error("no structure came back for " + best.target);
            queuePart(shareInline(st->second), best.chain, at);
            sm.described += (sm.described.empty() ? "" : " + ") + std::string("search hit ") + best.target;
          }
        }
      } catch (...) {
        sm.slotErr = std::current_exception();
      }
      sm.partEnd = flatParts.size();
      if (sm.slotErr) break;
    }

    if (flatParts.size() >= 2) {
      detail::parallelFor(flatParts.size(), 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t i = lo; i < hi; ++i) runPartBuild(i);
      });
    } else if (flatParts.size() == 1) {
      runPartBuild(0);
    }

    const size_t slotAaStride = (size_t)L;
    const size_t slotPosStride = (size_t)L * 37 * 3;
    const size_t slotMaskStride = (size_t)L * 37;
    RawWords aatype(slotCount * slotAaStride);
    RawWords positions(slotCount * slotPosStride);
    RawWords mask(slotCount * slotMaskStride);
    for (size_t k = 0; k < slotCount; ++k) {
      const Af2TemplateSlotMeta& sm = slotMetas[k];
      std::vector<Built> built;
      built.reserve(sm.partEnd - sm.partBegin);
      for (size_t i = sm.partBegin; i < sm.partEnd; ++i) {
        if (flatParts[i].err) std::rethrow_exception(flatParts[i].err);
        built.push_back(std::move(flatParts[i].built));
      }
      if (sm.slotErr) std::rethrow_exception(sm.slotErr);
      TemplateSlot slot = built.size() == 1 ? std::move(built[0].slot) : mergeAtom37Templates(built, L);
      // AlphaFold-Multimer pads uncovered chains with residue type 0; --template-pad=gap leaves them gaps.
      if (templatePad == "zero" && isMultimer) {
        for (size_t at = 0; at < tplChains.size(); ++at)
          if (!sm.taken.count((int)at)) std::fill_n(slot.aatype.begin() + offsets[at], tplChains[at].size(), 0);
      }
      std::string label = slotCount == 1 ? "template" : "template " + std::to_string(k);
      out.said.push_back(label + ": " + sm.described + ", " + std::to_string(slot.covered) + " residues, " + std::to_string(slot.atoms) + " atoms");
      if (slotAaStride > 0) {
        std::memcpy(aatype.asInt() + k * slotAaStride, slot.aatype.data(), slotAaStride * sizeof(int));
        std::memcpy(positions.asFloat() + k * slotPosStride, slot.atomPositions.data(), slotPosStride * sizeof(float));
        std::memcpy(mask.asFloat() + k * slotMaskStride, slot.atomMask.data(), slotMaskStride * sizeof(float));
      }
    }
    E.iRaw("t/aatype", std::move(aatype));
    E.tRaw("t/positions", std::move(positions));
    E.tRaw("t/mask", std::move(mask));
    E.m("meta/templates", slotCount);
  }
  if (!weightsDir.empty()) {
    std::string w = weightsDir;
    while (!w.empty() && w.back() == '/') w.pop_back();
    std::string base = w.substr(w.rfind('/') == std::string::npos ? 0 : w.rfind('/') + 1);
    if (base.compare(0, 8, "weights-") == 0) base = base.substr(8);
    E.text("meta/model", base);
  }
  E.m("meta/tokens", L);
  E.m("meta/msa_rows", F.passes[0].centres);
  E.m("meta/extra_rows", F.passes[0].extras);
  E.m("meta/passes", (double)F.passes.size());
  out.said.push_back(std::to_string(L) + " residues, " + std::to_string(F.passes[0].centres) + " MSA rows, " + std::to_string(F.passes[0].extras)
                     + " extra, " + std::to_string(F.passes.size()) + " passes -> " + args.positional);
  return out;
}
#else
;
#endif

}  // namespace lf
