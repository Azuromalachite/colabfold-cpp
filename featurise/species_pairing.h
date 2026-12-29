// species_pairing.h - AlphaFold-Multimer 2.3's MSA pairing of per-chain alignments by species (--pair-by=species|taxid)
//
// One A3M a chain in, each chain's paired rows (row i of every chain from one organism) and its unpaired rows out, as
// AlphaFold-Multimer's own pipeline makes them (alphafold/data: pipeline.make_msa_features, msa_pairing.
// create_paired_features and deduplicate_unpaired_sequences, feature_processing.crop_chains with MSA_CROP_SIZE 2048):
//   1. a chain's rows: '#' lines dropped, then duplicate sequences (insertions aside) dropped, the first kept;
//   2. a row's label from its header: species - the UniProt mnemonic ending RepID= in a UniRef100 header
//      ("UniRef100_<acc> ... TaxID=<n> RepID=<id>_<MNEMONIC>"), as AF_cache labels MMseqs2 hits - or taxid, the
//      TaxID=<n> of that header. The query and a row without one (an environmental hit, RepID=UPI...) are never paired;
//   3. for a label on at least two chains and on no chain more than 600 times: each chain's rows of that label by
//      descending identity to its query (the fraction of columns equal), the first min(count) of each paired in turn,
//      a chain without the label given an all-gap row;
//   4. the pairs ordered by how many chains they span, most first, then by the product of their row numbers (the
//      query's pair first), and cropped to 1024;
//   5. a chain's unpaired rows: its rows that are not among its paired ones (before that crop) (compared as AlphaFold codes them, so B is
//      D), cropped to 2048 less its paired rows that are not all gap.
//
// 🔴 TIES ARE BROKEN BY ROW ORDER, WHICH ALPHAFOLD DOES NOT PROMISE. Steps 3 and 4 sort with pandas'/numpy's quicksort,
// which is not stable and whose order among equal keys depends on numpy's version and the CPU (an 8-row sort came out
// unstable in the run behind colabfold-cuda#41's example). Here equal identities keep their alignment order - the
// better-scoring hit first - so the same input always pairs the same way. Measured on that example: every pair agrees
// with AlphaFold-Multimer's as (label, identity on each chain), 950 of 950; which of two equally similar rows is taken,
// and so the row order, can differ.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "parallel_pool.h"
#include "simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_PAIRING_X86_AVX2
#define LF_PAIRING_X86_AVX2 0
#elif !defined(LF_PAIRING_X86_AVX2)
#define LF_PAIRING_X86_AVX2 1
#endif

#if !LF_PAIRING_X86_AVX2 || !LF_SIMD_X86_AVX512_CAPABLE
#undef LF_PAIRING_X86_AVX512
#define LF_PAIRING_X86_AVX512 0
#elif !defined(LF_PAIRING_X86_AVX512)
#define LF_PAIRING_X86_AVX512 1
#endif

#if !(defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && \
      (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && \
      (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#undef LF_PAIRING_ARM_NEON
#define LF_PAIRING_ARM_NEON 0
#elif !defined(LF_PAIRING_ARM_NEON)
#define LF_PAIRING_ARM_NEON 1
#endif
#if LF_PAIRING_ARM_NEON
#include <arm_neon.h>
#endif

#if !(LF_PAIRING_ARM_NEON && defined(__ARM_FEATURE_CRC32) && !defined(_MSC_VER))
#undef LF_PAIRING_ARM_CRC32
#define LF_PAIRING_ARM_CRC32 0
#elif !defined(LF_PAIRING_ARM_CRC32)
#define LF_PAIRING_ARM_CRC32 1
#endif
#if LF_PAIRING_ARM_CRC32
#include <arm_acle.h>
#endif

#if LF_PAIRING_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace lf::pairing {

struct Row {
  std::string header, text;     // the row as written (its insertions kept)
  std::string aligned;          // its aligned columns: upper case and '-', the insertions dropped
};

namespace detail {

constexpr std::array<int8_t, 256> makeHhblitsLut() {
  std::array<int8_t, 256> t{};
  for (size_t i = 0; i < 256; ++i) t[i] = -1;
  constexpr char order[] = "ACDEFGHIKLMNPQRSTVWYX-";
  for (int8_t i = 0; i < 22; ++i) t[(unsigned char)order[i]] = i;
  t[(unsigned char)'B'] = 2;
  t[(unsigned char)'Z'] = 3;
  t[(unsigned char)'U'] = 1;
  t[(unsigned char)'J'] = 20;
  t[(unsigned char)'O'] = 20;
  return t;
}

// Fused A3M character LUT:
//   -2         : insertion ('a'..'z' or '.')
//   -1         : invalid aligned column character
//   0..21      : standard injective HHblits code
//   32 + 0..20 : aliased HHblits code ('B','Z','U','J','O')
constexpr std::array<int8_t, 256> makeParseLut() {
  std::array<int8_t, 256> t{};
  for (size_t i = 0; i < 256; ++i) t[i] = -1;
  for (int c = 'a'; c <= 'z'; ++c) t[(unsigned char)c] = -2;
  t[(unsigned char)'.'] = -2;
  constexpr char order[] = "ACDEFGHIKLMNPQRSTVWYX-";
  for (int8_t i = 0; i < 22; ++i) t[(unsigned char)order[i]] = i;
  t[(unsigned char)'B'] = (int8_t)(32 + 2);
  t[(unsigned char)'Z'] = (int8_t)(32 + 3);
  t[(unsigned char)'U'] = (int8_t)(32 + 1);
  t[(unsigned char)'J'] = (int8_t)(32 + 20);
  t[(unsigned char)'O'] = (int8_t)(32 + 20);
  return t;
}

inline constexpr std::array<int8_t, 256> HHBLITS_LUT = makeHhblitsLut();
inline constexpr std::array<int8_t, 256> PARSE_LUT = makeParseLut();

inline uint64_t mix64(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

#if LF_PAIRING_X86_AVX2
inline bool pairingHasSse42() noexcept { return lf::detail::hasSse42(); }

__attribute__((target("sse4.2")))
inline uint64_t hashBytesCrc32X86(const void* data, size_t len) noexcept {
  const auto* p = (const uint8_t*)data;
  uint64_t c0 = 0x9e3779b97f4a7c15ULL ^ (uint64_t)len;
  uint64_t c1 = 0xbf58476d1ce4e5b9ULL ^ (uint64_t)len;
  uint64_t c2 = 0x94d049bb133111ebULL ^ (uint64_t)len;
  uint64_t c3 = 0xd6e8feb86659fd93ULL ^ (uint64_t)len;
  while (len >= 32) {
    uint64_t w0, w1, w2, w3;
    std::memcpy(&w0, p, 8);
    std::memcpy(&w1, p + 8, 8);
    std::memcpy(&w2, p + 16, 8);
    std::memcpy(&w3, p + 24, 8);
    c0 = _mm_crc32_u64(c0, w0);
    c1 = _mm_crc32_u64(c1, w1);
    c2 = _mm_crc32_u64(c2, w2);
    c3 = _mm_crc32_u64(c3, w3);
    p += 32;
    len -= 32;
  }
  while (len >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    c0 = _mm_crc32_u64(c0, v);
    p += 8;
    len -= 8;
  }
  if (len) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, len);
    c1 = _mm_crc32_u64(c1, tail);
  }
  const uint64_t h = mix64((c0 & 0xFFFFFFFFULL) | (c1 << 32)) ^
                     mix64((c2 & 0xFFFFFFFFULL) | (c3 << 32));
  return h ? h : 1ULL;
}
#endif

#if LF_PAIRING_ARM_CRC32
inline uint64_t hashBytesCrc32Arm(const void* data, size_t len) noexcept {
  const auto* p = (const uint8_t*)data;
  uint32_t c0 = (uint32_t)(0x7f4a7c15u ^ (uint32_t)len);
  uint32_t c1 = (uint32_t)(0x1ce4e5b9u ^ (uint32_t)len);
  uint32_t c2 = (uint32_t)(0x133111ebu ^ (uint32_t)len);
  uint32_t c3 = (uint32_t)(0x6659fd93u ^ (uint32_t)len);
  while (len >= 32) {
    uint64_t w0, w1, w2, w3;
    std::memcpy(&w0, p, 8);
    std::memcpy(&w1, p + 8, 8);
    std::memcpy(&w2, p + 16, 8);
    std::memcpy(&w3, p + 24, 8);
    c0 = __crc32cd(c0, w0);
    c1 = __crc32cd(c1, w1);
    c2 = __crc32cd(c2, w2);
    c3 = __crc32cd(c3, w3);
    p += 32;
    len -= 32;
  }
  while (len >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    c0 = __crc32cd(c0, v);
    p += 8;
    len -= 8;
  }
  if (len) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, len);
    c1 = __crc32cd(c1, tail);
  }
  const uint64_t h = mix64((uint64_t)c0 | ((uint64_t)c1 << 32)) ^
                     mix64((uint64_t)c2 | ((uint64_t)c3 << 32));
  return h ? h : 1ULL;
}
#endif

inline uint64_t hashBytesWith(const void* data, size_t len, bool useSse42) noexcept {
#if LF_PAIRING_ARM_CRC32
  (void)useSse42;
  return hashBytesCrc32Arm(data, len);
#elif LF_PAIRING_X86_AVX2
  if (useSse42) return hashBytesCrc32X86(data, len);
#else
  (void)useSse42;
#endif
  const auto* p = (const uint8_t*)data;
  constexpr uint64_t K0 = 0x9e3779b97f4a7c15ULL;
  constexpr uint64_t K1 = 0xbf58476d1ce4e5b9ULL;
  constexpr uint64_t K2 = 0x94d049bb133111ebULL;
  constexpr uint64_t K3 = 0xd6e8feb86659fd93ULL;
  uint64_t h;
  if (len >= 32) {
    uint64_t h0 = K0 ^ (uint64_t)len * K1;
    uint64_t h1 = K1 ^ (uint64_t)len * K2;
    uint64_t h2 = K2 ^ (uint64_t)len * K3;
    uint64_t h3 = K3 ^ (uint64_t)len * K0;
    while (len >= 32) {
      uint64_t w0, w1, w2, w3;
      std::memcpy(&w0, p, 8);
      std::memcpy(&w1, p + 8, 8);
      std::memcpy(&w2, p + 16, 8);
      std::memcpy(&w3, p + 24, 8);
      h0 = (h0 ^ w0) * K1; h0 ^= h0 >> 31;
      h1 = (h1 ^ w1) * K2; h1 ^= h1 >> 31;
      h2 = (h2 ^ w2) * K3; h2 ^= h2 >> 31;
      h3 = (h3 ^ w3) * K0; h3 ^= h3 >> 31;
      p += 32;
      len -= 32;
    }
    h = mix64(h0 ^ ((h1 >> 17) | (h1 << 47))) ^ mix64(h2 ^ ((h3 >> 23) | (h3 << 41)));
    while (len >= 8) {
      uint64_t v;
      std::memcpy(&v, p, 8);
      h = (h ^ v) * K2;
      h ^= h >> 31;
      p += 8;
      len -= 8;
    }
    if (len) {
      uint64_t tail = 0;
      std::memcpy(&tail, p, len);
      h = (h ^ tail) * K1;
    }
    h = mix64(h);
  } else {
    h = K0 ^ (uint64_t)len * K1;
    while (len >= 8) {
      uint64_t v;
      std::memcpy(&v, p, 8);
      h = (h ^ v) * K2;
      h ^= h >> 31;
      p += 8;
      len -= 8;
    }
    if (len) {
      uint64_t tail = 0;
      std::memcpy(&tail, p, len);
      h = (h ^ tail) * K1;
    }
    h = mix64(h);
  }
  return h ? h : 1ULL;
}

inline uint64_t hashBytes(const void* data, size_t len) noexcept {
#if LF_PAIRING_X86_AVX2
  return hashBytesWith(data, len, pairingHasSse42());
#else
  return hashBytesWith(data, len, false);
#endif
}

inline void prefetchRead(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 0, 1);
#else
  (void)p;
#endif
}

inline void prefetchWrite(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 1, 1);
#else
  (void)p;
#endif
}

using lf::detail::COMPACT8_LUT;
using lf::detail::POPCNT8_LUT;

inline uint64_t packLabel64(std::string_view sv) noexcept {
  uint8_t b[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const size_t n = std::min<size_t>(sv.size(), 8);
  if (n > 0) std::memcpy(b, sv.data(), n);
  return ((uint64_t)b[0] << 56) | ((uint64_t)b[1] << 48) | ((uint64_t)b[2] << 40) | ((uint64_t)b[3] << 32) |
         ((uint64_t)b[4] << 24) | ((uint64_t)b[5] << 16) | ((uint64_t)b[6] << 8)  | (uint64_t)b[7];
}

// Uninitialized growable byte buffer avoiding redundant zero-fill before full overwrite.
struct RawByteSlab {
  uint8_t* ptr = nullptr;
  size_t sz = 0;
  size_t cap = 0;
  RawByteSlab() = default;
  RawByteSlab(const RawByteSlab&) = delete;
  RawByteSlab& operator=(const RawByteSlab&) = delete;
  RawByteSlab(RawByteSlab&& o) noexcept : ptr(o.ptr), sz(o.sz), cap(o.cap) { o.ptr = nullptr; o.sz = o.cap = 0; }
  RawByteSlab& operator=(RawByteSlab&& o) noexcept {
    if (this != &o) { delete[] ptr; ptr = o.ptr; sz = o.sz; cap = o.cap; o.ptr = nullptr; o.sz = o.cap = 0; }
    return *this;
  }
  ~RawByteSlab() { delete[] ptr; }
  void reserve(size_t need) {
    if (need <= cap) return;
    size_t ncap = need;
    if (cap != 0) {
      ncap = cap;
      while (ncap < need && ncap <= (SIZE_MAX >> 1)) ncap <<= 1;
      if (ncap < need) ncap = need;
    }
    uint8_t* nptr = new uint8_t[ncap];
    if (sz > 0) std::memcpy(nptr, ptr, sz);
    delete[] ptr;
    ptr = nptr;
    cap = ncap;
  }
  void ensureExtra(size_t extra) {
    if (extra > SIZE_MAX - sz) throw std::bad_alloc();
    if (sz + extra > cap) reserve(sz + extra);
  }
  uint8_t* data() noexcept { return ptr; }
  const uint8_t* data() const noexcept { return ptr; }
  size_t size() const noexcept { return sz; }
  void setSize(size_t n) noexcept { sz = n; }
};

#if LF_PAIRING_X86_AVX2
inline bool pairingHasAvx2() noexcept { return lf::detail::hasAvx2(); }

#if LF_PAIRING_X86_AVX512
inline bool pairingHasAvx512Bw() noexcept { return lf::detail::hasAvx512Bw(); }
inline bool pairingHasAvx512Vbmi2() noexcept { return lf::detail::hasAvx512Vbmi2(); }

__attribute__((target("avx512f,avx512bw,popcnt")))
inline int countEqualBytesAvx512(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
  size_t i = 0;
  int total = 0;
  for (; i + 128 <= n; i += 128) {
    const uint64_t m0 = (uint64_t)_mm512_cmpeq_epi8_mask(
        _mm512_loadu_si512(reinterpret_cast<const void*>(a + i)),
        _mm512_loadu_si512(reinterpret_cast<const void*>(b + i)));
    const uint64_t m1 = (uint64_t)_mm512_cmpeq_epi8_mask(
        _mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 64)),
        _mm512_loadu_si512(reinterpret_cast<const void*>(b + i + 64)));
    total += __builtin_popcountll(m0) + __builtin_popcountll(m1);
  }
  for (; i + 64 <= n; i += 64) {
    const uint64_t m = (uint64_t)_mm512_cmpeq_epi8_mask(
        _mm512_loadu_si512(reinterpret_cast<const void*>(a + i)),
        _mm512_loadu_si512(reinterpret_cast<const void*>(b + i)));
    total += __builtin_popcountll(m);
  }
  if (i < n) {
    const uint64_t rem = (uint64_t)(n - i);
    const __mmask64 tailMask = (rem >= 64u) ? ~__mmask64(0) : ((__mmask64(1) << rem) - 1u);
    const __m512i va = _mm512_maskz_loadu_epi8(tailMask, a + i);
    const __m512i vb = _mm512_maskz_loadu_epi8(tailMask, b + i);
    total += __builtin_popcountll((uint64_t)_mm512_mask_cmpeq_epi8_mask(tailMask, va, vb));
  }
  return total;
}

__attribute__((target("avx512f,avx512bw")))
inline bool allGapCodes21Avx512(const uint8_t* p, size_t n) noexcept {
  const __m512i v21 = _mm512_set1_epi8(21);
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    if ((uint64_t)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(p + i)), v21) != ~0ULL)
      return false;
  }
  if (i < n) {
    const uint64_t rem = (uint64_t)(n - i);
    const __mmask64 tailMask = (rem >= 64u) ? ~__mmask64(0) : ((__mmask64(1) << rem) - 1u);
    const __m512i v = _mm512_maskz_loadu_epi8(tailMask, p + i);
    if (_mm512_mask_cmpeq_epi8_mask(tailMask, v, v21) != tailMask) return false;
  }
  return true;
}
#endif

__attribute__((target("avx2")))
inline int countEqualBytesAvx2(const uint8_t* a, const uint8_t* b, size_t n) {
  const __m256i vZero = _mm256_setzero_si256();
  size_t i = 0;
  int total = 0;
  while (i + 32 <= n) {
    size_t chunkEnd = i + 255 * 32;
    if (chunkEnd > n) chunkEnd = n;
    __m256i acc = vZero;
    for (; i + 32 <= chunkEnd; i += 32) {
      __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
      __m256i vb = _mm256_loadu_si256((const __m256i*)(b + i));
      acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(va, vb));
    }
    __m256i sad = _mm256_sad_epu8(acc, vZero);
    __m128i lo = _mm256_castsi256_si128(sad);
    __m128i hi = _mm256_extracti128_si256(sad, 1);
    __m128i sum2 = _mm_add_epi64(lo, hi);
    __m128i hi64 = _mm_unpackhi_epi64(sum2, sum2);
    total += (int)_mm_cvtsi128_si64(_mm_add_epi64(sum2, hi64));
  }
  for (; i < n; ++i) total += (a[i] == b[i]);
  return total;
}

__attribute__((target("avx2")))
inline bool allGapCodes21Avx2(const uint8_t* p, size_t n) noexcept {
  const __m256i v21 = _mm256_set1_epi8(21);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(p + i)), v21)) != -1) return false;
  }
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w != 0x1515151515151515ULL) return false;
  }
  for (; i < n; ++i) if (p[i] != 21) return false;
  return true;
}
#endif

#if LF_PAIRING_ARM_NEON
inline int countEqualBytesNeon(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
  size_t i = 0;
  int total = 0;
  while (i + 32 <= n) {
    size_t chunkEnd = i + 255 * 32;
    if (chunkEnd > n) chunkEnd = n;
    uint8x16_t acc0 = vdupq_n_u8(0);
    uint8x16_t acc1 = vdupq_n_u8(0);
    for (; i + 32 <= chunkEnd; i += 32) {
      acc0 = vsubq_u8(acc0, vceqq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
      acc1 = vsubq_u8(acc1, vceqq_u8(vld1q_u8(a + i + 16), vld1q_u8(b + i + 16)));
    }
    total += (int)vaddlvq_u8(acc0) + (int)vaddlvq_u8(acc1);
  }
  if (i + 16 <= n) {
    uint8x16_t eq = vsubq_u8(vdupq_n_u8(0), vceqq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
    total += (int)vaddlvq_u8(eq);
    i += 16;
  }
  for (; i < n; ++i) total += (a[i] == b[i]);
  return total;
}

inline bool allGapCodes21Neon(const uint8_t* p, size_t n) noexcept {
  const uint8x16_t v21 = vdupq_n_u8(21);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    uint8x16_t m0 = vceqq_u8(vld1q_u8(p + i), v21);
    uint8x16_t m1 = vceqq_u8(vld1q_u8(p + i + 16), v21);
    if (vminvq_u8(vandq_u8(m0, m1)) == 0) return false;
  }
  for (; i + 16 <= n; i += 16) {
    if (vminvq_u8(vceqq_u8(vld1q_u8(p + i), v21)) == 0) return false;
  }
  for (; i < n; ++i) if (p[i] != 21) return false;
  return true;
}
#endif

inline int countEqualBytes(const uint8_t* a, const uint8_t* b, size_t n, bool useAvx2, bool useAvx512Bw = false) {
#if LF_PAIRING_X86_AVX512
  if (useAvx512Bw && n >= 64) return countEqualBytesAvx512(a, b, n);
#else
  (void)useAvx512Bw;
#endif
#if LF_PAIRING_X86_AVX2
  if (useAvx2 && n >= 32) return countEqualBytesAvx2(a, b, n);
#else
  (void)useAvx2;
#endif
#if LF_PAIRING_ARM_NEON
  if (n >= 16) return countEqualBytesNeon(a, b, n);
#endif
  int eq = 0;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t wa, wb;
    std::memcpy(&wa, a + i, 8);
    std::memcpy(&wb, b + i, 8);
    const uint64_t d = wa ^ wb;
    const uint64_t eqBits = ~(((d & 0x7f7f7f7f7f7f7f7fULL) + 0x7f7f7f7f7f7f7f7fULL) | d) & 0x8080808080808080ULL;
    eq += (int)(((eqBits >> 7) * 0x0101010101010101ULL) >> 56);
  }
  for (; i < n; ++i) eq += (a[i] == b[i]);
  return eq;
}

inline bool allGapCodes21(const uint8_t* p, size_t n, bool useAvx2, bool useAvx512Bw = false) noexcept {
#if LF_PAIRING_X86_AVX512
  if (useAvx512Bw && n >= 64) return allGapCodes21Avx512(p, n);
#else
  (void)useAvx512Bw;
#endif
#if LF_PAIRING_X86_AVX2
  if (useAvx2 && n >= 32) return allGapCodes21Avx2(p, n);
#else
  (void)useAvx2;
#endif
#if LF_PAIRING_ARM_NEON
  if (n >= 16) return allGapCodes21Neon(p, n);
#endif
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w != 0x1515151515151515ULL) return false;
  }
  for (; i < n; ++i) if (p[i] != 21) return false;
  return true;
}

inline std::string_view labelOfView(std::string_view header, bool wantTaxid) noexcept {
  const size_t n = header.size();
  // Minimum valid header: "UniRef100_ TaxID=0 RepID=A_B" (28 bytes).
  if (n < 28 || std::memcmp(header.data(), "UniRef100_", 10) != 0) return {};
  const char* const p = header.data();
  // Tail-first scan: RepID=<id>_<MNEMONIC> cannot contain spaces/tabs so it must be the last space-delimited token.
  size_t pos = n;
  size_t under = std::string_view::npos;
  while (pos > 10) {
    const char ch = p[pos - 1];
    if (ch == ' ') break;
    if (ch == '\t') return {};
    if (ch == '_' && under == std::string_view::npos) under = pos - 1;
    --pos;
  }
  if (pos <= 10 || n - pos < 8 || std::memcmp(p + pos, "RepID=", 6) != 0) return {};
  const size_t rep = pos - 1;       // index of " RepID="
  const size_t idStart = pos + 6;   // start of id after "RepID="
  if (under == std::string_view::npos || under <= idStart) return {};
  const size_t mnStart = under + 1;
  const size_t mnLen = n - mnStart;
  if (mnLen == 0 || mnLen > 5) return {};
  for (size_t k = mnStart; k < n; ++k) {
    const unsigned char c = (unsigned char)p[k];
    if (!((unsigned)(c - 'A') < 26u || (unsigned)(c - 'a') < 26u || (unsigned)(c - '0') < 10u)) return {};
  }
  // Locate the FIRST " TaxID=" starting at offset 10, strictly before `rep`.
  // Scanning for 'I' avoids false hits on " Tax=" in UniRef100 headers while preserving exact first-match order.
  size_t searchPos = 14;
  size_t tax = std::string_view::npos;
  while (searchPos + 3 < rep) {
    const void* hit = std::memchr(p + searchPos, 'I', rep - 3 - searchPos);
    if (!hit) return {};
    const size_t idx = (size_t)((const char*)hit - p);
    if (p[idx - 4] == ' ' && p[idx - 3] == 'T' && p[idx - 2] == 'a' && p[idx - 1] == 'x' &&
        p[idx + 1] == 'D' && p[idx + 2] == '=') {
      tax = idx - 4;
      break;
    }
    searchPos = idx + 1;
  }
  if (tax == std::string_view::npos) return {};
  size_t end = tax + 7;
  while (end < n && p[end] >= '0' && p[end] <= '9') ++end;
  if (end == tax + 7 || (end < n && p[end] != ' ') || rep < end) return {};
  return wantTaxid ? std::string_view(p + tax + 7, end - tax - 7)
                   : std::string_view(p + mnStart, mnLen);
}

struct CompactRow {
  const char* hdrPtr = nullptr;
  const uint8_t* codePtr = nullptr;
  uint64_t codeHash = 0;
  size_t textOff = 0;
  uint32_t hdrLen = 0;
  uint32_t textLen = 0;
  int32_t arenaChunk = -1;  // -1 => directly in a3ms[c], >= 0 => multi-line chunk arena
};

// Exact step-1 aligned-sequence deduplicator with zero aligned-pool copy for non-alias rows:
// on the 22 non-alias characters, HHblits codes are a bijection with aligned characters, so kept
// non-alias rows compare directly against flat `codes`. Rows containing any alias character
// ('B','Z','U','J','O') store their exact aligned bytes in `aliasPool`.
#if LF_PAIRING_X86_AVX512
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt")))
inline bool decodeCodesOnlyAvx512(const char* src, size_t len, size_t maxOut, uint8_t* cDst, size_t& outLen,
                                  const uint8_t* qCodes, int& outScore) noexcept {
  if (len < maxOut) return false;
  const __m512i lutLo = _mm512_loadu_si512(reinterpret_cast<const void*>(PARSE_LUT.data()));
  const __m512i lutHi = _mm512_loadu_si512(reinterpret_cast<const void*>(PARSE_LUT.data() + 64));
  const __m512i v32 = _mm512_set1_epi8(32);

  size_t i = 0;
  size_t out = 0;
  int eqTotal = 0;

  if (len == maxOut) {
    // Zero-insertion branchless fast path: any valid row with len == maxOut cannot contain insertions.
    __mmask64 badMask = 0;
    for (; i + 64 <= len; i += 64) {
      const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
      badMask |= _mm512_movepi8_mask(v);
      const __m512i res = _mm512_permutex2var_epi8(lutLo, v, lutHi);
      badMask |= ~_mm512_cmplt_epu8_mask(res, v32);
      _mm512_storeu_si512(reinterpret_cast<void*>(cDst + i), res);
      if (qCodes) {
        eqTotal += __builtin_popcountll((uint64_t)_mm512_cmpeq_epi8_mask(
            res, _mm512_loadu_si512(reinterpret_cast<const void*>(qCodes + i))));
      }
    }
    if (badMask != 0) return false;
    const int8_t* lut = PARSE_LUT.data();
    for (; i < len; ++i) {
      const int8_t v = lut[(unsigned char)src[i]];
      if ((unsigned)v >= 32u) return false;
      cDst[i] = (uint8_t)v;
      if (qCodes) eqTotal += ((uint8_t)v == qCodes[i]);
    }
    outLen = len;
    if (qCodes) outScore = eqTotal;
    return true;
  }

  // Insertion-present branchless path (len > maxOut): single VPCOMPRESSB per 64B, zero coin-flip branches.
  const __m512i vNeg2 = _mm512_set1_epi8(-2);
  while (i + 64 <= len) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
    if (_mm512_movepi8_mask(v) != 0) return false;
    const __m512i res = _mm512_permutex2var_epi8(lutLo, v, lutHi);
    const __mmask64 validMask = _mm512_cmplt_epu8_mask(res, v32);
    const __mmask64 insMask = _mm512_cmpeq_epi8_mask(res, vNeg2);
    if ((validMask | insMask) != ~__mmask64(0)) return false;
    const size_t cnt = (size_t)__builtin_popcountll((uint64_t)validMask);
    if (out + cnt > maxOut) return false;
    _mm512_mask_compressstoreu_epi8(cDst + out, validMask, res);
    out += cnt;
    i += 64;
  }
  const int8_t* lut = PARSE_LUT.data();
  for (; i < len; ++i) {
    const int8_t v = lut[(unsigned char)src[i]];
    if (v == -2) continue;
    if ((unsigned)v >= 32u || out >= maxOut) return false;
    cDst[out++] = (uint8_t)v;
  }
  outLen = out;
  if (qCodes && out == maxOut) outScore = countEqualBytesAvx512(qCodes, cDst, out);
  return true;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi2,popcnt")))
inline size_t stripInsertionsAvx512(const char* src, size_t len, char* dst) noexcept {
  const __m512i va = _mm512_set1_epi8('a');
  const __m512i v26 = _mm512_set1_epi8(26);
  const __m512i vDot = _mm512_set1_epi8('.');
  size_t i = 0, out = 0;
  for (; i + 64 <= len; i += 64) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
    const __mmask64 isLower = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, va), v26);
    const __mmask64 isDot = _mm512_cmpeq_epi8_mask(v, vDot);
    const __mmask64 keep = ~(isLower | isDot);
    if (keep == ~__mmask64(0)) {
      _mm512_storeu_si512(reinterpret_cast<void*>(dst + out), v);
      out += 64;
    } else if (keep) {
      _mm512_mask_compressstoreu_epi8(dst + out, keep, v);
      out += (size_t)__builtin_popcountll((uint64_t)keep);
    }
  }
  for (; i < len; ++i) {
    const char c = src[i];
    if ((unsigned char)(c - 'a') >= 26u && c != '.') dst[out++] = c;
  }
  return out;
}
#endif

#if LF_PAIRING_X86_AVX2
__attribute__((target("avx2")))
inline bool decodeCodesOnlyAvx2(const char* src, size_t len, size_t maxOut, uint8_t* cDst, size_t& outLen,
                                const uint8_t* qCodes, int& outScore) noexcept {
  if (len < maxOut) return false;
  const __m256i vLutLo = _mm256_setr_epi8(
      0, -1, 1, 2, 3, 4, 5, 6, 7, -1, 8, 9, 10, 11, -1, 12,
      0, -1, 1, 2, 3, 4, 5, 6, 7, -1, 8, 9, 10, 11, -1, 12);
  const __m256i vLutHi = _mm256_setr_epi8(
      13, 14, 15, 16, -1, 17, 18, 20, 19, -1, -1, -1, -1, -1, -1, -1,
      13, 14, 15, 16, -1, 17, 18, 20, 19, -1, -1, -1, -1, -1, -1, -1);
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vGap = _mm256_set1_epi8(21);
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vAll1 = _mm256_set1_epi8(-1);

  size_t i = 0;
  size_t out = 0;

  if (len == maxOut) {
    // Zero-insertion branchless fast path (32B/iter, single validation check at end).
    __m256i eqAcc = vZero;
    __m256i anyBad = vZero;
    int eqChunks = 0;
    int eqTotal = 0;
    auto flushEqAcc = [&]() noexcept {
      __m256i sad = _mm256_sad_epu8(eqAcc, vZero);
      __m128i lo = _mm256_castsi256_si128(sad);
      __m128i hi = _mm256_extracti128_si256(sad, 1);
      __m128i sum2 = _mm_add_epi64(lo, hi);
      __m128i hi64 = _mm_unpackhi_epi64(sum2, sum2);
      eqTotal += (int)_mm_cvtsi128_si64(_mm_add_epi64(sum2, hi64));
      eqAcc = vZero;
      eqChunks = 0;
    };
    for (; i + 32 <= len; i += 32) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
      const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
      const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
      const __m256i isAligned = _mm256_or_si256(isUp, isDash);
      const __m256i idx = _mm256_sub_epi8(v, vA);
      const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
      const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
      const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
      const __m256i res = _mm256_blendv_epi8(_mm256_blendv_epi8(loRes, hiRes, isHi), vGap, isDash);
      anyBad = _mm256_or_si256(anyBad, _mm256_or_si256(res, _mm256_andnot_si256(isAligned, vAll1)));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(cDst + i), res);
      if (qCodes) {
        eqAcc = _mm256_sub_epi8(eqAcc, _mm256_cmpeq_epi8(res, _mm256_loadu_si256((const __m256i*)(qCodes + i))));
        if (++eqChunks == 255) flushEqAcc();
      }
    }
    if (_mm256_movemask_epi8(anyBad) != 0) return false;
    if (qCodes && eqChunks > 0) flushEqAcc();
    const int8_t* lut = PARSE_LUT.data();
    for (; i < len; ++i) {
      const int8_t v = lut[(unsigned char)src[i]];
      if ((unsigned)v >= 32u) return false;
      cDst[i] = (uint8_t)v;
      if (qCodes) eqTotal += ((uint8_t)v == qCodes[i]);
    }
    outLen = len;
    if (qCodes) outScore = eqTotal;
    return true;
  }

  // Insertion-present branchless path (len > maxOut): always compact 4x8B via COMPACT8_LUT, zero coin-flip branches.
  const __m256i vLoa = _mm256_set1_epi8('a' - 1);
  const __m256i vHiz = _mm256_set1_epi8('z' + 1);
  const __m256i vDot = _mm256_set1_epi8('.');
  __m256i anyInvalid = vZero;
  __m256i anyAlias = vZero;
  while (i + 32 <= len && out + 32 <= maxOut) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    const __m256i isAligned = _mm256_or_si256(isUp, isDash);
    const uint32_t aMask = (uint32_t)_mm256_movemask_epi8(isAligned);

    const __m256i idx = _mm256_sub_epi8(v, vA);
    const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
    const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
    const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
    const __m256i res = _mm256_blendv_epi8(_mm256_blendv_epi8(loRes, hiRes, isHi), vGap, isDash);

    const __m256i isLower = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoa), _mm256_cmpgt_epi8(vHiz, v));
    const __m256i isValid = _mm256_or_si256(_mm256_or_si256(isAligned, isLower), _mm256_cmpeq_epi8(v, vDot));
    anyInvalid = _mm256_or_si256(anyInvalid, _mm256_andnot_si256(isValid, vAll1));
    anyAlias = _mm256_or_si256(anyAlias, _mm256_and_si256(res, isAligned));

    const __m128i lo128 = _mm256_castsi256_si128(res);
    const __m128i hi128 = _mm256_extracti128_si256(res, 1);
    const uint8_t m0 = (uint8_t)(aMask & 0xFFu);
    const uint8_t m1 = (uint8_t)((aMask >> 8) & 0xFFu);
    const uint8_t m2 = (uint8_t)((aMask >> 16) & 0xFFu);
    const uint8_t m3 = (uint8_t)((aMask >> 24) & 0xFFu);
    uint8_t* dst = cDst + out;
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(lo128, _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m0])));
    dst += POPCNT8_LUT[m0];
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(_mm_srli_si128(lo128, 8), _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m1])));
    dst += POPCNT8_LUT[m1];
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(hi128, _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m2])));
    dst += POPCNT8_LUT[m2];
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(_mm_srli_si128(hi128, 8), _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m3])));
    dst += POPCNT8_LUT[m3];
    out = (size_t)(dst - cDst);
    i += 32;
  }
  if (_mm256_movemask_epi8(_mm256_or_si256(anyInvalid, anyAlias)) != 0) return false;
  const int8_t* lut = PARSE_LUT.data();
  for (; i < len; ++i) {
    const int8_t v = lut[(unsigned char)src[i]];
    if (v == -2) continue;
    if ((unsigned)v >= 32u || out >= maxOut) return false;
    cDst[out++] = (uint8_t)v;
  }
  outLen = out;
  if (qCodes && out == maxOut) outScore = countEqualBytesAvx2(qCodes, cDst, out);
  return true;
}

__attribute__((target("avx2")))
inline size_t stripInsertionsAvx2(const char* src, size_t len, char* dst) noexcept {
  const __m256i vLoa = _mm256_set1_epi8('a' - 1);
  const __m256i vHiz = _mm256_set1_epi8('z' + 1);
  const __m256i vDot = _mm256_set1_epi8('.');
  size_t i = 0, out = 0;
  for (; i + 32 <= len; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m256i isIns = _mm256_or_si256(_mm256_and_si256(_mm256_cmpgt_epi8(v, vLoa), _mm256_cmpgt_epi8(vHiz, v)),
                                          _mm256_cmpeq_epi8(v, vDot));
    const uint32_t keep = ~(uint32_t)_mm256_movemask_epi8(isIns);
    if (keep == 0xFFFFFFFFu) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + out), v);
      out += 32;
    } else if (keep != 0u) {
      const __m128i lo128 = _mm256_castsi256_si128(v);
      const __m128i hi128 = _mm256_extracti128_si256(v, 1);
      const uint8_t m0 = (uint8_t)(keep & 0xFFu);
      const uint8_t m1 = (uint8_t)((keep >> 8) & 0xFFu);
      const uint8_t m2 = (uint8_t)((keep >> 16) & 0xFFu);
      const uint8_t m3 = (uint8_t)((keep >> 24) & 0xFFu);
      char* d = dst + out;
      _mm_storel_epi64((__m128i*)d, _mm_shuffle_epi8(lo128, _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m0])));
      d += POPCNT8_LUT[m0];
      _mm_storel_epi64((__m128i*)d, _mm_shuffle_epi8(_mm_srli_si128(lo128, 8), _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m1])));
      d += POPCNT8_LUT[m1];
      _mm_storel_epi64((__m128i*)d, _mm_shuffle_epi8(hi128, _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m2])));
      d += POPCNT8_LUT[m2];
      _mm_storel_epi64((__m128i*)d, _mm_shuffle_epi8(_mm_srli_si128(hi128, 8), _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m3])));
      d += POPCNT8_LUT[m3];
      out = (size_t)(d - dst);
    }
  }
  for (; i < len; ++i) {
    const char c = src[i];
    if ((unsigned char)(c - 'a') >= 26u && c != '.') dst[out++] = c;
  }
  return out;
}
#endif

#if LF_PAIRING_ARM_NEON
inline bool decodeCodesOnlyNeon(const char* src, size_t len, size_t maxOut, uint8_t* cDst, size_t& outLen,
                                const uint8_t* qCodes, int& outScore) noexcept {
  if (len < maxOut) return false;
  // code + 1 for non-alias uppercase A..Z (0 for aliases B/J/O/U/Z and indices 26..31).
  // A=1,C=2,D=3,E=4,F=5,G=6,H=7,I=8,K=9,L=10,M=11,N=12,P=13,Q=14,R=15,S=16,T=17,V=18,W=19,Y=20,X=21; '-'=22.
  alignas(16) static constexpr uint8_t kTbl0[16] = {
      1, 0, 2, 3, 4, 5, 6, 7, 8, 0, 9, 10, 11, 12, 0, 13};
  alignas(16) static constexpr uint8_t kTbl1[16] = {
      14, 15, 16, 17, 0, 18, 19, 21, 20, 0, 0, 0, 0, 0, 0, 0};
  alignas(8) static constexpr uint8_t kPow2[8] = {1, 2, 4, 8, 16, 32, 64, 128};

  const uint8x16x2_t tbl = {{vld1q_u8(kTbl0), vld1q_u8(kTbl1)}};
  const uint8x16_t vA = vdupq_n_u8('A');
  const uint8x16_t vDash = vdupq_n_u8('-');
  const uint8x16_t v22 = vdupq_n_u8(22);
  const uint8x16_t v1 = vdupq_n_u8(1);

  size_t i = 0;

  if (len == maxOut) {
    // Zero-insertion branchless fast path: 2x16B unrolled, single vminvq check at end of row!
    uint8x16_t minRes = vdupq_n_u8(1);
    uint8x16_t eqAcc0 = vdupq_n_u8(0);
    uint8x16_t eqAcc1 = vdupq_n_u8(0);
    int eqChunks = 0;
    int eqTotal = 0;
    for (; i + 32 <= len; i += 32) {
      const uint8x16_t v0 = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i));
      const uint8x16_t v1v = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i + 16));
      const uint8x16_t r0 = vbslq_u8(vceqq_u8(v0, vDash), v22, vqtbl2q_u8(tbl, vsubq_u8(v0, vA)));
      const uint8x16_t r1 = vbslq_u8(vceqq_u8(v1v, vDash), v22, vqtbl2q_u8(tbl, vsubq_u8(v1v, vA)));
      minRes = vminq_u8(minRes, vminq_u8(r0, r1));
      const uint8x16_t c0 = vsubq_u8(r0, v1);
      const uint8x16_t c1 = vsubq_u8(r1, v1);
      vst1q_u8(cDst + i, c0);
      vst1q_u8(cDst + i + 16, c1);
      if (qCodes) {
        eqAcc0 = vsubq_u8(eqAcc0, vceqq_u8(c0, vld1q_u8(qCodes + i)));
        eqAcc1 = vsubq_u8(eqAcc1, vceqq_u8(c1, vld1q_u8(qCodes + i + 16)));
        if (++eqChunks == 255) {
          eqTotal += (int)vaddlvq_u8(eqAcc0) + (int)vaddlvq_u8(eqAcc1);
          eqAcc0 = vdupq_n_u8(0);
          eqAcc1 = vdupq_n_u8(0);
          eqChunks = 0;
        }
      }
    }
    if (i + 16 <= len) {
      const uint8x16_t v0 = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i));
      const uint8x16_t r0 = vbslq_u8(vceqq_u8(v0, vDash), v22, vqtbl2q_u8(tbl, vsubq_u8(v0, vA)));
      minRes = vminq_u8(minRes, r0);
      const uint8x16_t c0 = vsubq_u8(r0, v1);
      vst1q_u8(cDst + i, c0);
      if (qCodes) {
        eqAcc0 = vsubq_u8(eqAcc0, vceqq_u8(c0, vld1q_u8(qCodes + i)));
        ++eqChunks;
      }
      i += 16;
    }
    if (vminvq_u8(minRes) == 0) return false;
    if (qCodes && eqChunks > 0) eqTotal += (int)vaddlvq_u8(eqAcc0) + (int)vaddlvq_u8(eqAcc1);
    const int8_t* lut = PARSE_LUT.data();
    for (; i < len; ++i) {
      const int8_t v = lut[(unsigned char)src[i]];
      if ((unsigned)v >= 32u) return false;
      cDst[i] = (uint8_t)v;
      if (qCodes) eqTotal += ((uint8_t)v == qCodes[i]);
    }
    outLen = len;
    if (qCodes) outScore = eqTotal;
    return true;
  }

  // Insertion-present branchless path (len > maxOut): zero coin-flip branches, single validation check at end!
  const uint8x16_t va = vdupq_n_u8('a');
  const uint8x16_t v26 = vdupq_n_u8(26);
  const uint8x16_t vDot = vdupq_n_u8('.');
  const uint8x16_t vPow2q = vcombine_u8(vld1_u8(kPow2), vld1_u8(kPow2));
  uint8x16_t allOk = vdupq_n_u8(0xFFu);
  size_t out = 0;

  while (i + 16 <= len && out + 16 <= maxOut) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i));
    const uint8x16_t isDash = vceqq_u8(v, vDash);
    const uint8x16_t res1 = vbslq_u8(isDash, v22, vqtbl2q_u8(tbl, vsubq_u8(v, vA)));
    const uint8x16_t isAligned = vtstq_u8(res1, res1);
    const uint8x16_t isIns = vorrq_u8(vcltq_u8(vsubq_u8(v, va), v26), vceqq_u8(v, vDot));
    allOk = vandq_u8(allOk, vorrq_u8(isAligned, isIns));

    const uint8x16_t bits = vandq_u8(isAligned, vPow2q);
    const uint8x8_t p1 = vpadd_u8(vget_low_u8(bits), vget_high_u8(bits));
    const uint8x8_t p2 = vpadd_u8(p1, p1);
    const uint8x8_t p3 = vpadd_u8(p2, p2);
    const uint16_t mask16 = vget_lane_u16(vreinterpret_u16_u8(p3), 0);
    const uint8_t m0 = (uint8_t)(mask16 & 0xFFu);
    const uint8_t m1 = (uint8_t)(mask16 >> 8);
    const uint8x16_t codes = vsubq_u8(res1, v1);
    uint8_t* dst = cDst + out;
    vst1_u8(dst, vtbl1_u8(vget_low_u8(codes), vld1_u8(reinterpret_cast<const uint8_t*>(&COMPACT8_LUT[m0]))));
    dst += POPCNT8_LUT[m0];
    vst1_u8(dst, vtbl1_u8(vget_high_u8(codes), vld1_u8(reinterpret_cast<const uint8_t*>(&COMPACT8_LUT[m1]))));
    dst += POPCNT8_LUT[m1];
    out = (size_t)(dst - cDst);
    i += 16;
  }
  if (vminvq_u8(allOk) == 0) return false;
  const int8_t* lut = PARSE_LUT.data();
  for (; i < len; ++i) {
    const int8_t v = lut[(unsigned char)src[i]];
    if (v == -2) continue;
    if ((unsigned)v >= 32u || out >= maxOut) return false;
    cDst[out++] = (uint8_t)v;
  }
  outLen = out;
  if (qCodes && out == maxOut) outScore = countEqualBytesNeon(qCodes, cDst, out);
  return true;
}

inline size_t stripInsertionsNeon(const char* src, size_t len, char* dst) noexcept {
  alignas(8) static constexpr uint8_t kPow2[8] = {1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t va = vdupq_n_u8('a');
  const uint8x16_t v26 = vdupq_n_u8(26);
  const uint8x16_t vDot = vdupq_n_u8('.');
  const uint8x8_t vPow2 = vld1_u8(kPow2);
  size_t i = 0, out = 0;
  for (; i + 16 <= len; i += 16) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i));
    const uint8x16_t isIns = vorrq_u8(vcltq_u8(vsubq_u8(v, va), v26), vceqq_u8(v, vDot));
    if (vmaxvq_u8(isIns) == 0) {
      vst1q_u8(reinterpret_cast<uint8_t*>(dst + out), v);
      out += 16;
    } else {
      const uint8x16_t keep = vmvnq_u8(isIns);
      const uint8_t m0 = vaddv_u8(vand_u8(vget_low_u8(keep), vPow2));
      const uint8_t m1 = vaddv_u8(vand_u8(vget_high_u8(keep), vPow2));
      uint8_t* d = reinterpret_cast<uint8_t*>(dst + out);
      if (m0) {
        vst1_u8(d, vtbl1_u8(vget_low_u8(v), vld1_u8(reinterpret_cast<const uint8_t*>(&COMPACT8_LUT[m0]))));
        d += POPCNT8_LUT[m0];
      }
      if (m1) {
        vst1_u8(d, vtbl1_u8(vget_high_u8(v), vld1_u8(reinterpret_cast<const uint8_t*>(&COMPACT8_LUT[m1]))));
        d += POPCNT8_LUT[m1];
      }
      out = (size_t)(reinterpret_cast<char*>(d) - dst);
    }
  }
  for (; i < len; ++i) {
    const char c = src[i];
    if ((unsigned char)(c - 'a') >= 26u && c != '.') dst[out++] = c;
  }
  return out;
}
#endif

// Insertion-tolerant code-only fast decoder for non-alias rows (returns false on alias/invalid/overflow -> exact fallback).
// When qCodes != nullptr, also computes exact query match count in-register on no-insertion rows (or L1-hot SIMD fallback).
inline bool decodeCodesOnlyFast(const char* src, size_t len, size_t maxOut, uint8_t* cDst, size_t& outLen, bool useAvx2,
                                const uint8_t* qCodes, int& outScore, bool useAvx512Vbmi2 = false) noexcept {
#if LF_PAIRING_X86_AVX512
  if (useAvx512Vbmi2 && len >= 64 && maxOut >= 64) {
    return decodeCodesOnlyAvx512(src, len, maxOut, cDst, outLen, qCodes, outScore);
  }
#else
  (void)useAvx512Vbmi2;
#endif
#if LF_PAIRING_X86_AVX2
  if (useAvx2 && len >= 32 && maxOut >= 32) {
    return decodeCodesOnlyAvx2(src, len, maxOut, cDst, outLen, qCodes, outScore);
  }
#else
  (void)useAvx2;
#endif
#if LF_PAIRING_ARM_NEON
  if (len >= 16 && maxOut >= 16) {
    return decodeCodesOnlyNeon(src, len, maxOut, cDst, outLen, qCodes, outScore);
  }
#endif
  const int8_t* lut = PARSE_LUT.data();
  size_t i = 0, out = 0;
  int eq = 0;
  while (i + 4 <= len && out + 4 <= maxOut) {
    const int8_t v0 = lut[(unsigned char)src[i + 0]];
    const int8_t v1 = lut[(unsigned char)src[i + 1]];
    const int8_t v2 = lut[(unsigned char)src[i + 2]];
    const int8_t v3 = lut[(unsigned char)src[i + 3]];
    if (((v0 | v1 | v2 | v3) & ~31) == 0) {
      cDst[out + 0] = (uint8_t)v0;
      cDst[out + 1] = (uint8_t)v1;
      cDst[out + 2] = (uint8_t)v2;
      cDst[out + 3] = (uint8_t)v3;
      if (qCodes) {
        eq += ((uint8_t)v0 == qCodes[out + 0]) + ((uint8_t)v1 == qCodes[out + 1]) +
              ((uint8_t)v2 == qCodes[out + 2]) + ((uint8_t)v3 == qCodes[out + 3]);
      }
      out += 4;
      i += 4;
      continue;
    }
    for (int k = 0; k < 4; ++k) {
      const int8_t v = lut[(unsigned char)src[i++]];
      if (v == -2) continue;
      if ((unsigned)v >= 32u || out >= maxOut) return false;
      cDst[out] = (uint8_t)v;
      if (qCodes) eq += ((uint8_t)v == qCodes[out]);
      ++out;
    }
  }
  for (; i < len; ++i) {
    const int8_t v = lut[(unsigned char)src[i]];
    if (v == -2) continue;
    if ((unsigned)v >= 32u || out >= maxOut) return false;
    cDst[out] = (uint8_t)v;
    if (qCodes) eq += ((uint8_t)v == qCodes[out]);
    ++out;
  }
  outLen = out;
  if (qCodes) outScore = eq;
  return true;
}

inline size_t stripInsertionsFast(const char* src, size_t len, char* dst, bool useAvx2,
                                  bool useAvx512Vbmi2 = false) noexcept {
#if LF_PAIRING_X86_AVX512
  if (useAvx512Vbmi2 && len >= 64) return stripInsertionsAvx512(src, len, dst);
#else
  (void)useAvx512Vbmi2;
#endif
#if LF_PAIRING_X86_AVX2
  if (useAvx2 && len >= 32) return stripInsertionsAvx2(src, len, dst);
#else
  (void)useAvx2;
#endif
#if LF_PAIRING_ARM_NEON
  if (len >= 16) return stripInsertionsNeon(src, len, dst);
#endif
  size_t out = 0;
  for (size_t i = 0; i < len; ++i) {
    const char c = src[i];
    if ((unsigned char)(c - 'a') >= 26u && c != '.') dst[out++] = c;
  }
  return out;
}

// Exception-safe parallel loop helper backed by lf::detail::parallelFor's persistent pool
// (zero per-call thread spawns, CPU-affinity bounded, single ODR-safe definition regardless of include order).
template <class Fn>
inline void pairingParallelFor(size_t total, size_t grain, Fn&& fn) {
  if (total == 0) return;
  if (grain == 0) grain = 1;
  const size_t maxW = lf::detail::maxParallelThreads();
  if (total <= grain || maxW <= 1) {
    fn(size_t(0), total);
    return;
  }
  std::atomic<size_t> next{0};
  std::mutex errMu;
  std::exception_ptr err;
  const size_t chunks = 1 + (total - 1) / grain;
  lf::detail::parallelFor(chunks, 1, [&](size_t, size_t, size_t) {
    try {
      while (true) {
        const size_t lo = next.fetch_add(grain, std::memory_order_relaxed);
        if (lo >= total) break;
        fn(lo, std::min(total, lo + grain));
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(errMu);
      if (!err) err = std::current_exception();
    }
  });
  if (err) std::rethrow_exception(err);
}

struct BijectiveAlignedSet {
  struct Slot {
    uint32_t tag = 0;         // non-zero upper 32 bits of 64-bit hash (1 if upper 32 bits == 0)
    uint32_t refAndFlag = 0;  // (ref << 1) | hasAlias
  };
  std::vector<Slot> slots;
  std::vector<char> aliasPool;
  std::vector<size_t> aliasOffsets;
  std::vector<uint64_t> aliasHashes;
  size_t count = 0;
  size_t mask = 0;

  static uint32_t makeTag(uint64_t h) noexcept {
    const uint32_t t = (uint32_t)(h >> 32);
    return t ? t : 1u;
  }

  void init(size_t estEntries) {
    size_t cap = 64;
    const size_t need = estEntries > (SIZE_MAX >> 2) ? (estEntries + 1) : (estEntries * 2);
    while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
    count = 0;
  }

  void rehash(const std::vector<CompactRow>& rows) {
    const size_t newCap = slots.size() * 2;
    const size_t newMask = newCap - 1;
    std::vector<Slot> next(newCap);
    for (const auto& s : slots) {
      if (!s.tag) continue;
      const uint32_t ref = s.refAndFlag >> 1;
      const uint64_t h = (s.refAndFlag & 1u) ? aliasHashes[ref] : rows[ref].codeHash;
      size_t idx = (size_t)h & newMask;
      while (next[idx].tag) idx = (idx + 1) & newMask;
      next[idx] = s;
    }
    slots.swap(next);
    mask = newMask;
  }

  void prefetchSlot(uint64_t h) const noexcept {
    prefetchWrite(&slots[(size_t)h & mask]);
  }

  // Checks membership using exact bijective code hash (if !hasAlias) or exact aligned hash (if hasAlias) + exact byte compare.
  // Returns slot index in `slots` if absent (caller must insert after validating), or SIZE_MAX if duplicate.
  size_t findOrPrepare(uint64_t h, const char* alignedData, const uint8_t* codeData, size_t len,
                       uint8_t hasAlias, bool hasInvalid, const std::vector<CompactRow>& rows, size_t width) {
    if ((count + 1) * 2 > slots.size()) rehash(rows);
    const uint32_t tag = makeTag(h);
    size_t idx = (size_t)h & mask;
    while (slots[idx].tag) {
      if (slots[idx].tag == tag && (slots[idx].refAndFlag & 1u) == hasAlias && !hasInvalid && len == width) {
        const uint32_t ref = slots[idx].refAndFlag >> 1;
        if (!hasAlias) {
          if (len == 0 || std::memcmp(rows[ref].codePtr, codeData, len) == 0) {
            return SIZE_MAX;
          }
        } else {
          const size_t off = aliasOffsets[ref];
          if (len == 0 || std::memcmp(aliasPool.data() + off, alignedData, len) == 0) {
            return SIZE_MAX;
          }
        }
      }
      idx = (idx + 1) & mask;
    }
    return idx;
  }

  void commit(size_t idx, uint64_t h, uint32_t rowIndex, const char* alignedData, size_t len, uint8_t hasAlias) {
    const uint32_t tag = makeTag(h);
    if (!hasAlias) {
      slots[idx] = {tag, rowIndex << 1};
    } else {
      const uint32_t aid = (uint32_t)aliasOffsets.size();
      aliasOffsets.push_back(aliasPool.size());
      aliasHashes.push_back(h);
      aliasPool.insert(aliasPool.end(), alignedData, alignedData + len);
      slots[idx] = {tag, (aid << 1) | 1u};
    }
    ++count;
  }
};

struct RawOccPacked {
  uint64_t labelKey = 0;
  int row = 0;
  int score = 0;
};

// Stable histogram-adaptive LSD radix sort on RawOccPacked::labelKey (preserves ascending row order on ties).
inline void sortRawOccPacked(std::vector<RawOccPacked>& v) {
  const size_t n = v.size();
  if (n <= 1) return;
  if (n <= 256) {
    std::sort(v.begin(), v.end(), [](const RawOccPacked& a, const RawOccPacked& b) {
      return a.labelKey != b.labelKey ? a.labelKey < b.labelKey : a.row < b.row;
    });
    return;
  }
  uint32_t hist[8][256]{};
  for (size_t i = 0; i < n; ++i) {
    const uint64_t k = v[i].labelKey;
    ++hist[0][(k >> 0) & 0xFFu];
    ++hist[1][(k >> 8) & 0xFFu];
    ++hist[2][(k >> 16) & 0xFFu];
    ++hist[3][(k >> 24) & 0xFFu];
    ++hist[4][(k >> 32) & 0xFFu];
    ++hist[5][(k >> 40) & 0xFFu];
    ++hist[6][(k >> 48) & 0xFFu];
    ++hist[7][(k >> 56) & 0xFFu];
  }
  int activePasses[8];
  int nPasses = 0;
  const uint64_t k0 = v[0].labelKey;
  for (int b = 0; b < 8; ++b) {
    if (hist[b][(k0 >> (b * 8)) & 0xFFu] < n) activePasses[nPasses++] = b;
  }
  if (nPasses == 0) return;

  std::vector<RawOccPacked> tmp(n);
  RawOccPacked* src = v.data();
  RawOccPacked* dst = tmp.data();
  for (int p = 0; p < nPasses; ++p) {
    const int b = activePasses[p];
    const int shift = b * 8;
    uint32_t* cnt = hist[b];
    uint32_t sum = 0;
    for (int i = 0; i < 256; ++i) {
      const uint32_t c = cnt[i];
      cnt[i] = sum;
      sum += c;
    }
    for (size_t i = 0; i < n; ++i) {
      const uint32_t byteVal = (uint32_t)((src[i].labelKey >> shift) & 0xFFu);
      dst[cnt[byteVal]++] = src[i];
    }
    std::swap(src, dst);
  }
  if (src != v.data()) v.swap(tmp);
}

struct PackedLabelTable {
  struct Slot {
    uint64_t key = 0;  // 0 = empty (valid labels are non-empty ASCII alphanumeric, so key != 0)
    uint32_t id = UINT32_MAX;
  };
  std::vector<Slot> slots;
  std::vector<uint64_t> keys;
  size_t mask = 0;

  explicit PackedLabelTable(size_t initCap = 1024) {
    size_t cap = 64;
    while (cap < initCap && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
    keys.reserve(cap / 2);
  }

  void rehash() {
    size_t newCap = slots.size() * 2;
    size_t newMask = newCap - 1;
    std::vector<Slot> next(newCap);
    for (const auto& s : slots) {
      if (!s.key) continue;
      size_t idx = (size_t)mix64(s.key) & newMask;
      while (next[idx].key) idx = (idx + 1) & newMask;
      next[idx] = s;
    }
    slots.swap(next);
    mask = newMask;
  }

  uint32_t intern(uint64_t key) {
    if ((keys.size() + 1) * 2 > slots.size()) rehash();
    size_t idx = (size_t)mix64(key) & mask;
    while (slots[idx].key) {
      if (slots[idx].key == key) return slots[idx].id;
      idx = (idx + 1) & mask;
    }
    const uint32_t id = (uint32_t)keys.size();
    keys.push_back(key);
    slots[idx] = {key, id};
    return id;
  }

  uint32_t find(uint64_t key) const noexcept {
    size_t idx = (size_t)mix64(key) & mask;
    while (slots[idx].key) {
      if (slots[idx].key == key) return slots[idx].id;
      idx = (idx + 1) & mask;
    }
    return UINT32_MAX;
  }
};

struct LabelTable {
  struct Slot {
    uint64_t hash = 0;
    uint32_t id = UINT32_MAX;
  };
  std::vector<Slot> slots;
  std::vector<std::string_view> views;
  size_t mask = 0;

  explicit LabelTable(size_t initCap = 1024) {
    size_t cap = 64;
    while (cap < initCap) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
    views.reserve(cap / 2);
  }

  void rehash() {
    size_t newCap = slots.size() * 2;
    size_t newMask = newCap - 1;
    std::vector<Slot> next(newCap);
    for (const auto& s : slots) {
      if (!s.hash) continue;
      size_t idx = (size_t)s.hash & newMask;
      while (next[idx].hash) idx = (idx + 1) & newMask;
      next[idx] = s;
    }
    slots.swap(next);
    mask = newMask;
  }

  uint32_t intern(std::string_view sv) {
    if ((views.size() + 1) * 2 > slots.size()) rehash();
    const uint64_t h = hashBytes(sv.data(), sv.size());
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h && views[slots[idx].id] == sv) return slots[idx].id;
      idx = (idx + 1) & mask;
    }
    const uint32_t id = (uint32_t)views.size();
    views.push_back(sv);
    slots[idx] = {h, id};
    return id;
  }

  uint32_t find(std::string_view sv) const {
    const uint64_t h = hashBytes(sv.data(), sv.size());
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h && views[slots[idx].id] == sv) return slots[idx].id;
      idx = (idx + 1) & mask;
    }
    return UINT32_MAX;
  }
};

struct CodeRowSet {
  struct Slot {
    uint64_t hash = 0;
    const uint8_t* ptr = nullptr;
  };
  size_t width = 0;
  std::vector<Slot> slots;
  size_t mask = 0;

  void init(size_t w, size_t maxEntries) {
    width = w;
    size_t cap = 64;
    const size_t need = maxEntries > (SIZE_MAX >> 2) ? (maxEntries + 1) : (maxEntries * 2 + 1);
    while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
  }

  void insertPtrWithHash(const uint8_t* ptr, uint64_t h) {
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h &&
          (width == 0 || std::memcmp(slots[idx].ptr, ptr, width) == 0)) {
        return;
      }
      idx = (idx + 1) & mask;
    }
    slots[idx] = {h, ptr};
  }

  bool containsWithHash(const uint8_t* ptr, uint64_t h) const noexcept {
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h &&
          (width == 0 || std::memcmp(slots[idx].ptr, ptr, width) == 0)) {
        return true;
      }
      idx = (idx + 1) & mask;
    }
    return false;
  }

  void insertPtr(const uint8_t* ptr) { insertPtrWithHash(ptr, hashBytes(ptr, width)); }
  bool contains(const uint8_t* ptr) const { return containsWithHash(ptr, hashBytes(ptr, width)); }
};

}  // namespace detail

// AlphaFold's HHblits code for an aligned column (residue_constants.HHBLITS_AA_TO_ID): B is D, Z is E, U is C, J and O are X
inline int hhblitsCode(char c) {
  const int8_t v = detail::HHBLITS_LUT[(unsigned char)c];
  if (v < 0) throw std::runtime_error(std::string("an alignment column holds '") + c + "', not a residue or '-'");
  return (int)v;
}

inline std::vector<Row> readRows(const std::string& a3m) {
  std::vector<Row> rows;
  const char* base = a3m.data();
  const size_t total = a3m.size();
  rows.reserve(std::max<size_t>(16, total / 256));
  size_t at = 0;
  while (at < total) {
    const char* nl = (const char*)std::memchr(base + at, '\n', total - at);
    size_t end = nl ? (size_t)(nl - base) : total;
    size_t start = at;
    at = end + 1;
    while (end > start && (base[end - 1] == '\r' || base[end - 1] == ' ' || base[end - 1] == '\t')) --end;
    while (start < end && (base[start] == ' ' || base[start] == '\t')) ++start;
    if (start == end || base[start] == '#') continue;
    if (base[start] == '>') {
      rows.push_back({std::string(base + start + 1, end - start - 1), "", ""});
      continue;
    }
    if (rows.empty()) throw std::runtime_error("an alignment has residues before its first '>' header");
    rows.back().text.append(base + start, end - start);
  }
#if LF_PAIRING_X86_AVX2
  const bool useAvx2 = detail::pairingHasAvx2();
#else
  const bool useAvx2 = false;
#endif
#if LF_PAIRING_X86_AVX512
  const bool useAvx512Vbmi2 = detail::pairingHasAvx512Vbmi2();
#else
  const bool useAvx512Vbmi2 = false;
#endif
  for (auto& r : rows) {
    r.aligned.resize(r.text.size());
    const size_t outLen = detail::stripInsertionsFast(r.text.data(), r.text.size(), r.aligned.data(), useAvx2, useAvx512Vbmi2);
    r.aligned.resize(outLen);
  }
  return rows;
}

// a row's label, or "" for none (the rule in the header comment)
inline std::string labelOf(const std::string& header, const std::string& key) {
  const std::string_view sv = detail::labelOfView(header, key == "taxid");
  return std::string(sv);
}

struct Paired {
  std::vector<std::string> paired, unpaired;   // one A3M a chain, each opening with the chain's query
  size_t pairs = 0;                            // paired rows, the query's aside
};

inline Paired pairBySpecies(const std::vector<std::string>& a3ms, const std::string& key) {
  if (key != "species" && key != "taxid") throw std::runtime_error("--pair-by takes species or taxid, not " + key);
  const size_t chains = a3ms.size();
  if (chains < 2) throw std::runtime_error("--pair-by pairs a complex's chains: give one --a3m a chain");
  const bool wantTaxid = (key == "taxid");
#if LF_PAIRING_X86_AVX2
  const bool useSse42 = detail::pairingHasSse42();
  const bool useAvx2 = detail::pairingHasAvx2();
#else
  const bool useSse42 = false;
  const bool useAvx2 = false;
#endif
#if LF_PAIRING_X86_AVX512
  const bool useAvx512Bw = detail::pairingHasAvx512Bw();
  const bool useAvx512Vbmi2 = detail::pairingHasAvx512Vbmi2();
#else
  const bool useAvx512Bw = false;
  const bool useAvx512Vbmi2 = false;
#endif

  struct ChunkRec {
    const char* hdrPtr = nullptr;
    uint64_t hash = 0;
    uint64_t labelKey = 0;
    size_t textOff = 0;
    size_t codeOff = 0;
    size_t aliasOff = 0;
    uint32_t hdrLen = 0;
    uint32_t textLen = 0;
    int32_t score = 0;
    uint8_t flags = 0;  // bit 0 = multiLine, bit 1 = hasAlias, bit 2 = hasLabel, bit 3 = longLabel (>8 bytes)
  };
  struct ChainChunk {
    size_t chain = 0;
    size_t start = 0;
    size_t end = 0;
    detail::RawByteSlab codeSlab;
    std::string multiArena;
    std::vector<char> aliasArena;
    std::vector<ChunkRec> recs;
    bool hasError = false;
    bool hasLongLabel = false;
  };
  struct RawOccLong {
    const char* labelPtr = nullptr;
    uint32_t labelLen = 0;
    int row = 0;
    int score = 0;
  };

  std::vector<std::vector<detail::CompactRow>> rows(chains);
  std::vector<std::string> seqTextArenas(chains);
  std::vector<detail::RawByteSlab> seqCodeSlabs(chains);
  std::vector<std::vector<ChainChunk>> chainChunks(chains);
  std::vector<std::string> queryAligned(chains);
  std::vector<size_t> widths(chains, 0);
  std::vector<std::vector<detail::RawOccPacked>> rawOcc(chains);
  std::vector<std::vector<RawOccLong>> rawOccLong(chains);
  std::vector<uint8_t> chainLongLabel(chains, 0);
  std::vector<uint8_t> chainHasAlias(chains, 0);

  // step 1: exact sequential chain parser (used for small inputs, zero-width queries, or error-precedence fallback)
  auto parseChainExact = [&](size_t c) {
    rows[c].clear();
    seqTextArenas[c].clear();
    seqCodeSlabs[c] = detail::RawByteSlab{};
    chainChunks[c].clear();
    rawOcc[c].clear();
    rawOccLong[c].clear();
    chainLongLabel[c] = 0;
    chainHasAlias[c] = 0;

    const std::string& a3m = a3ms[c];
    const char* base = a3m.data();
    const size_t total = a3m.size();

    detail::BijectiveAlignedSet seen;
    seen.init(std::max<size_t>(64, total / 384));
    rows[c].reserve(std::max<size_t>(16, total / 384));
    rawOcc[c].reserve(std::max<size_t>(16, total / 384));

    std::string alignedBuf;
    std::vector<uint8_t> codeBuf;
    std::string multiBuf;
    // Keep code pointers stable across slab growth by storing code offsets first, then resolving pointers.
    std::vector<size_t> codeOffs;
    codeOffs.reserve(std::max<size_t>(16, total / 384));

    bool hasRow = false;
    const char* curHdrPtr = nullptr;
    uint32_t curHdrLen = 0;
    size_t curTextOff = 0;
    uint32_t curTextLen = 0;
    uint8_t curTextPieces = 0;

    auto flushRow = [&]() {
      if (!hasRow) return;
      const char* txtPtr = nullptr;
      uint32_t txtLen = 0;
      const bool isMulti = (curTextPieces > 1);
      if (isMulti) {
        txtPtr = multiBuf.data();
        txtLen = (uint32_t)multiBuf.size();
      } else if (curTextPieces == 1) {
        txtPtr = base + curTextOff;
        txtLen = curTextLen;
      }

      const bool isFirst = rows[c].empty();
      const std::string_view label = isFirst ? std::string_view{} : detail::labelOfView({curHdrPtr, curHdrLen}, wantTaxid);
      const uint8_t* qCodes = (!isFirst && !label.empty() && widths[c] > 0) ? rows[c][0].codePtr : nullptr;
      int rowScore = 0;
      size_t alignedLen = 0;
      uint8_t hasAlias = 0;
      bool hasInvalid = false;
      bool usedCodeOnly = false;

      if (!isFirst && widths[c] > 0) {
        if (codeBuf.size() < widths[c]) codeBuf.resize(widths[c]);
        if (detail::decodeCodesOnlyFast(txtPtr, txtLen, widths[c], codeBuf.data(), alignedLen, useAvx2,
                                        qCodes, rowScore, useAvx512Vbmi2) &&
            alignedLen == widths[c]) {
          usedCodeOnly = true;
        }
      }
      if (!usedCodeOnly) {
        if (alignedBuf.size() < txtLen) {
          alignedBuf.resize(txtLen);
          codeBuf.resize(txtLen);
        }
        char* aDst = alignedBuf.data();
        uint8_t* cDst = codeBuf.data();
        int8_t flags = 0;
        const int8_t* lut = detail::PARSE_LUT.data();
        for (uint32_t i = 0; i < txtLen; ++i) {
          const char ch = txtPtr[i];
          const int8_t v = lut[(unsigned char)ch];
          if (v == -2) continue;
          *aDst++ = ch;
          *cDst++ = (uint8_t)(v & 31);
          flags |= v;
        }
        alignedLen = (size_t)(aDst - alignedBuf.data());
        hasAlias = (flags & 32) ? 1 : 0;
        hasInvalid = (flags < 0);
        if (qCodes && alignedLen == widths[c] && !hasInvalid) {
          rowScore = detail::countEqualBytes(qCodes, codeBuf.data(), alignedLen, useAvx2, useAvx512Bw);
        }
      }

      // Sync pointers before lookup if seqCodeSlabs grew on previous rows.
      const uint64_t h = hasAlias ? detail::hashBytesWith(alignedBuf.data(), alignedLen, useSse42)
                                  : detail::hashBytesWith(codeBuf.data(), alignedLen, useSse42);
      const size_t slotIdx = seen.findOrPrepare(h, alignedBuf.data(), codeBuf.data(), alignedLen,
                                                hasAlias, hasInvalid, rows[c], widths[c]);
      if (slotIdx == SIZE_MAX) return;

      if (isFirst) {
        widths[c] = alignedLen;
        queryAligned[c].assign(alignedBuf.data(), alignedLen);
        if (alignedLen > 0) {
          const size_t estRows = std::max<size_t>(16, total / (alignedLen + 32));
          seqCodeSlabs[c].reserve(estRows * alignedLen);
        }
      } else if (alignedLen != widths[c]) {
        throw std::runtime_error("alignment " + std::to_string(c + 1) + ": a row of " + std::to_string(alignedLen) +
                                 " columns against its query's " + std::to_string(widths[c]));
      }

      if (hasInvalid) {
        for (size_t i = 0; i < alignedLen; ++i) {
          if (detail::HHBLITS_LUT[(unsigned char)alignedBuf[i]] < 0) {
            throw std::runtime_error(std::string("an alignment column holds '") + alignedBuf[i] + "', not a residue or '-'");
          }
        }
      }

      const uint32_t rowIdx = (uint32_t)rows[c].size();
      const size_t oldCodeSize = seqCodeSlabs[c].size();
      const uint8_t* oldBase = seqCodeSlabs[c].data();
      seqCodeSlabs[c].ensureExtra(alignedLen);
      if (seqCodeSlabs[c].data() != oldBase && !rows[c].empty()) {
        uint8_t* newBase = seqCodeSlabs[c].data();
        for (size_t r = 0; r < rows[c].size(); ++r) rows[c][r].codePtr = newBase + codeOffs[r];
      }
      if (alignedLen) std::memcpy(seqCodeSlabs[c].data() + oldCodeSize, codeBuf.data(), alignedLen);
      seqCodeSlabs[c].setSize(oldCodeSize + alignedLen);
      codeOffs.push_back(oldCodeSize);

      detail::CompactRow cr;
      cr.hdrPtr = curHdrPtr;
      cr.hdrLen = curHdrLen;
      cr.codePtr = seqCodeSlabs[c].data() + oldCodeSize;
      cr.codeHash = hasAlias ? detail::hashBytesWith(cr.codePtr, alignedLen, useSse42) : h;
      if (hasAlias) chainHasAlias[c] = 1;
      if (isMulti) {
        cr.arenaChunk = -2;
        cr.textOff = seqTextArenas[c].size();
        cr.textLen = txtLen;
        seqTextArenas[c].append(txtPtr, txtLen);
      } else {
        cr.arenaChunk = -1;
        cr.textOff = curTextOff;
        cr.textLen = txtLen;
      }
      rows[c].push_back(cr);
      seen.commit(slotIdx, h, rowIdx, alignedBuf.data(), alignedLen, hasAlias);

      if (rowIdx > 0 && !label.empty()) {
        if (label.size() > 8) chainLongLabel[c] = 1;
        rawOcc[c].push_back({detail::packLabel64(label), (int)rowIdx, rowScore});
      }
    };

    size_t at = 0;
    while (at < total) {
      const char* nl = (const char*)std::memchr(base + at, '\n', total - at);
      size_t end = nl ? (size_t)(nl - base) : total;
      size_t start = at;
      at = end + 1;
      while (end > start && (base[end - 1] == '\r' || base[end - 1] == ' ' || base[end - 1] == '\t')) --end;
      while (start < end && (base[start] == ' ' || base[start] == '\t')) ++start;
      if (start == end || base[start] == '#') continue;
      if (base[start] == '>') {
        flushRow();
        hasRow = true;
        curHdrPtr = base + start + 1;
        curHdrLen = (uint32_t)(end - start - 1);
        curTextOff = 0;
        curTextLen = 0;
        curTextPieces = 0;
        multiBuf.clear();
        continue;
      }
      if (!hasRow) throw std::runtime_error("an alignment has residues before its first '>' header");
      const size_t lineOff = start;
      const uint32_t lineLen = (uint32_t)(end - start);
      if (curTextPieces == 0) {
        curTextOff = lineOff;
        curTextLen = lineLen;
        curTextPieces = 1;
      } else {
        if (curTextPieces == 1) {
          multiBuf.assign(base + curTextOff, curTextLen);
          curTextPieces = 2;
        }
        multiBuf.append(base + lineOff, lineLen);
      }
    }
    flushRow();
    if (rows[c].empty()) throw std::runtime_error("alignment " + std::to_string(c + 1) + " has no rows");
  };

  size_t totalInputBytes = 0;
  for (const auto& s : a3ms) totalInputBytes += s.size();
  const size_t maxW = lf::detail::maxParallelThreads();
  if (totalInputBytes >= 131072 && maxW > 1) {
    // Flattened record-parallel Step 1: parse row 0 of each chain first, then split ALL chains' remaining records
    // across all cores into zero-copy code slabs (zero nested parallelFor, exact sequential fallback on any error).
    std::vector<uint8_t> useSeqFallback(chains, 0);
    std::vector<uint8_t> row0HasAlias(chains, 0);
    std::vector<uint64_t> row0Hash(chains, 0);
    std::vector<detail::CompactRow> row0Rec(chains);

    const size_t targetTotalChunks = std::min<size_t>(64, std::max<size_t>(chains, maxW * 4));
    struct ChunkRef { size_t c, k; };
    std::vector<ChunkRef> allChunkRefs;
    allChunkRefs.reserve(targetTotalChunks + chains);

    for (size_t c = 0; c < chains; ++c) {
      const std::string& a3m = a3ms[c];
      const char* base = a3m.data();
      const size_t total = a3m.size();
      size_t at = 0;
      bool found0 = false;
      const char* hdr0Ptr = nullptr;
      uint32_t hdr0Len = 0;
      size_t text0Off = 0;
      uint32_t text0Len = 0;
      uint8_t pieces0 = 0;
      std::string multi0;
      size_t row0End = total;
      bool earlyErr = false;

      while (at < total) {
        const char* nl = (const char*)std::memchr(base + at, '\n', total - at);
        size_t end = nl ? (size_t)(nl - base) : total;
        size_t start = at;
        const size_t nextAt = end + 1;
        while (end > start && (base[end - 1] == '\r' || base[end - 1] == ' ' || base[end - 1] == '\t')) --end;
        while (start < end && (base[start] == ' ' || base[start] == '\t')) ++start;
        if (start == end || base[start] == '#') { at = nextAt; continue; }
        if (base[start] == '>') {
          if (found0) { row0End = at; break; }
          found0 = true;
          hdr0Ptr = base + start + 1;
          hdr0Len = (uint32_t)(end - start - 1);
          at = nextAt;
          continue;
        }
        if (!found0) { earlyErr = true; break; }
        const uint32_t lineLen = (uint32_t)(end - start);
        if (pieces0 == 0) { text0Off = start; text0Len = lineLen; pieces0 = 1; }
        else {
          if (pieces0 == 1) { multi0.assign(base + text0Off, text0Len); pieces0 = 2; }
          multi0.append(base + start, lineLen);
        }
        at = nextAt;
      }
      if (earlyErr || !found0) { useSeqFallback[c] = 1; continue; }
      const bool isMulti0 = pieces0 > 1;
      const char* txt0 = isMulti0 ? multi0.data() : (pieces0 == 1 ? base + text0Off : nullptr);
      const uint32_t tlen0 = isMulti0 ? (uint32_t)multi0.size() : (pieces0 == 1 ? text0Len : 0);
      std::string al0;
      al0.reserve(tlen0);
      seqCodeSlabs[c].reserve(tlen0);
      uint8_t* c0Dst = seqCodeSlabs[c].data();
      int8_t flags0 = 0;
      const int8_t* lut = detail::PARSE_LUT.data();
      for (uint32_t i = 0; i < tlen0; ++i) {
        const char ch = txt0[i];
        const int8_t v = lut[(unsigned char)ch];
        if (v == -2) continue;
        al0.push_back(ch);
        c0Dst[al0.size() - 1] = (uint8_t)(v & 31);
        flags0 |= v;
      }
      if (flags0 < 0 || al0.empty()) { useSeqFallback[c] = 1; continue; }
      seqCodeSlabs[c].setSize(al0.size());
      widths[c] = al0.size();
      queryAligned[c] = std::move(al0);
      row0HasAlias[c] = (flags0 & 32) ? 1 : 0;
      row0Hash[c] = row0HasAlias[c] ? detail::hashBytesWith(queryAligned[c].data(), widths[c], useSse42)
                                    : detail::hashBytesWith(seqCodeSlabs[c].data(), widths[c], useSse42);
      detail::CompactRow cr0;
      cr0.hdrPtr = hdr0Ptr;
      cr0.hdrLen = hdr0Len;
      cr0.codePtr = seqCodeSlabs[c].data();
      cr0.codeHash = row0HasAlias[c] ? detail::hashBytesWith(cr0.codePtr, widths[c], useSse42) : row0Hash[c];
      if (isMulti0) {
        cr0.arenaChunk = -2;
        cr0.textOff = seqTextArenas[c].size();
        cr0.textLen = tlen0;
        seqTextArenas[c].append(txt0, tlen0);
      } else {
        cr0.arenaChunk = -1;
        cr0.textOff = text0Off;
        cr0.textLen = tlen0;
      }
      row0Rec[c] = cr0;

      if (row0End < total) {
        const size_t rem = total - row0End;
        size_t nCh = std::max<size_t>(1, (targetTotalChunks * rem + totalInputBytes - 1) / totalInputBytes);
        nCh = std::min<size_t>(nCh, std::max<size_t>(1, rem / 65536));
        std::vector<size_t> splits;
        splits.reserve(nCh + 1);
        splits.push_back(row0End);
        for (size_t k = 1; k < nCh; ++k) {
          const size_t target = row0End + (rem * k) / nCh;
          if (target <= splits.back()) continue;
          const char* nl = (const char*)std::memchr(base + target, '\n', total - target);
          if (!nl) break;
          size_t p = (size_t)(nl - base) + 1;
          while (p < total) {
            const char* nl2 = (const char*)std::memchr(base + p, '\n', total - p);
            const size_t le = nl2 ? (size_t)(nl2 - base) : total;
            size_t s = p, e = le;
            while (e > s && (base[e - 1] == '\r' || base[e - 1] == ' ' || base[e - 1] == '\t')) --e;
            while (s < e && (base[s] == ' ' || base[s] == '\t')) ++s;
            if (s < e && base[s] == '>') {
              if (p > splits.back()) splits.push_back(p);
              break;
            }
            p = nl2 ? le + 1 : total;
          }
        }
        splits.push_back(total);
        const size_t actual = splits.size() - 1;
        chainChunks[c].resize(actual);
        for (size_t k = 0; k < actual; ++k) {
          chainChunks[c][k].chain = c;
          chainChunks[c][k].start = splits[k];
          chainChunks[c][k].end = splits[k + 1];
          allChunkRefs.push_back({c, k});
        }
      }
    }

    // Flattened parallel decode + hash + label extraction across all chunks of all chains.
    if (!allChunkRefs.empty()) {
      detail::pairingParallelFor(allChunkRefs.size(), 1, [&](size_t lo, size_t hi) {
        std::string alignedBuf;
        std::vector<uint8_t> codeTmp;
        std::string multiBuf;
        const int8_t* lut = detail::PARSE_LUT.data();
        for (size_t j = lo; j < hi; ++j) {
          ChainChunk& ch = chainChunks[allChunkRefs[j].c][allChunkRefs[j].k];
          const size_t c = ch.chain;
          const size_t width = widths[c];
          const char* base = a3ms[c].data();
          const size_t cStart = ch.start, cEnd = ch.end;
          const size_t estRows = (cEnd - cStart) / std::max<size_t>(64, width + 48) + 8;
          ch.recs.reserve(estRows);
          ch.codeSlab.reserve(estRows * width + 64);

          bool hasRow = false;
          const char* curHdrPtr = nullptr;
          uint32_t curHdrLen = 0;
          size_t curTextOff = 0;
          uint32_t curTextLen = 0;
          uint8_t curTextPieces = 0;

          const uint8_t* qCodes = row0Rec[c].codePtr;
          auto flushRec = [&]() -> bool {
            if (!hasRow) return true;
            const char* txtPtr = nullptr;
            uint32_t txtLen = 0;
            const bool isMulti = curTextPieces > 1;
            if (isMulti) {
              txtPtr = multiBuf.data();
              txtLen = (uint32_t)multiBuf.size();
            } else if (curTextPieces == 1) {
              txtPtr = base + curTextOff;
              txtLen = curTextLen;
            }
            const std::string_view label = detail::labelOfView({curHdrPtr, curHdrLen}, wantTaxid);
            const uint8_t* scoreRef = label.empty() ? nullptr : qCodes;
            int rowScore = 0;

            const size_t codeOff = ch.codeSlab.size();
            ch.codeSlab.ensureExtra(width);
            uint8_t* cDst = ch.codeSlab.data() + codeOff;
            size_t alignedLen = 0;
            uint8_t recFlags = isMulti ? 1u : 0u;
            uint64_t h = 0;
            size_t aliasOff = 0;
            if (detail::decodeCodesOnlyFast(txtPtr, txtLen, width, cDst, alignedLen, useAvx2,
                                            scoreRef, rowScore, useAvx512Vbmi2) &&
                alignedLen == width) {
              h = detail::hashBytesWith(cDst, width, useSse42);
            } else {
              if (alignedBuf.size() < txtLen) {
                alignedBuf.resize(txtLen);
                codeTmp.resize(txtLen);
              }
              char* aDst = alignedBuf.data();
              uint8_t* ctDst = codeTmp.data();
              int8_t flags = 0;
              for (uint32_t i = 0; i < txtLen; ++i) {
                const char cc = txtPtr[i];
                const int8_t v = lut[(unsigned char)cc];
                if (v == -2) continue;
                *aDst++ = cc;
                *ctDst++ = (uint8_t)(v & 31);
                flags |= v;
              }
              alignedLen = (size_t)(aDst - alignedBuf.data());
              if (alignedLen != width || flags < 0) return false;
              std::memcpy(cDst, codeTmp.data(), width);
              if (scoreRef) rowScore = detail::countEqualBytes(scoreRef, cDst, width, useAvx2, useAvx512Bw);
              if (flags & 32) {
                recFlags |= 2u;
                aliasOff = ch.aliasArena.size();
                ch.aliasArena.insert(ch.aliasArena.end(), alignedBuf.data(), alignedBuf.data() + width);
                h = detail::hashBytesWith(alignedBuf.data(), width, useSse42);
              } else {
                h = detail::hashBytesWith(cDst, width, useSse42);
              }
            }
            ch.codeSlab.setSize(codeOff + width);

            size_t finalTextOff = curTextOff;
            if (isMulti) {
              finalTextOff = ch.multiArena.size();
              ch.multiArena.append(txtPtr, txtLen);
            }
            uint64_t lKey = 0;
            if (!label.empty()) {
              recFlags |= 4u;
              lKey = detail::packLabel64(label);
              if (label.size() > 8) {
                recFlags |= 8u;
                ch.hasLongLabel = true;
              }
            }
            ch.recs.push_back(ChunkRec{curHdrPtr, h, lKey, finalTextOff, codeOff, aliasOff,
                                       curHdrLen, txtLen, (int32_t)rowScore, recFlags});
            return true;
          };

          size_t at = cStart;
          while (at < cEnd) {
            const char* nl = (const char*)std::memchr(base + at, '\n', cEnd - at);
            size_t end = nl ? (size_t)(nl - base) : cEnd;
            size_t start = at;
            at = end + 1;
            while (end > start && (base[end - 1] == '\r' || base[end - 1] == ' ' || base[end - 1] == '\t')) --end;
            while (start < end && (base[start] == ' ' || base[start] == '\t')) ++start;
            if (start == end || base[start] == '#') continue;
            if (base[start] == '>') {
              if (!flushRec()) { ch.hasError = true; break; }
              hasRow = true;
              curHdrPtr = base + start + 1;
              curHdrLen = (uint32_t)(end - start - 1);
              curTextOff = 0;
              curTextLen = 0;
              curTextPieces = 0;
              multiBuf.clear();
              continue;
            }
            if (!hasRow) { ch.hasError = true; break; }
            const uint32_t lineLen = (uint32_t)(end - start);
            if (curTextPieces == 0) {
              curTextOff = start;
              curTextLen = lineLen;
              curTextPieces = 1;
            } else {
              if (curTextPieces == 1) {
                multiBuf.assign(base + curTextOff, curTextLen);
                curTextPieces = 2;
              }
              multiBuf.append(base + start, lineLen);
            }
          }
          if (!ch.hasError && !flushRec()) ch.hasError = true;
        }
      });
    }

    for (size_t c = 0; c < chains; ++c) {
      if (!useSeqFallback[c]) {
        for (const auto& ch : chainChunks[c]) {
          if (ch.hasError) { useSeqFallback[c] = 1; break; }
          if (ch.hasLongLabel) chainLongLabel[c] = 1;
        }
      }
    }
    // Check sequential fallback chains in ascending chain order so exact exception precedence is preserved.
    for (size_t c = 0; c < chains; ++c) {
      if (useSeqFallback[c]) parseChainExact(c);
    }

    bool anyLongPre = false;
    for (uint8_t fl : chainLongLabel) if (fl) { anyLongPre = true; break; }

    // Parallel per-chain zero-copy prefetched dedup merge + radix sort (for !anyLongPre) for all clean chains.
    auto mergeChain = [&](size_t c) {
      if (useSeqFallback[c]) {
        if (!anyLongPre) detail::sortRawOccPacked(rawOcc[c]);
        return;
      }
      const size_t width = widths[c];
      size_t totalRecs = 1;
      for (const auto& ch : chainChunks[c]) totalRecs += ch.recs.size();
      detail::BijectiveAlignedSet seen;
      seen.init(totalRecs);
      rows[c].reserve(totalRecs);
      if (anyLongPre) rawOccLong[c].reserve(totalRecs);
      else rawOcc[c].reserve(totalRecs);

      // Insert row 0 first.
      const size_t s0 = seen.findOrPrepare(row0Hash[c], queryAligned[c].data(), row0Rec[c].codePtr,
                                           width, row0HasAlias[c], false, rows[c], width);
      if (row0HasAlias[c]) chainHasAlias[c] = 1;
      rows[c].push_back(row0Rec[c]);
      seen.commit(s0, row0Hash[c], 0u, queryAligned[c].data(), width, row0HasAlias[c]);

      for (size_t k = 0; k < chainChunks[c].size(); ++k) {
        const auto& ch = chainChunks[c][k];
        const uint8_t* slabBase = ch.codeSlab.data();
        const char* aliasBase = ch.aliasArena.data();
        const size_t nRecs = ch.recs.size();
        for (size_t i = 0; i < nRecs; ++i) {
          if (i + 16 < nRecs) seen.prefetchSlot(ch.recs[i + 16].hash);
          const ChunkRec& rec = ch.recs[i];
          const uint8_t hasAlias = (rec.flags & 2u) ? 1u : 0u;
          const uint8_t* cPtr = slabBase + rec.codeOff;
          const char* aPtr = hasAlias ? (aliasBase + rec.aliasOff) : nullptr;
          const size_t slotIdx = seen.findOrPrepare(rec.hash, aPtr, cPtr, width, hasAlias, false, rows[c], width);
          if (slotIdx == SIZE_MAX) continue;
          const uint32_t rowIdx = (uint32_t)rows[c].size();
          if (hasAlias) chainHasAlias[c] = 1;
          detail::CompactRow cr;
          cr.hdrPtr = rec.hdrPtr;
          cr.codePtr = cPtr;
          cr.codeHash = hasAlias ? detail::hashBytesWith(cPtr, width, useSse42) : rec.hash;
          cr.textOff = rec.textOff;
          cr.hdrLen = rec.hdrLen;
          cr.textLen = rec.textLen;
          cr.arenaChunk = (rec.flags & 1u) ? (int32_t)k : -1;
          rows[c].push_back(cr);
          seen.commit(slotIdx, rec.hash, rowIdx, aPtr, width, hasAlias);
          if (rec.flags & 4u) {
            if (anyLongPre) {
              const std::string_view sv = detail::labelOfView({rec.hdrPtr, rec.hdrLen}, wantTaxid);
              rawOccLong[c].push_back({sv.data(), (uint32_t)sv.size(), (int)rowIdx, rec.score});
            } else {
              rawOcc[c].push_back({rec.labelKey, (int)rowIdx, rec.score});
            }
          }
        }
        // Release per-chunk temporary vectors no longer needed (codeSlab & multiArena stay alive for pointers).
        std::vector<ChunkRec>().swap(chainChunks[c][k].recs);
        std::vector<char>().swap(chainChunks[c][k].aliasArena);
      }
      if (!anyLongPre) detail::sortRawOccPacked(rawOcc[c]);
    };
    detail::pairingParallelFor(chains, 1, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c) mergeChain(c);
    });
  } else {
    for (size_t c = 0; c < chains; ++c) parseChainExact(c);
    bool anyLongSeq = false;
    for (uint8_t fl : chainLongLabel) if (fl) { anyLongSeq = true; break; }
    if (!anyLongSeq) {
      for (size_t c = 0; c < chains; ++c) detail::sortRawOccPacked(rawOcc[c]);
    }
  }

  bool homomer = true;
  for (size_t c = 1; c < chains; ++c) if (queryAligned[c] != queryAligned[0]) homomer = false;
  if (homomer) throw std::runtime_error("--pair-by: every chain is the same sequence, and AlphaFold-Multimer does not pair a homomer");

  // steps 2-3: group valid labels (present on >=2 chains, <=600 per chain), in exact lexicographical label order,
  // and select the top `take` rows per chain by descending query identity (ties in ascending row order).
  bool anyLongLabel = false;
  for (uint8_t fl : chainLongLabel) if (fl) { anyLongLabel = true; break; }

  struct ValidGroup {
    uint32_t present;
    uint32_t take;
  };
  struct RowScore {
    int row;
    int score;
  };

  std::vector<ValidGroup> validGroups;
  std::vector<uint32_t> grpBeg;  // flat [numValid * chains]
  std::vector<uint32_t> grpCnt;  // flat [numValid * chains]
  std::vector<std::vector<RowScore>> longCsr;  // used only if anyLongLabel == true
  std::vector<size_t> spanPairs(chains + 1, 0);
  spanPairs[chains] = 1;  // query pair

  if (!anyLongLabel) {
    // Linear K-way merge across pre-sorted rawOcc[c]: zero hash table, zero counts matrix, zero CSR scatter,
    // and validGroups are emitted directly in exact ascending labelKey (lexicographical) order.
    std::vector<size_t> pos(chains, 0);
    std::vector<size_t> activeChains;
    activeChains.reserve(chains);
    for (size_t c = 0; c < chains; ++c) {
      if (!rawOcc[c].empty()) activeChains.push_back(c);
    }
    size_t minNonEmpty = SIZE_MAX;
    for (size_t c : activeChains) minNonEmpty = std::min(minNonEmpty, rawOcc[c].size());
    if (minNonEmpty != SIZE_MAX) {
      validGroups.reserve(minNonEmpty);
      grpBeg.reserve(minNonEmpty * chains);
      grpCnt.reserve(minNonEmpty * chains);
    }
    std::vector<uint32_t> curBeg(chains, 0);
    std::vector<uint32_t> curCnt(chains, 0);

    while (activeChains.size() >= 2) {
      uint64_t minKey = UINT64_MAX;
      for (size_t c : activeChains) {
        const uint64_t k = rawOcc[c][pos[c]].labelKey;
        if (k < minKey) minKey = k;
      }
      uint32_t present = 0;
      uint32_t take = 600;
      bool tooMany = false;
      std::fill(curBeg.begin(), curBeg.end(), 0u);
      std::fill(curCnt.begin(), curCnt.end(), 0u);
      for (size_t i = 0; i < activeChains.size();) {
        const size_t c = activeChains[i];
        const auto& v = rawOcc[c];
        size_t p = pos[c];
        if (v[p].labelKey == minKey) {
          const size_t beg = p;
          const size_t sz = v.size();
          do { ++p; } while (p < sz && v[p].labelKey == minKey);
          const uint32_t cnt = (uint32_t)(p - beg);
          pos[c] = p;
          curBeg[c] = (uint32_t)beg;
          curCnt[c] = cnt;
          ++present;
          if (cnt > 600) tooMany = true;
          else if (cnt < take) take = cnt;
          if (p == sz) {
            activeChains[i] = activeChains.back();
            activeChains.pop_back();
            continue;
          }
        }
        ++i;
      }
      if (present > 1 && !tooMany) {
        validGroups.push_back({present, take});
        grpBeg.insert(grpBeg.end(), curBeg.begin(), curBeg.end());
        grpCnt.insert(grpCnt.end(), curCnt.begin(), curCnt.end());
        spanPairs[present] += take;
      }
    }

    // Parallel in-place selection on precomputed scores inside rawOcc[c] (zero codePtr reads!).
    const size_t numValid = validGroups.size();
    auto selectChain = [&](size_t c) {
      auto& v = rawOcc[c];
      auto cmp = [](const detail::RawOccPacked& a, const detail::RawOccPacked& b) {
        return a.score != b.score ? a.score > b.score : a.row < b.row;
      };
      for (size_t vid = 0; vid < numValid; ++vid) {
        const uint32_t len = grpCnt[vid * chains + c];
        if (len <= 1) continue;
        const uint32_t beg = grpBeg[vid * chains + c];
        const uint32_t tk = validGroups[vid].take;
        if (tk == 1) {
          // Single linear argmax: rawOcc[c][beg..beg+len) is in ascending row order, so strict '>' breaks ties exact.
          size_t bestIdx = beg;
          int bestScore = v[beg].score;
          for (size_t i = beg + 1, e = beg + len; i < e; ++i) {
            if (v[i].score > bestScore) { bestScore = v[i].score; bestIdx = i; }
          }
          if (bestIdx != beg) v[beg] = v[bestIdx];
        } else if (len == 2) {
          if (v[beg + 1].score > v[beg].score) std::swap(v[beg], v[beg + 1]);
        } else if (tk < len) {
          std::partial_sort(v.begin() + (ptrdiff_t)beg, v.begin() + (ptrdiff_t)(beg + tk),
                            v.begin() + (ptrdiff_t)(beg + len), cmp);
        } else {
          std::sort(v.begin() + (ptrdiff_t)beg, v.begin() + (ptrdiff_t)(beg + len), cmp);
        }
      }
    };
    if (numValid >= 64 && maxW > 1) {
      detail::pairingParallelFor(chains, 1, [&](size_t lo, size_t hi) {
        for (size_t c = lo; c < hi; ++c) selectChain(c);
      });
    } else {
      for (size_t c = 0; c < chains; ++c) selectChain(c);
    }
  } else {
    // Fallback for >8-byte labels (rare 9+ digit taxids): LabelTable + precomputed scores.
    struct OccLong { uint32_t lid; int row; int score; };
    std::vector<std::vector<OccLong>> occ(chains);
    detail::LabelTable labelTable(1024);
    for (size_t c = 0; c < chains; ++c) {
      if (rawOccLong[c].empty() && !rawOcc[c].empty()) {
        rawOccLong[c].reserve(rawOcc[c].size());
        for (const auto& ro : rawOcc[c]) {
          const auto& cr = rows[c][(size_t)ro.row];
          const std::string_view sv = detail::labelOfView({cr.hdrPtr, cr.hdrLen}, wantTaxid);
          rawOccLong[c].push_back({sv.data(), (uint32_t)sv.size(), ro.row, ro.score});
        }
      }
      occ[c].reserve(rawOccLong[c].size());
      const bool lastChain = (c + 1 == chains);
      for (const auto& ro : rawOccLong[c]) {
        const std::string_view sv(ro.labelPtr, ro.labelLen);
        const uint32_t lid = lastChain ? labelTable.find(sv) : labelTable.intern(sv);
        if (lid == UINT32_MAX) continue;
        occ[c].push_back({lid, ro.row, ro.score});
      }
      std::vector<RawOccLong>().swap(rawOccLong[c]);
    }
    const size_t numLabels = labelTable.views.size();
    std::vector<uint32_t> counts(numLabels * chains, 0);
    for (size_t c = 0; c < chains; ++c) {
      for (const auto& o : occ[c]) ++counts[(size_t)o.lid * chains + c];
    }
    std::vector<uint32_t> validLids;
    validLids.reserve(numLabels);
    for (uint32_t lid = 0; lid < numLabels; ++lid) {
      size_t present = 0;
      bool tooMany = false;
      const uint32_t* rc = counts.data() + (size_t)lid * chains;
      for (size_t c = 0; c < chains; ++c) {
        if (rc[c] == 0) continue;
        ++present;
        if (rc[c] > 600) { tooMany = true; break; }
      }
      if (present > 1 && !tooMany) validLids.push_back(lid);
    }
    std::sort(validLids.begin(), validLids.end(),
              [&](uint32_t a, uint32_t b) { return labelTable.views[a] < labelTable.views[b]; });

    const size_t numValid = validLids.size();
    std::vector<uint32_t> lidToVid(numLabels, UINT32_MAX);
    validGroups.resize(numValid);
    grpBeg.assign(numValid * chains, 0);
    grpCnt.assign(numValid * chains, 0);
    for (size_t vid = 0; vid < numValid; ++vid) {
      const uint32_t lid = validLids[vid];
      lidToVid[lid] = (uint32_t)vid;
      uint32_t present = 0, tk = 600;
      const uint32_t* rc = counts.data() + (size_t)lid * chains;
      for (size_t c = 0; c < chains; ++c) {
        grpCnt[vid * chains + c] = rc[c];
        if (rc[c] > 0) { ++present; if (rc[c] < tk) tk = rc[c]; }
      }
      validGroups[vid] = {present, tk};
      spanPairs[present] += tk;
    }
    longCsr.resize(chains);
    for (size_t c = 0; c < chains; ++c) {
      std::vector<uint32_t> cursor(numValid);
      uint32_t sum = 0;
      for (size_t vid = 0; vid < numValid; ++vid) {
        grpBeg[vid * chains + c] = sum;
        cursor[vid] = sum;
        sum += grpCnt[vid * chains + c];
      }
      longCsr[c].resize(sum);
      for (const auto& o : occ[c]) {
        const uint32_t vid = lidToVid[o.lid];
        if (vid != UINT32_MAX) longCsr[c][cursor[vid]++] = {o.row, o.score};
      }
      std::vector<OccLong>().swap(occ[c]);
      auto& v = longCsr[c];
      auto cmp = [](const RowScore& a, const RowScore& b) {
        return a.score != b.score ? a.score > b.score : a.row < b.row;
      };
      for (size_t vid = 0; vid < numValid; ++vid) {
        const uint32_t len = grpCnt[vid * chains + c];
        if (len <= 1) continue;
        const uint32_t beg = grpBeg[vid * chains + c];
        const uint32_t tk = validGroups[vid].take;
        if (tk == 1) {
          size_t bestIdx = beg;
          int bestScore = v[beg].score;
          for (size_t i = beg + 1, e = beg + len; i < e; ++i) {
            if (v[i].score > bestScore) { bestScore = v[i].score; bestIdx = i; }
          }
          if (bestIdx != beg) v[beg] = v[bestIdx];
        } else if (tk < len) {
          std::partial_sort(v.begin() + (ptrdiff_t)beg, v.begin() + (ptrdiff_t)(beg + tk),
                            v.begin() + (ptrdiff_t)(beg + len), cmp);
        } else {
          std::sort(v.begin() + (ptrdiff_t)beg, v.begin() + (ptrdiff_t)(beg + len), cmp);
        }
      }
    }
  }

  // step 4: most chains first, then by |product of row numbers| (ties in the order made), cropped to 1024.
  // Because step 5 only needs the unordered set of all paired rows (handled directly from validGroups in emitChain),
  // we skip materializing & sorting spans strictly below the 1024 crop cutoff and partial_sort the boundary span.
  size_t totalPairs = 0;
  for (size_t s = 2; s <= chains; ++s) totalPairs += spanPairs[s];
  const size_t croppedPairs = std::min(totalPairs, (size_t)1024);

  size_t minNeededSpan = 2;
  {
    size_t acc = 0;
    for (size_t s = chains; s >= 2; --s) {
      acc += spanPairs[s];
      if (acc >= croppedPairs) { minNeededSpan = s; break; }
    }
  }

  std::vector<std::vector<int>> bySpan(chains + 1);
  for (size_t s = minNeededSpan; s <= chains; ++s) bySpan[s].reserve(spanPairs[s] * chains);
  bySpan[chains].resize(chains, 0);  // the query's pair

  const size_t numValid = validGroups.size();
  for (size_t vid = 0; vid < numValid; ++vid) {
    const uint32_t present = validGroups[vid].present;
    if (present < minNeededSpan) continue;
    const uint32_t take = validGroups[vid].take;
    auto& bucket = bySpan[present];
    const size_t oldSz = bucket.size();
    bucket.resize(oldSz + (size_t)take * chains, -1);
    const uint32_t* bRow = grpBeg.data() + vid * chains;
    const uint32_t* cRow = grpCnt.data() + vid * chains;
    for (size_t c = 0; c < chains; ++c) {
      if (cRow[c] == 0) continue;
      const uint32_t beg = bRow[c];
      if (!anyLongLabel) {
        const auto* src = rawOcc[c].data() + beg;
        for (uint32_t i = 0; i < take; ++i) bucket[oldSz + (size_t)i * chains + c] = src[i].row;
      } else {
        const auto* src = longCsr[c].data() + beg;
        for (uint32_t i = 0; i < take; ++i) bucket[oldSz + (size_t)i * chains + c] = src[i].row;
      }
    }
  }

  std::vector<int> cropped;
  cropped.reserve(croppedPairs * chains);
  struct ProdIdx {
    long long prod;
    uint32_t idx;
  };
  std::vector<ProdIdx> pi;
  for (size_t s = chains; s >= minNeededSpan && cropped.size() < croppedPairs * chains; --s) {
    const auto& list = bySpan[s];
    const size_t n = list.size() / chains;
    if (n == 0) continue;
    pi.resize(n);
    for (size_t i = 0; i < n; ++i) {
      // (numpy's int64 product and abs: a product past 2^63 wraps, as np.prod's does, and abs leaves INT64_MIN negative)
      uint64_t p = 1;
      const int* rowPtr = list.data() + i * chains;
      for (size_t c = 0; c < chains; ++c) p *= (uint64_t)(int64_t)rowPtr[c];
      const long long v = (long long)p;
      pi[i] = {v < 0 && v != LLONG_MIN ? -v : v, (uint32_t)i};
    }
    const size_t remaining = croppedPairs - cropped.size() / chains;
    const size_t need = std::min(n, remaining);
    auto cmp = [](const ProdIdx& a, const ProdIdx& b) {
      return a.prod != b.prod ? a.prod < b.prod : a.idx < b.idx;
    };
    if (need < n) std::partial_sort(pi.begin(), pi.begin() + (ptrdiff_t)need, pi.end(), cmp);
    else std::sort(pi.begin(), pi.end(), cmp);
    for (size_t k = 0; k < need; ++k) {
      const int* rowPtr = list.data() + (size_t)pi[k].idx * chains;
      cropped.insert(cropped.end(), rowPtr, rowPtr + chains);
    }
  }

  Paired out;
  out.pairs = croppedPairs - 1;
  out.paired.resize(chains);
  out.unpaired.resize(chains);

  auto emitChain = [&](size_t c) {
    const size_t width = widths[c];
    const char* a3mBase = a3ms[c].data();
    const size_t a3mSize = a3ms[c].size();
    const char* seqArenaBase = seqTextArenas[c].data();
    const size_t nRows = rows[c].size();

    auto rowTextPtr = [&](const detail::CompactRow& cr) -> const char* {
      if (cr.arenaChunk == -1) return a3mBase + cr.textOff;
      if (cr.arenaChunk == -2) return seqArenaBase + cr.textOff;
      return chainChunks[c][(size_t)cr.arenaChunk].multiArena.data() + cr.textOff;
    };

    auto writeRow = [&](char*& dst, const detail::CompactRow& cr) noexcept {
      if (cr.arenaChunk == -1 && cr.hdrPtr > a3mBase && cr.hdrPtr[-1] == '>' &&
          cr.hdrPtr + cr.hdrLen + 1 == a3mBase + cr.textOff && cr.hdrPtr[cr.hdrLen] == '\n' &&
          cr.textOff + cr.textLen < a3mSize && a3mBase[cr.textOff + cr.textLen] == '\n') {
        const size_t recBytes = (size_t)cr.hdrLen + (size_t)cr.textLen + 3;
        std::memcpy(dst, cr.hdrPtr - 1, recBytes);
        dst += recBytes;
        return;
      }
      *dst++ = '>';
      if (cr.hdrLen) { std::memcpy(dst, cr.hdrPtr, cr.hdrLen); dst += cr.hdrLen; }
      *dst++ = '\n';
      if (cr.textLen) { std::memcpy(dst, rowTextPtr(cr), cr.textLen); dst += cr.textLen; }
      *dst++ = '\n';
    };

    // Zero-alias bijection bypass: when no row in chain `c` contains an aliased residue (B/Z/U/J/O),
    // HHblits codes are strictly injective on kept step-1 deduplicated rows, so no non-paired row can ever
    // equal a paired row's codes (all-gap paired rows are still checked via `hasAllGapPaired`).
    const bool needCodeSet = chainHasAlias[c] != 0;
    std::vector<uint8_t> isPairedRow(nRows, 0);
    detail::CodeRowSet pairedCodes;
    if (needCodeSet) pairedCodes.init(width, totalPairs);
    bool hasAllGapPaired = false;

    // Mark query row 0 + every row paired across all uncropped validGroups (exact step-5 pre-crop semantics).
    isPairedRow[0] = 1;
    if (needCodeSet) pairedCodes.insertPtrWithHash(rows[c][0].codePtr, rows[c][0].codeHash);
    for (size_t vid = 0; vid < numValid; ++vid) {
      const uint32_t cnt = grpCnt[vid * chains + c];
      if (cnt == 0) {
        hasAllGapPaired = true;
      } else {
        const uint32_t beg = grpBeg[vid * chains + c];
        const uint32_t tk = validGroups[vid].take;
        if (!anyLongLabel) {
          const auto* src = rawOcc[c].data() + beg;
          for (uint32_t i = 0; i < tk; ++i) {
            const size_t r = (size_t)src[i].row;
            if (!isPairedRow[r]) {
              isPairedRow[r] = 1;
              if (needCodeSet) pairedCodes.insertPtrWithHash(rows[c][r].codePtr, rows[c][r].codeHash);
            }
          }
        } else {
          const auto* src = longCsr[c].data() + beg;
          for (uint32_t i = 0; i < tk; ++i) {
            const size_t r = (size_t)src[i].row;
            if (!isPairedRow[r]) {
              isPairedRow[r] = 1;
              if (needCodeSet) pairedCodes.insertPtrWithHash(rows[c][r].codePtr, rows[c][r].codeHash);
            }
          }
        }
      }
    }

    size_t nonGap = 0;
    size_t pairedBytes = 0;
    const size_t gapRowBytes = 5 + width + 1;
    for (size_t p = 0; p < croppedPairs; ++p) {
      const int r = cropped[p * chains + c];
      if (r < 0) {
        pairedBytes += gapRowBytes;
      } else {
        ++nonGap;
        pairedBytes += 1 + rows[c][(size_t)r].hdrLen + 1 + rows[c][(size_t)r].textLen + 1;
      }
    }
    std::string& paired = out.paired[c];
    paired.resize(pairedBytes);
    std::string gapLine;
    if (nonGap < croppedPairs) {
      gapLine.resize(gapRowBytes);
      std::memcpy(gapLine.data(), ">gap\n", 5);
      std::memset(gapLine.data() + 5, '-', width);
      gapLine[5 + width] = '\n';
    }
    char* pDst = paired.data();
    for (size_t p = 0; p < croppedPairs; ++p) {
      const int r = cropped[p * chains + c];
      if (r < 0) {
        std::memcpy(pDst, gapLine.data(), gapRowBytes);
        pDst += gapRowBytes;
      } else {
        writeRow(pDst, rows[c][(size_t)r]);
      }
    }

    // step 5
    const size_t room = nonGap >= 2048 ? 0 : 2048 - nonGap;
    std::vector<size_t> keepUnpaired;
    keepUnpaired.reserve(std::min(room, nRows));
    size_t unpairedBytes = 1 + rows[c][0].hdrLen + 1 + rows[c][0].textLen + 1;
    for (size_t r = 0; r < nRows && keepUnpaired.size() < room; ++r) {
      if (isPairedRow[r]) continue;
      const uint8_t* ptr = rows[c][r].codePtr;
      if (hasAllGapPaired && detail::allGapCodes21(ptr, width, useAvx2, useAvx512Bw)) continue;
      if (needCodeSet && pairedCodes.containsWithHash(ptr, rows[c][r].codeHash)) continue;
      keepUnpaired.push_back(r);
      unpairedBytes += 1 + rows[c][r].hdrLen + 1 + rows[c][r].textLen + 1;
    }

    std::string& unpaired = out.unpaired[c];
    unpaired.resize(unpairedBytes);
    char* uDst = unpaired.data();
    writeRow(uDst, rows[c][0]);
    for (size_t r : keepUnpaired) {
      writeRow(uDst, rows[c][r]);
    }
  };
  if (totalInputBytes >= 131072 && maxW > 1) {
    detail::pairingParallelFor(chains, 1, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c) emitChain(c);
    });
  } else {
    for (size_t c = 0; c < chains; ++c) emitChain(c);
  }
  return out;
}

}  // namespace lf::pairing
