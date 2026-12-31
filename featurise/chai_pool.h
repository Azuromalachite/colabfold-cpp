// chai-1's MSA rows as genuine chai-lab 0.6.1 assembles them, row for row - not AlphaFold 3's pool with chai's
// features over it, which is what af3-any-model's _chai_msa (chai_msa.h's first version) reads, and which on CASP17
// 9oeg read 16,383 rows (7,964 species-paired, then every unpaired row, the paired ones' duplicates included) where
// chai-lab reads 11,237 (lDDT 0.45 against chai-lab's 0.58 on the identical alignments).
//
// From a per-chain table (the a3m route, chai_lab/data/parsing/msas/aligned_pqt.py merge_a3m_in_directory: the
// file's first record the query, the rest one database - uniref90 - and no pairing key; or the ColabFold-server
// route, chai_lab/data/dataset/msas/colabfold.py: the paired rows keyed by their index, then the unpaired rows not
// among them, the database by the header), chai-lab:
//   - groupby(source_database).head(quota - 1) - the groups in SORTED name order - and then sort_values by the
//     database's priority, which is numpy's argsort(kind="quicksort"): an introsort, NOT stable, so the rows of one
//     database come out permuted, deterministically (npArgsortQuick below, checked against numpy on x86 and aarch64);
//   - pairs (pair_and_merge_msas) on the (key, edit-distance rank) every chain of depth > 1 has, at most 8,192, puts
//     them first, the rest in order, cuts each chain at 16,384 rows, pads to the deepest and joins over the tokens;
//   - drops the joined rows that repeat one before them (drop_duplicates over the tokens).
// The profile is over each chain's own rows after the quota, deduplicated (load.py profile_msa). Every cell keeps its
// database and its pairing key: MSADataSource is 4 (none) on a masked cell or the query, and IsPairedMSA is a cell
// whose key is the row's first token's, on a live cell with a key. 🔴 NO JAVASCRIPT TWIN YET: LocalFold's page
// (shared/af3/featurise/chai-msa.js) still builds AF3's pool for chai-1, so the two featurisers part here.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "featurise.h"
#include "simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_CHAI_X86_AVX2
#define LF_CHAI_X86_AVX2 0
#elif !defined(LF_CHAI_X86_AVX2)
#define LF_CHAI_X86_AVX2 1
#endif
#if !LF_CHAI_X86_AVX2 || !LF_SIMD_X86_AVX512_CAPABLE
#undef LF_CHAI_X86_AVX512
#define LF_CHAI_X86_AVX512 0
#elif !defined(LF_CHAI_X86_AVX512)
#define LF_CHAI_X86_AVX512 1
#endif
#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_CHAI_X86_SSE42
#define LF_CHAI_X86_SSE42 0
#elif !defined(LF_CHAI_X86_SSE42)
#define LF_CHAI_X86_SSE42 1
#endif
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#ifndef LF_CHAI_ARM_NEON
#define LF_CHAI_ARM_NEON 1
#endif
#else
#undef LF_CHAI_ARM_NEON
#define LF_CHAI_ARM_NEON 0
#endif
#if (LF_CHAI_X86_AVX2 || LF_CHAI_X86_AVX512 || LF_CHAI_X86_SSE42) && !defined(__CUDACC__)
#include <immintrin.h>
#endif
#if LF_CHAI_ARM_NEON
#include <arm_neon.h>
#if !(defined(__ARM_FEATURE_CRC32) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && \
      defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#undef LF_CHAI_ARM_CRC32
#define LF_CHAI_ARM_CRC32 0
#elif !defined(LF_CHAI_ARM_CRC32)
#define LF_CHAI_ARM_CRC32 1
#endif
#if LF_CHAI_ARM_CRC32
#include <arm_acle.h>
#endif
#else
#undef LF_CHAI_ARM_CRC32
#define LF_CHAI_ARM_CRC32 0
#endif

namespace lf {

struct ChaiTableRow { std::string seq, source, key; };

namespace chai_detail {

inline uint64_t hashU64(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

#if LF_CHAI_X86_SSE42 && !defined(__CUDACC__)
inline bool chaiHasSse42() noexcept { return lf::detail::hasSse42(); }

__attribute__((target("sse4.2")))
inline uint64_t hashBytesCrc32(const uint8_t* p, size_t n) noexcept {
  constexpr uint64_t K0 = 0x9e3779b97f4a7c15ULL;
  constexpr uint64_t K1 = 0xbf58476d1ce4e5b9ULL;
  constexpr uint64_t K2 = 0x94d049bb133111ebULL;
  constexpr uint64_t K3 = 0xd6e8feb86659fd93ULL;
  uint64_t h0 = K0 ^ (uint64_t)n * K1;
  if (n >= 32) {
    uint64_t h1 = K1 ^ (uint64_t)n * K2;
    uint64_t h2 = K2 ^ (uint64_t)n * K3;
    uint64_t h3 = K3 ^ (uint64_t)n * K0;
    while (n >= 32) {
      uint64_t w0, w1, w2, w3;
      std::memcpy(&w0, p, 8);
      std::memcpy(&w1, p + 8, 8);
      std::memcpy(&w2, p + 16, 8);
      std::memcpy(&w3, p + 24, 8);
      h0 = _mm_crc32_u64(h0, w0);
      h1 = _mm_crc32_u64(h1, w1);
      h2 = _mm_crc32_u64(h2, w2);
      h3 = _mm_crc32_u64(h3, w3);
      p += 32;
      n -= 32;
    }
    h0 = (h0 ^ (h1 << 32)) * K1 ^ (h2 ^ (h3 << 32)) * K2;
    h0 ^= h0 >> 32;       // (a CRC step reads the low half alone: h1 and h3 are in the high one)
  }
  while (n >= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h0 = _mm_crc32_u64(h0, w);
    p += 8;
    n -= 8;
  }
  if (n > 0) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, n);
    h0 = _mm_crc32_u64(h0, tail);
  }
  return hashU64(h0);
}
#endif

#if LF_CHAI_ARM_CRC32
inline uint64_t hashBytesArmCrc32(const uint8_t* p, size_t n) noexcept {
  constexpr uint64_t K0 = 0x9e3779b97f4a7c15ULL;
  constexpr uint64_t K1 = 0xbf58476d1ce4e5b9ULL;
  constexpr uint64_t K2 = 0x94d049bb133111ebULL;
  constexpr uint64_t K3 = 0xd6e8feb86659fd93ULL;
  uint32_t h0 = (uint32_t)(K0 ^ (uint64_t)n * K1);
  if (n >= 32) {
    uint32_t h1 = (uint32_t)(K1 ^ (uint64_t)n * K2);
    uint32_t h2 = (uint32_t)(K2 ^ (uint64_t)n * K3);
    uint32_t h3 = (uint32_t)(K3 ^ (uint64_t)n * K0);
    while (n >= 32) {
      uint64_t w0, w1, w2, w3;
      std::memcpy(&w0, p, 8);
      std::memcpy(&w1, p + 8, 8);
      std::memcpy(&w2, p + 16, 8);
      std::memcpy(&w3, p + 24, 8);
      h0 = __crc32cd(h0, w0);
      h1 = __crc32cd(h1, w1);
      h2 = __crc32cd(h2, w2);
      h3 = __crc32cd(h3, w3);
      p += 32;
      n -= 32;
    }
    uint64_t combined = ((uint64_t)h0 | ((uint64_t)h1 << 32)) * K1 ^
                        ((uint64_t)h2 | ((uint64_t)h3 << 32)) * K2;
    h0 = (uint32_t)(combined ^ (combined >> 32));
  }
  while (n >= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h0 = __crc32cd(h0, w);
    p += 8;
    n -= 8;
  }
  if (n > 0) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, n);
    h0 = __crc32cd(h0, tail);
  }
  return hashU64((uint64_t)h0 ^ ((uint64_t)n * K3));
}
#endif

inline uint64_t hashBytesWith(const uint8_t* p, size_t n, bool useSse42) noexcept {
#if LF_CHAI_X86_SSE42 && !defined(__CUDACC__)
  if (useSse42) return hashBytesCrc32(p, n);
#elif LF_CHAI_ARM_CRC32
  (void)useSse42;
  return hashBytesArmCrc32(p, n);
#else
  (void)useSse42;
#endif
  constexpr uint64_t K0 = 0x9e3779b97f4a7c15ULL;
  constexpr uint64_t K1 = 0xbf58476d1ce4e5b9ULL;
  constexpr uint64_t K2 = 0x94d049bb133111ebULL;
  constexpr uint64_t K3 = 0xd6e8feb86659fd93ULL;
  if (n >= 32) {
    uint64_t h0 = K0 ^ (uint64_t)n * K1;
    uint64_t h1 = K1 ^ (uint64_t)n * K2;
    uint64_t h2 = K2 ^ (uint64_t)n * K3;
    uint64_t h3 = K3 ^ (uint64_t)n * K0;
    while (n >= 32) {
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
      n -= 32;
    }
    uint64_t h = hashU64(h0 ^ ((h1 >> 17) | (h1 << 47))) ^ hashU64(h2 ^ ((h3 >> 23) | (h3 << 41)));
    while (n >= 8) {
      uint64_t w;
      std::memcpy(&w, p, 8);
      h = (h ^ w) * K2;
      h ^= h >> 31;
      p += 8;
      n -= 8;
    }
    if (n > 0) {
      uint64_t tail = 0;
      std::memcpy(&tail, p, n);
      h = (h ^ tail) * K1;
    }
    return hashU64(h);
  }
  uint64_t h = K0 ^ (uint64_t)n * K1;
  while (n >= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h = (h ^ w) * K2;
    h ^= h >> 31;
    p += 8;
    n -= 8;
  }
  if (n > 0) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, n);
    h = (h ^ tail) * K1;
  }
  return hashU64(h);
}

inline uint64_t hashBytes(const uint8_t* p, size_t n) noexcept {
#if LF_CHAI_X86_SSE42 && !defined(__CUDACC__)
  const bool useSse42 = chaiHasSse42();
#else
  const bool useSse42 = false;
#endif
  return hashBytesWith(p, n, useSse42);
}

inline int chaiCtz32(uint32_t mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(mask);
#else
  int n = 0;
  while ((mask & 1u) == 0u) { mask >>= 1; ++n; }
  return n;
#endif
}

inline int chaiClz32(uint32_t mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_clz(mask);
#else
  int n = 0;
  while ((mask & 0x80000000u) == 0u) { mask <<= 1; ++n; }
  return n;
#endif
}

inline int chaiPopcnt32(uint32_t mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcount(mask);
#else
  mask = mask - ((mask >> 1) & 0x55555555u);
  mask = (mask & 0x33333333u) + ((mask >> 2) & 0x33333333u);
  return (int)((((mask + (mask >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
#endif
}

inline constexpr const std::array<uint64_t, 256>& CHAI_COMPACT8_LUT = lf::detail::COMPACT8_LUT;
inline constexpr const std::array<uint8_t, 256>& CHAI_POPCNT8_LUT = lf::detail::POPCNT8_LUT;

inline void chaiPrefetchWrite(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 1, 1);
#else
  (void)p;
#endif
}

inline uint64_t packUkey(int first, int second) {
  return ((uint64_t)(uint32_t)first << 32) | (uint32_t)second;
}

struct FlatU64IntMap {
  struct Slot { uint64_t key; int val; uint8_t used; };
  std::vector<Slot> slots;
  size_t mask = 0;
  size_t count = 0;

  void init(size_t expected) {
    size_t cap = 8;
    const size_t need = expected > (SIZE_MAX >> 2) ? (expected + 1) : std::max<size_t>(8, expected * 2);
    while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    slots.assign(cap, {0, 0, 0});
    mask = cap - 1;
    count = 0;
  }

  void rehash(size_t newCap) {
    std::vector<Slot> old = std::move(slots);
    slots.assign(newCap, {0, 0, 0});
    mask = newCap - 1;
    for (const auto& s : old) {
      if (!s.used) continue;
      size_t idx = (size_t)hashU64(s.key) & mask;
      while (slots[idx].used) idx = (idx + 1) & mask;
      slots[idx] = s;
    }
  }

  // Returns {pointer to value, inserted}
  std::pair<int*, bool> emplace(uint64_t key, int initVal) {
    if (slots.empty()) init(8);
    if ((count + 1) * 2 > slots.size()) rehash(slots.size() * 2);
    size_t idx = (size_t)hashU64(key) & mask;
    while (slots[idx].used) {
      if (slots[idx].key == key) return {&slots[idx].val, false};
      idx = (idx + 1) & mask;
    }
    slots[idx] = {key, initVal, 1};
    ++count;
    return {&slots[idx].val, true};
  }

  int findOr(uint64_t key, int fallback) const {
    if (slots.empty()) return fallback;
    size_t idx = (size_t)hashU64(key) & mask;
    while (slots[idx].used) {
      if (slots[idx].key == key) return slots[idx].val;
      idx = (idx + 1) & mask;
    }
    return fallback;
  }
};

struct FlatByteRowSet {
  struct Slot { uint64_t hash; int row; };
  std::vector<Slot> slots;
  size_t mask = 0;
  const uint8_t* base = nullptr;
  size_t width = 0;

  void init(const uint8_t* b, size_t w, size_t expectedRows) {
    base = b;
    width = w;
    size_t cap = 8;
    const size_t need = expectedRows > (SIZE_MAX >> 2) ? (expectedRows + 1) : std::max<size_t>(8, expectedRows * 2);
    while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    slots.assign(cap, {0, -1});
    mask = cap - 1;
  }

  void prefetchSlot(uint64_t h) const noexcept {
    chaiPrefetchWrite(&slots[(size_t)h & mask]);
  }

  bool insertWithHash(int r, uint64_t h) {
    const uint8_t* p = width ? (base + (size_t)r * width) : nullptr;
    size_t idx = (size_t)h & mask;
    while (slots[idx].row >= 0) {
      if (slots[idx].hash == h) {
        if (width == 0 || std::memcmp(base + (size_t)slots[idx].row * width, p, width) == 0)
          return false;
      }
      idx = (idx + 1) & mask;
    }
    slots[idx] = {h, r};
    return true;
  }

  bool insert(int r) {
    const uint8_t* p = width ? (base + (size_t)r * width) : nullptr;
    return insertWithHash(r, hashBytes(p, width));
  }
};

struct FlatStrSet {
  struct Slot { uint64_t hash; size_t idx; uint8_t used; };
  std::vector<Slot> slots;
  size_t mask = 0;
  size_t count = 0;

  void init(size_t expected) {
    size_t cap = 8;
    const size_t need = expected > (SIZE_MAX >> 2) ? (expected + 1) : std::max<size_t>(8, expected * 2);
    while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    slots.assign(cap, {0, 0, 0});
    mask = cap - 1;
    count = 0;
  }

  void prefetchSlot(uint64_t h) const noexcept {
    if (!slots.empty()) chaiPrefetchWrite(&slots[(size_t)h & mask]);
  }

  template <typename GetSv>
  void insertViewWithHash(GetSv&& getSv, size_t idx, uint64_t h) {
    if (slots.empty()) init(16);
    if ((count + 1) * 2 > slots.size()) {
      std::vector<Slot> old = std::move(slots);
      slots.assign(old.size() * 2, {0, 0, 0});
      mask = slots.size() - 1;
      for (const auto& s : old) {
        if (!s.used) continue;
        size_t p = (size_t)s.hash & mask;
        while (slots[p].used) p = (p + 1) & mask;
        slots[p] = s;
      }
    }
    const std::string_view sv = getSv(idx);
    size_t p = (size_t)h & mask;
    while (slots[p].used) {
      if (slots[p].hash == h) {
        const std::string_view cur = getSv(slots[p].idx);
        if (cur.size() == sv.size() && (sv.empty() || std::memcmp(cur.data(), sv.data(), sv.size()) == 0))
          return;
      }
      p = (p + 1) & mask;
    }
    slots[p] = {h, idx, 1};
    ++count;
  }

  template <typename GetSv>
  bool containsViewWithHash(GetSv&& getSv, std::string_view sv, uint64_t h) const {
    if (slots.empty()) return false;
    size_t p = (size_t)h & mask;
    while (slots[p].used) {
      if (slots[p].hash == h) {
        const std::string_view cur = getSv(slots[p].idx);
        if (cur.size() == sv.size() && (sv.empty() || std::memcmp(cur.data(), sv.data(), sv.size()) == 0))
          return true;
      }
      p = (p + 1) & mask;
    }
    return false;
  }

  void rehash(size_t newCap, const std::vector<ChaiTableRow>& rows) {
    std::vector<Slot> old = std::move(slots);
    slots.assign(newCap, {0, 0, 0});
    mask = newCap - 1;
    for (const auto& s : old) {
      if (!s.used) continue;
      size_t p = (size_t)s.hash & mask;
      while (slots[p].used) p = (p + 1) & mask;
      slots[p] = s;
    }
    (void)rows;
  }

  void insert(const std::vector<ChaiTableRow>& rows, size_t rowIdx) {
    if (slots.empty()) init(16);
    if ((count + 1) * 2 > slots.size()) rehash(slots.size() * 2, rows);
    const std::string& s = rows[rowIdx].seq;
    const uint64_t h = hashBytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    size_t p = (size_t)h & mask;
    while (slots[p].used) {
      if (slots[p].hash == h) {
        const std::string& cur = rows[slots[p].idx].seq;
        if (cur.size() == s.size() && (s.empty() || std::memcmp(cur.data(), s.data(), s.size()) == 0))
          return;
      }
      p = (p + 1) & mask;
    }
    slots[p] = {h, rowIdx, 1};
    ++count;
  }

  bool containsWithHash(const std::vector<ChaiTableRow>& rows, std::string_view sv, uint64_t h) const {
    if (slots.empty()) return false;
    size_t p = (size_t)h & mask;
    while (slots[p].used) {
      if (slots[p].hash == h) {
        const std::string& cur = rows[slots[p].idx].seq;
        if (cur.size() == sv.size() && (sv.empty() || std::memcmp(cur.data(), sv.data(), sv.size()) == 0))
          return true;
      }
      p = (p + 1) & mask;
    }
    return false;
  }

  void insertWithHash(const std::vector<ChaiTableRow>& rows, size_t rowIdx, uint64_t h) {
    if (slots.empty()) init(16);
    if ((count + 1) * 2 > slots.size()) rehash(slots.size() * 2, rows);
    const std::string& s = rows[rowIdx].seq;
    size_t p = (size_t)h & mask;
    while (slots[p].used) {
      if (slots[p].hash == h) {
        const std::string& cur = rows[slots[p].idx].seq;
        if (cur.size() == s.size() && (s.empty() || std::memcmp(cur.data(), s.data(), s.size()) == 0))
          return;
      }
      p = (p + 1) & mask;
    }
    slots[p] = {h, rowIdx, 1};
    ++count;
  }

  bool contains(const std::vector<ChaiTableRow>& rows, std::string_view sv) const {
    if (slots.empty()) return false;
    const uint64_t h = hashBytes(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
    return containsWithHash(rows, sv, h);
  }
};

#if LF_CHAI_X86_AVX2
inline bool chaiHasAvx2() noexcept { return lf::detail::hasAvx2Popcnt(); }

#if LF_CHAI_X86_AVX512
inline bool chaiHasAvx512Bw() noexcept { return lf::detail::hasAvx512BwVlPopcnt(); }

__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
inline int countDiffBytesAvx512(const uint8_t* a, const uint8_t* b, int w) noexcept {
  int edits = 0;
  int col = 0;
  for (; col + 64 <= w; col += 64) {
    const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + col));
    const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + col));
    edits += __builtin_popcountll((unsigned long long)_mm512_cmpneq_epi8_mask(va, vb));
  }
  for (; col + 32 <= w; col += 32) {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + col));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + col));
    edits += __builtin_popcount((unsigned)_mm256_cmpneq_epi8_mask(va, vb));
  }
  for (; col < w; ++col) edits += (a[col] != b[col]);
  return edits;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void fillInt32Avx512(int* dst, size_t n, int val) noexcept {
  const __m512i v = _mm512_set1_epi32(val);
  size_t k = 0;
  for (; k + 64 <= n; k += 64) {
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + k + 0), v);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + k + 16), v);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + k + 32), v);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + k + 48), v);
  }
  for (; k + 16 <= n; k += 16) _mm512_storeu_si512(reinterpret_cast<void*>(dst + k), v);
  for (; k < n; ++k) dst[k] = val;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void packChaiRunAvx512(int* dst, const uint8_t* tok, const uint8_t* del, size_t n) noexcept {
  const __m512i vMask = _mm512_set1_epi32(1 << 16);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m128i t16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tok + k));
    const __m128i d16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(del + k));
    const __m512i r = _mm512_or_si512(_mm512_or_si512(_mm512_cvtepu8_epi32(t16),
        _mm512_slli_epi32(_mm512_cvtepu8_epi32(d16), 8)), vMask);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + k), r);
  }
  for (; k < n; ++k) dst[k] = (int)tok[k] | ((int)del[k] << 8) | (1 << 16);
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline bool hasWsAvx512(const char* p, size_t n) noexcept {
  const __m512i v32 = _mm512_set1_epi8(32);
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
    if (_mm512_cmpgt_epi8_mask(v, v32) != ~0ULL) {
      for (size_t k = i; k < i + 64; ++k) {
        const unsigned char ch = (unsigned char)p[k];
        if ((unsigned)(ch - 33u) >= 94u && detail::isWsChar(ch)) return true;
      }
    }
  }
  for (; i < n; ++i) {
    const unsigned char ch = (unsigned char)p[i];
    if ((unsigned)(ch - 33u) >= 94u && detail::isWsChar(ch)) return true;
  }
  return false;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline bool allGapsAvx512(const char* p, size_t n) noexcept {
  const __m512i vDash = _mm512_set1_epi8('-');
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    if (_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(p + i)), vDash) != ~0ULL)
      return false;
  }
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w != 0x2d2d2d2d2d2d2d2dULL) return false;
  }
  for (; i < n; ++i) if (p[i] != '-') return false;
  return true;
}

__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
inline bool findChainSlicesAvx512(const char* s, size_t n, const int* lengths, size_t nChains,
                                  size_t* cuts, uint8_t* hasUpper) noexcept {
  const __m512i vLoA = _mm512_set1_epi8('A' - 1);
  const __m512i vHiZ = _mm512_set1_epi8('Z' + 1);
  const __m512i vLoa = _mm512_set1_epi8('a' - 1);
  const __m512i vHiz = _mm512_set1_epi8('z' + 1);
  const __m512i vDash = _mm512_set1_epi8('-');
  const __m512i vDot = _mm512_set1_epi8('.');
  cuts[0] = 0;
  for (size_t k = 0; k < nChains; ++k) hasUpper[k] = 0;
  size_t chain = 0;
  int col = 0;
  int target = lengths[0];
  size_t i = 0;
  while (i + 64 <= n) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i));
    const __mmask64 uMask = _mm512_cmpgt_epi8_mask(v, vLoA) & _mm512_cmpgt_epi8_mask(vHiZ, v);
    const __mmask64 aMask = uMask | _mm512_cmpeq_epi8_mask(v, vDash);
    const __mmask64 lMask = _mm512_cmpgt_epi8_mask(v, vLoa) & _mm512_cmpgt_epi8_mask(vHiz, v);
    const __mmask64 vMask = aMask | lMask | _mm512_cmpeq_epi8_mask(v, vDot);
    if (vMask != ~0ULL) return false;
    const int cnt = __builtin_popcountll((unsigned long long)aMask);
    if (chain + 1 == nChains || col + cnt < target) {
      if (uMask) hasUpper[chain] = 1;
      col += cnt;
      i += 64;
      continue;
    }
    uint64_t remA = (uint64_t)aMask;
    const uint64_t uBits = (uint64_t)uMask;
    while (remA != 0ULL) {
      const int bit = __builtin_ctzll(remA);
      remA &= (remA - 1ULL);
      if ((uBits >> bit) & 1ULL) hasUpper[chain] = 1;
      ++col;
      if (chain + 1 < nChains && col == target) {
        cuts[chain + 1] = i + (size_t)bit + 1;
        ++chain;
        col = 0;
        target = lengths[chain];
      }
    }
    i += 64;
  }
  for (; i < n; ++i) {
    const unsigned char ch = (unsigned char)s[i];
    if ((unsigned)(ch - 'A') < 26u) {
      hasUpper[chain] = 1;
      ++col;
      if (chain + 1 < nChains && col == target) {
        cuts[chain + 1] = i + 1;
        ++chain;
        col = 0;
        target = lengths[chain];
      }
    } else if (ch == '-') {
      ++col;
      if (chain + 1 < nChains && col == target) {
        cuts[chain + 1] = i + 1;
        ++chain;
        col = 0;
        target = lengths[chain];
      }
    } else if (!((unsigned)(ch - 'a') < 26u || ch == '.')) {
      return false;
    }
  }
  if (chain + 1 < nChains) return false;
  cuts[nChains] = n;
  return true;
}
#endif

__attribute__((target("avx2,popcnt")))
inline int countDiffBytesAvx2(const uint8_t* a, const uint8_t* b, int w) {
  int edits = 0;
  int col = 0;
  for (; col + 32 <= w; col += 32) {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + col));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + col));
    const uint32_t neq = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
    edits += __builtin_popcount(neq);
  }
  for (; col < w; ++col) edits += (a[col] != b[col]);
  return edits;
}

__attribute__((target("avx2")))
inline void fillInt32Avx2(int* dst, size_t n, int val) noexcept {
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
inline void packChaiRunAvx2(int* dst, const uint8_t* tok, const uint8_t* del, size_t n) noexcept {
  const __m256i vMask = _mm256_set1_epi32(1 << 16);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m128i t16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tok + k));
    const __m128i d16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(del + k));
    const __m256i r0 = _mm256_or_si256(_mm256_or_si256(_mm256_cvtepu8_epi32(t16),
        _mm256_slli_epi32(_mm256_cvtepu8_epi32(d16), 8)), vMask);
    const __m256i r1 = _mm256_or_si256(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(t16, 8)),
        _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(d16, 8)), 8)), vMask);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), r0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k + 8), r1);
  }
  for (; k + 8 <= n; k += 8) {
    const __m256i vTok = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tok + k)));
    const __m256i vDel = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(del + k))), 8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_or_si256(_mm256_or_si256(vTok, vDel), vMask));
  }
  for (; k < n; ++k) dst[k] = (int)tok[k] | ((int)del[k] << 8) | (1 << 16);
}

__attribute__((target("avx2")))
inline bool isAllAlignedAvx2(const char* p, size_t n) {
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i ok = _mm256_or_si256(isUp, _mm256_cmpeq_epi8(v, vDash));
    if (_mm256_movemask_epi8(ok) != -1) return false;
  }
  for (; i < n; ++i) {
    const unsigned char c = (unsigned char)p[i];
    if (!((unsigned)(c - 'A') < 26u || c == '-')) return false;
  }
  return true;
}

__attribute__((target("avx2")))
inline bool hasWsAvx2(const char* p, size_t n) noexcept {
  const __m256i v32 = _mm256_set1_epi8(32);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    if (_mm256_movemask_epi8(_mm256_cmpgt_epi8(v, v32)) != -1) {
      for (size_t k = i; k < i + 32; ++k) {
        const unsigned char ch = (unsigned char)p[k];
        if ((unsigned)(ch - 33u) >= 94u && detail::isWsChar(ch)) return true;
      }
    }
  }
  for (; i < n; ++i) {
    const unsigned char ch = (unsigned char)p[i];
    if ((unsigned)(ch - 33u) >= 94u && detail::isWsChar(ch)) return true;
  }
  return false;
}

__attribute__((target("avx2")))
inline bool allGapsAvx2(const char* p, size_t n) noexcept {
  const __m256i vDash = _mm256_set1_epi8('-');
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)), vDash)) != -1)
      return false;
  }
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w != 0x2d2d2d2d2d2d2d2dULL) return false;
  }
  for (; i < n; ++i) if (p[i] != '-') return false;
  return true;
}

// Insertion-tolerant contiguous-slice boundary finder for chaiSplitMerged:
// Verifies zero junk bytes (outside A-Z, -, a-z, .), locates exact cut[0..nChains], and sets per-chain hasUpper[k].
__attribute__((target("avx2,popcnt")))
inline bool findChainSlicesAvx2(const char* s, size_t n, const int* lengths, size_t nChains,
                                size_t* cuts, uint8_t* hasUpper) noexcept {
  const __m256i vLoA = _mm256_set1_epi8('A' - 1);
  const __m256i vHiZ = _mm256_set1_epi8('Z' + 1);
  const __m256i vLoa = _mm256_set1_epi8('a' - 1);
  const __m256i vHiz = _mm256_set1_epi8('z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vDot = _mm256_set1_epi8('.');
  cuts[0] = 0;
  for (size_t k = 0; k < nChains; ++k) hasUpper[k] = 0;
  size_t chain = 0;
  int col = 0;
  int target = lengths[0];
  size_t i = 0;
  while (i + 32 <= n) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoA), _mm256_cmpgt_epi8(vHiZ, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    const __m256i isAligned = _mm256_or_si256(isUp, isDash);
    const __m256i isLower = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoa), _mm256_cmpgt_epi8(vHiz, v));
    const __m256i isValid = _mm256_or_si256(_mm256_or_si256(isAligned, isLower), _mm256_cmpeq_epi8(v, vDot));
    if (_mm256_movemask_epi8(isValid) != -1) return false;
    const uint32_t aMask = (uint32_t)_mm256_movemask_epi8(isAligned);
    const uint32_t uMask = (uint32_t)_mm256_movemask_epi8(isUp);
    const int cnt = __builtin_popcount(aMask);
    if (chain + 1 == nChains || col + cnt < target) {
      if (uMask) hasUpper[chain] = 1;
      col += cnt;
      i += 32;
      continue;
    }
    uint32_t remA = aMask;
    while (remA != 0u) {
      const int bit = chaiCtz32(remA);
      remA &= (remA - 1u);
      if ((uMask >> bit) & 1u) hasUpper[chain] = 1;
      ++col;
      if (chain + 1 < nChains && col == target) {
        cuts[chain + 1] = i + (size_t)bit + 1;
        ++chain;
        col = 0;
        target = lengths[chain];
      }
    }
    i += 32;
  }
  for (; i < n; ++i) {
    const unsigned char ch = (unsigned char)s[i];
    if ((unsigned)(ch - 'A') < 26u) {
      hasUpper[chain] = 1;
      ++col;
      if (chain + 1 < nChains && col == target) {
        cuts[chain + 1] = i + 1;
        ++chain;
        col = 0;
        target = lengths[chain];
      }
    } else if (ch == '-') {
      ++col;
      if (chain + 1 < nChains && col == target) {
        cuts[chain + 1] = i + 1;
        ++chain;
        col = 0;
        target = lengths[chain];
      }
    } else if (!((unsigned)(ch - 'a') < 26u || ch == '.')) {
      return false;
    }
  }
  if (chain + 1 < nChains) return false;
  cuts[nChains] = n;
  return true;
}
#endif

#if LF_CHAI_ARM_NEON
inline int countDiffBytesNeon(const uint8_t* a, const uint8_t* b, int w) noexcept {
  int eq = 0;
  int col = 0;
  while (col + 64 <= w) {
    const int batchEnd = std::min(w - 63, col + 63 * 64);
    uint8x16_t c0 = vdupq_n_u8(0), c1 = vdupq_n_u8(0), c2 = vdupq_n_u8(0), c3 = vdupq_n_u8(0);
    for (; col < batchEnd; col += 64) {
      c0 = vsubq_u8(c0, vceqq_u8(vld1q_u8(a + col + 0), vld1q_u8(b + col + 0)));
      c1 = vsubq_u8(c1, vceqq_u8(vld1q_u8(a + col + 16), vld1q_u8(b + col + 16)));
      c2 = vsubq_u8(c2, vceqq_u8(vld1q_u8(a + col + 32), vld1q_u8(b + col + 32)));
      c3 = vsubq_u8(c3, vceqq_u8(vld1q_u8(a + col + 48), vld1q_u8(b + col + 48)));
    }
    eq += (int)vaddlvq_u8(c0) + (int)vaddlvq_u8(c1) + (int)vaddlvq_u8(c2) + (int)vaddlvq_u8(c3);
  }
  for (; col + 16 <= w; col += 16) {
    eq += (int)vaddlvq_u8(vshrq_n_u8(vceqq_u8(vld1q_u8(a + col), vld1q_u8(b + col)), 7));
  }
  int edits = col - eq;
  for (; col < w; ++col) edits += (a[col] != b[col]);
  return edits;
}

inline void fillInt32Neon(int* dst, size_t n, int val) noexcept {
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

inline void packChaiRunNeon(int* dst, const uint8_t* tok, const uint8_t* del, size_t n) noexcept {
  const uint32x4_t vMask = vdupq_n_u32(1u << 16);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const uint8x16_t t16 = vld1q_u8(tok + k);
    const uint8x16_t d16 = vld1q_u8(del + k);
    const uint16x8_t lo16 = vorrq_u16(vmovl_u8(vget_low_u8(t16)), vshlq_n_u16(vmovl_u8(vget_low_u8(d16)), 8));
    const uint16x8_t hi16 = vorrq_u16(vmovl_u8(vget_high_u8(t16)), vshlq_n_u16(vmovl_u8(vget_high_u8(d16)), 8));
    vst1q_s32(dst + k + 0, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_low_u16(lo16)), vMask)));
    vst1q_s32(dst + k + 4, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_high_u16(lo16)), vMask)));
    vst1q_s32(dst + k + 8, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_low_u16(hi16)), vMask)));
    vst1q_s32(dst + k + 12, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_high_u16(hi16)), vMask)));
  }
  for (; k < n; ++k) dst[k] = (int)tok[k] | ((int)del[k] << 8) | (1 << 16);
}

inline bool hasWsNeon(const char* p, size_t n) noexcept {
  const uint8x16_t v33 = vdupq_n_u8(33);
  const uint8x16_t v94 = vdupq_n_u8(94);
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(p + i));
    if (vmaxvq_u8(vcgeq_u8(vsubq_u8(v, v33), v94)) != 0u) {
      for (size_t k = i; k < i + 16; ++k) {
        const unsigned char ch = (unsigned char)p[k];
        if ((unsigned)(ch - 33u) >= 94u && detail::isWsChar(ch)) return true;
      }
    }
  }
  for (; i < n; ++i) {
    const unsigned char ch = (unsigned char)p[i];
    if ((unsigned)(ch - 33u) >= 94u && detail::isWsChar(ch)) return true;
  }
  return false;
}

inline bool allGapsNeon(const char* p, size_t n) noexcept {
  const uint8x16_t vDash = vdupq_n_u8('-');
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const uint8x16_t e0 = vceqq_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(p + i)), vDash);
    const uint8x16_t e1 = vceqq_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(p + i + 16)), vDash);
    if (vminvq_u8(vandq_u8(e0, e1)) != 0xFFu) return false;
  }
  for (; i + 16 <= n; i += 16) {
    if (vminvq_u8(vceqq_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(p + i)), vDash)) != 0xFFu) return false;
  }
  for (; i < n; ++i) if (p[i] != '-') return false;
  return true;
}

inline bool findChainSlicesNeon(const char* s, size_t n, const int* lengths, size_t nChains,
                                size_t* cuts, uint8_t* hasUpper) noexcept {
  const uint8x16_t vA = vdupq_n_u8('A');
  const uint8x16_t va = vdupq_n_u8('a');
  const uint8x16_t v26 = vdupq_n_u8(26);
  const uint8x16_t vDash = vdupq_n_u8('-');
  const uint8x16_t vDot = vdupq_n_u8('.');
  cuts[0] = 0;
  for (size_t k = 0; k < nChains; ++k) hasUpper[k] = 0;
  size_t chain = 0;
  int col = 0;
  int target = lengths[0];
  size_t i = 0;
  while (i + 16 <= n) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(s + i));
    const uint8x16_t isUp = vcltq_u8(vsubq_u8(v, vA), v26);
    const uint8x16_t isAligned = vorrq_u8(isUp, vceqq_u8(v, vDash));
    if (vminvq_u8(isAligned) == 0xFFu) {
      if (chain + 1 == nChains || col + 16 < target) {
        if (vmaxvq_u8(isUp) != 0u) hasUpper[chain] = 1;
        col += 16;
        i += 16;
        continue;
      }
    } else {
      const uint8x16_t isLower = vcltq_u8(vsubq_u8(v, va), v26);
      const uint8x16_t isValid = vorrq_u8(vorrq_u8(isAligned, isLower), vceqq_u8(v, vDot));
      if (vminvq_u8(isValid) != 0xFFu) return false;
      const int cnt = (int)vaddvq_u8(vshrq_n_u8(isAligned, 7));
      if (chain + 1 == nChains || col + cnt < target) {
        if (vmaxvq_u8(isUp) != 0u) hasUpper[chain] = 1;
        col += cnt;
        i += 16;
        continue;
      }
    }
    const size_t blkEnd = i + 16;
    for (; i < blkEnd; ++i) {
      const unsigned char ch = (unsigned char)s[i];
      if ((unsigned)(ch - 'A') < 26u) {
        hasUpper[chain] = 1;
        ++col;
        if (chain + 1 < nChains && col == target) {
          cuts[chain + 1] = i + 1;
          ++chain;
          col = 0;
          target = lengths[chain];
        }
      } else if (ch == '-') {
        ++col;
        if (chain + 1 < nChains && col == target) {
          cuts[chain + 1] = i + 1;
          ++chain;
          col = 0;
          target = lengths[chain];
        }
      }
    }
  }
  for (; i < n; ++i) {
    const unsigned char ch = (unsigned char)s[i];
    if ((unsigned)(ch - 'A') < 26u) {
      hasUpper[chain] = 1;
      ++col;
      if (chain + 1 < nChains && col == target) {
        cuts[chain + 1] = i + 1;
        ++chain;
        col = 0;
        target = lengths[chain];
      }
    } else if (ch == '-') {
      ++col;
      if (chain + 1 < nChains && col == target) {
        cuts[chain + 1] = i + 1;
        ++chain;
        col = 0;
        target = lengths[chain];
      }
    } else if (!((unsigned)(ch - 'a') < 26u || ch == '.')) {
      return false;
    }
  }
  if (chain + 1 < nChains) return false;
  cuts[nChains] = n;
  return true;
}
#endif

inline int countDiffBytesWith(const uint8_t* a, const uint8_t* b, int w,
                              bool useAvx512, bool useAvx2) noexcept {
#if LF_CHAI_X86_AVX512
  if (useAvx512 && w >= 64) return countDiffBytesAvx512(a, b, w);
#else
  (void)useAvx512;
#endif
#if LF_CHAI_X86_AVX2
  if (useAvx2 && w >= 32) return countDiffBytesAvx2(a, b, w);
#elif LF_CHAI_ARM_NEON
  (void)useAvx2;
  if (w >= 16) return countDiffBytesNeon(a, b, w);
#else
  (void)useAvx2;
#endif
  int edits = 0;
  for (int col = 0; col < w; ++col) edits += (a[col] != b[col]);
  return edits;
}

inline int countDiffBytesFast(const uint8_t* a, const uint8_t* b, int w) noexcept {
#if LF_CHAI_X86_AVX512
  const bool useAvx512 = chaiHasAvx512Bw();
#else
  const bool useAvx512 = false;
#endif
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chaiHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  return countDiffBytesWith(a, b, w, useAvx512, useAvx2);
}

inline void fillInt32With(int* dst, size_t n, int val,
                          bool useAvx512, bool useAvx2) noexcept {
#if LF_CHAI_X86_AVX512
  if (useAvx512 && n >= 16) { fillInt32Avx512(dst, n, val); return; }
#else
  (void)useAvx512;
#endif
#if LF_CHAI_X86_AVX2
  if (useAvx2 && n >= 8) { fillInt32Avx2(dst, n, val); return; }
#elif LF_CHAI_ARM_NEON
  (void)useAvx2;
  if (n >= 4) { fillInt32Neon(dst, n, val); return; }
#else
  (void)useAvx2;
#endif
  std::fill_n(dst, n, val);
}

inline void fillInt32Fast(int* dst, size_t n, int val) noexcept {
#if LF_CHAI_X86_AVX512
  const bool useAvx512 = chaiHasAvx512Bw();
#else
  const bool useAvx512 = false;
#endif
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chaiHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  fillInt32With(dst, n, val, useAvx512, useAvx2);
}

inline void packChaiRunWith(int* dst, const uint8_t* tok, const uint8_t* del, size_t n,
                            bool useAvx512, bool useAvx2) noexcept {
#if LF_CHAI_X86_AVX512
  if (useAvx512 && n >= 16) { packChaiRunAvx512(dst, tok, del, n); return; }
#else
  (void)useAvx512;
#endif
#if LF_CHAI_X86_AVX2
  if (useAvx2 && n >= 8) { packChaiRunAvx2(dst, tok, del, n); return; }
#elif LF_CHAI_ARM_NEON
  (void)useAvx2;
  if (n >= 16) { packChaiRunNeon(dst, tok, del, n); return; }
#else
  (void)useAvx2;
#endif
  for (size_t k = 0; k < n; ++k) dst[k] = (int)tok[k] | ((int)del[k] << 8) | (1 << 16);
}

inline void packChaiRunFast(int* dst, const uint8_t* tok, const uint8_t* del, size_t n) noexcept {
#if LF_CHAI_X86_AVX512
  const bool useAvx512 = chaiHasAvx512Bw();
#else
  const bool useAvx512 = false;
#endif
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chaiHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  packChaiRunWith(dst, tok, del, n, useAvx512, useAvx2);
}

inline bool hasWsWith(const char* p, size_t n, bool useAvx512, bool useAvx2) noexcept {
#if LF_CHAI_X86_AVX512
  if (useAvx512 && n >= 64) return hasWsAvx512(p, n);
#else
  (void)useAvx512;
#endif
#if LF_CHAI_X86_AVX2
  if (useAvx2 && n >= 32) return hasWsAvx2(p, n);
#elif LF_CHAI_ARM_NEON
  (void)useAvx2;
  if (n >= 16) return hasWsNeon(p, n);
#else
  (void)useAvx2;
#endif
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if ((w & 0x8080808080808080ULL) != 0ULL ||
        (((w - 0x2121212121212121ULL) & 0x8080808080808080ULL) != 0ULL)) {
      for (size_t k = i; k < i + 8; ++k) {
        const unsigned char ch = (unsigned char)p[k];
        if ((unsigned)(ch - 33u) >= 94u && detail::isWsChar(ch)) return true;
      }
    }
  }
  for (; i < n; ++i) {
    const unsigned char ch = (unsigned char)p[i];
    if ((unsigned)(ch - 33u) >= 94u && detail::isWsChar(ch)) return true;
  }
  return false;
}

inline bool hasWsFast(const char* p, size_t n) noexcept {
#if LF_CHAI_X86_AVX512
  const bool useAvx512 = chaiHasAvx512Bw();
#else
  const bool useAvx512 = false;
#endif
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chaiHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  return hasWsWith(p, n, useAvx512, useAvx2);
}

inline const std::array<uint8_t, 256>& sliceFastLut() noexcept {
  // 0 = invalid, 1 = '-' (aligned), 3 = 'A'..'Z' (aligned + upper), 4 = 'a'..'z' or '.' (insertion)
  static const std::array<uint8_t, 256> lut = [] {
    std::array<uint8_t, 256> a{};
    for (int c = 'A'; c <= 'Z'; ++c) a[(size_t)c] = 3;
    a[(unsigned char)'-'] = 1;
    for (int c = 'a'; c <= 'z'; ++c) a[(size_t)c] = 4;
    a[(unsigned char)'.'] = 4;
    return a;
  }();
  return lut;
}

inline bool findChainSlicesScalar(const char* s, size_t n, const int* lengths, size_t nChains,
                                  size_t* cuts, uint8_t* hasUpper) noexcept {
  const uint8_t* const lut = sliceFastLut().data();
  cuts[0] = 0;
  for (size_t k = 0; k < nChains; ++k) hasUpper[k] = 0;
  size_t chain = 0;
  int col = 0;
  int target = lengths[0];
  size_t i = 0;
  while (i < n) {
    if ((chain + 1 == nChains || col + 4 < target) && i + 4 <= n) {
      const uint8_t c0 = lut[(unsigned char)s[i + 0]];
      const uint8_t c1 = lut[(unsigned char)s[i + 1]];
      const uint8_t c2 = lut[(unsigned char)s[i + 2]];
      const uint8_t c3 = lut[(unsigned char)s[i + 3]];
      if ((c0 == 0) | (c1 == 0) | (c2 == 0) | (c3 == 0)) return false;
      col += (int)(c0 & 1u) + (int)(c1 & 1u) + (int)(c2 & 1u) + (int)(c3 & 1u);
      if ((c0 | c1 | c2 | c3) & 2u) hasUpper[chain] = 1;
      i += 4;
      continue;
    }
    const uint8_t c = lut[(unsigned char)s[i]];
    if (c == 0) return false;
    if (c & 1u) {
      if (c & 2u) hasUpper[chain] = 1;
      ++col;
      if (chain + 1 < nChains && col == target) {
        cuts[chain + 1] = i + 1;
        ++chain;
        col = 0;
        target = lengths[chain];
      }
    }
    ++i;
  }
  if (chain + 1 < nChains) return false;
  cuts[nChains] = n;
  return true;
}

template <typename Fn>
inline void chaiFastaForEachRange(const char* data, size_t total, Fn&& fn) {
#if LF_CHAI_X86_AVX512
  const bool useAvx512 = chaiHasAvx512Bw();
#else
  const bool useAvx512 = false;
#endif
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chaiHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  size_t at = 0;
  bool open = false;
  std::string_view curHeader;
  std::string_view curSeqView;
  std::string curSeqBuf;
  bool usingBuf = false;
  bool hasPending = false;
  auto flush = [&]() {
    if (open) {
      fn(curHeader, usingBuf ? std::string_view(curSeqBuf) : curSeqView);
    }
  };
  while (at <= total) {
    const void* nl = at < total ? std::memchr(data + at, '\n', total - at) : nullptr;
    const size_t end = nl ? (size_t)((const char*)nl - data) : total;
    size_t len = end - at;
    if (len > 0 && data[at + len - 1] == '\r') --len;
    size_t s = 0;
    if (len > 0 && detail::isWsChar((unsigned char)data[at])) {
      while (s < len && detail::isWsChar((unsigned char)data[at + s])) ++s;
    }
    if (s < len && data[at + s] == '#') {
      at = end + 1;
      continue;
    }
    if (s < len && data[at + s] == '>') {
      flush();
      curHeader = std::string_view(data + at + s + 1, len - s - 1);
      curSeqView = {};
      curSeqBuf.clear();
      usingBuf = false;
      hasPending = false;
      open = true;
    } else if (open && s < len) {
      const char* p = data + at + s;
      const size_t rem = len - s;
      const bool hasWs = hasWsWith(p, rem, useAvx512, useAvx2);
      if (!hasWs && !hasPending) {
        curSeqView = std::string_view(p, rem);
        hasPending = true;
      } else {
        if (!usingBuf) {
          if (!curSeqView.empty()) curSeqBuf.assign(curSeqView.data(), curSeqView.size());
          else curSeqBuf.clear();
          usingBuf = true;
        }
        if (!hasWs) {
          curSeqBuf.append(p, rem);
        } else {
          const size_t oldSz = curSeqBuf.size();
          curSeqBuf.resize(oldSz + rem);
          char* dst = curSeqBuf.data() + oldSz;
          size_t out = 0;
          for (size_t k = 0; k < rem; ++k) {
            const char ch = p[k];
            if (!detail::isWsChar((unsigned char)ch)) dst[out++] = ch;
          }
          curSeqBuf.resize(oldSz + out);
        }
        hasPending = true;
      }
    }
    at = end + 1;
  }
  flush();
}

struct StrViewHash {
  size_t operator()(std::string_view sv) const {
    return (size_t)hashBytes(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
  }
};

inline void appendUint(std::string& out, size_t v) {
  char buf[24];
  char* p = buf + sizeof(buf);
  do {
    *--p = (char)('0' + (v % 10));
    v /= 10;
  } while (v != 0);
  out.append(p, (size_t)((buf + sizeof(buf)) - p));
}

template <typename Fn>
inline void chaiFastaForEach(const std::string& text, Fn&& fn) {
  chaiFastaForEachRange(text.data(), text.size(), std::forward<Fn>(fn));
}

inline bool fastaLineStartsWithGt(const char* base, size_t pos, size_t end) {
  while (pos < end && detail::isWsChar((unsigned char)base[pos])) ++pos;
  return pos < end && base[pos] == '>';
}

// Partition a FASTA buffer cleanly at record boundaries (lines starting with optional whitespace + '>');
// chunk 0 always owns the first '>' record.
inline std::vector<size_t> partitionFastaChunks(const char* base, size_t total, size_t minChunkBytes = 131072) {
  std::vector<size_t> cuts;
  if (total < minChunkBytes * 2) return cuts;
  size_t firstRec = 0;
  while (firstRec < total) {
    const void* nl = std::memchr(base + firstRec, '\n', total - firstRec);
    const size_t end = nl ? (size_t)((const char*)nl - base) : total;
    if (fastaLineStartsWithGt(base, firstRec, end)) break;
    if (!nl) { firstRec = total; break; }
    firstRec = end + 1;
  }
  if (firstRec >= total) return cuts;
  size_t secondRec = total;
  {
    const void* nl = std::memchr(base + firstRec, '\n', total - firstRec);
    size_t p = nl ? (size_t)((const char*)nl - base) + 1 : total;
    while (p < total) {
      const void* nl2 = std::memchr(base + p, '\n', total - p);
      const size_t end2 = nl2 ? (size_t)((const char*)nl2 - base) : total;
      if (fastaLineStartsWithGt(base, p, end2)) { secondRec = p; break; }
      if (!nl2) break;
      p = end2 + 1;
    }
  }
  if (secondRec >= total) return cuts;
  const size_t numChunks = std::min<size_t>(16, std::max<size_t>(2, (total - firstRec) / minChunkBytes));
  cuts.reserve(numChunks + 1);
  cuts.push_back(firstRec);
  for (size_t c = 1; c < numChunks; ++c) {
    size_t target = firstRec + ((total - firstRec) * c) / numChunks;
    if (target < secondRec) target = secondRec;
    if (target <= cuts.back()) continue;
    const void* nl = std::memchr(base + target, '\n', total - target);
    size_t p = nl ? (size_t)((const char*)nl - base) + 1 : total;
    while (p < total) {
      const void* nl2 = std::memchr(base + p, '\n', total - p);
      const size_t end2 = nl2 ? (size_t)((const char*)nl2 - base) : total;
      if (fastaLineStartsWithGt(base, p, end2)) break;
      if (!nl2) { p = total; break; }
      p = end2 + 1;
    }
    if (p < total && p > cuts.back()) cuts.push_back(p);
  }
  cuts.push_back(total);
  if (cuts.size() < 3) cuts.clear();
  return cuts;
}

inline std::string_view chaiChainHeaderView(std::string_view header, std::string_view wantPrefix) {
  if (header.empty()) return header;
  const char c0 = header[0];
  if (c0 == 'c' && header.size() > 6 && std::memcmp(header.data(), "chain_", 6) == 0) {
    const size_t bar = header.find('|');
    bool digits = bar != std::string_view::npos && bar > 6;
    for (size_t k = 6; digits && k < bar; ++k)
      digits = (header[k] >= '0' && header[k] <= '9') || header[k] == '+';
    if (digits) return header.substr(bar + 1);
  }
  // (ColabFold joins a paired row's headers with tabs, DUMMY for a chain with no hit; its hits share one database)
  if (c0 == 'D' && header.size() >= 6 && std::memcmp(header.data(), "DUMMY\t", 6) == 0) {
    const size_t hit = header.find("\tUniRef");
    if (hit != std::string_view::npos) return header.substr(hit + 1);
  }
  if (c0 >= '0' && c0 <= '9') {
    const size_t colon = header.find(':');
    bool numbered = colon != std::string_view::npos && colon > 0;
    for (size_t k = 1; numbered && k < colon; ++k)
      numbered = (header[k] >= '0' && header[k] <= '9');
    if (numbered) {
      // header.split(/ (?=\d+:)/): a piece starts at the beginning or after a space followed by digits and a colon
      const size_t wantLen = wantPrefix.size();
      size_t from = 0;
      for (size_t k = 0; k < header.size(); ++k) {
        if (header[k] != ' ') continue;
        size_t d = k + 1;
        while (d < header.size() && header[d] >= '0' && header[d] <= '9') ++d;
        if (d > k + 1 && d < header.size() && header[d] == ':') {
          const std::string_view part = header.substr(from, k - from);
          if (part.size() >= wantLen && std::memcmp(part.data(), wantPrefix.data(), wantLen) == 0)
            return part.substr(wantLen);
          from = k + 1;
        }
      }
      const std::string_view part = header.substr(from);
      if (part.size() >= wantLen && std::memcmp(part.data(), wantPrefix.data(), wantLen) == 0)
        return part.substr(wantLen);
      return {};
    }
  }
  return header;
}

inline int knownSourceSlot(std::string_view s) {
  switch (s.size()) {
    case 3:
      if (std::memcmp(s.data(), "BFD", 3) == 0) return 0;
      break;
    case 5:
      if (std::memcmp(s.data(), "query", 5) == 0) return 3;
      break;
    case 6:
      if (std::memcmp(s.data(), "mgnify", 6) == 0) return 2;
      break;
    case 7:
      if (std::memcmp(s.data(), "uniprot", 7) == 0) return 4;
      break;
    case 8:
      if (std::memcmp(s.data(), "uniref90", 8) == 0) return 5;
      break;
    case 12:
      if (std::memcmp(s.data(), "bfd_uniclust", 12) == 0) return 1;
      break;
    default:
      break;
  }
  return -1;
}

inline bool allGapsSvWith(std::string_view s, bool useAvx512, bool useAvx2) noexcept {
  const char* p = s.data();
  const size_t n = s.size();
#if LF_CHAI_X86_AVX512
  if (useAvx512 && n >= 64) return allGapsAvx512(p, n);
#else
  (void)useAvx512;
#endif
#if LF_CHAI_X86_AVX2
  if (useAvx2 && n >= 32) return allGapsAvx2(p, n);
#elif LF_CHAI_ARM_NEON
  (void)useAvx2;
  if (n >= 16) return allGapsNeon(p, n);
#else
  (void)useAvx2;
#endif
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w != 0x2d2d2d2d2d2d2d2dULL) return false;
  }
  for (; i < n; ++i) if (p[i] != '-') return false;
  return true;
}

inline bool allGapsSv(std::string_view s) noexcept {
#if LF_CHAI_X86_AVX512
  const bool useAvx512 = chaiHasAvx512Bw();
#else
  const bool useAvx512 = false;
#endif
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chaiHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  return allGapsSvWith(s, useAvx512, useAvx2);
}

inline const std::array<uint8_t, 256>& splitClassLut() {
  static const std::array<uint8_t, 256> lut = [] {
    std::array<uint8_t, 256> a{};
    for (int c = 'A'; c <= 'Z'; ++c) a[c] = 1;
    a[(unsigned char)'-'] = 1;
    for (int c = 'a'; c <= 'z'; ++c) a[c] = 2;
    a[(unsigned char)'.'] = 2;   // Stockholm/Infernal insertion-column gap marker
    return a;
  }();
  return lut;
}

}  // namespace chai_detail

// numpy's npysort quicksort.cpp aquicksort_ (and heapsort.cpp aheapsort_ past its depth limit), which pandas'
// sort_values reaches through nargsort: SMALL_QUICKSORT 15, median of three, the depth limit 2 * floor(log2 n)
inline void npAheapsort(const std::vector<int>& v, std::vector<long>& a, long lo, long n) {
  const int* const vp = v.data();
  long* const ap = a.data() + lo;
  for (long l = n >> 1; l > 0; --l) {
    long tmp = ap[l - 1], i = l, j = l << 1;
    const int vtmp = vp[tmp];
    while (j <= n) {
      if (j < n && vp[ap[j - 1]] < vp[ap[j]]) ++j;
      if (vtmp < vp[ap[j - 1]]) { ap[i - 1] = ap[j - 1]; i = j; j += j; } else break;
    }
    ap[i - 1] = tmp;
  }
  for (; n > 1;) {
    long tmp = ap[n - 1]; ap[n - 1] = ap[0]; --n;
    long i = 1, j = 2;
    const int vtmp = vp[tmp];
    while (j <= n) {
      if (j < n && vp[ap[j - 1]] < vp[ap[j]]) ++j;
      if (vtmp < vp[ap[j - 1]]) { ap[i - 1] = ap[j - 1]; i = j; j += j; } else break;
    }
    ap[i - 1] = tmp;
  }
}
inline std::vector<long> npArgsortQuick(const std::vector<int>& v) {
  const long num = (long)v.size();
  std::vector<long> a(num);
  long* const ap = a.data();
  for (long i = 0; i < num; ++i) ap[i] = i;
  if (num < 2) return a;
  const int* const vdata = v.data();
  int cdepth = 0;
  for (long n = num; n > 1; n >>= 1) ++cdepth;
  cdepth *= 2;
  long pl = 0, pr = num - 1;
  long stack[256];
  int depth[128];
  int sp = 0;
  for (;;) {
    if (cdepth < 0) {
      npAheapsort(v, a, pl, pr - pl + 1);
    } else {
      while (pr - pl > 15) {
        long pm = pl + ((pr - pl) >> 1);
        if (vdata[ap[pm]] < vdata[ap[pl]]) std::swap(ap[pm], ap[pl]);
        if (vdata[ap[pr]] < vdata[ap[pm]]) std::swap(ap[pr], ap[pm]);
        if (vdata[ap[pm]] < vdata[ap[pl]]) std::swap(ap[pm], ap[pl]);
        const int vp = vdata[ap[pm]];
        long pi = pl, pj = pr - 1;
        std::swap(ap[pm], ap[pj]);
        for (;;) {
          do ++pi; while (vdata[ap[pi]] < vp);
          do --pj; while (vp < vdata[ap[pj]]);
          if (pi >= pj) break;
          std::swap(ap[pi], ap[pj]);
        }
        std::swap(ap[pi], ap[pr - 1]);
        if (pi - pl < pr - pi) { stack[sp * 2] = pi + 1; stack[sp * 2 + 1] = pr; pr = pi - 1; }
        else { stack[sp * 2] = pl; stack[sp * 2 + 1] = pi - 1; pl = pi + 1; }
        depth[sp++] = --cdepth;
      }
      for (long pi = pl + 1; pi <= pr; ++pi) {
        long vi = ap[pi]; int vp = vdata[vi]; long pj = pi;
        while (pj > pl && vp < vdata[ap[pj - 1]]) { ap[pj] = ap[pj - 1]; --pj; }
        ap[pj] = vi;
      }
    }
    if (sp == 0) break;
    --sp;
    pl = stack[sp * 2]; pr = stack[sp * 2 + 1]; cdepth = depth[sp];
  }
  return a;
}

// Bio.SeqIO's fasta records: a header line, its sequence the following lines joined with their whitespace removed
inline std::vector<std::pair<std::string, std::string>> chaiFasta(const std::string& text) {
  std::vector<std::pair<std::string, std::string>> out;
  chai_detail::chaiFastaForEach(text, [&](std::string_view hdr, std::string_view seq) {
    out.emplace_back(std::string(hdr), std::string(seq));
  });
  return out;
}
inline bool chaiAllGap(const std::string& s) {
  return chai_detail::allGapsSv(s);
}

// each chain's own a3m out of an alignment merged over the chains (chain k's `lengths[k]` columns, in order): its
// header (chaiChainHeader) and its columns with the insertions before them; a record that is only gaps in a chain is
// another chain's row and is left out of it, the first (the query) kept in all
inline std::string chaiChainHeader(const std::string& header, int chain);
// (keepGapRows: every record kept in every chain - a paired block, whose row index is its pairing key: boltz_pool.h)
inline std::vector<std::string> chaiSplitMerged(const std::string& text, const std::vector<int>& lengths,
                                                const std::vector<int>& chainIds, bool keepGapRows = false) {
  const size_t nChains = lengths.size();
  if (chainIds.size() < nChains)
    throw std::invalid_argument("chaiSplitMerged: chainIds shorter than lengths");
  std::vector<std::string> out(nChains);
  if (nChains == 0) return out;
  const auto& cls = chai_detail::splitClassLut();
  std::vector<std::string> wantPrefixes(nChains);
  for (size_t k = 0; k < nChains; ++k) {
    wantPrefixes[k] = std::to_string(chainIds[k]);
    wantPrefixes[k].push_back(':');
  }
#if LF_CHAI_X86_AVX512
  const bool useAvx512 = chai_detail::chaiHasAvx512Bw();
#endif
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chai_detail::chaiHasAvx2();
#endif
  bool allPosLens = true;
  for (size_t k = 0; k < nChains; ++k) if (lengths[k] <= 0) { allPosLens = false; break; }
  auto appendRec = [](std::string& dst, std::string_view chHdr, const char* seqPtr, size_t seqLen) {
    dst.push_back('>');
    if (!chHdr.empty()) dst.append(chHdr.data(), chHdr.size());
    dst.push_back('\n');
    if (seqLen) dst.append(seqPtr, seqLen);
    dst.push_back('\n');
  };
  auto processSlice = [&](const char* sliceData, size_t sliceLen, bool firstChunk, std::vector<std::string>& dstOut) {
    std::vector<std::string> piece(nChains);
    std::vector<uint8_t> hasUpper(nChains, 0);
    std::vector<size_t> cuts(nChains + 1, 0);
    std::string pending;
    const size_t approxRows = sliceLen / 128;
    if (approxRows > 0) {
      for (size_t k = 0; k < nChains; ++k) {
        const size_t lenK = lengths[k] > 0 ? (size_t)lengths[k] : 0;
        const size_t est = std::min<size_t>(sliceLen + 64, approxRows * (lenK + 32));
        dstOut[k].reserve(est);
        piece[k].reserve(lenK + 16);
      }
    }
    size_t r = firstChunk ? 0 : 1;
    chai_detail::chaiFastaForEachRange(sliceData, sliceLen, [&](std::string_view hdr, std::string_view seq) {
      const char* const s = seq.data();
      const size_t n = seq.size();
      // Fast path: insertion-tolerant single-pass slice finder (zero intermediate piece copies even with lowercase insertions).
      if (allPosLens) {
        bool sliced = false;
#if LF_CHAI_X86_AVX512
        if (useAvx512 && n >= 64) {
          sliced = chai_detail::findChainSlicesAvx512(s, n, lengths.data(), nChains, cuts.data(), hasUpper.data());
        } else
#endif
#if LF_CHAI_X86_AVX2
        if (useAvx2 && n >= 32) {
          sliced = chai_detail::findChainSlicesAvx2(s, n, lengths.data(), nChains, cuts.data(), hasUpper.data());
        } else
#elif LF_CHAI_ARM_NEON
        if (n >= 16) {
          sliced = chai_detail::findChainSlicesNeon(s, n, lengths.data(), nChains, cuts.data(), hasUpper.data());
        } else
#endif
        {
          sliced = chai_detail::findChainSlicesScalar(s, n, lengths.data(), nChains, cuts.data(), hasUpper.data());
        }
        if (sliced) {
          for (size_t k = 0; k < nChains; ++k) {
            if (r > 0 && !hasUpper[k] && !keepGapRows) continue;
            const std::string_view chHdr = chai_detail::chaiChainHeaderView(hdr, wantPrefixes[k]);
            appendRec(dstOut[k], chHdr, s + cuts[k], cuts[k + 1] - cuts[k]);
          }
          ++r;
          return;
        }
      }
      for (size_t k = 0; k < nChains; ++k) { piece[k].clear(); hasUpper[k] = 0; }
      pending.clear();
      size_t chain = 0;
      int column = 0;
      for (size_t i = 0; i < n;) {
        const uint8_t c = cls[(unsigned char)s[i]];
        if (c == 1) {
          size_t j = i + 1;
          while (j < n && cls[(unsigned char)s[j]] == 1) ++j;
          size_t pos = i;
          while (pos < j) {
            while (chain + 1 < nChains && column >= lengths[chain]) { ++chain; column = 0; }
            const size_t take = (chain + 1 < nChains)
                ? std::min<size_t>(j - pos, (size_t)(lengths[chain] - column))
                : (j - pos);
            if (!pending.empty()) {
              piece[chain].append(pending);
              pending.clear();
            }
            piece[chain].append(s + pos, take);
            if (!hasUpper[chain]) {
              const char* sp = s + pos;
              size_t m = 0;
              for (; m + 8 <= take; m += 8) {
                uint64_t w;
                std::memcpy(&w, sp + m, 8);
                if (w != 0x2d2d2d2d2d2d2d2dULL) { hasUpper[chain] = 1; break; }
              }
              if (!hasUpper[chain]) {
                for (; m < take; ++m) if (sp[m] != '-') { hasUpper[chain] = 1; break; }
              }
            }
            column += (int)take;
            pos += take;
          }
          i = j;
        } else if (c == 2) {
          size_t j = i + 1;
          while (j < n && cls[(unsigned char)s[j]] == 2) ++j;
          pending.append(s + i, j - i);
          i = j;
        } else {
          ++i;
        }
      }
      if (!pending.empty()) piece.back().append(pending);
      for (size_t k = 0; k < nChains; ++k) {
        if (r > 0 && !hasUpper[k] && !keepGapRows) continue;
        const std::string_view chHdr = chai_detail::chaiChainHeaderView(hdr, wantPrefixes[k]);
        appendRec(dstOut[k], chHdr, piece[k].data(), piece[k].size());
      }
      ++r;
    });
  };

  const size_t total = text.size();
  const char* const base = text.data();
  // Partition large inputs cleanly at '\n>' record boundaries and process + assemble in parallel.
  std::vector<size_t> cuts = chai_detail::partitionFastaChunks(base, total, 131072);
  if (cuts.size() >= 3) {
    const size_t nParts = cuts.size() - 1;
    std::vector<std::vector<std::string>> parts(nParts, std::vector<std::string>(nChains));
    detail::parallelFor(nParts, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t p = lo; p < hi; ++p) {
        const size_t beg = cuts[p], end = cuts[p + 1];
        const size_t len = (end > beg && end < total && base[end - 1] == '\n') ? (end - beg - 1) : (end - beg);
        processSlice(base + beg, len, p == 0, parts[p]);
      }
    });
    auto assembleChain = [&](size_t k) {
      size_t totLen = 0;
      for (size_t p = 0; p < nParts; ++p) totLen += parts[p][k].size();
      out[k].reserve(totLen);
      for (size_t p = 0; p < nParts; ++p) {
        const auto& s = parts[p][k];
        if (!s.empty()) out[k].append(s.data(), s.size());
        std::string{}.swap(parts[p][k]);
      }
    };
    if (nChains >= 2) {
      detail::parallelFor(nChains, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t k = lo; k < hi; ++k) assembleChain(k);
      });
    } else {
      assembleChain(0);
    }
    return out;
  }
  processSlice(base, total, true, out);
  return out;
}

// Zero-copy table representation for exportAf3 -> applyChaiMsaFlat: seq views the input A3M strings
// (which must outlive the table) or `storage`/`storageU` for wrapped multi-line records.
struct ChaiFlatRow {
  std::string_view seq;
  uint8_t sourceSlot;  // 0..5 = knownSourceSlot
  int keyInt;          // paired row index (>= 0) or -1
};

struct ChaiFlatTable {
  // (a copy's rows would view the original's storage: moves only)
  ChaiFlatTable() = default;
  ChaiFlatTable(ChaiFlatTable&&) = default;
  ChaiFlatTable& operator=(ChaiFlatTable&&) = default;
  std::vector<ChaiFlatRow> rows;
  std::deque<std::string> storage;
  std::deque<std::string> storageU;
};

inline ChaiFlatTable chaiA3mTableFlat(const std::string& a3m, uint8_t sourceSlot = 5) {
  if (sourceSlot >= 6) throw std::out_of_range("chaiA3mTableFlat: sourceSlot out of range");
  ChaiFlatTable out;
  if (a3m.empty()) return out;
  const char* const lo = a3m.data();
  const char* const hi = lo + a3m.size();
  const std::less_equal<const char*> ptrLe{};
  std::vector<size_t> cuts = chai_detail::partitionFastaChunks(lo, a3m.size(), 131072);
  if (cuts.size() >= 3) {
    const size_t nParts = cuts.size() - 1;
    struct ChunkRes { std::vector<std::string_view> seqs; std::vector<std::pair<size_t, std::string>> wrapped; };
    std::vector<ChunkRes> parts(nParts);
    detail::parallelFor(nParts, 1, [&](size_t pLo, size_t pHi, size_t) {
      for (size_t p = pLo; p < pHi; ++p) {
        const size_t beg = cuts[p], end = cuts[p + 1];
        const size_t len = (end > beg && end < a3m.size() && lo[end - 1] == '\n') ? (end - beg - 1) : (end - beg);
        auto& res = parts[p];
        res.seqs.reserve(len / 128 + 16);
        chai_detail::chaiFastaForEachRange(lo + beg, len, [&](std::string_view, std::string_view seq) {
          if (seq.empty() || (ptrLe(lo, seq.data()) && ptrLe(seq.data(), hi))) {
            res.seqs.push_back(seq);
          } else {
            res.wrapped.emplace_back(res.seqs.size(), std::string(seq.data(), seq.size()));
            res.seqs.push_back({});
          }
        });
      }
    });
    size_t totalRows = 0;
    for (const auto& pr : parts) totalRows += pr.seqs.size();
    out.rows.reserve(totalRows);
    size_t globalIdx = 0;
    for (auto& pr : parts) {
      for (auto& w : pr.wrapped) {
        out.storage.push_back(std::move(w.second));
        pr.seqs[w.first] = out.storage.back();
      }
      for (std::string_view sv : pr.seqs) {
        out.rows.push_back({sv, globalIdx == 0 ? (uint8_t)3 : sourceSlot, -1});
        ++globalIdx;
      }
    }
    return out;
  }
  out.rows.reserve(a3m.size() / 128 + 16);
  size_t i = 0;
  chai_detail::chaiFastaForEach(a3m, [&](std::string_view, std::string_view seq) {
    std::string_view sv = seq;
    if (!seq.empty() && !(ptrLe(lo, seq.data()) && ptrLe(seq.data(), hi))) {
      out.storage.emplace_back(seq.data(), seq.size());
      sv = out.storage.back();
    }
    out.rows.push_back({sv, i == 0 ? (uint8_t)3 : sourceSlot, -1});
    ++i;
  });
  return out;
}

inline ChaiFlatTable chaiServerTableFlat(const std::string& paired, const std::string& unpaired,
                                         bool allowPar = true) {
  ChaiFlatTable out;
  const size_t totalBytes = paired.size() + unpaired.size();
  const bool usePar = allowPar && totalBytes >= 131072;
  const bool mayDedup = !paired.empty() && !unpaired.empty();
  struct RecView { std::string_view seq; uint64_t hash; uint8_t isUniref; uint8_t isGap; };
  struct ChunkOut { std::vector<RecView> recs; std::vector<std::pair<size_t, std::string>> wrapped; };
  const std::less_equal<const char*> ptrLe{};

  auto scanSlice = [&](const char* fullLo, const char* fullHi, const char* sliceData, size_t sliceLen,
                       bool doHash, ChunkOut& dst) {
#if LF_CHAI_X86_AVX512
    const bool useAvx512 = chai_detail::chaiHasAvx512Bw();
#else
    const bool useAvx512 = false;
#endif
#if LF_CHAI_X86_AVX2
    const bool useAvx2 = chai_detail::chaiHasAvx2();
#else
    const bool useAvx2 = false;
#endif
#if LF_CHAI_X86_SSE42 && !defined(__CUDACC__)
    const bool useSse42 = chai_detail::chaiHasSse42();
#else
    const bool useSse42 = false;
#endif
    dst.recs.reserve(sliceLen / 128 + 16);
    chai_detail::chaiFastaForEachRange(sliceData, sliceLen, [&](std::string_view hdr, std::string_view seq) {
      const uint8_t uref = (hdr.size() >= 6 && std::memcmp(hdr.data(), "UniRef", 6) == 0) ? 1 : 0;
      const uint8_t gap = chai_detail::allGapsSvWith(seq, useAvx512, useAvx2) ? 1 : 0;
      const uint64_t h = (!gap && doHash) ? chai_detail::hashBytesWith(reinterpret_cast<const uint8_t*>(seq.data()), seq.size(), useSse42) : 0;
      if (seq.empty() || (ptrLe(fullLo, seq.data()) && ptrLe(seq.data(), fullHi))) {
        dst.recs.push_back({seq, h, uref, gap});
      } else {
        dst.wrapped.emplace_back(dst.recs.size(), std::string(seq.data(), seq.size()));
        dst.recs.push_back({{}, h, uref, gap});
      }
    });
  };

  std::vector<RecView> pViews, uViews;
  if (usePar) {
    std::vector<size_t> pCuts = chai_detail::partitionFastaChunks(paired.data(), paired.size(), 65536);
    std::vector<size_t> uCuts = chai_detail::partitionFastaChunks(unpaired.data(), unpaired.size(), 65536);
    if (pCuts.empty() && !paired.empty()) pCuts = {0, paired.size()};
    if (uCuts.empty() && !unpaired.empty()) uCuts = {0, unpaired.size()};
    const size_t nPC = pCuts.size() >= 2 ? (pCuts.size() - 1) : 0;
    const size_t nUC = uCuts.size() >= 2 ? (uCuts.size() - 1) : 0;
    const size_t nTasks = nPC + nUC;
    if (nTasks > 0) {
      std::vector<ChunkOut> pParts(nPC), uParts(nUC);
      detail::parallelFor(nTasks, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t t = lo; t < hi; ++t) {
          if (t < nPC) {
            const size_t beg = pCuts[t], end = pCuts[t + 1];
            const size_t len = (end > beg && end < paired.size() && paired[end - 1] == '\n') ? (end - beg - 1) : (end - beg);
            scanSlice(paired.data(), paired.data() + paired.size(), paired.data() + beg, len, mayDedup, pParts[t]);
          } else {
            const size_t ut = t - nPC;
            const size_t beg = uCuts[ut], end = uCuts[ut + 1];
            const size_t len = (end > beg && end < unpaired.size() && unpaired[end - 1] == '\n') ? (end - beg - 1) : (end - beg);
            scanSlice(unpaired.data(), unpaired.data() + unpaired.size(), unpaired.data() + beg, len, mayDedup, uParts[ut]);
          }
        }
      });
      auto mergeChunks = [](std::vector<ChunkOut>& parts, std::vector<RecView>& dst, std::deque<std::string>& storage) {
        size_t tot = 0;
        for (const auto& pr : parts) tot += pr.recs.size();
        dst.reserve(tot);
        for (auto& pr : parts) {
          for (auto& w : pr.wrapped) {
            storage.push_back(std::move(w.second));
            pr.recs[w.first].seq = storage.back();
          }
          dst.insert(dst.end(), pr.recs.begin(), pr.recs.end());
        }
      };
      mergeChunks(pParts, pViews, out.storage);
      mergeChunks(uParts, uViews, out.storageU);
    }
  } else {
    auto scanWhole = [&](const std::string& txt, std::vector<RecView>& dst, std::deque<std::string>& storage) {
      if (txt.empty()) return;
      ChunkOut c;
      scanSlice(txt.data(), txt.data() + txt.size(), txt.data(), txt.size(), mayDedup, c);
      for (auto& w : c.wrapped) {
        storage.push_back(std::move(w.second));
        c.recs[w.first].seq = storage.back();
      }
      dst = std::move(c.recs);
    };
    scanWhole(paired, pViews, out.storage);
    scanWhole(unpaired, uViews, out.storageU);
  }

  const size_t nP = pViews.size(), nU = uViews.size();
  if (nP == 0 && nU <= 1) return out;
  const bool needDedup = nP > 0 && nU > 1;
  const size_t totalRecs = nP + (nU > 0 ? nU - 1 : 0);
  out.rows.reserve(totalRecs);
  auto pushRow = [&](const RecView& rv, int keyInt) {
    const uint8_t slot = out.rows.empty() ? (uint8_t)3 : (rv.isUniref ? (uint8_t)5 : (uint8_t)1);
    out.rows.push_back({rv.seq, slot, keyInt});
  };
  if (needDedup) {
    size_t nKeepP = 0;
    for (size_t i = 0; i < nP; ++i) if (!pViews[i].isGap) ++nKeepP;
    chai_detail::FlatStrSet pairedSeqs;
    if (nKeepP > 0) pairedSeqs.init(nKeepP);
    auto getPairedSv = [&](size_t idx) noexcept -> std::string_view { return pViews[idx].seq; };
    for (size_t i = 0; i < nP; ++i) {
      if (pViews[i].isGap) continue;
      if (i + 16 < nP && !pViews[i + 16].isGap) pairedSeqs.prefetchSlot(pViews[i + 16].hash);
      pushRow(pViews[i], (int)i);
      pairedSeqs.insertViewWithHash(getPairedSv, i, pViews[i].hash);
    }
    for (size_t i = 1; i < nU; ++i) {
      if (uViews[i].isGap) continue;
      if (nKeepP > 0) {
        if (i + 16 < nU && !uViews[i + 16].isGap) pairedSeqs.prefetchSlot(uViews[i + 16].hash);
        if (pairedSeqs.containsViewWithHash(getPairedSv, uViews[i].seq, uViews[i].hash)) continue;
      }
      pushRow(uViews[i], -1);
    }
  } else {
    for (size_t i = 0; i < nP; ++i) if (!pViews[i].isGap) pushRow(pViews[i], (int)i);
    for (size_t i = 1; i < nU; ++i) if (!uViews[i].isGap) pushRow(uViews[i], -1);
  }
  return out;
}

// the a3m route: one file, its first record the query and the rest `source`, no key (insert_keys_for_sources
// "uniprot" keys a uniprot file only)
inline std::vector<ChaiTableRow> chaiA3mTable(const std::string& a3m, const std::string& source = "uniref90") {
  ChaiFlatTable flat = chaiA3mTableFlat(a3m, 5);
  std::vector<ChaiTableRow> t(flat.rows.size());
  auto fillRange = [&](size_t lo, size_t hi, size_t) {
    for (size_t k = lo; k < hi; ++k) {
      const auto sv = flat.rows[k].seq;
      t[k].seq.assign(sv.data(), sv.size());
      if (k == 0) t[k].source.assign("query", 5);
      else t[k].source = source;
    }
  };
  if (flat.rows.size() >= 512) detail::parallelFor(flat.rows.size(), 256, fillRange);
  else fillRange(0, flat.rows.size(), 0);
  return t;
}
// the ColabFold-server route (colabfold.py): the paired rows that are not all gaps, keyed by their index in the
// paired a3m; then the unpaired rows after the first, neither all gaps nor among the paired ones; the database
// uniref90 for a UniRef header, else bfd_uniclust; the first row named query whatever it is (with no paired rows
// that is the first HIT - chai-lab 0.6.1 drops the query of a single-protein job, and so does this)
inline std::vector<ChaiTableRow> chaiServerTable(const std::string& paired, const std::string& unpaired) {
  static constexpr const char* kKnownNames[6] = {"BFD", "bfd_uniclust", "mgnify", "query", "uniprot", "uniref90"};
  static constexpr size_t kKnownLens[6] = {3, 12, 6, 5, 7, 8};
  ChaiFlatTable flat = chaiServerTableFlat(paired, unpaired, true);
  std::vector<ChaiTableRow> t(flat.rows.size());
  auto fillRange = [&](size_t lo, size_t hi, size_t) {
    for (size_t k = lo; k < hi; ++k) {
      const ChaiFlatRow& r = flat.rows[k];
      if (r.sourceSlot >= 6) throw std::out_of_range("chaiServerTable: sourceSlot out of range");
      t[k].seq.assign(r.seq.data(), r.seq.size());
      t[k].source.assign(kKnownNames[r.sourceSlot], kKnownLens[r.sourceSlot]);
      if (r.keyInt >= 0) chai_detail::appendUint(t[k].key, (size_t)r.keyInt);
    }
  };
  if (flat.rows.size() >= 256) detail::parallelFor(flat.rows.size(), 256, fillRange);
  else fillRange(0, flat.rows.size(), 0);
  return t;
}

inline int chaiPriority(const std::string& s) {
  switch (chai_detail::knownSourceSlot(s)) {
    case 0: return 3;   // "BFD"
    case 1: return 2;   // "bfd_uniclust"
    case 2: return 4;   // "mgnify"
    case 3: return -1;  // "query"
    case 4: return 1;   // "uniprot"
    case 5: return 0;   // "uniref90"
    default: return 5;
  }
}
inline int chaiSourceInt(const std::string& s) {   // msa_dataset_source_to_int, the query to none (chai-1)
  if (s == "bfd_uniclust") return 0;
  if (s == "mgnify") return 1;
  if (s == "uniref90") return 2;
  if (s == "uniprot") return 3;
  return 4;
}
namespace chai_detail {
static constexpr uint8_t kKnownSourceInt[6] = {4, 0, 1, 4, 3, 2};  // BFD, bfd_uniclust, mgnify, query, uniprot, uniref90

inline std::vector<long> chaiParseFlatIndices(const std::vector<ChaiFlatRow>& rows) {
  static constexpr long kKnownQuota[6] = {5000, 1000000, 5000, 1000000, 50000, 10000};
  static constexpr int kKnownPri[6] = {3, 2, 4, -1, 1, 0};
  std::array<std::vector<long>, 6> knownGroups;
  for (size_t i = 0; i < rows.size(); ++i) {
    const uint8_t slot = rows[i].sourceSlot;
    if (slot >= 6) throw std::out_of_range("chaiParseFlatIndices: sourceSlot out of range");
    knownGroups[slot].push_back((long)i);
  }
  std::vector<long> q;
  std::vector<int> pri;
  q.reserve(rows.size());
  pri.reserve(rows.size());
  for (int s = 0; s < 6; ++s) {
    const auto& g = knownGroups[s];
    const long lim = std::min((long)g.size(), kKnownQuota[s] - 1);
    for (long i = 0; i < lim; ++i) { q.push_back(g[(size_t)i]); pri.push_back(kKnownPri[s]); }
  }
  std::vector<long> perm = npArgsortQuick(pri);
  for (long& idx : perm) idx = q[(size_t)idx];
  return perm;
}

inline std::vector<long> chaiParseIndices(const std::vector<ChaiTableRow>& table) {
  static constexpr const char* kKnownNames[6] = {"BFD", "bfd_uniclust", "mgnify", "query", "uniprot", "uniref90"};
  static constexpr long kKnownQuota[6] = {5000, 1000000, 5000, 1000000, 50000, 10000};
  static constexpr int kKnownPri[6] = {3, 2, 4, -1, 1, 0};

  std::array<std::vector<long>, 6> knownGroups;
  std::map<std::string_view, std::vector<long>> extraGroups;   // (std::map: sorted by name, as groupby)
  for (size_t i = 0; i < table.size(); ++i) {
    const int slot = knownSourceSlot(table[i].source);
    if (slot >= 0) knownGroups[slot].push_back((long)i);
    else extraGroups[table[i].source].push_back((long)i);
  }
  std::vector<long> q;
  std::vector<int> pri;
  q.reserve(table.size());
  pri.reserve(table.size());
  auto appendGroup = [&](const std::vector<long>& g, long take, int p) {
    const long lim = std::min((long)g.size(), take);
    for (long i = 0; i < lim; ++i) {
      q.push_back(g[i]);
      pri.push_back(p);
    }
  };
  if (extraGroups.empty()) {
    for (int s = 0; s < 6; ++s) {
      if (!knownGroups[s].empty()) appendGroup(knownGroups[s], kKnownQuota[s] - 1, kKnownPri[s]);
    }
  } else {
    auto it = extraGroups.begin();
    for (int s = 0; s < 6; ++s) {
      const std::string_view name(kKnownNames[s]);
      while (it != extraGroups.end() && it->first < name) {
        appendGroup(it->second, 1000000 - 1, 5);
        ++it;
      }
      if (!knownGroups[s].empty()) appendGroup(knownGroups[s], kKnownQuota[s] - 1, kKnownPri[s]);
    }
    while (it != extraGroups.end()) {
      appendGroup(it->second, 1000000 - 1, 5);
      ++it;
    }
  }
  std::vector<long> perm = npArgsortQuick(pri);
  for (long& idx : perm) idx = q[idx];
  return perm;
}
}  // namespace chai_detail
// aligned_pqt.py parse_aligned_pqt_to_msa_context: the quota over the groups in sorted name order, then the sort
inline std::vector<ChaiTableRow> chaiParse(const std::vector<ChaiTableRow>& table) {
  std::vector<long> order = chai_detail::chaiParseIndices(table);
  const size_t n = order.size();
  std::vector<ChaiTableRow> out(n);
  if (n >= 1024) {
    detail::parallelFor(n, 256, [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) out[k] = table[(size_t)order[k]];
    });
  } else {
    for (size_t k = 0; k < n; ++k) out[k] = table[(size_t)order[k]];
  }
  return out;
}

// one chain's MSA context over its tokens: tokens, deletions, the key's hash stand-in (an index into a shared key
// table; -1 none) and the database, row-major over `columns` (each token's residue column)
struct ChaiContext {
  int depth = 0, width = 0;
  std::vector<int> tokens, deletions, key, source;
  std::vector<char> mask;
};

// the joined MSA (pair_and_merge_msas, then drop_duplicates) and the profile's rows (each chain deduplicated)
struct ChaiJoined {
  int depth = 0;
  std::vector<int> tokens, deletions, source, paired;   // depth x tokens
  std::vector<char> mask;
};

namespace chai_detail {

struct FlatStrViewIntMap {
  struct Slot { uint64_t hash; std::string_view key; int val; uint8_t used; };
  std::vector<Slot> slots;
  size_t mask = 0;
  size_t count = 0;

  void init(size_t expected) {
    size_t cap = 8;
    const size_t need = expected > (SIZE_MAX >> 2) ? (expected + 1) : std::max<size_t>(8, expected * 2);
    while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    slots.assign(cap, {0, {}, 0, 0});
    mask = cap - 1;
    count = 0;
  }

  void rehash(size_t newCap) {
    std::vector<Slot> old = std::move(slots);
    slots.assign(newCap, {0, {}, 0, 0});
    mask = newCap - 1;
    for (const auto& s : old) {
      if (!s.used) continue;
      size_t idx = (size_t)s.hash & mask;
      while (slots[idx].used) idx = (idx + 1) & mask;
      slots[idx] = s;
    }
  }

  int getOrInsert(std::string_view key, int newVal) {
    if (slots.empty()) init(16);
    if ((count + 1) * 2 > slots.size()) rehash(slots.size() * 2);
    const uint64_t h = hashBytes(reinterpret_cast<const uint8_t*>(key.data()), key.size());
    size_t idx = (size_t)h & mask;
    while (slots[idx].used) {
      if (slots[idx].hash == h && slots[idx].key.size() == key.size() &&
          (key.empty() || std::memcmp(slots[idx].key.data(), key.data(), key.size()) == 0))
        return slots[idx].val;
      idx = (idx + 1) & mask;
    }
    slots[idx] = {h, key, newVal, 1};
    ++count;
    return newVal;
  }
};

// Compact per-chain context used by applyChaiMsa (tokens in 0..31, deletions in 0..255, row-constant key/source/mask=1).
struct ChaiCompactContext {
  int depth = 0, width = 0;
  std::unique_ptr<uint8_t[]> tokens;      // depth x width
  std::unique_ptr<uint8_t[]> deletions;   // depth x width
  std::vector<int> rowKey;                // depth
  std::vector<uint8_t> rowSource;         // depth
};

template <typename KeyAtFn>
inline std::vector<std::vector<int>> computeChaiJoinRows(
    size_t nChains,
    const std::vector<int>& depths,
    const std::vector<int>& widths,
    const std::vector<const uint8_t*>& tokPtrs,
    KeyAtFn&& keyAt,
    int& outDepth) {
  const long FULL_DEPTH = 16384, MAX_PAIRED = 8192;
  const uint64_t QUERY_KEY = packUkey(-999, -999);
  size_t totalDepth = 0;
  int nMsas = 0, queryCount = 0;
  for (size_t c = 0; c < nChains; ++c) {
    totalDepth += (size_t)std::max(0, depths[c]);
    if (depths[c] > 0) ++queryCount;
    if (depths[c] > 1) ++nMsas;
  }

  // Per-chain scan: check if every chain qualifies for the zero-hash dense direct-index fast path
  // (always true for ColabFold server keys 0..maxP with no duplicate keys within a chain).
  struct ChainPrep {
    int maxKey = -1;
    size_t keyedCount = 0;
    bool directOk = true;
    std::vector<int> rowOfKey;   // direct path: key -> row (or -1)
    std::vector<int> keyOrder;   // direct path: non-neg keys in first-seen row order
    FlatU64IntMap ukeys;         // general path
    std::vector<uint64_t> order; // general path
  };
  std::vector<ChainPrep> prep(nChains);
  const bool parChains = nChains >= 2 && totalDepth >= 1024;

  auto scanChain = [&](size_t c) {
    ChainPrep& cp = prep[c];
    const int d = depths[c];
    if (d <= 1) return;
    int maxK = -1;
    size_t kCnt = 0;
    for (int r = 1; r < d; ++r) {
      const int k = keyAt(c, r);
      if (k < 0) continue;
      ++kCnt;
      if (k > maxK) maxK = k;
    }
    cp.maxKey = maxK;
    cp.keyedCount = kCnt;
    if (kCnt == 0) return;
    if ((size_t)maxK > 262144u || (size_t)maxK > (size_t)d * 4 + 1024) {
      cp.directOk = false;
      return;
    }
    cp.rowOfKey.assign((size_t)maxK + 1, -1);
    cp.keyOrder.reserve(kCnt);
    for (int r = 1; r < d; ++r) {
      const int k = keyAt(c, r);
      if (k < 0) continue;
      if (cp.rowOfKey[(size_t)k] >= 0) {
        cp.directOk = false;
        std::vector<int>{}.swap(cp.rowOfKey);
        std::vector<int>{}.swap(cp.keyOrder);
        return;
      }
      cp.rowOfKey[(size_t)k] = r;
      cp.keyOrder.push_back(k);
    }
  };
  for (size_t c = 0; c < nChains; ++c) scanChain(c);

  bool allDirect = true;
  int globalMaxKey = -1;
  size_t totalKeys = 0;
  for (size_t c = 0; c < nChains; ++c) {
    if (!prep[c].directOk) { allDirect = false; break; }
    if (prep[c].maxKey > globalMaxKey) globalMaxKey = prep[c].maxKey;
    totalKeys += prep[c].keyOrder.size();
  }

  if (allDirect) {
    const bool hasQuery = (queryCount > 0 && queryCount >= nMsas);
    std::vector<int> selectedKeys;
    if (globalMaxKey >= 0 && totalKeys > 0) {
      std::vector<int> keyCount((size_t)globalMaxKey + 1, 0);
      std::vector<int> seenKeys;
      seenKeys.reserve(std::min<size_t>(totalKeys, (size_t)globalMaxKey + 1));
      for (size_t c = 0; c < nChains; ++c) {
        for (int k : prep[c].keyOrder) {
          if (keyCount[(size_t)k]++ == 0) seenKeys.push_back(k);
        }
      }
      const size_t maxExtra = (size_t)(MAX_PAIRED - (hasQuery ? 1 : 0));
      selectedKeys.reserve(std::min(seenKeys.size(), maxExtra));
      for (int k : seenKeys) {
        if (keyCount[(size_t)k] >= nMsas && selectedKeys.size() < maxExtra) selectedKeys.push_back(k);
      }
    }
    std::vector<std::vector<int>> rows(nChains);
    std::vector<uint8_t> used;
    outDepth = 0;
    const size_t selTotal = (hasQuery ? 1u : 0u) + selectedKeys.size();
    for (size_t c = 0; c < nChains; ++c) {
      const int d = depths[c];
      auto& rc = rows[c];
      if (d <= 0) {
        rc.assign(std::min<size_t>((size_t)FULL_DEPTH, selTotal), -1);
        outDepth = std::max(outDepth, (int)rc.size());
        continue;
      }
      used.assign((size_t)d, 0);
      rc.reserve(std::min<size_t>((size_t)FULL_DEPTH, selTotal + (size_t)d));
      if (hasQuery) { rc.push_back(0); used[0] = 1; }
      const auto& rok = prep[c].rowOfKey;
      const int rokSz = (int)rok.size();
      for (int k : selectedKeys) {
        const int r = (k < rokSz) ? rok[(size_t)k] : -1;
        rc.push_back(r);
        if (r >= 0) used[(size_t)r] = 1;
      }
      for (int r = 0; r < d && (long)rc.size() < FULL_DEPTH; ++r) {
        if (!used[(size_t)r]) rc.push_back(r);
      }
      if ((long)rc.size() > FULL_DEPTH) rc.resize(FULL_DEPTH);
      outDepth = std::max(outDepth, (int)rc.size());
    }
    return rows;
  }

  // General path (supports duplicate keys with edit-distance tie-breaking and arbitrary sparse keys).
  auto buildGeneralChain = [&](size_t c, bool intraPar) {
    ChainPrep& cp = prep[c];
    const int d = depths[c];
    const int w = widths[c];
    if (d <= 0) return;
    cp.ukeys.init((size_t)std::max(1, d));
    cp.order.reserve((size_t)std::max(1, d));
    cp.ukeys.emplace(QUERY_KEY, 0);
    cp.order.push_back(QUERY_KEY);
    if (d <= 1 || cp.keyedCount == 0) return;

    if (cp.directOk) {
      for (int k : cp.keyOrder) {
        const int r = cp.rowOfKey[(size_t)k];
        const uint64_t u = packUkey(k, 0);
        auto [valPtr, inserted] = cp.ukeys.emplace(u, r);
        if (inserted) cp.order.push_back(u);
        else *valPtr = r;
      }
      std::vector<int>{}.swap(cp.rowOfKey);
      std::vector<int>{}.swap(cp.keyOrder);
      return;
    }

    const uint8_t* qRow = w > 0 ? tokPtrs[c] : nullptr;
    const bool allNonNegSmall = (size_t)cp.maxKey <= (size_t)d * 4 + 1024;
    std::vector<uint64_t> rankOf((size_t)d);
    std::vector<uint8_t> hasRank((size_t)d, 0);
    std::vector<int> idxScratch;
    std::vector<int> editsBuf;

    if (allNonNegSmall) {
      const size_t nKeys = (size_t)cp.maxKey + 1;
      std::vector<int> cnt(nKeys, 0);
      for (int r = 1; r < d; ++r) {
        const int k = keyAt(c, r);
        if (k >= 0) ++cnt[(size_t)k];
      }
      std::vector<size_t> off(nKeys + 1, 0);
      for (size_t k = 0; k < nKeys; ++k) off[k + 1] = off[k] + (cnt[k] > 1 ? (size_t)cnt[k] : 0u);
      const size_t dupEntries = off[nKeys];
      std::vector<int> rowList(dupEntries);
      editsBuf.resize(dupEntries);
      std::vector<size_t> cur(off.begin(), off.end() - 1);
      for (int r = 1; r < d; ++r) {
        const int k = keyAt(c, r);
        if (k < 0) continue;
        if (cnt[(size_t)k] == 1) {
          rankOf[(size_t)r] = packUkey(k, 0);
          hasRank[(size_t)r] = 1;
        } else {
          rowList[cur[(size_t)k]++] = r;
        }
      }
      if (w == 0) {
        std::fill(editsBuf.begin(), editsBuf.end(), 0);
      } else {
        auto computeEdits = [&](size_t lo, size_t hi, size_t) {
#if LF_CHAI_X86_AVX512
          const bool useAvx512 = chaiHasAvx512Bw();
#else
          const bool useAvx512 = false;
#endif
#if LF_CHAI_X86_AVX2
          const bool useAvx2 = chaiHasAvx2();
#else
          const bool useAvx2 = false;
#endif
          const uint8_t* base = tokPtrs[c];
          for (size_t p = lo; p < hi; ++p) {
            const uint8_t* rRow = base + (size_t)rowList[p] * (size_t)w;
            editsBuf[p] = countDiffBytesWith(rRow, qRow, w, useAvx512, useAvx2);
          }
        };
        if (intraPar && dupEntries * (size_t)w >= (size_t)262144 && dupEntries >= 256)
          detail::parallelFor(dupEntries, 256, computeEdits);
        else
          computeEdits(0, dupEntries, 0);
      }
      for (size_t k = 0; k < nKeys; ++k) {
        const size_t s = off[k], e = off[k + 1];
        const size_t n = e - s;
        if (n <= 1) continue;
        idxScratch.resize(n);
        for (size_t i = 0; i < n; ++i) idxScratch[i] = (int)i;
        const int* ed = editsBuf.data() + s;
        std::stable_sort(idxScratch.begin(), idxScratch.end(),
                         [ed](int x, int y) { return ed[x] < ed[y]; });
        for (size_t i = 0; i < n; ++i) {
          const int r = rowList[s + i];
          rankOf[(size_t)r] = packUkey((int)k, idxScratch[i]);
          hasRank[(size_t)r] = 1;
        }
      }
    } else {
      std::unordered_map<int, std::vector<int>> byKey;
      byKey.reserve(cp.keyedCount);
      for (int r = 1; r < d; ++r) {
        const int k = keyAt(c, r);
        if (k >= 0) byKey[k].push_back(r);
      }
      const uint8_t* base = tokPtrs[c];
      for (auto& kv : byKey) {
        // torch.argsort over the edits, zipped with the rows in their own order (chai's: the argsort's VALUES, not
        // the inverse permutation, so with ties or more than one row a key the rank is the sort's index)
        const auto& vec = kv.second;
        const size_t n = vec.size();
        if (n == 1) {
          const int r = vec[0];
          rankOf[(size_t)r] = packUkey(kv.first, 0);
          hasRank[(size_t)r] = 1;
        } else {
          editsBuf.resize(n);
          if (w == 0) {
            std::fill(editsBuf.begin(), editsBuf.end(), 0);
          } else {
            const bool useAvx512 =
#if LF_CHAI_X86_AVX512
                chaiHasAvx512Bw();
#else
                false;
#endif
            const bool useAvx2 =
#if LF_CHAI_X86_AVX2
                chaiHasAvx2();
#else
                false;
#endif
            for (size_t i = 0; i < n; ++i) {
              const uint8_t* rRow = base + (size_t)vec[i] * (size_t)w;
              editsBuf[i] = countDiffBytesWith(rRow, qRow, w, useAvx512, useAvx2);
            }
          }
          idxScratch.resize(n);
          for (size_t i = 0; i < n; ++i) idxScratch[i] = (int)i;
          const int* ed = editsBuf.data();
          std::stable_sort(idxScratch.begin(), idxScratch.end(),
                           [ed](int x, int y) { return ed[x] < ed[y]; });
          for (size_t i = 0; i < n; ++i) {
            const int r = vec[i];
            rankOf[(size_t)r] = packUkey(kv.first, idxScratch[i]);
            hasRank[(size_t)r] = 1;
          }
        }
      }
    }

    for (int r = 1; r < d; ++r) {
      if (!hasRank[(size_t)r]) continue;
      const uint64_t u = rankOf[(size_t)r];
      auto [valPtr, inserted] = cp.ukeys.emplace(u, r);
      if (inserted) cp.order.push_back(u);
      else *valPtr = r;
    }
  };

  if (parChains) {
    detail::parallelFor(nChains, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t c = lo; c < hi; ++c) buildGeneralChain(c, false);
    });
  } else {
    for (size_t c = 0; c < nChains; ++c) buildGeneralChain(c, true);
  }

  size_t totalOrder = 0;
  for (size_t c = 0; c < nChains; ++c) totalOrder += prep[c].order.size();
  FlatU64IntMap count;
  count.init(std::max<size_t>(1, totalOrder));
  std::vector<uint64_t> seen;
  seen.reserve(totalOrder);
  for (size_t c = 0; c < nChains; ++c) {
    for (uint64_t u : prep[c].order) {
      auto [valPtr, inserted] = count.emplace(u, 0);
      if (inserted) seen.push_back(u);
      ++(*valPtr);
    }
  }
  std::vector<uint64_t> selected;
  selected.reserve(std::min<size_t>(seen.size(), (size_t)MAX_PAIRED));
  for (uint64_t u : seen) {
    if (count.findOr(u, 0) >= nMsas && (long)selected.size() < MAX_PAIRED) selected.push_back(u);
  }

  // each chain's rows: the selected ones (a missing one a padding row), then the rest in order, cut at FULL_DEPTH
  std::vector<std::vector<int>> rows(nChains);
  auto assembleRows = [&](size_t c) {
    std::vector<uint8_t> used((size_t)depths[c], 0);
    auto& rc = rows[c];
    rc.reserve(std::min<size_t>((size_t)FULL_DEPTH, selected.size() + (size_t)depths[c]));
    for (uint64_t u : selected) {
      const int r = prep[c].ukeys.findOr(u, -1);
      rc.push_back(r);
      if (r >= 0) used[(size_t)r] = 1;
    }
    for (int r = 0; r < depths[c] && (long)rc.size() < FULL_DEPTH; ++r) {
      if (!used[(size_t)r]) rc.push_back(r);
    }
    if ((long)rc.size() > FULL_DEPTH) rc.resize(FULL_DEPTH);
  };
  if (nChains >= 2 && totalDepth >= 2048) {
    detail::parallelFor(nChains, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t c = lo; c < hi; ++c) assembleRows(c);
    });
  } else {
    for (size_t c = 0; c < nChains; ++c) assembleRows(c);
  }
  outDepth = 0;
  for (size_t c = 0; c < nChains; ++c) outDepth = std::max(outDepth, (int)rows[c].size());
  return rows;
}

// Optional zero-init-free prepack allocators for Chai-1's three output int32 arrays (msaPacked, msaSource, msaPaired).
struct ChaiPrepackAlloc {
  std::function<int*(size_t)> allocPacked;
  std::function<int*(size_t)> allocSource;
  std::function<int*(size_t)> allocPaired;
  bool active() const noexcept { return (bool)allocPacked && (bool)allocSource && (bool)allocPaired; }
};

inline void chaiJoinIntoBatch(Batch& b,
                              const std::vector<ChaiCompactContext>& chains,
                              const std::vector<std::vector<int>>& tokenOf,
                              int tokens,
                              const ChaiPrepackAlloc& prepack = {},
                              const std::vector<std::pair<int, int>>& ligSpans = {},
                              const std::vector<std::vector<uint64_t>>* preChainHashes = nullptr) {
  constexpr uint8_t PAD = 31;                // chai's ':' (32) in this port's alphabet, whose gap 21 is chai's 31
  if (tokens < 0) throw std::invalid_argument("chaiJoinIntoBatch: negative tokens");
  const size_t nChains = chains.size();
  if (tokenOf.size() < nChains) throw std::invalid_argument("chaiJoinIntoBatch: tokenOf shorter than chains");
  for (size_t c = 0; c < nChains; ++c) {
    const ChaiCompactContext& m = chains[c];
    if (m.depth < 0 || m.width < 0) throw std::invalid_argument("chaiJoinIntoBatch: negative chain dimensions");
    if (tokenOf[c].size() < (size_t)m.width)
      throw std::invalid_argument("chaiJoinIntoBatch: tokenOf[c] shorter than chain width");
    for (int k = 0; k < m.width; ++k) {
      if (tokenOf[c][(size_t)k] < 0 || tokenOf[c][(size_t)k] >= tokens)
        throw std::out_of_range("chaiJoinIntoBatch: tokenOf index out of range");
    }
    if (m.depth > 0 && m.width > 0) {
      if (!m.tokens || !m.deletions)
        throw std::invalid_argument("chaiJoinIntoBatch: null token/deletion buffer");
      if (m.rowKey.size() < (size_t)m.depth || m.rowSource.size() < (size_t)m.depth)
        throw std::invalid_argument("chaiJoinIntoBatch: row metadata shorter than chain depth");
    }
  }
  std::vector<int> depths(nChains), widths(nChains);
  std::vector<const uint8_t*> tokPtrs(nChains, nullptr);
  std::vector<uint8_t> isContig(nChains, 0);
  int token0Writers = 0;
  std::vector<uint8_t> coverCnt((size_t)std::max(0, tokens), 0);
  bool allCoveredOnce = tokens > 0;
  for (size_t c = 0; c < nChains; ++c) {
    depths[c] = chains[c].depth;
    widths[c] = chains[c].width;
    tokPtrs[c] = chains[c].tokens.get();
    bool contig = widths[c] > 0 && (int)tokenOf[c].size() == widths[c];
    for (int k = 0; k < widths[c]; ++k) {
      const int t = tokenOf[c][k];
      if (contig && t != tokenOf[c][0] + k) contig = false;
      if (t >= 0 && t < tokens && coverCnt[(size_t)t] < 2) ++coverCnt[(size_t)t];
    }
    isContig[c] = contig ? 1 : 0;
    for (int k = 0; k < widths[c]; ++k) {
      if (tokenOf[c][k] == 0) { ++token0Writers; break; }
    }
  }
  for (int t = 0; t < tokens && allCoveredOnce; ++t) {
    if (coverCnt[(size_t)t] != 1) allCoveredOnce = false;
  }
  int depth = 0;
  std::vector<std::vector<int>> rows = computeChaiJoinRows(
      nChains, depths, widths, tokPtrs,
      [&](size_t c, int r) { return chains[c].width > 0 ? chains[c].rowKey[(size_t)r] : -1; },
      depth);

  const size_t fullCells = (size_t)depth * (size_t)tokens;
  const bool usePrepack = prepack.active();
  bool useHashOnlyDedup = allCoveredOnce && fullCells > 0 &&
                          preChainHashes != nullptr && preChainHashes->size() == nChains;
  for (size_t c = 0; useHashOnlyDedup && c < nChains; ++c) {
    if (widths[c] > 0 && (*preChainHashes)[c].size() != (size_t)depths[c]) useHashOnlyDedup = false;
  }

  // drop_duplicates over the joined tokens: the first of each, in order.
  // With disjoint full coverage and per-chain row hashes, dedup directly over chain slices without
  // materializing, re-hashing, or compacting a full depth x tokens intermediate token matrix.
  std::vector<int> keptRows;
  keptRows.reserve((size_t)depth);
  std::unique_ptr<uint8_t[]> joinedTok;
  uint8_t* msaU8 = nullptr;
  if (useHashOnlyDedup) {
    int maxW = 0;
    for (size_t c = 0; c < nChains; ++c) maxW = std::max(maxW, widths[c]);
    std::vector<uint8_t> padBuf((size_t)maxW, PAD);
    std::vector<uint64_t> padHash(nChains, 0);
    for (size_t c = 0; c < nChains; ++c)
      if (widths[c] > 0) padHash[c] = hashBytes(padBuf.data(), (size_t)widths[c]);
    constexpr uint64_t HK0 = 0x9e3779b97f4a7c15ULL, HK1 = 0xbf58476d1ce4e5b9ULL;
    std::vector<uint64_t> rowHashes((size_t)depth);
    auto hashSlice = [&](size_t lo, size_t hi, size_t) {
      for (size_t i = lo; i < hi; ++i) {
        uint64_t h = HK0;
        for (size_t c = 0; c < nChains; ++c) {
          if (widths[c] == 0) continue;
          const int r = (i < rows[c].size()) ? rows[c][i] : -1;
          h = (h ^ ((r >= 0) ? (*preChainHashes)[c][(size_t)r] : padHash[c])) * HK1;
          h ^= h >> 31;
        }
        rowHashes[i] = hashU64(h);
      }
    };
    if ((size_t)depth * nChains >= 262144 && depth >= 2048) detail::parallelFor((size_t)depth, 512, hashSlice);
    else hashSlice(0, (size_t)depth, 0);
    auto rowsEqual = [&](int a, int bRow) -> bool {
      for (size_t c = 0; c < nChains; ++c) {
        const int w = widths[c];
        if (w == 0) continue;
        const int ra = ((size_t)a < rows[c].size()) ? rows[c][(size_t)a] : -1;
        const int rb = ((size_t)bRow < rows[c].size()) ? rows[c][(size_t)bRow] : -1;
        if (ra == rb || (ra < 0 && rb < 0)) continue;
        if (ra >= 0 && rb >= 0) {
          if ((*preChainHashes)[c][(size_t)ra] != (*preChainHashes)[c][(size_t)rb]) return false;
          if (std::memcmp(tokPtrs[c] + (size_t)ra * (size_t)w,
                          tokPtrs[c] + (size_t)rb * (size_t)w, (size_t)w) != 0) return false;
        } else {
          const int r = (ra >= 0) ? ra : rb;
          if ((*preChainHashes)[c][(size_t)r] != padHash[c]) return false;
          const uint8_t* p = tokPtrs[c] + (size_t)r * (size_t)w;
          for (int k = 0; k < w; ++k) if (p[k] != PAD) return false;
        }
      }
      return true;
    };
    struct Slot { uint64_t hash; int row; };
    size_t cap = 8;
    const size_t need = (size_t)depth > (SIZE_MAX >> 2) ? ((size_t)depth + 1) : std::max<size_t>(8, (size_t)depth * 2);
    while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    std::vector<Slot> slots(cap, {0, -1});
    const size_t mask = cap - 1;
    for (int r = 0; r < depth; ++r) {
      if (r + 16 < depth) chaiPrefetchWrite(&slots[(size_t)rowHashes[(size_t)(r + 16)] & mask]);
      const uint64_t h = rowHashes[(size_t)r];
      size_t idx = (size_t)h & mask;
      bool dup = false;
      while (slots[idx].row >= 0) {
        if (slots[idx].hash == h && rowsEqual(slots[idx].row, r)) { dup = true; break; }
        idx = (idx + 1) & mask;
      }
      if (!dup) { slots[idx] = {h, r}; keptRows.push_back(r); }
    }
  } else {
    if (usePrepack) {
      if (fullCells > 0) { joinedTok.reset(new uint8_t[fullCells]); msaU8 = joinedTok.get(); }
    } else {
      b.msa.resize(fullCells);
      msaU8 = reinterpret_cast<uint8_t*>(b.msa.data());
    }
    if (fullCells > 0) {
      auto scatterMsaRows = [&](size_t lo, size_t hi, size_t) {
        if (!allCoveredOnce) std::memset(msaU8 + lo * (size_t)tokens, PAD, (hi - lo) * (size_t)tokens);
        for (size_t i = lo; i < hi; ++i) {
          uint8_t* dst = msaU8 + i * (size_t)tokens;
          for (size_t c = 0; c < nChains; ++c) {
            const ChaiCompactContext& m = chains[c];
            if (m.width == 0) continue;
            const int* tokMap = tokenOf[c].data();
            const int r = (i < rows[c].size()) ? rows[c][i] : -1;
            const size_t w = (size_t)m.width;
            if (r < 0) {
              if (allCoveredOnce) {
                if (isContig[c]) std::memset(dst + (size_t)tokMap[0], PAD, w);
                else for (int k = 0; k < m.width; ++k) dst[tokMap[k]] = PAD;
              }
              continue;
            }
            const uint8_t* src = m.tokens.get() + (size_t)r * w;
            if (isContig[c]) std::memcpy(dst + (size_t)tokMap[0], src, w);
            else for (int k = 0; k < m.width; ++k) dst[tokMap[k]] = src[k];
          }
        }
      };
      if (fullCells >= (size_t)262144 && depth >= 256)
        detail::parallelFor((size_t)depth, 128, scatterMsaRows);
      else
        scatterMsaRows(0, (size_t)depth, 0);
    }

    FlatByteRowSet distinct;
    distinct.init(msaU8, (size_t)tokens, (size_t)depth);
    if (fullCells >= (size_t)262144 && depth >= 256) {
      std::vector<uint64_t> rowHashes((size_t)depth);
      detail::parallelFor((size_t)depth, 128, [&](size_t lo, size_t hi, size_t) {
        for (size_t r = lo; r < hi; ++r) rowHashes[r] = hashBytes(msaU8 + r * (size_t)tokens, (size_t)tokens);
      });
      for (int r = 0; r < depth; ++r) {
        if (r + 16 < depth) distinct.prefetchSlot(rowHashes[(size_t)(r + 16)]);
        if (distinct.insertWithHash(r, rowHashes[(size_t)r])) keptRows.push_back(r);
      }
    } else {
      for (int r = 0; r < depth; ++r) if (distinct.insert(r)) keptRows.push_back(r);
    }
    joinedTok.reset();
  }

  const int outDepth = (int)keptRows.size();
  const size_t totalCells = (size_t)outDepth * (size_t)tokens;
  b.sequences = outDepth;

  int* pkDst = nullptr;
  int* srcDst = nullptr;
  int* prDst = nullptr;
  if (usePrepack) {
    std::vector<int8_t>{}.swap(b.msa);
    std::vector<uint8_t>{}.swap(b.msaMask);
    std::vector<uint8_t>{}.swap(b.deletionMatrix);
    std::vector<int>{}.swap(b.msaSource);
    std::vector<int>{}.swap(b.msaPaired);
    if (outDepth == 0 || tokens == 0) return;
    pkDst = prepack.allocPacked(totalCells);
    srcDst = prepack.allocSource(totalCells);
    prDst = prepack.allocPaired(totalCells);
  } else {
    auto compactOrResizeMsa = [&]() {
      if (useHashOnlyDedup) {
        b.msa.resize(totalCells);
      } else {
        if (tokens > 0 && outDepth < depth) {
          for (int outR = 0; outR < outDepth; ++outR) {
            const int r = keptRows[outR];
            if (outR != r)
              std::memcpy(msaU8 + (size_t)outR * (size_t)tokens, msaU8 + (size_t)r * (size_t)tokens, (size_t)tokens);
          }
        }
        b.msa.resize(totalCells);
      }
    };
    if (allCoveredOnce) {
      if (totalCells >= (size_t)262144) {
        detail::parallelFor(5, 1, [&](size_t lo, size_t hi, size_t) {
          for (size_t k = lo; k < hi; ++k) {
            if (k == 0) b.msaSource.resize(totalCells);
            else if (k == 1) { b.msaPaired.clear(); b.msaPaired.resize(totalCells); }
            else if (k == 2) { b.msaMask.clear(); b.msaMask.resize(totalCells); }
            else if (k == 3) { b.deletionMatrix.clear(); b.deletionMatrix.resize(totalCells); }
            else compactOrResizeMsa();
          }
        });
      } else {
        compactOrResizeMsa();
        b.msaMask.clear(); b.msaMask.resize(totalCells);
        b.deletionMatrix.clear(); b.deletionMatrix.resize(totalCells);
        b.msaSource.resize(totalCells);
        b.msaPaired.clear(); b.msaPaired.resize(totalCells);
      }
    } else {
      if (totalCells >= (size_t)262144) {
        detail::parallelFor(5, 1, [&](size_t lo, size_t hi, size_t) {
          for (size_t k = lo; k < hi; ++k) {
            if (k == 0) b.msaSource.assign(totalCells, 4);
            else if (k == 1) b.msaPaired.assign(totalCells, 0);
            else if (k == 2) b.msaMask.assign(totalCells, 0);
            else if (k == 3) b.deletionMatrix.assign(totalCells, 0);
            else compactOrResizeMsa();
          }
        });
      } else {
        compactOrResizeMsa();
        b.msaMask.assign(totalCells, 0);
        b.deletionMatrix.assign(totalCells, 0);
        b.msaSource.assign(totalCells, 4);
        b.msaPaired.assign(totalCells, 0);
      }
    }
    if (outDepth == 0 || tokens == 0) return;
  }

  // Find owners of token 0 (in ascending chain order so the last writer wins).
  std::vector<size_t> owners0;
  if (token0Writers > 0) {
    for (size_t c = 0; c < nChains; ++c) {
      if (chains[c].width == 0) continue;
      for (int k = 0; k < chains[c].width; ++k) {
        if (tokenOf[c][k] == 0) { owners0.push_back(c); break; }
      }
    }
  }

  // Row-outer, chain-inner scatter keeps each output row hot in L1 cache and packs directly into output/prepack arrays.
  const bool fastExact = allCoveredOnce;
  const bool writeMsaInScatter = (!usePrepack && useHashOnlyDedup);
#if LF_CHAI_X86_AVX512
  const bool useAvx512 = chaiHasAvx512Bw();
#else
  const bool useAvx512 = false;
#endif
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chaiHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  auto scatterRest = [&](size_t lo, size_t hi, size_t) {
    for (size_t outRu = lo; outRu < hi; ++outRu) {
      const size_t i = (size_t)keptRows[outRu];
      const size_t rowBase = outRu * (size_t)tokens;
      int rowKey0 = -1;
      for (size_t oc : owners0) {
        if (i < rows[oc].size()) {
          const int r = rows[oc][i];
          if (r >= 0) rowKey0 = chains[oc].rowKey[(size_t)r];
        }
      }
      int* pkRow = pkDst ? (pkDst + rowBase) : nullptr;
      int* rowSrc = (pkDst ? srcDst : b.msaSource.data()) + rowBase;
      int* rowPaired = (pkDst ? prDst : b.msaPaired.data()) + rowBase;
      int8_t* msaRow = writeMsaInScatter ? (b.msa.data() + rowBase) : nullptr;
      uint8_t* rowDel = pkDst ? nullptr : (b.deletionMatrix.data() + rowBase);
      uint8_t* rowMask = pkDst ? nullptr : (b.msaMask.data() + rowBase);
      if (pkRow && !fastExact) {
        fillInt32With(pkRow, (size_t)tokens, (int)PAD, useAvx512, useAvx2);
        fillInt32With(rowSrc, (size_t)tokens, 4, useAvx512, useAvx2);
        fillInt32With(rowPaired, (size_t)tokens, 0, useAvx512, useAvx2);
      }
      for (size_t c = 0; c < nChains; ++c) {
        const ChaiCompactContext& m = chains[c];
        if (m.width == 0) continue;
        const int* tokMap = tokenOf[c].data();
        const size_t w = (size_t)m.width;
        const int r = (i < rows[c].size()) ? rows[c][i] : -1;
        if (r < 0) {
          if (!fastExact) continue;
          if (isContig[c]) {
            const int dst0 = tokMap[0];
            if (pkRow) { fillInt32With(pkRow + dst0, w, (int)PAD, useAvx512, useAvx2); fillInt32With(rowPaired + dst0, w, 0, useAvx512, useAvx2); }
            else if (msaRow) std::memset(msaRow + dst0, PAD, w);
            fillInt32With(rowSrc + dst0, w, 4, useAvx512, useAvx2);
          } else {
            for (int k = 0; k < m.width; ++k) {
              const int t = tokMap[k];
              if (pkRow) { pkRow[t] = (int)PAD; rowPaired[t] = 0; }
              else if (msaRow) msaRow[t] = (int8_t)PAD;
              rowSrc[t] = 4;
            }
          }
          continue;
        }
        const int srcVal = (int)m.rowSource[(size_t)r];
        const int kVal = m.rowKey[(size_t)r];
        const int pVal = (kVal >= 0 && kVal == rowKey0) ? 1 : 0;
        const uint8_t* tSrc = m.tokens.get() + (size_t)r * w;
        const uint8_t* dSrc = m.deletions.get() + (size_t)r * w;
        if (isContig[c]) {
          const int dst0 = tokMap[0];
          if (pkRow) {
            packChaiRunWith(pkRow + dst0, tSrc, dSrc, w, useAvx512, useAvx2);
            fillInt32With(rowSrc + dst0, w, srcVal, useAvx512, useAvx2);
            fillInt32With(rowPaired + dst0, w, pVal, useAvx512, useAvx2);
          } else {
            if (msaRow) std::memcpy(msaRow + dst0, tSrc, w);
            std::memcpy(rowDel + dst0, dSrc, w);
            std::memset(rowMask + dst0, 1, w);
            fillInt32With(rowSrc + dst0, w, srcVal, useAvx512, useAvx2);
            if (pVal != 0 || !fastExact) fillInt32With(rowPaired + dst0, w, pVal, useAvx512, useAvx2);
          }
        } else {
          for (int k = 0; k < m.width; ++k) {
            const int t = tokMap[k];
            if (pkRow) {
              pkRow[t] = (int)tSrc[k] | ((int)dSrc[k] << 8) | (1 << 16);
              rowPaired[t] = pVal;
            } else {
              if (msaRow) msaRow[t] = (int8_t)tSrc[k];
              rowDel[t] = dSrc[k];
              rowMask[t] = 1;
              if (pVal != 0 || !fastExact) rowPaired[t] = pVal;
            }
            rowSrc[t] = srcVal;
          }
        }
      }
      if (!ligSpans.empty()) {
        const int ligTok = (outRu == 0) ? 20 : 31;
        if (pkRow) {
          for (const auto& sp : ligSpans)
            for (int t = sp.first; t < sp.second; ++t) pkRow[t] = (pkRow[t] & ~0xFF) | ligTok;
        } else {
          int8_t* ligRow = b.msa.data() + rowBase;
          for (const auto& sp : ligSpans)
            std::memset(ligRow + sp.first, (unsigned char)ligTok, (size_t)(sp.second - sp.first));
        }
      }
    }
  };
  if (totalCells >= (size_t)262144 && outDepth >= 256)
    detail::parallelFor((size_t)outDepth, 128, scatterRest);
  else
    scatterRest(0, (size_t)outDepth, 0);
}

}  // namespace chai_detail

inline ChaiJoined chaiJoin(const std::vector<ChaiContext>& chains, const std::vector<std::vector<int>>& tokenOf,
                           int tokens) {
  constexpr int PAD = 31;                    // chai's ':' (32) in this port's alphabet, whose gap 21 is chai's 31
  if (tokens < 0) throw std::invalid_argument("chaiJoin: negative tokens");
  const size_t nChains = chains.size();
  if (tokenOf.size() < nChains) throw std::invalid_argument("chaiJoin: tokenOf shorter than chains");
  for (size_t c = 0; c < nChains; ++c) {
    const ChaiContext& m = chains[c];
    if (m.depth < 0 || m.width < 0) throw std::invalid_argument("chaiJoin: negative chain dimensions");
    if (tokenOf[c].size() < (size_t)m.width)
      throw std::invalid_argument("chaiJoin: tokenOf[c] shorter than chain width");
    for (int k = 0; k < m.width; ++k) {
      if (tokenOf[c][(size_t)k] < 0 || tokenOf[c][(size_t)k] >= tokens)
        throw std::out_of_range("chaiJoin: tokenOf index out of range");
    }
    const size_t cells = (size_t)m.depth * (size_t)m.width;
    if (m.tokens.size() < cells || m.deletions.size() < cells || m.mask.size() < cells ||
        m.source.size() < cells || m.key.size() < cells) {
      throw std::invalid_argument("chaiJoin: chain buffers shorter than depth * width");
    }
  }
  // Fast path when all chain tokens fit in uint8_t (0..255, always true for amino/gap/pad codes).
  // Fuse range check and narrowing into one pass (parallelized across chains for large inputs).
  std::vector<int> depths(nChains), widths(nChains);
  size_t totalInToks = 0;
  for (size_t c = 0; c < nChains; ++c) {
    depths[c] = chains[c].depth;
    widths[c] = chains[c].width;
    totalInToks += chains[c].tokens.size();
  }
  std::atomic<uint8_t> allByteTok{1};
  std::vector<std::vector<uint8_t>> byteTok(nChains);
  std::vector<const uint8_t*> tokPtrs(nChains, nullptr);
  auto cvtChain = [&](size_t c) {
    if (!allByteTok.load(std::memory_order_relaxed)) return;
    const auto& src = chains[c].tokens;
    const size_t n = src.size();
    auto& dst = byteTok[c];
    dst.resize(n);
    const int* sp = src.data();
    uint8_t* dp = dst.data();
    uint32_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t v = (uint32_t)sp[i];
      bad |= (v & ~255u);
      dp[i] = (uint8_t)v;
    }
    if (bad != 0u) allByteTok.store(0, std::memory_order_relaxed);
    else tokPtrs[c] = dp;
  };
  if (nChains >= 2 && totalInToks >= 131072) {
    detail::parallelFor(nChains, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t c = lo; c < hi; ++c) cvtChain(c);
    });
  } else {
    for (size_t c = 0; c < nChains; ++c) cvtChain(c);
  }
  if (allByteTok.load(std::memory_order_relaxed)) {
    int depth = 0;
    std::vector<std::vector<int>> rows = chai_detail::computeChaiJoinRows(
        nChains, depths, widths, tokPtrs,
        [&](size_t c, int r) { return chains[c].width > 0 ? chains[c].key[(size_t)r * (size_t)chains[c].width] : -1; },
        depth);
    const size_t fullCells = (size_t)depth * (size_t)tokens;
    std::vector<uint8_t> tok(fullCells, (uint8_t)PAD);
    if (fullCells > 0) {
      auto scatterTok = [&](size_t lo, size_t hi, size_t) {
        for (size_t i = lo; i < hi; ++i) {
          uint8_t* dst = tok.data() + i * (size_t)tokens;
          for (size_t c = 0; c < nChains; ++c) {
            const ChaiContext& m = chains[c];
            if (m.width == 0 || i >= rows[c].size()) continue;
            const int r = rows[c][i];
            if (r < 0) continue;
            const int* tokMap = tokenOf[c].data();
            const uint8_t* src = byteTok[c].data() + (size_t)r * (size_t)m.width;
            for (int k = 0; k < m.width; ++k) dst[tokMap[k]] = src[k];
          }
        }
      };
      if (fullCells >= (size_t)262144 && depth >= 256)
        detail::parallelFor((size_t)depth, 128, scatterTok);
      else
        scatterTok(0, (size_t)depth, 0);
    }
    chai_detail::FlatByteRowSet distinct;
    distinct.init(tok.data(), (size_t)tokens, (size_t)depth);
    std::vector<int> keptRows;
    keptRows.reserve((size_t)depth);
    if (fullCells >= (size_t)262144 && depth >= 256) {
      std::vector<uint64_t> rowHashes((size_t)depth);
#if LF_CHAI_X86_SSE42 && !defined(__CUDACC__)
      const bool useSse42 = chai_detail::chaiHasSse42();
#else
      const bool useSse42 = false;
#endif
      detail::parallelFor((size_t)depth, 128, [&](size_t lo, size_t hi, size_t) {
        for (size_t r = lo; r < hi; ++r)
          rowHashes[r] = chai_detail::hashBytesWith(tok.data() + r * (size_t)tokens, (size_t)tokens, useSse42);
      });
      for (int r = 0; r < depth; ++r) {
        if (r + 16 < depth) distinct.prefetchSlot(rowHashes[(size_t)(r + 16)]);
        if (distinct.insertWithHash(r, rowHashes[(size_t)r])) keptRows.push_back(r);
      }
    } else {
      for (int r = 0; r < depth; ++r) if (distinct.insert(r)) keptRows.push_back(r);
    }
    ChaiJoined j;
    j.depth = (int)keptRows.size();
    const size_t totalCells = (size_t)j.depth * (size_t)tokens;
    if (totalCells >= (size_t)262144) {
      detail::parallelFor(5, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t k = lo; k < hi; ++k) {
          if (k == 0) j.tokens.resize(totalCells);
          else if (k == 1) j.deletions.assign(totalCells, 0);
          else if (k == 2) j.mask.assign(totalCells, 0);
          else if (k == 3) j.source.assign(totalCells, 4);
          else j.paired.assign(totalCells, 0);
        }
      });
    } else {
      j.tokens.resize(totalCells);
      j.deletions.assign(totalCells, 0);
      j.mask.assign(totalCells, 0);
      j.source.assign(totalCells, 4);
      j.paired.assign(totalCells, 0);
    }
    if (j.depth == 0 || tokens == 0) return j;
    auto scatterJoined = [&](size_t lo, size_t hi, size_t) {
      std::vector<int> rowKey((size_t)tokens, -1);
      for (size_t outR = lo; outR < hi; ++outR) {
        const int r = keptRows[outR];
        const size_t dstOff = outR * (size_t)tokens;
        const uint8_t* tSrc = tok.data() + (size_t)r * (size_t)tokens;
        for (int t = 0; t < tokens; ++t) j.tokens[dstOff + (size_t)t] = (int)tSrc[t];
        std::fill(rowKey.begin(), rowKey.end(), -1);
        for (size_t c = 0; c < nChains; ++c) {
          if ((size_t)r >= rows[c].size()) continue;
          const int sr = rows[c][(size_t)r];
          if (sr < 0) continue;
          const ChaiContext& m = chains[c];
          const int* tokMap = tokenOf[c].data();
          const size_t srcBase = (size_t)sr * (size_t)m.width;
          for (int k = 0; k < m.width; ++k) {
            const int t = tokMap[k];
            const size_t from = srcBase + (size_t)k;
            const size_t at = dstOff + (size_t)t;
            j.deletions[at] = m.deletions[from];
            j.mask[at] = m.mask[from];
            j.source[at] = m.mask[from] ? m.source[from] : 4;
            rowKey[(size_t)t] = m.key[from];
          }
        }
        const int rowKey0 = rowKey[0];
        for (int t = 0; t < tokens; ++t) {
          const size_t at = dstOff + (size_t)t;
          j.paired[at] = j.mask[at] && rowKey[(size_t)t] >= 0 && rowKey[(size_t)t] == rowKey0 ? 1 : 0;
        }
      }
    };
    if (totalCells >= (size_t)262144 && j.depth >= 256)
      detail::parallelFor((size_t)j.depth, 128, scatterJoined);
    else
      scatterJoined(0, (size_t)j.depth, 0);
    return j;
  }

  // Fallback for arbitrary int token values outside 0..255.
  const long FULL_DEPTH = 16384, MAX_PAIRED = 8192;
  // prepair_ukey: (key, rank among the chain's rows with that key by edit distance to its query) -> row
  using Ukey = std::pair<int, int>;
  struct UkeyHash {
    size_t operator()(const Ukey& u) const {
      return (size_t)chai_detail::hashU64(chai_detail::packUkey(u.first, u.second));
    }
  };
  const Ukey QUERY{-999, -999};
  std::vector<std::unordered_map<Ukey, int, UkeyHash>> ukeys(chains.size());
  std::vector<std::vector<Ukey>> order(chains.size());
  for (size_t c = 0; c < chains.size(); ++c) {
    const ChaiContext& m = chains[c];
    if (m.depth <= 0) continue;
    std::unordered_map<int, std::vector<std::pair<int, int>>> byKey;   // key -> (edit distance, row)
    byKey.reserve((size_t)m.depth);
    const int* qRow = m.tokens.data();
    for (int r = 1; r < m.depth; ++r) {
      if (m.width == 0) break;
      int edits = 0;
      const int* rRow = m.tokens.data() + (size_t)r * m.width;
      for (int k = 0; k < m.width; ++k) edits += rRow[k] != qRow[k];
      byKey[m.key[(size_t)r * m.width]].push_back({edits, r});
    }
    std::vector<Ukey> rankOf((size_t)m.depth);
    for (auto& kv : byKey) {
      // torch.argsort over the edits, zipped with the rows in their own order (chai's: the argsort's VALUES, not
      // the inverse permutation, so with ties or more than one row a key the rank is the sort's index)
      const size_t n = kv.second.size();
      if (n == 1) {
        rankOf[kv.second[0].second] = {kv.first, 0};
      } else {
        std::vector<int> idx(n);
        for (size_t i = 0; i < n; ++i) idx[i] = (int)i;
        std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return kv.second[x].first < kv.second[y].first; });
        for (size_t i = 0; i < n; ++i) rankOf[kv.second[i].second] = {kv.first, idx[i]};
      }
    }
    ukeys[c].reserve((size_t)m.depth);
    order[c].reserve((size_t)m.depth);
    ukeys[c][QUERY] = 0; order[c].push_back(QUERY);
    for (int r = 1; r < m.depth; ++r) {
      if (m.width == 0 || m.key[(size_t)r * m.width] < 0) continue;
      Ukey u = rankOf[r];
      auto [it, inserted] = ukeys[c].emplace(u, r);
      if (inserted) order[c].push_back(u);
      else it->second = r;
    }
  }
  int nMsas = 0;
  for (auto& m : chains) nMsas += m.depth > 1;
  std::unordered_map<Ukey, int, UkeyHash> count;
  std::vector<Ukey> seen;
  for (size_t c = 0; c < chains.size(); ++c) {
    count.reserve(count.size() + order[c].size());
    for (auto& u : order[c]) {
      auto [it, inserted] = count.emplace(u, 0);
      if (inserted) seen.push_back(u);
      ++it->second;
    }
  }
  std::vector<Ukey> selected;
  selected.reserve(std::min<size_t>(seen.size(), (size_t)MAX_PAIRED));
  for (auto& u : seen) if (count[u] >= nMsas && (long)selected.size() < MAX_PAIRED) selected.push_back(u);
  // each chain's rows: the selected ones (a missing one a padding row), then the rest in order, cut at FULL_DEPTH
  std::vector<std::vector<int>> rows(chains.size());
  int depth = 0;
  for (size_t c = 0; c < chains.size(); ++c) {
    std::vector<uint8_t> used((size_t)chains[c].depth, 0);
    rows[c].reserve(std::min<size_t>((size_t)FULL_DEPTH, selected.size() + (size_t)chains[c].depth));
    for (auto& u : selected) {
      auto it = ukeys[c].find(u);
      int r = it == ukeys[c].end() ? -1 : it->second;
      rows[c].push_back(r);
      if (r >= 0) used[r] = 1;
    }
    for (int r = 0; r < chains[c].depth && (long)rows[c].size() < FULL_DEPTH; ++r)
      if (!used[r]) rows[c].push_back(r);
    if ((long)rows[c].size() > FULL_DEPTH) rows[c].resize(FULL_DEPTH);
    depth = std::max(depth, (int)rows[c].size());
  }
  ChaiJoined j;
  std::vector<int> tok((size_t)depth * (size_t)tokens, PAD);
  std::vector<int> del((size_t)depth * (size_t)tokens, 0), src((size_t)depth * (size_t)tokens, 4),
                   key((size_t)depth * (size_t)tokens, -1);
  std::vector<char> mask((size_t)depth * (size_t)tokens, 0);
  for (size_t c = 0; c < chains.size(); ++c) {
    const ChaiContext& m = chains[c];
    const int* tokMap = tokenOf[c].data();
    for (size_t i = 0; i < rows[c].size(); ++i) {
      int r = rows[c][i];
      if (r < 0) continue;
      const size_t dstBase = i * (size_t)tokens, srcBase = (size_t)r * (size_t)m.width;
      for (int k = 0; k < m.width; ++k) {
        size_t at = dstBase + (size_t)tokMap[k], from = srcBase + (size_t)k;
        tok[at] = m.tokens[from]; del[at] = m.deletions[from]; src[at] = m.source[from];
        key[at] = m.key[from]; mask[at] = m.mask[from];
      }
    }
  }
  // drop_duplicates over the joined tokens: the first of each, in order
  struct RowHash {
    const int* base;
    size_t width;
    size_t operator()(int r) const {
      const uint8_t* p = width ? reinterpret_cast<const uint8_t*>(base + (size_t)r * width) : nullptr;
      return (size_t)chai_detail::hashBytes(p, width * sizeof(int));
    }
  };
  struct RowEq {
    const int* base;
    size_t width;
    bool operator()(int a, int b) const {
      return width == 0 || std::memcmp(base + (size_t)a * width, base + (size_t)b * width, width * sizeof(int)) == 0;
    }
  };
  std::unordered_set<int, RowHash, RowEq> distinct((size_t)depth + 1, RowHash{tok.data(), (size_t)tokens}, RowEq{tok.data(), (size_t)tokens});
  std::vector<int> keptRows;
  keptRows.reserve((size_t)depth);
  for (int r = 0; r < depth; ++r) {
    if (distinct.insert(r).second) keptRows.push_back(r);
  }
  j.depth = (int)keptRows.size();
  const size_t totalCells = (size_t)j.depth * (size_t)tokens;
  j.tokens.resize(totalCells);
  j.deletions.resize(totalCells);
  j.mask.resize(totalCells);
  j.source.resize(totalCells);
  j.paired.resize(totalCells);
  for (int outR = 0; outR < j.depth; ++outR) {
    const int r = keptRows[outR];
    const size_t srcOff = (size_t)r * (size_t)tokens, dstOff = (size_t)outR * (size_t)tokens;
    if (tokens > 0) {
      std::memcpy(j.tokens.data() + dstOff, tok.data() + srcOff, (size_t)tokens * sizeof(int));
      std::memcpy(j.deletions.data() + dstOff, del.data() + srcOff, (size_t)tokens * sizeof(int));
      std::memcpy(j.mask.data() + dstOff, mask.data() + srcOff, (size_t)tokens);
      const int rowKey0 = key[srcOff];
      for (int t = 0; t < tokens; ++t) {
        const size_t at = srcOff + (size_t)t, d = dstOff + (size_t)t;
        j.source[d] = mask[at] ? src[at] : 4;
        j.paired[d] = mask[at] && key[at] >= 0 && key[at] == rowKey0 ? 1 : 0;
      }
    }
  }
  return j;
}

}  // namespace lf
