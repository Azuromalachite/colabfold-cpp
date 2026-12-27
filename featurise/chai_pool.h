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
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "featurise.h"

#if defined(__CUDACC__)
#undef LF_CHAI_X86_AVX2
#define LF_CHAI_X86_AVX2 0
#undef LF_CHAI_X86_SSE42
#define LF_CHAI_X86_SSE42 0
#else
#if !defined(LF_CHAI_X86_AVX2)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_CHAI_X86_AVX2 1
#else
#define LF_CHAI_X86_AVX2 0
#endif
#endif
#if !defined(LF_CHAI_X86_SSE42)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_CHAI_X86_SSE42 1
#else
#define LF_CHAI_X86_SSE42 0
#endif
#endif
#endif
#if (LF_CHAI_X86_AVX2 || LF_CHAI_X86_SSE42) && !defined(__CUDACC__)
#include <immintrin.h>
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
inline bool chaiHasSse42() noexcept {
  static const bool yes = [] {
#if defined(__SSE4_2__)
    return true;
#else
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("sse4.2") != 0;
#endif
  }();
  return yes;
}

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

inline uint64_t hashBytes(const uint8_t* p, size_t n) noexcept {
#if LF_CHAI_X86_SSE42 && !defined(__CUDACC__)
  if (chaiHasSse42()) return hashBytesCrc32(p, n);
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

inline constexpr std::array<uint64_t, 256> makeChaiCompact8Lut() noexcept {
  std::array<uint64_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    uint64_t word = 0x8080808080808080ULL;
    int out = 0;
    for (int b = 0; b < 8; ++b) {
      if ((m >> b) & 1) {
        word = (word & ~(0xFFULL << (out * 8))) | ((uint64_t)b << (out * 8));
        ++out;
      }
    }
    t[(size_t)m] = word;
  }
  return t;
}

inline constexpr std::array<uint8_t, 256> makeChaiPopcnt8Lut() noexcept {
  std::array<uint8_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    uint8_t c = 0;
    for (int b = 0; b < 8; ++b) c += (uint8_t)((m >> b) & 1);
    t[(size_t)m] = c;
  }
  return t;
}

inline constexpr auto CHAI_COMPACT8_LUT = makeChaiCompact8Lut();
inline constexpr auto CHAI_POPCNT8_LUT = makeChaiPopcnt8Lut();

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
inline bool chaiHasAvx2() {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
}

__attribute__((target("avx2")))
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
__attribute__((target("avx2")))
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
    const int cnt = chaiPopcnt32(aMask);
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

inline bool hasWsFast(const char* p, size_t n) noexcept {
#if LF_CHAI_X86_AVX2
  if (n >= 32 && chaiHasAvx2()) return hasWsAvx2(p, n);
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
    if (len > 0 && data[at] == '>') {
      flush();
      curHeader = std::string_view(data + at + 1, len - 1);
      curSeqView = {};
      curSeqBuf.clear();
      usingBuf = false;
      hasPending = false;
      open = true;
    } else if (open && len > 0) {
      const char* p = data + at;
      const bool hasWs = hasWsFast(p, len);
      if (!hasWs && !hasPending) {
        curSeqView = std::string_view(p, len);
        hasPending = true;
      } else {
        if (!usingBuf) {
          if (!curSeqView.empty()) curSeqBuf.assign(curSeqView.data(), curSeqView.size());
          else curSeqBuf.clear();
          usingBuf = true;
        }
        if (!hasWs) {
          curSeqBuf.append(p, len);
        } else {
          const size_t oldSz = curSeqBuf.size();
          curSeqBuf.resize(oldSz + len);
          char* dst = curSeqBuf.data() + oldSz;
          size_t out = 0;
          for (size_t k = 0; k < len; ++k) {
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
  const char* data = text.data();
  const size_t total = text.size();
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
    if (len > 0 && data[at] == '>') {
      flush();
      curHeader = std::string_view(data + at + 1, len - 1);
      curSeqView = {};
      curSeqBuf.clear();
      usingBuf = false;
      hasPending = false;
      open = true;
    } else if (open && len > 0) {
      const char* p = data + at;
      const bool hasWs = hasWsFast(p, len);
      if (!hasWs && !hasPending) {
        curSeqView = std::string_view(p, len);
        hasPending = true;
      } else {
        if (!usingBuf) {
          if (!curSeqView.empty()) curSeqBuf.assign(curSeqView.data(), curSeqView.size());
          else curSeqBuf.clear();
          usingBuf = true;
        }
        if (!hasWs) {
          curSeqBuf.append(p, len);
        } else {
          const size_t oldSz = curSeqBuf.size();
          curSeqBuf.resize(oldSz + len);
          char* dst = curSeqBuf.data() + oldSz;
          size_t out = 0;
          for (size_t k = 0; k < len; ++k) {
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

inline bool allGapsSv(std::string_view s) noexcept {
  const char* p = s.data();
  const size_t n = s.size();
#if LF_CHAI_X86_AVX2
  if (n >= 32 && chaiHasAvx2()) return allGapsAvx2(p, n);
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
  auto at = [&](long i) -> long& { return a[lo + i - 1]; };
  for (long l = n >> 1; l > 0; --l) {
    long tmp = at(l), i = l, j = l << 1;
    while (j <= n) {
      if (j < n && v[at(j)] < v[at(j + 1)]) ++j;
      if (v[tmp] < v[at(j)]) { at(i) = at(j); i = j; j += j; } else break;
    }
    at(i) = tmp;
  }
  for (; n > 1;) {
    long tmp = at(n); at(n) = at(1); --n;
    long i = 1, j = 2;
    while (j <= n) {
      if (j < n && v[at(j)] < v[at(j + 1)]) ++j;
      if (v[tmp] < v[at(j)]) { at(i) = at(j); i = j; j += j; } else break;
    }
    at(i) = tmp;
  }
}
inline std::vector<long> npArgsortQuick(const std::vector<int>& v) {
  const long num = (long)v.size();
  std::vector<long> a(num);
  for (long i = 0; i < num; ++i) a[i] = i;
  if (num < 2) return a;
  int cdepth = 0;
  for (long n = num; n > 1; n >>= 1) ++cdepth;
  cdepth *= 2;
  long pl = 0, pr = num - 1;
  std::vector<long> stack; std::vector<int> depth;
  for (;;) {
    if (cdepth < 0) {
      npAheapsort(v, a, pl, pr - pl + 1);
    } else {
      while (pr - pl > 15) {
        long pm = pl + ((pr - pl) >> 1);
        if (v[a[pm]] < v[a[pl]]) std::swap(a[pm], a[pl]);
        if (v[a[pr]] < v[a[pm]]) std::swap(a[pr], a[pm]);
        if (v[a[pm]] < v[a[pl]]) std::swap(a[pm], a[pl]);
        const int vp = v[a[pm]];
        long pi = pl, pj = pr - 1;
        std::swap(a[pm], a[pj]);
        for (;;) {
          do ++pi; while (v[a[pi]] < vp);
          do --pj; while (vp < v[a[pj]]);
          if (pi >= pj) break;
          std::swap(a[pi], a[pj]);
        }
        std::swap(a[pi], a[pr - 1]);
        if (pi - pl < pr - pi) { stack.push_back(pi + 1); stack.push_back(pr); pr = pi - 1; }
        else { stack.push_back(pl); stack.push_back(pi - 1); pl = pi + 1; }
        depth.push_back(--cdepth);
      }
      for (long pi = pl + 1; pi <= pr; ++pi) {
        long vi = a[pi]; int vp = v[vi]; long pj = pi;
        while (pj > pl && vp < v[a[pj - 1]]) { a[pj] = a[pj - 1]; --pj; }
        a[pj] = vi;
      }
    }
    if (stack.empty()) break;
    pr = stack.back(); stack.pop_back(); pl = stack.back(); stack.pop_back(); cdepth = depth.back(); depth.pop_back();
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
  std::vector<std::string> out(nChains);
  if (nChains == 0) return out;
  const auto& cls = chai_detail::splitClassLut();
  std::vector<std::string> wantPrefixes(nChains);
  for (size_t k = 0; k < nChains; ++k) {
    wantPrefixes[k] = std::to_string(chainIds[k]);
    wantPrefixes[k].push_back(':');
  }
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chai_detail::chaiHasAvx2();
#endif
  bool allPosLens = true;
  for (size_t k = 0; k < nChains; ++k) if (lengths[k] <= 0) { allPosLens = false; break; }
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
#if LF_CHAI_X86_AVX2
        if (useAvx2 && n >= 32) {
          sliced = chai_detail::findChainSlicesAvx2(s, n, lengths.data(), nChains, cuts.data(), hasUpper.data());
        } else
#endif
        {
          sliced = chai_detail::findChainSlicesScalar(s, n, lengths.data(), nChains, cuts.data(), hasUpper.data());
        }
        if (sliced) {
          for (size_t k = 0; k < nChains; ++k) {
            if (r > 0 && !hasUpper[k] && !keepGapRows) continue;
            const std::string_view chHdr = chai_detail::chaiChainHeaderView(hdr, wantPrefixes[k]);
            std::string& dst = dstOut[k];
            dst.push_back('>');
            dst.append(chHdr.data(), chHdr.size());
            dst.push_back('\n');
            dst.append(s + cuts[k], cuts[k + 1] - cuts[k]);
            dst.push_back('\n');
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
        std::string& dst = dstOut[k];
        dst.push_back('>');
        dst.append(chHdr.data(), chHdr.size());
        dst.push_back('\n');
        dst.append(piece[k]);
        dst.push_back('\n');
      }
      ++r;
    });
  };

  const size_t total = text.size();
  const char* const base = text.data();
  // Find first '>' record start; if text is large enough, partition cleanly at '\n>' record boundaries.
  if (total >= 262144) {
    size_t firstRec = 0;
    while (firstRec < total && base[firstRec] != '>') {
      const void* nl = std::memchr(base + firstRec, '\n', total - firstRec);
      if (!nl) { firstRec = total; break; }
      firstRec = (size_t)((const char*)nl - base) + 1;
    }
    if (firstRec < total) {
      // Find the second '>' record so chunk 0 always owns the query record (r == 0).
      size_t secondRec = total;
      {
        const void* nl = std::memchr(base + firstRec, '\n', total - firstRec);
        size_t p = nl ? (size_t)((const char*)nl - base) + 1 : total;
        while (p < total) {
          if (base[p] == '>') { secondRec = p; break; }
          const void* nl2 = std::memchr(base + p, '\n', total - p);
          if (!nl2) break;
          p = (size_t)((const char*)nl2 - base) + 1;
        }
      }
      if (secondRec < total) {
        const size_t numChunks = std::min<size_t>(16, std::max<size_t>(2, (total - firstRec) / 131072));
        std::vector<size_t> cuts;
        cuts.reserve(numChunks + 1);
        cuts.push_back(firstRec);
        for (size_t c = 1; c < numChunks; ++c) {
          size_t target = firstRec + ((total - firstRec) * c) / numChunks;
          if (target < secondRec) target = secondRec;
          if (target <= cuts.back()) continue;
          const void* nl = std::memchr(base + target, '\n', total - target);
          size_t p = nl ? (size_t)((const char*)nl - base) + 1 : total;
          while (p < total && base[p] != '>') {
            const void* nl2 = std::memchr(base + p, '\n', total - p);
            if (!nl2) { p = total; break; }
            p = (size_t)((const char*)nl2 - base) + 1;
          }
          if (p < total && p > cuts.back()) cuts.push_back(p);
        }
        cuts.push_back(total);
        const size_t nParts = cuts.size() - 1;
        if (nParts >= 2) {
          std::vector<std::vector<std::string>> parts(nParts, std::vector<std::string>(nChains));
          detail::parallelFor(nParts, 1, [&](size_t lo, size_t hi, size_t) {
            for (size_t p = lo; p < hi; ++p) {
              const size_t beg = cuts[p], end = cuts[p + 1];
              // Trim trailing '\n' at chunk boundary so chaiFastaForEachRange sees exact same records.
              const size_t len = (end > beg && end < total && base[end - 1] == '\n') ? (end - beg - 1) : (end - beg);
              processSlice(base + beg, len, p == 0, parts[p]);
            }
          });
          // Assemble per-chain output strings in parallel across chains.
          auto assembleChain = [&](size_t k) {
            size_t totLen = 0;
            for (size_t p = 0; p < nParts; ++p) totLen += parts[p][k].size();
            out[k].resize(totLen);
            size_t off = 0;
            for (size_t p = 0; p < nParts; ++p) {
              const auto& s = parts[p][k];
              if (!s.empty()) { std::memcpy(out[k].data() + off, s.data(), s.size()); off += s.size(); }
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
      }
    }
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
  ChaiFlatTable out;
  if (a3m.empty()) return out;
  out.rows.reserve(a3m.size() / 128 + 16);
  const char* const lo = a3m.data();
  const char* const hi = lo + a3m.size();
  const std::less_equal<const char*> ptrLe{};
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
  struct RecView { std::string_view seq; uint8_t isUniref; };
  auto collectOne = [](const std::string& txt, std::vector<RecView>& outViews, std::deque<std::string>& storage) {
    if (txt.empty()) return;
    outViews.reserve(txt.size() / 128 + 16);
    const char* const lo = txt.data();
    const char* const hi = lo + txt.size();
    const std::less_equal<const char*> ptrLe{};
    chai_detail::chaiFastaForEach(txt, [&](std::string_view hdr, std::string_view seq) {
      const uint8_t uref = (hdr.size() >= 6 && std::memcmp(hdr.data(), "UniRef", 6) == 0) ? 1 : 0;
      if (seq.empty() || (ptrLe(lo, seq.data()) && ptrLe(seq.data(), hi))) {
        outViews.push_back({seq, uref});
      } else {
        storage.emplace_back(seq.data(), seq.size());
        outViews.push_back({storage.back(), uref});
      }
    });
  };
  std::vector<RecView> pViews, uViews;
  if (usePar && !paired.empty() && !unpaired.empty()) {
    detail::parallelFor(2, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) {
        if (k == 0) collectOne(paired, pViews, out.storage);
        else collectOne(unpaired, uViews, out.storageU);
      }
    });
  } else {
    collectOne(paired, pViews, out.storage);
    collectOne(unpaired, uViews, out.storageU);
  }
  const size_t nP = pViews.size(), nU = uViews.size();
  if (nP == 0 && nU <= 1) return out;
  std::vector<uint8_t> pGap(nP, 0), uGap(nU, 0);
  const bool needDedup = nP > 0 && nU > 1;
  std::vector<uint64_t> pHash, uHash;
  if (needDedup) { pHash.assign(nP, 0); uHash.assign(nU, 0); }
  const size_t totalRecs = nP + (nU > 0 ? nU - 1 : 0);
  auto scanRange = [&](size_t lo, size_t hi, size_t) {
    for (size_t idx = lo; idx < hi; ++idx) {
      if (idx < nP) {
        const auto sv = pViews[idx].seq;
        if (chai_detail::allGapsSv(sv)) pGap[idx] = 1;
        else if (needDedup) pHash[idx] = chai_detail::hashBytes(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
      } else {
        const size_t ui = (idx - nP) + 1;
        const auto sv = uViews[ui].seq;
        if (chai_detail::allGapsSv(sv)) uGap[ui] = 1;
        else if (needDedup) uHash[ui] = chai_detail::hashBytes(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
      }
    }
  };
  if (usePar && totalRecs >= 256) detail::parallelFor(totalRecs, 128, scanRange);
  else scanRange(0, totalRecs, 0);

  out.rows.reserve(totalRecs);
  auto pushRow = [&](const RecView& rv, int keyInt) {
    const uint8_t slot = out.rows.empty() ? (uint8_t)3 : (rv.isUniref ? (uint8_t)5 : (uint8_t)1);
    out.rows.push_back({rv.seq, slot, keyInt});
  };
  if (needDedup) {
    size_t nKeepP = 0;
    for (size_t i = 0; i < nP; ++i) if (!pGap[i]) ++nKeepP;
    chai_detail::FlatStrSet pairedSeqs;
    if (nKeepP > 0) pairedSeqs.init(nKeepP);
    auto getPairedSv = [&](size_t idx) noexcept -> std::string_view { return pViews[idx].seq; };
    for (size_t i = 0; i < nP; ++i) {
      if (pGap[i]) continue;
      if (i + 16 < nP && !pGap[i + 16]) pairedSeqs.prefetchSlot(pHash[i + 16]);
      pushRow(pViews[i], (int)i);
      pairedSeqs.insertViewWithHash(getPairedSv, i, pHash[i]);
    }
    for (size_t i = 1; i < nU; ++i) {
      if (uGap[i]) continue;
      if (nKeepP > 0) {
        if (i + 16 < nU && !uGap[i + 16]) pairedSeqs.prefetchSlot(uHash[i + 16]);
        if (pairedSeqs.containsViewWithHash(getPairedSv, uViews[i].seq, uHash[i])) continue;
      }
      pushRow(uViews[i], -1);
    }
  } else {
    for (size_t i = 0; i < nP; ++i) if (!pGap[i]) pushRow(pViews[i], (int)i);
    for (size_t i = 1; i < nU; ++i) if (!uGap[i]) pushRow(uViews[i], -1);
  }
  return out;
}

// the a3m route: one file, its first record the query and the rest `source`, no key (insert_keys_for_sources
// "uniprot" keys a uniprot file only)
inline std::vector<ChaiTableRow> chaiA3mTable(const std::string& a3m, const std::string& source = "uniref90") {
  std::vector<ChaiTableRow> t;
  size_t i = 0;
  chai_detail::chaiFastaForEach(a3m, [&](std::string_view, std::string_view seq) {
    t.push_back({std::string(seq), i == 0 ? "query" : source, ""});
    ++i;
  });
  return t;
}
// the ColabFold-server route (colabfold.py): the paired rows that are not all gaps, keyed by their index in the
// paired a3m; then the unpaired rows after the first, neither all gaps nor among the paired ones; the database
// uniref90 for a UniRef header, else bfd_uniclust; the first row named query whatever it is (with no paired rows
// that is the first HIT - chai-lab 0.6.1 drops the query of a single-protein job, and so does this)
inline std::vector<ChaiTableRow> chaiServerTable(const std::string& paired, const std::string& unpaired) {
  static constexpr const char* kKnownNames[6] = {"BFD", "bfd_uniclust", "mgnify", "query", "uniprot", "uniref90"};
  ChaiFlatTable flat = chaiServerTableFlat(paired, unpaired, true);
  std::vector<ChaiTableRow> t(flat.rows.size());
  auto fillRange = [&](size_t lo, size_t hi, size_t) {
    std::string keyBuf;
    for (size_t k = lo; k < hi; ++k) {
      const ChaiFlatRow& r = flat.rows[k];
      if (r.keyInt >= 0) {
        keyBuf.clear();
        chai_detail::appendUint(keyBuf, (size_t)r.keyInt);
        t[k] = {std::string(r.seq), kKnownNames[r.sourceSlot], keyBuf};
      } else {
        t[k] = {std::string(r.seq), kKnownNames[r.sourceSlot], ""};
      }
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
  for (size_t i = 0; i < rows.size(); ++i) knownGroups[rows[i].sourceSlot].push_back((long)i);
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
  std::vector<ChaiTableRow> out;
  out.reserve(order.size());
  for (long i : order) out.push_back(table[i]);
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
  std::vector<FlatU64IntMap> ukeys(nChains);
  std::vector<std::vector<uint64_t>> order(nChains);
  std::vector<int> idxScratch;
  std::vector<int> editsBuf;
  std::vector<int> rowList;
  std::vector<uint64_t> rankOf;
  std::vector<uint8_t> hasRank;

  for (size_t c = 0; c < nChains; ++c) {
    const int d = depths[c];
    const int w = widths[c];
    if (d <= 0) continue;
    ukeys[c].init((size_t)std::max(1, d));
    order[c].reserve((size_t)std::max(1, d));
    ukeys[c].emplace(QUERY_KEY, 0);
    order[c].push_back(QUERY_KEY);
    if (d <= 1) continue;

    // Check key range for fast CSR grouping (covers ColabFold server route keys 0..maxP).
    int maxKey = -1;
    size_t keyedCount = 0;
    bool allNonNegSmall = true;
    for (int r = 1; r < d; ++r) {
      const int k = keyAt(c, r);
      if (k < 0) continue;
      ++keyedCount;
      if (k > maxKey) maxKey = k;
    }
    if (keyedCount == 0) continue;

    const uint8_t* qRow = w > 0 ? tokPtrs[c] : nullptr;
    if ((size_t)maxKey > (size_t)d * 4 + 1024) allNonNegSmall = false;

    if (allNonNegSmall) {
      const size_t nKeys = (size_t)maxKey + 1;
      std::vector<int> cnt(nKeys, 0);
      bool anyDup = false;
      for (int r = 1; r < d; ++r) {
        const int k = keyAt(c, r);
        if (k >= 0 && ++cnt[(size_t)k] > 1) anyDup = true;
      }
      // Fast path when every non-negative key occurs at most once (always true for ColabFold server keys):
      // edit distances are never read, so skip CSR/editsBuf/rankOf completely and emit packUkey(k, 0) directly.
      if (!anyDup) {
        for (int r = 1; r < d; ++r) {
          const int k = keyAt(c, r);
          if (k < 0) continue;
          const uint64_t u = packUkey(k, 0);
          auto [valPtr, inserted] = ukeys[c].emplace(u, r);
          if (inserted) order[c].push_back(u);
          else *valPtr = r;
        }
        continue;
      }
      rankOf.resize((size_t)d);
      hasRank.assign((size_t)d, 0);
      std::vector<size_t> off(nKeys + 1, 0);
      for (size_t k = 0; k < nKeys; ++k) off[k + 1] = off[k] + (cnt[k] > 1 ? (size_t)cnt[k] : 0u);
      const size_t dupEntries = off[nKeys];
      rowList.resize(dupEntries);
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
#if LF_CHAI_X86_AVX2
        const bool useAvx2 = chaiHasAvx2();
#endif
        auto computeEdits = [&](size_t lo, size_t hi, size_t) {
          const uint8_t* base = tokPtrs[c];
          for (size_t p = lo; p < hi; ++p) {
            const uint8_t* rRow = base + (size_t)rowList[p] * (size_t)w;
#if LF_CHAI_X86_AVX2
            if (useAvx2 && w >= 32) {
              editsBuf[p] = countDiffBytesAvx2(rRow, qRow, w);
            } else
#endif
            {
              int edits = 0;
              for (int col = 0; col < w; ++col) edits += (rRow[col] != qRow[col]);
              editsBuf[p] = edits;
            }
          }
        };
        if (dupEntries * (size_t)w >= (size_t)262144 && dupEntries >= 256)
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
      rankOf.resize((size_t)d);
      hasRank.assign((size_t)d, 0);
      std::unordered_map<int, std::vector<int>> byKey;
      byKey.reserve(keyedCount);
      for (int r = 1; r < d; ++r) {
        const int k = keyAt(c, r);
        if (k >= 0) byKey[k].push_back(r);
      }
#if LF_CHAI_X86_AVX2
      const bool useAvx2 = chaiHasAvx2();
#endif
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
            for (size_t i = 0; i < n; ++i) {
              const uint8_t* rRow = base + (size_t)vec[i] * (size_t)w;
#if LF_CHAI_X86_AVX2
              if (useAvx2 && w >= 32) {
                editsBuf[i] = countDiffBytesAvx2(rRow, qRow, w);
              } else
#endif
              {
                int edits = 0;
                for (int col = 0; col < w; ++col) edits += (rRow[col] != qRow[col]);
                editsBuf[i] = edits;
              }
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
      auto [valPtr, inserted] = ukeys[c].emplace(u, r);
      if (inserted) order[c].push_back(u);
      else *valPtr = r;
    }
  }

  int nMsas = 0;
  size_t totalOrder = 0;
  for (size_t c = 0; c < nChains; ++c) {
    nMsas += depths[c] > 1;
    totalOrder += order[c].size();
  }
  FlatU64IntMap count;
  count.init(std::max<size_t>(1, totalOrder));
  std::vector<uint64_t> seen;
  seen.reserve(totalOrder);
  for (size_t c = 0; c < nChains; ++c) {
    for (uint64_t u : order[c]) {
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
  outDepth = 0;
  std::vector<uint8_t> used;
  for (size_t c = 0; c < nChains; ++c) {
    used.assign((size_t)depths[c], 0);
    rows[c].reserve(std::min<size_t>((size_t)FULL_DEPTH, selected.size() + (size_t)depths[c]));
    for (uint64_t u : selected) {
      const int r = ukeys[c].findOr(u, -1);
      rows[c].push_back(r);
      if (r >= 0) used[(size_t)r] = 1;
    }
    for (int r = 0; r < depths[c] && (long)rows[c].size() < FULL_DEPTH; ++r) {
      if (!used[(size_t)r]) rows[c].push_back(r);
    }
    if ((long)rows[c].size() > FULL_DEPTH) rows[c].resize(FULL_DEPTH);
    outDepth = std::max(outDepth, (int)rows[c].size());
  }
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
  const size_t nChains = chains.size();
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
  bool useHashOnlyDedup = usePrepack && allCoveredOnce && fullCells > 0 &&
                          preChainHashes != nullptr && preChainHashes->size() == nChains;
  for (size_t c = 0; useHashOnlyDedup && c < nChains; ++c) {
    if (widths[c] > 0 && (*preChainHashes)[c].size() != (size_t)depths[c]) useHashOnlyDedup = false;
  }

  // drop_duplicates over the joined tokens: the first of each, in order.
  // When prepacking with disjoint full coverage and per-chain row hashes, dedup directly over chain slices
  // without materializing or hashing a full depth x tokens intermediate token matrix.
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
    for (int i = 0; i < depth; ++i) {
      uint64_t h = HK0;
      for (size_t c = 0; c < nChains; ++c) {
        if (widths[c] == 0) continue;
        const int r = ((size_t)i < rows[c].size()) ? rows[c][(size_t)i] : -1;
        h = (h ^ ((r >= 0) ? (*preChainHashes)[c][(size_t)r] : padHash[c])) * HK1;
        h ^= h >> 31;
      }
      rowHashes[(size_t)i] = hashU64(h);
    }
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
    auto compactMsa = [&]() {
      if (tokens > 0 && outDepth < depth) {
        for (int outR = 0; outR < outDepth; ++outR) {
          const int r = keptRows[outR];
          if (outR != r)
            std::memcpy(msaU8 + (size_t)outR * (size_t)tokens, msaU8 + (size_t)r * (size_t)tokens, (size_t)tokens);
        }
      }
      b.msa.resize(totalCells);
    };
    if (allCoveredOnce) {
      if (totalCells >= (size_t)262144) {
        detail::parallelFor(5, 1, [&](size_t lo, size_t hi, size_t) {
          for (size_t k = lo; k < hi; ++k) {
            if (k == 0) b.msaSource.resize(totalCells);
            else if (k == 1) { b.msaPaired.clear(); b.msaPaired.resize(totalCells); }
            else if (k == 2) { b.msaMask.clear(); b.msaMask.resize(totalCells); }
            else if (k == 3) { b.deletionMatrix.clear(); b.deletionMatrix.resize(totalCells); }
            else compactMsa();
          }
        });
      } else {
        compactMsa();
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
            else compactMsa();
          }
        });
      } else {
        compactMsa();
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

  // Row-outer, chain-inner scatter keeps each output row hot in L1 cache and packs directly into prepack arrays.
  const bool fastExact = allCoveredOnce;
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chaiHasAvx2();
#endif
  auto fillI32 = [&](int* dst, size_t n, int val) {
#if LF_CHAI_X86_AVX2
    if (useAvx2 && n >= 8) { fillInt32Avx2(dst, n, val); return; }
#endif
    std::fill_n(dst, n, val);
  };
  auto packRun = [&](int* dst, const uint8_t* tok, const uint8_t* del, size_t n) {
#if LF_CHAI_X86_AVX2
    if (useAvx2 && n >= 8) { packChaiRunAvx2(dst, tok, del, n); return; }
#endif
    for (size_t k = 0; k < n; ++k) dst[k] = (int)tok[k] | ((int)del[k] << 8) | (1 << 16);
  };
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
      uint8_t* rowDel = pkDst ? nullptr : (b.deletionMatrix.data() + rowBase);
      uint8_t* rowMask = pkDst ? nullptr : (b.msaMask.data() + rowBase);
      if (pkRow && !fastExact) {
        fillI32(pkRow, (size_t)tokens, (int)PAD);
        fillI32(rowSrc, (size_t)tokens, 4);
        fillI32(rowPaired, (size_t)tokens, 0);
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
            if (pkRow) { fillI32(pkRow + dst0, w, (int)PAD); fillI32(rowPaired + dst0, w, 0); }
            fillI32(rowSrc + dst0, w, 4);
          } else {
            for (int k = 0; k < m.width; ++k) {
              const int t = tokMap[k];
              if (pkRow) { pkRow[t] = (int)PAD; rowPaired[t] = 0; }
              rowSrc[t] = 4;
            }
          }
          continue;
        }
        const int srcVal = (int)m.rowSource[(size_t)r];
        const int kVal = m.rowKey[(size_t)r];
        const int pVal = (kVal >= 0 && kVal == rowKey0) ? 1 : 0;
        const uint8_t* dSrc = m.deletions.get() + (size_t)r * w;
        if (isContig[c]) {
          const int dst0 = tokMap[0];
          if (pkRow) {
            packRun(pkRow + dst0, m.tokens.get() + (size_t)r * w, dSrc, w);
            fillI32(rowSrc + dst0, w, srcVal);
            fillI32(rowPaired + dst0, w, pVal);
          } else {
            std::memcpy(rowDel + dst0, dSrc, w);
            std::memset(rowMask + dst0, 1, w);
            fillI32(rowSrc + dst0, w, srcVal);
            if (pVal != 0 || !fastExact) fillI32(rowPaired + dst0, w, pVal);
          }
        } else {
          const uint8_t* tSrc = m.tokens.get() + (size_t)r * w;
          for (int k = 0; k < m.width; ++k) {
            const int t = tokMap[k];
            if (pkRow) {
              pkRow[t] = (int)tSrc[k] | ((int)dSrc[k] << 8) | (1 << 16);
              rowPaired[t] = pVal;
            } else {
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
          int8_t* msaRow = b.msa.data() + rowBase;
          for (const auto& sp : ligSpans)
            std::memset(msaRow + sp.first, (unsigned char)ligTok, (size_t)(sp.second - sp.first));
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
  const size_t nChains = chains.size();
  // Fast path when all chain tokens fit in uint8_t (0..255, always true for amino/gap/pad codes).
  bool allByteTok = true;
  std::vector<int> depths(nChains), widths(nChains);
  for (size_t c = 0; c < nChains && allByteTok; ++c) {
    depths[c] = chains[c].depth;
    widths[c] = chains[c].width;
    for (int v : chains[c].tokens) {
      if ((unsigned)v > 255u) { allByteTok = false; break; }
    }
  }
  if (allByteTok) {
    std::vector<std::vector<uint8_t>> byteTok(nChains);
    std::vector<const uint8_t*> tokPtrs(nChains, nullptr);
    for (size_t c = 0; c < nChains; ++c) {
      byteTok[c].resize(chains[c].tokens.size());
      for (size_t i = 0; i < byteTok[c].size(); ++i) byteTok[c][i] = (uint8_t)chains[c].tokens[i];
      tokPtrs[c] = byteTok[c].data();
    }
    int depth = 0;
    std::vector<std::vector<int>> rows = chai_detail::computeChaiJoinRows(
        nChains, depths, widths, tokPtrs,
        [&](size_t c, int r) { return chains[c].width > 0 ? chains[c].key[(size_t)r * (size_t)chains[c].width] : -1; },
        depth);
    // Compact tok (0..31 -> uint8_t) & src (0..4 -> uint8_t) cut peak memory and speed up dedup hashing 4x.
    std::vector<uint8_t> tok((size_t)depth * (size_t)tokens, (uint8_t)PAD);
    for (size_t c = 0; c < nChains; ++c) {
      const ChaiContext& m = chains[c];
      if (m.width == 0) continue;
      const int* tokMap = tokenOf[c].data();
      const uint8_t* srcTok = byteTok[c].data();
      for (size_t i = 0; i < rows[c].size(); ++i) {
        const int r = rows[c][i];
        if (r < 0) continue;
        uint8_t* dst = tok.data() + i * (size_t)tokens;
        const uint8_t* src = srcTok + (size_t)r * (size_t)m.width;
        for (int k = 0; k < m.width; ++k) dst[tokMap[k]] = src[k];
      }
    }
    chai_detail::FlatByteRowSet distinct;
    distinct.init(tok.data(), (size_t)tokens, (size_t)depth);
    std::vector<int> keptRows;
    keptRows.reserve((size_t)depth);
    for (int r = 0; r < depth; ++r) {
      if (distinct.insert(r)) keptRows.push_back(r);
    }
    ChaiJoined j;
    j.depth = (int)keptRows.size();
    const size_t totalCells = (size_t)j.depth * (size_t)tokens;
    j.tokens.resize(totalCells);
    j.deletions.assign(totalCells, 0);
    j.mask.assign(totalCells, 0);
    j.source.assign(totalCells, 4);
    j.paired.assign(totalCells, 0);
    std::vector<int> rowKey((size_t)tokens, -1);
    for (int outR = 0; outR < j.depth; ++outR) {
      const int r = keptRows[outR];
      const size_t dstOff = (size_t)outR * (size_t)tokens;
      const uint8_t* tSrc = tok.data() + (size_t)r * (size_t)tokens;
      for (int t = 0; t < tokens; ++t) j.tokens[dstOff + t] = (int)tSrc[t];
      if (tokens == 0) continue;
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
