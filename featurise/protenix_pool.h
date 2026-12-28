// Protenix-2's MSA as genuine Protenix builds it (protenix/data/msa/msa_featurizer.py FeatureAssemblyLine, its inference
// config msa_pair_as_unpair True) - but paired as ColabFold's MMseqs2 pairing aligned the rows, not re-paired by species
// (MSAPairingEngine reads a UniProt entry name or a ColabFold UniRef100 header's taxon; every model here takes
// ColabFold's pairs as given, 2026-12-05).
//
//   each protein chain: its unpaired MSA is its paired rows then its unpaired ones, deduplicated ignoring insertions
//     (msa_pair_as_unpair); a chain of 4 residues or fewer reads none. The profile (32 classes, gap its own) and the
//     deletion mean are over that block
//   more than one unique protein sequence: the paired MSAs row for row, the query first (row-aligned across the protein
//     chains, refused otherwise), 8,192 at most - then each chain's unpaired rows equal to one of its paired rows
//     dropped, and paired rows all gap over the chains dropped
//   crop: paired to 8,192, unpaired to 16,384 less the paired; stacked side by side, row k beside row k; the paired rows
//     first. A non-protein chain's rows that are all gap in its columns read its query
// Build the alignment and profile in the shared alphabet (gap 21, RNA 22-25, both nucleic unknowns 30).
// Export restores the distinct DNA unknown in the MSA after computing the 31-class profile.
//
// Nucleo's (`nucleo`: nucleo/data/msa/msa_featurizer.py, Protenix's with RNA and query-only differences) reads an
// alignment when an RNA chain alone has one, runs FeatureAssemblyLine even with no alignment or a query-only one
// (two identical query rows unless >= 2 distinct protein chains trigger pairing deduplication to one), and has no
// msa_pair_as_unpair: a protein chain's paired rows go AFTER its unpaired ones, and only where no pairing applies
// (merge_single_protein_paired_msa; its paired_msa_misfit, a paired block that does not fit the query, is dropped).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifndef LF_PROTENIX_SIMD
#if defined(__SSE2__) && !defined(__CUDACC__)
#define LF_PROTENIX_SIMD 1
#else
#define LF_PROTENIX_SIMD 0
#endif
#endif
#if defined(__CUDACC__)
#undef LF_PROTENIX_X86_AVX2
#define LF_PROTENIX_X86_AVX2 0
#elif !defined(LF_PROTENIX_X86_AVX2)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_PROTENIX_X86_AVX2 1
#else
#define LF_PROTENIX_X86_AVX2 0
#endif
#endif
#if LF_PROTENIX_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#elif LF_PROTENIX_SIMD
#include <emmintrin.h>
#endif

#include "featurise.h"

namespace lf {

struct PxMsa { std::vector<std::string> seqs, descs; };

namespace detail {
inline bool isPxWs(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v';
}
inline const std::array<int8_t, 256>& pxProtLut() {
  static const std::array<int8_t, 256> t = [] {
    std::array<int8_t, 256> a; a.fill(-1);
    const char* AA = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) a[(unsigned char)AA[i]] = (int8_t)i;
    a[(unsigned char)'B'] = 3; a[(unsigned char)'Z'] = 6; a[(unsigned char)'U'] = 4;
    a[(unsigned char)'J'] = 20; a[(unsigned char)'O'] = 20; a[(unsigned char)'X'] = 20;
    a[(unsigned char)'-'] = 31;
    return a;
  }();
  return t;
}
inline const std::array<int8_t, 256>& pxRnaLut() {
  static const std::array<int8_t, 256> t = [] {
    std::array<int8_t, 256> a; a.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) a[c] = 25;
    a[(unsigned char)'A'] = 21; a[(unsigned char)'G'] = 22; a[(unsigned char)'C'] = 23; a[(unsigned char)'U'] = 24;
    a[(unsigned char)'-'] = 31;
    return a;
  }();
  return t;
}
inline const std::array<int8_t, 256>& pxDnaLut() {
  static const std::array<int8_t, 256> t = [] {
    std::array<int8_t, 256> a; a.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) a[c] = 30;
    a[(unsigned char)'A'] = 26; a[(unsigned char)'G'] = 27; a[(unsigned char)'C'] = 28; a[(unsigned char)'T'] = 29;
    a[(unsigned char)'-'] = 31;
    return a;
  }();
  return t;
}
// Fused AF3-alphabet + dedup-ambiguity LUTs:
//   0..30 : unambiguous mapped residue or gap (bijective with its raw ASCII char, exact AF3 code)
//   32..62: ambiguous uppercase residue (value - 32 is its AF3 code; sets isAmbig = true)
//   -1    : ASCII lowercase 'a'..'z' (insertion, ignored in dedup key)
//   -2    : any other unmapped byte (insertion, kept in dedup key; sets isAmbig = true)
inline const std::array<int8_t, 256>& pxFusedProtLut() {
  static const std::array<int8_t, 256> t = [] {
    std::array<int8_t, 256> a; a.fill(-2);
    for (int c = 'a'; c <= 'z'; ++c) a[c] = -1;
    const char* AA = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) a[(unsigned char)AA[i]] = (int8_t)i;
    a[(unsigned char)'X'] = 20;
    a[(unsigned char)'-'] = (int8_t)MSA_GAP;
    a[(unsigned char)'B'] = (int8_t)(32 + 3);
    a[(unsigned char)'Z'] = (int8_t)(32 + 6);
    a[(unsigned char)'U'] = (int8_t)(32 + 4);
    a[(unsigned char)'J'] = (int8_t)(32 + 20);
    a[(unsigned char)'O'] = (int8_t)(32 + 20);
    return a;
  }();
  return t;
}
inline const std::array<int8_t, 256>& pxFusedRnaLut() {
  static const std::array<int8_t, 256> t = [] {
    std::array<int8_t, 256> a; a.fill(-2);
    for (int c = 'a'; c <= 'z'; ++c) a[c] = -1;
    for (int c = 'A'; c <= 'Z'; ++c) a[c] = (int8_t)(32 + 30);
    a[(unsigned char)'A'] = 22;
    a[(unsigned char)'G'] = 23;
    a[(unsigned char)'C'] = 24;
    a[(unsigned char)'U'] = 25;
    a[(unsigned char)'N'] = 30;
    a[(unsigned char)'-'] = (int8_t)MSA_GAP;
    return a;
  }();
  return t;
}
inline const std::array<int8_t, 256>& pxFusedDnaLut() {
  static const std::array<int8_t, 256> t = [] {
    std::array<int8_t, 256> a; a.fill(-2);
    for (int c = 'a'; c <= 'z'; ++c) a[c] = -1;
    for (int c = 'A'; c <= 'Z'; ++c) a[c] = (int8_t)(32 + 30);
    a[(unsigned char)'A'] = 26;
    a[(unsigned char)'G'] = 27;
    a[(unsigned char)'C'] = 28;
    a[(unsigned char)'T'] = 29;
    a[(unsigned char)'N'] = 30;
    a[(unsigned char)'-'] = (int8_t)MSA_GAP;
    return a;
  }();
  return t;
}
inline uint64_t hashByteSlice(const uint8_t* p, size_t n) {
  uint64_t h = 14695981039346656037ULL;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h ^= w;
    h *= 1099511628211ULL;
  }
  for (; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h;
}
inline const char* pxFirstLower(const char* p, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if ((unsigned int)((unsigned char)p[i] - 97u) < 26u) return p + i;
  }
  return nullptr;
}
inline std::string_view pxExtractKey(std::string_view sv, std::string& scratch, bool& copied) {
  const char* lo = pxFirstLower(sv.data(), sv.size());
  if (!lo) {
    copied = false;
    return sv;
  }
  const size_t prefix = (size_t)(lo - sv.data());
  scratch.resize(sv.size());
  if (prefix) std::memcpy(scratch.data(), sv.data(), prefix);
  char* dst = scratch.data() + prefix;
  const char* src = sv.data();
  const size_t n = sv.size();
  for (size_t i = prefix + 1; i < n; ++i) {
    if ((unsigned int)((unsigned char)src[i] - 97u) >= 26u) *dst++ = src[i];
  }
  copied = true;
  return std::string_view(scratch.data(), (size_t)(dst - scratch.data()));
}

// Flat open-addressed set for raw-key deduplication (used by pxDedup).
struct PxKeySet {
  struct Entry {
    uint64_t hash = 0;
    const char* rawPtr = nullptr;
    size_t off = 0;
    size_t len = 0;
  };
  static constexpr uint32_t kEmpty = std::numeric_limits<uint32_t>::max();
  std::vector<char> arena;
  std::vector<Entry> entries;
  std::vector<uint32_t> slots;

  void reset(size_t expectedRows) {
    arena.clear();
    entries.clear();
    if (expectedRows > entries.capacity()) entries.reserve(expectedRows);
    size_t cap = 16;
    while (cap < expectedRows * 2 + 8) cap <<= 1;
    slots.assign(cap, kEmpty);
  }
  void rehash(size_t newCap) {
    slots.assign(newCap, kEmpty);
    const size_t mask = newCap - 1;
    for (uint32_t idx = 0; idx < (uint32_t)entries.size(); ++idx) {
      size_t s = (size_t)entries[idx].hash & mask;
      while (slots[s] != kEmpty) s = (s + 1) & mask;
      slots[s] = idx;
    }
  }
  const char* keyData(const Entry& e) const {
    return e.rawPtr ? e.rawPtr : (arena.data() + e.off);
  }
  bool insert(std::string_view key, uint64_t h, bool copyToArena) {
    if ((entries.size() + 1) * 2 > slots.size()) {
      rehash(slots.empty() ? 16 : slots.size() * 2);
    }
    const size_t mask = slots.size() - 1;
    size_t s = (size_t)h & mask;
    const size_t len = key.size();
    const char* ptr = key.data();
    while (slots[s] != kEmpty) {
      const Entry& e = entries[slots[s]];
      if (e.hash == h && e.len == len && (len == 0 || std::memcmp(keyData(e), ptr, len) == 0)) {
        return false;
      }
      s = (s + 1) & mask;
    }
    Entry ne;
    ne.hash = h;
    ne.len = len;
    if (copyToArena) {
      ne.rawPtr = nullptr;
      ne.off = arena.size();
      if (len > 0) arena.insert(arena.end(), ptr, ptr + len);
    } else {
      ne.rawPtr = ptr;
      ne.off = 0;
    }
    slots[s] = (uint32_t)entries.size();
    entries.push_back(ne);
    return true;
  }
};

// Flat open-addressed dedup set storing clean L-byte AF3 rows by (srcKind, offset) with zero extra copies for
// rows already held in ppMsa/upKeptMsa, and disjoint exact raw-key storage for ambiguous/variable-width rows.
struct PxDedupSet {
  static constexpr uint32_t kEmpty = std::numeric_limits<uint32_t>::max();
  static constexpr uint8_t kSrcPp = 0;
  static constexpr uint8_t kSrcUp = 1;
  static constexpr uint8_t kSrcClean = 2;
  static constexpr uint8_t kSrcAmbig = 3;
  static constexpr uint8_t kSrcRaw = 4;

  struct Entry {
    uint64_t hash = 0;
    size_t off = 0;
    size_t len = 0;
    const char* rawPtr = nullptr;
    uint8_t src = 0;
  };
  std::vector<uint8_t> cleanArena;
  std::vector<char> ambigArena;
  std::vector<Entry> entries;
  std::vector<uint32_t> slots;
  size_t cleanLen = 0;

  void reset(size_t colLen, size_t expectedRows) {
    cleanLen = colLen;
    cleanArena.clear();
    ambigArena.clear();
    entries.clear();
    if (expectedRows > entries.capacity()) entries.reserve(expectedRows);
    size_t cap = 16;
    while (cap < expectedRows * 2 + 8) cap <<= 1;
    slots.assign(cap, kEmpty);
  }
  void rehash(size_t newCap) {
    slots.assign(newCap, kEmpty);
    const size_t mask = newCap - 1;
    for (uint32_t idx = 0; idx < (uint32_t)entries.size(); ++idx) {
      size_t s = (size_t)entries[idx].hash & mask;
      while (slots[s] != kEmpty) s = (s + 1) & mask;
      slots[s] = idx;
    }
  }
  bool findCleanSlot(const uint8_t* mRow, uint64_t h, const uint8_t* ppBase, const uint8_t* upBase,
                     size_t& outSlot) const {
    const size_t mask = slots.size() - 1;
    size_t s = (size_t)h & mask;
    while (slots[s] != kEmpty) {
      const Entry& e = entries[slots[s]];
      if (e.hash == h && e.src <= kSrcClean) {
        if (cleanLen == 0) return true;
        const uint8_t* p = e.src == kSrcPp ? (ppBase + e.off)
                         : e.src == kSrcUp ? (upBase + e.off)
                                           : (cleanArena.data() + e.off);
        if (std::memcmp(p, mRow, cleanLen) == 0) return true;
      }
      s = (s + 1) & mask;
    }
    outSlot = s;
    return false;
  }
  void commitClean(size_t slot, uint64_t h, uint8_t src, size_t off, const uint8_t* mRow) {
    Entry ne;
    ne.hash = h;
    ne.len = cleanLen;
    ne.src = src;
    if (src == kSrcClean) {
      ne.off = cleanArena.size();
      if (cleanLen > 0) cleanArena.insert(cleanArena.end(), mRow, mRow + cleanLen);
    } else {
      ne.off = off;
    }
    slots[slot] = (uint32_t)entries.size();
    entries.push_back(ne);
  }
  bool insertClean(const uint8_t* mRow, uint64_t h, const uint8_t* ppBase, const uint8_t* upBase,
                   uint8_t src, size_t off) {
    if ((entries.size() + 1) * 2 > slots.size()) {
      rehash(slots.empty() ? 16 : slots.size() * 2);
    }
    size_t slot = 0;
    if (findCleanSlot(mRow, h, ppBase, upBase, slot)) return false;
    commitClean(slot, h, src, off, mRow);
    return true;
  }
  bool insertAmbig(std::string_view key, uint64_t h, bool copyToArena) {
    if ((entries.size() + 1) * 2 > slots.size()) {
      rehash(slots.empty() ? 16 : slots.size() * 2);
    }
    const size_t mask = slots.size() - 1;
    size_t s = (size_t)h & mask;
    const size_t len = key.size();
    const char* ptr = key.data();
    while (slots[s] != kEmpty) {
      const Entry& e = entries[slots[s]];
      if (e.hash == h && e.src >= kSrcAmbig && e.len == len) {
        const char* ep = e.src == kSrcRaw ? e.rawPtr : (ambigArena.data() + e.off);
        if (len == 0 || std::memcmp(ep, ptr, len) == 0) return false;
      }
      s = (s + 1) & mask;
    }
    Entry ne;
    ne.hash = h;
    ne.len = len;
    if (copyToArena) {
      ne.src = kSrcAmbig;
      ne.off = ambigArena.size();
      if (len > 0) ambigArena.insert(ambigArena.end(), ptr, ptr + len);
    } else {
      ne.src = kSrcRaw;
      ne.rawPtr = ptr;
    }
    slots[s] = (uint32_t)entries.size();
    entries.push_back(ne);
    return true;
  }
};

struct PxRowSet {
  static constexpr uint32_t kEmpty = std::numeric_limits<uint32_t>::max();
  std::vector<uint64_t> hashes;
  std::vector<const uint8_t*> ptrs;
  std::vector<uint32_t> slots;
  size_t len = 0;

  void reset(size_t rowLen, size_t expected) {
    len = rowLen;
    hashes.clear();
    ptrs.clear();
    if (expected > hashes.capacity()) { hashes.reserve(expected); ptrs.reserve(expected); }
    size_t cap = 16;
    while (cap < expected * 2 + 8) cap <<= 1;
    slots.assign(cap, kEmpty);
  }
  void rehash(size_t newCap) {
    slots.assign(newCap, kEmpty);
    const size_t mask = newCap - 1;
    for (uint32_t idx = 0; idx < (uint32_t)hashes.size(); ++idx) {
      size_t s = (size_t)hashes[idx] & mask;
      while (slots[s] != kEmpty) s = (s + 1) & mask;
      slots[s] = idx;
    }
  }
  void insert(const uint8_t* ptr, uint64_t h) {
    if ((hashes.size() + 1) * 2 > slots.size()) {
      rehash(slots.empty() ? 16 : slots.size() * 2);
    }
    const size_t mask = slots.size() - 1;
    size_t s = (size_t)h & mask;
    while (slots[s] != kEmpty) {
      const uint32_t idx = slots[s];
      if (hashes[idx] == h && (len == 0 || std::memcmp(ptrs[idx], ptr, len) == 0)) return;
      s = (s + 1) & mask;
    }
    slots[s] = (uint32_t)hashes.size();
    hashes.push_back(h);
    ptrs.push_back(ptr);
  }
  bool contains(const uint8_t* ptr, uint64_t h) const {
    if (slots.empty()) return false;
    const size_t mask = slots.size() - 1;
    size_t s = (size_t)h & mask;
    while (slots[s] != kEmpty) {
      const uint32_t idx = slots[s];
      if (hashes[idx] == h && (len == 0 || std::memcmp(ptrs[idx], ptr, len) == 0)) return true;
      s = (s + 1) & mask;
    }
    return false;
  }
};

struct PxRawRec {
  size_t off = 0;
  size_t len = 0;
  bool wrapped = false;
};
struct PxRawMsa {
  const char* src = nullptr;
  std::vector<PxRawRec> recs;
  std::string wrapBuf;
  std::string_view view(size_t i) const {
    const PxRawRec& r = recs[i];
    return std::string_view((r.wrapped ? wrapBuf.data() : src) + r.off, r.len);
  }
};
inline PxRawMsa pxParseRaw(const std::string& text) {
  PxRawMsa m;
  const char* data = text.data();
  const size_t total = text.size();
  m.src = data;
  size_t at = 0;
  while (at <= total) {
    const void* nl = at < total ? std::memchr(data + at, '\n', total - at) : nullptr;
    size_t end = nl ? (size_t)((const char*)nl - data) : total;
    size_t a = at, z = end;
    if (a < z && (unsigned char)data[a] <= ' ') {
      while (a < z && isPxWs((unsigned char)data[a])) ++a;
    }
    if (z > a && (unsigned char)data[z - 1] <= ' ') {
      while (z > a && isPxWs((unsigned char)data[z - 1])) --z;
    }
    at = end + 1;
    if (a == z || data[a] == '#') continue;
    if (data[a] == '>') {
      m.recs.push_back(PxRawRec{0, 0, false});
    } else if (!m.recs.empty()) {
      PxRawRec& cur = m.recs.back();
      const size_t segLen = z - a;
      if (cur.len == 0) {
        cur.off = a;
        cur.len = segLen;
        cur.wrapped = false;
      } else {
        if (!cur.wrapped) {
          const size_t base = m.wrapBuf.size();
          m.wrapBuf.append(data + cur.off, cur.len);
          cur.off = base;
          cur.wrapped = true;
        }
        m.wrapBuf.append(data + a, segLen);
        cur.len += segLen;
      }
    }
  }
  return m;
}
inline int pxCountCols(std::string_view sv, const std::array<int8_t, 256>& fusedLut) {
  int cols = 0;
  const char* p = sv.data();
  const size_t n = sv.size();
  for (size_t i = 0; i < n; ++i) {
    if (fusedLut[(unsigned char)p[i]] >= 0) ++cols;
  }
  return cols;
}

#if LF_PROTENIX_X86_AVX2
inline bool pxHasAvx2() noexcept {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
}

__attribute__((target("avx2")))
inline void pxFeaturizeProtRunAvx2(const char* p, size_t n, int cols, size_t& i, int& col,
                                   uint8_t* mRow, uint8_t* dRow, bool& isAmbig) noexcept {
  // Exact pxFusedProtLut() tags for 'A'..'Z' (bit 5 = 32 flags ambiguous B/J/O/U/Z).
  const __m256i vLutLo = _mm256_setr_epi8(
      0, 35, 4, 3, 6, 13, 7, 8, 9, 52, 11, 10, 12, 2, 52, 14,
      0, 35, 4, 3, 6, 13, 7, 8, 9, 52, 11, 10, 12, 2, 52, 14);
  const __m256i vLutHi = _mm256_setr_epi8(
      5, 1, 15, 16, 36, 19, 17, 20, 18, 38, 0, 0, 0, 0, 0, 0,
      5, 1, 15, 16, 36, 19, 17, 20, 18, 38, 0, 0, 0, 0, 0, 0);
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vGap = _mm256_set1_epi8((char)MSA_GAP);
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m256i vBit32 = _mm256_set1_epi8(32);
  const __m256i vMask31 = _mm256_set1_epi8(31);
  const __m256i vZero = _mm256_setzero_si256();
  while (i + 32 <= n && cols - col >= 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    if (_mm256_movemask_epi8(_mm256_or_si256(isUp, isDash)) != -1) break;
    const __m256i idx = _mm256_sub_epi8(v, vA);
    const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
    const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
    const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
    const __m256i raw = _mm256_blendv_epi8(_mm256_blendv_epi8(loRes, hiRes, isHi), vGap, isDash);
    if (!_mm256_testz_si256(raw, vBit32)) isAmbig = true;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(mRow + col), _mm256_and_si256(raw, vMask31));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dRow + col), vZero);
    col += 32;
    i += 32;
  }
}

__attribute__((target("avx2")))
inline void packPxRunAvx2(int* dst, const uint8_t* tok, const uint8_t* del, size_t n) noexcept {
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
    const __m256i vDel = _mm256_slli_epi32(
        _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(del + k))), 8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_or_si256(_mm256_or_si256(vTok, vDel), vMask));
  }
  for (; k < n; ++k) dst[k] = (int)tok[k] | ((int)del[k] << 8) | (1 << 16);
}
#endif

// Single-pass featurize using fused LUT, returning:
//   isAmbig: true iff any ambiguous uppercase char, non-lowercase unmapped byte, or col != cols
//   hasDel : true iff any mapped column [0, cols) had ins > 0
//   rowDels: optional list of (col, rawIns) for every mapped column with ins > 0 (clamped dRow gets min(ins, 127))
inline void pxFusedFeaturizeRow(std::string_view sv, int cols, const std::array<int8_t, 256>& fusedLut,
                                uint8_t* mRow, uint8_t* dRow,
                                std::vector<std::pair<int, int>>* rowDels,
                                bool& outIsAmbig, bool& outHasDel) {
  const char* p = sv.data();
  const size_t n = sv.size();
  int col = 0, ins = 0;
  bool isAmbig = false;
  bool hasDel = false;
  if (rowDels) rowDels->clear();
  size_t i = 0;
#if LF_PROTENIX_X86_AVX2
  const bool useAvx2Prot = (&fusedLut == &pxFusedProtLut()) && pxHasAvx2();
#endif
#if LF_PROTENIX_SIMD
  const __m128i loBound = _mm_set1_epi8((char)(65 - 128));
  const __m128i hiBound = _mm_set1_epi8((char)(26 - 128));
  const __m128i dashVec = _mm_set1_epi8('-');
#endif
  while (i < n) {
    // Re-enter fast chunk path whenever ins == 0 (immediately resumes after each insertion run).
    if (ins == 0 && col < cols) {
#if LF_PROTENIX_X86_AVX2
      if (useAvx2Prot && i + 32 <= n && cols - col >= 32) {
        pxFeaturizeProtRunAvx2(p, n, cols, i, col, mRow, dRow, isAmbig);
        if (i >= n) break;
      }
#endif
#if LF_PROTENIX_SIMD
      while (i + 16 <= n && col < cols) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(p + i));
        const __m128i upper = _mm_cmplt_epi8(_mm_sub_epi8(v, loBound), hiBound);
        const __m128i dash = _mm_cmpeq_epi8(v, dashVec);
        const int mask = _mm_movemask_epi8(_mm_or_si128(upper, dash));
        int runLen = (mask == 0xFFFF) ? 16 : __builtin_ctz((unsigned)(~mask & 0xFFFF));
        if (runLen == 0) break;
        const int avail = cols - col;
        if (runLen == 16 && avail >= 16) {
          uint8_t orTags = 0;
          for (int j = 0; j < 16; ++j) {
            const uint8_t t = (uint8_t)fusedLut[(unsigned char)p[i + (size_t)j]];
            mRow[col + j] = (uint8_t)(t & 31u);
            orTags |= t;
          }
          if (orTags >= 32u) isAmbig = true;
          const uint64_t zero64 = 0;
          std::memcpy(dRow + col, &zero64, 8);
          std::memcpy(dRow + col + 8, &zero64, 8);
          col += 16;
          i += 16;
          continue;
        }
        if (runLen > avail) runLen = avail;
        uint8_t orTags = 0;
        for (int j = 0; j < runLen; ++j) {
          const uint8_t t = (uint8_t)fusedLut[(unsigned char)p[i + (size_t)j]];
          mRow[col + j] = (uint8_t)(t & 31u);
          dRow[col + j] = 0;
          orTags |= t;
        }
        if (orTags >= 32u) isAmbig = true;
        col += runLen;
        i += (size_t)runLen;
        if (mask != 0xFFFF && runLen < avail) break;
      }
#else
      const uint64_t zero64 = 0;
      while (i + 8 <= n && col + 8 <= cols) {
        const int8_t t0 = fusedLut[(unsigned char)p[i + 0]];
        const int8_t t1 = fusedLut[(unsigned char)p[i + 1]];
        const int8_t t2 = fusedLut[(unsigned char)p[i + 2]];
        const int8_t t3 = fusedLut[(unsigned char)p[i + 3]];
        const int8_t t4 = fusedLut[(unsigned char)p[i + 4]];
        const int8_t t5 = fusedLut[(unsigned char)p[i + 5]];
        const int8_t t6 = fusedLut[(unsigned char)p[i + 6]];
        const int8_t t7 = fusedLut[(unsigned char)p[i + 7]];
        if (((t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7) & ~0x1F) != 0) break;
        mRow[col + 0] = (uint8_t)t0; mRow[col + 1] = (uint8_t)t1;
        mRow[col + 2] = (uint8_t)t2; mRow[col + 3] = (uint8_t)t3;
        mRow[col + 4] = (uint8_t)t4; mRow[col + 5] = (uint8_t)t5;
        mRow[col + 6] = (uint8_t)t6; mRow[col + 7] = (uint8_t)t7;
        std::memcpy(dRow + col, &zero64, 8);
        col += 8;
        i += 8;
      }
#endif
      if (i >= n) break;
    }
    const int8_t tag = fusedLut[(unsigned char)p[i++]];
    if ((uint8_t)tag < 32u) {
      if (col < cols) {
        mRow[col] = (uint8_t)tag;
        dRow[col] = (uint8_t)(ins < 127 ? ins : 127);
        if (ins) {
          hasDel = true;
          if (rowDels) rowDels->emplace_back(col, ins);
        }
      }
      ++col;
      ins = 0;
    } else if (tag == -1) {
      ++ins;
      while (i < n && fusedLut[(unsigned char)p[i]] == -1) { ++ins; ++i; }
    } else if (tag >= 32) {
      isAmbig = true;
      if (col < cols) {
        mRow[col] = (uint8_t)(tag - 32);
        dRow[col] = (uint8_t)(ins < 127 ? ins : 127);
        if (ins) {
          hasDel = true;
          if (rowDels) rowDels->emplace_back(col, ins);
        }
      }
      ++col;
      ins = 0;
    } else {
      isAmbig = true;
      ++ins;
    }
  }
  if (col != cols) {
    isAmbig = true;
    if (col < cols) {
      const size_t rem = (size_t)(cols - col);
      if (rem > 0) {
        std::memset(mRow + col, 0, rem);
        std::memset(dRow + col, 0, rem);
      }
    }
  }
  outIsAmbig = isAmbig;
  outHasDel = hasDel;
}

// Accumulate profile counts in 64-column tiles with uint8_t banks (2 KB per bank, max 255 rows per flush)
// to stay L1D-resident and break store-to-load forwarding stalls on conserved columns.
inline void pxAccumProfileTiled(const uint8_t* rows, int numRows, int cols, uint32_t* profCounts) {
  if (numRows <= 0 || cols <= 0) return;
  constexpr int kColTile = 64;
  constexpr int kRowChunk = 255;
  for (int r0 = 0; r0 < numRows; r0 += kRowChunk) {
    const int rn = std::min(kRowChunk, numRows - r0);
    for (int c0 = 0; c0 < cols; c0 += kColTile) {
      const int cw = std::min(kColTile, cols - c0);
      uint8_t tile0[kColTile][32] = {};
      uint8_t tile1[kColTile][32] = {};
      int r = 0;
      for (; r + 2 <= rn; r += 2) {
        const uint8_t* s0 = rows + (size_t)(r0 + r) * cols + c0;
        const uint8_t* s1 = s0 + cols;
        uint8_t (*t0)[32] = tile0;
        uint8_t (*t1)[32] = tile1;
        int k = 0;
        for (; k + 4 <= cw; k += 4, t0 += 4, t1 += 4) {
          ++t0[0][s0[k + 0]]; ++t1[0][s1[k + 0]];
          ++t0[1][s0[k + 1]]; ++t1[1][s1[k + 1]];
          ++t0[2][s0[k + 2]]; ++t1[2][s1[k + 2]];
          ++t0[3][s0[k + 3]]; ++t1[3][s1[k + 3]];
        }
        for (; k < cw; ++k, ++t0, ++t1) { ++t0[0][s0[k]]; ++t1[0][s1[k]]; }
      }
      if (r < rn) {
        const uint8_t* s0 = rows + (size_t)(r0 + r) * cols + c0;
        uint8_t (*t0)[32] = tile0;
        for (int k = 0; k < cw; ++k, ++t0) ++t0[0][s0[k]];
      }
      for (int k = 0; k < cw; ++k) {
        uint32_t* dst = profCounts + (size_t)(c0 + k) * 32;
        for (int j = 0; j < 32; ++j) dst[j] += (uint32_t)tile0[k][j] + (uint32_t)tile1[k][j];
      }
    }
  }
}

struct PxCompact {
  int rows = 0, cols = 0;
  std::vector<uint8_t> msa;
  std::vector<uint8_t> del;
};
inline PxCompact pxFeaturizeCompact(const PxMsa& m, const std::string& kind) {
  const auto& lut = kind == "rna" ? pxRnaLut() : kind == "dna" ? pxDnaLut() : pxProtLut();
  PxCompact f;
  f.rows = (int)m.seqs.size();
  if (f.rows == 0) return f;
  for (char c : m.seqs[0]) if (c >= 0 && lut[(unsigned char)c] >= 0) ++f.cols;
  const int cols = f.cols;
  f.msa.assign((size_t)f.rows * cols, 0);
  f.del.assign((size_t)f.rows * cols, 0);
  for (int r = 0; r < f.rows; ++r) {
    int col = 0, ins = 0;
    uint8_t* mRow = f.msa.data() + (size_t)r * cols;
    uint8_t* dRow = f.del.data() + (size_t)r * cols;
    for (char c : m.seqs[r]) {
      const int v = c >= 0 ? (int)lut[(unsigned char)c] : -1;
      if (v < 0) { ++ins; continue; }
      if (col < cols) { mRow[col] = (uint8_t)v; dRow[col] = (uint8_t)(ins < 127 ? ins : 127); }
      ++col; ins = 0;
    }
  }
  return f;
}
}  // namespace detail

// protenix/data/tools/common.py parse_fasta: lines stripped, blank and '#' lines skipped
inline PxMsa pxParse(const std::string& text) {
  PxMsa m;
  const char* data = text.data();
  const size_t total = text.size();
  size_t at = 0;
  while (at <= total) {
    const void* nl = at < total ? std::memchr(data + at, '\n', total - at) : nullptr;
    size_t end = nl ? (size_t)((const char*)nl - data) : total;
    size_t a = at, z = end;
    while (a < z && detail::isPxWs((unsigned char)data[a])) ++a;
    while (z > a && detail::isPxWs((unsigned char)data[z - 1])) --z;
    at = end + 1;
    if (a == z || data[a] == '#') continue;
    if (data[a] == '>') {
      m.descs.emplace_back(data + a + 1, z - a - 1);
      m.seqs.emplace_back();
    } else if (!m.seqs.empty()) {
      m.seqs.back().append(data + a, z - a);
    }
  }
  return m;
}
// RawMsa._deduplicate_sequences: a sequence repeating an earlier one, lower-case letters aside, goes
inline PxMsa pxDedup(const PxMsa& m) {
  PxMsa out;
  out.seqs.reserve(m.seqs.size());
  out.descs.reserve(m.descs.size());
  detail::PxKeySet seen;
  seen.reset(m.seqs.size());
  std::string keyBuf;
  for (size_t i = 0; i < m.seqs.size(); ++i) {
    const std::string& s = m.seqs[i];
    bool copied = false;
    const std::string_view key = detail::pxExtractKey(s, keyBuf, copied);
    const uint64_t h = detail::hashByteSlice((const uint8_t*)key.data(), key.size());
    if (seen.insert(key, h, copied)) {
      out.seqs.push_back(s);
      out.descs.push_back(m.descs[i]);
    }
  }
  return out;
}
// Protenix's codes (STD_RESIDUES_WITH_GAP: 20 amino acids, UNK 20, RNA A G C U N 21-25, DNA 26-30, gap 31); a nucleic
// chain's other capitals are its N (protenix/data/constants.py:350-369 MSA_RNA_SEQ_TO_ID, MSA_DNA_SEQ_TO_ID: A-Z first)
inline int pxCode(char c, const std::string& kind) {
  if (kind == "rna") return detail::pxRnaLut()[(unsigned char)c];
  if (kind == "dna") return detail::pxDnaLut()[(unsigned char)c];
  return detail::pxProtLut()[(unsigned char)c];
}
inline int pxToAf3(int c) {           // Protenix's class -> AlphaFold 3's (both nucleic unknowns read N, 30)
  static const int map[32] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20, 22,23,24,25,30, 26,27,28,29,30, 21};
  return c >= 0 && c < 32 ? map[c] : 21;
}
struct PxFeat { int rows = 0, cols = 0; std::vector<int> msa, del; };
// RawMsa.featurize (MSACore.sequences_to_array): the columns the query's mapped characters make; anything unmapped an
// insertion, counted before the next column
inline PxFeat pxFeaturize(const PxMsa& m, const std::string& kind) {
  const auto& lut = kind == "rna" ? detail::pxRnaLut() : kind == "dna" ? detail::pxDnaLut() : detail::pxProtLut();
  PxFeat f;
  f.rows = (int)m.seqs.size();
  if (f.rows == 0) return f;
  for (char c : m.seqs[0]) if (c >= 0 && lut[(unsigned char)c] >= 0) ++f.cols;
  const int cols = f.cols;
  f.msa.assign((size_t)f.rows * cols, 0);
  f.del.assign((size_t)f.rows * cols, 0);
  for (int r = 0; r < f.rows; ++r) {
    int col = 0, ins = 0;
    int* mRow = f.msa.data() + (size_t)r * cols;
    int* dRow = f.del.data() + (size_t)r * cols;
    for (char c : m.seqs[r]) {
      const int v = c >= 0 ? (int)lut[(unsigned char)c] : -1;
      if (v < 0) { ++ins; continue; }
      if (col < cols) { mRow[col] = v; dRow[col] = ins; }
      ++col; ins = 0;
    }
  }
  return f;
}

// nucleo/data/msa/msa_featurizer.py paired_msa_misfit: true when a protein paired a3m fits `query`.
inline bool pxPairedFits(const std::string& query, const std::string& a3m) {
  const PxMsa m = pxParse(a3m);
  if (m.seqs.empty()) return false;
  auto normProt = [](char c) -> char {
    return c == 'B' ? 'D' : c == 'Z' ? 'E' : c == 'U' ? 'C' : (c == 'J' || c == 'O') ? 'X' : c;
  };
  std::string first, expected;
  first.reserve(query.size());
  expected.reserve(query.size());
  for (char c : m.seqs[0]) if (!((c >= 'a' && c <= 'z') || c == '.')) first += normProt(c);
  for (char c : query) expected += normProt(c);
  if (first != expected) return false;
  for (const auto& s : m.seqs) {
    size_t cols = 0;
    for (char c : s) if (pxCode(c, "protein") >= 0) ++cols;
    if (cols != expected.size()) return false;
  }
  return true;
}

// nucleo/data/msa/msa_utils.py MSAPairingEngine.get_species_ids: UniProt or UniRef100 species id, "" for none
inline std::string pxSpeciesId(const std::string& desc) {
  const size_t a = desc.find_first_not_of(" \t\r\n\f\v"), z = desc.find_last_not_of(" \t\r\n\f\v");
  if (a == std::string::npos) return "";
  const std::string d = desc.substr(a, z - a + 1);
  auto isAlnumUpper = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); };
  auto isDigit = [](unsigned char c) { return c >= '0' && c <= '9'; };
  // (?:tr|sp)\|[A-Z0-9]{6,10}(?:_\d+)?\|(?:[A-Z0-9]{1,10}_)(?P<SpeciesId>[A-Z0-9]{1,5})
  if (d.size() >= 3 && (d.compare(0, 3, "tr|") == 0 || d.compare(0, 3, "sp|") == 0)) {
    size_t i = 3;
    const size_t a0 = i;
    while (i < d.size() && isAlnumUpper((unsigned char)d[i])) ++i;
    const size_t nAcc = i - a0;
    bool ok = nAcc >= 6 && nAcc <= 10;
    if (ok && i < d.size() && d[i] == '_') {
      ++i;
      const size_t d0 = i;
      while (i < d.size() && isDigit((unsigned char)d[i])) ++i;
      ok = i > d0;
    }
    if (ok && i < d.size() && d[i] == '|') {
      ++i;
      const size_t n0 = i;
      while (i < d.size() && isAlnumUpper((unsigned char)d[i])) ++i;
      const size_t nName = i - n0;
      if (nName >= 1 && nName <= 10 && i < d.size() && d[i] == '_') {
        ++i;
        const size_t s0 = i;
        while (i < d.size() && i - s0 < 5 && isAlnumUpper((unsigned char)d[i])) ++i;
        if (i > s0) return d.substr(s0, i - s0);
      }
    }
  }
  // ^UniRef100_[^_]+_([^_/]+)
  if (d.compare(0, 10, "UniRef100_") == 0) {
    size_t i = 10;
    const size_t u0 = i;
    while (i < d.size() && d[i] != '_') ++i;
    if (i > u0 && i < d.size() && d[i] == '_') {
      ++i;
      const size_t s0 = i;
      while (i < d.size() && d[i] != '_' && d[i] != '/') ++i;
      if (i > s0) return d.substr(s0, i - s0);
    }
  }
  return "";
}

struct PxChain { std::string sequence, kind, paired, unpaired; };

// replaces the batch's MSA with Protenix's (`nucleo`: Nucleo's); `chains` one per fold chain (polymer chains in order).
// False, the batch untouched, when `chains` is empty or (non-nucleo) when no protein or RNA chain has an alignment
inline bool applyProtenixMsa(Batch& b, const std::vector<PxChain>& chains, bool nucleo = false,
                             const std::function<int*(size_t)>& allocPacked = {},
                             bool dnaUnknownTo31 = false, bool queryOnce = false) {
  const int T = b.tokens, C = (int)chains.size();
  if (C == 0) return false;
  std::vector<detail::PxRawMsa> parsedU(C), parsedP(C);
  struct ParseTask { int c; bool isPaired; };
  std::vector<ParseTask> parseTasks;
  parseTasks.reserve((size_t)C * 2);
  size_t parseBytes = 0;
  for (int c = 0; c < C; ++c) {
    if (chains[c].kind == "protein") {
      if (!chains[c].unpaired.empty()) { parseTasks.push_back({c, false}); parseBytes += chains[c].unpaired.size(); }
      if (!chains[c].paired.empty()) { parseTasks.push_back({c, true}); parseBytes += chains[c].paired.size(); }
    } else if (chains[c].kind == "rna") {
      if (!chains[c].unpaired.empty()) { parseTasks.push_back({c, false}); parseBytes += chains[c].unpaired.size(); }
    }
  }
  auto runParse = [&](size_t lo, size_t hi, size_t) {
    for (size_t i = lo; i < hi; ++i) {
      const int c = parseTasks[i].c;
      if (parseTasks[i].isPaired) parsedP[c] = detail::pxParseRaw(chains[c].paired);
      else parsedU[c] = detail::pxParseRaw(chains[c].unpaired);
    }
  };
  if (parseTasks.size() >= 2 && parseBytes >= (size_t)512 * 1024) detail::parallelFor(parseTasks.size(), 1, runParse);
  else runParse(0, parseTasks.size(), 0);
  if (!nucleo) {
    bool any = false;
    for (int c = 0; c < C; ++c) {
      if (chains[c].kind == "protein") {
        if (parsedU[c].recs.size() > 1 || parsedP[c].recs.size() > 1) any = true;
      } else if (chains[c].kind == "rna") {
        if (parsedU[c].recs.size() > 1) any = true;
      }
    }
    if (!any) return false;
  }
  bool needPairing = false;
  const std::string* firstProt = nullptr;
  for (const auto& c : chains) if (c.kind == "protein") {
    if (!firstProt) firstProt = &c.sequence;
    else if (c.sequence != *firstProt) { needPairing = true; break; }
  }
  std::vector<uint8_t> pairedFits((size_t)C, 1);
  bool nucleoSpeciesPairing = false;
  if (nucleo) {
    for (int c = 0; c < C; ++c) {
      const auto& ch = chains[c];
      if (ch.kind == "protein" && !ch.paired.empty() && !pxPairedFits(ch.sequence, ch.paired)) {
        pairedFits[(size_t)c] = 0;
        parsedP[c].recs.clear();
      }
    }
    if (needPairing) {
      for (int c = 0; c < C && !nucleoSpeciesPairing; ++c) {
        const auto& ch = chains[c];
        if (ch.kind != "protein" || (int)ch.sequence.size() <= 4 || ch.paired.empty() || !pairedFits[(size_t)c]) continue;
        const PxMsa raw = pxParse(ch.paired);
        for (size_t r = 1; r < raw.descs.size(); ++r)
          if (!pxSpeciesId(raw.descs[r]).empty()) { nucleoSpeciesPairing = true; break; }
      }
    }
  }
  const int MAX = 16384, MAXP = MAX / 2;
  // Helper: check whether first non-blank non-'#' line in text starts with '>' (or text has none)
  auto startsWithHeaderOrEmpty = [](const std::string& text) {
    const char* data = text.data();
    const size_t total = text.size();
    for (size_t at = 0; at <= total;) {
      const void* nl = at < total ? std::memchr(data + at, '\n', total - at) : nullptr;
      size_t end = nl ? (size_t)((const char*)nl - data) : total;
      size_t a = at, z = end;
      while (a < z && detail::isPxWs((unsigned char)data[a])) ++a;
      while (z > a && detail::isPxWs((unsigned char)data[z - 1])) --z;
      at = end + 1;
      if (a == z || data[a] == '#') continue;
      return data[a] == '>';
    }
    return true;
  };
  auto fusedLutFor = [](const std::string& kind) -> const std::array<int8_t, 256>& {
    if (kind == "rna") return detail::pxFusedRnaLut();
    if (kind == "dna") return detail::pxFusedDnaLut();
    return detail::pxFusedProtLut();
  };
  auto readsMsa = [&](int c) { return chains[c].kind == "protein" || chains[c].kind == "rna"; };

  struct LargeIns { int row; int col; int extra; };
  struct ChainInfo {
    bool skip = false;
    bool spliced = false;
    int upRows = 0, upCols = 0;
    int ppRows = 0, ppCols = 0;
    int ppStoredRows = 0;
    std::string splicedText;
    detail::PxRawMsa splicedRaw;
    std::vector<uint8_t> ppMsa, ppDel;
    std::vector<uint8_t> ppIsAmbig, ppHasDel;
    std::vector<uint64_t> ppHash;
    std::vector<LargeIns> ppLargeIns;
    std::vector<std::string> pairedDescs;
    std::vector<uint8_t> upKeptMsa, upKeptDel;
    int upKeptRows = 0;
    std::vector<uint32_t> profCounts;
    std::vector<uint64_t> delSums;
  };

  // Identify identical chains (same kind, sequence, paired, unpaired) so homo-oligomers compute each unique chain once.
  std::vector<int> srcChain(C, -1);
  std::vector<int> workChains;
  workChains.reserve((size_t)C);
  size_t totalWorkBytes = 0;
  for (int c = 0; c < C; ++c) {
    int match = -1;
    for (int prev : workChains) {
      if (chains[c].kind == chains[prev].kind &&
          chains[c].sequence == chains[prev].sequence &&
          chains[c].paired == chains[prev].paired &&
          chains[c].unpaired == chains[prev].unpaired) {
        match = prev;
        break;
      }
    }
    if (match >= 0) {
      srcChain[c] = match;
    } else {
      srcChain[c] = c;
      workChains.push_back(c);
      totalWorkBytes += chains[c].paired.size() + chains[c].unpaired.size();
    }
  }
  // Use outer chain-level parallelism whenever >= 2 unique chains have substantial MSA bytes (zero extra batch-buffer copies);
  // for single unique chains (monomers / homomers), inner row-level parallelFor saturates all cores (no nesting).
  const bool outerParallel = workChains.size() >= 2 && totalWorkBytes >= (size_t)(512 * 1024);
  auto runWorkChains = [&](auto&& fn) {
    if (!outerParallel) {
      for (int c : workChains) fn(c);
      return;
    }
    detail::parallelFor(workChains.size(), 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t idx = lo; idx < hi; ++idx) fn(workChains[idx]);
    });
  };

  // 1. each chain's unpaired (paired rows in it) and paired MSAs, featurised; the profile and deletion mean
  std::vector<ChainInfo> info(C);
  runWorkChains([&](int c) {
    const auto& ch = chains[c];
    ChainInfo& ci = info[c];
    const bool polymer = ch.kind == "protein" || ch.kind == "rna" || ch.kind == "dna";
    ci.skip = !polymer || (int)ch.sequence.size() <= 4;
    const auto& lut = polymer ? fusedLutFor(ch.kind) : detail::pxFusedProtLut();

    const bool usePaired = !ci.skip && needPairing && ch.kind == "protein" && pairedFits[(size_t)c] && !parsedP[c].recs.empty();
    PxMsa dedupPaired;
    if (nucleoSpeciesPairing) {
      // Nucleo deduplicates each protein chain's paired MSA before species pairing (msa_featurizer.py:926-932).
      if (usePaired) dedupPaired = pxDedup(pxParse(ch.paired));
      if (dedupPaired.seqs.empty()) { dedupPaired.seqs = {ch.sequence}; dedupPaired.descs = {"Original query"}; }
      ci.pairedDescs = std::move(dedupPaired.descs);
      ci.ppRows = (int)dedupPaired.seqs.size();
      ci.ppCols = detail::pxCountCols(dedupPaired.seqs[0], lut);
      ci.ppStoredRows = ci.ppRows;
    } else {
      ci.ppRows = usePaired ? (int)parsedP[c].recs.size() : 1;
      ci.ppCols = usePaired ? detail::pxCountCols(parsedP[c].view(0), lut)
                            : detail::pxCountCols(ch.sequence, lut);
      ci.ppStoredRows = std::min(ci.ppRows, MAXP);
    }
    if (ci.ppCols > 0 && ci.ppStoredRows > 0) {
      ci.ppMsa.resize((size_t)ci.ppStoredRows * ci.ppCols);
      ci.ppDel.resize((size_t)ci.ppStoredRows * ci.ppCols);
    }
    if (usePaired || nucleoSpeciesPairing) {
      ci.ppIsAmbig.resize((size_t)ci.ppStoredRows, 0);
      ci.ppHasDel.resize((size_t)ci.ppStoredRows, 0);
      ci.ppHash.resize((size_t)ci.ppStoredRows, 0);
    }

    const bool hasPairedInUnp = !nucleo && !ci.skip && ch.kind == "protein" && !ch.paired.empty();
    const bool nucleoMergeSingle = nucleo && !needPairing && !ci.skip && ch.kind == "protein" && pairedFits[(size_t)c] && !parsedP[c].recs.empty();
    if (hasPairedInUnp && !parsedP[c].recs.empty() && !startsWithHeaderOrEmpty(ch.unpaired)) {
      ci.spliced = true;
      ci.splicedText = ch.paired;
      if (ch.paired.back() != '\n') ci.splicedText.push_back('\n');
      ci.splicedText += ch.unpaired;
      ci.splicedRaw = detail::pxParseRaw(ci.splicedText);
      ci.upCols = ci.splicedRaw.recs.empty() ? detail::pxCountCols(ch.sequence, lut)
                                             : detail::pxCountCols(ci.splicedRaw.view(0), lut);
    } else if (nucleoMergeSingle && !parsedU[c].recs.empty() && !startsWithHeaderOrEmpty(ch.paired)) {
      ci.spliced = true;
      ci.splicedText = ch.unpaired;
      if (!ch.unpaired.empty() && ch.unpaired.back() != '\n') ci.splicedText.push_back('\n');
      ci.splicedText += ch.paired;
      ci.splicedRaw = detail::pxParseRaw(ci.splicedText);
      ci.upCols = ci.splicedRaw.recs.empty() ? detail::pxCountCols(ch.sequence, lut)
                                             : detail::pxCountCols(ci.splicedRaw.view(0), lut);
    } else if (!ci.skip && (ch.kind == "protein" || ch.kind == "rna")) {
      if (hasPairedInUnp && !parsedP[c].recs.empty()) {
        // Deduplicate paired + unpaired directly in memory without serializing and re-parsing.
        ci.upCols = detail::pxCountCols(parsedP[c].view(0), lut);
      } else if (!parsedU[c].recs.empty()) {
        ci.upCols = detail::pxCountCols(parsedU[c].view(0), lut);
      } else if (nucleoMergeSingle && !parsedP[c].recs.empty()) {
        ci.upCols = detail::pxCountCols(parsedP[c].view(0), lut);
      } else {
        ci.upCols = detail::pxCountCols(ch.sequence, lut);
      }
    } else {
      ci.upCols = detail::pxCountCols(ch.sequence, lut);
    }

    if (nucleoSpeciesPairing) {
      for (size_t r = 0; r < (size_t)ci.ppStoredRows; ++r) {
        uint8_t* mDst = ci.ppCols > 0 ? ci.ppMsa.data() + r * (size_t)ci.ppCols : nullptr;
        uint8_t* dDst = ci.ppCols > 0 ? ci.ppDel.data() + r * (size_t)ci.ppCols : nullptr;
        bool isAmb = false, hasD = false;
        detail::pxFusedFeaturizeRow(dedupPaired.seqs[r], ci.ppCols, lut, mDst, dDst, nullptr, isAmb, hasD);
        ci.ppIsAmbig[r] = isAmb ? 1 : 0;
        ci.ppHasDel[r] = hasD ? 1 : 0;
        ci.ppHash[r] = detail::hashByteSlice(mDst, (size_t)ci.ppCols);
      }
    } else if (usePaired) {
      std::mutex liMu;
      auto featPaired = [&](size_t lo, size_t hi, size_t) {
        std::vector<std::pair<int, int>> rowDels;
        rowDels.reserve(64);
        std::vector<LargeIns> localLi;
        for (size_t r = lo; r < hi; ++r) {
          uint8_t* mDst = ci.ppCols > 0 ? ci.ppMsa.data() + r * (size_t)ci.ppCols : nullptr;
          uint8_t* dDst = ci.ppCols > 0 ? ci.ppDel.data() + r * (size_t)ci.ppCols : nullptr;
          bool isAmb = false, hasD = false;
          detail::pxFusedFeaturizeRow(parsedP[c].view(r), ci.ppCols, lut, mDst, dDst, &rowDels, isAmb, hasD);
          ci.ppIsAmbig[r] = isAmb ? 1 : 0;
          ci.ppHasDel[r] = hasD ? 1 : 0;
          ci.ppHash[r] = detail::hashByteSlice(mDst, (size_t)ci.ppCols);
          if (hasD) {
            for (const auto& [col, ins] : rowDels) {
              if (ins > 127) localLi.push_back(LargeIns{(int)r, col, ins - 127});
            }
          }
        }
        if (!localLi.empty()) {
          std::lock_guard<std::mutex> lk(liMu);
          ci.ppLargeIns.insert(ci.ppLargeIns.end(), localLi.begin(), localLi.end());
        }
      };
      if (!outerParallel && (size_t)ci.ppStoredRows * (size_t)std::max(1, ci.ppCols) >= (size_t)128 * 1024 && ci.ppStoredRows >= 256)
        detail::parallelFor((size_t)ci.ppStoredRows, 128, featPaired);
      else
        featPaired(0, (size_t)ci.ppStoredRows, 0);
      if (!ci.ppLargeIns.empty()) {
        std::sort(ci.ppLargeIns.begin(), ci.ppLargeIns.end(), [](const LargeIns& a, const LargeIns& b2) {
          return a.row != b2.row ? a.row < b2.row : a.col < b2.col;
        });
      }
    } else if (ci.ppCols > 0) {
      bool isAmb = false, hasD = false;
      detail::pxFusedFeaturizeRow(ch.sequence, ci.ppCols, lut, ci.ppMsa.data(), ci.ppDel.data(), nullptr, isAmb, hasD);
    }
  });

  // 2. the paired rows: for Nucleo with species-tagged paired MSAs, pair by species matching upstream
  // MSAPairingEngine.pair_chains_by_species (msa_utils.py:296-380); otherwise ColabFold's row-aligned pairing.
  // Then the unpaired rows a paired row repeats are dropped.
  std::vector<std::vector<int>> pairedRows(C);        // rows of pp[c] the paired block takes (-1: padding)
  for (int c = 0; c < C; ++c) {
    const int sc = srcChain[c];
    pairedRows[c].resize((size_t)info[sc].ppStoredRows);
    for (int r = 0; r < info[sc].ppStoredRows; ++r) pairedRows[c][r] = r;
  }
  if (needPairing && nucleoSpeciesPairing) {
    const int maxPerSpecies = 600;
    std::vector<std::map<std::string, std::vector<int>>> chainSpeciesMap((size_t)C);
    std::vector<std::string> speciesOrder;
    std::map<std::string, int> allSpeciesCounts, speciesMinHits;
    for (int c = 0; c < C; ++c) {
      const auto& descs = info[srcChain[c]].pairedDescs;
      if (descs.size() <= 1) continue;
      auto& mp = chainSpeciesMap[(size_t)c];
      for (int r = 1; r < (int)descs.size(); ++r) {
        std::string sp = pxSpeciesId(descs[(size_t)r]);
        if (!sp.empty()) mp[std::move(sp)].push_back(r);
      }
      if (mp.empty()) continue;
      for (const auto& [sp, rows] : mp) {
        if (!allSpeciesCounts.count(sp)) {
          speciesOrder.push_back(sp);
          allSpeciesCounts[sp] = 0;
          speciesMinHits[sp] = maxPerSpecies;
        }
        allSpeciesCounts[sp] += 1;
        speciesMinHits[sp] = std::min(speciesMinHits[sp], (int)rows.size());
      }
    }
    std::map<int, std::vector<std::string>, std::greater<int>> rankedSpecies;
    for (const auto& sp : speciesOrder) {
      if (sp.empty() || allSpeciesCounts[sp] <= 1) continue;
      rankedSpecies[allSpeciesCounts[sp]].push_back(sp);
    }
    std::vector<std::vector<int>> finalIdxs;
    finalIdxs.push_back(std::vector<int>(C, 0));   // always keep Query
    int currentTotal = 0;
    for (const auto& [count, spList] : rankedSpecies) {
      std::vector<std::vector<int>> block;
      for (const auto& sp : spList) {
        const int take = speciesMinHits[sp];
        for (int k = 0; k < take; ++k) {
          std::vector<int> row(C, -1);
          for (int c = 0; c < C; ++c) {
            auto it = chainSpeciesMap[(size_t)c].find(sp);
            if (it != chainSpeciesMap[(size_t)c].end()) row[c] = it->second[k];
          }
          block.push_back(std::move(row));
        }
      }
      std::vector<double> rank(block.size(), 0.0);
      for (size_t i = 0; i < block.size(); ++i)
        for (int idx : block[i]) rank[i] += std::log(std::abs((double)(float)idx) + 1e-10);
      std::vector<size_t> order(block.size());
      for (size_t i = 0; i < order.size(); ++i) order[i] = i;
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b2) { return rank[a] < rank[b2]; });
      for (size_t i : order) finalIdxs.push_back(std::move(block[i]));
      currentTotal += (int)block.size();
      if (currentTotal >= MAXP) break;
    }
    if ((int)finalIdxs.size() > MAXP) finalIdxs.resize(MAXP);
    for (int c = 0; c < C; ++c) {
      pairedRows[c].resize(finalIdxs.size());
      for (size_t i = 0; i < finalIdxs.size(); ++i) pairedRows[c][i] = finalIdxs[i][c];
    }
  } else if (needPairing) {
    int depth = 0;
    for (int c = 0; c < C; ++c) {
      const int sc = srcChain[c];
      if (chains[c].kind == "protein" && info[sc].ppRows > 1) {
        if (depth && info[sc].ppRows != depth)
          throw std::runtime_error("the protein chains' paired MSAs are " + std::to_string(depth) + " and " +
                                   std::to_string(info[sc].ppRows) + " rows deep: a paired block is row-aligned across the "
                                   "chains (ColabFold's MMseqs2 pairing), each row one organism");
        depth = info[sc].ppRows;
      }
    }
    const int rows = std::min(std::max(depth, 1), MAXP);
    for (int c = 0; c < C; ++c) {
      const int sc = srcChain[c];
      pairedRows[c].assign(rows, -1);
      for (int r = 0; r < rows; ++r) if (r < info[sc].ppStoredRows) pairedRows[c][r] = r;
    }
  }
  // 3. paired rows all gap over the chains go
  std::vector<int> keepPaired;
  if (C > 0) {
    keepPaired.reserve(pairedRows[0].size());
    for (size_t i = 0; i < pairedRows[0].size(); ++i) {
      bool gaps = true;
      for (int c = 0; c < C && gaps; ++c) {
        const int pr = pairedRows[c][i];
        if (pr < 0) continue;
        const int sc = srcChain[c];
        const int pCols = info[sc].ppCols;
        if (pCols <= 0) continue;
        const uint8_t* pRow = info[sc].ppMsa.data() + (size_t)pr * pCols;
        for (int k = 0; k < pCols; ++k) if (pRow[k] != (uint8_t)MSA_GAP) { gaps = false; break; }
      }
      if (!gaps) keepPaired.push_back((int)i);
    }
  }
  const int maxP = std::min((int)keepPaired.size(), MAXP);
  const int maxUnpKeep = std::max(0, MAX - maxP);

  auto pairedCell = [&](int c, int i, int k) -> uint8_t {    // row i of chain c's paired block, column k
    const int sc = srcChain[c];
    const int r = pairedRows[c][i];
    if (r < 0 || k >= info[sc].ppCols) return (uint8_t)MSA_GAP;
    return info[sc].ppMsa[(size_t)r * info[sc].ppCols + k];
  };

  runWorkChains([&](int c) {
    detail::PxDedupSet dedupSet;
    detail::PxRowSet rowSet;
    std::string keyScratch;
    std::vector<uint8_t> mTmp, dTmp, profBatch, gapRow, fallbackRowBuf;
    std::vector<std::pair<int, int>> rowDels;
    rowDels.reserve(64);
    const auto& ch = chains[c];
    ChainInfo& ci = info[c];
    const bool polymer = ch.kind == "protein" || ch.kind == "rna" || ch.kind == "dna";
    const auto& lut = polymer ? fusedLutFor(ch.kind) : detail::pxFusedProtLut();
    const bool needProf = readsMsa(c) && ci.upCols > 0;
    const int L = ci.upCols;
    if (L > 0) { mTmp.resize((size_t)L); dTmp.resize((size_t)L); }
    if (needProf) {
      ci.profCounts.assign((size_t)L * 32, 0);
      ci.delSums.assign((size_t)L, 0);
    }
    if (needProf) profBatch.resize((size_t)255 * (size_t)L);
    int profBatchRows = 0;
    auto flushProfBatch = [&]() {
      if (profBatchRows > 0) {
        detail::pxAccumProfileTiled(profBatch.data(), profBatchRows, L, ci.profCounts.data());
        profBatchRows = 0;
      }
    };
    auto pushProfRow = [&](const uint8_t* mRow) {
      if (!needProf) return;
      std::memcpy(profBatch.data() + (size_t)profBatchRows * (size_t)L, mRow, (size_t)L);
      if (++profBatchRows >= 255) flushProfBatch();
    };

    const bool checkPaired = needPairing && readsMsa(c);
    if (checkPaired) {
      rowSet.reset((size_t)L, pairedRows[c].size() + 1);
      if (ci.ppCols == L) {
        gapRow.assign((size_t)L, (uint8_t)MSA_GAP);
        const uint64_t gapHash = detail::hashByteSlice(gapRow.data(), (size_t)L);
        for (size_t i = 0; i < pairedRows[c].size(); ++i) {
          const int pr = pairedRows[c][i];
          if (pr < 0) {
            rowSet.insert(gapRow.data(), gapHash);
          } else {
            const uint8_t* ptr = ci.ppMsa.data() + (size_t)pr * ci.ppCols;
            const uint64_t ph = !ci.ppHash.empty() ? ci.ppHash[(size_t)pr] : detail::hashByteSlice(ptr, (size_t)L);
            rowSet.insert(ptr, ph);
          }
        }
      } else {
        fallbackRowBuf.resize(pairedRows[c].size() * (size_t)L);
        for (size_t i = 0; i < pairedRows[c].size(); ++i) {
          uint8_t* dst = L > 0 ? fallbackRowBuf.data() + i * (size_t)L : nullptr;
          for (int k = 0; k < L; ++k) dst[k] = pairedCell(c, (int)i, k);
          rowSet.insert(dst, detail::hashByteSlice(dst, (size_t)L));
        }
      }
    }

    const bool hasPairedInUnp = !nucleo && !ci.skip && ch.kind == "protein" && !ch.paired.empty();
    const bool nucleoMergeSingle = nucleo && !needPairing && !ci.skip && ch.kind == "protein" && pairedFits[(size_t)c] && !parsedP[c].recs.empty();
    const bool doDedup = !ci.skip && (ch.kind == "protein" || ch.kind == "rna");
    size_t estRows = 1;
    if (ci.spliced) estRows = std::max<size_t>(1, ci.splicedRaw.recs.size());
    else if (hasPairedInUnp || nucleoMergeSingle) estRows = std::max<size_t>(1, parsedP[c].recs.size() + parsedU[c].recs.size());
    else if (doDedup) estRows = std::max<size_t>(1, parsedU[c].recs.size());

    if (readsMsa(c) && L > 0 && maxUnpKeep > 0) {
      const size_t capRows = std::min(estRows, (size_t)maxUnpKeep);
      ci.upKeptMsa.reserve(capRows * (size_t)L);
      ci.upKeptDel.reserve(capRows * (size_t)L);
    }

    const uint8_t* ppBase = ci.ppMsa.data();
    auto processRawRow = [&](std::string_view sv, bool useDedup, bool guaranteedInPaired) {
      uint8_t* mBuf = L > 0 ? mTmp.data() : nullptr;
      uint8_t* dBuf = L > 0 ? dTmp.data() : nullptr;
      const bool canKeepDirect = !checkPaired && readsMsa(c) && ci.upKeptRows < maxUnpKeep && !guaranteedInPaired;
      size_t directOff = 0;
      if (canKeepDirect && L > 0) {
        directOff = ci.upKeptMsa.size();
        ci.upKeptMsa.resize(directOff + (size_t)L);
        ci.upKeptDel.resize(directOff + (size_t)L);
        mBuf = ci.upKeptMsa.data() + directOff;
        dBuf = ci.upKeptDel.data() + directOff;
      }
      bool isAmbig = false, hasDel = false;
      detail::pxFusedFeaturizeRow(sv, L, lut, mBuf, dBuf, needProf ? &rowDels : nullptr, isAmbig, hasDel);
      uint64_t rh = 0;
      bool isUniq = true;
      bool keptNow = canKeepDirect;
      if (useDedup) {
        if (!isAmbig) {
          rh = detail::hashByteSlice(mBuf, (size_t)L);
          if ((dedupSet.entries.size() + 1) * 2 > dedupSet.slots.size()) {
            dedupSet.rehash(dedupSet.slots.empty() ? 16 : dedupSet.slots.size() * 2);
          }
          size_t slot = 0;
          if (dedupSet.findCleanSlot(mBuf, rh, ppBase, ci.upKeptMsa.data(), slot)) {
            isUniq = false;
            if (canKeepDirect && L > 0) {
              ci.upKeptMsa.resize(directOff);
              ci.upKeptDel.resize(directOff);
            }
          } else if (!canKeepDirect && checkPaired && readsMsa(c) && ci.upKeptRows < maxUnpKeep &&
                     !guaranteedInPaired && !rowSet.contains(mBuf, rh)) {
            // Store kept unpaired row once in upKeptMsa and point dedupSet straight at it (zero cleanArena copy).
            const size_t upOff = ci.upKeptMsa.size();
            if (L > 0) {
              ci.upKeptMsa.insert(ci.upKeptMsa.end(), mBuf, mBuf + L);
              ci.upKeptDel.insert(ci.upKeptDel.end(), dBuf, dBuf + L);
            }
            dedupSet.commitClean(slot, rh, detail::PxDedupSet::kSrcUp, upOff, mBuf);
            keptNow = true;
          } else {
            const uint8_t srcKind = canKeepDirect ? detail::PxDedupSet::kSrcUp : detail::PxDedupSet::kSrcClean;
            dedupSet.commitClean(slot, rh, srcKind, directOff, mBuf);
          }
        } else {
          bool copied = false;
          const std::string_view key = detail::pxExtractKey(sv, keyScratch, copied);
          const uint64_t kh = detail::hashByteSlice((const uint8_t*)key.data(), key.size());
          isUniq = dedupSet.insertAmbig(key, kh, copied);
          if (!isUniq && canKeepDirect && L > 0) {
            ci.upKeptMsa.resize(directOff);
            ci.upKeptDel.resize(directOff);
          }
        }
      }
      if (!isUniq) return;
      ++ci.upRows;
      if (needProf && hasDel) {
        uint64_t* dDst = ci.delSums.data();
        for (const auto& [col, ins] : rowDels) dDst[(size_t)col] += (uint64_t)ins;
      }
      if (needProf) pushProfRow(mBuf);
      if (keptNow) {
        ++ci.upKeptRows;
      } else if (readsMsa(c) && ci.upKeptRows < maxUnpKeep && !guaranteedInPaired &&
                 checkPaired && (isAmbig || !useDedup)) {
        rh = detail::hashByteSlice(mBuf, (size_t)L);
        if (!rowSet.contains(mBuf, rh)) {
          if (L > 0) {
            ci.upKeptMsa.insert(ci.upKeptMsa.end(), mBuf, mBuf + L);
            ci.upKeptDel.insert(ci.upKeptDel.end(), dBuf, dBuf + L);
          }
          ++ci.upKeptRows;
        }
      }
    };

    // Batched intra-chain parallel featurize+hash (L3-resident 2048-row tiles) followed by exact sequential dedup.
    auto processRawRange = [&](const detail::PxRawMsa& raw, size_t rBegin, size_t rEnd, bool guaranteedInPaired) {
      const size_t count = rEnd > rBegin ? (rEnd - rBegin) : 0;
      if (count == 0) return;
      if (outerParallel || L <= 0 || count < 512 || count * (size_t)L < (size_t)128 * 1024) {
        for (size_t r = rBegin; r < rEnd; ++r) processRawRow(raw.view(r), true, guaranteedInPaired);
        return;
      }
      constexpr size_t kBatch = 2048;
      const size_t bCap = std::min(kBatch, count);
      std::vector<uint8_t> bMsa(bCap * (size_t)L), bDel(bCap * (size_t)L);
      std::vector<uint64_t> bHash(bCap);
      std::vector<uint8_t> bAmbig(bCap), bHasDel(bCap);
      std::vector<std::vector<std::pair<int, int>>> bExtraIns(bCap);
      for (size_t base = rBegin; base < rEnd; base += kBatch) {
        const size_t bn = std::min(kBatch, rEnd - base);
        detail::parallelFor(bn, 128, [&](size_t lo, size_t hi, size_t) {
          std::vector<std::pair<int, int>> localDels;
          localDels.reserve(64);
          for (size_t j = lo; j < hi; ++j) {
            uint8_t* mDst = bMsa.data() + j * (size_t)L;
            uint8_t* dDst = bDel.data() + j * (size_t)L;
            bool isAmb = false, hasD = false;
            detail::pxFusedFeaturizeRow(raw.view(base + j), L, lut, mDst, dDst,
                                        needProf ? &localDels : nullptr, isAmb, hasD);
            bAmbig[j] = isAmb ? 1 : 0;
            bHasDel[j] = hasD ? 1 : 0;
            bHash[j] = detail::hashByteSlice(mDst, (size_t)L);
            bExtraIns[j].clear();
            if (needProf && hasD) {
              for (const auto& [col, ins] : localDels) {
                if (ins > 127) bExtraIns[j].emplace_back(col, ins - 127);
              }
            }
          }
        });
        for (size_t j = 0; j < bn; ++j) {
          const uint8_t* mBuf = bMsa.data() + j * (size_t)L;
          const uint8_t* dBuf = bDel.data() + j * (size_t)L;
          const bool isAmbig = bAmbig[j] != 0;
          const bool hasDel = bHasDel[j] != 0;
          const uint64_t rh = bHash[j];
          bool isUniq = true;
          bool keptNow = false;
          if (!isAmbig) {
            if ((dedupSet.entries.size() + 1) * 2 > dedupSet.slots.size()) {
              dedupSet.rehash(dedupSet.slots.empty() ? 16 : dedupSet.slots.size() * 2);
            }
            size_t slot = 0;
            if (dedupSet.findCleanSlot(mBuf, rh, ppBase, ci.upKeptMsa.data(), slot)) {
              isUniq = false;
            } else if (readsMsa(c) && ci.upKeptRows < maxUnpKeep && !guaranteedInPaired &&
                       (!checkPaired || !rowSet.contains(mBuf, rh))) {
              const size_t upOff = ci.upKeptMsa.size();
              ci.upKeptMsa.insert(ci.upKeptMsa.end(), mBuf, mBuf + L);
              ci.upKeptDel.insert(ci.upKeptDel.end(), dBuf, dBuf + L);
              dedupSet.commitClean(slot, rh, detail::PxDedupSet::kSrcUp, upOff, mBuf);
              keptNow = true;
            } else {
              dedupSet.commitClean(slot, rh, detail::PxDedupSet::kSrcClean, 0, mBuf);
            }
          } else {
            bool copied = false;
            const std::string_view key = detail::pxExtractKey(raw.view(base + j), keyScratch, copied);
            const uint64_t kh = detail::hashByteSlice((const uint8_t*)key.data(), key.size());
            isUniq = dedupSet.insertAmbig(key, kh, copied);
          }
          if (!isUniq) continue;
          ++ci.upRows;
          if (needProf) {
            if (hasDel) {
              uint64_t* dDst = ci.delSums.data();
              for (int k = 0; k < L; ++k) dDst[(size_t)k] += dBuf[k];
              for (const auto& [col, extra] : bExtraIns[j]) dDst[(size_t)col] += (uint64_t)extra;
            }
            pushProfRow(mBuf);
          }
          if (keptNow) {
            ++ci.upKeptRows;
          } else if (readsMsa(c) && ci.upKeptRows < maxUnpKeep && !guaranteedInPaired &&
                     isAmbig && (!checkPaired || !rowSet.contains(mBuf, rh))) {
            ci.upKeptMsa.insert(ci.upKeptMsa.end(), mBuf, mBuf + L);
            ci.upKeptDel.insert(ci.upKeptDel.end(), dBuf, dBuf + L);
            ++ci.upKeptRows;
          }
        }
      }
    };

    if (ci.spliced) {
      if (ci.splicedRaw.recs.empty()) {
        processRawRow(ch.sequence, false, false);
      } else {
        dedupSet.reset((size_t)L, ci.splicedRaw.recs.size());
        processRawRange(ci.splicedRaw, 0, ci.splicedRaw.recs.size(), false);
      }
    } else if (!doDedup) {
      processRawRow(ch.sequence, false, false);
    } else if (hasPairedInUnp && !parsedP[c].recs.empty()) {
      dedupSet.reset((size_t)L, parsedP[c].recs.size() + parsedU[c].recs.size());
      const size_t totalP = parsedP[c].recs.size();
      const bool reusePp = checkPaired && (ci.ppCols == L) && !ci.ppHash.empty();
      size_t liIdx = 0;
      const size_t reuseEnd = reusePp ? std::min(totalP, (size_t)ci.ppStoredRows) : 0;
      for (size_t r = 0; r < reuseEnd; ++r) {
        const uint8_t* mRow = ppBase + r * (size_t)L;
        bool isUniq = false;
        if (!ci.ppIsAmbig[r]) {
          isUniq = dedupSet.insertClean(mRow, ci.ppHash[r], ppBase, ci.upKeptMsa.data(),
                                        detail::PxDedupSet::kSrcPp, r * (size_t)L);
        } else {
          bool copied = false;
          const std::string_view key = detail::pxExtractKey(parsedP[c].view(r), keyScratch, copied);
          const uint64_t kh = detail::hashByteSlice((const uint8_t*)key.data(), key.size());
          isUniq = dedupSet.insertAmbig(key, kh, copied);
        }
        while (liIdx < ci.ppLargeIns.size() && ci.ppLargeIns[liIdx].row < (int)r) ++liIdx;
        if (!isUniq) continue;
        ++ci.upRows;
        if (needProf) {
          if (ci.ppHasDel[r]) {
            const uint8_t* dRow = ci.ppDel.data() + r * (size_t)L;
            uint64_t* dDst = ci.delSums.data();
            for (int k = 0; k < L; ++k) dDst[(size_t)k] += dRow[k];
            while (liIdx < ci.ppLargeIns.size() && ci.ppLargeIns[liIdx].row == (int)r) {
              dDst[(size_t)ci.ppLargeIns[liIdx].col] += (uint64_t)ci.ppLargeIns[liIdx].extra;
              ++liIdx;
            }
          }
          pushProfRow(mRow);
        }
      }
      if (reuseEnd < totalP) {
        if (checkPaired && ci.ppCols == L && (int)reuseEnd < ci.ppStoredRows) {
          const size_t guarEnd = std::min(totalP, (size_t)ci.ppStoredRows);
          processRawRange(parsedP[c], reuseEnd, guarEnd, true);
          if (guarEnd < totalP) processRawRange(parsedP[c], guarEnd, totalP, false);
        } else {
          processRawRange(parsedP[c], reuseEnd, totalP, false);
        }
      }
      processRawRange(parsedU[c], 0, parsedU[c].recs.size(), false);
    } else if (nucleoMergeSingle && !parsedP[c].recs.empty()) {
      // merge_single_protein_paired_msa: unpaired rows first, then paired rows after them, deduplicated.
      dedupSet.reset((size_t)L, parsedU[c].recs.size() + parsedP[c].recs.size());
      processRawRange(parsedU[c], 0, parsedU[c].recs.size(), false);
      processRawRange(parsedP[c], 0, parsedP[c].recs.size(), false);
    } else {
      if (parsedU[c].recs.empty()) {
        processRawRow(ch.sequence, false, false);
      } else {
        dedupSet.reset((size_t)L, parsedU[c].recs.size());
        processRawRange(parsedU[c], 0, parsedU[c].recs.size(), false);
      }
    }
    flushProfBatch();
  });
  std::vector<detail::PxRawMsa>{}.swap(parsedU);
  std::vector<detail::PxRawMsa>{}.swap(parsedP);

  // 4. the crop and the stack
  int maxU = 0;
  std::vector<int> us(C);
  for (int c = 0; c < C; ++c) { us[c] = std::max(0, std::min(info[srcChain[c]].upKeptRows, maxUnpKeep)); maxU = std::max(maxU, us[c]); }
  // Nucleo: when <= 1 distinct protein chain (no pairing deduplication) and no protein/RNA chain contributed unpaired rows
  // (e.g. a DNA-only job), FeatureAssemblyLine still stacks unpaired[0] (query) after paired[0] -> 2 identical query rows.
  if (nucleo && !needPairing && maxU == 0 && maxUnpKeep > 0) maxU = 1;
  const int R = maxP + maxU;
  // each token's chain and column (the batch's polymer chains in order: asym c + 1)
  std::vector<int> chainOf(T, -1), colOf(T, -1);
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0 && b.asymId[t] >= 1 && b.asymId[t] <= C && t < (int)b.residueOfToken.size()
                                   && b.residueOfToken[t] >= 0) { chainOf[t] = b.asymId[t] - 1; colOf[t] = b.residueIndex[t] - 1; }
  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  const size_t totalCells = (size_t)R * (size_t)T;
  bool allOn = true;
  for (int t = 0; t < T; ++t) if (!(b.seqMask[t] > 0)) { allOn = false; break; }
  std::vector<uint8_t> maskRow0((size_t)T);
  for (int t = 0; t < T; ++t) maskRow0[(size_t)t] = b.seqMask[t] > 0 ? 1 : 0;

  const bool usePrepack = (bool)allocPacked;
  int* pkDst = nullptr;
  std::vector<int> baseRow, queryPacked;
  std::vector<uint8_t> isDnaCol;
  std::vector<int8_t> msa;
  std::vector<uint8_t> del;
  if (usePrepack) {
    baseRow.resize((size_t)T);
    queryPacked.resize((size_t)T);
    if (dnaUnknownTo31) isDnaCol.assign((size_t)T, 0);
    for (int t = 0; t < T; ++t) {
      const int maskBit = b.seqMask[t] > 0 ? (1 << 16) : 0;
      baseRow[(size_t)t] = (int)MSA_GAP | maskBit;
      const bool dna = dnaUnknownTo31 && t < (int)b.isDna.size() && b.isDna[t] &&
                       t < (int)b.residueOfToken.size() && b.residueOfToken[t] >= 0;
      if (dna) isDnaCol[(size_t)t] = 1;
      int qCode = (int)(uint8_t)query[(size_t)t];
      if (dna && qCode == 30) qCode = 31;
      queryPacked[(size_t)t] = qCode | maskBit;
    }
    std::vector<int8_t>{}.swap(b.msa);
    std::vector<uint8_t>{}.swap(b.deletionMatrix);
    std::vector<uint8_t>{}.swap(b.msaMask);
    if (totalCells > 0 && !(pkDst = allocPacked(totalCells))) throw std::runtime_error("no room for the packed alignment");
  } else if (totalCells >= (size_t)256 * 1024) {
    // Overlap independent large buffer allocations + OS page faults across 3 workers.
    detail::parallelFor(3, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) {
        if (k == 0) msa.assign(totalCells, MSA_GAP);
        else if (k == 1) del.assign(totalCells, 0);
        else b.msaMask.assign(totalCells, allOn ? (uint8_t)1 : (uint8_t)0);
      }
    });
  } else {
    msa.assign(totalCells, MSA_GAP);
    del.assign(totalCells, 0);
    b.msaMask.assign(totalCells, allOn ? (uint8_t)1 : (uint8_t)0);
  }
  struct TokMap { int t, c, k; };
  std::vector<TokMap> active;
  active.reserve((size_t)T);
  bool anyActiveDna = false;
  for (int t = 0; t < T; ++t) {
    const int c = chainOf[t], k = colOf[t];
    if (c >= 0 && k >= 0 && k < info[srcChain[c]].upCols && readsMsa(c)) {
      active.push_back({t, c, k});
      if (dnaUnknownTo31 && !isDnaCol.empty() && isDnaCol[(size_t)t]) anyActiveDna = true;
    }
  }
  // Group contiguous tokens belonging to the same chain for row-major cache-friendly scatter.
  struct Span { int c, t0, count, tStart, kStart; bool contiguous; };
  std::vector<Span> spans;
  bool allActiveCovered = (T > 0 && (int)active.size() == T);
  for (size_t i = 0; i < active.size();) {
    size_t j = i + 1;
    const int tStart = active[i].t, kStart = active[i].k;
    bool contig = true;
    while (j < active.size() && active[j].c == active[i].c) {
      const int d = (int)(j - i);
      if (active[j].t != tStart + d || active[j].k != kStart + d) contig = false;
      ++j;
    }
    const int cnt = (int)(j - i);
    const ChainInfo& ci = info[srcChain[active[i].c]];
    if (!contig || kStart + cnt > ci.upCols || (maxP > 0 && ci.ppCols > 0 && kStart + cnt > ci.ppCols))
      allActiveCovered = false;
    spans.push_back({active[i].c, (int)i, cnt, tStart, kStart, contig});
    i = j;
  }
  // Protenix's patch: a non-protein chain's rows that are all gap in its columns read its query (a ligand's and a DNA
  // chain's every row; an RNA chain's past its alignment)
  std::vector<std::pair<int, int>> nonProtToks;
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0) {
    const int asym = b.asymId[t];
    const int c = asym - 1;
    if (c >= 0 && c < C && chains[c].kind == "protein") continue;
    nonProtToks.emplace_back(asym, t);
  }
  struct NonProtGroup { size_t beg, end; bool anyActive; };
  std::vector<NonProtGroup> npGroups;
  if (!nonProtToks.empty() && R > 1) {
    std::sort(nonProtToks.begin(), nonProtToks.end());
    std::vector<uint8_t> hasActive((size_t)T, 0);
    for (const auto& tm : active) hasActive[(size_t)tm.t] = 1;
    for (size_t i = 0; i < nonProtToks.size();) {
      const int asym = nonProtToks[i].first;
      size_t j = i;
      bool anyActive = false;
      while (j < nonProtToks.size() && nonProtToks[j].first == asym) {
        if (hasActive[(size_t)nonProtToks[j].second]) anyActive = true;
        ++j;
      }
      npGroups.push_back({i, j, anyActive});
      i = j;
    }
  }
#if LF_PROTENIX_X86_AVX2
  const bool useAvx2Pack = pkDst != nullptr && detail::pxHasAvx2();
#endif
  auto packPxRun = [&](int* dst, const uint8_t* tSrc, const uint8_t* dSrc, size_t n) {
#if LF_PROTENIX_X86_AVX2
    if (useAvx2Pack && n >= 8) { detail::packPxRunAvx2(dst, tSrc, dSrc, n); return; }
#endif
    for (size_t k = 0; k < n; ++k) dst[k] = (int)tSrc[k] | ((int)dSrc[k] << 8) | (1 << 16);
  };
  // Fused parallel row-block scatter + msaMask + non-protein query patch (touches each row once while L1-hot).
  auto scatterRows = [&](size_t lo, size_t hi, size_t) {
    for (size_t ur = lo; ur < hi; ++ur) {
      const int r = (int)ur;
      const bool isPaired = r < maxP;
      if (pkDst) {
        int* pkRow = pkDst + ur * (size_t)T;
        if (r == 0) {
          if (T > 0) std::memcpy(pkRow, queryPacked.data(), (size_t)T * sizeof(int));
        } else if (!allActiveCovered && T > 0) {
          std::memcpy(pkRow, baseRow.data(), (size_t)T * sizeof(int));
        }
        for (const auto& sp : spans) {
          const int c = sp.c;
          const ChainInfo& ci = info[srcChain[c]];
          const uint8_t* mSrc = nullptr;
          const uint8_t* dSrc = nullptr;
          int srcCols = 0;
          if (isPaired) {
            const int pr = pairedRows[c][keepPaired[r]];
            if (pr >= 0) {
              srcCols = ci.ppCols;
              mSrc = ci.ppMsa.data() + (size_t)pr * srcCols;
              dSrc = ci.ppDel.data() + (size_t)pr * srcCols;
            }
          } else if (r - maxP < us[c]) {
            const size_t row = (size_t)(r - maxP);
            srcCols = ci.upCols;
            mSrc = ci.upKeptMsa.data() + row * (size_t)srcCols;
            dSrc = ci.upKeptDel.data() + row * (size_t)srcCols;
          }
          if (!mSrc || srcCols <= 0) {
            if (allActiveCovered && r >= 1)
              std::memcpy(pkRow + sp.tStart, baseRow.data() + sp.tStart, (size_t)sp.count * sizeof(int));
            continue;
          }
          if (sp.contiguous && sp.kStart + sp.count <= srcCols) {
            if (r == 0) {
              for (int j = 0; j < sp.count; ++j) pkRow[sp.tStart + j] |= ((int)dSrc[sp.kStart + j] << 8);
            } else {
              packPxRun(pkRow + sp.tStart, mSrc + sp.kStart, dSrc + sp.kStart, (size_t)sp.count);
            }
          } else if (r == 0) {
            for (int i = sp.t0; i < sp.t0 + sp.count; ++i) {
              const int k = active[i].k;
              if (k < srcCols) pkRow[active[i].t] |= ((int)dSrc[k] << 8);
            }
          } else {
            for (int i = sp.t0; i < sp.t0 + sp.count; ++i) {
              const int k = active[i].k;
              if (k < srcCols) {
                const int t = active[i].t;
                pkRow[t] = (int)mSrc[k] | ((int)dSrc[k] << 8) | (1 << 16);
              }
            }
          }
        }
        if (r >= 1) {
          if (anyActiveDna) {
            for (const auto& tm : active)
              if (isDnaCol[(size_t)tm.t] && (pkRow[tm.t] & 0xFF) == 30) pkRow[tm.t] = (pkRow[tm.t] & ~0xFF) | 31;
          }
          for (const auto& g : npGroups) {
            if (!g.anyActive) {
              for (size_t p = g.beg; p < g.end; ++p) pkRow[nonProtToks[p].second] = queryPacked[(size_t)nonProtToks[p].second];
            } else {
              bool gaps = true;
              for (size_t p = g.beg; p < g.end; ++p) {
                if ((pkRow[nonProtToks[p].second] & 0xFF) != MSA_GAP) { gaps = false; break; }
              }
              if (gaps) {
                for (size_t p = g.beg; p < g.end; ++p) {
                  const int t = nonProtToks[p].second;
                  pkRow[t] = (pkRow[t] & ~0xFF) | (queryPacked[(size_t)t] & 0xFF);
                }
              }
            }
          }
        }
        continue;
      }
      int8_t* mDst = msa.data() + ur * (size_t)T;
      uint8_t* dDst = del.data() + ur * (size_t)T;
      if (r == 0 && T > 0) std::memcpy(mDst, query.data(), (size_t)T);
      if (!allOn && T > 0) std::memcpy(b.msaMask.data() + ur * (size_t)T, maskRow0.data(), (size_t)T);
      for (const auto& sp : spans) {
        const int c = sp.c;
        const ChainInfo& ci = info[srcChain[c]];
        const uint8_t* mSrc = nullptr;
        const uint8_t* dSrc = nullptr;
        int srcCols = 0;
        if (isPaired) {
          const int pr = pairedRows[c][keepPaired[r]];
          if (pr >= 0) {
            srcCols = ci.ppCols;
            mSrc = ci.ppMsa.data() + (size_t)pr * srcCols;
            dSrc = ci.ppDel.data() + (size_t)pr * srcCols;
          }
        } else if (r - maxP < us[c]) {
          const size_t row = (size_t)(r - maxP);
          srcCols = ci.upCols;
          mSrc = ci.upKeptMsa.data() + row * (size_t)srcCols;
          dSrc = ci.upKeptDel.data() + row * (size_t)srcCols;
        }
        if (!mSrc || srcCols <= 0) continue;
        if (sp.contiguous && sp.kStart + sp.count <= srcCols) {
          if (r == 0) {
            std::memcpy(dDst + sp.tStart, dSrc + sp.kStart, (size_t)sp.count);
          } else {
            std::memcpy(mDst + sp.tStart, mSrc + sp.kStart, (size_t)sp.count);
            std::memcpy(dDst + sp.tStart, dSrc + sp.kStart, (size_t)sp.count);
          }
        } else if (r == 0) {
          for (int i = sp.t0; i < sp.t0 + sp.count; ++i) {
            const int k = active[i].k;
            if (k < srcCols) dDst[active[i].t] = dSrc[k];
          }
        } else {
          for (int i = sp.t0; i < sp.t0 + sp.count; ++i) {
            const int k = active[i].k;
            if (k < srcCols) {
              const int t = active[i].t;
              mDst[t] = (int8_t)mSrc[k];
              dDst[t] = dSrc[k];
            }
          }
        }
      }
      if (r >= 1) {
        for (const auto& g : npGroups) {
          if (!g.anyActive) {
            for (size_t p = g.beg; p < g.end; ++p) {
              const int t = nonProtToks[p].second;
              mDst[t] = query[t];
            }
          } else {
            bool gaps = true;
            for (size_t p = g.beg; p < g.end; ++p) {
              if (mDst[nonProtToks[p].second] != MSA_GAP) { gaps = false; break; }
            }
            if (gaps) {
              for (size_t p = g.beg; p < g.end; ++p) {
                const int t = nonProtToks[p].second;
                mDst[t] = query[t];
              }
            }
          }
        }
      }
    }
  };
  if (totalCells >= (size_t)256 * 1024 && R >= 64) detail::parallelFor((size_t)R, 128, scatterRows);
  else scatterRows(0, (size_t)R, 0);

  int outRows = R;
  if (queryOnce && R > 1) {
    bool self = true;
    if (usePrepack) {
      for (int r = 1; r < R && self; ++r) {
        const int* row = pkDst + (size_t)r * (size_t)T;
        for (int t = 0; t < T; ++t) {
          if (b.seqMask[t] > 0 && (row[t] & 0xFF) != (pkDst[t] & 0xFF)) { self = false; break; }
        }
      }
    } else {
      for (int r = 1; r < R && self; ++r) {
        for (int t = 0; t < T; ++t) {
          if (b.seqMask[t] > 0 && msa[(size_t)r * (size_t)T + (size_t)t] != msa[(size_t)t]) { self = false; break; }
        }
      }
    }
    if (self) outRows = 1;
  }
  if (outRows != R) {
    if (usePrepack) {
      if (T > 0) {
        std::vector<int> row0(pkDst, pkDst + (size_t)T);
        if (!(pkDst = allocPacked((size_t)T))) throw std::runtime_error("no room for the packed alignment");
        std::memcpy(pkDst, row0.data(), (size_t)T * sizeof(int));
      } else {
        (void)allocPacked(0);
      }
    } else {
      msa.resize((size_t)outRows * (size_t)T);
      del.resize((size_t)outRows * (size_t)T);
      b.msaMask.resize((size_t)outRows * (size_t)T);
    }
  }
  b.sequences = outRows;
  if (!usePrepack) { b.msa = std::move(msa); b.deletionMatrix = std::move(del); }
  b.pairedRows = std::min(maxP, outRows);
  for (int t = 0; t < T; ++t) {
    const int c = chainOf[t], k = colOf[t];
    if (c < 0 || k < 0 || k >= info[srcChain[c]].upCols || !readsMsa(c)) continue;
    const ChainInfo& ci = info[srcChain[c]];
    const double invDen = (double)ci.upRows;
    const uint32_t* cnt = ci.profCounts.data() + (size_t)k * 32;
    float* dst = b.profile.data() + (size_t)t * RESTYPES;
    for (int j = 0; j < RESTYPES; ++j) dst[j] = (float)((double)cnt[j] / invDen);
    b.deletionMean[t] = (float)((double)ci.delSums[(size_t)k] / invDen);
  }
  return true;
}

// Protenix projections read the DNA unknown from the otherwise unused
// MSA alphabet slot 31. Class 30 is the RNA unknown.
inline void protenixMsaDnaUnknown(Batch& b) {
  for (int t = 0; t < b.tokens; ++t) if (b.isDna[t] && b.residueOfToken[t] >= 0)   // (a DNA column: not a free DN ligand, OpenDDE 1.1.0)
    for (int r = 0; r < b.sequences; ++r) {
      auto& code = b.msa[(size_t)r * b.tokens + t];
      if (code == 30) code = 31;
    }
}

}  // namespace lf
