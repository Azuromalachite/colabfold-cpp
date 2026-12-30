// Standalone 0-ULP bit-exact parity + 10-cycle ABBA benchmark for Nucleo / Protenix-2
// multi-chain species-paired MSA optimization in featurise/protenix_pool.h.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "featurise/featurise.h"
#include "featurise/protenix_pool.h"

// Verbatim origin/next (ef4501c7, post-#463) reference implementation for exact 0-ULP parity & ABBA timing.
namespace lf {
namespace next_px {

struct PxMsa { std::vector<std::string> seqs, descs; };

namespace detail {
using ::lf::detail::hasAvx2;
using ::lf::detail::hasAvx512BwVlPopcnt;
using ::lf::detail::POPCNT8_LUT;
using ::lf::detail::COMPACT8_LUT;
using ::lf::detail::parallelFor;
using ::lf::detail::maxParallelThreads;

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
inline int pxCtz32(uint32_t m) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx = 0;
  _BitScanForward(&idx, m);
  return (int)idx;
#else
  return __builtin_ctz(m);
#endif
}
#if LF_PROTENIX_X86_AVX512 || LF_PROTENIX_ARM_NEON
inline int pxCtz64(uint64_t m) noexcept {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long idx = 0;
  _BitScanForward64(&idx, m);
  return (int)idx;
#elif defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx = 0;
  if (_BitScanForward(&idx, (uint32_t)m)) return (int)idx;
  _BitScanForward(&idx, (uint32_t)(m >> 32));
  return (int)idx + 32;
#else
  return __builtin_ctzll(m);
#endif
}
#endif
inline int pxPopcnt32(uint32_t m) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  return (int)__popcnt(m);
#else
  return __builtin_popcount(m);
#endif
}
#if LF_PROTENIX_X86_AVX512 || LF_PROTENIX_ARM_NEON
inline int pxPopcnt64(uint64_t m) noexcept {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_ARM64))
  return (int)__popcnt64(m);
#elif defined(_MSC_VER) && !defined(__clang__)
  return (int)(__popcnt((uint32_t)m) + __popcnt((uint32_t)(m >> 32)));
#else
  return __builtin_popcountll(m);
#endif
}
#endif
#if LF_PROTENIX_X86_AVX2
inline bool pxHasAvx2() noexcept { return hasAvx2(); }
#endif
#if LF_PROTENIX_X86_AVX512
inline bool pxHasAvx512() noexcept { return hasAvx512BwVlPopcnt(); }
#endif
#if LF_PROTENIX_ARM_NEON
inline uint16_t pxNeonMovemask16(uint8x16_t mask) noexcept {
  static constexpr uint8_t kBitWeights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t bits = vandq_u8(mask, vld1q_u8(kBitWeights));
  const uint8x8_t lo = vget_low_u8(bits);
  const uint8x8_t hi = vget_high_u8(bits);
  const uint8x8_t p1 = vpadd_u8(lo, hi);
  const uint8x8_t p2 = vpadd_u8(p1, p1);
  const uint8x8_t p3 = vpadd_u8(p2, p2);
  return vget_lane_u16(vreinterpret_u16_u8(p3), 0);
}
#endif
inline uint64_t hashByteSlice(const uint8_t* p, size_t n) noexcept {
  constexpr uint64_t kP1 = 0x9e3779b185ebca87ULL;
  constexpr uint64_t kP2 = 0xc2b2ae3d27d4eb4fULL;
  constexpr uint64_t kP3 = 0x165667b19e3779f9ULL;
  constexpr uint64_t kP4 = 0x85ebca77c2b2ae63ULL;
  uint64_t h0 = 0x243f6a8885a308d3ULL ^ (uint64_t)n * kP1;
  uint64_t h1 = 0x13198a2e03707344ULL ^ (uint64_t)n * kP2;
  uint64_t h2 = 0xa4093822299f31d0ULL;
  uint64_t h3 = 0x082efa98ec4e6c89ULL;
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    uint64_t w0, w1, w2, w3;
    std::memcpy(&w0, p + i + 0, 8);
    std::memcpy(&w1, p + i + 8, 8);
    std::memcpy(&w2, p + i + 16, 8);
    std::memcpy(&w3, p + i + 24, 8);
    h0 = (h0 ^ w0) * kP1;
    h1 = (h1 ^ w1) * kP2;
    h2 = (h2 ^ w2) * kP3;
    h3 = (h3 ^ w3) * kP4;
  }
  uint64_t h = (h0 ^ (h1 >> 29)) + (h2 ^ (h3 >> 31));
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ w) * kP1;
  }
  if (i < n) {
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, n - i);
    h = (h ^ tail) * kP2;
  }
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return h;
}
#if LF_PROTENIX_X86_AVX512
__attribute__((target("avx512f,avx512bw,avx512vl")))
inline const char* pxFirstLowerAvx512(const char* p, size_t n) noexcept {
  const __m512i vLo = _mm512_set1_epi8('a');
  const __m512i v26 = _mm512_set1_epi8(26);
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
    const __mmask64 m = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, vLo), v26);
    if (m) return p + i + (size_t)pxCtz64((uint64_t)m);
  }
  for (; i < n; ++i) {
    if ((unsigned int)((unsigned char)p[i] - 97u) < 26u) return p + i;
  }
  return nullptr;
}
#endif
#if LF_PROTENIX_X86_AVX2
__attribute__((target("avx2")))
inline const char* pxFirstLowerAvx2(const char* p, size_t n) noexcept {
  const __m256i vOff = _mm256_set1_epi8((char)(97 - 128));
  const __m256i vLim = _mm256_set1_epi8((char)(26 - 128));
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(vLim, _mm256_sub_epi8(v, vOff)));
    if (m) return p + i + (size_t)pxCtz32(m);
  }
  for (; i < n; ++i) {
    if ((unsigned int)((unsigned char)p[i] - 97u) < 26u) return p + i;
  }
  return nullptr;
}
#endif
inline const char* pxFirstLower(const char* p, size_t n) noexcept {
#if LF_PROTENIX_X86_AVX512
  if (n >= 64 && pxHasAvx512()) return pxFirstLowerAvx512(p, n);
#endif
#if LF_PROTENIX_X86_AVX2
  if (n >= 32 && pxHasAvx2()) return pxFirstLowerAvx2(p, n);
#endif
#if LF_PROTENIX_ARM_NEON
  if (n >= 16) {
    const uint8x16_t vLo = vdupq_n_u8('a');
    const uint8x16_t v26 = vdupq_n_u8(26);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
      const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(p + i));
      const uint8x16_t m = vcltq_u8(vsubq_u8(v, vLo), v26);
      if (vmaxvq_u8(m) != 0) return p + i + (size_t)pxCtz32((uint32_t)pxNeonMovemask16(m));
    }
    for (; i < n; ++i) {
      if ((unsigned int)((unsigned char)p[i] - 97u) < 26u) return p + i;
    }
    return nullptr;
  }
#endif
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
  size_t i = prefix + 1;
  while (i < n) {
    const char* nxt = pxFirstLower(src + i, n - i);
    const size_t run = nxt ? (size_t)(nxt - (src + i)) : (n - i);
    if (run) {
      std::memcpy(dst, src + i, run);
      dst += run;
    }
    if (!nxt) break;
    i += run + 1;
    while (i < n && (unsigned int)((unsigned char)src[i] - 97u) < 26u) ++i;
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
  if (total >= 1024) m.recs.reserve(total / 256 + 16);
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
#if LF_PROTENIX_X86_AVX512
__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
inline int pxCountMappedStdAvx512(const char* p, size_t n) noexcept {
  const __m512i vA = _mm512_set1_epi8('A');
  const __m512i v26 = _mm512_set1_epi8(26);
  const __m512i vDash = _mm512_set1_epi8('-');
  int cols = 0;
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
    const __mmask64 m = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, vA), v26) |
                        _mm512_cmpeq_epi8_mask(v, vDash);
    cols += pxPopcnt64((uint64_t)m);
  }
  for (; i < n; ++i) {
    const unsigned char c = (unsigned char)p[i];
    if ((unsigned int)(c - 'A') < 26u || c == '-') ++cols;
  }
  return cols;
}
__attribute__((target("avx512f,avx512bw,avx512vl")))
inline bool pxIsAllGapAvx512(const uint8_t* p, int n) noexcept {
  const __m512i vGap = _mm512_set1_epi8((char)MSA_GAP);
  int i = 0;
  for (; i + 64 <= n; i += 64) {
    if (_mm512_cmpneq_epi8_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(p + i)), vGap) != 0)
      return false;
  }
  for (; i < n; ++i) if (p[i] != (uint8_t)MSA_GAP) return false;
  return true;
}
#endif
#if LF_PROTENIX_X86_AVX2
__attribute__((target("avx2")))
inline int pxCountMappedStdAvx2(const char* p, size_t n) noexcept {
  const __m256i vOff = _mm256_set1_epi8((char)(65 - 128));
  const __m256i vLim = _mm256_set1_epi8((char)(26 - 128));
  const __m256i vDash = _mm256_set1_epi8('-');
  int cols = 0;
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i ok = _mm256_or_si256(_mm256_cmpgt_epi8(vLim, _mm256_sub_epi8(v, vOff)),
                                       _mm256_cmpeq_epi8(v, vDash));
    cols += pxPopcnt32((uint32_t)_mm256_movemask_epi8(ok));
  }
  for (; i < n; ++i) {
    const unsigned char c = (unsigned char)p[i];
    if ((unsigned int)(c - 'A') < 26u || c == '-') ++cols;
  }
  return cols;
}
__attribute__((target("avx2")))
inline bool pxIsAllGapAvx2(const uint8_t* p, int n) noexcept {
  const __m256i vGap = _mm256_set1_epi8((char)MSA_GAP);
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)), vGap)) != -1)
      return false;
  }
  for (; i < n; ++i) if (p[i] != (uint8_t)MSA_GAP) return false;
  return true;
}
#endif
inline int pxCountMappedStd(const char* p, size_t n) noexcept {
#if LF_PROTENIX_X86_AVX512
  if (n >= 64 && pxHasAvx512()) return pxCountMappedStdAvx512(p, n);
#endif
#if LF_PROTENIX_X86_AVX2
  if (n >= 32 && pxHasAvx2()) return pxCountMappedStdAvx2(p, n);
#endif
#if LF_PROTENIX_ARM_NEON
  if (n >= 16) {
    const uint8x16_t vA = vdupq_n_u8('A');
    const uint8x16_t v26 = vdupq_n_u8(26);
    const uint8x16_t vDash = vdupq_n_u8('-');
    const uint8x16_t vOne = vdupq_n_u8(1);
    int cols = 0;
    size_t i = 0;
    while (i + 16 <= n) {
      uint8x16_t acc = vdupq_n_u8(0);
      const size_t chunkEnd = std::min(n, i + 255u * 16u);
      for (; i + 16 <= chunkEnd; i += 16) {
        const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(p + i));
        const uint8x16_t ok = vorrq_u8(vcltq_u8(vsubq_u8(v, vA), v26), vceqq_u8(v, vDash));
        acc = vaddq_u8(acc, vandq_u8(ok, vOne));
      }
      cols += (int)vaddlvq_u8(acc);
    }
    for (; i < n; ++i) {
      const unsigned char c = (unsigned char)p[i];
      if ((unsigned int)(c - 'A') < 26u || c == '-') ++cols;
    }
    return cols;
  }
#endif
  int cols = 0;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char c = (unsigned char)p[i];
    if ((unsigned int)(c - 'A') < 26u || c == '-') ++cols;
  }
  return cols;
}
inline int pxCountCols(std::string_view sv, const std::array<int8_t, 256>& fusedLut) {
  if (&fusedLut == &pxFusedProtLut() || &fusedLut == &pxFusedRnaLut() || &fusedLut == &pxFusedDnaLut()) {
    return pxCountMappedStd(sv.data(), sv.size());
  }
  int cols = 0;
  const char* p = sv.data();
  const size_t n = sv.size();
  for (size_t i = 0; i < n; ++i) {
    if (fusedLut[(unsigned char)p[i]] >= 0) ++cols;
  }
  return cols;
}
inline bool pxIsAllGap(const uint8_t* p, int n) noexcept {
#if LF_PROTENIX_X86_AVX512
  if (n >= 64 && pxHasAvx512()) return pxIsAllGapAvx512(p, n);
#endif
#if LF_PROTENIX_X86_AVX2
  if (n >= 32 && pxHasAvx2()) return pxIsAllGapAvx2(p, n);
#endif
#if LF_PROTENIX_ARM_NEON
  if (n >= 16) {
    const uint8x16_t vGap = vdupq_n_u8((uint8_t)MSA_GAP);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
      if (vminvq_u8(vceqq_u8(vld1q_u8(p + i), vGap)) == 0) return false;
    }
    for (; i < n; ++i) if (p[i] != (uint8_t)MSA_GAP) return false;
    return true;
  }
#endif
  for (int i = 0; i < n; ++i) if (p[i] != (uint8_t)MSA_GAP) return false;
  return true;
}

// 32-byte 'A'..'Z' fused AF3 tag tables (bit 5 = 32 flags ambiguous residues).
alignas(32) inline constexpr uint8_t kPxFusedProt32[32] = {
    0, 35, 4, 3, 6, 13, 7, 8, 9, 52, 11, 10, 12, 2, 52, 14,
    5, 1, 15, 16, 36, 19, 17, 20, 18, 38, 0, 0, 0, 0, 0, 0};
alignas(32) inline constexpr uint8_t kPxFusedRna32[32] = {
    22, 62, 24, 62, 62, 62, 23, 62, 62, 62, 62, 62, 62, 30, 62, 62,
    62, 62, 62, 62, 25, 62, 62, 62, 62, 62, 0, 0, 0, 0, 0, 0};
alignas(32) inline constexpr uint8_t kPxFusedDna32[32] = {
    26, 62, 28, 62, 62, 62, 27, 62, 62, 62, 62, 62, 62, 30, 62, 62,
    62, 62, 62, 29, 62, 62, 62, 62, 62, 62, 0, 0, 0, 0, 0, 0};
// 32-byte 'A'..'Z' raw Protenix code tables (used by pxFeaturize / pxFeaturizeCompact; '-' maps to 31).
alignas(32) inline constexpr uint8_t kPxRawProt32[32] = {
    0, 3, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14,
    5, 1, 15, 16, 4, 19, 17, 20, 18, 6, 0, 0, 0, 0, 0, 0};
alignas(32) inline constexpr uint8_t kPxRawRna32[32] = {
    21, 25, 23, 25, 25, 25, 22, 25, 25, 25, 25, 25, 25, 25, 25, 25,
    25, 25, 25, 25, 24, 25, 25, 25, 25, 25, 0, 0, 0, 0, 0, 0};
alignas(32) inline constexpr uint8_t kPxRawDna32[32] = {
    26, 30, 28, 30, 30, 30, 27, 30, 30, 30, 30, 30, 30, 30, 30, 30,
    30, 30, 30, 29, 30, 30, 30, 30, 30, 30, 0, 0, 0, 0, 0, 0};

// Precomputed per-8-bit-mask deletion deltas & trailing insertion counts for branchless COMPACT8_LUT featurization.
inline constexpr std::array<uint64_t, 256> makePxDelDelta8Lut() noexcept {
  std::array<uint64_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    uint64_t word = 0;
    int out = 0, prev = -1;
    for (int b = 0; b < 8; ++b) {
      if ((m >> b) & 1) {
        word |= (uint64_t)(b - prev - 1) << (out * 8);
        prev = b;
        ++out;
      }
    }
    t[(size_t)m] = word;
  }
  return t;
}
inline constexpr std::array<uint8_t, 256> makePxTrailIns8Lut() noexcept {
  std::array<uint8_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    int last = -1;
    for (int b = 0; b < 8; ++b) if ((m >> b) & 1) last = b;
    t[(size_t)m] = (uint8_t)(7 - last);
  }
  return t;
}
alignas(64) inline constexpr std::array<uint64_t, 256> kPxDelDelta8 = makePxDelDelta8Lut();
alignas(64) inline constexpr std::array<uint8_t, 256> kPxTrailIns8 = makePxTrailIns8Lut();

#if LF_PROTENIX_X86_AVX2 || LF_PROTENIX_X86_AVX512
__attribute__((target("ssse3"), always_inline))
inline void pxEmitSlice8Sse(__m128i rawLo8, uint32_t m8, __m128i vMask31_128,
                            int& col, int& ins, uint8_t* mRow, uint8_t* dRow,
                            std::vector<std::pair<int, int>>* largeIns,
                            uint64_t& ambigOr, uint64_t& delOr) {
  const int cnt = (int)POPCNT8_LUT[m8];
  if (__builtin_expect(cnt == 0, 0)) {
    ins += 8;
    return;
  }
  const __m128i cIdx = _mm_cvtsi64_si128((long long)COMPACT8_LUT[m8]);
  const __m128i comp = _mm_shuffle_epi8(rawLo8, cIdx);
  // Only the low 8 lanes of cIdx hold COMPACT8_LUT (upper 8 lanes are 0 and replicate rawLo8[0]).
  ambigOr |= (uint64_t)_mm_cvtsi128_si64(comp);
  _mm_storel_epi64(reinterpret_cast<__m128i*>(mRow + col), _mm_and_si128(comp, vMask31_128));
  const uint64_t dw = kPxDelDelta8[m8];
  const int d0 = (int)(dw & 0xFFu) + ins;
  const uint64_t dStore = (dw & ~0xFFULL) | (uint64_t)(d0 < 127 ? d0 : 127);
  std::memcpy(dRow + col, &dStore, 8);
  if (__builtin_expect(d0 > 127, 0)) {
    if (largeIns) largeIns->emplace_back(col, d0 - 127);
  }
  delOr |= dStore;
  col += cnt;
  ins = (int)kPxTrailIns8[m8];
}
#endif
#if LF_PROTENIX_X86_AVX512
__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void pxFeaturizeCompactAvx512(const char* p, size_t n, int cols, const uint8_t lut32[32],
                                     size_t& i, int& col, int& ins, uint8_t* mRow, uint8_t* dRow,
                                     std::vector<std::pair<int, int>>* largeIns,
                                     bool& isAmbig, bool& hasDel) {
  const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut32));
  const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut32 + 16));
  const __m512i vLutLo = _mm512_broadcast_i32x4(lo16);
  const __m512i vLutHi = _mm512_broadcast_i32x4(hi16);
  const __m512i vA = _mm512_set1_epi8('A');
  const __m512i va = _mm512_set1_epi8('a');
  const __m512i v26 = _mm512_set1_epi8(26);
  const __m512i vDash = _mm512_set1_epi8('-');
  const __m512i vGap = _mm512_set1_epi8((char)MSA_GAP);
  const __m512i v15 = _mm512_set1_epi8(15);
  const __m512i v16 = _mm512_set1_epi8(16);
  const __m128i vMask31_128 = _mm_set1_epi8(31);
  uint64_t ambigOr = 0;
  uint64_t delOr = 0;
  while (i + 64 <= n && col + 64 <= cols) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
    const __m512i idx = _mm512_sub_epi8(v, vA);
    const __mmask64 isDash = _mm512_cmpeq_epi8_mask(v, vDash);
    const __mmask64 clean = _mm512_cmplt_epu8_mask(idx, v26) | isDash;
    const __mmask64 low = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, va), v26);
    if (__builtin_expect((uint64_t)(clean | low) != ~0ULL, 0)) break;
    const __mmask64 isHi = _mm512_cmpgt_epi8_mask(idx, v15);
    const __m512i raw = _mm512_mask_mov_epi8(
        _mm512_mask_mov_epi8(_mm512_shuffle_epi8(vLutLo, idx), isHi,
                             _mm512_shuffle_epi8(vLutHi, _mm512_sub_epi8(idx, v16))),
        isDash, vGap);
    const uint64_t cm = (uint64_t)clean;
    const __m128i r0 = _mm512_castsi512_si128(raw);
    const __m128i r1 = _mm512_extracti32x4_epi32(raw, 1);
    const __m128i r2 = _mm512_extracti32x4_epi32(raw, 2);
    const __m128i r3 = _mm512_extracti32x4_epi32(raw, 3);
    pxEmitSlice8Sse(r0, (uint32_t)(cm & 0xFFu), vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    pxEmitSlice8Sse(_mm_srli_si128(r0, 8), (uint32_t)((cm >> 8) & 0xFFu), vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    pxEmitSlice8Sse(r1, (uint32_t)((cm >> 16) & 0xFFu), vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    pxEmitSlice8Sse(_mm_srli_si128(r1, 8), (uint32_t)((cm >> 24) & 0xFFu), vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    pxEmitSlice8Sse(r2, (uint32_t)((cm >> 32) & 0xFFu), vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    pxEmitSlice8Sse(_mm_srli_si128(r2, 8), (uint32_t)((cm >> 40) & 0xFFu), vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    pxEmitSlice8Sse(r3, (uint32_t)((cm >> 48) & 0xFFu), vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    pxEmitSlice8Sse(_mm_srli_si128(r3, 8), (uint32_t)((cm >> 56) & 0xFFu), vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    i += 64;
  }
  if (ambigOr & 0x2020202020202020ULL) isAmbig = true;
  if (delOr != 0) hasDel = true;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void packPxRunAvx512(int* dst, const uint8_t* tok, const uint8_t* del, size_t n) noexcept {
  const __m512i vMask = _mm512_set1_epi32(1 << 16);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m128i t16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tok + k));
    const __m128i d16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(del + k));
    const __m512i r = _mm512_or_si512(
        _mm512_or_si512(_mm512_cvtepu8_epi32(t16), _mm512_slli_epi32(_mm512_cvtepu8_epi32(d16), 8)), vMask);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + k), r);
  }
  for (; k < n; ++k) dst[k] = (int)tok[k] | ((int)del[k] << 8) | (1 << 16);
}
#endif

#if LF_PROTENIX_X86_AVX2
__attribute__((target("avx2")))
inline void pxFeaturizeCompactAvx2(const char* p, size_t n, int cols, const uint8_t lut32[32],
                                   size_t& i, int& col, int& ins, uint8_t* mRow, uint8_t* dRow,
                                   std::vector<std::pair<int, int>>* largeIns,
                                   bool& isAmbig, bool& hasDel) {
  const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut32));
  const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut32 + 16));
  const __m256i vLutLo = _mm256_broadcastsi128_si256(lo16);
  const __m256i vLutHi = _mm256_broadcastsi128_si256(hi16);
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i vLoUp = _mm256_set1_epi8('A' - 1);
  const __m256i vHiUp = _mm256_set1_epi8('Z' + 1);
  const __m256i vLoLw = _mm256_set1_epi8('a' - 1);
  const __m256i vHiLw = _mm256_set1_epi8('z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vGap = _mm256_set1_epi8((char)MSA_GAP);
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m128i vMask31_128 = _mm_set1_epi8(31);
  uint64_t ambigOr = 0;
  uint64_t delOr = 0;
  while (i + 32 <= n && col + 32 <= cols) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoUp), _mm256_cmpgt_epi8(vHiUp, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    const __m256i isClean = _mm256_or_si256(isUp, isDash);
    const __m256i isLow = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoLw), _mm256_cmpgt_epi8(vHiLw, v));
    if (__builtin_expect(_mm256_movemask_epi8(_mm256_or_si256(isClean, isLow)) != -1, 0)) break;
    const __m256i idx = _mm256_sub_epi8(v, vA);
    const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
    const __m256i raw = _mm256_blendv_epi8(
        _mm256_blendv_epi8(_mm256_shuffle_epi8(vLutLo, idx),
                           _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16)), isHi),
        vGap, isDash);
    const uint32_t cm = (uint32_t)_mm256_movemask_epi8(isClean);
    const __m128i r0 = _mm256_castsi256_si128(raw);
    const __m128i r1 = _mm256_extracti128_si256(raw, 1);
    pxEmitSlice8Sse(r0, cm & 0xFFu, vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    pxEmitSlice8Sse(_mm_srli_si128(r0, 8), (cm >> 8) & 0xFFu, vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    pxEmitSlice8Sse(r1, (cm >> 16) & 0xFFu, vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    pxEmitSlice8Sse(_mm_srli_si128(r1, 8), (cm >> 24) & 0xFFu, vMask31_128, col, ins, mRow, dRow, largeIns, ambigOr, delOr);
    i += 32;
  }
  if (ambigOr & 0x2020202020202020ULL) isAmbig = true;
  if (delOr != 0) hasDel = true;
}

__attribute__((target("avx2")))
inline void packPxRunAvx2(int* dst, const uint8_t* tok, const uint8_t* del, size_t n) noexcept {
  const __m256i vMask = _mm256_set1_epi32(1 << 16);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m128i t16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tok + k));
    const __m128i d16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(del + k));
    const __m128i tdLo = _mm_unpacklo_epi8(t16, d16);
    const __m128i tdHi = _mm_unpackhi_epi8(t16, d16);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_or_si256(_mm256_cvtepu16_epi32(tdLo), vMask));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k + 8), _mm256_or_si256(_mm256_cvtepu16_epi32(tdHi), vMask));
  }
  for (; k + 8 <= n; k += 8) {
    const __m128i t8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tok + k));
    const __m128i d8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(del + k));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k),
                        _mm256_or_si256(_mm256_cvtepu16_epi32(_mm_unpacklo_epi8(t8, d8)), vMask));
  }
  for (; k < n; ++k) dst[k] = (int)tok[k] | ((int)del[k] << 8) | (1 << 16);
}
#endif

#if LF_PROTENIX_ARM_NEON
inline void pxFeaturizeCompactNeon(const char* p, size_t n, int cols, const uint8_t lut32[32],
                                   size_t& i, int& col, int& ins, uint8_t* mRow, uint8_t* dRow,
                                   std::vector<std::pair<int, int>>* largeIns,
                                   bool& isAmbig, bool& hasDel) {
  const uint8x16x2_t tbl = {{vld1q_u8(lut32), vld1q_u8(lut32 + 16)}};
  const uint8x16_t vA = vdupq_n_u8('A');
  const uint8x16_t va = vdupq_n_u8('a');
  const uint8x16_t v26 = vdupq_n_u8(26);
  const uint8x16_t vDash = vdupq_n_u8('-');
  const uint8x16_t vGap = vdupq_n_u8((uint8_t)MSA_GAP);
  const uint8x8_t vMask31_8 = vdup_n_u8(31);
  uint8x8_t vAmbigOr8 = vdup_n_u8(0);
  uint64_t delOr = 0;
  while (i + 16 <= n && col + 16 <= cols) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(p + i));
    const uint8x16_t idx = vsubq_u8(v, vA);
    const uint8x16_t isDash = vceqq_u8(v, vDash);
    const uint8x16_t isClean = vorrq_u8(vcltq_u8(idx, v26), isDash);
    const uint8x16_t isLow = vcltq_u8(vsubq_u8(v, va), v26);
    if (__builtin_expect(vminvq_u8(vorrq_u8(isClean, isLow)) == 0, 0)) break;
    const uint8x16_t raw = vbslq_u8(isDash, vGap, vqtbl2q_u8(tbl, idx));
    const uint16_t cm = pxNeonMovemask16(isClean);
    const uint32_t mLo = cm & 0xFFu;
    const uint32_t mHi = cm >> 8;
    {
      const int cnt = (int)POPCNT8_LUT[mLo];
      if (__builtin_expect(cnt != 0, 1)) {
        const uint8x8_t cIdx = vreinterpret_u8_u64(vdup_n_u64(COMPACT8_LUT[mLo]));
        const uint8x8_t comp = vtbl1_u8(vget_low_u8(raw), cIdx);
        vAmbigOr8 = vorr_u8(vAmbigOr8, comp);
        vst1_u8(mRow + col, vand_u8(comp, vMask31_8));
        const uint64_t dw = kPxDelDelta8[mLo];
        const int d0 = (int)(dw & 0xFFu) + ins;
        const uint64_t dStore = (dw & ~0xFFULL) | (uint64_t)(d0 < 127 ? d0 : 127);
        std::memcpy(dRow + col, &dStore, 8);
        if (__builtin_expect(d0 > 127, 0)) {
          if (largeIns) largeIns->emplace_back(col, d0 - 127);
        }
        delOr |= dStore;
        col += cnt;
        ins = (int)kPxTrailIns8[mLo];
      } else {
        ins += 8;
      }
    }
    {
      const int cnt = (int)POPCNT8_LUT[mHi];
      if (__builtin_expect(cnt != 0, 1)) {
        const uint8x8_t cIdx = vreinterpret_u8_u64(vdup_n_u64(COMPACT8_LUT[mHi]));
        const uint8x8_t comp = vtbl1_u8(vget_high_u8(raw), cIdx);
        vAmbigOr8 = vorr_u8(vAmbigOr8, comp);
        vst1_u8(mRow + col, vand_u8(comp, vMask31_8));
        const uint64_t dw = kPxDelDelta8[mHi];
        const int d0 = (int)(dw & 0xFFu) + ins;
        const uint64_t dStore = (dw & ~0xFFULL) | (uint64_t)(d0 < 127 ? d0 : 127);
        std::memcpy(dRow + col, &dStore, 8);
        if (__builtin_expect(d0 > 127, 0)) {
          if (largeIns) largeIns->emplace_back(col, d0 - 127);
        }
        delOr |= dStore;
        col += cnt;
        ins = (int)kPxTrailIns8[mHi];
      } else {
        ins += 8;
      }
    }
    i += 16;
  }
  if ((vmaxv_u8(vAmbigOr8) & 32u) != 0) isAmbig = true;
  if (delOr != 0) hasDel = true;
}

inline void packPxRunNeon(int* dst, const uint8_t* tok, const uint8_t* del, size_t n) noexcept {
  const uint32x4_t vMask = vdupq_n_u32(1u << 16);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const uint8x16_t t16 = vld1q_u8(tok + k);
    const uint8x16_t d16 = vld1q_u8(del + k);
    const uint16x8_t td0 = vreinterpretq_u16_u8(vzip1q_u8(t16, d16));
    const uint16x8_t td1 = vreinterpretq_u16_u8(vzip2q_u8(t16, d16));
    vst1q_s32(dst + k + 0, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_low_u16(td0)), vMask)));
    vst1q_s32(dst + k + 4, vreinterpretq_s32_u32(vorrq_u32(vmovl_high_u16(td0), vMask)));
    vst1q_s32(dst + k + 8, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_low_u16(td1)), vMask)));
    vst1q_s32(dst + k + 12, vreinterpretq_s32_u32(vorrq_u32(vmovl_high_u16(td1), vMask)));
  }
  for (; k < n; ++k) dst[k] = (int)tok[k] | ((int)del[k] << 8) | (1 << 16);
}
#endif

// Single-pass featurize using fused LUT, returning:
//   isAmbig: true iff any ambiguous uppercase char, non-lowercase unmapped byte, or col != cols
//   hasDel : true iff any mapped column [0, cols) had ins > 0
//   rowDels: if onlyLargeIns == false, (col, rawIns) for every mapped column with ins > 0;
//            if onlyLargeIns == true , (col, rawIns - 127) only when rawIns > 127 (enables branchless SIMD path).
inline void pxFusedFeaturizeRow(std::string_view sv, int cols, const std::array<int8_t, 256>& fusedLut,
                                uint8_t* mRow, uint8_t* dRow,
                                std::vector<std::pair<int, int>>* rowDels,
                                bool& outIsAmbig, bool& outHasDel,
                                bool onlyLargeIns = false) {
  const char* p = sv.data();
  const size_t n = sv.size();
  int col = 0, ins = 0;
  bool isAmbig = false;
  bool hasDel = false;
  if (rowDels) rowDels->clear();
  size_t i = 0;
  const bool canBranchless = (rowDels == nullptr) || onlyLargeIns;
  const uint8_t* simdLut32 = (&fusedLut == &pxFusedProtLut()) ? kPxFusedProt32
                           : (&fusedLut == &pxFusedRnaLut())  ? kPxFusedRna32
                           : (&fusedLut == &pxFusedDnaLut())  ? kPxFusedDna32
                                                              : nullptr;
#if LF_PROTENIX_X86_AVX512
  const bool useAvx512 = canBranchless && simdLut32 != nullptr && pxHasAvx512();
#endif
#if LF_PROTENIX_X86_AVX2
  const bool useAvx2 = canBranchless && simdLut32 != nullptr && pxHasAvx2();
#endif
#if LF_PROTENIX_SIMD
  const __m128i loBound = _mm_set1_epi8((char)(65 - 128));
  const __m128i hiBound = _mm_set1_epi8((char)(26 - 128));
  const __m128i dashVec = _mm_set1_epi8('-');
#endif
  while (i < n) {
    if (canBranchless && simdLut32 != nullptr && col < cols) {
#if LF_PROTENIX_X86_AVX512
      if (useAvx512 && i + 64 <= n && col + 64 <= cols) {
        pxFeaturizeCompactAvx512(p, n, cols, simdLut32, i, col, ins, mRow, dRow, rowDels, isAmbig, hasDel);
        if (i >= n) break;
      }
#endif
#if LF_PROTENIX_X86_AVX2
      if (useAvx2 && i + 32 <= n && col + 32 <= cols) {
        pxFeaturizeCompactAvx2(p, n, cols, simdLut32, i, col, ins, mRow, dRow, rowDels, isAmbig, hasDel);
        if (i >= n) break;
      }
#endif
#if LF_PROTENIX_ARM_NEON
      if (i + 16 <= n && col + 16 <= cols) {
        pxFeaturizeCompactNeon(p, n, cols, simdLut32, i, col, ins, mRow, dRow, rowDels, isAmbig, hasDel);
        if (i >= n) break;
      }
#endif
    }
    if (ins == 0 && col < cols) {
#if LF_PROTENIX_SIMD
      while (i + 16 <= n && col < cols) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(p + i));
        const __m128i upper = _mm_cmplt_epi8(_mm_sub_epi8(v, loBound), hiBound);
        const __m128i dash = _mm_cmpeq_epi8(v, dashVec);
        const int mask = _mm_movemask_epi8(_mm_or_si128(upper, dash));
        int runLen = (mask == 0xFFFF) ? 16 : pxCtz32((unsigned)(~mask & 0xFFFF));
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
#elif !LF_PROTENIX_ARM_NEON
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
          if (rowDels) {
            if (!onlyLargeIns) rowDels->emplace_back(col, ins);
            else if (ins > 127) rowDels->emplace_back(col, ins - 127);
          }
        }
      }
      ++col;
      ins = 0;
    } else if (tag == -1) {
      ++ins;
      while (i < n && (unsigned int)((unsigned char)p[i] - 97u) < 26u) { ++ins; ++i; }
    } else if (tag >= 32) {
      isAmbig = true;
      if (col < cols) {
        mRow[col] = (uint8_t)(tag - 32);
        dRow[col] = (uint8_t)(ins < 127 ? ins : 127);
        if (ins) {
          hasDel = true;
          if (rowDels) {
            if (!onlyLargeIns) rowDels->emplace_back(col, ins);
            else if (ins > 127) rowDels->emplace_back(col, ins - 127);
          }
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

#if LF_PROTENIX_X86_AVX512
__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void pxFlushProf2Avx512(uint32_t* dst, const uint8_t* a, const uint8_t* b) noexcept {
  for (int off = 0; off < 32; off += 16) {
    const __m512i va = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + off)));
    const __m512i vb = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + off)));
    const __m512i cur = _mm512_loadu_si512(reinterpret_cast<const void*>(dst + off));
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + off), _mm512_add_epi32(cur, _mm512_add_epi32(va, vb)));
  }
}
__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void pxAccumDelChunkAvx512(const uint8_t* delBuf, const uint32_t* idxs, int r0, int rn,
                                  int cols, int c0, int cw, uint64_t* delSums) noexcept {
  int k = 0;
  for (; k + 32 <= cw; k += 32) {
    __m512i acc = _mm512_setzero_si512();
    for (int r = 0; r < rn; ++r) {
      const size_t row = idxs ? (size_t)idxs[r0 + r] : (size_t)(r0 + r);
      const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(delBuf + row * (size_t)cols + c0 + k));
      acc = _mm512_add_epi16(acc, _mm512_cvtepu8_epi16(d));
    }
    alignas(64) uint16_t tmp[32];
    _mm512_store_si512(reinterpret_cast<void*>(tmp), acc);
    for (int j = 0; j < 32; ++j) delSums[(size_t)(c0 + k + j)] += tmp[j];
  }
  for (; k < cw; ++k) {
    uint64_t s = 0;
    for (int r = 0; r < rn; ++r) {
      const size_t row = idxs ? (size_t)idxs[r0 + r] : (size_t)(r0 + r);
      s += delBuf[row * (size_t)cols + c0 + k];
    }
    delSums[(size_t)(c0 + k)] += s;
  }
}
#endif
#if LF_PROTENIX_X86_AVX2
__attribute__((target("avx2")))
inline void pxFlushProf2Avx2(uint32_t* dst, const uint8_t* a, const uint8_t* b) noexcept {
  for (int off = 0; off < 32; off += 8) {
    const __m256i va = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + off)));
    const __m256i vb = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + off)));
    const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_add_epi32(cur, _mm256_add_epi32(va, vb)));
  }
}
__attribute__((target("avx2")))
inline void pxAccumDelChunkAvx2(const uint8_t* delBuf, const uint32_t* idxs, int r0, int rn,
                                int cols, int c0, int cw, uint64_t* delSums) noexcept {
  int k = 0;
  for (; k + 16 <= cw; k += 16) {
    __m256i acc = _mm256_setzero_si256();
    for (int r = 0; r < rn; ++r) {
      const size_t row = idxs ? (size_t)idxs[r0 + r] : (size_t)(r0 + r);
      const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(delBuf + row * (size_t)cols + c0 + k));
      acc = _mm256_add_epi16(acc, _mm256_cvtepu8_epi16(d));
    }
    alignas(32) uint16_t tmp[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), acc);
    for (int j = 0; j < 16; ++j) delSums[(size_t)(c0 + k + j)] += tmp[j];
  }
  for (; k < cw; ++k) {
    uint64_t s = 0;
    for (int r = 0; r < rn; ++r) {
      const size_t row = idxs ? (size_t)idxs[r0 + r] : (size_t)(r0 + r);
      s += delBuf[row * (size_t)cols + c0 + k];
    }
    delSums[(size_t)(c0 + k)] += s;
  }
}
#endif
#if LF_PROTENIX_ARM_NEON
inline void pxFlushProf2Neon(uint32_t* dst, const uint8_t* a, const uint8_t* b) noexcept {
  for (int off = 0; off < 32; off += 16) {
    const uint8x16_t va = vld1q_u8(a + off);
    const uint8x16_t vb = vld1q_u8(b + off);
    const uint16x8_t lo16 = vaddl_u8(vget_low_u8(va), vget_low_u8(vb));
    const uint16x8_t hi16 = vaddl_high_u8(va, vb);
    vst1q_u32(dst + off + 0, vaddq_u32(vld1q_u32(dst + off + 0), vmovl_u16(vget_low_u16(lo16))));
    vst1q_u32(dst + off + 4, vaddq_u32(vld1q_u32(dst + off + 4), vmovl_high_u16(lo16)));
    vst1q_u32(dst + off + 8, vaddq_u32(vld1q_u32(dst + off + 8), vmovl_u16(vget_low_u16(hi16))));
    vst1q_u32(dst + off + 12, vaddq_u32(vld1q_u32(dst + off + 12), vmovl_high_u16(hi16)));
  }
}
inline void pxAccumDelChunkNeon(const uint8_t* delBuf, const uint32_t* idxs, int r0, int rn,
                                int cols, int c0, int cw, uint64_t* delSums) noexcept {
  int k = 0;
  for (; k + 16 <= cw; k += 16) {
    uint16x8_t lo = vdupq_n_u16(0), hi = vdupq_n_u16(0);
    for (int r = 0; r < rn; ++r) {
      const size_t row = idxs ? (size_t)idxs[r0 + r] : (size_t)(r0 + r);
      const uint8x16_t d = vld1q_u8(delBuf + row * (size_t)cols + c0 + k);
      lo = vaddw_u8(lo, vget_low_u8(d));
      hi = vaddw_high_u8(hi, d);
    }
    uint16_t tmp[16];
    vst1q_u16(tmp, lo);
    vst1q_u16(tmp + 8, hi);
    for (int j = 0; j < 16; ++j) delSums[(size_t)(c0 + k + j)] += tmp[j];
  }
  for (; k < cw; ++k) {
    uint64_t s = 0;
    for (int r = 0; r < rn; ++r) {
      const size_t row = idxs ? (size_t)idxs[r0 + r] : (size_t)(r0 + r);
      s += delBuf[row * (size_t)cols + c0 + k];
    }
    delSums[(size_t)(c0 + k)] += s;
  }
}
#endif

// Accumulate profile counts for a column range [cBeg, cEnd) using 2 uint8_t banks (64-col tiles = 4 KB L1D)
// and 510-row chunks (255 * 2: each bank increments <= 255 times, guaranteed zero uint8_t overflow).
// Row-outer tiling keeps each 510-row chunk L2-hot across all columns in [cBeg, cEnd).
// When idxs != nullptr, gathers rows via rows[idxs[r] * cols + c0]; otherwise contiguous rows[r * cols + c0].
inline void pxAccumProfileRange(const uint8_t* rows, const uint32_t* idxs, int numRows, int cols,
                                int cBeg, int cEnd, uint32_t* profCounts) {
  if (numRows <= 0 || cBeg >= cEnd) return;
  constexpr int kColTile = 64;
  constexpr int kRowChunk = 510;  // 255 * 2: guaranteed <= 255 per uint8_t bank
#if LF_PROTENIX_X86_AVX512
  const bool useAvx512 = pxHasAvx512();
#endif
#if LF_PROTENIX_X86_AVX2
  const bool useAvx2 = pxHasAvx2();
#endif
  for (int r0 = 0; r0 < numRows; r0 += kRowChunk) {
    const int rn = std::min(kRowChunk, numRows - r0);
    for (int c0 = cBeg; c0 < cEnd; c0 += kColTile) {
      const int cw = std::min(kColTile, cEnd - c0);
      alignas(32) uint8_t tile0[kColTile][32] = {};
      alignas(32) uint8_t tile1[kColTile][32] = {};
      int r = 0;
      for (; r + 2 <= rn; r += 2) {
        const size_t idx0 = idxs ? (size_t)idxs[r0 + r + 0] : (size_t)(r0 + r + 0);
        const size_t idx1 = idxs ? (size_t)idxs[r0 + r + 1] : (size_t)(r0 + r + 1);
        const uint8_t* s0 = rows + idx0 * (size_t)cols + c0;
        const uint8_t* s1 = rows + idx1 * (size_t)cols + c0;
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
        const size_t idx0 = idxs ? (size_t)idxs[r0 + r] : (size_t)(r0 + r);
        const uint8_t* s0 = rows + idx0 * (size_t)cols + c0;
        for (int k = 0; k < cw; ++k) ++tile0[k][s0[k]];
      }
      for (int k = 0; k < cw; ++k) {
        uint32_t* dst = profCounts + (size_t)(c0 + k) * 32;
#if LF_PROTENIX_X86_AVX512
        if (useAvx512) { pxFlushProf2Avx512(dst, tile0[k], tile1[k]); continue; }
#endif
#if LF_PROTENIX_X86_AVX2
        if (useAvx2) { pxFlushProf2Avx2(dst, tile0[k], tile1[k]); continue; }
#endif
#if LF_PROTENIX_ARM_NEON
        pxFlushProf2Neon(dst, tile0[k], tile1[k]);
#else
        for (int j = 0; j < 32; ++j) dst[j] += (uint32_t)tile0[k][j] + (uint32_t)tile1[k][j];
#endif
      }
    }
  }
}

inline void pxAccumDelSumsRange(const uint8_t* delBuf, const uint32_t* idxs, int numRows, int cols,
                                int cBeg, int cEnd, uint64_t* delSums) {
  if (numRows <= 0 || cBeg >= cEnd) return;
  constexpr int kRowChunk = 512;  // 512 * 127 = 65024 <= 65535 (fits uint16_t!)
#if LF_PROTENIX_X86_AVX512
  const bool useAvx512 = pxHasAvx512();
#endif
#if LF_PROTENIX_X86_AVX2
  const bool useAvx2 = pxHasAvx2();
#endif
  const int cw = cEnd - cBeg;
  for (int r0 = 0; r0 < numRows; r0 += kRowChunk) {
    const int rn = std::min(kRowChunk, numRows - r0);
#if LF_PROTENIX_X86_AVX512
    if (useAvx512 && cw >= 32) { pxAccumDelChunkAvx512(delBuf, idxs, r0, rn, cols, cBeg, cw, delSums); continue; }
#endif
#if LF_PROTENIX_X86_AVX2
    if (useAvx2 && cw >= 16) { pxAccumDelChunkAvx2(delBuf, idxs, r0, rn, cols, cBeg, cw, delSums); continue; }
#endif
#if LF_PROTENIX_ARM_NEON
    if (cw >= 16) { pxAccumDelChunkNeon(delBuf, idxs, r0, rn, cols, cBeg, cw, delSums); continue; }
#endif
    for (int r = 0; r < rn; ++r) {
      const size_t row = idxs ? (size_t)idxs[r0 + r] : (size_t)(r0 + r);
      const uint8_t* dr = delBuf + row * (size_t)cols + cBeg;
      for (int k = 0; k < cw; ++k) delSums[(size_t)(cBeg + k)] += dr[k];
    }
  }
}

inline void pxAccumProfileTiled(const uint8_t* rows, int numRows, int cols, uint32_t* profCounts) {
  pxAccumProfileRange(rows, nullptr, numRows, cols, 0, cols, profCounts);
}

inline void pxAccumProfileTiledParallel(const uint8_t* rows, int numRows, int cols, uint32_t* profCounts) {
  if (numRows <= 0 || cols <= 0) return;
  const size_t total = (size_t)numRows * (size_t)cols;
  if (total >= (size_t)128 * 1024 && numRows >= 1024 && cols <= 1024) {
    // Row-partitioned workers stream contiguous rows with 100% cache-line utilization.
    std::mutex mergeMu;
    parallelFor((size_t)numRows, 512, [&](size_t lo, size_t hi, size_t) {
      std::vector<uint32_t> local((size_t)cols * 32, 0);
      pxAccumProfileRange(rows + lo * (size_t)cols, nullptr, (int)(hi - lo), cols, 0, cols, local.data());
      std::lock_guard<std::mutex> lk(mergeMu);
      for (size_t k = 0; k < local.size(); ++k) profCounts[k] += local[k];
    });
    return;
  }
  constexpr int kColTile = 64;
  const size_t nTiles = (size_t)((cols + kColTile - 1) / kColTile);
  if (total >= (size_t)128 * 1024 && nTiles >= 2) {
    parallelFor(nTiles, 1, [&](size_t lo, size_t hi, size_t) {
      const int cBeg = (int)lo * kColTile;
      const int cEnd = std::min(cols, (int)hi * kColTile);
      pxAccumProfileRange(rows, nullptr, numRows, cols, cBeg, cEnd, profCounts);
    });
  } else {
    pxAccumProfileRange(rows, nullptr, numRows, cols, 0, cols, profCounts);
  }
}

struct PxCompact {
  int rows = 0, cols = 0;
  std::vector<uint8_t> msa;
  std::vector<uint8_t> del;
};
#if LF_PROTENIX_X86_AVX512
__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void pxFeaturizeRawRunAvx512(const char* p, size_t n, int cols, const uint8_t lut32[32],
                                    size_t& i, int& col, uint8_t* mRow, uint8_t* dRow) noexcept {
  const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut32));
  const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut32 + 16));
  const __m512i vLutLo = _mm512_broadcast_i32x4(lo16);
  const __m512i vLutHi = _mm512_broadcast_i32x4(hi16);
  const __m512i vA = _mm512_set1_epi8('A');
  const __m512i v26 = _mm512_set1_epi8(26);
  const __m512i vDash = _mm512_set1_epi8('-');
  const __m512i vGap = _mm512_set1_epi8(31);
  const __m512i v15 = _mm512_set1_epi8(15);
  const __m512i v16 = _mm512_set1_epi8(16);
  const __m512i vZero = _mm512_setzero_si512();
  while (i + 64 <= n && col < cols) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
    const __m512i idx = _mm512_sub_epi8(v, vA);
    const __mmask64 isDash = _mm512_cmpeq_epi8_mask(v, vDash);
    const __mmask64 clean = _mm512_cmplt_epu8_mask(idx, v26) | isDash;
    const __mmask64 isHi = _mm512_cmpgt_epi8_mask(idx, v15);
    const __m512i loRes = _mm512_shuffle_epi8(vLutLo, idx);
    const __m512i hiRes = _mm512_shuffle_epi8(vLutHi, _mm512_sub_epi8(idx, v16));
    const __m512i raw = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(loRes, isHi, hiRes), isDash, vGap);
    const int avail = cols - col;
    if (clean == ~0ULL && avail >= 64) {
      _mm512_storeu_si512(reinterpret_cast<void*>(mRow + col), raw);
      _mm512_storeu_si512(reinterpret_cast<void*>(dRow + col), vZero);
      col += 64; i += 64; continue;
    }
    int runLen = (clean == ~0ULL) ? 64 : pxCtz64(~(uint64_t)clean);
    if (runLen > avail) runLen = avail;
    if (runLen > 0) {
      const __mmask64 km = (runLen == 64) ? ~0ULL : ((1ULL << runLen) - 1ULL);
      _mm512_mask_storeu_epi8(reinterpret_cast<void*>(mRow + col), km, raw);
      _mm512_mask_storeu_epi8(reinterpret_cast<void*>(dRow + col), km, vZero);
      col += runLen; i += (size_t)runLen;
    }
    break;
  }
}
#endif
#if LF_PROTENIX_X86_AVX2
__attribute__((target("avx2")))
inline void pxFeaturizeRawRunAvx2(const char* p, size_t n, int cols, const uint8_t lut32[32],
                                  size_t& i, int& col, uint8_t* mRow, uint8_t* dRow) noexcept {
  const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut32));
  const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut32 + 16));
  const __m256i vLutLo = _mm256_broadcastsi128_si256(lo16);
  const __m256i vLutHi = _mm256_broadcastsi128_si256(hi16);
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vGap = _mm256_set1_epi8(31);
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m256i vZero = _mm256_setzero_si256();
  while (i + 32 <= n && col < cols) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    const uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(isUp, isDash));
    const __m256i idx = _mm256_sub_epi8(v, vA);
    const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
    const __m256i raw = _mm256_blendv_epi8(
        _mm256_blendv_epi8(_mm256_shuffle_epi8(vLutLo, idx),
                           _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16)), isHi),
        vGap, isDash);
    const int avail = cols - col;
    if (mask == 0xFFFFFFFFu && avail >= 32) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(mRow + col), raw);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dRow + col), vZero);
      col += 32; i += 32; continue;
    }
    int runLen = (mask == 0xFFFFFFFFu) ? 32 : pxCtz32(~mask);
    if (runLen > avail) runLen = avail;
    if (runLen > 0) {
      alignas(32) uint8_t tmp[32];
      _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), raw);
      std::memcpy(mRow + col, tmp, (size_t)runLen);
      std::memset(dRow + col, 0, (size_t)runLen);
      col += runLen; i += (size_t)runLen;
    }
    break;
  }
}
#endif
#if LF_PROTENIX_ARM_NEON
inline void pxFeaturizeRawRunNeon(const char* p, size_t n, int cols, const uint8_t lut32[32],
                                  size_t& i, int& col, uint8_t* mRow, uint8_t* dRow) noexcept {
  const uint8x16x2_t tbl = {{vld1q_u8(lut32), vld1q_u8(lut32 + 16)}};
  const uint8x16_t vA = vdupq_n_u8('A');
  const uint8x16_t v26 = vdupq_n_u8(26);
  const uint8x16_t vDash = vdupq_n_u8('-');
  const uint8x16_t vGap = vdupq_n_u8(31);
  const uint8x16_t vZero = vdupq_n_u8(0);
  while (i + 16 <= n && col < cols) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(p + i));
    const uint8x16_t idx = vsubq_u8(v, vA);
    const uint8x16_t isDash = vceqq_u8(v, vDash);
    const uint8x16_t isClean = vorrq_u8(vcltq_u8(idx, v26), isDash);
    const uint8x16_t raw = vbslq_u8(isDash, vGap, vqtbl2q_u8(tbl, idx));
    const int avail = cols - col;
    if (vminvq_u8(isClean) != 0 && avail >= 16) {
      vst1q_u8(mRow + col, raw);
      vst1q_u8(dRow + col, vZero);
      col += 16; i += 16; continue;
    }
    const uint16_t cm = pxNeonMovemask16(isClean);
    int runLen = (cm == 0xFFFFu) ? 16 : pxCtz32((uint32_t)(~cm & 0xFFFFu));
    if (runLen > avail) runLen = avail;
    if (runLen > 0) {
      uint8_t tmp[16];
      vst1q_u8(tmp, raw);
      std::memcpy(mRow + col, tmp, (size_t)runLen);
      std::memset(dRow + col, 0, (size_t)runLen);
      col += runLen; i += (size_t)runLen;
    }
    break;
  }
}
#endif

inline void pxFeaturizeRawRowU8(std::string_view sv, int cols, const std::array<int8_t, 256>& lut,
                                const uint8_t lut32[32], uint8_t* mRow, uint8_t* dRow) noexcept {
  const char* p = sv.data();
  const size_t n = sv.size();
  int col = 0, ins = 0;
  size_t i = 0;
#if LF_PROTENIX_X86_AVX512
  const bool useAvx512 = pxHasAvx512();
#endif
#if LF_PROTENIX_X86_AVX2
  const bool useAvx2 = pxHasAvx2();
#endif
  while (i < n && col < cols) {
    if (ins == 0) {
#if LF_PROTENIX_X86_AVX512
      if (useAvx512 && i + 64 <= n) {
        pxFeaturizeRawRunAvx512(p, n, cols, lut32, i, col, mRow, dRow);
        if (i >= n || col >= cols) break;
      }
#endif
#if LF_PROTENIX_X86_AVX2
      if (useAvx2 && i + 32 <= n && col < cols) {
        pxFeaturizeRawRunAvx2(p, n, cols, lut32, i, col, mRow, dRow);
        if (i >= n || col >= cols) break;
      }
#endif
#if LF_PROTENIX_ARM_NEON
      if (i + 16 <= n && col < cols) {
        pxFeaturizeRawRunNeon(p, n, cols, lut32, i, col, mRow, dRow);
        if (i >= n || col >= cols) break;
      }
#endif
      (void)lut32;
    }
    const char c = p[i++];
    const int v = c >= 0 ? (int)lut[(unsigned char)c] : -1;
    if (v < 0) { ++ins; continue; }
    mRow[col] = (uint8_t)v;
    dRow[col] = (uint8_t)(ins < 127 ? ins : 127);
    ++col; ins = 0;
  }
}

inline PxCompact pxFeaturizeCompact(const PxMsa& m, const std::string& kind) {
  const auto& lut = kind == "rna" ? pxRnaLut() : kind == "dna" ? pxDnaLut() : pxProtLut();
  const uint8_t* lut32 = kind == "rna" ? kPxRawRna32 : kind == "dna" ? kPxRawDna32 : kPxRawProt32;
  PxCompact f;
  f.rows = (int)m.seqs.size();
  if (f.rows == 0) return f;
  f.cols = pxCountMappedStd(m.seqs[0].data(), m.seqs[0].size());
  const int cols = f.cols;
  f.msa.assign((size_t)f.rows * cols, 0);
  f.del.assign((size_t)f.rows * cols, 0);
  if (cols <= 0) return f;
  auto runRange = [&](size_t lo, size_t hi, size_t) {
    for (size_t r = lo; r < hi; ++r) {
      pxFeaturizeRawRowU8(m.seqs[r], cols, lut, lut32,
                          f.msa.data() + r * (size_t)cols, f.del.data() + r * (size_t)cols);
    }
  };
  if ((size_t)f.rows * (size_t)cols >= (size_t)128 * 1024 && f.rows >= 256)
    parallelFor((size_t)f.rows, 128, runRange);
  else
    runRange(0, (size_t)f.rows, 0);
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

using PxChain = ::lf::PxChain;

// replaces the batch's MSA with Protenix's (`nucleo`: Nucleo's); `chains` one per fold chain (polymer chains in order).
// False, the batch untouched, when `chains` is empty or (non-nucleo) when no protein or RNA chain has an alignment
inline bool applyProtenixMsa(Batch& b, const std::vector<PxChain>& chains, bool nucleo = false,
                             const std::function<int*(size_t)>& allocPacked = {},
                             bool dnaUnknownTo31 = false) {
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
  // Use inner all-core row/tile parallelism across all unique chains (never nesting), so monomers,
  // heterodimers, and multi-chain complexes all saturate every CPU core during featurize and profile.
  std::vector<ChainInfo> info(C);
  struct PairedTile { int c; size_t r0, r1; };
  std::vector<PairedTile> pairedTiles;
  size_t totalPairedCells = 0;
  for (int c : workChains) {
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
      constexpr size_t kTile = 256;
      const size_t nRows = (size_t)ci.ppStoredRows;
      totalPairedCells += nRows * (size_t)std::max(1, ci.ppCols);
      for (size_t r0 = 0; r0 < nRows; r0 += kTile) {
        pairedTiles.push_back(PairedTile{c, r0, std::min(nRows, r0 + kTile)});
      }
    } else if (ci.ppCols > 0) {
      bool isAmb = false, hasD = false;
      detail::pxFusedFeaturizeRow(ch.sequence, ci.ppCols, lut, ci.ppMsa.data(), ci.ppDel.data(), nullptr, isAmb, hasD);
    }
  }
  if (!pairedTiles.empty()) {
    std::vector<std::vector<LargeIns>> tileLi(pairedTiles.size());
    auto runPairedTiles = [&](size_t lo, size_t hi, size_t) {
      std::vector<std::pair<int, int>> rowDels;
      rowDels.reserve(64);
      for (size_t ti = lo; ti < hi; ++ti) {
        const auto& tile = pairedTiles[ti];
        const int c = tile.c;
        ChainInfo& ci = info[c];
        const auto& lut = fusedLutFor(chains[c].kind);
        auto& localLi = tileLi[ti];
        for (size_t r = tile.r0; r < tile.r1; ++r) {
          uint8_t* mDst = ci.ppCols > 0 ? ci.ppMsa.data() + r * (size_t)ci.ppCols : nullptr;
          uint8_t* dDst = ci.ppCols > 0 ? ci.ppDel.data() + r * (size_t)ci.ppCols : nullptr;
          bool isAmb = false, hasD = false;
          detail::pxFusedFeaturizeRow(parsedP[c].view(r), ci.ppCols, lut, mDst, dDst, &rowDels, isAmb, hasD, true);
          ci.ppIsAmbig[r] = isAmb ? 1 : 0;
          ci.ppHasDel[r] = hasD ? 1 : 0;
          ci.ppHash[r] = detail::hashByteSlice(mDst, (size_t)ci.ppCols);
          if (!rowDels.empty()) {
            for (const auto& [col, extra] : rowDels) localLi.push_back(LargeIns{(int)r, col, extra});
          }
        }
      }
    };
    if (pairedTiles.size() >= 2 && totalPairedCells >= (size_t)128 * 1024)
      detail::parallelFor(pairedTiles.size(), 1, runPairedTiles);
    else
      runPairedTiles(0, pairedTiles.size(), 0);
    for (size_t ti = 0; ti < pairedTiles.size(); ++ti) {
      if (!tileLi[ti].empty()) {
        auto& dst = info[pairedTiles[ti].c].ppLargeIns;
        dst.insert(dst.end(), tileLi[ti].begin(), tileLi[ti].end());
      }
    }
  }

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
        if (!detail::pxIsAllGap(pRow, pCols)) gaps = false;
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

  // Overlap multi-chain dedup/featurize when chain count already saturates the pool (e.g. 2-3 chains on 4 cores);
  // otherwise run inner row/tile parallelism across all cores (never nesting).
  const bool outerParallel = workChains.size() >= 2 && totalWorkBytes >= (size_t)(512 * 1024) &&
                             workChains.size() * 2 >= detail::maxParallelThreads();
  auto runWorkChains = [&](auto&& fn) {
    if (!outerParallel) {
      for (int c : workChains) fn(c);
      return;
    }
    detail::parallelFor(workChains.size(), 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t idx = lo; idx < hi; ++idx) fn(workChains[idx]);
    });
  };
  runWorkChains([&](int c) {
    detail::PxDedupSet dedupSet;
    detail::PxRowSet rowSet;
    std::string keyScratch;
    std::vector<uint8_t> mTmp, dTmp, profExtra, gapRow, fallbackRowBuf;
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
    int profExtraRows = 0;
    auto pushProfExtra = [&](const uint8_t* mRow) {
      if (!needProf) return;
      profExtra.insert(profExtra.end(), mRow, mRow + L);
      ++profExtraRows;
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
      detail::pxFusedFeaturizeRow(sv, L, lut, mBuf, dBuf, needProf ? &rowDels : nullptr, isAmbig, hasDel, true);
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
        for (int k = 0; k < L; ++k) dDst[(size_t)k] += dBuf[k];
        for (const auto& [col, extra] : rowDels) dDst[(size_t)col] += (uint64_t)extra;
      }
      bool addedToUpKept = keptNow;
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
          addedToUpKept = true;
        }
      }
      if (needProf && !addedToUpKept) pushProfExtra(mBuf);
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
      std::vector<uint32_t> batchDelIdxs;
      std::vector<LargeIns> batchLargeIns;
      if (needProf) batchDelIdxs.reserve(bCap);
      for (size_t base = rBegin; base < rEnd; base += kBatch) {
        const size_t bn = std::min(kBatch, rEnd - base);
        batchDelIdxs.clear();
        batchLargeIns.clear();
        std::mutex liMu;
        detail::parallelFor(bn, 128, [&](size_t lo, size_t hi, size_t) {
          std::vector<std::pair<int, int>> localDels;
          std::vector<LargeIns> localLi;
          for (size_t j = lo; j < hi; ++j) {
            uint8_t* mDst = bMsa.data() + j * (size_t)L;
            uint8_t* dDst = bDel.data() + j * (size_t)L;
            bool isAmb = false, hasD = false;
            detail::pxFusedFeaturizeRow(raw.view(base + j), L, lut, mDst, dDst,
                                        needProf ? &localDels : nullptr, isAmb, hasD, true);
            bAmbig[j] = isAmb ? 1 : 0;
            bHasDel[j] = hasD ? 1 : 0;
            bHash[j] = detail::hashByteSlice(mDst, (size_t)L);
            if (!localDels.empty()) {
              for (const auto& [col, extra] : localDels) localLi.push_back(LargeIns{(int)j, col, extra});
            }
          }
          if (!localLi.empty()) {
            std::lock_guard<std::mutex> lk(liMu);
            batchLargeIns.insert(batchLargeIns.end(), localLi.begin(), localLi.end());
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
          if (needProf && hasDel) batchDelIdxs.push_back((uint32_t)j);
          bool addedToUpKept = keptNow;
          if (keptNow) {
            ++ci.upKeptRows;
          } else if (readsMsa(c) && ci.upKeptRows < maxUnpKeep && !guaranteedInPaired &&
                     isAmbig && (!checkPaired || !rowSet.contains(mBuf, rh))) {
            ci.upKeptMsa.insert(ci.upKeptMsa.end(), mBuf, mBuf + L);
            ci.upKeptDel.insert(ci.upKeptDel.end(), dBuf, dBuf + L);
            ++ci.upKeptRows;
            addedToUpKept = true;
          }
          if (needProf && !addedToUpKept) pushProfExtra(mBuf);
        }
        if (needProf && !batchDelIdxs.empty()) {
          detail::pxAccumDelSumsRange(bDel.data(), batchDelIdxs.data(), (int)batchDelIdxs.size(), L, 0, L, ci.delSums.data());
          if (!batchLargeIns.empty()) {
            // Only rare ins > 127 overflow entries are stored in batchLargeIns.
            uint64_t* dDst = ci.delSums.data();
            for (const auto& li : batchLargeIns) {
              if (std::binary_search(batchDelIdxs.begin(), batchDelIdxs.end(), (uint32_t)li.row))
                dDst[(size_t)li.col] += (uint64_t)li.extra;
            }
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
      std::vector<uint32_t> reuseDelIdxs, reuseProfIdxs;
      if (needProf) {
        if (parsedU[c].recs.size() > (size_t)maxUnpKeep)
          profExtra.reserve((parsedU[c].recs.size() - (size_t)maxUnpKeep) * (size_t)L);
        if (reuseEnd > 0) {
          reuseDelIdxs.reserve(reuseEnd);
          reuseProfIdxs.reserve(reuseEnd);
        }
      }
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
            reuseDelIdxs.push_back((uint32_t)r);
            uint64_t* dDst = ci.delSums.data();
            while (liIdx < ci.ppLargeIns.size() && ci.ppLargeIns[liIdx].row == (int)r) {
              dDst[(size_t)ci.ppLargeIns[liIdx].col] += (uint64_t)ci.ppLargeIns[liIdx].extra;
              ++liIdx;
            }
          }
          // Accumulate straight from ci.ppMsa without copying into profExtra.
          reuseProfIdxs.push_back((uint32_t)r);
        }
      }
      if (needProf && !reuseProfIdxs.empty()) {
        if (reuseProfIdxs.size() == reuseEnd) {
          if (outerParallel) detail::pxAccumProfileRange(ppBase, nullptr, (int)reuseEnd, L, 0, L, ci.profCounts.data());
          else detail::pxAccumProfileTiledParallel(ppBase, (int)reuseEnd, L, ci.profCounts.data());
        } else {
          detail::pxAccumProfileRange(ppBase, reuseProfIdxs.data(), (int)reuseProfIdxs.size(), L, 0, L, ci.profCounts.data());
        }
      }
      if (needProf && !reuseDelIdxs.empty()) {
        detail::pxAccumDelSumsRange(ci.ppDel.data(), reuseDelIdxs.data(), (int)reuseDelIdxs.size(), L, 0, L, ci.delSums.data());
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
    if (needProf) {
      if (ci.upKeptRows > 0) {
        if (outerParallel) detail::pxAccumProfileRange(ci.upKeptMsa.data(), nullptr, ci.upKeptRows, L, 0, L, ci.profCounts.data());
        else detail::pxAccumProfileTiledParallel(ci.upKeptMsa.data(), ci.upKeptRows, L, ci.profCounts.data());
      }
      if (profExtraRows > 0) {
        if (outerParallel) detail::pxAccumProfileRange(profExtra.data(), nullptr, profExtraRows, L, 0, L, ci.profCounts.data());
        else detail::pxAccumProfileTiledParallel(profExtra.data(), profExtraRows, L, ci.profCounts.data());
      }
    }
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
#if LF_PROTENIX_X86_AVX512
  const bool useAvx512Pack = pkDst != nullptr && detail::pxHasAvx512();
#endif
#if LF_PROTENIX_X86_AVX2
  const bool useAvx2Pack = pkDst != nullptr && detail::pxHasAvx2();
#endif
  auto packPxRun = [&](int* dst, const uint8_t* tSrc, const uint8_t* dSrc, size_t n) {
#if LF_PROTENIX_X86_AVX512
    if (useAvx512Pack && n >= 16) { detail::packPxRunAvx512(dst, tSrc, dSrc, n); return; }
#endif
#if LF_PROTENIX_X86_AVX2
    if (useAvx2Pack && n >= 8) { detail::packPxRunAvx2(dst, tSrc, dSrc, n); return; }
#endif
#if LF_PROTENIX_ARM_NEON
    if (n >= 16) { detail::packPxRunNeon(dst, tSrc, dSrc, n); return; }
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

  b.sequences = R;
  if (!usePrepack) { b.msa = std::move(msa); b.deletionMatrix = std::move(del); }
  b.pairedRows = maxP;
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
  const int T = b.tokens, R = b.sequences;
  if (T <= 0 || R <= 0 || b.msa.empty()) return;
  struct DnaSpan { int beg, len; };
  std::vector<DnaSpan> spans;
  for (int t = 0; t < T;) {
    if (b.isDna[t] && b.residueOfToken[t] >= 0) {   // (a DNA column: not a free DN ligand, OpenDDE 1.1.0)
      const int beg = t;
      while (t < T && b.isDna[t] && b.residueOfToken[t] >= 0) ++t;
      spans.push_back({beg, t - beg});
    } else {
      ++t;
    }
  }
  if (spans.empty()) return;
  auto patchRows = [&](size_t lo, size_t hi, size_t) {
    for (size_t ur = lo; ur < hi; ++ur) {
      int8_t* row = b.msa.data() + ur * (size_t)T;
      for (const auto& sp : spans) {
        int8_t* p = row + sp.beg;
        int k = 0;
#if LF_PROTENIX_ARM_NEON
        if (sp.len >= 16) {
          const int8x16_t v30 = vdupq_n_s8(30);
          const int8x16_t v31 = vdupq_n_s8(31);
          for (; k + 16 <= sp.len; k += 16) {
            const int8x16_t v = vld1q_s8(p + k);
            vst1q_s8(p + k, vbslq_s8(vceqq_s8(v, v30), v31, v));
          }
        }
#endif
        for (; k < sp.len; ++k) if (p[k] == 30) p[k] = 31;
      }
    }
  };
  if ((size_t)R * (size_t)T >= (size_t)256 * 1024 && R >= 128) detail::parallelFor((size_t)R, 128, patchRows);
  else patchRows(0, (size_t)R, 0);
}


}  // namespace next_px
}  // namespace lf
namespace ref_px {
using lf::next_px::applyProtenixMsa;
using lf::next_px::pxPairedFits;
using lf::next_px::pxSpeciesId;
}  // namespace ref_px

namespace {

#define PX_CHECK(cond) do { \
  if (!(cond)) { \
    std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    std::abort(); \
  } \
} while (0)

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

template <class T>
bool vecBitEqual(const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) return false;
  if (a.empty()) return true;
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

void assertBatchBitExact(const char* tag, bool okRef, const lf::Batch& bRef, const std::vector<int>& pkRef,
                         bool okOpt, const lf::Batch& bOpt, const std::vector<int>& pkOpt) {
  if (okRef != okOpt ||
      bRef.sequences != bOpt.sequences ||
      bRef.pairedRows != bOpt.pairedRows ||
      !vecBitEqual(bRef.msa, bOpt.msa) ||
      !vecBitEqual(bRef.deletionMatrix, bOpt.deletionMatrix) ||
      !vecBitEqual(bRef.msaMask, bOpt.msaMask) ||
      !vecBitEqual(bRef.profile, bOpt.profile) ||
      !vecBitEqual(bRef.deletionMean, bOpt.deletionMean) ||
      !vecBitEqual(pkRef, pkOpt)) {
    std::fprintf(stderr, "MISMATCH in %s: ok=(%d vs %d) seq=(%d vs %d) paired=(%d vs %d) "
                 "msa=%d del=%d mask=%d prof=%d dmean=%d packed=%d\n",
                 tag, (int)okRef, (int)okOpt, bRef.sequences, bOpt.sequences,
                 bRef.pairedRows, bOpt.pairedRows,
                 (int)vecBitEqual(bRef.msa, bOpt.msa),
                 (int)vecBitEqual(bRef.deletionMatrix, bOpt.deletionMatrix),
                 (int)vecBitEqual(bRef.msaMask, bOpt.msaMask),
                 (int)vecBitEqual(bRef.profile, bOpt.profile),
                 (int)vecBitEqual(bRef.deletionMean, bOpt.deletionMean),
                 (int)vecBitEqual(pkRef, pkOpt));
    std::abort();
  }
}

std::string makeSeq(int L, uint32_t seed, const char* alpha = "ACDEFGHIKLMNPQRSTVWY") {
  const size_t n = std::strlen(alpha);
  std::mt19937 rng(seed);
  std::string s((size_t)L, alpha[0]);
  for (int i = 0; i < L; ++i) s[(size_t)i] = alpha[rng() % n];
  return s;
}

lf::Batch makeBatch(const std::vector<lf::PxChain>& chains, bool sparse = false) {
  lf::Batch b;
  for (int c = 0; c < (int)chains.size(); ++c) {
    const auto& ch = chains[(size_t)c];
    if (ch.kind == "ligand") {
      for (int k = 0; k < 3; ++k) {
        b.asymId.push_back(c + 1);
        b.residueIndex.push_back(k + 1);
        b.residueOfToken.push_back(-1);
        b.isDna.push_back(0);
        b.seqMask.push_back(1.0f);
        b.msa.push_back(20);
      }
      continue;
    }
    const int L = (int)ch.sequence.size();
    for (int k = 0; k < L; ++k) {
      b.asymId.push_back(c + 1);
      b.residueIndex.push_back(k + 1);
      b.residueOfToken.push_back((sparse && k % 11 == 3) ? -1 : k);
      b.isDna.push_back(ch.kind == "dna" ? 1 : 0);
      b.seqMask.push_back((sparse && k % 13 == 5) ? 0.0f : 1.0f);
      int code = lf::pxToAf3(lf::pxCode(ch.sequence[(size_t)k], ch.kind));
      b.msa.push_back((int8_t)(code >= 0 ? code : 20));
    }
  }
  b.tokens = (int)b.asymId.size();
  b.sequences = 1;
  b.deletionMatrix.assign((size_t)b.tokens, 0);
  b.msaMask.assign((size_t)b.tokens, 1);
  b.profile.assign((size_t)b.tokens * lf::RESTYPES, 0.0f);
  b.deletionMean.assign((size_t)b.tokens, 0.0f);
  return b;
}

void checkCase(const char* tag, const std::vector<lf::PxChain>& chains, bool nucleo, bool sparse = false) {
  const lf::Batch base = makeBatch(chains, sparse);
  for (int mode = 0; mode < 3; ++mode) {
    const bool packed = (mode >= 1);
    const bool dna31 = (mode == 2);
    lf::Batch bRef = base, bOpt = base;
    std::vector<int> pkRef, pkOpt;
    std::function<int*(size_t)> allocRef, allocOpt;
    if (packed) {
      allocRef = [&](size_t n) -> int* { pkRef.resize(n); return pkRef.data(); };
      allocOpt = [&](size_t n) -> int* { pkOpt.resize(n); return pkOpt.data(); };
    }
    const bool okRef = ref_px::applyProtenixMsa(bRef, chains, nucleo, allocRef, dna31);
    const bool okOpt = lf::applyProtenixMsa(bOpt, chains, nucleo, allocOpt, dna31);
    assertBatchBitExact(tag, okRef, bRef, pkRef, okOpt, bOpt, pkOpt);
  }
}

std::string makeHeader(int style, const std::string& sp, int idx) {
  char buf[128];
  if (style == 0) {
    std::snprintf(buf, sizeof(buf), "sp|P%05d|PROT%d_%s OS=Test", 10000 + (idx % 89999), idx % 999, sp.c_str());
  } else if (style == 1) {
    std::snprintf(buf, sizeof(buf), "tr|A0A%07d_%d|G%d_%s desc", 1000000 + (idx % 8999999), 1 + (idx % 9), idx % 99, sp.c_str());
  } else if (style == 2) {
    std::snprintf(buf, sizeof(buf), "UniRef100_Q%06d_%s/1-200 extra", idx % 999999, sp.c_str());
  } else {
    std::snprintf(buf, sizeof(buf), "hit_%d_nospecies", idx);
  }
  return std::string(buf);
}

std::string mutateRow(const std::string& q, std::mt19937& rng, bool allowNoise, bool allowAllGap) {
  static const char AA[] = "ACDEFGHIKLMNPQRSTVWY-";
  const int L = (int)q.size();
  if (allowAllGap && (rng() % 37 == 0)) return std::string((size_t)L, '-');
  std::string s;
  s.reserve((size_t)L + 16);
  for (int i = 0; i < L; ++i) {
    if (allowNoise && (rng() & 31) == 0) s += "ac";
    if (allowNoise && (rng() & 127) == 0) {
      static const char AMB[] = "BZUJO";
      s += AMB[rng() % 5];
    } else if ((rng() & 3) == 0) {
      s += AA[rng() % 21];
    } else {
      s += q[(size_t)i];
    }
  }
  if (allowNoise && (rng() & 15) == 0) s += "xyz";
  return s;
}

std::string makeSpeciesPairedA3m(const std::string& q, int depth, const std::vector<std::string>& spPool,
                                 uint32_t seed, bool wrap, bool crlf, bool noise, bool headerSpeciesOnRow0 = false) {
  std::mt19937 rng(seed);
  const char* nl = crlf ? "\r\n" : "\n";
  std::string out;
  out.reserve((size_t)depth * (q.size() + 48));
  if (noise) out += std::string("  # leading comment") + nl + " \t " + nl;
  if (headerSpeciesOnRow0) {
    out += ">  sp|P12345|Q_HUMAN \t" + std::string(nl);
  } else {
    out += ">query" + std::string(nl);
  }
  if (wrap && q.size() > 6) {
    const size_t mid = q.size() / 2;
    out += "  " + q.substr(0, mid) + nl + q.substr(mid) + " \t" + nl;
  } else {
    out += q + nl;
  }
  std::vector<std::string> prevRows;
  prevRows.reserve(64);
  for (int r = 1; r < depth; ++r) {
    const int style = (int)(rng() % 10 < 8 ? (rng() % 3) : 3);
    const std::string& sp = spPool[rng() % spPool.size()];
    std::string hdr = makeHeader(style, sp, r);
    if (noise && (r % 5 == 0)) hdr = " \t " + hdr + " \t ";
    out += ">" + hdr + nl;
    std::string row;
    if (!prevRows.empty() && (rng() % 9 == 0)) {
      row = prevRows[rng() % prevRows.size()];
      if (noise && !row.empty()) row.insert(row.begin(), 'a');  // duplicate modulo lowercase!
    } else {
      row = mutateRow(q, rng, noise, noise);
      if (prevRows.size() < 64) prevRows.push_back(row);
    }
    if (wrap && row.size() > 8 && (r % 3 == 0)) {
      const size_t mid = row.size() / 2;
      out += row.substr(0, mid) + nl + " " + row.substr(mid) + nl;
    } else {
      out += row + nl;
    }
  }
  return out;
}

void testHelpers() {
  // 1. pxSpeciesId / pxSpeciesIdView exhaustive edge cases
  const std::vector<std::string> descs = {
      "",
      "   \t\r\n\f\v  ",
      "query",
      "sp|P12345|A_HUMAN",
      "  \t\n sp|P12345|A_HUMAN \r\v\f ",
      "tr|A0A024RBG1_1|NUD4B_HUMAN desc here",
      "tr|A0A024RBG1_123|ABCDEFGHIJ_9BACT/1-20",
      "sp|P1234|A_HUMAN",            // 5-char acc -> invalid
      "sp|P1234567890|A_HUMAN",      // 11-char acc -> invalid
      "sp|P12345_|A_HUMAN",          // empty isoform digits -> invalid
      "sp|P12345_1A|A_HUMAN",        // non-digit isoform -> invalid
      "sp|P12345|_HUMAN",            // 0-char name -> invalid
      "sp|P12345|ABCDEFGHIJK_HUMAN", // 11-char name -> invalid
      "sp|P12345|A_HUMANS",          // 6-char species -> truncated to 5 ("HUMAN")
      "sp|P12345|A_",                // 0-char species -> invalid
      "sp|P12345|a_HUMAN",           // lowercase -> invalid
      "UniRef100_A0A123456_ECOLI/1-50",
      "UniRef100_A0A123456_MOUSE_extra",
      "UniRef100__ECOLI",            // empty u0 -> invalid
      "UniRef100_A0A123456_",        // empty s0 -> invalid
      "UniRef100_A0A123456_/1-20",   // empty s0 before '/' -> invalid
      "UniRef100_A0A123456",         // no second '_' -> invalid
      "  UniRef100_Q999_9606  \n",
      std::string("sp|P12345|A_HUMAN") + '\0' + "tail",
      std::string("\0sp|P12345|A_HUMAN", 18),
  };
  for (const auto& d : descs) {
    const std::string ref = ref_px::pxSpeciesId(d);
    const std::string opt = lf::pxSpeciesId(d);
    const std::string_view sv = lf::pxSpeciesIdView(d);
    PX_CHECK(ref == opt);
    PX_CHECK(ref == sv);
  }

  // 2. pxPairedFits / pxPairedFitsRaw exhaustive edge cases
  const std::string q = "MKKVLLVAGSTGIGKAAAKL";
  const std::vector<std::pair<std::string, std::string>> fitCases = {
      {q, ""},
      {q, "  # comment\r\n\t\r\n"},
      {q, ">q\n" + q + "\n>h1\nAKKVLLVAGSTGIGKAAAKL\n"},
      {q, ">q\r\nMKKV.LLVaaAGSTGIGKAAAKL\r\n>h1\r\nAKKV..LLVAzzGSTGIGKAAAKL\r\n"},
      {q, ">q\nMKKVLLVA\nGSTGIGKAAAKL\n>h1\nAKKVLLVA\nGSTGIGKAAAKL\n"},
      {"ACDEFXXA", ">q\nAUBZFJOA\n>h1\nWUBZFJOA\n"},
      {"AUBZFJOA", ">q\nACDEFXXA\n>h1\nWCDEFXXA\n"},
      {q, ">q\n" + q + "\n>bad_short\nMKKVLLVAGSTGIGKAAAK\n"},
      {q, ">q\n" + q + "\n>bad_long\nMKKVLLVAGSTGIGKAAAKLA\n"},
      {q, ">q\nMKKV-LVAGSTGIGKAAAKL\n>h1\nAKKVLLVAGSTGIGKAAAKL\n"},
      {"", ">q\n\n>h1\naa..\n"},
      {"", ">q\nA\n"},
      {"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
       ">q\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n"
       ">h1\nACDEFGHIKLMNPQRSTVWY--DEFGHIKLMNPQRSTVWY\n"
       ">h2\naaACDEFGHIKLMNPQRSTVWYzzACDEFGHIKLMNPQRSTVWY..\n"},
  };
  for (const auto& [query, a3m] : fitCases) {
    const bool r = ref_px::pxPairedFits(query, a3m);
    const bool o = lf::pxPairedFits(query, a3m);
    const bool oRaw = lf::pxPairedFitsRaw(query, lf::detail::pxParseRaw(a3m));
    PX_CHECK(r == o && r == oRaw);
  }
  std::printf("testHelpers: PASS\n");
}

void testTargetedParity() {
  // 1. Exact ties in rank[i] & non-lexicographical file order of species (validates speciesOrder + stable_sort!)
  {
    const std::string qA = "MKKVLLVAGSTG", qB = "ACDEFGHIKLMN";
    // Chain A encounters species in reverse lex order: ZEBRA (row 1), MOUSE (row 2), HUMAN (row 3), ALPHA (row 4)
    // Chain B encounters: ALPHA (row 1), HUMAN (row 2), MOUSE (row 3), ZEBRA (row 4)
    // Notice: ZEBRA={1,4} vs ALPHA={4,1} have IDENTICAL rank log(1)+log(4) == log(4)+log(1)!
    //         MOUSE={2,3} vs HUMAN={3,2} have IDENTICAL rank log(2)+log(3) == log(3)+log(2)!
    const std::string pA =
        ">q\n" + qA + "\n"
        ">sp|P00001|A_ZEBRA\nAKKVLLVAGSTG\n"
        ">sp|P00002|A_MOUSE\nCKKVLLVAGSTG\n"
        ">sp|P00003|A_HUMAN\nDKKVLLVAGSTG\n"
        ">sp|P00004|A_ALPHA\nEKKVLLVAGSTG\n"
        ">UniRef100_X1_LONGTAXON124/1-12\nFKKVLLVAGSTG\n"
        ">UniRef100_X2_LONGTAXON123/1-12\nGKKVLLVAGSTG\n";
    const std::string pB =
        ">q\n" + qB + "\n"
        ">sp|Q00004|B_ALPHA\nWCDEFGHIKLMN\n"
        ">sp|Q00003|B_HUMAN\nYCDEFGHIKLMN\n"
        ">sp|Q00002|B_MOUSE\nFCDEFGHIKLMN\n"
        ">sp|Q00001|B_ZEBRA\nHCDEFGHIKLMN\n"
        ">UniRef100_Y1_LONGTAXON123/1-12\nKCDEFGHIKLMN\n"
        ">UniRef100_Y2_LONGTAXON124/1-12\nLCDEFGHIKLMN\n";
    const std::string uA = ">q\n" + qA + "\n>u1\nAKKVLLVAGSTG\n>u2\nWKKVLLVAGSTG\n";
    const std::string uB = ">q\n" + qB + "\n>u1\nWCDEFGHIKLMN\n>u2\nGCDEFGHIKLMN\n";
    checkCase("rank_ties_speciesOrder", {{qA, "protein", pA, uA}, {qB, "protein", pB, uB}}, true);
  }

  // 2. Identical chains inside heteromer (A2B2 + A2BC): species only in A pair across A0 & A1!
  {
    const std::string qA = makeSeq(24, 101), qB = makeSeq(20, 102), qC = makeSeq(18, 103);
    std::vector<std::string> spA = {"HUMAN", "MOUSE", "AONLY1", "AONLY2", "ECOLI"};
    std::vector<std::string> spB = {"HUMAN", "ECOLI", "BONLY1", "YEAST"};
    std::vector<std::string> spC = {"HUMAN", "YEAST", "CONLY1"};
    std::string pA = makeSpeciesPairedA3m(qA, 80, spA, 11, true, true, true, true);
    std::string pB = makeSpeciesPairedA3m(qB, 60, spB, 12, false, false, true, false);
    std::string pC = makeSpeciesPairedA3m(qC, 50, spC, 13, true, false, false, false);
    std::string uA = makeSpeciesPairedA3m(qA, 40, spA, 21, true, false, true, false);
    std::string uB = makeSpeciesPairedA3m(qB, 35, spB, 22, false, true, true, false);
    checkCase("identical_chains_A2B2", {
        {qA, "protein", pA, uA},
        {qA, "protein", pA, uA},
        {qB, "protein", pB, uB},
        {qB, "protein", pB, uB},
    }, true);
    checkCase("identical_chains_A2BC", {
        {qA, "protein", pA, uA},
        {qA, "protein", pA, uA},
        {qB, "protein", pB, uB},
        {qC, "protein", pC, ""},
    }, true, true);
  }

  // 3. take > 600 (maxPerSpecies cap)
  {
    const std::string qA = makeSeq(16, 201), qB = makeSeq(16, 202);
    std::string pA = ">q\n" + qA + "\n", pB = ">q\n" + qB + "\n";
    for (int i = 0; i < 650; ++i) {
      std::string sA = qA, sB = qB;
      sA[(size_t)(i % 16)] = "ACDEFGHIKLMNPQRSTVWY"[i % 20];
      sA[(size_t)((i / 16) % 16)] = "VWYTSPFMKLIHGEQCDNRA"[(i / 20) % 20];
      sB[(size_t)(i % 16)] = "ACDEFGHIKLMNPQRSTVWY"[(i * 3) % 20];
      sB[(size_t)((i / 16) % 16)] = "VWYTSPFMKLIHGEQCDNRA"[(i / 17) % 20];
      pA += ">sp|P" + std::to_string(10000 + i) + "|A_HUMAN\n" + sA + "\n";
      pB += ">sp|Q" + std::to_string(10000 + i) + "|B_HUMAN\n" + sB + "\n";
    }
    checkCase("maxPerSpecies_600", {{qA, "protein", pA, ""}, {qB, "protein", pB, ""}}, true);
  }

  // 4. totalRows > MAXP (8192) across multiple count buckets (count=3 and count=2)
  {
    const std::string qA = "ACDEFGHIKLMN", qB = "MNPQRSTVWYAC", qC = "GHIKLMNPQRST";
    std::string pA = ">q\n" + qA + "\n", pB = ">q\n" + qB + "\n", pC = ">q\n" + qC + "\n";
    auto makeUniqSeq = [](const std::string& base, int idx) {
      static const char AA[] = "ACDEFGHIKLMNPQRSTVWY";
      std::string s = base;
      int v = idx;
      for (int pos = 0; pos < 4; ++pos) { s[(size_t)pos] = AA[v % 20]; v /= 20; }
      return s;
    };
    // 10 species in all 3 chains x 500 hits = 5000 rows in count=3 bucket
    int seqIdx = 1;
    for (int s = 0; s < 10; ++s) {
      std::string sp = "SP3" + std::to_string(s);
      for (int k = 0; k < 500; ++k, ++seqIdx) {
        pA += ">UniRef100_A" + std::to_string(seqIdx) + "_" + sp + "\n" + makeUniqSeq(qA, seqIdx) + "\n";
        pB += ">UniRef100_B" + std::to_string(seqIdx) + "_" + sp + "\n" + makeUniqSeq(qB, seqIdx) + "\n";
        pC += ">UniRef100_C" + std::to_string(seqIdx) + "_" + sp + "\n" + makeUniqSeq(qC, seqIdx) + "\n";
      }
    }
    // 10 species in only A & B x 500 hits = 5000 rows in count=2 bucket -> total 10001 > MAXP(8192)
    for (int s = 0; s < 10; ++s) {
      std::string sp = "SP2" + std::to_string(s);
      for (int k = 0; k < 500; ++k, ++seqIdx) {
        pA += ">UniRef100_A" + std::to_string(seqIdx) + "_" + sp + "\n" + makeUniqSeq(qA, seqIdx) + "\n";
        pB += ">UniRef100_B" + std::to_string(seqIdx) + "_" + sp + "\n" + makeUniqSeq(qB, seqIdx) + "\n";
      }
    }
    checkCase("overflow_MAXP_multi_bucket", {
        {qA, "protein", pA, ""},
        {qB, "protein", pB, ""},
        {qC, "protein", pC, ""},
    }, true);
  }

  // 5. Misfit paired MSAs, all-gap paired rows, disjoint species, mixed RNA/DNA/ligand/short-protein, non-Nucleo
  {
    const std::string qA = makeSeq(20, 301), qB = makeSeq(22, 302), qC = makeSeq(18, 303);
    const std::string qR = makeSeq(16, 304, "AGCUN"), qD = makeSeq(12, 305, "ACGTN");
    std::vector<std::string> sp1 = {"HUMAN", "MOUSE", "RAT"};
    std::vector<std::string> sp2 = {"YEAST", "ECOLI"};
    const std::string pA = ">q\n" + qA + "\n>sp|P00001|A_HUMAN\n" + std::string(20, '-') + "\n>sp|P00002|A_MOUSE\n" +
                           makeSeq(20, 311) + "\n";
    const std::string pB = ">q\n" + qB + "\n>sp|Q00001|B_HUMAN\n" + std::string(22, '-') + "\n>sp|Q00002|B_MOUSE\n" +
                           makeSeq(22, 312) + "\n";
    const std::string badP = ">q\nWRONGSEQUENCEHERE1\n>sp|R00001|C_HUMAN\nWRONGSEQUENCEHERE2\n";
    const std::string uA = ">q\n" + qA + "\n>dup_gap\n" + std::string(20, '-') + "\n>dup_mouse\n" +
                           makeSeq(20, 311) + "\n>ambig\nBZUJO" + qA.substr(5) + "\n";
    const std::string uR = ">q\n" + qR + "\n>r1\n" + makeSeq(16, 314, "AGCU-") + "\n";
    checkCase("mixed_allgap_misfit_dna31", {
        {qA, "protein", pA, uA},
        {qB, "protein", pB, ""},
        {qC, "protein", badP, ""},
        {qR, "rna", "", uR},
        {qD, "dna", "", ""},
        {"", "ligand", "", ""},
        {"ACDE", "protein", ">q\nACDE\n>sp|S00001|S_HUMAN\nACDW\n", ">q\nACDE\n>u\nACDF\n"},
    }, true, false);
    checkCase("mixed_sparse_dna31", {
        {qA, "protein", pA, uA},
        {qB, "protein", pB, ""},
        {qR, "rna", "", uR},
        {qD, "dna", "", ""},
    }, true, true);
    // Disjoint species across chains -> only Query kept
    checkCase("disjoint_species", {
        {qA, "protein", makeSpeciesPairedA3m(qA, 30, sp1, 41, false, false, false), uA},
        {qB, "protein", makeSpeciesPairedA3m(qB, 30, sp2, 42, false, false, false), ""},
    }, true);
    // Homomer Nucleo (nucleoMergeSingle)
    checkCase("homomer_nucleoMergeSingle", {
        {qA, "protein", pA, uA},
        {qA, "protein", pA, uA},
    }, true);
    // Non-Nucleo (nucleo=false) regression
    checkCase("non_nucleo_regression", {
        {qA, "protein", pA, uA},
        {qB, "protein", pB, ""},
        {qR, "rna", "", uR},
        {qD, "dna", "", ""},
    }, false);
  }

  // 6. Randomized multi-chain stress cases
  std::mt19937 rng(20261229);
  std::vector<std::string> bigSpPool;
  for (int i = 0; i < 40; ++i) bigSpPool.push_back("SP" + std::to_string(i));
  for (int trial = 0; trial < 20; ++trial) {
    const int nChains = 2 + (int)(rng() % 4);
    std::vector<lf::PxChain> ch;
    for (int c = 0; c < nChains; ++c) {
      if (c > 0 && (rng() % 5 == 0)) {
        ch.push_back(ch[0]);  // identical chain copy
        continue;
      }
      const int kindPick = (c < 2) ? 0 : (int)(rng() % 4);
      if (kindPick == 0) {
        const int L = (rng() % 10 == 0) ? 4 : (12 + (int)(rng() % 40));
        const std::string q = makeSeq(L, rng());
        const bool misfit = (rng() % 7 == 0);
        const std::string p = misfit
            ? (">q\n" + makeSeq(L, rng()) + "\n>sp|P12345|X_SP0\n" + makeSeq(L, rng()) + "\n")
            : makeSpeciesPairedA3m(q, 5 + (int)(rng() % 90), bigSpPool, rng(),
                                   (rng() & 1) != 0, (rng() & 2) != 0, (rng() & 4) != 0, (rng() & 8) != 0);
        const std::string u = (rng() % 3 == 0) ? "" :
            makeSpeciesPairedA3m(q, 3 + (int)(rng() % 60), bigSpPool, rng(),
                                 (rng() & 1) != 0, (rng() & 2) != 0, (rng() & 4) != 0, false);
        ch.push_back({q, "protein", p, u});
      } else if (kindPick == 1) {
        const std::string q = makeSeq(15 + (int)(rng() % 20), rng(), "AGCUN");
        std::string u = ">q\n" + q + "\n>r1\n" + makeSeq((int)q.size(), rng(), "AGCU-") + "\n";
        ch.push_back({q, "rna", "", u});
      } else if (kindPick == 2) {
        ch.push_back({makeSeq(10 + (int)(rng() % 10), rng(), "ACGTN"), "dna", "", ""});
      } else {
        ch.push_back({"", "ligand", "", ""});
      }
    }
    char tag[64];
    std::snprintf(tag, sizeof(tag), "random_trial_%d", trial);
    checkCase(tag, ch, true, (trial & 1) != 0);
  }
  std::printf("testTargetedParity: PASS (all cases 0-ULP bit-exact)\n");
}

void runAbbaBench() {
  struct BenchSpec {
    const char* name;
    int nChains;
    int seqLen;
    int pDepth;
    int uDepth;
    int nSpecies;
    bool packed;
  };
  const BenchSpec specs[] = {
      {"4ch x 400aa x 4k paired + 2k unp (unpacked)",   4, 400,  4000, 2000,   2500, false},
      {"4ch x 500aa x 8k paired + 4k unp (unpacked)",   4, 500,  8000, 4000,   4000, false},
      {"4ch x 450aa x 16k paired + 2k unp (unpacked)",  4, 450, 16000, 2000,   6000, false},
      {"4ch x 450aa x 16k paired + 0 unp (sparse sp)",  4, 450, 16000,    0,  35000, false},
      {"4ch x 450aa x 16k paired + 0 unp (real 15%ov)", 4, 450, 16000,    0, 120000, false},
      {"4ch x 450aa x 16k paired + 0 unp (packed)",     4, 450, 16000,    0, 120000, true},
      {"4ch x 450aa x 12k paired + 2k unp (packed)",    4, 450, 12000, 2000,   5000, true},
  };
  std::printf("\n=== 10-Cycle Paired ABBA Benchmark (Nucleo nucleoSpeciesPairing) ===\n");
  std::printf("%-46s | %9s | %9s | %8s | %7s\n", "Workload", " Next med", "Opt med", "Speedup", "Wins");
  std::printf("-----------------------------------------------+-----------+-----------+----------+--------\n");

  for (const auto& sp : specs) {
    std::vector<std::string> spPool;
    spPool.reserve((size_t)sp.nSpecies);
    for (int i = 0; i < sp.nSpecies; ++i) {
      char buf[16];
      std::snprintf(buf, sizeof(buf), "%05X", i);
      spPool.emplace_back(buf);
    }
    std::vector<lf::PxChain> chains;
    chains.reserve((size_t)sp.nChains);
    for (int c = 0; c < sp.nChains; ++c) {
      const std::string q = makeSeq(sp.seqLen, 1000u + (uint32_t)c);
      const std::string p = makeSpeciesPairedA3m(q, sp.pDepth, spPool, 2000u + (uint32_t)c, false, false, false);
      const std::string u = sp.uDepth > 0
          ? makeSpeciesPairedA3m(q, sp.uDepth, spPool, 3000u + (uint32_t)c, false, false, false)
          : std::string();
      chains.push_back({q, "protein", p, u});
    }
    const lf::Batch base = makeBatch(chains, false);

    auto runStock = [&](lf::Batch& outB, std::vector<int>& outPk) -> double {
      outB = base;
      outPk.clear();
      std::function<int*(size_t)> alloc;
      if (sp.packed) alloc = [&](size_t n) -> int* { outPk.resize(n); return outPk.data(); };
      auto t0 = Clock::now();
      const bool ok = ref_px::applyProtenixMsa(outB, chains, true, alloc, false);
      const double dt = msSince(t0);
      PX_CHECK(ok);
      return dt;
    };
    auto runOpt = [&](lf::Batch& outB, std::vector<int>& outPk) -> double {
      outB = base;
      outPk.clear();
      std::function<int*(size_t)> alloc;
      if (sp.packed) alloc = [&](size_t n) -> int* { outPk.resize(n); return outPk.data(); };
      auto t0 = Clock::now();
      const bool ok = lf::applyProtenixMsa(outB, chains, true, alloc, false);
      const double dt = msSince(t0);
      PX_CHECK(ok);
      return dt;
    };

    // Warmup + verify 0-ULP bit-exact parity on benchmark input!
    lf::Batch bRef, bOpt;
    std::vector<int> pkRef, pkOpt;
    (void)runStock(bRef, pkRef);
    (void)runOpt(bOpt, pkOpt);
    assertBatchBitExact(sp.name, true, bRef, pkRef, true, bOpt, pkOpt);

    constexpr int kCycles = 10;
    std::vector<double> stockMs, optMs;
    stockMs.reserve(kCycles * 2);
    optMs.reserve(kCycles * 2);
    int wins = 0;
    for (int cyc = 0; cyc < kCycles; ++cyc) {
      const double a1 = runStock(bRef, pkRef);
      const double b1 = runOpt(bOpt, pkOpt);
      const double b2 = runOpt(bOpt, pkOpt);
      const double a2 = runStock(bRef, pkRef);
      stockMs.push_back(a1);
      stockMs.push_back(a2);
      optMs.push_back(b1);
      optMs.push_back(b2);
      if (b1 + b2 < a1 + a2) ++wins;
    }
    std::sort(stockMs.begin(), stockMs.end());
    std::sort(optMs.begin(), optMs.end());
    const double sMed = 0.5 * (stockMs[kCycles - 1] + stockMs[kCycles]);
    const double oMed = 0.5 * (optMs[kCycles - 1] + optMs[kCycles]);
    std::printf("%-46s | %6.2f ms | %6.2f ms | %6.2fx | %2d/%d\n",
                sp.name, sMed, oMed, sMed / oMed, wins, kCycles);
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  }
  testHelpers();
  testTargetedParity();
  if (bench) runAbbaBench();
  std::printf("nucleo_species_pool_perf_parity_test: ALL PASS\n");
  return 0;
}
