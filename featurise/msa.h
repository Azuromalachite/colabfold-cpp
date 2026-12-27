// Alignments, as the page reads them: shared/input/a3m.js parseA3m, shared/input/chains.js's row-aligned merges,
// shared/af3/featurise/msa-features.js af3MsaFromA3m (the seeded row choice and the profile's rows) and the
// seeded generator it draws from (shared/af3/random.js uniformFrom).
#pragma once
#include <set>
#include <map>
#include <array>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef LF_MSA_SSE2
#if !defined(__CUDACC__) && (defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))))
#define LF_MSA_SSE2 1
#else
#define LF_MSA_SSE2 0
#endif
#endif
#if defined(__CUDACC__)
#undef LF_MSA_X86_AVX2
#define LF_MSA_X86_AVX2 0
#elif !defined(LF_MSA_X86_AVX2)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_MSA_X86_AVX2 1
#else
#define LF_MSA_X86_AVX2 0
#endif
#endif
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#elif LF_MSA_SSE2 && !defined(__CUDACC__)
#include <emmintrin.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#endif
#include "ccd.h"
#include "tables.h"

namespace lf {

namespace detail {
#if LF_MSA_X86_AVX2
inline bool msaHasAvx2() noexcept {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
}
#endif

inline int ctz32(uint32_t mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(mask);
#else
  int n = 0;
  while ((mask & 1u) == 0u) { mask >>= 1; ++n; }
  return n;
#endif
}

inline int clz32(uint32_t mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_clz(mask);
#else
  int n = 0;
  while ((mask & 0x80000000u) == 0u) { mask <<= 1; ++n; }
  return n;
#endif
}

inline int popcnt32(uint32_t mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcount(mask);
#else
  mask = mask - ((mask >> 1) & 0x55555555u);
  mask = (mask & 0x33333333u) + ((mask >> 2) & 0x33333333u);
  return (int)((((mask + (mask >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
#endif
}

inline constexpr std::array<uint64_t, 256> makeCompact8Lut() noexcept {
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

inline constexpr std::array<uint8_t, 256> makePopcnt8Lut() noexcept {
  std::array<uint8_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    uint8_t c = 0;
    for (int b = 0; b < 8; ++b) c += (uint8_t)((m >> b) & 1);
    t[(size_t)m] = c;
  }
  return t;
}

inline constexpr auto COMPACT8_LUT = makeCompact8Lut();
inline constexpr auto POPCNT8_LUT = makePopcnt8Lut();

inline constexpr std::array<uint8_t, 256> makeRawScanLut(bool anyLetter) noexcept {
  std::array<uint8_t, 256> t{};
  for (int i = 0; i < 256; ++i) t[(size_t)i] = 0x80u;  // invalid
  for (int c = 'A'; c <= 'Z'; ++c) t[(size_t)c] = 0x01u;
  t[(unsigned char)'-'] = 0x05u;  // aligned (0x01) + dash (0x04)
  if (!anyLetter) {
    t[(unsigned char)'B'] = 0x03u;  // aligned (0x01) + ambig (0x02)
    t[(unsigned char)'J'] = 0x03u;
    t[(unsigned char)'O'] = 0x03u;
    t[(unsigned char)'U'] = 0x03u;
    t[(unsigned char)'Z'] = 0x03u;
  }
  for (int c = 'a'; c <= 'z'; ++c) t[(size_t)c] = 0x00u;  // valid insertion
  t[(unsigned char)'.'] = 0x00u;                          // valid Stockholm dot
  return t;
}

inline constexpr auto RAW_SCAN_PROT_LUT = makeRawScanLut(false);
inline constexpr auto RAW_SCAN_ANY_LUT = makeRawScanLut(true);

#if LF_MSA_X86_AVX2
template <uint8_t VAL>
__attribute__((target("avx2")))
inline bool allBytesEqualAvx2(const uint8_t* p, size_t n) noexcept {
  size_t i = 0;
  const __m256i target = _mm256_set1_epi8((char)VAL);
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)(p + i));
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, target)) != -1) return false;
  }
  constexpr uint64_t WORD = 0x0101010101010101ULL * (uint64_t)VAL;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w != WORD) return false;
  }
  for (; i < n; ++i) if (p[i] != VAL) return false;
  return true;
}
#endif

template <uint8_t VAL>
inline bool allBytesEqual(const uint8_t* p, size_t n) noexcept {
#if LF_MSA_X86_AVX2
  if (n >= 32 && msaHasAvx2()) return allBytesEqualAvx2<VAL>(p, n);
#endif
  size_t i = 0;
#if LF_MSA_SSE2
  const __m128i target = _mm_set1_epi8((char)VAL);
  for (; i + 16 <= n; i += 16) {
    const __m128i v = _mm_loadu_si128((const __m128i*)(p + i));
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(v, target)) != 0xFFFF) return false;
  }
#endif
  constexpr uint64_t WORD = 0x0101010101010101ULL * (uint64_t)VAL;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w != WORD) return false;
  }
  for (; i < n; ++i) if (p[i] != VAL) return false;
  return true;
}
inline bool allGaps(std::string_view sv) noexcept {
  return allBytesEqual<(uint8_t)'-'>((const uint8_t*)sv.data(), sv.size());
}
inline bool allGapsCode21(const int8_t* p, size_t n) noexcept {
  return allBytesEqual<21>((const uint8_t*)p, n);
}
inline bool isWsChar(unsigned char c) noexcept {
  return c == ' ' || (unsigned)(c - '\t') <= 4u;
}
inline bool isBlankView(std::string_view s) noexcept {
  const char* p = s.data();
  const size_t n = s.size();
  for (size_t i = 0; i < n; ++i) if (!isWsChar((unsigned char)p[i])) return false;
  return true;
}
inline size_t trimTrailingLowerLen(const char* p, size_t n) noexcept {
  while (n > 0 && (((unsigned char)p[n - 1] >= 'a' && (unsigned char)p[n - 1] <= 'z') || p[n - 1] == '.')) --n;
  return n;
}

inline constexpr std::array<uint8_t, 256> makeAmbigLut() noexcept {
  std::array<uint8_t, 256> t{};
  t[(unsigned char)'B'] = 'D'; t[(unsigned char)'Z'] = 'E'; t[(unsigned char)'U'] = 'C';
  t[(unsigned char)'J'] = 'X'; t[(unsigned char)'O'] = 'X';
  return t;
}
inline constexpr std::array<uint8_t, 256> makeResidueClsLut(bool anyLetter) noexcept {
  std::array<uint8_t, 256> t{};
  for (int i = 0; i < 256; ++i) t[i] = 1;  // invalid
  if (anyLetter) {
    for (int c = 'A'; c <= 'Z'; ++c) t[c] = 0;
  } else {
    const char* s = "ACDEFGHIKLMNPQRSTVWYX";
    for (int i = 0; s[i]; ++i) t[(unsigned char)s[i]] = 0;
    t[(unsigned char)'B'] = 3; t[(unsigned char)'Z'] = 3; t[(unsigned char)'U'] = 3;
    t[(unsigned char)'J'] = 3; t[(unsigned char)'O'] = 3;
  }
  t[(unsigned char)'-'] = 0;
  for (int c = 'a'; c <= 'z'; ++c) t[c] = 2;  // lowercase insertion
  t[(unsigned char)'.'] = 4;                  // Stockholm/Infernal insertion-column gap marker
  return t;
}
inline constexpr auto AMBIG_LUT = makeAmbigLut();
inline constexpr auto PROT_CLS_LUT = makeResidueClsLut(false);
inline constexpr auto ANY_CLS_LUT = makeResidueClsLut(true);

inline int ctz16(unsigned mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(mask);
#else
  int n = 0;
  while ((mask & 1u) == 0u) { mask >>= 1; ++n; }
  return n;
#endif
}

// Returns pointer to first byte in [p, end) that is NOT a valid unchanged aligned residue.
inline const char* scanValidAlignedRun(const char* p, const char* end, bool anyLetter) noexcept {
#if LF_MSA_SSE2
  const __m128i loA = _mm_set1_epi8('A' - 1);
  const __m128i hiZ = _mm_set1_epi8('Z' + 1);
  const __m128i dash = _mm_set1_epi8('-');
  if (anyLetter) {
    while (p + 16 <= end) {
      const __m128i v = _mm_loadu_si128((const __m128i*)p);
      const __m128i isUp = _mm_and_si128(_mm_cmpgt_epi8(v, loA), _mm_cmpgt_epi8(hiZ, v));
      const __m128i ok = _mm_or_si128(isUp, _mm_cmpeq_epi8(v, dash));
      const int mask = _mm_movemask_epi8(ok);
      if (mask != 0xFFFF) return p + ctz16((unsigned)(~mask & 0xFFFF));
      p += 16;
    }
  } else {
    const __m128i cB = _mm_set1_epi8('B');
    const __m128i cJ = _mm_set1_epi8('J');
    const __m128i cO = _mm_set1_epi8('O');
    const __m128i cU = _mm_set1_epi8('U');
    const __m128i cZ = _mm_set1_epi8('Z');
    while (p + 16 <= end) {
      const __m128i v = _mm_loadu_si128((const __m128i*)p);
      const __m128i isUp = _mm_and_si128(_mm_cmpgt_epi8(v, loA), _mm_cmpgt_epi8(hiZ, v));
      __m128i ok = _mm_or_si128(isUp, _mm_cmpeq_epi8(v, dash));
      const __m128i amb = _mm_or_si128(
          _mm_or_si128(_mm_cmpeq_epi8(v, cB), _mm_cmpeq_epi8(v, cJ)),
          _mm_or_si128(_mm_cmpeq_epi8(v, cO),
                       _mm_or_si128(_mm_cmpeq_epi8(v, cU), _mm_cmpeq_epi8(v, cZ))));
      ok = _mm_andnot_si128(amb, ok);
      const int mask = _mm_movemask_epi8(ok);
      if (mask != 0xFFFF) return p + ctz16((unsigned)(~mask & 0xFFFF));
      p += 16;
    }
  }
#endif
  const auto& cls = anyLetter ? ANY_CLS_LUT : PROT_CLS_LUT;
  while (p + 8 <= end) {
    if ((cls[(unsigned char)p[0]] | cls[(unsigned char)p[1]] |
         cls[(unsigned char)p[2]] | cls[(unsigned char)p[3]] |
         cls[(unsigned char)p[4]] | cls[(unsigned char)p[5]] |
         cls[(unsigned char)p[6]] | cls[(unsigned char)p[7]]) != 0) break;
    p += 8;
  }
  while (p < end && cls[(unsigned char)*p] == 0) ++p;
  return p;
}

inline uint64_t mix64(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}
inline uint64_t hashBytes(const void* data, size_t len) noexcept {
  const auto* p = (const uint8_t*)data;
  constexpr uint64_t K0 = 0x9e3779b97f4a7c15ULL;
  constexpr uint64_t K1 = 0xbf58476d1ce4e5b9ULL;
  constexpr uint64_t K2 = 0x94d049bb133111ebULL;
  constexpr uint64_t K3 = 0xd6e8feb86659fd93ULL;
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
    uint64_t h = mix64(h0 ^ ((h1 >> 17) | (h1 << 47))) ^ mix64(h2 ^ ((h3 >> 23) | (h3 << 41)));
    while (len >= 8) {
      uint64_t w;
      std::memcpy(&w, p, 8);
      h = (h ^ w) * K2;
      h ^= h >> 31;
      p += 8;
      len -= 8;
    }
    if (len > 0) {
      uint64_t tail = 0;
      std::memcpy(&tail, p, len);
      h = (h ^ tail) * K1;
    }
    return mix64(h);
  }
  uint64_t h = K0 ^ (uint64_t)len * K1;
  while (len >= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h = (h ^ w) * K2;
    h ^= h >> 31;
    p += 8;
    len -= 8;
  }
  if (len > 0) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, len);
    h = (h ^ tail) * K1;
  }
  return mix64(h);
}
inline size_t nextPow2(size_t x) noexcept {
  size_t p = 16;
  while (p < x && p <= (std::numeric_limits<size_t>::max() >> 1)) p <<= 1;
  return p < x ? x : p;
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

// Open-addressed hash set for fixed-width byte slices referenced by (src, row) with zero per-entry allocations.
struct FixedSliceSet {
  struct Slot {
    uint64_t hash = 0;
    int32_t row = 0;
    uint8_t src = 0;  // 0 = empty, 1 = A, 2 = B
  };
  const char* baseA = nullptr;
  size_t strideA = 0;
  const char* baseB = nullptr;
  size_t strideB = 0;
  size_t off = 0;
  size_t width = 0;
  std::vector<Slot> slots;
  size_t mask = 0;

  void init(size_t expected, const char* bA, size_t sA, const char* bB, size_t sB, size_t o, size_t w) {
    baseA = bA; strideA = sA; baseB = bB; strideB = sB; off = o; width = w;
    const size_t need = expected > (std::numeric_limits<size_t>::max() >> 2)
        ? (expected + 16) : (expected * 2 + 16);
    const size_t cap = nextPow2(need);
    slots.assign(cap, Slot{});
    mask = cap - 1;
  }
  const char* ptrOf(uint8_t src, int32_t row) const noexcept {
    return (src == 1 ? baseA + (size_t)row * strideA : baseB + (size_t)row * strideB) + off;
  }
  void prefetchSlot(uint64_t h) const noexcept {
    prefetchWrite(&slots[(size_t)h & mask]);
  }
  bool insertWithHash(uint8_t src, int32_t row, uint64_t h) {
    const char* key = ptrOf(src, row);
    size_t idx = (size_t)h & mask;
    for (;;) {
      Slot& s = slots[idx];
      if (s.src == 0) {
        s.hash = h; s.row = row; s.src = src;
        return true;
      }
      if (s.hash == h && std::memcmp(ptrOf(s.src, s.row), key, width) == 0) return false;
      idx = (idx + 1) & mask;
    }
  }
  bool insert(uint8_t src, int32_t row) {
    const char* key = ptrOf(src, row);
    return insertWithHash(src, row, hashBytes(key, width));
  }
  bool containsWithHash(const char* key, uint64_t h) const noexcept {
    size_t idx = (size_t)h & mask;
    for (;;) {
      const Slot& s = slots[idx];
      if (s.src == 0) return false;
      if (s.hash == h && std::memcmp(ptrOf(s.src, s.row), key, width) == 0) return true;
      idx = (idx + 1) & mask;
    }
  }
  bool contains(const char* key) const noexcept {
    return containsWithHash(key, hashBytes(key, width));
  }
};

// Open-addressed hash set for variable-length byte strings stored in a single contiguous arena.
struct ArenaStringSet {
  struct Slot {
    uint64_t hash = 0;
    uint32_t off = 0;
    uint32_t len = UINT32_MAX;
  };
  std::vector<char> arena;
  std::vector<Slot> slots;
  size_t mask = 0;
  size_t count = 0;

  void init(size_t expected, size_t estBytes) {
    arena.clear();
    arena.reserve(estBytes);
    const size_t need = expected > (std::numeric_limits<size_t>::max() >> 2)
        ? (expected + 16) : (expected * 2 + 16);
    const size_t cap = nextPow2(need);
    slots.assign(cap, Slot{});
    mask = cap - 1;
    count = 0;
  }
  void grow() {
    std::vector<Slot> old = std::move(slots);
    const size_t cap = old.size() * 2;
    slots.assign(cap, Slot{});
    mask = cap - 1;
    for (const auto& s : old) {
      if (s.len == UINT32_MAX) continue;
      size_t idx = (size_t)s.hash & mask;
      while (slots[idx].len != UINT32_MAX) idx = (idx + 1) & mask;
      slots[idx] = s;
    }
  }
  void prefetchSlot(uint64_t h) const noexcept {
    prefetchWrite(&slots[(size_t)h & mask]);
  }
  bool insertWithHash(const char* data, size_t len, uint64_t h) {
    if ((count + 1) * 2 > slots.size()) grow();
    size_t idx = (size_t)h & mask;
    for (;;) {
      Slot& s = slots[idx];
      if (s.len == UINT32_MAX) {
        s.hash = h;
        s.off = (uint32_t)arena.size();
        s.len = (uint32_t)len;
        arena.insert(arena.end(), data, data + len);
        ++count;
        return true;
      }
      if (s.hash == h && s.len == (uint32_t)len && std::memcmp(arena.data() + s.off, data, len) == 0) return false;
      idx = (idx + 1) & mask;
    }
  }
  bool insert(const char* data, size_t len) {
    return insertWithHash(data, len, hashBytes(data, len));
  }
};

inline std::atomic<bool>& poolForkedFlag() noexcept {
  static std::atomic<bool> flag{false};
  return flag;
}
#if defined(__unix__) || defined(__APPLE__)
inline void poolChildAtFork() noexcept {
  poolForkedFlag().store(true, std::memory_order_relaxed);
}
#endif

// Persistent lazy worker pool for detail::parallelFor: avoids per-call OS thread clone/join churn,
// prevents nested parallelFor oversubscription/deadlock, and stays fork- and exception-safe.
class ParallelPool {
 public:
  static ParallelPool& instance() {
    struct Owner {
      ParallelPool* pool = nullptr;
#if defined(__unix__) || defined(__APPLE__)
      pid_t ownerPid = 0;
#endif
      Owner() {
        pool = new ParallelPool();
#if defined(__unix__) || defined(__APPLE__)
        ownerPid = ::getpid();
        ::pthread_atfork(nullptr, nullptr, poolChildAtFork);
#endif
      }
      ~Owner() {
#if defined(__unix__) || defined(__APPLE__)
        // A forked child inherits only the calling thread; skip delete so ~ParallelPool()
        // and ~std::thread() never run on inherited joinable handles (std::terminate()).
        // Keep pool reachable from this static owner (clean under LSan); exec/_exit
        // remains the portable POSIX contract after a multithreaded fork().
        if (poolForkedFlag().load(std::memory_order_relaxed) || ::getpid() != ownerPid) return;
#endif
        delete pool;
      }
      Owner(const Owner&) = delete;
      Owner& operator=(const Owner&) = delete;
    };
    static Owner owner;
    return *owner.pool;
  }
  static bool& inWorker() noexcept {
    thread_local bool flag = false;
    return flag;
  }

  template <class Fn>
  bool tryRun(size_t n, size_t threads, Fn& fn) {
    if (inWorker() || poolForkedFlag().load(std::memory_order_relaxed)) return false;
    if (busy_.exchange(true, std::memory_order_acquire)) return false;
    struct BusyGuard {
      std::atomic<bool>& b;
      ~BusyGuard() noexcept { b.store(false, std::memory_order_release); }
    } busyGuard{busy_};

    const size_t needWorkers = threads - 1;
    ensureWorkers(needWorkers);
    const size_t availWorkers = workers_.size();
    if (availWorkers == 0) return false;
    const size_t activeThreads = std::min(threads, availWorkers + 1);
    const size_t chunk = (n + activeThreads - 1) / activeThreads;
    size_t activeWorkers = 0;
    for (size_t t = 1; t < activeThreads; ++t) {
      if (t * chunk < n) ++activeWorkers;
    }
    if (activeWorkers == 0) {
      fn(size_t(0), n, size_t(0));
      return true;
    }

    auto thunk = [](void* ctx, size_t lo, size_t hi, size_t tid) {
      (*static_cast<Fn*>(ctx))(lo, hi, tid);
    };
    std::exception_ptr err;
    {
      std::lock_guard<std::mutex> lk(mu_);
      taskFn_ = thunk;
      taskCtx_ = &fn;
      taskN_ = n;
      taskChunk_ = chunk;
      taskActiveWorkers_ = activeWorkers;
      taskErr_ = &err;
      remaining_.store(activeWorkers, std::memory_order_release);
      ++gen_;
    }
    cv_.notify_all();

    auto waitAll = [&]() noexcept {
      for (int spin = 0; spin < 64; ++spin) {
        if (remaining_.load(std::memory_order_acquire) == 0) return;
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__) && (LF_MSA_X86_AVX2 || LF_MSA_SSE2)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
      }
      if (remaining_.load(std::memory_order_acquire) == 0) return;
      std::unique_lock<std::mutex> dlk(doneMu_);
      doneCv_.wait(dlk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
    };
    struct WaitGuard {
      decltype(waitAll)& w;
      ~WaitGuard() noexcept { w(); }
    } waitGuard{waitAll};

    try {
      fn(size_t(0), std::min(n, chunk), size_t(0));
    } catch (...) {
      std::lock_guard<std::mutex> elk(errMu_);
      if (!err) err = std::current_exception();
    }
    waitAll();
    if (err) std::rethrow_exception(err);
    return true;
  }

 private:
  ParallelPool() {
    workers_.reserve(7);
  }
  ~ParallelPool() {
    if (workers_.empty()) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& w : workers_) if (w.joinable()) w.join();
  }
  ParallelPool(const ParallelPool&) = delete;
  ParallelPool& operator=(const ParallelPool&) = delete;

  void ensureWorkers(size_t need) {
    if (workers_.size() >= need) return;
    const uint64_t initGen = gen_;  // busy_ is held, so gen_ is quiescent here.
    try {
      while (workers_.size() < need) {
        const size_t wid = workers_.size() + 1;
        workers_.emplace_back([this, wid, initGen] { workerLoop(wid, initGen); });
      }
    } catch (const std::system_error&) {}
  }

  void workerLoop(size_t wid, uint64_t myGen) noexcept {
    inWorker() = true;
    for (;;) {
      void (*fn)(void*, size_t, size_t, size_t) = nullptr;
      void* ctx = nullptr;
      size_t n = 0, chunk = 0;
      bool active = false;
      std::exception_ptr* errPtr = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gen_ != myGen; });
        if (stop_) return;
        myGen = gen_;
        if (wid <= taskActiveWorkers_) {
          active = true;
          fn = taskFn_;
          ctx = taskCtx_;
          n = taskN_;
          chunk = taskChunk_;
          errPtr = taskErr_;
        }
      }
      if (active) {
        const size_t lo = wid * chunk;
        const size_t hi = std::min(n, lo + chunk);
        if (lo < hi) {
          try {
            fn(ctx, lo, hi, wid);
          } catch (...) {
            std::lock_guard<std::mutex> elk(errMu_);
            if (!*errPtr) *errPtr = std::current_exception();
          }
        }
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> dlk(doneMu_);
          doneCv_.notify_one();
        }
      }
    }
  }

  std::atomic<bool> busy_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::mutex doneMu_;
  std::condition_variable doneCv_;
  std::mutex errMu_;
  uint64_t gen_ = 0;
  bool stop_ = false;
  void (*taskFn_)(void*, size_t, size_t, size_t) = nullptr;
  void* taskCtx_ = nullptr;
  size_t taskN_ = 0, taskChunk_ = 0, taskActiveWorkers_ = 0;
  std::exception_ptr* taskErr_ = nullptr;
  std::atomic<size_t> remaining_{0};
  std::vector<std::thread> workers_;
};

template <class Fn>
inline void parallelFor(size_t n, size_t minPerThread, Fn&& fn) {
  if (n == 0) return;
  const size_t maxThreads = maxParallelThreads();
  size_t threads = n / std::max<size_t>(1, minPerThread);
  if (threads < 1) threads = 1;
  if (threads > maxThreads) threads = maxThreads;
  if (threads == 1) {
    fn(size_t(0), n, size_t(0));
    return;
  }
  if (!ParallelPool::instance().tryRun(n, threads, fn)) {
    fn(size_t(0), n, size_t(0));
  }
}

// Fast zero-copy raw A3M record index (no sequences/deletions allocated; single-line unchanged records reference `src`).
struct RawRec {
  size_t descOff = 0, descLen = 0;
  size_t rawOff = 0, rawLen = 0;
  size_t trimLen = 0;
  uint8_t inArena = 0;
};
struct RawA3m {
  const char* src = nullptr;
  std::vector<char> arena;
  std::vector<RawRec> recs;
  int length = 0;
  int depth() const noexcept { return (int)recs.size(); }
  std::string_view desc(int r) const noexcept { return {src + recs[r].descOff, recs[r].descLen}; }
  std::string_view raw(int r) const noexcept {
    const auto& rc = recs[r];
    return {(rc.inArena ? arena.data() : src) + rc.rawOff, rc.rawLen};
  }
  std::string_view rawTrimmed(int r) const noexcept {
    const auto& rc = recs[r];
    return {(rc.inArena ? arena.data() : src) + rc.rawOff, rc.trimLen};
  }
};

// Uninitialized growable byte buffer avoiding redundant zero-fill before full overwrite (safe for trivial bytes).
struct RawByteBuf {
  uint8_t* ptr = nullptr;
  size_t sz = 0;
  size_t cap = 0;
  RawByteBuf() = default;
  RawByteBuf(const RawByteBuf&) = delete;
  RawByteBuf& operator=(const RawByteBuf&) = delete;
  RawByteBuf(RawByteBuf&& o) noexcept : ptr(o.ptr), sz(o.sz), cap(o.cap) { o.ptr = nullptr; o.sz = o.cap = 0; }
  RawByteBuf& operator=(RawByteBuf&& o) noexcept {
    if (this != &o) { delete[] ptr; ptr = o.ptr; sz = o.sz; cap = o.cap; o.ptr = nullptr; o.sz = o.cap = 0; }
    return *this;
  }
  ~RawByteBuf() { delete[] ptr; }
  void clear() noexcept { sz = 0; }
  void reserve(size_t need) {
    if (need <= cap) return;
    size_t ncap = cap ? cap : 64;
    while (ncap < need && ncap <= (std::numeric_limits<size_t>::max() >> 1)) ncap <<= 1;
    if (ncap < need) ncap = need;
    uint8_t* nptr = new uint8_t[ncap];
    if (sz > 0) std::memcpy(nptr, ptr, sz);
    delete[] ptr;
    ptr = nptr;
    cap = ncap;
  }
  void ensureExtra(size_t extra) {
    if (extra > std::numeric_limits<size_t>::max() - sz) throw std::bad_alloc();
    if (sz + extra > cap) reserve(sz + extra);
  }
  void push_back(uint8_t v) { if (sz == cap) reserve(sz + 1); ptr[sz++] = v; }
  uint8_t* data() noexcept { return ptr; }
  const uint8_t* data() const noexcept { return ptr; }
  size_t size() const noexcept { return sz; }
  void setSize(size_t n) noexcept { sz = n; }
};

// Copyable, movable, zero-init-free byte buffer (int8_t/uint8_t) that can adopt a RawByteBuf in O(1).
template <class T>
struct FlatByteVec {
  static_assert(sizeof(T) == 1 && std::is_trivially_copyable_v<T>);
  uint8_t* ptr = nullptr;
  size_t sz = 0, cap = 0;

  FlatByteVec() noexcept = default;
  ~FlatByteVec() noexcept { delete[] ptr; }
  FlatByteVec(FlatByteVec&& o) noexcept : ptr(o.ptr), sz(o.sz), cap(o.cap) { o.ptr = nullptr; o.sz = o.cap = 0; }
  FlatByteVec& operator=(FlatByteVec&& o) noexcept {
    if (this != &o) { delete[] ptr; ptr = o.ptr; sz = o.sz; cap = o.cap; o.ptr = nullptr; o.sz = o.cap = 0; }
    return *this;
  }
  FlatByteVec(const FlatByteVec& o) {
    if (o.sz) { ptr = new uint8_t[o.sz]; std::memcpy(ptr, o.ptr, o.sz); sz = cap = o.sz; }
  }
  FlatByteVec& operator=(const FlatByteVec& o) {
    if (this != &o) { FlatByteVec tmp(o); *this = std::move(tmp); }
    return *this;
  }
  void adopt(RawByteBuf&& b) noexcept {
    delete[] ptr;
    ptr = b.ptr; sz = b.sz; cap = b.cap;
    b.ptr = nullptr; b.sz = b.cap = 0;
  }
  void resizeUninitialized(size_t n) {
    if (n > cap) { delete[] ptr; ptr = new uint8_t[n]; cap = n; }
    sz = n;
  }
  void resize(size_t n) {
    const size_t old = sz;
    if (n > cap) {
      uint8_t* np = new uint8_t[n];
      if (old) std::memcpy(np, ptr, old);
      delete[] ptr;
      ptr = np; cap = n;
    }
    if (n > old) std::memset(ptr + old, 0, n - old);
    sz = n;
  }
  void assign(const T* first, const T* last) {
    const size_t n = (size_t)(last - first);
    resizeUninitialized(n);
    if (n) std::memcpy(ptr, first, n);
  }
  void clear() noexcept { sz = 0; }
  T* data() noexcept { return reinterpret_cast<T*>(ptr); }
  const T* data() const noexcept { return reinterpret_cast<const T*>(ptr); }
  size_t size() const noexcept { return sz; }
  bool empty() const noexcept { return sz == 0; }
  T& operator[](size_t i) noexcept { return data()[i]; }
  const T& operator[](size_t i) const noexcept { return data()[i]; }
  bool operator==(const FlatByteVec& o) const noexcept {
    return sz == o.sz && (sz == 0 || std::memcmp(ptr, o.ptr, sz) == 0);
  }
  bool operator!=(const FlatByteVec& o) const noexcept { return !(*this == o); }
};

// Flat contiguous A3M representation: aligned ASCII chars (or pre-encoded MSA codes) + 1-byte deletions with sparse overflow.
struct FlatA3m {
  RawByteBuf seq;
  RawByteBuf del8;
  std::vector<std::pair<size_t, int>> delOverflow;
  int depth = 0;
  int length = 0;
  bool hasOverflow() const noexcept { return !delOverflow.empty(); }
  const char* rowSeq(int r) const noexcept { return (const char*)seq.data() + (size_t)r * (size_t)length; }
  const int8_t* rowCodes(int r) const noexcept { return (const int8_t*)seq.data() + (size_t)r * (size_t)length; }
  const uint8_t* rowDel(int r) const noexcept { return del8.data() + (size_t)r * (size_t)length; }
  std::string_view rowView(int r) const noexcept { return {rowSeq(r), (size_t)length}; }
};

#if LF_MSA_X86_AVX2
template <bool AnyLetter, bool ForbidDash, bool NeedAmbig = true>
__attribute__((target("avx2")))
inline bool scanRawLineStatsAvx2(const char* p, const char* pe, int& alignedOut, bool& hasAmbigOut) noexcept {
  const __m256i vLoA = _mm256_set1_epi8('A' - 1);
  const __m256i vHiZ = _mm256_set1_epi8('Z' + 1);
  const __m256i vLoa = _mm256_set1_epi8('a' - 1);
  const __m256i vHiz = _mm256_set1_epi8('z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vDot = _mm256_set1_epi8('.');
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m256i vAmbLo = _mm256_setr_epi8(
      0, -128, 0, 0, 0, 0, 0, 0, 0, -128, 0, 0, 0, 0, -128, 0,
      0, -128, 0, 0, 0, 0, 0, 0, 0, -128, 0, 0, 0, 0, -128, 0);
  const __m256i vAmbHi = _mm256_setr_epi8(
      0, 0, 0, 0, -128, 0, 0, 0, 0, -128, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, -128, 0, 0, 0, 0, -128, 0, 0, 0, 0, 0, 0);
  __m256i ambAcc = _mm256_setzero_si256();
  int aligned = 0;
  while (p + 32 <= pe) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)p);
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoA), _mm256_cmpgt_epi8(vHiZ, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    if constexpr (ForbidDash) {
      if (_mm256_movemask_epi8(isDash) != 0) return false;
    }
    const __m256i isAligned = _mm256_or_si256(isUp, isDash);
    if constexpr (AnyLetter || !NeedAmbig) {
      if (_mm256_movemask_epi8(isAligned) == -1) {
        aligned += 32;
        p += 32;
        continue;
      }
    }
    const __m256i isLower = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoa), _mm256_cmpgt_epi8(vHiz, v));
    const __m256i isValid = _mm256_or_si256(_mm256_or_si256(isAligned, isLower), _mm256_cmpeq_epi8(v, vDot));
    if (_mm256_movemask_epi8(isValid) != -1) return false;
    if constexpr (!AnyLetter && NeedAmbig) {
      const __m256i idx = _mm256_sub_epi8(v, vA);
      const __m256i isHi = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8(15));
      const __m256i aLo = _mm256_shuffle_epi8(vAmbLo, idx);
      const __m256i aHi = _mm256_shuffle_epi8(vAmbHi, _mm256_sub_epi8(idx, v16));
      ambAcc = _mm256_or_si256(ambAcc, _mm256_and_si256(isUp, _mm256_blendv_epi8(aLo, aHi, isHi)));
    }
    aligned += popcnt32((uint32_t)_mm256_movemask_epi8(isAligned));
    p += 32;
  }
  const auto& lut = AnyLetter ? RAW_SCAN_ANY_LUT : RAW_SCAN_PROT_LUT;
  uint8_t flags = (!AnyLetter && NeedAmbig && _mm256_movemask_epi8(ambAcc) != 0) ? 0x02u : 0x00u;
  while (p + 4 <= pe) {
    const uint8_t b0 = lut[(unsigned char)p[0]];
    const uint8_t b1 = lut[(unsigned char)p[1]];
    const uint8_t b2 = lut[(unsigned char)p[2]];
    const uint8_t b3 = lut[(unsigned char)p[3]];
    aligned += (b0 & 1u) + (b1 & 1u) + (b2 & 1u) + (b3 & 1u);
    flags |= (uint8_t)(b0 | b1 | b2 | b3);
    p += 4;
  }
  while (p < pe) {
    const uint8_t b = lut[(unsigned char)*p++];
    aligned += (b & 1u);
    flags |= b;
  }
  if ((flags & (ForbidDash ? 0x84u : 0x80u)) != 0u) return false;
  alignedOut = aligned;
  hasAmbigOut = (flags & 0x02u) != 0u;
  return true;
}
#endif

// Insertion-tolerant A3M line validator + aligned-column counter (zero branches on lowercase insertions or dots).
inline bool scanRawLineStats(const char* p, const char* pe, bool anyLetter, bool forbidDash,
                             int& alignedOut, bool& hasAmbigOut, bool needAmbig = true) noexcept {
#if LF_MSA_X86_AVX2
  if (pe - p >= 32 && msaHasAvx2()) {
    if (anyLetter) {
      return forbidDash ? scanRawLineStatsAvx2<true, true, false>(p, pe, alignedOut, hasAmbigOut)
                        : scanRawLineStatsAvx2<true, false, false>(p, pe, alignedOut, hasAmbigOut);
    } else if (!needAmbig) {
      return forbidDash ? scanRawLineStatsAvx2<false, true, false>(p, pe, alignedOut, hasAmbigOut)
                        : scanRawLineStatsAvx2<false, false, false>(p, pe, alignedOut, hasAmbigOut);
    } else {
      return forbidDash ? scanRawLineStatsAvx2<false, true, true>(p, pe, alignedOut, hasAmbigOut)
                        : scanRawLineStatsAvx2<false, false, true>(p, pe, alignedOut, hasAmbigOut);
    }
  }
#else
  (void)needAmbig;
#endif
  const auto& lut = anyLetter ? RAW_SCAN_ANY_LUT : RAW_SCAN_PROT_LUT;
  int aligned = 0;
  uint8_t flags = 0;
  while (p + 4 <= pe) {
    const uint8_t b0 = lut[(unsigned char)p[0]];
    const uint8_t b1 = lut[(unsigned char)p[1]];
    const uint8_t b2 = lut[(unsigned char)p[2]];
    const uint8_t b3 = lut[(unsigned char)p[3]];
    aligned += (b0 & 1u) + (b1 & 1u) + (b2 & 1u) + (b3 & 1u);
    flags |= (uint8_t)(b0 | b1 | b2 | b3);
    p += 4;
  }
  while (p < pe) {
    const uint8_t b = lut[(unsigned char)*p++];
    aligned += (b & 1u);
    flags |= b;
  }
  if ((flags & (forbidDash ? 0x84u : 0x80u)) != 0u) return false;
  alignedOut = aligned;
  hasAmbigOut = (flags & 0x02u) != 0u;
  return true;
}

#if LF_MSA_X86_AVX2
template <bool AnyLetter, bool IsQuery>
__attribute__((target("avx2")))
inline bool decodeA3mSpanAvx2(const char*& p, const char* pe, int maxOut,
                              uint8_t* sqDst, uint8_t* dlDst, size_t baseCell,
                              std::vector<std::pair<size_t, int>>& delOverflow,
                              int& aligned, int& insertions) {
  const __m256i vLoA = _mm256_set1_epi8('A' - 1);
  const __m256i vHiZ = _mm256_set1_epi8('Z' + 1);
  const __m256i vLoa = _mm256_set1_epi8('a' - 1);
  const __m256i vHiz = _mm256_set1_epi8('z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vDot = _mm256_set1_epi8('.');
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  // Ambiguity-normalized uppercase table for !AnyLetter: B->D, J->X, O->X, U->C, Z->E.
  const __m256i vNormLo = _mm256_setr_epi8(
      'A', 'D', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'X', 'K', 'L', 'M', 'N', 'X', 'P',
      'A', 'D', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'X', 'K', 'L', 'M', 'N', 'X', 'P');
  const __m256i vNormHi = _mm256_setr_epi8(
      'Q', 'R', 'S', 'T', 'C', 'V', 'W', 'X', 'Y', 'E', 0, 0, 0, 0, 0, 0,
      'Q', 'R', 'S', 'T', 'C', 'V', 'W', 'X', 'Y', 'E', 0, 0, 0, 0, 0, 0);

  while (p + 32 <= pe && maxOut - aligned >= 32) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)p);
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoA), _mm256_cmpgt_epi8(vHiZ, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    if constexpr (IsQuery) {
      if (_mm256_movemask_epi8(isDash) != 0) return false;
    }
    const __m256i isAligned = _mm256_or_si256(isUp, isDash);
    const uint32_t aMask = (uint32_t)_mm256_movemask_epi8(isAligned);

    __m256i outV = v;
    if constexpr (!AnyLetter) {
      const __m256i idx = _mm256_sub_epi8(v, vA);
      const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
      const __m256i loRes = _mm256_shuffle_epi8(vNormLo, idx);
      const __m256i hiRes = _mm256_shuffle_epi8(vNormHi, _mm256_sub_epi8(idx, v16));
      outV = _mm256_blendv_epi8(_mm256_blendv_epi8(loRes, hiRes, isHi), vDash, isDash);
    }

    if (aMask == 0xFFFFFFFFu) {
      _mm256_storeu_si256((__m256i*)(sqDst + aligned), outV);
      _mm256_storeu_si256((__m256i*)(dlDst + aligned), vZero);
      if (insertions > 0) {
        if (insertions < 255) dlDst[aligned] = (uint8_t)insertions;
        else { dlDst[aligned] = 255; delOverflow.emplace_back(baseCell + (size_t)aligned, insertions); }
        insertions = 0;
      }
      aligned += 32;
      p += 32;
      continue;
    }

    const __m256i isLower = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoa), _mm256_cmpgt_epi8(vHiz, v));
    const __m256i isValid = _mm256_or_si256(_mm256_or_si256(isAligned, isLower), _mm256_cmpeq_epi8(v, vDot));
    if (_mm256_movemask_epi8(isValid) != -1) return false;
    const uint32_t lMask = (uint32_t)_mm256_movemask_epi8(isLower);

    if (aMask == 0u) {
      insertions += popcnt32(lMask);
      p += 32;
      continue;
    }

    // Branchless 4 x 8-byte lane compaction via 2 KB L1 COMPACT8_LUT (all writes strictly within [aligned, aligned + 32) <= maxOut).
    const int outStart = aligned;
    _mm256_storeu_si256((__m256i*)(dlDst + outStart), vZero);
    const __m128i lo128 = _mm256_castsi256_si128(outV);
    const __m128i hi128 = _mm256_extracti128_si256(outV, 1);
    const uint8_t m0 = (uint8_t)(aMask & 0xFFu);
    const uint8_t m1 = (uint8_t)((aMask >> 8) & 0xFFu);
    const uint8_t m2 = (uint8_t)((aMask >> 16) & 0xFFu);
    const uint8_t m3 = (uint8_t)((aMask >> 24) & 0xFFu);
    uint8_t* dst = sqDst + outStart;
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(lo128, _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m0])));
    dst += POPCNT8_LUT[m0];
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(_mm_srli_si128(lo128, 8), _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m1])));
    dst += POPCNT8_LUT[m1];
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(hi128, _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m2])));
    dst += POPCNT8_LUT[m2];
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(_mm_srli_si128(hi128, 8), _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m3])));
    dst += POPCNT8_LUT[m3];
    const int outN = (int)(dst - (sqDst + outStart));

    // Deposit insertion counts only at set runs of ~aMask (all shift counts strictly in [0, 31]).
    const int firstA = ctz32(aMask);
    const int lastA = 31 - clz32(aMask);
    const uint32_t leadMask = (1u << firstA) - 1u;
    const int totalLead = insertions + popcnt32(lMask & leadMask);
    if (totalLead > 0) {
      if (totalLead < 255) dlDst[outStart] = (uint8_t)totalLead;
      else { dlDst[outStart] = 255; delOverflow.emplace_back(baseCell + (size_t)outStart, totalLead); }
    }
    uint32_t inner = (~aMask) & (((1u << lastA) - 1u) & ~leadMask);
    while (inner != 0u) {
      const int b = ctz32(inner);
      const int nextA = ctz32(aMask >> b) + b;
      const uint32_t runMask = (1u << nextA) - (1u << b);
      const int cnt = popcnt32(lMask & runMask);
      if (cnt > 0) {
        const int outIdx = outStart + popcnt32(aMask & ((1u << nextA) - 1u));
        dlDst[outIdx] = (uint8_t)cnt;
      }
      inner &= ~((1u << nextA) - 1u);
    }
    const uint32_t trailMask = (lastA == 31) ? 0u : (~0u << (lastA + 1));
    insertions = popcnt32(lMask & trailMask);
    aligned = outStart + outN;
    p += 32;
  }
  return true;
}
#endif

// Insertion-tolerant span decoder: decodes [p, pe) into (sqDst, dlDst) with maxOut bound.
inline bool decodeA3mSpanToDst(const char* p, const char* pe, bool anyLetter, bool isQuery,
                               int maxOut, uint8_t* sqDst, uint8_t* dlDst, size_t baseCell,
                               std::vector<std::pair<size_t, int>>& delOverflow,
                               int& aligned, int& insertions) {
#if LF_MSA_X86_AVX2
  if (pe - p >= 32 && maxOut - aligned >= 32 && msaHasAvx2()) {
    bool ok = false;
    if (anyLetter) {
      ok = isQuery ? decodeA3mSpanAvx2<true, true>(p, pe, maxOut, sqDst, dlDst, baseCell, delOverflow, aligned, insertions)
                   : decodeA3mSpanAvx2<true, false>(p, pe, maxOut, sqDst, dlDst, baseCell, delOverflow, aligned, insertions);
    } else {
      ok = isQuery ? decodeA3mSpanAvx2<false, true>(p, pe, maxOut, sqDst, dlDst, baseCell, delOverflow, aligned, insertions)
                   : decodeA3mSpanAvx2<false, false>(p, pe, maxOut, sqDst, dlDst, baseCell, delOverflow, aligned, insertions);
    }
    if (!ok) return false;
  }
#endif
  const auto& cls = anyLetter ? ANY_CLS_LUT : PROT_CLS_LUT;
#if LF_MSA_SSE2
  {
    const __m128i vLoA = _mm_set1_epi8('A' - 1);
    const __m128i vHiZ = _mm_set1_epi8('Z' + 1);
    const __m128i vDash = _mm_set1_epi8('-');
    const __m128i vZero = _mm_setzero_si128();
    const __m128i vB = _mm_set1_epi8('B');
    const __m128i vZ = _mm_set1_epi8('Z');
    const __m128i vU = _mm_set1_epi8('U');
    const __m128i vJ = _mm_set1_epi8('J');
    const __m128i vO = _mm_set1_epi8('O');
    while (p + 16 <= pe && maxOut - aligned >= 16) {
      const __m128i v = _mm_loadu_si128((const __m128i*)p);
      const __m128i isUp = _mm_and_si128(_mm_cmpgt_epi8(v, vLoA), _mm_cmpgt_epi8(vHiZ, v));
      __m128i isOk = isQuery ? isUp : _mm_or_si128(isUp, _mm_cmpeq_epi8(v, vDash));
      if (!anyLetter) {
        const __m128i isAmb = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8(v, vB), _mm_cmpeq_epi8(v, vZ)),
            _mm_or_si128(_mm_cmpeq_epi8(v, vU), _mm_or_si128(_mm_cmpeq_epi8(v, vJ), _mm_cmpeq_epi8(v, vO))));
        isOk = _mm_andnot_si128(isAmb, isOk);
      }
      const uint32_t mask = (uint32_t)_mm_movemask_epi8(isOk);
      if (mask == 0xFFFFu) {
        _mm_storeu_si128((__m128i*)(sqDst + aligned), v);
        _mm_storeu_si128((__m128i*)(dlDst + aligned), vZero);
        if (insertions > 0) {
          if (insertions < 255) dlDst[aligned] = (uint8_t)insertions;
          else { dlDst[aligned] = 255; delOverflow.emplace_back(baseCell + (size_t)aligned, insertions); }
          insertions = 0;
        }
        aligned += 16;
        p += 16;
        continue;
      }
      const int k = ctz32((~mask) & 0xFFFFu);
      if (k > 0) {
        std::memcpy(sqDst + aligned, p, (size_t)k);
        std::memset(dlDst + aligned, 0, (size_t)k);
        if (insertions > 0) {
          if (insertions < 255) dlDst[aligned] = (uint8_t)insertions;
          else { dlDst[aligned] = 255; delOverflow.emplace_back(baseCell + (size_t)aligned, insertions); }
          insertions = 0;
        }
        aligned += k;
        p += k;
      }
      const unsigned char c = (unsigned char)*p;
      const uint8_t kind = cls[c];
      if (kind == 2) {
        ++insertions;
        ++p;
        while (p < pe && (unsigned)((unsigned char)*p - 'a') < 26u) { ++insertions; ++p; }
      } else if (kind == 3) {
        const uint8_t ch = AMBIG_LUT[c];
        if (isQuery && ch == '-') return false;
        sqDst[aligned] = ch;
        if (insertions == 0) dlDst[aligned] = 0;
        else if (insertions < 255) { dlDst[aligned] = (uint8_t)insertions; insertions = 0; }
        else { dlDst[aligned] = 255; delOverflow.emplace_back(baseCell + (size_t)aligned, insertions); insertions = 0; }
        ++aligned;
        ++p;
      } else if (kind == 4) {
        ++p;
      } else {
        return false;
      }
    }
  }
#endif
  // Portable scalar tail & non-x86 path (zero wasted re-reads per insertion).
  while (p < pe) {
    const unsigned char c = (unsigned char)*p;
    const uint8_t kind = cls[c];
    if (kind == 0) {
      if (isQuery && c == '-') return false;
      if (aligned >= maxOut) return false;
      sqDst[aligned] = c;
      if (insertions == 0) dlDst[aligned] = 0;
      else if (insertions < 255) { dlDst[aligned] = (uint8_t)insertions; insertions = 0; }
      else { dlDst[aligned] = 255; delOverflow.emplace_back(baseCell + (size_t)aligned, insertions); insertions = 0; }
      ++aligned;
      ++p;
    } else if (kind == 2) {
      ++insertions;
      ++p;
      while (p < pe && (unsigned)((unsigned char)*p - 'a') < 26u) {
        ++insertions;
        ++p;
      }
    } else if (kind == 3) {
      if (aligned >= maxOut) return false;
      const uint8_t ch = AMBIG_LUT[c];
      if (isQuery && ch == '-') return false;
      sqDst[aligned] = ch;
      if (insertions == 0) dlDst[aligned] = 0;
      else if (insertions < 255) { dlDst[aligned] = (uint8_t)insertions; insertions = 0; }
      else { dlDst[aligned] = 255; delOverflow.emplace_back(baseCell + (size_t)aligned, insertions); insertions = 0; }
      ++aligned;
      ++p;
    } else if (kind == 4) {
      ++p;
    } else {
      return false;
    }
  }
  return true;
}

inline bool scanFlatRecordLines(const char* data, size_t start, size_t end, bool anyLetter,
                                bool isQuery, int expectedLen,
                                RawByteBuf& seq, RawByteBuf& del8,
                                std::vector<std::pair<size_t, int>>& delOverflow,
                                int& outAlignedLen) {
  const size_t baseCell = seq.size();
  int aligned = 0;
  int insertions = 0;
  bool hasRaw = false;
  for (size_t pos = start; pos < end;) {
    const void* nl = std::memchr(data + pos, '\n', end - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : end;
    size_t s = pos, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && isWsChar((unsigned char)data[s])) ++s;
    while (e > s && isWsChar((unsigned char)data[e - 1])) --e;
    pos = nl ? lineEnd + 1 : end;
    if (s == e || data[s] == '#') continue;
    if (data[s] == '>') return false;
    hasRaw = true;
    const size_t lineLen = e - s;
    const size_t oldSz = seq.size();
    seq.ensureExtra(lineLen);
    del8.ensureExtra(lineLen);
    int outW = 0;
    const int maxW = (int)std::min<size_t>(lineLen, (size_t)std::numeric_limits<int>::max());
    if (!decodeA3mSpanToDst(data + s, data + e, anyLetter, isQuery, maxW,
                            seq.data() + oldSz, del8.data() + oldSz, oldSz,
                            delOverflow, outW, insertions)) {
      return false;
    }
    seq.setSize(oldSz + (size_t)outW);
    del8.setSize(oldSz + (size_t)outW);
    aligned += outW;
  }
  if (!hasRaw || aligned == 0) return false;
  if (!isQuery && aligned != expectedLen) return false;
  if (seq.size() - baseCell != (size_t)aligned) return false;
  outAlignedLen = aligned;
  return true;
}

inline bool scanFlatRecordToDst(const char* data, size_t start, size_t end, bool anyLetter,
                                int expectedLen, uint8_t* sqDst, uint8_t* dlDst, size_t baseCell,
                                std::vector<std::pair<size_t, int>>& delOverflow) {
  int aligned = 0;
  int insertions = 0;
  bool hasRaw = false;
  for (size_t pos = start; pos < end;) {
    const void* nl = std::memchr(data + pos, '\n', end - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : end;
    size_t s = pos, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && isWsChar((unsigned char)data[s])) ++s;
    while (e > s && isWsChar((unsigned char)data[e - 1])) --e;
    pos = nl ? lineEnd + 1 : end;
    if (s == e || data[s] == '#') continue;
    if (data[s] == '>') return false;
    hasRaw = true;
    if (!decodeA3mSpanToDst(data + s, data + e, anyLetter, false, expectedLen,
                            sqDst, dlDst, baseCell, delOverflow, aligned, insertions)) {
      return false;
    }
  }
  return hasRaw && aligned == expectedLen;
}

// Split [start, end) at FASTA header line boundaries ('>' after optional leading whitespace) into <= maxChunks parts.
inline void splitFastaChunks(const char* data, size_t start, size_t end,
                             size_t maxChunks, size_t minChunkBytes,
                             std::vector<size_t>& splits) {
  splits.clear();
  if (start >= end) return;
  const size_t rem = end - start;
  const size_t nChunks = std::min(maxChunks, rem / std::max<size_t>(1, minChunkBytes) + 1);
  splits.reserve(nChunks + 1);
  splits.push_back(start);
  if (nChunks >= 2) {
    for (size_t k = 1; k < nChunks; ++k) {
      const size_t target = start + (rem * k) / nChunks;
      if (target <= splits.back()) continue;
      const void* nl = std::memchr(data + target, '\n', end - target);
      if (!nl) break;
      size_t p = (size_t)((const char*)nl - data) + 1;
      while (p < end) {
        const void* nl2 = std::memchr(data + p, '\n', end - p);
        const size_t le = nl2 ? (size_t)((const char*)nl2 - data) : end;
        size_t s = p, e = le;
        if (e > s && data[e - 1] == '\r') --e;
        while (s < e && isWsChar((unsigned char)data[s])) ++s;
        if (s < e && data[s] == '>') {
          if (p > splits.back()) splits.push_back(p);
          break;
        }
        p = nl2 ? le + 1 : end;
      }
    }
  }
  splits.push_back(end);
}

inline bool parseRawChunk(const char* data, size_t cStart, size_t cEnd, bool anyLetter,
                          bool firstChunk, int& expectedLen,
                          std::vector<RawRec>& recs, std::vector<char>& arena) {
  int cur = -1;
  int curAligned = 0;
  size_t curLines = 0;
  auto finishCur = [&]() -> bool {
    if (cur < 0) return true;
    RawRec& rc = recs[(size_t)cur];
    if (rc.rawLen == 0 || curAligned == 0) return false;
    if (firstChunk && cur == 0) {
      expectedLen = curAligned;
    } else if (curAligned != expectedLen) {
      return false;
    }
    const char* rp = (rc.inArena ? arena.data() : data) + rc.rawOff;
    rc.trimLen = trimTrailingLowerLen(rp, rc.rawLen);
    return true;
  };
  for (size_t pos = cStart; pos < cEnd;) {
    const void* nl = std::memchr(data + pos, '\n', cEnd - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : cEnd;
    size_t s = pos, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && isWsChar((unsigned char)data[s])) ++s;
    while (e > s && isWsChar((unsigned char)data[e - 1])) --e;
    pos = nl ? lineEnd + 1 : cEnd;
    if (s == e || data[s] == '#') continue;
    if (data[s] == '>') {
      if (!finishCur()) return false;
      size_t ds = s + 1, de = e;
      while (ds < de && isWsChar((unsigned char)data[ds])) ++ds;
      while (de > ds && isWsChar((unsigned char)data[de - 1])) --de;
      if (ds == de) return false;
      recs.push_back(RawRec{ds, de - ds, 0, 0, 0, 0});
      cur = (int)recs.size() - 1;
      curAligned = 0;
      curLines = 0;
      continue;
    }
    if (cur < 0) return false;
    int lineAligned = 0;
    bool lineAmbig = false;
    const bool forbidDash = firstChunk && cur == 0;
    if (!scanRawLineStats(data + s, data + e, anyLetter, forbidDash, lineAligned, lineAmbig)) return false;
    RawRec& rc = recs[(size_t)cur];
    const size_t lineLen = e - s;
    if (curLines == 0 && !lineAmbig) {
      rc.rawOff = s;
      rc.rawLen = lineLen;
      rc.inArena = 0;
    } else {
      if (!rc.inArena) {
        const size_t oldOff = rc.rawOff;
        const size_t oldLen = rc.rawLen;
        rc.rawOff = arena.size();
        rc.inArena = 1;
        arena.insert(arena.end(), data + oldOff, data + oldOff + oldLen);
      }
      const size_t writeOff = arena.size();
      arena.resize(writeOff + lineLen);
      char* dst = arena.data() + writeOff;
      if (!lineAmbig) {
        std::memcpy(dst, data + s, lineLen);
      } else {
        for (size_t k = 0; k < lineLen; ++k) {
          const unsigned char c = (unsigned char)data[s + k];
          const unsigned char to = AMBIG_LUT[c];
          dst[k] = to ? (char)to : (char)c;
        }
      }
      rc.rawLen += lineLen;
    }
    curAligned += lineAligned;
    ++curLines;
  }
  return finishCur();
}

inline bool tryParseA3mRaw(const std::string& text, bool anyLetter, RawA3m& out, size_t threads = 8) {
  out.src = text.data();
  out.arena.clear();
  out.recs.clear();
  out.length = 0;
  const char* data = text.data();
  const size_t total = text.size();
  if (total == 0) return false;

  // Locate first FASTA header and end of row 0.
  size_t pos = 0;
  size_t row0HdrStart = 0;
  size_t row0Start = 0;
  bool found0 = false;
  while (pos < total) {
    const void* nl = std::memchr(data + pos, '\n', total - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : total;
    size_t s = pos, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && isWsChar((unsigned char)data[s])) ++s;
    while (e > s && isWsChar((unsigned char)data[e - 1])) --e;
    const size_t nextP = nl ? lineEnd + 1 : total;
    if (s == e || data[s] == '#') { pos = nextP; continue; }
    if (data[s] == '>') {
      row0HdrStart = pos;
      row0Start = nextP;
      found0 = true;
      break;
    }
    return false;
  }
  if (!found0) return false;

  const size_t remBytes = total - row0HdrStart;
  size_t maxT = maxParallelThreads();
  if (maxT > threads) maxT = threads;
  if (maxT <= 1 || remBytes < (size_t)512 * 1024) {
    out.recs.reserve(total / 256 + 16);
    if (!parseRawChunk(data, row0HdrStart, total, anyLetter, true, out.length, out.recs, out.arena)) return false;
    return !out.recs.empty();
  }

  // Find end of row 0 (start of second FASTA header).
  size_t row0End = total;
  for (size_t scan = row0Start; scan < total;) {
    const void* nl = std::memchr(data + scan, '\n', total - scan);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : total;
    size_t s = scan, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && isWsChar((unsigned char)data[s])) ++s;
    if (s < e && data[s] == '>') { row0End = scan; break; }
    scan = nl ? lineEnd + 1 : total;
  }
  if (!parseRawChunk(data, row0HdrStart, row0End, anyLetter, true, out.length, out.recs, out.arena) || out.recs.size() != 1) {
    return false;
  }
  if (row0End >= total) return true;

  std::vector<size_t> splits;
  splitFastaChunks(data, row0End, total, maxT, (size_t)256 * 1024, splits);
  const size_t nChunks = splits.size() > 1 ? splits.size() - 1 : 0;
  if (nChunks < 2) {
    out.recs.reserve(total / 256 + 16);
    if (!parseRawChunk(data, row0End, total, anyLetter, false, out.length, out.recs, out.arena)) return false;
    return !out.recs.empty();
  }

  struct ChunkRaw {
    std::vector<RawRec> recs;
    std::vector<char> arena;
    bool ok = true;
  };
  std::vector<ChunkRaw> chunks(nChunks);
  const int expectedLen = out.length;
  parallelFor(nChunks, 1, [&](size_t lo, size_t hi, size_t) {
    for (size_t c = lo; c < hi; ++c) {
      const size_t cStart = splits[c], cEnd = splits[c + 1];
      chunks[c].recs.reserve((cEnd - cStart) / std::max<size_t>(64, (size_t)expectedLen + 16) + 8);
      int expL = expectedLen;
      chunks[c].ok = parseRawChunk(data, cStart, cEnd, anyLetter, false, expL, chunks[c].recs, chunks[c].arena);
    }
  });

  size_t totalRecs = out.recs.size();
  size_t totalArena = out.arena.size();
  for (size_t c = 0; c < nChunks; ++c) {
    if (!chunks[c].ok) return false;
    totalRecs += chunks[c].recs.size();
    totalArena += chunks[c].arena.size();
  }
  out.recs.reserve(totalRecs);
  out.arena.reserve(totalArena);
  for (size_t c = 0; c < nChunks; ++c) {
    const size_t aOff = out.arena.size();
    if (!chunks[c].arena.empty()) {
      out.arena.insert(out.arena.end(), chunks[c].arena.begin(), chunks[c].arena.end());
    }
    for (auto& rc : chunks[c].recs) {
      if (rc.inArena) rc.rawOff += aOff;
      out.recs.push_back(rc);
    }
    std::vector<RawRec>().swap(chunks[c].recs);
    std::vector<char>().swap(chunks[c].arena);
  }
  return !out.recs.empty();
}

struct FlatRecSpan {
  size_t start = 0;
  size_t end = 0;
  uint8_t singleLine = 0;
};

// Pass-1 single-pass header validator & sequence span indexer (eliminates 2nd & 3rd memchr('\n') scans in Pass 2).
inline bool indexFlatChunkSpans(const char* data, size_t cStart, size_t cEnd,
                                std::vector<FlatRecSpan>& spans) {
  bool inRec = false;
  size_t rawRecStart = 0;
  size_t sStart = 0, sEnd = 0;
  uint8_t lineCount = 0;
  for (size_t p = cStart; p < cEnd;) {
    const void* nl = std::memchr(data + p, '\n', cEnd - p);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : cEnd;
    size_t s = p, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && isWsChar((unsigned char)data[s])) ++s;
    while (e > s && isWsChar((unsigned char)data[e - 1])) --e;
    const size_t nextP = nl ? lineEnd + 1 : cEnd;
    if (s < e && data[s] == '>') {
      if (inRec) {
        if (lineCount == 0) return false;
        spans.push_back(lineCount == 1 ? FlatRecSpan{sStart, sEnd, 1} : FlatRecSpan{rawRecStart, p, 0});
      }
      size_t ds = s + 1, de = e;
      while (ds < de && isWsChar((unsigned char)data[ds])) ++ds;
      while (de > ds && isWsChar((unsigned char)data[de - 1])) --de;
      if (ds == de) return false;
      rawRecStart = nextP;
      sStart = sEnd = 0;
      lineCount = 0;
      inRec = true;
    } else if (s < e && data[s] != '#') {
      if (!inRec) return false;
      if (lineCount == 0) { sStart = s; sEnd = e; lineCount = 1; }
      else { lineCount = 2; }
    }
    p = nextP;
  }
  if (inRec) {
    if (lineCount == 0) return false;
    spans.push_back(lineCount == 1 ? FlatRecSpan{sStart, sEnd, 1} : FlatRecSpan{rawRecStart, cEnd, 0});
  }
  return true;
}

inline bool decodeFlatSpanToDst(const char* data, const FlatRecSpan& sp, bool anyLetter,
                                int expectedLen, uint8_t* sqDst, uint8_t* dlDst, size_t baseCell,
                                std::vector<std::pair<size_t, int>>& delOverflow) {
  if (sp.singleLine) {
    int aligned = 0;
    int insertions = 0;
    if (!decodeA3mSpanToDst(data + sp.start, data + sp.end, anyLetter, false, expectedLen,
                            sqDst, dlDst, baseCell, delOverflow, aligned, insertions)) {
      return false;
    }
    return aligned == expectedLen;
  }
  return scanFlatRecordToDst(data, sp.start, sp.end, anyLetter, expectedLen, sqDst, dlDst, baseCell, delOverflow);
}

inline bool tryParseA3mFlat(const std::string& text, bool anyLetter, FlatA3m& out, size_t threads = 8) {
  out.seq.clear();
  out.del8.clear();
  out.delOverflow.clear();
  out.depth = 0;
  out.length = 0;
  const char* data = text.data();
  const size_t total = text.size();
  if (total == 0) return false;

  // Locate the first FASTA header and end of row 0.
  size_t pos = 0;
  size_t row0Start = 0;
  bool found0 = false;
  while (pos < total) {
    const void* nl = std::memchr(data + pos, '\n', total - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : total;
    size_t s = pos, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && isWsChar((unsigned char)data[s])) ++s;
    while (e > s && isWsChar((unsigned char)data[e - 1])) --e;
    pos = nl ? lineEnd + 1 : total;
    if (s == e || data[s] == '#') continue;
    if (data[s] == '>') {
      size_t ds = s + 1, de = e;
      while (ds < de && isWsChar((unsigned char)data[ds])) ++ds;
      while (de > ds && isWsChar((unsigned char)data[de - 1])) --de;
      if (ds == de) return false;
      row0Start = pos;
      found0 = true;
      break;
    }
    return false;
  }
  if (!found0) return false;

  // Find start of second header (end of row 0).
  size_t row0End = total;
  size_t scan = row0Start;
  while (scan < total) {
    const void* nl = std::memchr(data + scan, '\n', total - scan);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : total;
    size_t s = scan, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && isWsChar((unsigned char)data[s])) ++s;
    if (s < e && data[s] == '>') {
      row0End = scan;
      break;
    }
    scan = nl ? lineEnd + 1 : total;
  }

  int L = 0;
  if (!scanFlatRecordLines(data, row0Start, row0End, anyLetter, true, 0,
                           out.seq, out.del8, out.delOverflow, L)) {
    return false;
  }
  out.length = L;
  out.depth = 1;
  if (row0End >= total) return true;

  auto parseChunk = [&](size_t cStart, size_t cEnd,
                        RawByteBuf& cSeq, RawByteBuf& cDel,
                        std::vector<std::pair<size_t, int>>& cOv, int& cDepth) -> bool {
    cDepth = 0;
    std::vector<FlatRecSpan> spans;
    const size_t estRowBytes = std::max<size_t>((size_t)L + 12, row0End - row0Start);
    spans.reserve((cEnd - cStart) / estRowBytes + 8);
    if (!indexFlatChunkSpans(data, cStart, cEnd, spans)) return false;
    const size_t addDepth = spans.size();
    if (addDepth > (size_t)std::numeric_limits<int>::max() ||
        (L > 0 && addDepth > (std::numeric_limits<size_t>::max() - cSeq.size()) / (size_t)L)) {
      return false;
    }
    const size_t startCell = cSeq.size();
    const size_t newCells = startCell + addDepth * (size_t)L;
    cSeq.reserve(newCells);
    cDel.reserve(newCells);
    cSeq.setSize(newCells);
    cDel.setSize(newCells);
    uint8_t* sqBase = cSeq.data();
    uint8_t* dlBase = cDel.data();
    for (size_t i = 0; i < addDepth; ++i) {
      const size_t baseCell = startCell + i * (size_t)L;
      if (!decodeFlatSpanToDst(data, spans[i], anyLetter, L, sqBase + baseCell, dlBase + baseCell, baseCell, cOv)) {
        return false;
      }
    }
    cDepth = (int)addDepth;
    return true;
  };

  // Single-threaded direct scan for small MSAs or when caller runs multiple chains in parallel.
  const size_t remBytes = total - row0End;
  if (threads <= 1 || remBytes < (size_t)512 * 1024) {
    int extraDepth = 0;
    if (!parseChunk(row0End, total, out.seq, out.del8, out.delOverflow, extraDepth)) return false;
    if (extraDepth > std::numeric_limits<int>::max() - out.depth) return false;
    out.depth += extraDepth;
    return true;
  }

  // Parallel chunked parsing split on FASTA header lines.
  // Two-pass zero-double-copy: Pass 1 indexes record spans per chunk; Pass 2 decodes directly into pre-allocated final buffers.
  size_t maxT = maxParallelThreads();
  if (maxT > threads) maxT = threads;
  std::vector<size_t> splits;
  splitFastaChunks(data, row0End, total, maxT, (size_t)256 * 1024, splits);
  const size_t actualChunks = splits.size() > 1 ? splits.size() - 1 : 0;
  if (actualChunks < 2) {
    int extraDepth = 0;
    if (!parseChunk(row0End, total, out.seq, out.del8, out.delOverflow, extraDepth)) return false;
    if (extraDepth > std::numeric_limits<int>::max() - out.depth) return false;
    out.depth += extraDepth;
    return true;
  }

  struct ChunkMeta {
    std::vector<FlatRecSpan> spans;
    bool ok = true;
    std::vector<std::pair<size_t, int>> ov;
  };
  std::vector<ChunkMeta> chunks(actualChunks);
  const size_t estRowBytes = std::max<size_t>((size_t)L + 12, row0End - row0Start);
  parallelFor(actualChunks, 1, [&](size_t lo, size_t hi, size_t) {
    for (size_t c = lo; c < hi; ++c) {
      const size_t cStart = splits[c], cEnd = splits[c + 1];
      chunks[c].spans.reserve((cEnd - cStart) / estRowBytes + 8);
      chunks[c].ok = indexFlatChunkSpans(data, cStart, cEnd, chunks[c].spans);
    }
  });

  std::vector<size_t> rowOff(actualChunks, 0);
  size_t totalDepth = 1;
  for (size_t c = 0; c < actualChunks; ++c) {
    if (!chunks[c].ok) return false;
    rowOff[c] = totalDepth;
    totalDepth += chunks[c].spans.size();
  }
  if (totalDepth > (size_t)std::numeric_limits<int>::max() ||
      (L > 0 && totalDepth > std::numeric_limits<size_t>::max() / (size_t)L)) {
    return false;
  }
  const size_t totalCells = totalDepth * (size_t)L;
  out.seq.reserve(totalCells);
  out.del8.reserve(totalCells);
  out.seq.setSize(totalCells);
  out.del8.setSize(totalCells);
  uint8_t* seqBase = out.seq.data();
  uint8_t* delBase = out.del8.data();

  parallelFor(actualChunks, 1, [&](size_t lo, size_t hi, size_t) {
    for (size_t c = lo; c < hi; ++c) {
      const auto& sp = chunks[c].spans;
      auto& cov = chunks[c].ov;
      size_t curRow = rowOff[c];
      bool ok = true;
      for (size_t i = 0; i < sp.size(); ++i, ++curRow) {
        const size_t baseCell = curRow * (size_t)L;
        if (!decodeFlatSpanToDst(data, sp[i], anyLetter, L, seqBase + baseCell, delBase + baseCell, baseCell, cov)) {
          ok = false; break;
        }
      }
      chunks[c].ok = ok;
    }
  });

  for (size_t c = 0; c < actualChunks; ++c) {
    if (!chunks[c].ok) {
      out = FlatA3m{};
      return false;
    }
    if (!chunks[c].ov.empty()) {
      out.delOverflow.insert(out.delOverflow.end(), chunks[c].ov.begin(), chunks[c].ov.end());
    }
  }
  out.depth = (int)totalDepth;
  return true;
}

// Build a merged multi-chain FlatA3m directly from per-chain A3M texts (skipping intermediate merged A3M serialization
// AND intermediate per-chain FlatA3m copies by decoding every chain's spans straight into the final merged buffer).
inline bool buildMergedFlatA3m(const std::vector<const std::string*>& texts,
                               const std::vector<std::string>& fallbackSeqs,
                               bool anyLetter, FlatA3m& out) {
  out.seq.clear(); out.del8.clear(); out.delOverflow.clear();
  out.depth = 0; out.length = 0;
  const size_t nChains = fallbackSeqs.size();
  if (nChains == 0 || texts.size() != nChains) return false;

  struct ChainPlan {
    bool isFallback = false;
    int length = 0;
    int depth = 0;
    RawByteBuf row0Seq;
    RawByteBuf row0Del;
    std::vector<std::pair<size_t, int>> row0Ov;
    size_t row0End = 0;
    std::vector<size_t> splits;
    std::vector<std::vector<FlatRecSpan>> chunkSpans;
    std::vector<size_t> chunkRowOff;
  };
  std::vector<ChainPlan> plans(nChains);

  size_t totalBytes = 0;
  for (size_t c = 0; c < nChains; ++c) {
    if (texts[c] && !texts[c]->empty()) totalBytes += texts[c]->size();
  }
  size_t maxT = maxParallelThreads();

  struct IndexJob { size_t chain, chunk; };
  std::vector<IndexJob> idxJobs;

  for (size_t c = 0; c < nChains; ++c) {
    ChainPlan& cp = plans[c];
    if (!texts[c] || texts[c]->empty()) {
      cp.isFallback = true;
      const std::string& sq = fallbackSeqs[c];
      const size_t len = sq.size();
      if (len == 0 || len > (size_t)std::numeric_limits<int>::max()) return false;
      const auto& cls = anyLetter ? ANY_CLS_LUT : PROT_CLS_LUT;
      cp.length = (int)len;
      cp.depth = 1;
      cp.row0Seq.reserve(len); cp.row0Del.reserve(len);
      uint8_t* dst = cp.row0Seq.data();
      for (size_t k = 0; k < len; ++k) {
        const unsigned char ch = (unsigned char)sq[k];
        const uint8_t kind = cls[ch];
        if (kind == 0 && ch != '-') dst[k] = ch;
        else if (kind == 3) dst[k] = AMBIG_LUT[ch];
        else return false;
      }
      std::memset(cp.row0Del.data(), 0, len);
      cp.row0Seq.setSize(len); cp.row0Del.setSize(len);
      continue;
    }
    const std::string& txt = *texts[c];
    const char* data = txt.data();
    const size_t total = txt.size();
    size_t pos = 0, row0Start = 0;
    bool found0 = false;
    while (pos < total) {
      const void* nl = std::memchr(data + pos, '\n', total - pos);
      const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : total;
      size_t s = pos, e = lineEnd;
      if (e > s && data[e - 1] == '\r') --e;
      while (s < e && isWsChar((unsigned char)data[s])) ++s;
      while (e > s && isWsChar((unsigned char)data[e - 1])) --e;
      pos = nl ? lineEnd + 1 : total;
      if (s == e || data[s] == '#') continue;
      if (data[s] == '>') {
        size_t ds = s + 1, de = e;
        while (ds < de && isWsChar((unsigned char)data[ds])) ++ds;
        while (de > ds && isWsChar((unsigned char)data[de - 1])) --de;
        if (ds == de) return false;
        row0Start = pos;
        found0 = true;
        break;
      }
      return false;
    }
    if (!found0) return false;
    size_t row0End = total;
    for (size_t scan = row0Start; scan < total;) {
      const void* nl = std::memchr(data + scan, '\n', total - scan);
      const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : total;
      size_t s = scan, e = lineEnd;
      if (e > s && data[e - 1] == '\r') --e;
      while (s < e && isWsChar((unsigned char)data[s])) ++s;
      if (s < e && data[s] == '>') { row0End = scan; break; }
      scan = nl ? lineEnd + 1 : total;
    }
    int L = 0;
    if (!scanFlatRecordLines(data, row0Start, row0End, anyLetter, true, 0,
                             cp.row0Seq, cp.row0Del, cp.row0Ov, L)) {
      return false;
    }
    cp.length = L;
    cp.depth = 1;
    cp.row0End = row0End;
    if (row0End < total) {
      const size_t targetChunks = (totalBytes >= (size_t)512 * 1024 && maxT > 1) ? maxT : 1;
      splitFastaChunks(data, row0End, total, targetChunks, (size_t)256 * 1024, cp.splits);
      const size_t nCh = cp.splits.size() > 1 ? cp.splits.size() - 1 : 0;
      cp.chunkSpans.resize(nCh);
      cp.chunkRowOff.resize(nCh, 1);
      for (size_t k = 0; k < nCh; ++k) idxJobs.push_back({c, k});
    }
  }

  // Pass 1: flattened parallel span indexing across all chunks of all chains (zero nested parallelFor).
  std::vector<uint8_t> idxOk(idxJobs.size(), 1);
  auto runIdx = [&](size_t lo, size_t hi, size_t) {
    for (size_t j = lo; j < hi; ++j) {
      const size_t c = idxJobs[j].chain, k = idxJobs[j].chunk;
      const char* data = texts[c]->data();
      const size_t cStart = plans[c].splits[k], cEnd = plans[c].splits[k + 1];
      auto& sp = plans[c].chunkSpans[k];
      sp.reserve((cEnd - cStart) / std::max<size_t>(32, (size_t)plans[c].length + 12) + 8);
      if (!indexFlatChunkSpans(data, cStart, cEnd, sp)) idxOk[j] = 0;
    }
  };
  if (idxJobs.size() >= 2 && totalBytes >= (size_t)512 * 1024) parallelFor(idxJobs.size(), 1, runIdx);
  else runIdx(0, idxJobs.size(), 0);
  for (uint8_t ok : idxOk) if (!ok) return false;

  int maxDepth = 0;
  size_t totalLen = 0;
  std::vector<size_t> colOff(nChains, 0);
  for (size_t c = 0; c < nChains; ++c) {
    ChainPlan& cp = plans[c];
    size_t d = 1;
    for (size_t k = 0; k < cp.chunkSpans.size(); ++k) {
      cp.chunkRowOff[k] = d;
      d += cp.chunkSpans[k].size();
    }
    if (d > (size_t)std::numeric_limits<int>::max()) return false;
    cp.depth = (int)d;
    maxDepth = std::max(maxDepth, cp.depth);
    colOff[c] = totalLen;
    if ((size_t)cp.length > std::numeric_limits<size_t>::max() - totalLen) return false;
    totalLen += (size_t)cp.length;
  }
  if (totalLen > (size_t)std::numeric_limits<int>::max() ||
      (totalLen > 0 && (size_t)maxDepth > std::numeric_limits<size_t>::max() / totalLen)) {
    return false;
  }
  const size_t totalCells = (size_t)maxDepth * totalLen;
  out.depth = maxDepth;
  out.length = (int)totalLen;
  out.seq.reserve(totalCells);
  out.del8.reserve(totalCells);
  out.seq.setSize(totalCells);
  out.del8.setSize(totalCells);
  uint8_t* seqBase = out.seq.data();
  uint8_t* delBase = out.del8.data();

  // Write row 0 for every chain directly into out.
  for (size_t c = 0; c < nChains; ++c) {
    const size_t co = colOff[c], w = (size_t)plans[c].length;
    std::memcpy(seqBase + co, plans[c].row0Seq.data(), w);
    std::memcpy(delBase + co, plans[c].row0Del.data(), w);
    for (const auto& [cell, val] : plans[c].row0Ov) {
      out.delOverflow.emplace_back(co + cell, val);
    }
  }

  // Pass 2: decode every chain's chunks AND fill gap-padded tail rows directly into out in ONE parallel barrier.
  struct DecodeJob { size_t chain, chunk; bool isPad; };
  std::vector<DecodeJob> decJobs;
  decJobs.reserve(idxJobs.size() + nChains);
  for (const auto& ij : idxJobs) decJobs.push_back({ij.chain, ij.chunk, false});
  for (size_t c = 0; c < nChains; ++c) {
    if (plans[c].depth < maxDepth) decJobs.push_back({c, 0, true});
  }
  std::vector<uint8_t> decOk(decJobs.size(), 1);
  std::vector<std::vector<std::pair<size_t, int>>> decOv(decJobs.size());
  auto runDec = [&](size_t lo, size_t hi, size_t) {
    for (size_t j = lo; j < hi; ++j) {
      const size_t c = decJobs[j].chain;
      const size_t co = colOff[c];
      const int L = plans[c].length;
      if (decJobs[j].isPad) {
        for (int row = plans[c].depth; row < maxDepth; ++row) {
          const size_t off = (size_t)row * totalLen + co;
          std::memset(seqBase + off, '-', (size_t)L);
          std::memset(delBase + off, 0, (size_t)L);
        }
        continue;
      }
      const size_t k = decJobs[j].chunk;
      const char* data = texts[c]->data();
      const auto& sp = plans[c].chunkSpans[k];
      auto& cov = decOv[j];
      size_t row = plans[c].chunkRowOff[k];
      for (size_t i = 0; i < sp.size(); ++i, ++row) {
        const size_t baseCell = row * totalLen + co;
        if (!decodeFlatSpanToDst(data, sp[i], anyLetter, L, seqBase + baseCell, delBase + baseCell, baseCell, cov)) {
          decOk[j] = 0;
          break;
        }
      }
    }
  };
  if (decJobs.size() >= 2 && totalCells >= (size_t)512 * 1024) parallelFor(decJobs.size(), 1, runDec);
  else runDec(0, decJobs.size(), 0);

  for (size_t j = 0; j < decJobs.size(); ++j) {
    if (!decOk[j]) {
      out = FlatA3m{};
      return false;
    }
    if (!decOv[j].empty()) {
      out.delOverflow.insert(out.delOverflow.end(), decOv[j].begin(), decOv[j].end());
    }
  }
  if (!out.delOverflow.empty()) {
    std::sort(out.delOverflow.begin(), out.delOverflow.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
  }
  return true;
}

inline void decodeRawSliceToDst(std::string_view sv, int expectedLen,
                                uint8_t* sqDst, uint8_t* dlDst, size_t baseCell,
                                std::vector<std::pair<size_t, int>>& delOverflow) {
  int aligned = 0;
  int insertions = 0;
  const size_t ovSz = delOverflow.size();
  // RawA3m slices are already ambiguity-normalized & validated, so anyLetter=true preserves exact chars without re-mapping.
  if (decodeA3mSpanToDst(sv.data(), sv.data() + sv.size(), true, false, expectedLen,
                         sqDst, dlDst, baseCell, delOverflow, aligned, insertions)) {
    return;
  }
  delOverflow.resize(ovSz);
  // Exact fallback (for any non-standard caller passing arbitrary characters).
  const char* p = sv.data();
  const size_t n = sv.size();
  int col = 0;
  int ins = 0;
  size_t i = 0;
  while (i < n && col < expectedLen) {
    const unsigned char c = (unsigned char)p[i++];
    if ((unsigned)(c - 'a') < 26u) {
      ++ins;
      while (i < n && (unsigned)((unsigned char)p[i] - 'a') < 26u) { ++ins; ++i; }
      continue;
    }
    if (c == '.') continue;
    sqDst[col] = c;
    if (ins == 0) dlDst[col] = 0;
    else if (ins < 255) { dlDst[col] = (uint8_t)ins; ins = 0; }
    else { dlDst[col] = 255; delOverflow.emplace_back(baseCell + (size_t)col, ins); ins = 0; }
    ++col;
  }
}

inline void copyFlatRow(const FlatA3m& src, int srcRow, int from, int w,
                        uint8_t* dstSeq, uint8_t* dstDel, size_t dstBaseCell,
                        std::vector<std::pair<size_t, int>>& dstOv) {
  const size_t sOff = (size_t)srcRow * (size_t)src.length + (size_t)from;
  std::memcpy(dstSeq, src.seq.data() + sOff, (size_t)w);
  std::memcpy(dstDel, src.del8.data() + sOff, (size_t)w);
  if (src.hasOverflow()) {
    const size_t lo = sOff;
    const size_t hi = sOff + (size_t)w;
    auto it = std::lower_bound(src.delOverflow.begin(), src.delOverflow.end(), lo,
                               [](const std::pair<size_t, int>& kv, size_t v) { return kv.first < v; });
    for (; it != src.delOverflow.end() && it->first < hi; ++it) {
      dstOv.emplace_back(dstBaseCell + (it->first - lo), it->second);
    }
  }
}

inline int lookupOverflow(const std::vector<std::pair<size_t, int>>& ov, size_t idx) noexcept {
  auto it = std::lower_bound(ov.begin(), ov.end(), idx,
                             [](const std::pair<size_t, int>& kv, size_t v) { return kv.first < v; });
  return (it != ov.end() && it->first == idx) ? it->second : 255;
}
}  // namespace detail

// uniformFrom(seed): an LCG, exact in 64-bit integers as JavaScript's doubles are exact below 2^53
struct Uniform {
  uint64_t state;
  static uint64_t seedBits(double seed) {
    if (!std::isfinite(seed)) return 0;
    double t = std::fmod(std::trunc(seed), 4294967296.0);
    if (t < 0) t += 4294967296.0;
    return (uint64_t)t & 0xFFFFFFFFu;
  }
  explicit Uniform(double seed) : state(seedBits(seed)) {}
  double operator()() {
    state = (state * 1664525u + 1013904223u) & 0xFFFFFFFFu;
    return (double)(state + 1) / 4294967297.0;
  }
};

struct A3m {
  std::vector<std::string> descriptions, raw, sequences;
  std::vector<std::vector<int>> deletions;
  int depth = 0, length = 0;
};

inline A3m parseA3m(const std::string& text, bool anyLetter = false) {
  const auto& allowedCls = anyLetter ? detail::ANY_CLS_LUT : detail::PROT_CLS_LUT;
  auto parseReference = [&]() -> A3m {
    static const std::array<uint8_t, 256> RESIDUE = [] {
      std::array<uint8_t, 256> t{};
      for (char c : std::string("ACDEFGHIKLMNPQRSTVWYX-")) t[(unsigned char)c] = 1;
      return t;
    }();
    static const std::array<uint8_t, 256> ANY_RESIDUE = [] {
      std::array<uint8_t, 256> t{};
      for (int c = 'A'; c <= 'Z'; ++c) t[c] = 1;
      t[(unsigned char)'-'] = 1;
      return t;
    }();
    const auto& allowedTbl = anyLetter ? ANY_RESIDUE : RESIDUE;
    A3m a;
    int current = -1;
    const char* data = text.data();
    const size_t totalSize = text.size();
    for (size_t pos = 0; pos <= totalSize;) {
      const void* nl = pos < totalSize ? std::memchr(data + pos, '\n', totalSize - pos) : nullptr;
      size_t lineEnd = nl ? (size_t)((const char*)nl - data) : totalSize;
      size_t s = pos, e = lineEnd;
      if (e > s && data[e - 1] == '\r') --e;
      while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
      while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
      pos = lineEnd + 1;
      if (s == e || data[s] == '#') continue;
      if (data[s] == '>') {
        size_t ds = s + 1, de = e;
        while (ds < de && detail::isWsChar((unsigned char)data[ds])) ++ds;
        while (de > ds && detail::isWsChar((unsigned char)data[de - 1])) --de;
        if (ds == de) throw std::runtime_error("A3M contains an empty FASTA header");
        a.descriptions.emplace_back(data + ds, de - ds);
        a.raw.emplace_back();
        ++current;
        continue;
      }
      if (current < 0) throw std::runtime_error("A3M sequence data appears before the first FASTA header");
      for (size_t k = s; k < e; ++k)
        if (detail::isWsChar((unsigned char)data[k]))
          throw std::runtime_error("A3M sequence " + a.descriptions[current] + " contains whitespace");
      a.raw[current].append(data + s, e - s);
    }
    if (a.raw.empty()) throw std::runtime_error("A3M contains no sequences");
    a.sequences.reserve(a.raw.size());
    a.deletions.reserve(a.raw.size());
    for (size_t row = 0; row < a.raw.size(); ++row) {
      std::string& r = a.raw[row];
      if (r.empty()) throw std::runtime_error("A3M sequence " + a.descriptions[row] + " is empty");
      const size_t hint = row == 0 ? r.size() : a.sequences[0].size();
      std::string seq;
      std::vector<int> del;
      seq.reserve(hint);
      del.reserve(hint);
      int insertions = 0;
      const size_t rlen = r.size();
      char* rdata = r.data();
      for (size_t i = 0; i < rlen; ++i) {
        unsigned char c = (unsigned char)rdata[i];
        if (c >= 'a' && c <= 'z') { ++insertions; continue; }
        if (c == '.') continue;   // Stockholm/Infernal insertion-column gap marker
        if (!anyLetter) {   // a3m.js AMBIGUOUS: B, Z to the acid, U to cysteine, J, O to unknown (AF2's and AF3's maps)
          unsigned char to = detail::AMBIG_LUT[c];
          if (to) { c = to; rdata[i] = (char)to; }
        }
        if (c > 127 || !allowedTbl[c]) {
          throw std::runtime_error("A3M sequence " + a.descriptions[row] + " contains invalid residue \"" + std::string(1, (char)c) + "\"");
        }
        seq.push_back((char)c);
        del.push_back(insertions);
        insertions = 0;
      }
      a.sequences.push_back(std::move(seq));
      a.deletions.push_back(std::move(del));
    }
    a.length = (int)a.sequences[0].size();
    if (a.length == 0 || a.sequences[0].find('-') != std::string::npos)
      throw std::runtime_error("the first A3M sequence must be a non-empty, ungapped query");
    for (size_t row = 0; row < a.sequences.size(); ++row)
      if ((int)a.sequences[row].size() != a.length)
        throw std::runtime_error("A3M row " + a.descriptions[row] + " has aligned length " + std::to_string(a.sequences[row].size())
                                 + "; expected " + std::to_string(a.length));
    a.depth = (int)a.sequences.size();
    return a;
  };

  if (text.size() >= (size_t)256 * 1024) {
    detail::RawA3m raw;
    if (!detail::tryParseA3mRaw(text, anyLetter, raw, 8)) return parseReference();
    const int D = raw.depth();
    const int L = raw.length;
    A3m a;
    a.depth = D;
    a.length = L;
    a.descriptions.resize((size_t)D);
    a.raw.resize((size_t)D);
    a.sequences.resize((size_t)D);
    a.deletions.resize((size_t)D);
    detail::parallelFor((size_t)D, 256, [&](size_t lo, size_t hi, size_t) {
      std::vector<uint8_t> del8Buf((size_t)L);
      std::vector<std::pair<size_t, int>> localOv;
      for (size_t r = lo; r < hi; ++r) {
        const std::string_view dv = raw.desc((int)r);
        const std::string_view rv = raw.raw((int)r);
        a.descriptions[r].assign(dv.data(), dv.size());
        a.raw[r].assign(rv.data(), rv.size());
        a.sequences[r].resize((size_t)L);
        a.deletions[r].resize((size_t)L);
        localOv.clear();
        detail::decodeRawSliceToDst(rv, L, (uint8_t*)a.sequences[r].data(), del8Buf.data(), 0, localOv);
        int* dlDst = a.deletions[r].data();
        if (localOv.empty()) {
          int c = 0;
#if LF_MSA_SSE2
          const __m128i z = _mm_setzero_si128();
          for (; c + 16 <= L; c += 16) {
            const __m128i b = _mm_loadu_si128((const __m128i*)(del8Buf.data() + c));
            const __m128i lo16 = _mm_unpacklo_epi8(b, z);
            const __m128i hi16 = _mm_unpackhi_epi8(b, z);
            _mm_storeu_si128((__m128i*)(dlDst + c + 0), _mm_unpacklo_epi16(lo16, z));
            _mm_storeu_si128((__m128i*)(dlDst + c + 4), _mm_unpackhi_epi16(lo16, z));
            _mm_storeu_si128((__m128i*)(dlDst + c + 8), _mm_unpacklo_epi16(hi16, z));
            _mm_storeu_si128((__m128i*)(dlDst + c + 12), _mm_unpackhi_epi16(hi16, z));
          }
#endif
          for (; c < L; ++c) dlDst[c] = (int)del8Buf[(size_t)c];
        } else {
          for (int c = 0; c < L; ++c) {
            dlDst[c] = del8Buf[(size_t)c] < 255 ? (int)del8Buf[(size_t)c] : detail::lookupOverflow(localOv, (size_t)c);
          }
        }
      }
    });
    return a;
  }

  A3m a;
  const char* data = text.data();
  const size_t totalSize = text.size();
  const size_t estRows = totalSize / 256 + 16;
  a.descriptions.reserve(estRows);
  a.raw.reserve(estRows);
  a.sequences.reserve(estRows);
  a.deletions.reserve(estRows);
  int current = -1;
  int insertions = 0;
  size_t expectedLen = 0;
  auto finishRow = [&]() -> bool {
    if (current < 0) return true;
    const size_t slen = a.sequences[current].size();
    if (a.raw[current].empty() || slen == 0) return false;
    if (current == 0) {
      expectedLen = slen;
      a.length = (int)slen;
    } else if (slen != expectedLen) {
      return false;
    }
    return true;
  };
  for (size_t pos = 0; pos <= totalSize;) {
    const void* nl = pos < totalSize ? std::memchr(data + pos, '\n', totalSize - pos) : nullptr;
    size_t lineEnd = nl ? (size_t)((const char*)nl - data) : totalSize;
    size_t s = pos, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
    while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
    pos = lineEnd + 1;
    if (s == e || data[s] == '#') continue;
    if (data[s] == '>') {
      if (!finishRow()) return parseReference();
      size_t ds = s + 1, de = e;
      while (ds < de && detail::isWsChar((unsigned char)data[ds])) ++ds;
      while (de > ds && detail::isWsChar((unsigned char)data[de - 1])) --de;
      if (ds == de) return parseReference();
      a.descriptions.emplace_back(data + ds, de - ds);
      a.raw.emplace_back();
      a.sequences.emplace_back();
      a.deletions.emplace_back();
      ++current;
      insertions = 0;
      const size_t hint = current == 0 ? (e - s) : expectedLen;
      a.sequences[current].reserve(hint);
      a.deletions[current].reserve(hint);
      continue;
    }
    if (current < 0) return parseReference();
    std::string& raw = a.raw[current];
    std::string& seq = a.sequences[current];
    std::vector<int>& del = a.deletions[current];
    const size_t rawOff = raw.size();
    const size_t lineLen = e - s;
    raw.append(data + s, lineLen);
    char* rptr = raw.data() + rawOff;
    const size_t oldSz = seq.size();
    seq.resize(oldSz + lineLen);
    del.resize(oldSz + lineLen, 0);
    char* sq = seq.data() + oldSz;
    int* dl = del.data() + oldSz;
    size_t outW = 0;
    const char* p = data + s;
    const char* pe = data + e;
    while (p < pe) {
      const char* runEnd = detail::scanValidAlignedRun(p, pe, anyLetter);
      const size_t runLen = (size_t)(runEnd - p);
      if (runLen > 0) {
        if (current == 0 && std::memchr(p, '-', runLen) != nullptr) return parseReference();
        std::memcpy(sq + outW, p, runLen);
        if (insertions > 0) {
          dl[outW] = insertions;
          insertions = 0;
        }
        outW += runLen;
        p = runEnd;
        if (p == pe) break;
      }
      const unsigned char c = (unsigned char)*p;
      const uint8_t kind = allowedCls[c];
      if (kind == 2) {
        ++insertions;
        ++p;
        while (p < pe && (unsigned char)*p >= 'a' && (unsigned char)*p <= 'z') {
          ++insertions;
          ++p;
        }
      } else if (kind == 3) {
        const char to = (char)detail::AMBIG_LUT[c];
        rptr[(size_t)(p - (data + s))] = to;
        sq[outW] = to;
        dl[outW] = insertions;
        insertions = 0;
        ++outW;
        ++p;
      } else if (kind == 4) {
        ++p;
      } else {
        return parseReference();
      }
    }
    seq.resize(oldSz + outW);
    del.resize(oldSz + outW);
  }
  if (!finishRow() || a.raw.empty()) return parseReference();
  a.depth = (int)a.sequences.size();
  return a;
}

inline bool a3mQueryMatches(const std::string& text, const std::string& query, bool anyLetter = false) {
  // Fast zero-allocation streaming validation matching parseA3m(text, anyLetter) on every valid record;
  // any syntax/character/length anomaly delegates to parseA3m so error precedence and messages stay identical.
  const auto& allowedCls = anyLetter ? detail::ANY_CLS_LUT : detail::PROT_CLS_LUT;
  const char* data = text.data();
  const size_t totalSize = text.size();

  // Locate and decode row 0 first (gives exact expectedLen + firstSeq).
  size_t pos = 0;
  bool found0 = false;
  while (pos < totalSize) {
    const void* nl = std::memchr(data + pos, '\n', totalSize - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : totalSize;
    size_t s = pos, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
    while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
    pos = nl ? lineEnd + 1 : totalSize;
    if (s == e || data[s] == '#') continue;
    if (data[s] == '>') {
      size_t ds = s + 1, de = e;
      while (ds < de && detail::isWsChar((unsigned char)data[ds])) ++ds;
      while (de > ds && detail::isWsChar((unsigned char)data[de - 1])) --de;
      if (ds == de) { found0 = false; break; }
      found0 = true;
      break;
    }
    found0 = false;
    break;
  }

  std::string firstSeq;
  size_t row0End = totalSize;
  bool ok = found0;
  if (ok) {
    size_t curRawLen = 0;
    while (pos < totalSize) {
      const void* nl = std::memchr(data + pos, '\n', totalSize - pos);
      const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : totalSize;
      size_t s = pos, e = lineEnd;
      if (e > s && data[e - 1] == '\r') --e;
      while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
      while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
      if (s < e && data[s] == '>') { row0End = pos; break; }
      pos = nl ? lineEnd + 1 : totalSize;
      if (s == e || data[s] == '#') continue;
      const size_t lineLen = e - s;
      curRawLen += lineLen;
      if (firstSeq.empty()) firstSeq.reserve(lineLen);
      const char* p = data + s;
      const char* pe = data + e;
      while (p < pe) {
        const char* runEnd = detail::scanValidAlignedRun(p, pe, anyLetter);
        const size_t runLen = (size_t)(runEnd - p);
        if (runLen > 0) {
          if (std::memchr(p, '-', runLen) != nullptr) { ok = false; break; }
          firstSeq.append(p, runLen);
          p = runEnd;
          if (p == pe) break;
        }
        const unsigned char c = (unsigned char)*p;
        const uint8_t kind = allowedCls[c];
        if (kind == 2) {
          ++p;
          while (p < pe && (unsigned char)*p >= 'a' && (unsigned char)*p <= 'z') ++p;
        } else if (kind == 3) {
          firstSeq.push_back((char)detail::AMBIG_LUT[c]);
          ++p;
        } else if (kind == 4) {
          ++p;
        } else {
          ok = false;
          break;
        }
      }
      if (!ok) break;
    }
    if (curRawLen == 0 || firstSeq.empty()) ok = false;
  }

  // Validate rows 1..N-1 using insertion-tolerant scanRawLineStats (parallelized over chunks when large).
  if (ok && row0End < totalSize) {
    const size_t expectedLen = firstSeq.size();
    auto validateChunk = [&](size_t cStart, size_t cEnd) -> bool {
      bool inRec = false;
      size_t curRawLen = 0;
      size_t curAlignedLen = 0;
      for (size_t p = cStart; p < cEnd;) {
        const void* nl = std::memchr(data + p, '\n', cEnd - p);
        const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : cEnd;
        size_t s = p, e = lineEnd;
        if (e > s && data[e - 1] == '\r') --e;
        while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
        while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
        p = nl ? lineEnd + 1 : cEnd;
        if (s == e || data[s] == '#') continue;
        if (data[s] == '>') {
          if (inRec && (curRawLen == 0 || curAlignedLen != expectedLen)) return false;
          size_t ds = s + 1, de = e;
          while (ds < de && detail::isWsChar((unsigned char)data[ds])) ++ds;
          while (de > ds && detail::isWsChar((unsigned char)data[de - 1])) --de;
          if (ds == de) return false;
          inRec = true;
          curRawLen = 0;
          curAlignedLen = 0;
          continue;
        }
        if (!inRec) return false;
        int lineAligned = 0;
        bool lineAmbig = false;
        if (!detail::scanRawLineStats(data + s, data + e, anyLetter, false, lineAligned, lineAmbig, false)) return false;
        curRawLen += (e - s);
        curAlignedLen += (size_t)lineAligned;
      }
      return !inRec || (curRawLen > 0 && curAlignedLen == expectedLen);
    };

    const size_t remBytes = totalSize - row0End;
    const size_t maxT = detail::ParallelPool::inWorker() ? size_t(1) : detail::maxParallelThreads();
    if (remBytes >= (size_t)512 * 1024 && maxT > 1) {
      std::vector<size_t> splits;
      detail::splitFastaChunks(data, row0End, totalSize, maxT, (size_t)256 * 1024, splits);
      const size_t nChunks = splits.size() > 1 ? splits.size() - 1 : 0;
      if (nChunks >= 2) {
        std::vector<uint8_t> chunkOk(nChunks, 1);
        detail::parallelFor(nChunks, 1, [&](size_t lo, size_t hi, size_t) {
          for (size_t c = lo; c < hi; ++c) {
            chunkOk[c] = validateChunk(splits[c], splits[c + 1]) ? 1 : 0;
          }
        });
        for (uint8_t v : chunkOk) if (!v) { ok = false; break; }
      } else {
        ok = validateChunk(row0End, totalSize);
      }
    } else {
      ok = validateChunk(row0End, totalSize);
    }
  }

  if (!ok) {
    const auto parsed = parseA3m(text, anyLetter);
    // Use the same ambiguity normalization as the consuming parser; RNA U must stay U.
    return parsed.sequences[0] == parseA3m(">query\n" + query + "\n", anyLetter).sequences[0];
  }
  // Use the same ambiguity normalization as the consuming parser; RNA U must stay U.
  return firstSeq == parseA3m(">query\n" + query + "\n", anyLetter).sequences[0];
}

inline void validateA3mQuery(const std::string& text, const std::string& query, bool anyLetter = false) {
  if (!a3mQueryMatches(text, query, anyLetter))
    throw std::runtime_error("MSA query is not its sequence");
}

// A trailing insertion (or Stockholm insertion-column gap '.') would count toward the next chain's first column.
inline void trimTrailingInsertions(std::string& row) {
  while (!row.empty() && ((row.back() >= 'a' && row.back() <= 'z') || row.back() == '.')) row.pop_back();
}

namespace detail {
// Parse multiple chain A3M texts into RawA3m with full multi-core utilization (zero nested parallelFor).
inline void parseRawChainsParallel(const std::vector<std::string>& texts, bool anyLetter,
                                   std::vector<RawA3m>& al, std::vector<uint8_t>& ok) {
  const size_t nChains = texts.size();
  al.resize(nChains);
  ok.assign(nChains, 0);
  size_t totalInputBytes = 0;
  size_t maxSingleBytes = 0;
  for (size_t c = 0; c < nChains; ++c) {
    totalInputBytes += texts[c].size();
    if (texts[c].size() > maxSingleBytes) maxSingleBytes = texts[c].size();
  }
  if (nChains >= 4 && totalInputBytes >= (size_t)1024 * 1024 && maxSingleBytes < (size_t)8 * 1024 * 1024) {
    parallelFor(nChains, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t c = lo; c < hi; ++c) ok[c] = tryParseA3mRaw(texts[c], anyLetter, al[c], 1) ? 1 : 0;
    });
  } else {
    for (size_t c = 0; c < nChains; ++c) ok[c] = tryParseA3mRaw(texts[c], anyLetter, al[c], 8) ? 1 : 0;
  }
}

inline uint64_t packPrefix64(std::string_view sv) noexcept {
  uint8_t b[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const size_t n = std::min<size_t>(sv.size(), 8);
  if (n > 0) std::memcpy(b, sv.data(), n);
  return ((uint64_t)b[0] << 56) | ((uint64_t)b[1] << 48) | ((uint64_t)b[2] << 40) | ((uint64_t)b[3] << 32) |
         ((uint64_t)b[4] << 24) | ((uint64_t)b[5] << 16) | ((uint64_t)b[6] << 8)  | (uint64_t)b[7];
}

inline bool packedSvLess(uint64_t pa, std::string_view sa, uint64_t pb, std::string_view sb) noexcept {
  if (pa != pb) return pa < pb;
  if (sa.size() <= 8 && sb.size() <= 8) return sa.size() < sb.size();
  return sa < sb;
}
}  // namespace detail

// mergeRowAlignedChainA3ms: each chain's rows side by side, row k beside row k, a short one padded with gaps
inline std::string mergeRowAlignedChainA3ms(const std::vector<std::string>& texts, bool anyLetter = false) {
  if (texts.empty()) throw std::runtime_error("at least one chain A3M is required");
  const size_t nChains = texts.size();
  std::vector<detail::RawA3m> al;
  std::vector<uint8_t> ok;
  detail::parseRawChainsParallel(texts, anyLetter, al, ok);
  for (size_t c = 0; c < nChains; ++c) {
    if (!ok[c]) (void)parseA3m(texts[c], anyLetter);  // throws exact baseline error
  }
  int depth = 0;
  std::vector<std::string> chainPrefix(nChains);
  std::vector<int> depths(nChains), lengths(nChains);
  for (size_t c = 0; c < nChains; ++c) {
    depths[c] = al[c].depth();
    lengths[c] = al[c].length;
    depth = std::max(depth, depths[c]);
    chainPrefix[c] = (c ? " " : "") + std::to_string(c + 1) + ":";
  }
  // Exact output size computation for single-allocation assembly (no zero-fill double write).
  std::vector<size_t> rowOff((size_t)depth + 1, 0);
  size_t totalBytes = 0;
  for (int row = 0; row < depth; ++row) {
    rowOff[(size_t)row] = totalBytes;
    size_t sz = (row == 0) ? 8 : 3;  // ">query\n" + "\n" or ">" + "\n" + "\n"
    if (row > 0) {
      for (size_t c = 0; c < nChains; ++c) {
        sz += chainPrefix[c].size();
        sz += (row < depths[c]) ? al[c].recs[row].descLen : 1;
      }
    }
    for (size_t c = 0; c < nChains; ++c) {
      if (row < depths[c]) {
        const auto& rc = al[c].recs[row];
        sz += (c + 1 < nChains) ? rc.trimLen : rc.rawLen;
      } else {
        sz += (size_t)lengths[c];
      }
    }
    totalBytes += sz;
  }
  rowOff[(size_t)depth] = totalBytes;
  std::string out;
  if (totalBytes >= (size_t)512 * 1024 && depth >= 256) {
    out.resize(totalBytes);
    char* dstBase = out.data();
    detail::parallelFor((size_t)depth, 256, [&](size_t lo, size_t hi, size_t) {
      for (size_t ru = lo; ru < hi; ++ru) {
        const int row = (int)ru;
        char* dst = dstBase + rowOff[ru];
        if (row == 0) {
          std::memcpy(dst, ">query\n", 7);
          dst += 7;
        } else {
          *dst++ = '>';
          for (size_t c = 0; c < nChains; ++c) {
            const auto& cp = chainPrefix[c];
            std::memcpy(dst, cp.data(), cp.size());
            dst += cp.size();
            if (row < depths[c]) {
              const std::string_view dv = al[c].desc(row);
              std::memcpy(dst, dv.data(), dv.size());
              dst += dv.size();
            } else {
              *dst++ = '-';
            }
          }
          *dst++ = '\n';
        }
        for (size_t c = 0; c < nChains; ++c) {
          if (row < depths[c]) {
            const std::string_view sv = (c + 1 < nChains) ? al[c].rawTrimmed(row) : al[c].raw(row);
            std::memcpy(dst, sv.data(), sv.size());
            dst += sv.size();
          } else {
            std::memset(dst, '-', (size_t)lengths[c]);
            dst += lengths[c];
          }
        }
        *dst++ = '\n';
      }
    });
    return out;
  }
  out.reserve(totalBytes);
  for (int row = 0; row < depth; ++row) {
    if (row == 0) {
      out.append(">query\n", 7);
    } else {
      out.push_back('>');
      for (size_t c = 0; c < nChains; ++c) {
        out.append(chainPrefix[c]);
        if (row < depths[c]) {
          out.append(al[c].desc(row));
        } else {
          out.push_back('-');
        }
      }
      out.push_back('\n');
    }
    for (size_t c = 0; c < nChains; ++c) {
      if (row < depths[c]) {
        const std::string_view sv = (c + 1 < nChains) ? al[c].rawTrimmed(row) : al[c].raw(row);
        out.append(sv);
      } else {
        out.append((size_t)lengths[c], '-');
      }
    }
    out.push_back('\n');
  }
  return out;
}

// chains.js uniprotSpecies: AF3's ExtractSpeciesIds - `sp|ID|NAME_SPECIES` / `tr|...`, "" for anything else
inline std::string_view uniprotSpeciesView(std::string_view description) noexcept {
  const char* const data = description.data();
  size_t a = 0, b = description.size();
  while (a < b && detail::isWsChar((unsigned char)data[a])) ++a;
  while (b > a && detail::isWsChar((unsigned char)data[b - 1])) --b;
  if (b - a < 3) return {};
  const char* const p = data + a;
  size_t n = b - a;
  if (const void* sp = std::memchr(p, ' ', n)) n = (size_t)((const char*)sp - p);
  if (n < 3 || !((p[0] == 's' && p[1] == 'p' && p[2] == '|') || (p[0] == 't' && p[1] == 'r' && p[2] == '|'))) return {};
  // Single pass over p[3..n): find second '|' (no '-' in f1, no third '|'), then first '_', stopping at next '_' or '/'.
  size_t b2 = 3;
  while (b2 < n && p[b2] != '|') {
    if (p[b2] == '-') return {};
    ++b2;
  }
  if (b2 >= n) return {};
  size_t u1 = n;
  size_t spEnd = n;
  for (size_t k = b2 + 1; k < n; ++k) {
    const char ch = p[k];
    if (ch == '|') return {};
    if (u1 == n) {
      if (ch == '_') u1 = k;
    } else if (spEnd == n && (ch == '_' || ch == '/')) {
      spEnd = k;
    }
  }
  if (u1 == n) return {};
  return std::string_view(p + u1 + 1, spEnd - (u1 + 1));
}
inline std::string uniprotSpecies(const std::string& description) {
  return std::string(uniprotSpeciesView(description));
}

namespace detail {
// Zero-alloc flat CSR + packed-prefix species selector shared by pairA3msBySpecies and pairA3msBySpeciesFlat.
// Preserves exact chain-by-chain sorted Map insertion order, per-species hit order, and stable_sort tie-breaking.
inline bool selectSpeciesPairsFlat(const std::vector<RawA3m>& al, const std::vector<bool>& pairable,
                                   std::vector<int>& selectedFlat, size_t& selectedRows) {
  const int maxHits = 600, maxRows = 8192;
  const size_t nChains = al.size();

  struct ChainSpEntry {
    uint64_t hash = 0;
    uint64_t prefix = 0;
    std::string_view sv;
    uint32_t count = 0;
    uint32_t off = 0;
  };
  struct ChainSpData {
    std::vector<ChainSpEntry> entries;
    std::vector<uint32_t> sortedLids;
    std::vector<int> csrRows;
    bool hasAny = false;
  };
  std::vector<ChainSpData> chainSp(nChains);

  auto buildChainSpecies = [&](size_t c) {
    if (!pairable.empty() && !pairable[c]) return;
    const int d = al[c].depth();
    if (d <= 1) return;
    auto& cd = chainSp[c];
    struct Hit { uint32_t lid; int row; };
    std::vector<Hit> hits;
    hits.reserve((size_t)(d - 1));

    struct Slot { uint64_t hash = 0; uint32_t lid = UINT32_MAX; };
    size_t cap = nextPow2((size_t)(d - 1) * 2 + 16);
    std::vector<Slot> slots(cap);
    size_t mask = cap - 1;
    cd.entries.reserve((size_t)(d - 1) / 2 + 16);

    for (int row = 1; row < d; ++row) {
      const std::string_view sp = uniprotSpeciesView(al[c].desc(row));
      if (sp.empty()) continue;
      if ((cd.entries.size() + 1) * 2 > slots.size()) {
        std::vector<Slot> old = std::move(slots);
        slots.assign(old.size() * 2, Slot{});
        mask = slots.size() - 1;
        for (const auto& s : old) {
          if (s.lid == UINT32_MAX) continue;
          size_t idx = (size_t)s.hash & mask;
          while (slots[idx].lid != UINT32_MAX) idx = (idx + 1) & mask;
          slots[idx] = s;
        }
      }
      const uint64_t h = hashBytes(sp.data(), sp.size());
      const uint64_t pref = packPrefix64(sp);
      size_t idx = (size_t)h & mask;
      uint32_t lid = UINT32_MAX;
      for (;;) {
        Slot& s = slots[idx];
        if (s.lid == UINT32_MAX) {
          lid = (uint32_t)cd.entries.size();
          cd.entries.push_back(ChainSpEntry{h, pref, sp, 1, 0});
          s.hash = h;
          s.lid = lid;
          break;
        }
        if (s.hash == h) {
          auto& e = cd.entries[s.lid];
          if (e.prefix == pref && e.sv.size() == sp.size() &&
              (sp.size() <= 8 || std::memcmp(e.sv.data(), sp.data(), sp.size()) == 0)) {
            ++e.count;
            lid = s.lid;
            break;
          }
        }
        idx = (idx + 1) & mask;
      }
      hits.push_back({lid, row});
    }
    if (hits.empty()) return;
    cd.hasAny = true;
    std::vector<Slot>().swap(slots);

    const size_t nU = cd.entries.size();
    std::vector<uint32_t> cursor(nU);
    uint32_t sum = 0;
    for (size_t i = 0; i < nU; ++i) {
      cd.entries[i].off = sum;
      cursor[i] = sum;
      sum += cd.entries[i].count;
    }
    cd.csrRows.resize(sum);
    for (const auto& ht : hits) cd.csrRows[cursor[ht.lid]++] = ht.row;
    std::vector<Hit>().swap(hits);
    std::vector<uint32_t>().swap(cursor);

    cd.sortedLids.resize(nU);
    for (size_t i = 0; i < nU; ++i) cd.sortedLids[i] = (uint32_t)i;
    // The last chain never introduces new species into `order` (species present in only 1 chain are excluded),
    // so sorting its local species list is unnecessary.
    if (c + 1 < nChains) {
      std::sort(cd.sortedLids.begin(), cd.sortedLids.end(), [&](uint32_t a, uint32_t b) {
        const auto& ea = cd.entries[a];
        const auto& eb = cd.entries[b];
        return packedSvLess(ea.prefix, ea.sv, eb.prefix, eb.sv);
      });
    }
  };

  size_t totalRows = 0;
  for (size_t c = 0; c < nChains; ++c) totalRows += (size_t)al[c].depth();
  if (nChains >= 2 && totalRows >= 2048) {
    parallelFor(nChains, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t c = lo; c < hi; ++c) buildChainSpecies(c);
    });
  } else {
    for (size_t c = 0; c < nChains; ++c) buildChainSpecies(c);
  }

  bool any = false;
  size_t sumUnique = 0;
  for (size_t c = 0; c < nChains; ++c) {
    if (chainSp[c].hasAny) any = true;
    if (c + 1 < nChains) sumUnique += chainSp[c].entries.size();
  }
  if (!any) return false;

  // Global flat species table: chain-by-chain sorted order (identical to JS Map insertion order).
  struct GlobalSp {
    uint64_t hash = 0;
    uint64_t prefix = 0;
    std::string_view sv;
    int chainsCount = 0;
    int minHits = 0;
  };
  struct GSlot { uint64_t hash = 0; uint32_t gid = UINT32_MAX; };
  const size_t gCap = nextPow2(sumUnique * 2 + 16);
  std::vector<GSlot> gSlots(gCap);
  const size_t gMask = gCap - 1;
  std::vector<GlobalSp> globalSp;
  globalSp.reserve(sumUnique + 16);
  // Flat per-(gid, chain) CSR offset table (UINT32_MAX = chain lacks this species).
  std::vector<uint32_t> chainOff;
  chainOff.reserve((sumUnique + 16) * nChains);

  for (size_t c = 0; c < nChains; ++c) {
    const auto& cd = chainSp[c];
    // chain by chain, each chain's species sorted (the JS Map's insertion order)
    if (cd.sortedLids.empty()) continue;
    const bool lastChain = (c + 1 == nChains);
    const size_t nS = cd.sortedLids.size();
    for (size_t i = 0; i < nS; ++i) {
      if (i + 16 < nS) {
        const uint64_t nh = cd.entries[cd.sortedLids[i + 16]].hash;
        prefetchRead(&gSlots[(size_t)nh & gMask]);
      }
      const auto& e = cd.entries[cd.sortedLids[i]];
      size_t idx = (size_t)e.hash & gMask;
      uint32_t gid = UINT32_MAX;
      for (;;) {
        GSlot& s = gSlots[idx];
        if (s.gid == UINT32_MAX) {
          if (!lastChain) {
            gid = (uint32_t)globalSp.size();
            globalSp.push_back(GlobalSp{e.hash, e.prefix, e.sv, 0, maxHits});
            chainOff.resize(chainOff.size() + nChains, UINT32_MAX);
            s.hash = e.hash;
            s.gid = gid;
          }
          break;
        }
        if (s.hash == e.hash) {
          const auto& g = globalSp[s.gid];
          if (g.prefix == e.prefix && g.sv.size() == e.sv.size() &&
              (e.sv.size() <= 8 || std::memcmp(g.sv.data(), e.sv.data(), e.sv.size()) == 0)) {
            gid = s.gid;
            break;
          }
        }
        idx = (idx + 1) & gMask;
      }
      if (gid == UINT32_MAX) continue;
      auto& g = globalSp[gid];
      g.chainsCount += 1;
      if ((int)e.count < g.minHits) g.minHits = (int)e.count;
      chainOff[(size_t)gid * nChains + c] = e.off;
    }
  }
  std::vector<GSlot>().swap(gSlots);

  std::vector<std::vector<uint32_t>> byCount(nChains + 1);
  for (uint32_t gid = 0; gid < (uint32_t)globalSp.size(); ++gid) {
    const int cc = globalSp[gid].chainsCount;
    if (cc > 1) byCount[(size_t)cc].push_back(gid);
  }

  selectedFlat.assign(nChains, 0);  // row-major: selectedRows * nChains
  selectedRows = 1;
  selectedFlat.reserve((size_t)maxRows * nChains);
  std::vector<const int*> ptrs(nChains, nullptr);
  std::vector<int> blockFlat;
  std::vector<double> key;
  std::vector<int> at;
  int seen = 0;
  for (size_t cnt = nChains; cnt >= 2; --cnt) {
    const auto& list = byCount[cnt];
    if (list.empty()) continue;
    blockFlat.clear();
    key.clear();
    for (uint32_t gid : list) {
      const int mh = globalSp[gid].minHits;
      const uint32_t* offs = chainOff.data() + (size_t)gid * nChains;
      for (size_t c = 0; c < nChains; ++c) {
        const uint32_t off = offs[c];
        ptrs[c] = (off != UINT32_MAX) ? (chainSp[c].csrRows.data() + off) : nullptr;
      }
      for (int k = 0; k < mh; ++k) {
        double p = 1.0;
        for (size_t c = 0; c < nChains; ++c) {
          const int rIdx = ptrs[c] ? ptrs[c][k] : -1;
          blockFlat.push_back(rIdx);
          p *= (double)std::abs(rIdx);
        }
        key.push_back(p);
      }
    }
    const size_t nBlock = key.size();
    at.resize(nBlock);
    for (size_t i = 0; i < nBlock; ++i) at[i] = (int)i;
    std::stable_sort(at.begin(), at.end(), [&](int a, int b) { return key[(size_t)a] < key[(size_t)b]; });
    for (int i : at) {
      const int* src = blockFlat.data() + (size_t)i * nChains;
      selectedFlat.insert(selectedFlat.end(), src, src + nChains);
      ++selectedRows;
    }
    seen += (int)nBlock;
    if (seen >= maxRows) break;
  }
  if ((int)selectedRows > maxRows) {
    selectedRows = (size_t)maxRows;
    selectedFlat.resize(selectedRows * nChains);
  }
  return true;
}

inline bool hasUppercaseAscii(std::string_view sv) noexcept {
  const char* p = sv.data();
  const size_t n = sv.size();
  size_t i = 0;
#if LF_MSA_SSE2
  const __m128i loA = _mm_set1_epi8('A' - 1);
  const __m128i hiZ = _mm_set1_epi8('Z' + 1);
  for (; i + 16 <= n; i += 16) {
    const __m128i v = _mm_loadu_si128((const __m128i*)(p + i));
    if (_mm_movemask_epi8(_mm_and_si128(_mm_cmpgt_epi8(v, loA), _mm_cmpgt_epi8(hiZ, v))) != 0) return true;
  }
#endif
  for (; i < n; ++i) if ((unsigned)((unsigned char)p[i] - 'A') < 26u) return true;
  return false;
}
}  // namespace detail

// chains.js pairA3msBySpecies: AF3's create_paired_features over per-chain paired A3Ms; empty (no value) when no
// chain names a species. `picked` gets each paired row's record in every chain (-1: none)
inline bool pairA3msBySpecies(const std::vector<std::string>& texts, bool anyLetter, const std::vector<bool>& pairable,
                              std::string& out, std::vector<std::vector<int>>* picked = nullptr) {
  const size_t nChains = texts.size();
  std::vector<detail::RawA3m> al;
  std::vector<uint8_t> ok;
  detail::parseRawChainsParallel(texts, anyLetter, al, ok);
  for (size_t c = 0; c < nChains; ++c) {
    if (!ok[c]) (void)parseA3m(texts[c], anyLetter);
  }
  // Single-pass species grouping with flat row-index storage (zero per-row vector allocations).
  std::vector<int> selectedFlat;
  size_t selectedRows = 0;
  if (!detail::selectSpeciesPairsFlat(al, pairable, selectedFlat, selectedRows)) return false;

  std::vector<std::string> chainPrefix(nChains);
  std::vector<int> lengths(nChains);
  for (size_t c = 0; c < nChains; ++c) {
    lengths[c] = al[c].length;
    chainPrefix[c] = (c ? " " : "") + std::to_string(c + 1) + ":";
  }
  // Exact pass for upper-case filtering & single pre-sized output buffer.
  std::vector<size_t> keptIdx;
  keptIdx.reserve(selectedRows);
  std::vector<size_t> keptOff;
  keptOff.reserve(selectedRows + 1);
  size_t totalBytes = 0;
  bool first = true;
  for (size_t r = 0; r < selectedRows; ++r) {
    const int* row = selectedFlat.data() + r * nChains;
    bool hasUpper = false;
    size_t rowSeqBytes = 0;
    size_t rowHdrBytes = first ? 7 : 2;  // ">query\n" or ">\n"
    for (size_t c = 0; c < nChains; ++c) {
      const bool last = (c + 1 == nChains);
      if (row[c] < 0) {
        rowSeqBytes += (size_t)lengths[c];
        if (!first) rowHdrBytes += chainPrefix[c].size() + 1;
      } else {
        const std::string_view sv = last ? al[c].raw(row[c]) : al[c].rawTrimmed(row[c]);
        rowSeqBytes += sv.size();
        if (!first) {
          rowHdrBytes += chainPrefix[c].size() + al[c].recs[row[c]].descLen;
          if (!hasUpper && detail::hasUppercaseAscii(sv)) hasUpper = true;
        }
      }
    }
    if (!first && !hasUpper) continue;
    keptIdx.push_back(r);
    keptOff.push_back(totalBytes);
    totalBytes += rowHdrBytes + rowSeqBytes + 1;
    first = false;
  }
  const size_t nKept = keptIdx.size();
  out.clear();
  if (totalBytes >= (size_t)512 * 1024 && nKept >= 256) {
    out.resize(totalBytes);
    char* dstBase = out.data();
    detail::parallelFor(nKept, 256, [&](size_t lo, size_t hi, size_t) {
      for (size_t outR = lo; outR < hi; ++outR) {
        const int* row = selectedFlat.data() + keptIdx[outR] * nChains;
        char* dst = dstBase + keptOff[outR];
        if (outR == 0) {
          std::memcpy(dst, ">query\n", 7);
          dst += 7;
        } else {
          *dst++ = '>';
          for (size_t c = 0; c < nChains; ++c) {
            const auto& cp = chainPrefix[c];
            std::memcpy(dst, cp.data(), cp.size());
            dst += cp.size();
            if (row[c] < 0) {
              *dst++ = '-';
            } else {
              const std::string_view dv = al[c].desc(row[c]);
              std::memcpy(dst, dv.data(), dv.size());
              dst += dv.size();
            }
          }
          *dst++ = '\n';
        }
        for (size_t c = 0; c < nChains; ++c) {
          const bool last = (c + 1 == nChains);
          if (row[c] < 0) {
            std::memset(dst, '-', (size_t)lengths[c]);
            dst += lengths[c];
          } else {
            const std::string_view sv = last ? al[c].raw(row[c]) : al[c].rawTrimmed(row[c]);
            std::memcpy(dst, sv.data(), sv.size());
            dst += sv.size();
          }
        }
        *dst++ = '\n';
      }
    });
  } else {
    out.reserve(totalBytes);
    for (size_t outR = 0; outR < nKept; ++outR) {
      const int* row = selectedFlat.data() + keptIdx[outR] * nChains;
      if (outR == 0) {
        out.append(">query\n", 7);
      } else {
        out.push_back('>');
        for (size_t c = 0; c < nChains; ++c) {
          out.append(chainPrefix[c]);
          if (row[c] < 0) out.push_back('-');
          else out.append(al[c].desc(row[c]));
        }
        out.push_back('\n');
      }
      for (size_t c = 0; c < nChains; ++c) {
        const bool last = (c + 1 == nChains);
        if (row[c] < 0) out.append((size_t)lengths[c], '-');
        else out.append(last ? al[c].raw(row[c]) : al[c].rawTrimmed(row[c]));
      }
      out.push_back('\n');
    }
  }
  if (picked) {
    picked->clear();
    picked->resize(selectedRows);
    for (size_t r = 0; r < selectedRows; ++r) {
      const int* row = selectedFlat.data() + r * nChains;
      (*picked)[r].assign(row, row + nChains);
    }
  }
  return true;
}

// Direct flat twin of pairA3msBySpecies: builds FlatA3m directly without serializing & re-parsing a multi-MB A3M string.
inline bool pairA3msBySpeciesFlat(const std::vector<std::string>& texts, bool anyLetter, const std::vector<bool>& pairable,
                                  detail::FlatA3m& outFlat, std::vector<std::vector<int>>* picked = nullptr) {
  outFlat.seq.clear(); outFlat.del8.clear(); outFlat.delOverflow.clear();
  outFlat.depth = 0; outFlat.length = 0;
  const size_t nChains = texts.size();
  std::vector<detail::RawA3m> al;
  std::vector<uint8_t> ok;
  detail::parseRawChainsParallel(texts, anyLetter, al, ok);
  for (size_t c = 0; c < nChains; ++c) {
    if (!ok[c]) (void)parseA3m(texts[c], anyLetter);
  }
  std::vector<int> selectedFlat;
  size_t selectedRows = 0;
  if (!detail::selectSpeciesPairsFlat(al, pairable, selectedFlat, selectedRows)) return false;

  std::vector<size_t> colOff(nChains, 0);
  size_t totalLen = 0;
  for (size_t c = 0; c < nChains; ++c) {
    colOff[c] = totalLen;
    totalLen += (size_t)al[c].length;
  }
  std::vector<size_t> keptRows;
  keptRows.reserve(selectedRows);
  bool first = true;
  for (size_t r = 0; r < selectedRows; ++r) {
    const int* row = selectedFlat.data() + r * nChains;
    bool hasUpper = false;
    if (!first) {
      for (size_t c = 0; c < nChains && !hasUpper; ++c) {
        if (row[c] < 0) continue;
        const bool last = (c + 1 == nChains);
        const std::string_view sv = last ? al[c].raw(row[c]) : al[c].rawTrimmed(row[c]);
        if (detail::hasUppercaseAscii(sv)) hasUpper = true;
      }
      if (!hasUpper) continue;
    }
    keptRows.push_back(r);
    first = false;
  }
  const size_t nKept = keptRows.size();
  if (nKept > (size_t)std::numeric_limits<int>::max() ||
      totalLen > (size_t)std::numeric_limits<int>::max() ||
      (totalLen > 0 && nKept > std::numeric_limits<size_t>::max() / totalLen)) {
    throw std::overflow_error("paired flat MSA dimensions overflow");
  }
  const size_t totalCells = nKept * totalLen;
  outFlat.depth = (int)nKept;
  outFlat.length = (int)totalLen;
  outFlat.seq.reserve(totalCells);
  outFlat.del8.reserve(totalCells);
  outFlat.seq.setSize(totalCells);
  outFlat.del8.setSize(totalCells);
  std::mutex ovMu;
  auto fillKept = [&](size_t lo, size_t hi, size_t) {
    std::vector<std::pair<size_t, int>> localOv;
    for (size_t outR = lo; outR < hi; ++outR) {
      const int* row = selectedFlat.data() + keptRows[outR] * nChains;
      const size_t rowBase = outR * totalLen;
      uint8_t* sDst = outFlat.seq.data() + rowBase;
      uint8_t* dDst = outFlat.del8.data() + rowBase;
      for (size_t c = 0; c < nChains; ++c) {
        const size_t co = colOff[c];
        const int len = al[c].length;
        if (row[c] < 0) {
          std::memset(sDst + co, '-', (size_t)len);
          std::memset(dDst + co, 0, (size_t)len);
        } else {
          const bool last = (c + 1 == nChains);
          const std::string_view sv = last ? al[c].raw(row[c]) : al[c].rawTrimmed(row[c]);
          detail::decodeRawSliceToDst(sv, len, sDst + co, dDst + co, rowBase + co, localOv);
        }
      }
    }
    if (!localOv.empty()) {
      std::lock_guard<std::mutex> lk(ovMu);
      outFlat.delOverflow.insert(outFlat.delOverflow.end(), localOv.begin(), localOv.end());
    }
  };
  if (totalCells >= (size_t)256 * 1024) detail::parallelFor(nKept, 128, fillKept);
  else fillKept(0, nKept, 0);
  if (!outFlat.delOverflow.empty()) {
    std::sort(outFlat.delOverflow.begin(), outFlat.delOverflow.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
  }
  if (picked) {
    picked->clear();
    picked->resize(selectedRows);
    for (size_t r = 0; r < selectedRows; ++r) {
      const int* row = selectedFlat.data() + r * nChains;
      (*picked)[r].assign(row, row + nChains);
    }
  }
  return true;
}

// That pairing written back into each chain's own A3Ms, for the pools that read row k of every chain as one organism; a
// hit with no partner joins its chain's unpaired rows - before them where prependUnpaired is set, as Protenix and Mol-1
// put them (msa_pair_as_unpair). Only for raw hit lists: some row names two species, and the depths are unequal or at the
// pipeline's cap. Anything else stays as given, and returns false
// (training: the lists are known to be raw, so either a row of two species or unequal depths is enough)
inline bool rowAlignBySpecies(const std::vector<std::vector<int>>& picked, bool prependUnpaired, bool training,
                              std::vector<std::string>& paired, std::vector<std::string>& unpaired,
                              std::vector<std::string>* backupPaired = nullptr,
                              std::vector<std::string>* backupUnpaired = nullptr) {
  const int pipelineCap = 50000;             // (AF3's data/pipeline.py: its UniProt search's max_sequences)
  const size_t nChains = paired.size();
  std::vector<detail::RawA3m> al(nChains);
  std::vector<A3m> fallback(nChains);
  std::vector<uint8_t> useFallback(nChains, 0);
  for (size_t c = 0; c < nChains; ++c) {
    if (paired[c].empty()) continue;
    if (!detail::tryParseA3mRaw(paired[c], true, al[c], 8)) {
      fallback[c] = parseA3m(paired[c], true);
      useFallback[c] = 1;
    }
  }
  auto depthOf = [&](size_t c) -> int { return useFallback[c] ? fallback[c].depth : al[c].depth(); };
  auto lengthOf = [&](size_t c) -> int { return useFallback[c] ? fallback[c].length : al[c].length; };
  auto descOf = [&](size_t c, int r) -> std::string_view { return useFallback[c] ? std::string_view(fallback[c].descriptions[r]) : al[c].desc(r); };
  auto rawOf = [&](size_t c, int r) -> std::string_view { return useFallback[c] ? std::string_view(fallback[c].raw[r]) : al[c].raw(r); };
  std::set<int> depths;
  int maxD = 0;
  for (size_t c = 0; c < nChains; ++c) {
    const int d = depthOf(c);
    if (d > 1) depths.insert(d);
    if (d > maxD) maxD = d;
  }
  std::vector<std::string_view> speciesOf((size_t)std::max(0, maxD));  // each row's, in the first chain that names one
  bool mixed = false;
  for (size_t c = 0; c < nChains && !mixed; ++c) {
    const int d = depthOf(c);
    for (int row = 1; row < d; ++row) {
      const std::string_view species = uniprotSpeciesView(descOf(c, row));
      if (species.empty()) continue;
      auto& slot = speciesOf[(size_t)row];
      if (slot.empty()) slot = species;
      else if (slot != species) { mixed = true; break; }
    }
  }
  if (training ? !mixed && depths.size() < 2 : !mixed || (depths.size() < 2 && *depths.begin() < pipelineCap)) return false;
  if (backupPaired) *backupPaired = paired;
  if (backupUnpaired) *backupUnpaired = unpaired;
  auto rebuildChain = [&](size_t c) {
    const int d = depthOf(c);
    if (d < 2) return;
    const int len = lengthOf(c);
    std::vector<uint8_t> used((size_t)d, 0);
    size_t pBytes = 0;
    for (const auto& row : picked) {
      const int idx = row[c];
      if (idx < 0) pBytes += 3 + (size_t)len + 1;
      else {
        pBytes += 1 + descOf(c, idx).size() + 1 + rawOf(c, idx).size() + 1;
        if (idx < d) used[(size_t)idx] = 1;
      }
    }
    std::string newPaired;
    newPaired.reserve(pBytes);
    for (const auto& row : picked) {
      const int idx = row[c];
      if (idx < 0) {
        newPaired.append(">-\n", 3);
        newPaired.append((size_t)len, '-');
        newPaired.push_back('\n');
      } else {
        newPaired.push_back('>');
        newPaired.append(descOf(c, idx));
        newPaired.push_back('\n');
        newPaired.append(rawOf(c, idx));
        newPaired.push_back('\n');
      }
    }
    size_t uExtra = unpaired[c].empty() ? (1 + descOf(c, 0).size() + 1 + rawOf(c, 0).size() + 1) : 1;
    for (int row = 1; row < d; ++row)
      if (!used[(size_t)row]) uExtra += 1 + descOf(c, row).size() + 1 + rawOf(c, row).size() + 1;
    std::string later;
    if (prependUnpaired) {
      if (std::find(used.begin() + 1, used.end(), 0) == used.end()) { paired[c] = std::move(newPaired); return; }
      later = std::move(unpaired[c]); unpaired[c].clear();
      uExtra += 1 + descOf(c, 0).size() + 1 + rawOf(c, 0).size() + 2;
    }
    unpaired[c].reserve(unpaired[c].size() + later.size() + uExtra);
    if (unpaired[c].empty()) {
      unpaired[c].push_back('>');
      unpaired[c].append(descOf(c, 0));
      unpaired[c].push_back('\n');
      unpaired[c].append(rawOf(c, 0));
      unpaired[c].push_back('\n');
    } else {
      unpaired[c].push_back('\n');
    }
    for (int row = 1; row < d; ++row) {
      if (!used[(size_t)row]) {
        unpaired[c].push_back('>');
        unpaired[c].append(descOf(c, row));
        unpaired[c].push_back('\n');
        unpaired[c].append(rawOf(c, row));
        unpaired[c].push_back('\n');
      }
    }
    if (!later.empty()) {
      if (later.front() != '\n') unpaired[c].push_back('\n');
      unpaired[c].append(later);
    }
    paired[c] = std::move(newPaired);
  };
  if (nChains >= 2 && maxD >= 512) {
    detail::parallelFor(nChains, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t c = lo; c < hi; ++c) rebuildChain(c);
    });
  } else {
    for (size_t c = 0; c < nChains; ++c) rebuildChain(c);
  }
  return true;
}

// The alignment af3MsaFromA3m reads: one text, or a paired and an unpaired block (each may be absent)
struct Alignment {
  bool present = false;            // null alignment: no rows at all
  bool blocks = false;             // {paired, unpaired} rather than one text
  std::string single;
  bool hasPaired = false, hasUnpaired = false, hasUnpairedProfile = false;
  std::string paired, unpaired, unpairedProfile;   // the profile's own rows: the search's block before deduplication
};

struct MsaRows {
  std::vector<std::vector<int8_t>> msa;
  std::vector<std::vector<uint8_t>> deletionMatrix;
  std::vector<std::vector<int>> profileMsa;
  std::vector<std::vector<float>> profileDeletionMatrix;
  bool hasProfile = false;
  int unpairedFrom = 0;
};

// Contiguous flat layout equivalent to MsaRows: eliminates tens of thousands of per-row heap allocations and
// redundant int/float widening across the af3MsaFromA3m -> featuriseProtein boundary while staying bit-identical.
struct FlatMsaRows {
  int width = 0;
  int rows = 0;
  int profileRows = 0;
  int profileWidth = 0;
  detail::FlatByteVec<int8_t> msa;
  detail::FlatByteVec<uint8_t> deletionMatrix;
  detail::FlatByteVec<int8_t> profileMsa;
  detail::FlatByteVec<uint8_t> profileDel8;
  std::vector<std::pair<size_t, int>> profileDelOverflow;
  bool hasProfile = false;
  int unpairedFrom = 0;
};

// AF3_RNA_MSA_CODES / AF3_DNA_MSA_CODES: every letter 30 but the kind's four, the gap 21
inline int nucleicMsaCode(const std::string& kind, char c) {
  if (c == '-') return 21;
  if (kind == "rna") { if (c == 'A') return 22; if (c == 'G') return 23; if (c == 'C') return 24; if (c == 'U') return 25; }
  else { if (c == 'A') return 26; if (c == 'G') return 27; if (c == 'C') return 28; if (c == 'T') return 29; }
  return (c >= 'A' && c <= 'Z') ? 30 : -1;
}

// msa-features.js capMainMsa: EACH CHAIN'S OWN rows (its query, then every row whose segment is not a pad), the first
// `cap` of them, deduplicated on the aligned segment, the chains stacked side by side again (the block is dense, AF3's
// layout: a row is not one chain's). Protein and RNA chains; a DNA chain's rows pass through. keepRepeats: the first
// `cap` as they are - OpenFold3 0.4.5 (openfold3), whose main MSA has no np.unique; 0.5.0 (openbind0) added it
inline A3m capMainMsa(const A3m& parsed, int cap, const std::vector<int>* chainOfColumn,
                      const std::vector<std::string>* columnKinds = nullptr, bool keepRepeats = false) {
  // (a chain per column: an alignment wider than the chains it is read against - another query's - would read past
  // the map, and which garbage it read decided the rows kept)
  if (chainOfColumn && (int)chainOfColumn->size() < parsed.length)
    throw std::runtime_error("the alignment has " + std::to_string(parsed.length) + " columns and the chains " +
                             std::to_string(chainOfColumn->size()) + ": it is not this sequence's alignment");
  struct Range { int chain, from, to; };
  std::vector<Range> ranges;
  for (int c = 0; c < parsed.length; ++c) {
    int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
    if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
    ranges.back().to = c + 1;
  }
  std::vector<std::vector<int>> lists;
  lists.reserve(ranges.size());
  bool identity = true;
  for (auto& r : ranges) {
    const bool capped = !(columnKinds && (*columnKinds)[r.from] == "dna");
    const int w = r.to - r.from;
    std::vector<int> kept;
    if (capped) {
      const int limit = std::min(cap, parsed.depth);
      kept.reserve((size_t)limit);
      std::unordered_set<std::string_view> seen;
      seen.reserve((size_t)limit);
      int taken = 0;
      for (int row = 0; row < parsed.depth && taken < cap; ++row) {
        std::string_view sv(parsed.sequences[row].data() + r.from, (size_t)w);
        if (row > 0 && detail::allGaps(sv)) continue;
        ++taken;
        if (keepRepeats || seen.insert(sv).second) kept.push_back(row);
      }
    } else {
      kept.reserve((size_t)parsed.depth);
      for (int row = 0; row < parsed.depth; ++row) {
        std::string_view sv(parsed.sequences[row].data() + r.from, (size_t)w);
        if (row > 0 && detail::allGaps(sv)) continue;
        kept.push_back(row);
      }
    }
    if ((int)kept.size() != parsed.depth) identity = false;
    else for (int row = 0; row < parsed.depth; ++row) if (kept[row] != row) { identity = false; break; }
    lists.push_back(std::move(kept));
  }
  if (identity) return parsed;
  int depth = 0;
  for (auto& l : lists) depth = std::max(depth, (int)l.size());
  A3m out; out.length = parsed.length; out.depth = depth;
  out.descriptions.reserve((size_t)depth); out.raw.reserve((size_t)depth);
  out.sequences.reserve((size_t)depth); out.deletions.reserve((size_t)depth);
  for (int row = 0; row < depth; ++row) {
    std::string seq((size_t)parsed.length, '-');
    std::vector<int> del((size_t)parsed.length, 0);
    for (size_t k = 0; k < ranges.size(); ++k) {
      if (row < (int)lists[k].size()) {
        const int src = lists[k][row];
        const int from = ranges[k].from, w = ranges[k].to - from;
        std::memcpy(seq.data() + from, parsed.sequences[src].data() + from, (size_t)w);
        std::memcpy(del.data() + from, parsed.deletions[src].data() + from, (size_t)w * sizeof(int));
      }
    }
    out.descriptions.push_back("row " + std::to_string(row));
    out.raw.push_back(seq);
    out.sequences.push_back(std::move(seq));
    out.deletions.push_back(std::move(del));
  }
  if (depth == parsed.depth && out.sequences == parsed.sequences) return parsed;
  return out;
}

// msa-features.js pairedIntoUnpaired: protenix's unpaired MSA - each protein chain's paired rows, then its unpaired
// rows (a pad past the query skipped), deduplicated on the aligned row, the chains stacked side by side again
inline A3m pairedIntoUnpaired(const A3m* unpaired, const A3m* paired, const std::vector<int>* chainOfColumn,
                              const std::vector<std::string>* columnKinds, int dedupe = 1) {   // 0 none, 1 rows, 2 letters
  if (!unpaired && !paired) return {};
  if (unpaired && paired && paired->length != unpaired->length)
    throw std::runtime_error("paired and unpaired alignments have different lengths (" +
                             std::to_string(paired->length) + " vs " + std::to_string(unpaired->length) + ")");
  const A3m& base = unpaired ? *unpaired : *paired;
  int length = base.length;
  if (chainOfColumn && (int)chainOfColumn->size() < length)
    throw std::runtime_error("the alignment has " + std::to_string(length) + " columns and the chains " +
                             std::to_string(chainOfColumn->size()) + ": it is not this sequence's alignment");
  struct Range { int chain, from, to; };
  std::vector<Range> ranges;
  for (int column = 0; column < length; ++column) {
    int chain = chainOfColumn ? (*chainOfColumn)[column] : 0;
    if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, column, column});
    ranges.back().to = column + 1;
  }
  struct Ref { const A3m* src; int row; };
  std::vector<std::vector<Ref>> lists;
  lists.reserve(ranges.size());
  std::string keyBuf;
  for (auto& range : ranges) {
    const int from = range.from, w = range.to - from;
    bool protein = !columnKinds || from >= (int)columnKinds->size() || (*columnKinds)[from] == "protein";
    const size_t est = (size_t)((protein && paired ? paired->depth : 0) + (unpaired ? unpaired->depth : 0));
    std::vector<Ref> kept;
    kept.reserve(est);
    if (protein && dedupe == 1) {
      std::unordered_set<std::string_view> seen;
      seen.reserve(est);
      if (paired) for (int row = 0; row < paired->depth; ++row) {
        std::string_view sv(paired->sequences[row].data() + from, (size_t)w);
        if (seen.insert(sv).second) kept.push_back({paired, row});
      }
      if (unpaired) for (int row = 0; row < unpaired->depth; ++row) {
        std::string_view sv(unpaired->sequences[row].data() + from, (size_t)w);
        if (row > 0 && detail::allGaps(sv)) continue;
        if (seen.insert(sv).second) kept.push_back({unpaired, row});
      }
    } else if (protein && dedupe == 2) {
      std::unordered_set<std::string> seen;
      seen.reserve(est);
      auto add = [&](const A3m* src, int row) {
        const char* p = src->sequences[row].data() + from;
        keyBuf.clear();
        keyBuf.reserve((size_t)w);
        for (int i = 0; i < w; ++i) if (p[i] != '-') keyBuf.push_back(p[i]);
        if (seen.find(keyBuf) == seen.end()) {
          seen.emplace(keyBuf);
          kept.push_back({src, row});
        }
      };
      if (paired) for (int row = 0; row < paired->depth; ++row) add(paired, row);
      if (unpaired) for (int row = 0; row < unpaired->depth; ++row) {
        std::string_view sv(unpaired->sequences[row].data() + from, (size_t)w);
        if (row > 0 && detail::allGaps(sv)) continue;
        add(unpaired, row);
      }
    } else {
      if (protein && paired) for (int row = 0; row < paired->depth; ++row) kept.push_back({paired, row});
      if (unpaired)   // (without the dedupe - rf3's - the unpaired block's own query is skipped after the paired rows)
        for (int row = dedupe || !protein || !paired ? 0 : 1; row < unpaired->depth; ++row) {
          std::string_view sv(unpaired->sequences[row].data() + from, (size_t)w);
          if (row > 0 && detail::allGaps(sv)) continue;
          kept.push_back({unpaired, row});
        }
    }
    lists.push_back(std::move(kept));
  }
  int depth = 0;
  for (auto& rows : lists) depth = std::max(depth, (int)rows.size());
  A3m out;
  out.length = length; out.depth = depth;
  out.descriptions.reserve((size_t)depth); out.raw.reserve((size_t)depth);
  out.sequences.reserve((size_t)depth); out.deletions.reserve((size_t)depth);
  for (int row = 0; row < depth; ++row) {
    std::string sequence((size_t)length, '-');
    std::vector<int> deletions((size_t)length, 0);
    for (size_t k = 0; k < ranges.size(); ++k) {
      if (row < (int)lists[k].size()) {
        const Ref ref = lists[k][row];
        const int from = ranges[k].from, w = ranges[k].to - from;
        std::memcpy(sequence.data() + from, ref.src->sequences[ref.row].data() + from, (size_t)w);
        std::memcpy(deletions.data() + from, ref.src->deletions[ref.row].data() + from, (size_t)w * sizeof(int));
      }
    }
    out.descriptions.push_back("row " + std::to_string(row));
    out.raw.push_back(sequence);
    out.sequences.push_back(std::move(sequence));
    out.deletions.push_back(std::move(deletions));
  }
  return out;
}

// msa-features.js pairedByHits: a complex's paired rows as AF3's species pairing keeps them (rows being the species):
// the query, then rows with a hit in at least two chains, those in more chains first, then in their own order
inline A3m pairedByHits(const A3m& paired, const std::vector<int>* chainOfColumn) {
  if (chainOfColumn && (int)chainOfColumn->size() < paired.length)
    throw std::runtime_error("the alignment has " + std::to_string(paired.length) + " columns and the chains " +
                             std::to_string(chainOfColumn->size()) + ": it is not this sequence's alignment");
  if (paired.depth <= 0) return paired;
  struct Range { int chain, from, to; };
  std::vector<Range> ranges;
  for (int c = 0; c < paired.length; ++c) {
    int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
    if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
    ranges.back().to = c + 1;
  }
  std::vector<std::pair<int, int>> order;   // (row, hits)
  for (int row = 1; row < paired.depth; ++row) {
    int k = 0;
    for (auto& r : ranges) {
      const std::string& s = paired.sequences[row];
      for (int c = r.from; c < r.to; ++c) if (s[c] != '-') { ++k; break; }
    }
    if (k >= 2) order.push_back({row, k});
  }
  std::stable_sort(order.begin(), order.end(), [](auto& a, auto& b) { return a.second > b.second; });
  std::vector<int> keep{0};
  for (auto& o : order) keep.push_back(o.first);
  bool same = (int)keep.size() == paired.depth;
  for (size_t i = 0; same && i < keep.size(); ++i) same = keep[i] == (int)i;
  if (same) return paired;
  A3m out; out.length = paired.length; out.depth = (int)keep.size();
  for (int r : keep) {
    out.descriptions.push_back(paired.descriptions[r]); out.raw.push_back(paired.raw[r]);
    out.sequences.push_back(paired.sequences[r]); out.deletions.push_back(paired.deletions[r]);
  }
  return out;
}

// msa-features.js dedupeUnpairedAgainstPaired: AF3's resolve_msa_overlaps on a complex - each chain's unpaired rows that
// repeat its query or one of its paired rows (its own columns, code for code: `keyOf`) dropped, the chains stacked side
// by side again. keepGapRows: in a job's own unpairedMsa a gap row holds a hand-paired row's place, and AF3 keeps it
template <class KeyOf>
inline A3m dedupeUnpairedAgainstPaired(const A3m& unpaired, const A3m* paired, const std::vector<int>* chainOfColumn,
                                       KeyOf keyOf, bool keepGapRows = false, int pairedLimit = -1) {
  if (paired && paired->length != unpaired.length)
    throw std::runtime_error("paired and unpaired alignments have different lengths (" +
                             std::to_string(paired->length) + " vs " + std::to_string(unpaired.length) + ")");
  if (chainOfColumn && (int)chainOfColumn->size() < unpaired.length)
    throw std::runtime_error("the alignment has " + std::to_string(unpaired.length) + " columns and the chains " +
                             std::to_string(chainOfColumn->size()) + ": it is not this sequence's alignment");
  if (unpaired.depth <= 0) {
    A3m out;
    out.length = unpaired.length;
    return out;
  }
  struct Range { int chain, from, to; };
  std::vector<Range> ranges;
  for (int c = 0; c < unpaired.length; ++c) {
    int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
    if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
    ranges.back().to = c + 1;
  }
  const int pDepth = paired ? (pairedLimit >= 0 ? std::min(paired->depth, pairedLimit) : paired->depth) : 0;
  std::vector<std::vector<int>> lists;
  lists.reserve(ranges.size());
  for (auto& r : ranges) {
    const int from = r.from, w = r.to - from;
    std::unordered_set<std::string> seen;
    seen.reserve((size_t)pDepth + 1);
    seen.insert(keyOf(unpaired.sequences[0], r.from, r.to));
    for (int row = 0; row < pDepth; ++row) seen.insert(keyOf(paired->sequences[row], r.from, r.to));
    std::vector<int> rows;
    rows.reserve((size_t)std::max(0, unpaired.depth - 1));
    for (int row = 1; row < unpaired.depth; ++row) {
      std::string_view sv(unpaired.sequences[row].data() + from, (size_t)w);
      if (!keepGapRows && detail::allGaps(sv)) continue;          // (a pad)
      if (seen.count(keyOf(unpaired.sequences[row], r.from, r.to))) continue;
      rows.push_back(row);
    }
    while (!rows.empty() && detail::allGaps(std::string_view(unpaired.sequences[rows.back()].data() + from, (size_t)w)))
      rows.pop_back();   // (pads either way)
    lists.push_back(std::move(rows));
  }
  int depth = 0;
  for (auto& l : lists) depth = std::max(depth, (int)l.size());
  A3m out; out.length = unpaired.length; out.depth = depth;
  out.descriptions.reserve((size_t)depth); out.raw.reserve((size_t)depth);
  out.sequences.reserve((size_t)depth); out.deletions.reserve((size_t)depth);
  for (int row = 0; row < depth; ++row) {
    std::string seq((size_t)unpaired.length, '-');
    std::vector<int> del((size_t)unpaired.length, 0);
    for (size_t k = 0; k < ranges.size(); ++k) {
      if (row < (int)lists[k].size()) {
        const int src = lists[k][row];
        const int from = ranges[k].from, w = ranges[k].to - from;
        std::memcpy(seq.data() + from, unpaired.sequences[src].data() + from, (size_t)w);
        std::memcpy(del.data() + from, unpaired.deletions[src].data() + from, (size_t)w * sizeof(int));
      }
    }
    out.descriptions.push_back("row " + std::to_string(row));
    out.raw.push_back(seq);
    out.sequences.push_back(std::move(seq));
    out.deletions.push_back(std::move(del));
  }
  return out;
}

namespace detail {
// parseA3m's rows in the flat layout: what the scan falls back to for a text it does not take and parseA3m does
inline FlatA3m flatOf(const A3m& a) {
  FlatA3m out;
  out.depth = a.depth;
  out.length = a.length;
  const size_t L = (size_t)a.length, n = (size_t)a.depth * L;
  out.seq.reserve(n);
  out.del8.reserve(n);
  for (size_t r = 0; r < (size_t)a.depth; ++r) {
    std::memcpy(out.seq.data() + r * L, a.sequences[r].data(), L);
    for (size_t c = 0; c < L; ++c) {
      const int d = a.deletions[r][c];
      out.del8.data()[r * L + c] = (uint8_t)std::min(d, 255);
      if (d >= 255) out.delOverflow.emplace_back(r * L + c, d);
    }
  }
  out.seq.setSize(n);
  out.del8.setSize(n);
  return out;
}

inline FlatA3m copyFlatA3m(const FlatA3m& src) {
  FlatA3m out;
  out.depth = src.depth;
  out.length = src.length;
  const size_t n = src.seq.size();
  out.seq.reserve(n);
  if (n > 0) std::memcpy(out.seq.data(), src.seq.data(), n);
  out.seq.setSize(n);
  out.del8.reserve(n);
  if (n > 0) std::memcpy(out.del8.data(), src.del8.data(), n);
  out.del8.setSize(n);
  out.delOverflow = src.delOverflow;
  return out;
}

#if LF_MSA_X86_AVX2
__attribute__((target("avx2")))
inline size_t stripGapsAvx2(const char* src, size_t w, char* dst) noexcept {
  const __m256i vDash = _mm256_set1_epi8('-');
  char* out = dst;
  size_t i = 0;
  for (; i + 32 <= w; i += 32) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)(src + i));
    const uint32_t keep = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vDash));
    if (keep == 0xFFFFFFFFu) {
      _mm256_storeu_si256((__m256i*)out, v);
      out += 32;
    } else if (keep != 0u) {
      const __m128i lo128 = _mm256_castsi256_si128(v);
      const __m128i hi128 = _mm256_extracti128_si256(v, 1);
      const uint8_t m0 = (uint8_t)(keep & 0xFFu);
      const uint8_t m1 = (uint8_t)((keep >> 8) & 0xFFu);
      const uint8_t m2 = (uint8_t)((keep >> 16) & 0xFFu);
      const uint8_t m3 = (uint8_t)((keep >> 24) & 0xFFu);
      // Since (out - dst) <= i, all four 8-byte stores stay strictly within [dst, dst + w).
      _mm_storel_epi64((__m128i*)out, _mm_shuffle_epi8(lo128, _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m0])));
      out += POPCNT8_LUT[m0];
      _mm_storel_epi64((__m128i*)out, _mm_shuffle_epi8(_mm_srli_si128(lo128, 8), _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m1])));
      out += POPCNT8_LUT[m1];
      _mm_storel_epi64((__m128i*)out, _mm_shuffle_epi8(hi128, _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m2])));
      out += POPCNT8_LUT[m2];
      _mm_storel_epi64((__m128i*)out, _mm_shuffle_epi8(_mm_srli_si128(hi128, 8), _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m3])));
      out += POPCNT8_LUT[m3];
    }
  }
  for (; i < w; ++i) if (src[i] != '-') *out++ = src[i];
  return (size_t)(out - dst);
}
#endif

inline size_t stripGapsToDst(const char* src, size_t w, char* dst) noexcept {
#if LF_MSA_X86_AVX2
  if (w >= 32 && msaHasAvx2()) return stripGapsAvx2(src, w, dst);
#endif
  char* out = dst;
  for (size_t i = 0; i < w; ++i) if (src[i] != '-') *out++ = src[i];
  return (size_t)(out - dst);
}

#if LF_MSA_X86_AVX2
__attribute__((target("avx2")))
inline void encodeUniformRangeAvx2(const char* src, int len, const std::array<int8_t, 256>& lut, int8_t* dst) noexcept {
  const __m256i vLutLo = _mm256_setr_epi8(
      lut['A' + 0],  lut['A' + 1],  lut['A' + 2],  lut['A' + 3],
      lut['A' + 4],  lut['A' + 5],  lut['A' + 6],  lut['A' + 7],
      lut['A' + 8],  lut['A' + 9],  lut['A' + 10], lut['A' + 11],
      lut['A' + 12], lut['A' + 13], lut['A' + 14], lut['A' + 15],
      lut['A' + 0],  lut['A' + 1],  lut['A' + 2],  lut['A' + 3],
      lut['A' + 4],  lut['A' + 5],  lut['A' + 6],  lut['A' + 7],
      lut['A' + 8],  lut['A' + 9],  lut['A' + 10], lut['A' + 11],
      lut['A' + 12], lut['A' + 13], lut['A' + 14], lut['A' + 15]);
  const __m256i vLutHi = _mm256_setr_epi8(
      lut['A' + 16], lut['A' + 17], lut['A' + 18], lut['A' + 19],
      lut['A' + 20], lut['A' + 21], lut['A' + 22], lut['A' + 23],
      lut['A' + 24], lut['A' + 25], 0, 0, 0, 0, 0, 0,
      lut['A' + 16], lut['A' + 17], lut['A' + 18], lut['A' + 19],
      lut['A' + 20], lut['A' + 21], lut['A' + 22], lut['A' + 23],
      lut['A' + 24], lut['A' + 25], 0, 0, 0, 0, 0, 0);
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i vLoA = _mm256_set1_epi8('A' - 1);
  const __m256i vHiZ = _mm256_set1_epi8('Z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vDashCode = _mm256_set1_epi8(lut[(unsigned char)'-']);
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  int c = 0;
  for (; c + 32 <= len; c += 32) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)(src + c));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoA), _mm256_cmpgt_epi8(vHiZ, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    if (_mm256_movemask_epi8(_mm256_or_si256(isUp, isDash)) == -1) {
      const __m256i idx = _mm256_sub_epi8(v, vA);
      const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
      const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
      const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
      const __m256i res = _mm256_blendv_epi8(_mm256_blendv_epi8(loRes, hiRes, isHi), vDashCode, isDash);
      _mm256_storeu_si256((__m256i*)(dst + c), res);
    } else {
      for (int k = 0; k < 32; ++k) dst[c + k] = lut[(unsigned char)src[c + k]];
    }
  }
  for (; c < len; ++c) dst[c] = lut[(unsigned char)src[c]];
}
#endif

inline void encodeUniformRange(const char* src, int len, const std::array<int8_t, 256>& lut, int8_t* dst) noexcept {
#if LF_MSA_X86_AVX2
  if (len >= 32 && msaHasAvx2()) {
    encodeUniformRangeAvx2(src, len, lut, dst);
    return;
  }
#endif
  for (int c = 0; c < len; ++c) dst[c] = lut[(unsigned char)src[c]];
}

template <bool MoveIdentity>
inline FlatA3m capMainMsaFlatImpl(FlatA3m& parsed, int cap, const std::vector<int>* chainOfColumn,
                                  const std::vector<std::string>* columnKinds, bool keepRepeats) {
  if (chainOfColumn && (int)chainOfColumn->size() < parsed.length)
    throw std::runtime_error("the alignment has " + std::to_string(parsed.length) + " columns and the chains " +
                             std::to_string(chainOfColumn->size()) + ": it is not this sequence's alignment");
  struct Range { int chain, from, to; };
  std::vector<Range> ranges;
  for (int c = 0; c < parsed.length; ++c) {
    int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
    if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
    ranges.back().to = c + 1;
  }
  const size_t nRanges = ranges.size();
  std::vector<std::vector<int>> lists(nRanges);
  std::vector<uint8_t> rangeIdentity(nRanges, 1);
  // Single-chain deep MSA: pre-hash candidate rows in parallel across all cores before prefetched table insert.
  if (nRanges == 1 && !keepRepeats && !(columnKinds && (*columnKinds)[ranges[0].from] == "dna") &&
      (size_t)parsed.depth * (size_t)parsed.length >= (size_t)256 * 1024 && parsed.depth >= 256) {
    const auto& r = ranges[0];
    const int w = r.to - r.from;
    const int limit = std::min(cap, parsed.depth);
    std::vector<int> candRows;
    candRows.reserve((size_t)limit);
    for (int row = 0; row < parsed.depth && (int)candRows.size() < cap; ++row) {
      std::string_view sv(parsed.rowSeq(row) + r.from, (size_t)w);
      if (row > 0 && allGaps(sv)) continue;
      candRows.push_back(row);
    }
    const size_t nCand = candRows.size();
    std::vector<uint64_t> hashes(nCand);
    parallelFor(nCand, 128, [&](size_t lo, size_t hi, size_t) {
      for (size_t i = lo; i < hi; ++i) {
        hashes[i] = hashBytes(parsed.rowSeq(candRows[i]) + r.from, (size_t)w);
      }
    });
    FixedSliceSet seen;
    seen.init((size_t)limit, (const char*)parsed.seq.data(), (size_t)parsed.length, nullptr, 0, (size_t)r.from, (size_t)w);
    std::vector<int> kept;
    kept.reserve(nCand);
    for (size_t i = 0; i < nCand; ++i) {
      if (i + 16 < nCand) seen.prefetchSlot(hashes[i + 16]);
      if (seen.insertWithHash(1, candRows[i], hashes[i])) kept.push_back(candRows[i]);
    }
    uint8_t id = 1;
    if ((int)kept.size() != parsed.depth) id = 0;
    else for (int row = 0; row < parsed.depth; ++row) if (kept[row] != row) { id = 0; break; }
    rangeIdentity[0] = id;
    lists[0] = std::move(kept);
  } else {
    auto runRange = [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) {
        const auto& r = ranges[k];
        const bool capped = !(columnKinds && (*columnKinds)[r.from] == "dna");
        const int w = r.to - r.from;
        std::vector<int> kept;
        if (capped) {
          const int limit = std::min(cap, parsed.depth);
          kept.reserve((size_t)limit);
          FixedSliceSet seen;
          if (!keepRepeats) seen.init((size_t)limit, (const char*)parsed.seq.data(), (size_t)parsed.length, nullptr, 0, (size_t)r.from, (size_t)w);
          int taken = 0;
          for (int row = 0; row < parsed.depth && taken < cap; ++row) {
            std::string_view sv(parsed.rowSeq(row) + r.from, (size_t)w);
            if (row > 0 && allGaps(sv)) continue;
            ++taken;
            if (keepRepeats || seen.insert(1, row)) kept.push_back(row);
          }
        } else {
          kept.reserve((size_t)parsed.depth);
          for (int row = 0; row < parsed.depth; ++row) {
            std::string_view sv(parsed.rowSeq(row) + r.from, (size_t)w);
            if (row > 0 && allGaps(sv)) continue;
            kept.push_back(row);
          }
        }
        uint8_t id = 1;
        if ((int)kept.size() != parsed.depth) id = 0;
        else for (int row = 0; row < parsed.depth; ++row) if (kept[row] != row) { id = 0; break; }
        rangeIdentity[k] = id;
        lists[k] = std::move(kept);
      }
    };
    if (nRanges >= 2 && (size_t)parsed.depth * (size_t)parsed.length >= (size_t)256 * 1024)
      parallelFor(nRanges, 1, runRange);
    else
      runRange(0, nRanges, 0);
  }
  bool identity = true;
  for (uint8_t id : rangeIdentity) if (!id) { identity = false; break; }
  if (identity) {
    if constexpr (MoveIdentity) return std::move(parsed);
    else return copyFlatA3m(parsed);
  }
  int depth = 0;
  for (auto& l : lists) depth = std::max(depth, (int)l.size());
  FlatA3m out;
  out.length = parsed.length;
  out.depth = depth;
  const size_t total = (size_t)depth * (size_t)parsed.length;
  out.seq.reserve(total);
  out.del8.reserve(total);
  out.seq.setSize(total);
  out.del8.setSize(total);
  const bool hasOv = parsed.hasOverflow();
  std::mutex ovMu;
  auto scatterRows = [&](size_t lo, size_t hi, size_t) {
    std::vector<std::pair<size_t, int>> localOv;
    for (size_t row = lo; row < hi; ++row) {
      const size_t dstBase = row * (size_t)parsed.length;
      uint8_t* dstS = out.seq.data() + dstBase;
      uint8_t* dstD = out.del8.data() + dstBase;
      for (size_t k = 0; k < nRanges; ++k) {
        const int from = ranges[k].from, w = ranges[k].to - from;
        if ((int)row < (int)lists[k].size()) {
          const int src = lists[k][row];
          copyFlatRow(parsed, src, from, w, dstS + from, dstD + from, dstBase + (size_t)from, hasOv ? localOv : out.delOverflow);
        } else {
          std::memset(dstS + from, '-', (size_t)w);
          std::memset(dstD + from, 0, (size_t)w);
        }
      }
    }
    if (hasOv && !localOv.empty()) {
      std::lock_guard<std::mutex> lk(ovMu);
      out.delOverflow.insert(out.delOverflow.end(), localOv.begin(), localOv.end());
    }
  };
  if (total >= (size_t)512 * 1024) parallelFor((size_t)depth, 256, scatterRows);
  else scatterRows(0, (size_t)depth, 0);
  if (hasOv && !out.delOverflow.empty()) {
    std::sort(out.delOverflow.begin(), out.delOverflow.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
  }
  // (as capMainMsa: rows that come out as they went in are the alignment itself, an insertion inside a chain's gaps kept)
  if (depth == parsed.depth && std::memcmp(out.seq.data(), parsed.seq.data(), total) == 0) {
    if constexpr (MoveIdentity) return std::move(parsed);
    else return copyFlatA3m(parsed);
  }
  return out;
}

inline FlatA3m capMainMsaFlat(const FlatA3m& parsed, int cap, const std::vector<int>* chainOfColumn,
                              const std::vector<std::string>* columnKinds = nullptr, bool keepRepeats = false) {
  return capMainMsaFlatImpl<false>(const_cast<FlatA3m&>(parsed), cap, chainOfColumn, columnKinds, keepRepeats);
}

inline FlatA3m capMainMsaFlatMove(FlatA3m&& parsed, int cap, const std::vector<int>* chainOfColumn,
                                  const std::vector<std::string>* columnKinds = nullptr, bool keepRepeats = false) {
  return capMainMsaFlatImpl<true>(parsed, cap, chainOfColumn, columnKinds, keepRepeats);
}

inline FlatA3m pairedIntoUnpairedFlat(const FlatA3m* unpaired, const FlatA3m* paired,
                                      const std::vector<int>* chainOfColumn,
                                      const std::vector<std::string>* columnKinds, int dedupe = 1) {
  if (!unpaired && !paired) return {};
  if (unpaired && paired && paired->length != unpaired->length)
    throw std::runtime_error("paired and unpaired alignments have different lengths (" +
                             std::to_string(paired->length) + " vs " + std::to_string(unpaired->length) + ")");
  const FlatA3m& base = unpaired ? *unpaired : *paired;
  const int length = base.length;
  if (chainOfColumn && (int)chainOfColumn->size() < length)
    throw std::runtime_error("the alignment has " + std::to_string(length) + " columns and the chains " +
                             std::to_string(chainOfColumn->size()) + ": it is not this sequence's alignment");
  struct Range { int chain, from, to; };
  std::vector<Range> ranges;
  for (int column = 0; column < length; ++column) {
    int chain = chainOfColumn ? (*chainOfColumn)[column] : 0;
    if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, column, column});
    ranges.back().to = column + 1;
  }
  struct Ref { const FlatA3m* src; int row; };
  const size_t nRanges = ranges.size();
  std::vector<std::vector<Ref>> lists(nRanges);
  const int pDepth = paired ? paired->depth : 0;
  const int uDepth = unpaired ? unpaired->depth : 0;
  const size_t totalWork = (size_t)(pDepth + uDepth) * (size_t)length;

  auto runRangeSingle = [&](size_t k) {
    const auto& range = ranges[k];
    const int from = range.from, w = range.to - from;
    const bool protein = !columnKinds || from >= (int)columnKinds->size() || (*columnKinds)[from] == "protein";
    const size_t est = (size_t)((protein ? pDepth : 0) + uDepth);
    std::vector<Ref> kept;
    kept.reserve(est);
    if (protein && dedupe == 1) {
      FixedSliceSet seen;
      seen.init(est, paired ? (const char*)paired->seq.data() : nullptr, (size_t)length,
                unpaired ? (const char*)unpaired->seq.data() : nullptr, (size_t)length, (size_t)from, (size_t)w);
      if (paired) for (int row = 0; row < pDepth; ++row) {
        if (seen.insert(1, row)) kept.push_back({paired, row});
      }
      if (unpaired) for (int row = 0; row < uDepth; ++row) {
        std::string_view sv(unpaired->rowSeq(row) + from, (size_t)w);
        if (row > 0 && allGaps(sv)) continue;
        if (seen.insert(2, row)) kept.push_back({unpaired, row});
      }
    } else if (protein && dedupe == 2) {
      ArenaStringSet seen;
      seen.init(est, est * (size_t)std::max(1, w / 2));
      std::vector<char> keyBuf((size_t)w);
      auto add = [&](const FlatA3m* src, int row) {
        const size_t klen = stripGapsToDst(src->rowSeq(row) + from, (size_t)w, keyBuf.data());
        if (seen.insert(keyBuf.data(), klen)) kept.push_back({src, row});
      };
      if (paired) for (int row = 0; row < pDepth; ++row) add(paired, row);
      if (unpaired) for (int row = 0; row < uDepth; ++row) {
        std::string_view sv(unpaired->rowSeq(row) + from, (size_t)w);
        if (row > 0 && allGaps(sv)) continue;
        add(unpaired, row);
      }
    } else {
      if (protein && paired) for (int row = 0; row < pDepth; ++row) kept.push_back({paired, row});
      if (unpaired)
        for (int row = dedupe || !protein || !paired ? 0 : 1; row < uDepth; ++row) {
          std::string_view sv(unpaired->rowSeq(row) + from, (size_t)w);
          if (row > 0 && allGaps(sv)) continue;
          kept.push_back({unpaired, row});
        }
    }
    lists[k] = std::move(kept);
  };

  if (totalWork >= (size_t)256 * 1024 && (pDepth + uDepth) >= 256 && (dedupe == 1 || dedupe == 2)) {
    // Stage 1: parallelize row hashing (and gap-stripping for dedupe == 2) across all cores even for 1..2 chains.
    for (size_t k = 0; k < nRanges; ++k) {
      const auto& range = ranges[k];
      const int from = range.from, w = range.to - from;
      const bool protein = !columnKinds || from >= (int)columnKinds->size() || (*columnKinds)[from] == "protein";
      if (!protein) { runRangeSingle(k); continue; }
      const size_t nP = (size_t)pDepth;
      const size_t nU = (size_t)uDepth;
      const size_t nAll = nP + nU;
      if (dedupe == 1) {
        std::vector<uint64_t> hashes(nAll, 0);
        std::vector<uint8_t> skip(nAll, 0);
        parallelFor(nAll, 256, [&](size_t lo, size_t hi, size_t) {
          for (size_t idx = lo; idx < hi; ++idx) {
            if (idx < nP) {
              hashes[idx] = hashBytes(paired->rowSeq((int)idx) + from, (size_t)w);
            } else {
              const int row = (int)(idx - nP);
              const char* p = unpaired->rowSeq(row) + from;
              if (row > 0 && allGaps(std::string_view(p, (size_t)w))) { skip[idx] = 1; continue; }
              hashes[idx] = hashBytes(p, (size_t)w);
            }
          }
        });
        FixedSliceSet seen;
        seen.init(nAll, paired ? (const char*)paired->seq.data() : nullptr, (size_t)length,
                  unpaired ? (const char*)unpaired->seq.data() : nullptr, (size_t)length, (size_t)from, (size_t)w);
        std::vector<Ref> kept;
        kept.reserve(nAll);
        for (size_t idx = 0; idx < nAll; ++idx) {
          if (idx + 16 < nAll && !skip[idx + 16]) seen.prefetchSlot(hashes[idx + 16]);
          if (skip[idx]) continue;
          if (idx < nP) {
            if (seen.insertWithHash(1, (int)idx, hashes[idx])) kept.push_back({paired, (int)idx});
          } else {
            const int row = (int)(idx - nP);
            if (seen.insertWithHash(2, row, hashes[idx])) kept.push_back({unpaired, row});
          }
        }
        lists[k] = std::move(kept);
      } else {
        // dedupe == 2: parallel AVX2/scalar gap stripping + hashing into chunk-local compact slabs.
        const size_t nChunks = std::min<size_t>(16, std::max<size_t>(2, nAll / 512));
        struct StripChunk {
          std::vector<char> slab;
          std::vector<size_t> off;
          std::vector<uint32_t> len;
          std::vector<uint64_t> hash;
          std::vector<uint8_t> skip;
          size_t lo = 0, hi = 0;
        };
        std::vector<StripChunk> chunks(nChunks);
        const size_t perChunk = (nAll + nChunks - 1) / nChunks;
        for (size_t c = 0; c < nChunks; ++c) {
          chunks[c].lo = std::min(nAll, c * perChunk);
          chunks[c].hi = std::min(nAll, chunks[c].lo + perChunk);
        }
        parallelFor(nChunks, 1, [&](size_t cLo, size_t cHi, size_t) {
          std::vector<char> tmp((size_t)w);
          for (size_t c = cLo; c < cHi; ++c) {
            auto& ch = chunks[c];
            const size_t cnt = ch.hi - ch.lo;
            if (cnt == 0) continue;
            ch.slab.reserve(cnt * (size_t)std::max(1, w));
            ch.off.resize(cnt, 0);
            ch.len.resize(cnt, 0);
            ch.hash.resize(cnt, 0);
            ch.skip.assign(cnt, 0);
            for (size_t i = 0; i < cnt; ++i) {
              const size_t idx = ch.lo + i;
              const char* p = nullptr;
              if (idx < nP) {
                p = paired->rowSeq((int)idx) + from;
              } else {
                const int row = (int)(idx - nP);
                p = unpaired->rowSeq(row) + from;
                if (row > 0 && allGaps(std::string_view(p, (size_t)w))) { ch.skip[i] = 1; continue; }
              }
              const size_t kl = stripGapsToDst(p, (size_t)w, tmp.data());
              ch.off[i] = ch.slab.size();
              ch.len[i] = (uint32_t)kl;
              ch.slab.insert(ch.slab.end(), tmp.data(), tmp.data() + kl);
              ch.hash[i] = hashBytes(tmp.data(), kl);
            }
          }
        });
        ArenaStringSet seen;
        seen.init(nAll, nAll * (size_t)std::max(1, w / 2));
        std::vector<Ref> kept;
        kept.reserve(nAll);
        for (size_t c = 0; c < nChunks; ++c) {
          auto& ch = chunks[c];
          const size_t cnt = ch.hi - ch.lo;
          for (size_t i = 0; i < cnt; ++i) {
            if (i + 16 < cnt && !ch.skip[i + 16]) seen.prefetchSlot(ch.hash[i + 16]);
            if (ch.skip[i]) continue;
            if (seen.insertWithHash(ch.slab.data() + ch.off[i], ch.len[i], ch.hash[i])) {
              const size_t idx = ch.lo + i;
              if (idx < nP) kept.push_back({paired, (int)idx});
              else kept.push_back({unpaired, (int)(idx - nP)});
            }
          }
          std::vector<char>().swap(ch.slab);
        }
        lists[k] = std::move(kept);
      }
    }
  } else if (nRanges >= 2 && totalWork >= (size_t)256 * 1024) {
    parallelFor(nRanges, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) runRangeSingle(k);
    });
  } else {
    for (size_t k = 0; k < nRanges; ++k) runRangeSingle(k);
  }

  int depth = 0;
  for (auto& rows : lists) depth = std::max(depth, (int)rows.size());
  FlatA3m out;
  out.length = length;
  out.depth = depth;
  const size_t total = (size_t)depth * (size_t)length;
  out.seq.reserve(total);
  out.del8.reserve(total);
  out.seq.setSize(total);
  out.del8.setSize(total);
  const bool hasOv = (paired && paired->hasOverflow()) || (unpaired && unpaired->hasOverflow());
  std::mutex ovMu;
  auto scatterRows = [&](size_t lo, size_t hi, size_t) {
    std::vector<std::pair<size_t, int>> localOv;
    for (size_t row = lo; row < hi; ++row) {
      const size_t dstBase = row * (size_t)length;
      uint8_t* dstS = out.seq.data() + dstBase;
      uint8_t* dstD = out.del8.data() + dstBase;
      for (size_t k = 0; k < nRanges; ++k) {
        const int from = ranges[k].from, w = ranges[k].to - from;
        if ((int)row < (int)lists[k].size()) {
          const Ref ref = lists[k][row];
          copyFlatRow(*ref.src, ref.row, from, w, dstS + from, dstD + from, dstBase + (size_t)from,
                      hasOv ? localOv : out.delOverflow);
        } else {
          std::memset(dstS + from, '-', (size_t)w);
          std::memset(dstD + from, 0, (size_t)w);
        }
      }
    }
    if (hasOv && !localOv.empty()) {
      std::lock_guard<std::mutex> lk(ovMu);
      out.delOverflow.insert(out.delOverflow.end(), localOv.begin(), localOv.end());
    }
  };
  if (total >= (size_t)512 * 1024) parallelFor((size_t)depth, 256, scatterRows);
  else scatterRows(0, (size_t)depth, 0);
  if (hasOv && !out.delOverflow.empty()) {
    std::sort(out.delOverflow.begin(), out.delOverflow.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
  }
  return out;
}

inline void encodeFlatInPlace(FlatA3m& f,
                              const std::vector<uint8_t>& colKind,
                              const std::array<int8_t, 256>& protLut,
                              const std::array<int8_t, 256>& rnaLut,
                              const std::array<int8_t, 256>& dnaLut) {
  const int rows = f.depth;
  const int L = f.length;
  if (rows <= 0 || L <= 0) return;
  struct KindSpan { int from, len; uint8_t kind; };
  std::vector<KindSpan> spans;
  if (colKind.empty()) {
    spans.push_back({0, L, 0});
  } else {
    for (int c = 0; c < L; ++c) {
      const uint8_t k = colKind[(size_t)c];
      if (spans.empty() || spans.back().kind != k) spans.push_back({c, 1, k});
      else ++spans.back().len;
    }
  }
  uint8_t* base = f.seq.data();
  auto runRows = [&](size_t lo, size_t hi, size_t) {
    for (size_t r = lo; r < hi; ++r) {
      char* p = (char*)base + r * (size_t)L;
      int8_t* d = (int8_t*)p;
      for (const auto& sp : spans) {
        const auto& lut = sp.kind == 0 ? protLut : (sp.kind == 1 ? rnaLut : dnaLut);
        encodeUniformRange(p + sp.from, sp.len, lut, d + sp.from);
      }
    }
  };
  if ((size_t)rows * (size_t)L >= (size_t)128 * 1024 && rows >= 128)
    parallelFor((size_t)rows, 128, runRows);
  else
    runRows(0, (size_t)rows, 0);
}

inline void encodeRowCharsToCodes(const char* src, int L,
                                  const uint8_t* colKind,
                                  const std::array<int8_t, 256>& protLut,
                                  const std::array<int8_t, 256>& rnaLut,
                                  const std::array<int8_t, 256>& dnaLut,
                                  int8_t* dst) noexcept {
  if (!colKind) {
    encodeUniformRange(src, L, protLut, dst);
    return;
  }
  int c = 0;
  while (c < L) {
    const uint8_t k = colKind[c];
    int e = c + 1;
    while (e < L && colKind[e] == k) ++e;
    const auto& lut = k == 0 ? protLut : (k == 1 ? rnaLut : dnaLut);
    encodeUniformRange(src + c, e - c, lut, dst + c);
    c = e;
  }
}

inline void writeDelFloatRow(const uint8_t* srcD, size_t baseCell, int L,
                             const std::vector<std::pair<size_t, int>>& ov, bool hasOv,
                             float* dst) noexcept {
  if (!hasOv) {
    int c = 0;
#if LF_MSA_SSE2
    const __m128i z = _mm_setzero_si128();
    for (; c + 16 <= L; c += 16) {
      const __m128i b = _mm_loadu_si128((const __m128i*)(srcD + c));
      const __m128i lo16 = _mm_unpacklo_epi8(b, z);
      const __m128i hi16 = _mm_unpackhi_epi8(b, z);
      _mm_storeu_ps(dst + c + 0, _mm_cvtepi32_ps(_mm_unpacklo_epi16(lo16, z)));
      _mm_storeu_ps(dst + c + 4, _mm_cvtepi32_ps(_mm_unpackhi_epi16(lo16, z)));
      _mm_storeu_ps(dst + c + 8, _mm_cvtepi32_ps(_mm_unpacklo_epi16(hi16, z)));
      _mm_storeu_ps(dst + c + 12, _mm_cvtepi32_ps(_mm_unpackhi_epi16(hi16, z)));
    }
#endif
    for (; c < L; ++c) dst[c] = (float)srcD[c];
  } else {
    for (int c = 0; c < L; ++c) {
      dst[c] = srcD[c] < 255 ? (float)srcD[c] : (float)lookupOverflow(ov, baseCell + (size_t)c);
    }
  }
}

inline void writeCodesIntRow(const int8_t* src, int L, int* dst) noexcept {
  int c = 0;
#if LF_MSA_SSE2
  const __m128i z = _mm_setzero_si128();
  for (; c + 16 <= L; c += 16) {
    const __m128i b = _mm_loadu_si128((const __m128i*)(src + c));
    // All MSA codes are non-negative (0..30), so zero-extension == sign-extension.
    const __m128i lo16 = _mm_unpacklo_epi8(b, z);
    const __m128i hi16 = _mm_unpackhi_epi8(b, z);
    _mm_storeu_si128((__m128i*)(dst + c + 0), _mm_unpacklo_epi16(lo16, z));
    _mm_storeu_si128((__m128i*)(dst + c + 4), _mm_unpackhi_epi16(lo16, z));
    _mm_storeu_si128((__m128i*)(dst + c + 8), _mm_unpacklo_epi16(hi16, z));
    _mm_storeu_si128((__m128i*)(dst + c + 12), _mm_unpackhi_epi16(hi16, z));
  }
#endif
  for (; c < L; ++c) dst[c] = (int)src[c];
}

inline void writeDelClippedRow(const uint8_t* srcD, int L, uint8_t clipMax, uint8_t* dst) noexcept {
  if (clipMax >= 255) {
    std::memcpy(dst, srcD, (size_t)L);
    return;
  }
  int c = 0;
#if LF_MSA_SSE2
  const __m128i mx = _mm_set1_epi8((char)clipMax);
  for (; c + 16 <= L; c += 16) {
    const __m128i v = _mm_loadu_si128((const __m128i*)(srcD + c));
    _mm_storeu_si128((__m128i*)(dst + c), _mm_min_epu8(v, mx));
  }
#endif
  for (; c < L; ++c) dst[c] = srcD[c] < clipMax ? srcD[c] : clipMax;
}
}  // namespace detail

inline MsaRows af3MsaFromA3m(const Alignment& alignment, const std::vector<std::string>* columnKinds,
                             int mainMsaCap = 0, const std::vector<int>* chainOfColumn = nullptr,
                             bool protenixUnpairedMsa = false, bool rf3ProfileMsa = false, bool if2ProfileMsa = false,
                             int pairing = -1, const std::string* expectedQuery = nullptr,   // (pairing: AF3's need_msa_pairing)
                             bool mainMsaKeepRepeats = false, bool dedupeUnpaired = false) {
  static const std::array<int8_t, 256> PROT_LUT = [] {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) { int c = af3MsaCode((char)i); t[i] = (int8_t)(c >= 0 ? c : 20); }
    return t;
  }();
  static const std::array<int8_t, 256> RNA_LUT = [] {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) { int c = nucleicMsaCode("rna", (char)i); t[i] = (int8_t)(c >= 0 ? c : 30); }
    return t;
  }();
  static const std::array<int8_t, 256> DNA_LUT = [] {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) { int c = nucleicMsaCode("dna", (char)i); t[i] = (int8_t)(c >= 0 ? c : 30); }
    return t;
  }();
  std::vector<uint8_t> colKind;
  if (columnKinds) {
    colKind.resize(columnKinds->size(), 0);
    for (size_t c = 0; c < columnKinds->size(); ++c) {
      if ((*columnKinds)[c] == "rna") colKind[c] = 1;
      else if ((*columnKinds)[c] == "dna") colKind[c] = 2;
    }
  }
  const uint8_t* ckPtr = colKind.empty() ? nullptr : colKind.data();
  auto codeOfChar = [&](unsigned char ch, int column) -> int8_t {
    if (!ckPtr) return PROT_LUT[ch];
    const uint8_t k = ckPtr[column];
    return k == 0 ? PROT_LUT[ch] : k == 1 ? RNA_LUT[ch] : DNA_LUT[ch];
  };
  struct Parsed { bool ok = false; detail::FlatA3m a; };
  auto parse = [&](bool has, const std::string& text, size_t threads = 8) {
    Parsed p;
    if (!has || detail::isBlankView(text)) return p;
    if (!detail::tryParseA3mFlat(text, columnKinds != nullptr, p.a, threads))
      p.a = detail::flatOf(parseA3m(text, columnKinds != nullptr));   // (which names what is wrong with the text)
    if (columnKinds && p.a.length != (int)columnKinds->size())
      throw std::runtime_error("the alignment is " + std::to_string(p.a.length) + " columns and its chains " + std::to_string(columnKinds->size()));
    if (chainOfColumn && (int)chainOfColumn->size() < p.a.length)
      throw std::runtime_error("the alignment has " + std::to_string(p.a.length) + " columns and the chains " +
                               std::to_string(chainOfColumn->size()) + ": it is not this sequence's alignment");
    if (expectedQuery) {
      if (p.a.length != (int)expectedQuery->size()) throw std::runtime_error("MSA query has wrong aligned length");
      const char* q0 = p.a.rowSeq(0);
      for (int c = 0; c < p.a.length; ++c)
        if ((int)codeOfChar((unsigned char)q0[c], c) != (int)codeOfChar((unsigned char)(*expectedQuery)[c], c))
          throw std::runtime_error("MSA query is not its sequence");
    }
    p.ok = true;
    return p;
  };
  Parsed paired, unpaired, profileBlock;
  if (alignment.blocks && alignment.hasPaired && alignment.hasUnpaired &&
      alignment.paired.size() >= (size_t)512 * 1024 && alignment.unpaired.size() >= (size_t)512 * 1024) {
    std::exception_ptr pairedErr;
    std::thread pairedTh([&]() {
      try { paired = parse(alignment.hasPaired, alignment.paired, 4); }   // (four threads each: eight in all)
      catch (...) { pairedErr = std::current_exception(); }
    });
    std::exception_ptr unpErr;
    try { unpaired = parse(alignment.hasUnpaired, alignment.unpaired, 4); }
    catch (...) { unpErr = std::current_exception(); }
    pairedTh.join();
    if (pairedErr) std::rethrow_exception(pairedErr);
    if (unpErr) std::rethrow_exception(unpErr);
    profileBlock = parse(alignment.hasUnpairedProfile, alignment.unpairedProfile);
  } else {
    paired = alignment.blocks ? parse(alignment.hasPaired, alignment.paired) : Parsed{};
    unpaired = alignment.blocks ? parse(alignment.hasUnpaired, alignment.unpaired) : parse(true, alignment.single);
    profileBlock = alignment.blocks ? parse(alignment.hasUnpairedProfile, alignment.unpairedProfile) : Parsed{};
  }
  if (paired.ok && unpaired.ok && paired.a.length != unpaired.a.length)
    throw std::runtime_error("paired and unpaired alignments have different lengths (" +
                             std::to_string(paired.a.length) + " vs " + std::to_string(unpaired.a.length) + ")");
  if (profileBlock.ok && unpaired.ok && profileBlock.a.length != unpaired.a.length)
    throw std::runtime_error("profile and unpaired alignments have different lengths (" +
                             std::to_string(profileBlock.a.length) + " vs " + std::to_string(unpaired.a.length) + ")");
  if (profileBlock.ok && paired.ok && profileBlock.a.length != paired.a.length)
    throw std::runtime_error("profile and paired alignments have different lengths (" +
                             std::to_string(profileBlock.a.length) + " vs " + std::to_string(paired.a.length) + ")");
  if (mainMsaCap > 0) {                           // (openbind0's main MSA: the unpaired block and the profile's rows)
    if (unpaired.ok) unpaired.a = detail::capMainMsaFlat(unpaired.a, mainMsaCap, chainOfColumn, columnKinds, mainMsaKeepRepeats);
    if (profileBlock.ok) profileBlock.a = detail::capMainMsaFlat(profileBlock.a, mainMsaCap, chainOfColumn, columnKinds, mainMsaKeepRepeats);
  }
  if (protenixUnpairedMsa && (unpaired.ok || paired.ok)) {   // (protenix, opendde: pairedIntoUnpaired)
    const detail::FlatA3m* p = paired.ok ? &paired.a : nullptr;
    unpaired.a = detail::pairedIntoUnpairedFlat(unpaired.ok ? &unpaired.a : nullptr, p, chainOfColumn, columnKinds); unpaired.ok = true;
    if (profileBlock.ok) profileBlock.a = detail::pairedIntoUnpairedFlat(&profileBlock.a, p, chainOfColumn, columnKinds);
  }
  // helixfold3: each protein chain's unpaired rows deduplicated ignoring insertions (AF2's make_msa_features; colabfold-jax
  // model_features.py dedupe_unpaired_msa), the paired block as given
  if (dedupeUnpaired && unpaired.ok) {
    unpaired.a = detail::pairedIntoUnpairedFlat(&unpaired.a, nullptr, chainOfColumn, columnKinds);
    if (profileBlock.ok) profileBlock.a = detail::pairedIntoUnpairedFlat(&profileBlock.a, nullptr, chainOfColumn, columnKinds);
  }
  if (rf3ProfileMsa && paired.ok) {   // (rf3: the profile over each chain's query, paired and unpaired rows - msa-features.js)
    profileBlock.a = detail::pairedIntoUnpairedFlat(profileBlock.ok ? &profileBlock.a : (unpaired.ok ? &unpaired.a : nullptr), &paired.a,
                                                    chainOfColumn, columnKinds, 0);
    profileBlock.ok = true;
  }
  if (if2ProfileMsa && paired.ok) {   // (intellifold2: each chain's own sequences, repeats gone - msa-features.js)
    profileBlock.a = detail::pairedIntoUnpairedFlat(profileBlock.ok ? &profileBlock.a : (unpaired.ok ? &unpaired.a : nullptr), &paired.a,
                                                    chainOfColumn, columnKinds, 2);
    profileBlock.ok = true;
  }
  auto fillProfileFromFlat = [&](MsaRows& out, const detail::FlatA3m& pf) {
    const int D = pf.depth;
    const int L = pf.length;
    out.profileMsa.resize((size_t)D);
    out.profileDeletionMatrix.resize((size_t)D);
    const bool hasOv = pf.hasOverflow();
    auto run = [&](size_t lo, size_t hi, size_t) {
      for (size_t r = lo; r < hi; ++r) {
        std::vector<int> codes((size_t)L);
        std::vector<float> del((size_t)L);
        const char* s = (const char*)pf.seq.data() + r * (size_t)L;
        if (!ckPtr) {
          for (int c = 0; c < L; ++c) codes[c] = (int)PROT_LUT[(unsigned char)s[c]];
        } else {
          for (int c = 0; c < L; ++c) codes[c] = (int)codeOfChar((unsigned char)s[c], c);
        }
        detail::writeDelFloatRow(pf.del8.data() + r * (size_t)L, r * (size_t)L, L, pf.delOverflow, hasOv, del.data());
        out.profileMsa[r] = std::move(codes);
        out.profileDeletionMatrix[r] = std::move(del);
      }
    };
    if ((size_t)D * (size_t)L >= (size_t)512 * 1024) detail::parallelFor((size_t)D, 256, run);
    else run(0, (size_t)D, 0);
  };
  // 🔴 OpenBind-0 IS OpenFold3 v0.5.0, AND ITS PAIRED ROWS ARE NOT AF3's: a precomputed (ColabFold) paired alignment is
  // taken AS GIVEN - row-aligned by the server, cropped to max_rows_paired 8,191 with no hit filter - behind one query
  // row, and each chain's main rows (capped and deduplicated above, as create_main does) lose those its own paired rows
  // repeat, the stack cut at max_rows 16,384 (sample_processing/msa.py create_paired_from_precomputed, create_main;
  // featurization/msa.py). AF3's two-chain hit rule had cut 9yw4's paired block to 6,443 rows where OpenFold3 keeps
  // 8,191; held to OpenFold3's own featuriser row for row.
  if (mainMsaCap > 0 && paired.ok && pairing != 0) {
    const int maxRows = 16384, maxPaired = 8191;
    struct Range { int from, to; };
    std::vector<Range> ranges;
    for (int c = 0, last = -1; c < paired.a.length; ++c) {
      int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
      if (ranges.empty() || chain != last) ranges.push_back({c, c});
      ranges.back().to = c + 1; last = chain;
    }
    const int nPaired = std::min(paired.a.depth, maxPaired);   // (its own query, row 0, included: create_paired's truncate)
    MsaRows out;
    const detail::FlatA3m& query = unpaired.ok ? unpaired.a : paired.a;   // (its row: the exporter's own query row 0, above these)
    const int L = paired.a.length;
    std::vector<std::vector<int>> lists;
    lists.reserve(ranges.size());
    int depth = 0;
    for (auto& r : ranges) {
      const int from = r.from, w = r.to - from;
      // (the query is its own row above: a main row repeating it goes too)
      detail::FixedSliceSet inPaired;
      inPaired.init((size_t)nPaired + 1, (const char*)query.seq.data(), (size_t)L,
                    (const char*)paired.a.seq.data(), (size_t)L, (size_t)from, (size_t)w);
      inPaired.insert(1, 0);
      for (int row = 0; row < nPaired; ++row) inPaired.insert(2, row);
      std::vector<int> rows;
      if (unpaired.ok) {
        rows.reserve((size_t)unpaired.a.depth);
        for (int row = 0; row < unpaired.a.depth; ++row) {
          const char* p = unpaired.a.rowSeq(row) + from;
          if (row > 0 && detail::allGaps(std::string_view(p, (size_t)w))) continue;    // (capMainMsa's pad)
          if (inPaired.contains(p)) continue;
          rows.push_back(row);
        }
      }
      depth = std::max(depth, (int)rows.size());
      lists.push_back(std::move(rows));
    }
    depth = std::min(depth, std::max(0, maxRows - nPaired - 1));
    const size_t totalMsa = (size_t)(nPaired + depth);
    out.msa.resize(totalMsa);
    out.deletionMatrix.resize(totalMsa);
    auto fillPaired = [&](size_t lo, size_t hi, size_t) {
      for (size_t r = lo; r < hi; ++r) {
        std::vector<int8_t> codes((size_t)L);
        std::vector<uint8_t> d((size_t)L);
        detail::encodeRowCharsToCodes(paired.a.rowSeq((int)r), L, ckPtr, PROT_LUT, RNA_LUT, DNA_LUT, codes.data());
        std::memcpy(d.data(), paired.a.rowDel((int)r), (size_t)L);
        out.msa[r] = std::move(codes);
        out.deletionMatrix[r] = std::move(d);
      }
    };
    if ((size_t)nPaired * (size_t)L >= (size_t)512 * 1024) detail::parallelFor((size_t)nPaired, 256, fillPaired);
    else fillPaired(0, (size_t)nPaired, 0);
    out.unpairedFrom = depth == 0 ? 0 : nPaired + 1;
    auto fillUnpaired = [&](size_t lo, size_t hi, size_t) {
      for (size_t r = lo; r < hi; ++r) {
        const int row = (int)r;
        std::vector<int8_t> codes((size_t)L, (int8_t)21);
        std::vector<uint8_t> d((size_t)L, 0);
        for (size_t k = 0; k < ranges.size(); ++k) {
          if (row < (int)lists[k].size()) {
            const int src = lists[k][row];
            const int from = ranges[k].from, w = ranges[k].to - from;
            detail::encodeRowCharsToCodes(unpaired.a.rowSeq(src) + from, w, ckPtr ? ckPtr + from : nullptr,
                                          PROT_LUT, RNA_LUT, DNA_LUT, codes.data() + from);
            std::memcpy(d.data() + from, unpaired.a.rowDel(src) + from, (size_t)w);
          }
        }
        out.msa[(size_t)nPaired + r] = std::move(codes);
        out.deletionMatrix[(size_t)nPaired + r] = std::move(d);
      }
    };
    if ((size_t)depth * (size_t)L >= (size_t)512 * 1024) detail::parallelFor((size_t)depth, 256, fillUnpaired);
    else fillUnpaired(0, (size_t)depth, 0);
    if (profileBlock.ok) fillProfileFromFlat(out, profileBlock.a);
    else if (unpaired.ok) fillProfileFromFlat(out, unpaired.a);
    out.hasProfile = true;
    return out;
  }
  MsaRows out;
  // AF3's pairing rule (msa-features.js): no paired MSA without it; with it each chain's unpaired rows that repeat its
  // query or a paired row go. Protenix's / OpenDDE's unpaired MSA carries their paired rows by design and is left as is
  Parsed pairedRows = pairing == 0 && !protenixUnpairedMsa ? Parsed{} : std::move(paired);
  const bool resolved = pairing == 1 && unpaired.ok && !protenixUnpairedMsa;

  // Encode unpaired and paired buffers in place (zero extra 15 MB copy/alloc!).
  if (unpaired.ok) detail::encodeFlatInPlace(unpaired.a, colKind, PROT_LUT, RNA_LUT, DNA_LUT);
  if (pairedRows.ok) detail::encodeFlatInPlace(pairedRows.a, colKind, PROT_LUT, RNA_LUT, DNA_LUT);

  std::vector<int> pairedOrder;
  if (pairedRows.ok) {
    if (resolved) {
      struct Range { int chain, from, to; };
      std::vector<Range> ranges;
      for (int c = 0; c < pairedRows.a.length; ++c) {
        int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
        if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
        ranges.back().to = c + 1;
      }
      std::vector<std::pair<int, int>> order;   // (row, hits)
      order.reserve((size_t)pairedRows.a.depth);
      for (int row = 1; row < pairedRows.a.depth; ++row) {
        int k = 0;
        const int8_t* s = pairedRows.a.rowCodes(row);
        for (auto& r : ranges) {
          if (!detail::allGapsCode21(s + r.from, (size_t)(r.to - r.from))) ++k;
        }
        if (k >= 2) order.push_back({row, k});
      }
      std::stable_sort(order.begin(), order.end(), [](auto& a, auto& b) { return a.second > b.second; });
      pairedOrder.reserve(order.size() + 1);
      pairedOrder.push_back(0);
      for (auto& o : order) pairedOrder.push_back(o.first);
    } else {
      pairedOrder.resize((size_t)pairedRows.a.depth);
      for (int i = 0; i < pairedRows.a.depth; ++i) pairedOrder[(size_t)i] = i;
    }
  }

  std::vector<std::pair<int, int>> dedupRanges;  // (from, to)
  std::vector<std::vector<int>> dedupLists;
  int dedupDepth = unpaired.ok ? unpaired.a.depth : 0;
  if (resolved) {
    // (against the paired block as AF3 keeps it: create_paired_features' all_rows[:max_paired_sequences], the query
    // included - 9yrb's paired alignment runs past 8,192 rows, and a sequence only beyond the cap stays unpaired there)
    const bool fromJob = columnKinds != nullptr;      // (only a job's alignments name their columns' kinds)
    const int L = unpaired.a.length;
    struct Range { int chain, from, to; };
    std::vector<Range> ranges;
    for (int c = 0; c < L; ++c) {
      int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
      if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
      ranges.back().to = c + 1;
    }
    const int pDepth = pairedRows.ok ? std::min((int)pairedOrder.size(), 16384 / 2) : 0;
    dedupRanges.resize(ranges.size());
    dedupLists.resize(ranges.size());
    for (size_t k = 0; k < ranges.size(); ++k) dedupRanges[k] = {ranges[k].from, ranges[k].to};
    const int8_t* uBase = (const int8_t*)unpaired.a.seq.data();
    const int8_t* pBase = pairedRows.ok ? (const int8_t*)pairedRows.a.seq.data() : nullptr;
    const size_t nRanges = ranges.size();
    const int uDepth = unpaired.a.depth;
    if ((size_t)uDepth * (size_t)L >= (size_t)512 * 1024 && uDepth >= 256) {
      // Pre-hash unpaired rows in parallel across all cores per chain (full multi-core utilization even for 1..2 chains).
      for (size_t k = 0; k < nRanges; ++k) {
        const int from = ranges[k].from, w = ranges[k].to - from;
        detail::FixedSliceSet seen;
        seen.init((size_t)pDepth + 1, (const char*)uBase, (size_t)L,
                  (const char*)pBase, (size_t)L, (size_t)from, (size_t)w);
        seen.insert(1, 0);
        if (pDepth >= 256) {
          std::vector<uint64_t> pHashes((size_t)pDepth);
          detail::parallelFor((size_t)pDepth, 256, [&](size_t lo, size_t hi, size_t) {
            for (size_t i = lo; i < hi; ++i) {
              pHashes[i] = detail::hashBytes(pBase + (size_t)pairedOrder[i] * (size_t)L + (size_t)from, (size_t)w);
            }
          });
          for (int i = 0; i < pDepth; ++i) {
            if (i + 16 < pDepth) seen.prefetchSlot(pHashes[(size_t)(i + 16)]);
            seen.insertWithHash(2, pairedOrder[(size_t)i], pHashes[(size_t)i]);
          }
        } else {
          for (int i = 0; i < pDepth; ++i) seen.insert(2, pairedOrder[(size_t)i]);
        }
        const size_t nCheck = (size_t)std::max(0, uDepth - 1);
        std::vector<uint8_t> keep(nCheck, 0);
        detail::parallelFor(nCheck, 256, [&](size_t lo, size_t hi, size_t) {
          for (size_t idx = lo; idx < hi; ++idx) {
            const int row = (int)idx + 1;
            const int8_t* rp = uBase + (size_t)row * (size_t)L + (size_t)from;
            if (!fromJob && detail::allGapsCode21(rp, (size_t)w)) continue;
            if (seen.contains((const char*)rp)) continue;
            keep[idx] = 1;
          }
        });
        std::vector<int> rows;
        rows.reserve(nCheck);
        for (size_t idx = 0; idx < nCheck; ++idx) if (keep[idx]) rows.push_back((int)idx + 1);
        while (!rows.empty() && detail::allGapsCode21(uBase + (size_t)rows.back() * (size_t)L + (size_t)from, (size_t)w))
          rows.pop_back();
        dedupLists[k] = std::move(rows);
      }
    } else {
      for (size_t k = 0; k < nRanges; ++k) {
        const int from = ranges[k].from, w = ranges[k].to - from;
        detail::FixedSliceSet seen;
        seen.init((size_t)pDepth + 1, (const char*)uBase, (size_t)L,
                  (const char*)pBase, (size_t)L, (size_t)from, (size_t)w);
        seen.insert(1, 0);
        for (int i = 0; i < pDepth; ++i) seen.insert(2, pairedOrder[(size_t)i]);
        std::vector<int> rows;
        rows.reserve((size_t)std::max(0, uDepth - 1));
        for (int row = 1; row < uDepth; ++row) {
          const int8_t* rp = uBase + (size_t)row * (size_t)L + (size_t)from;
          if (!fromJob && detail::allGapsCode21(rp, (size_t)w)) continue;
          if (seen.contains((const char*)rp)) continue;
          rows.push_back(row);
        }
        while (!rows.empty() && detail::allGapsCode21(uBase + (size_t)rows.back() * (size_t)L + (size_t)from, (size_t)w))
          rows.pop_back();
        dedupLists[k] = std::move(rows);
      }
    }
    dedupDepth = 0;
    for (const auto& rows : dedupLists) dedupDepth = std::max(dedupDepth, (int)rows.size());
  }

  // (msa-features.js: the rows are AF3's whole 16384-row MSA - features.py's crop, paired to half - and the trunk
  // draws num_msa of them afresh every pass, shared/af3/msa-draw.js and msa_draw.h)
  // (on a complex the paired block holds the query once: the paired A3M's own first row carries no species - msa-features.js)
  const int pairedCount = pairedRows.ok ? (int)pairedOrder.size() : 0;
  const int pairedFrom = resolved && pairedRows.ok ? 1 : 0;
  int pairedBlock = !pairedRows.ok ? 1 : pairedCount + 1 - pairedFrom;
  const int msaSize = 16384;
  int pairedPool = !pairedRows.ok ? 0
                   : pairedFrom + std::min(pairedCount - pairedFrom, std::min(pairedBlock, msaSize / 2) - 1);
  int unpairedPool = !unpaired.ok ? 0 : std::min(dedupDepth, msaSize - std::min(pairedBlock, msaSize / 2));
  int unpairedStart = resolved || !pairedRows.ok ? 0 : 1;
  const int nOutPaired = std::max(0, pairedPool - pairedFrom);
  const int nOutUnpaired = std::max(0, unpairedPool - unpairedStart);
  const size_t estMsa = (size_t)nOutPaired + (size_t)nOutUnpaired;
  const int unpairedFrom = nOutPaired + 1;

  // Fill profile from the pre-dedup unpaired block (or separate profile block) before dedupe mutates unpaired.a,
  // avoiding a full deep copy of `unpaired`.
  // Fill profile (from pre-dedup unpaired or separate profile block) and scatter paired/unpaired MSA rows in one barrier.
  const bool profFromBlock = profileBlock.ok;
  const bool profFromUnp = !profFromBlock && unpaired.ok;
  const int nProf = profFromBlock ? profileBlock.a.depth : (profFromUnp ? unpaired.a.depth : 0);
  const int profL = profFromBlock ? profileBlock.a.length : (profFromUnp ? unpaired.a.length : 0);
  const bool profHasOv = profFromBlock ? profileBlock.a.hasOverflow() : (profFromUnp ? unpaired.a.hasOverflow() : false);
  out.profileMsa.resize((size_t)nProf);
  out.profileDeletionMatrix.resize((size_t)nProf);
  out.msa.resize(estMsa);
  out.deletionMatrix.resize(estMsa);

  // (a deletion count is AF3's int8, clipped at 127 - msa-features.js; the profile's rows keep the true count)
  const size_t totalWorkRows = (size_t)nProf + (size_t)nOutPaired + (size_t)nOutUnpaired;
  const size_t pEnd = (size_t)nProf;
  const size_t pairEnd = pEnd + (size_t)nOutPaired;
  const size_t nDedupRanges = dedupRanges.size();
  const int pL = pairedRows.ok ? pairedRows.a.length : 0;
  const int uL = unpaired.ok ? unpaired.a.length : 0;
  auto fusedFill = [&](size_t lo, size_t hi, size_t) {
    // 1. Profile rows [0, pEnd)
    const size_t pLo = lo, pHi = std::min(hi, pEnd);
    for (size_t r = pLo; r < pHi; ++r) {
      std::vector<int> codes((size_t)profL);
      std::vector<float> del((size_t)profL);
      if (profFromBlock) {
        const char* s = (const char*)profileBlock.a.seq.data() + r * (size_t)profL;
        if (!ckPtr) {
          for (int c = 0; c < profL; ++c) codes[c] = (int)PROT_LUT[(unsigned char)s[c]];
        } else {
          for (int c = 0; c < profL; ++c) codes[c] = (int)codeOfChar((unsigned char)s[c], c);
        }
        detail::writeDelFloatRow(profileBlock.a.del8.data() + r * (size_t)profL, r * (size_t)profL, profL,
                                 profileBlock.a.delOverflow, profHasOv, del.data());
      } else {
        detail::writeCodesIntRow(unpaired.a.rowCodes((int)r), profL, codes.data());
        detail::writeDelFloatRow(unpaired.a.del8.data() + r * (size_t)profL, r * (size_t)profL, profL,
                                 unpaired.a.delOverflow, profHasOv, del.data());
      }
      out.profileMsa[r] = std::move(codes);
      out.profileDeletionMatrix[r] = std::move(del);
    }
    // 2. Paired MSA rows [pEnd, pairEnd)
    const size_t prLo = std::max(lo, pEnd), prHi = std::min(hi, pairEnd);
    for (size_t idx = prLo; idx < prHi; ++idx) {
      const size_t i = idx - pEnd;
      const int srcRow = pairedOrder[(size_t)pairedFrom + i];
      std::vector<int8_t> codes((size_t)pL);
      std::vector<uint8_t> del((size_t)pL);
      std::memcpy(codes.data(), pairedRows.a.rowCodes(srcRow), (size_t)pL);
      detail::writeDelClippedRow(pairedRows.a.rowDel(srcRow), pL, 127, del.data());
      out.msa[i] = std::move(codes);
      out.deletionMatrix[i] = std::move(del);
    }
    // 3. Unpaired MSA rows [pairEnd, totalWorkRows)
    const size_t uLo = std::max(lo, pairEnd), uHi = hi;
    if (resolved) {
      for (size_t idx = uLo; idx < uHi; ++idx) {
        const size_t i = idx - pairEnd;
        const int row = unpairedStart + (int)i;
        std::vector<int8_t> codes((size_t)uL, (int8_t)21);
        std::vector<uint8_t> del((size_t)uL, 0);
        for (size_t k = 0; k < nDedupRanges; ++k) {
          if (row < (int)dedupLists[k].size()) {
            const int srcRow = dedupLists[k][row];
            const int from = dedupRanges[k].first, w = dedupRanges[k].second - from;
            std::memcpy(codes.data() + from, unpaired.a.rowCodes(srcRow) + from, (size_t)w);
            detail::writeDelClippedRow(unpaired.a.rowDel(srcRow) + from, w, 127, del.data() + from);
          }
        }
        out.msa[(size_t)nOutPaired + i] = std::move(codes);
        out.deletionMatrix[(size_t)nOutPaired + i] = std::move(del);
      }
    } else {
      for (size_t idx = uLo; idx < uHi; ++idx) {
        const size_t i = idx - pairEnd;
        const int srcRow = unpairedStart + (int)i;
        std::vector<int8_t> codes((size_t)uL);
        std::vector<uint8_t> del((size_t)uL);
        std::memcpy(codes.data(), unpaired.a.rowCodes(srcRow), (size_t)uL);
        detail::writeDelClippedRow(unpaired.a.rowDel(srcRow), uL, 127, del.data());
        out.msa[(size_t)nOutPaired + i] = std::move(codes);
        out.deletionMatrix[(size_t)nOutPaired + i] = std::move(del);
      }
    }
  };
  const int maxL = std::max({profL, pL, uL});
  if (totalWorkRows * (size_t)std::max(1, maxL) >= (size_t)512 * 1024)
    detail::parallelFor(totalWorkRows, 256, fusedFill);
  else
    fusedFill(0, totalWorkRows, 0);
  out.hasProfile = true;
  out.unpairedFrom = nOutUnpaired == 0 ? 0 : unpairedFrom;
  return out;
}

// Core flat MSA assembly taking already-parsed FlatA3m blocks (used by both af3MsaFromA3mFlat and direct per-chain exportAf3 path).
inline FlatMsaRows af3MsaFromPreparsedFlat(bool pairedOk, detail::FlatA3m&& pairedA,
                                           bool unpairedOk, detail::FlatA3m&& unpairedA,
                                           bool profileOk, detail::FlatA3m&& profileA,
                                           const std::vector<std::string>* columnKinds,
                                           int mainMsaCap = 0, const std::vector<int>* chainOfColumn = nullptr,
                                           bool protenixUnpairedMsa = false, bool rf3ProfileMsa = false, bool if2ProfileMsa = false,
                                           int pairing = -1, const std::string* expectedQuery = nullptr,
                                           bool mainMsaKeepRepeats = false, bool dedupeUnpaired = false) {
  static const std::array<int8_t, 256> PROT_LUT = [] {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) { int c = af3MsaCode((char)i); t[i] = (int8_t)(c >= 0 ? c : 20); }
    return t;
  }();
  static const std::array<int8_t, 256> RNA_LUT = [] {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) { int c = nucleicMsaCode("rna", (char)i); t[i] = (int8_t)(c >= 0 ? c : 30); }
    return t;
  }();
  static const std::array<int8_t, 256> DNA_LUT = [] {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) { int c = nucleicMsaCode("dna", (char)i); t[i] = (int8_t)(c >= 0 ? c : 30); }
    return t;
  }();
  std::vector<uint8_t> colKind;
  if (columnKinds) {
    colKind.resize(columnKinds->size(), 0);
    for (size_t c = 0; c < columnKinds->size(); ++c) {
      if ((*columnKinds)[c] == "rna") colKind[c] = 1;
      else if ((*columnKinds)[c] == "dna") colKind[c] = 2;
    }
  }
  const uint8_t* ckPtr = colKind.empty() ? nullptr : colKind.data();
  auto codeOfChar = [&](unsigned char ch, int column) -> int8_t {
    if (!ckPtr) return PROT_LUT[ch];
    const uint8_t k = ckPtr[column];
    return k == 0 ? PROT_LUT[ch] : k == 1 ? RNA_LUT[ch] : DNA_LUT[ch];
  };
  struct Parsed { bool ok = false; detail::FlatA3m a; };
  auto validateParsed = [&](Parsed& p) {
    if (!p.ok) return;
    if (columnKinds && p.a.length != (int)columnKinds->size())
      throw std::runtime_error("the alignment is " + std::to_string(p.a.length) + " columns and its chains " + std::to_string(columnKinds->size()));
    if (chainOfColumn && (int)chainOfColumn->size() < p.a.length)
      throw std::runtime_error("the alignment has " + std::to_string(p.a.length) + " columns and the chains " +
                               std::to_string(chainOfColumn->size()) + ": it is not this sequence's alignment");
    if (expectedQuery) {
      if (p.a.length != (int)expectedQuery->size()) throw std::runtime_error("MSA query has wrong aligned length");
      const char* q0 = p.a.rowSeq(0);
      for (int c = 0; c < p.a.length; ++c)
        if ((int)codeOfChar((unsigned char)q0[c], c) != (int)codeOfChar((unsigned char)(*expectedQuery)[c], c))
          throw std::runtime_error("MSA query is not its sequence");
    }
  };
  Parsed paired{pairedOk, std::move(pairedA)};
  Parsed unpaired{unpairedOk, std::move(unpairedA)};
  Parsed profileBlock{profileOk, std::move(profileA)};
  validateParsed(paired);
  validateParsed(unpaired);
  validateParsed(profileBlock);
  if (paired.ok && unpaired.ok && paired.a.length != unpaired.a.length)
    throw std::runtime_error("paired and unpaired alignments have different lengths (" +
                             std::to_string(paired.a.length) + " vs " + std::to_string(unpaired.a.length) + ")");
  if (profileBlock.ok && unpaired.ok && profileBlock.a.length != unpaired.a.length)
    throw std::runtime_error("profile and unpaired alignments have different lengths (" +
                             std::to_string(profileBlock.a.length) + " vs " + std::to_string(unpaired.a.length) + ")");
  if (profileBlock.ok && paired.ok && profileBlock.a.length != paired.a.length)
    throw std::runtime_error("profile and paired alignments have different lengths (" +
                             std::to_string(profileBlock.a.length) + " vs " + std::to_string(paired.a.length) + ")");

  if (mainMsaCap > 0) {
    if (unpaired.ok) unpaired.a = detail::capMainMsaFlatMove(std::move(unpaired.a), mainMsaCap, chainOfColumn, columnKinds, mainMsaKeepRepeats);
    if (profileBlock.ok) profileBlock.a = detail::capMainMsaFlatMove(std::move(profileBlock.a), mainMsaCap, chainOfColumn, columnKinds, mainMsaKeepRepeats);
  }
  if (protenixUnpairedMsa && (unpaired.ok || paired.ok)) {
    const detail::FlatA3m* p = paired.ok ? &paired.a : nullptr;
    unpaired.a = detail::pairedIntoUnpairedFlat(unpaired.ok ? &unpaired.a : nullptr, p, chainOfColumn, columnKinds); unpaired.ok = true;
    if (profileBlock.ok) profileBlock.a = detail::pairedIntoUnpairedFlat(&profileBlock.a, p, chainOfColumn, columnKinds);
  }
  if (dedupeUnpaired && unpaired.ok) {
    unpaired.a = detail::pairedIntoUnpairedFlat(&unpaired.a, nullptr, chainOfColumn, columnKinds);
    if (profileBlock.ok) profileBlock.a = detail::pairedIntoUnpairedFlat(&profileBlock.a, nullptr, chainOfColumn, columnKinds);
  }
  if (rf3ProfileMsa && paired.ok) {
    profileBlock.a = detail::pairedIntoUnpairedFlat(profileBlock.ok ? &profileBlock.a : (unpaired.ok ? &unpaired.a : nullptr), &paired.a,
                                                    chainOfColumn, columnKinds, 0);
    profileBlock.ok = true;
  }
  if (if2ProfileMsa && paired.ok) {
    profileBlock.a = detail::pairedIntoUnpairedFlat(profileBlock.ok ? &profileBlock.a : (unpaired.ok ? &unpaired.a : nullptr), &paired.a,
                                                    chainOfColumn, columnKinds, 2);
    profileBlock.ok = true;
  }
  if (mainMsaCap > 0 && paired.ok && pairing != 0) {
    const int maxRows = 16384, maxPaired = 8191;
    struct Range { int from, to; };
    std::vector<Range> ranges;
    for (int c = 0, last = -1; c < paired.a.length; ++c) {
      int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
      if (ranges.empty() || chain != last) ranges.push_back({c, c});
      ranges.back().to = c + 1; last = chain;
    }
    const int nPaired = std::min(paired.a.depth, maxPaired);
    FlatMsaRows out;
    const detail::FlatA3m& query = unpaired.ok ? unpaired.a : paired.a;
    const int L = paired.a.length;
    const size_t nRanges = ranges.size();
    std::vector<std::vector<int>> lists(nRanges);
    if (unpaired.ok && (size_t)unpaired.a.depth * (size_t)L >= (size_t)256 * 1024 && unpaired.a.depth >= 256) {
      for (size_t k = 0; k < nRanges; ++k) {
        const int from = ranges[k].from, w = ranges[k].to - from;
        detail::FixedSliceSet inPaired;
        inPaired.init((size_t)nPaired + 1, (const char*)query.seq.data(), (size_t)L,
                      (const char*)paired.a.seq.data(), (size_t)L, (size_t)from, (size_t)w);
        inPaired.insert(1, 0);
        if (nPaired >= 256) {
          std::vector<uint64_t> pHashes((size_t)nPaired);
          detail::parallelFor((size_t)nPaired, 256, [&](size_t lo, size_t hi, size_t) {
            for (size_t r = lo; r < hi; ++r) pHashes[r] = detail::hashBytes(paired.a.rowSeq((int)r) + from, (size_t)w);
          });
          for (int row = 0; row < nPaired; ++row) {
            if (row + 16 < nPaired) inPaired.prefetchSlot(pHashes[(size_t)(row + 16)]);
            inPaired.insertWithHash(2, row, pHashes[(size_t)row]);
          }
        } else {
          for (int row = 0; row < nPaired; ++row) inPaired.insert(2, row);
        }
        const size_t uDepth = (size_t)unpaired.a.depth;
        std::vector<uint8_t> keep(uDepth, 0);
        detail::parallelFor(uDepth, 256, [&](size_t lo, size_t hi, size_t) {
          for (size_t ru = lo; ru < hi; ++ru) {
            const char* p = unpaired.a.rowSeq((int)ru) + from;
            if (ru > 0 && detail::allGaps(std::string_view(p, (size_t)w))) continue;
            if (inPaired.contains(p)) continue;
            keep[ru] = 1;
          }
        });
        std::vector<int> rows;
        rows.reserve(uDepth);
        for (size_t ru = 0; ru < uDepth; ++ru) if (keep[ru]) rows.push_back((int)ru);
        lists[k] = std::move(rows);
      }
    } else {
      for (size_t k = 0; k < nRanges; ++k) {
        const int from = ranges[k].from, w = ranges[k].to - from;
        detail::FixedSliceSet inPaired;
        inPaired.init((size_t)nPaired + 1, (const char*)query.seq.data(), (size_t)L,
                      (const char*)paired.a.seq.data(), (size_t)L, (size_t)from, (size_t)w);
        inPaired.insert(1, 0);
        for (int row = 0; row < nPaired; ++row) inPaired.insert(2, row);
        std::vector<int> rows;
        if (unpaired.ok) {
          rows.reserve((size_t)unpaired.a.depth);
          for (int row = 0; row < unpaired.a.depth; ++row) {
            const char* p = unpaired.a.rowSeq(row) + from;
            if (row > 0 && detail::allGaps(std::string_view(p, (size_t)w))) continue;
            if (inPaired.contains(p)) continue;
            rows.push_back(row);
          }
        }
        lists[k] = std::move(rows);
      }
    }
    int depth = 0;
    for (const auto& rows : lists) depth = std::max(depth, (int)rows.size());
    depth = std::min(depth, std::max(0, maxRows - nPaired - 1));
    const size_t totalMsa = (size_t)(nPaired + depth);
    detail::FlatA3m* profSrc = profileBlock.ok ? &profileBlock.a : (unpaired.ok ? &unpaired.a : nullptr);
    const int nProf = profSrc ? profSrc->depth : 0;
    const int profL = profSrc ? profSrc->length : 0;
    out.width = L;
    out.rows = (int)totalMsa;
    out.profileRows = nProf;
    out.profileWidth = profL;
    const size_t msaBytes = totalMsa * (size_t)L;
    const size_t profBytes = (size_t)nProf * (size_t)profL;
    const bool adoptProfDel = profSrc && profBytes > 0 && profSrc->del8.size() == profBytes;
    out.msa.resizeUninitialized(msaBytes);
    out.deletionMatrix.resizeUninitialized(msaBytes);
    out.profileMsa.resizeUninitialized(profBytes);
    if (!adoptProfDel) out.profileDel8.resizeUninitialized(profBytes);
    if (profSrc) out.profileDelOverflow = std::move(profSrc->delOverflow);
    const size_t pEnd = (size_t)nProf;
    const size_t pairEnd = pEnd + (size_t)nPaired;
    const size_t totalWork = pEnd + totalMsa;
    auto fillAll = [&](size_t lo, size_t hi, size_t) {
      const size_t pHi = std::min(hi, pEnd);
      for (size_t r = lo; r < pHi; ++r) {
        detail::encodeRowCharsToCodes(profSrc->rowSeq((int)r), profL, ckPtr, PROT_LUT, RNA_LUT, DNA_LUT,
                                      out.profileMsa.data() + r * (size_t)profL);
        if (!adoptProfDel)
          std::memcpy(out.profileDel8.data() + r * (size_t)profL, profSrc->rowDel((int)r), (size_t)profL);
      }
      const size_t prLo = std::max(lo, pEnd), prHi = std::min(hi, pairEnd);
      for (size_t idx = prLo; idx < prHi; ++idx) {
        const size_t r = idx - pEnd;
        detail::encodeRowCharsToCodes(paired.a.rowSeq((int)r), L, ckPtr, PROT_LUT, RNA_LUT, DNA_LUT,
                                      out.msa.data() + r * (size_t)L);
        std::memcpy(out.deletionMatrix.data() + r * (size_t)L, paired.a.rowDel((int)r), (size_t)L);
      }
      const size_t uLo = std::max(lo, pairEnd);
      for (size_t idx = uLo; idx < hi; ++idx) {
        const int row = (int)(idx - pairEnd);
        const size_t outRow = (size_t)nPaired + (size_t)row;
        int8_t* dstM = out.msa.data() + outRow * (size_t)L;
        uint8_t* dstD = out.deletionMatrix.data() + outRow * (size_t)L;
        std::memset(dstM, 21, (size_t)L);
        std::memset(dstD, 0, (size_t)L);
        for (size_t k = 0; k < nRanges; ++k) {
          if (row < (int)lists[k].size()) {
            const int src = lists[k][row];
            const int from = ranges[k].from, w = ranges[k].to - from;
            detail::encodeRowCharsToCodes(unpaired.a.rowSeq(src) + from, w, ckPtr ? ckPtr + from : nullptr,
                                          PROT_LUT, RNA_LUT, DNA_LUT, dstM + from);
            std::memcpy(dstD + from, unpaired.a.rowDel(src) + from, (size_t)w);
          }
        }
      }
    };
    if (msaBytes + profBytes >= (size_t)512 * 1024) detail::parallelFor(totalWork, 256, fillAll);
    else fillAll(0, totalWork, 0);
    if (adoptProfDel) out.profileDel8.adopt(std::move(profSrc->del8));
    out.unpairedFrom = depth == 0 ? 0 : nPaired + 1;
    out.hasProfile = true;
    return out;
  }
  FlatMsaRows out;
  Parsed pairedRows = pairing == 0 && !protenixUnpairedMsa ? Parsed{} : std::move(paired);
  const bool resolved = pairing == 1 && unpaired.ok && !protenixUnpairedMsa;
  if (unpaired.ok) detail::encodeFlatInPlace(unpaired.a, colKind, PROT_LUT, RNA_LUT, DNA_LUT);
  if (pairedRows.ok) detail::encodeFlatInPlace(pairedRows.a, colKind, PROT_LUT, RNA_LUT, DNA_LUT);

  std::vector<int> pairedOrder;
  if (pairedRows.ok) {
    if (resolved) {
      struct Range { int chain, from, to; };
      std::vector<Range> ranges;
      for (int c = 0; c < pairedRows.a.length; ++c) {
        int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
        if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
        ranges.back().to = c + 1;
      }
      std::vector<std::pair<int, int>> order;
      order.reserve((size_t)pairedRows.a.depth);
      for (int row = 1; row < pairedRows.a.depth; ++row) {
        int k = 0;
        const int8_t* s = pairedRows.a.rowCodes(row);
        for (auto& r : ranges) {
          if (!detail::allGapsCode21(s + r.from, (size_t)(r.to - r.from))) ++k;
        }
        if (k >= 2) order.push_back({row, k});
      }
      std::stable_sort(order.begin(), order.end(), [](auto& a, auto& b) { return a.second > b.second; });
      pairedOrder.reserve(order.size() + 1);
      pairedOrder.push_back(0);
      for (auto& o : order) pairedOrder.push_back(o.first);
    } else {
      pairedOrder.resize((size_t)pairedRows.a.depth);
      for (int i = 0; i < pairedRows.a.depth; ++i) pairedOrder[(size_t)i] = i;
    }
  }

  std::vector<std::pair<int, int>> dedupRanges;
  std::vector<std::vector<int>> dedupLists;
  int dedupDepth = unpaired.ok ? unpaired.a.depth : 0;
  if (resolved) {
    const bool fromJob = columnKinds != nullptr;
    const int L = unpaired.a.length;
    struct Range { int chain, from, to; };
    std::vector<Range> ranges;
    for (int c = 0; c < L; ++c) {
      int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
      if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
      ranges.back().to = c + 1;
    }
    const int pDepth = pairedRows.ok ? std::min((int)pairedOrder.size(), 16384 / 2) : 0;
    dedupRanges.resize(ranges.size());
    dedupLists.resize(ranges.size());
    for (size_t k = 0; k < ranges.size(); ++k) dedupRanges[k] = {ranges[k].from, ranges[k].to};
    const int8_t* uBase = (const int8_t*)unpaired.a.seq.data();
    const int8_t* pBase = pairedRows.ok ? (const int8_t*)pairedRows.a.seq.data() : nullptr;
    const size_t nRanges = ranges.size();
    const int uDepth = unpaired.a.depth;
    if ((size_t)uDepth * (size_t)L >= (size_t)512 * 1024 && uDepth >= 256) {
      // Pre-hash unpaired rows in parallel across all cores per chain (full multi-core utilization even for 1..2 chains).
      for (size_t k = 0; k < nRanges; ++k) {
        const int from = ranges[k].from, w = ranges[k].to - from;
        detail::FixedSliceSet seen;
        seen.init((size_t)pDepth + 1, (const char*)uBase, (size_t)L,
                  (const char*)pBase, (size_t)L, (size_t)from, (size_t)w);
        seen.insert(1, 0);
        if (pDepth >= 256) {
          std::vector<uint64_t> pHashes((size_t)pDepth);
          detail::parallelFor((size_t)pDepth, 256, [&](size_t lo, size_t hi, size_t) {
            for (size_t i = lo; i < hi; ++i) {
              pHashes[i] = detail::hashBytes(pBase + (size_t)pairedOrder[i] * (size_t)L + (size_t)from, (size_t)w);
            }
          });
          for (int i = 0; i < pDepth; ++i) {
            if (i + 16 < pDepth) seen.prefetchSlot(pHashes[(size_t)(i + 16)]);
            seen.insertWithHash(2, pairedOrder[(size_t)i], pHashes[(size_t)i]);
          }
        } else {
          for (int i = 0; i < pDepth; ++i) seen.insert(2, pairedOrder[(size_t)i]);
        }
        const size_t nCheck = (size_t)std::max(0, uDepth - 1);
        std::vector<uint8_t> keep(nCheck, 0);
        detail::parallelFor(nCheck, 256, [&](size_t lo, size_t hi, size_t) {
          for (size_t idx = lo; idx < hi; ++idx) {
            const int row = (int)idx + 1;
            const int8_t* rp = uBase + (size_t)row * (size_t)L + (size_t)from;
            if (!fromJob && detail::allGapsCode21(rp, (size_t)w)) continue;
            if (seen.contains((const char*)rp)) continue;
            keep[idx] = 1;
          }
        });
        std::vector<int> rows;
        rows.reserve(nCheck);
        for (size_t idx = 0; idx < nCheck; ++idx) if (keep[idx]) rows.push_back((int)idx + 1);
        while (!rows.empty() && detail::allGapsCode21(uBase + (size_t)rows.back() * (size_t)L + (size_t)from, (size_t)w))
          rows.pop_back();
        dedupLists[k] = std::move(rows);
      }
    } else {
      for (size_t k = 0; k < nRanges; ++k) {
        const int from = ranges[k].from, w = ranges[k].to - from;
        detail::FixedSliceSet seen;
        seen.init((size_t)pDepth + 1, (const char*)uBase, (size_t)L,
                  (const char*)pBase, (size_t)L, (size_t)from, (size_t)w);
        seen.insert(1, 0);
        for (int i = 0; i < pDepth; ++i) seen.insert(2, pairedOrder[(size_t)i]);
        std::vector<int> rows;
        rows.reserve((size_t)std::max(0, uDepth - 1));
        for (int row = 1; row < uDepth; ++row) {
          const int8_t* rp = uBase + (size_t)row * (size_t)L + (size_t)from;
          if (!fromJob && detail::allGapsCode21(rp, (size_t)w)) continue;
          if (seen.contains((const char*)rp)) continue;
          rows.push_back(row);
        }
        while (!rows.empty() && detail::allGapsCode21(uBase + (size_t)rows.back() * (size_t)L + (size_t)from, (size_t)w))
          rows.pop_back();
        dedupLists[k] = std::move(rows);
      }
    }
    dedupDepth = 0;
    for (const auto& rows : dedupLists) dedupDepth = std::max(dedupDepth, (int)rows.size());
  }

  const int pairedCount = pairedRows.ok ? (int)pairedOrder.size() : 0;
  const int pairedFrom = resolved && pairedRows.ok ? 1 : 0;
  int pairedBlock = !pairedRows.ok ? 1 : pairedCount + 1 - pairedFrom;
  const int msaSize = 16384;
  int pairedPool = !pairedRows.ok ? 0
                   : pairedFrom + std::min(pairedCount - pairedFrom, std::min(pairedBlock, msaSize / 2) - 1);
  int unpairedPool = !unpaired.ok ? 0 : std::min(dedupDepth, msaSize - std::min(pairedBlock, msaSize / 2));
  int unpairedStart = resolved || !pairedRows.ok ? 0 : 1;
  const int nOutPaired = std::max(0, pairedPool - pairedFrom);
  const int nOutUnpaired = std::max(0, unpairedPool - unpairedStart);
  const size_t estMsa = (size_t)nOutPaired + (size_t)nOutUnpaired;
  const int unpairedFrom = nOutPaired + 1;

  const bool profFromBlock = profileBlock.ok;
  const bool profFromUnp = !profFromBlock && unpaired.ok;
  const int nProf = profFromBlock ? profileBlock.a.depth : (profFromUnp ? unpaired.a.depth : 0);
  const int profL = profFromBlock ? profileBlock.a.length : (profFromUnp ? unpaired.a.length : 0);
  const int pL = pairedRows.ok ? pairedRows.a.length : 0;
  const int uL = unpaired.ok ? unpaired.a.length : 0;
  const int msaL = pairedRows.ok ? pL : uL;
  out.width = msaL;
  out.rows = (int)estMsa;
  out.profileRows = nProf;
  out.profileWidth = profL;
  const size_t msaBytes = estMsa * (size_t)msaL;
  const size_t profBytes = (size_t)nProf * (size_t)profL;
  // Adopt already-encoded `unpaired.a` buffers in O(1) after fusedFill (0 alloc, 0 memcpy, 0 page faults),
  // and allocate remaining output buffers uninitialized since fusedFill writes every byte.
  const bool adoptProfDirect = profFromUnp && profBytes > 0 &&
                               unpaired.a.seq.size() == profBytes && unpaired.a.del8.size() == profBytes;
  const bool assignProfDirect = profFromUnp && profBytes > 0 && !adoptProfDirect;
  const bool adoptProfBlockDel = profFromBlock && profBytes > 0 && profileBlock.a.del8.size() == profBytes;
  out.msa.resizeUninitialized(msaBytes);
  out.deletionMatrix.resizeUninitialized(msaBytes);
  if (assignProfDirect) {
    const int8_t* src = (const int8_t*)unpaired.a.seq.data();
    out.profileMsa.assign(src, src + profBytes);
    out.profileDel8.assign(unpaired.a.del8.data(), unpaired.a.del8.data() + profBytes);
  } else if (!adoptProfDirect) {
    out.profileMsa.resizeUninitialized(profBytes);
    if (!adoptProfBlockDel) out.profileDel8.resizeUninitialized(profBytes);
  }
  if (profFromBlock) out.profileDelOverflow = std::move(profileBlock.a.delOverflow);
  else if (profFromUnp) out.profileDelOverflow = std::move(unpaired.a.delOverflow);

  const size_t pEnd = (adoptProfDirect || assignProfDirect) ? 0 : (size_t)nProf;
  const size_t pairEnd = pEnd + (size_t)nOutPaired;
  const size_t totalWorkRows = pairEnd + (size_t)nOutUnpaired;
  const size_t nDedupRanges = dedupRanges.size();
  auto fusedFill = [&](size_t lo, size_t hi, size_t) {
    const size_t pHi = std::min(hi, pEnd);
    if (lo < pHi) {
      for (size_t r = lo; r < pHi; ++r) {
        detail::encodeRowCharsToCodes(profileBlock.a.rowSeq((int)r), profL, ckPtr, PROT_LUT, RNA_LUT, DNA_LUT,
                                      out.profileMsa.data() + r * (size_t)profL);
        if (!adoptProfBlockDel)
          std::memcpy(out.profileDel8.data() + r * (size_t)profL, profileBlock.a.rowDel((int)r), (size_t)profL);
      }
    }
    const size_t prLo = std::max(lo, pEnd), prHi = std::min(hi, pairEnd);
    for (size_t idx = prLo; idx < prHi; ++idx) {
      const size_t i = idx - pEnd;
      const int srcRow = pairedOrder[(size_t)pairedFrom + i];
      int8_t* dstM = out.msa.data() + i * (size_t)msaL;
      uint8_t* dstD = out.deletionMatrix.data() + i * (size_t)msaL;
      std::memcpy(dstM, pairedRows.a.rowCodes(srcRow), (size_t)pL);
      detail::writeDelClippedRow(pairedRows.a.rowDel(srcRow), pL, 127, dstD);
    }
    const size_t uLo = std::max(lo, pairEnd), uHi = hi;
    if (resolved) {
      for (size_t idx = uLo; idx < uHi; ++idx) {
        const size_t i = idx - pairEnd;
        const int row = unpairedStart + (int)i;
        int8_t* dstM = out.msa.data() + ((size_t)nOutPaired + i) * (size_t)msaL;
        uint8_t* dstD = out.deletionMatrix.data() + ((size_t)nOutPaired + i) * (size_t)msaL;
        std::memset(dstM, 21, (size_t)uL);
        std::memset(dstD, 0, (size_t)uL);
        for (size_t k = 0; k < nDedupRanges; ++k) {
          if (row < (int)dedupLists[k].size()) {
            const int srcRow = dedupLists[k][row];
            const int from = dedupRanges[k].first, w = dedupRanges[k].second - from;
            std::memcpy(dstM + from, unpaired.a.rowCodes(srcRow) + from, (size_t)w);
            detail::writeDelClippedRow(unpaired.a.rowDel(srcRow) + from, w, 127, dstD + from);
          }
        }
      }
    } else {
      for (size_t idx = uLo; idx < uHi; ++idx) {
        const size_t i = idx - pairEnd;
        const int srcRow = unpairedStart + (int)i;
        int8_t* dstM = out.msa.data() + ((size_t)nOutPaired + i) * (size_t)msaL;
        uint8_t* dstD = out.deletionMatrix.data() + ((size_t)nOutPaired + i) * (size_t)msaL;
        std::memcpy(dstM, unpaired.a.rowCodes(srcRow), (size_t)uL);
        detail::writeDelClippedRow(unpaired.a.rowDel(srcRow), uL, 127, dstD);
      }
    }
  };
  const int maxL = std::max({profL, pL, uL});
  if (totalWorkRows * (size_t)std::max(1, maxL) >= (size_t)512 * 1024)
    detail::parallelFor(totalWorkRows, 256, fusedFill);
  else
    fusedFill(0, totalWorkRows, 0);
  if (adoptProfDirect) {
    out.profileMsa.adopt(std::move(unpaired.a.seq));
    out.profileDel8.adopt(std::move(unpaired.a.del8));
  } else if (adoptProfBlockDel) {
    out.profileDel8.adopt(std::move(profileBlock.a.del8));
  }
  out.hasProfile = true;
  out.unpairedFrom = nOutUnpaired == 0 ? 0 : unpairedFrom;
  return out;
}

// Flat zero-intermediate twin of af3MsaFromA3m: identical logic, exact bit-for-bit codes and deletions, stored in
// 4 contiguous arrays (int8 msa, uint8 del, int8 profileMsa, uint8 profileDel8 + sparse overflow) instead of 40k+ vectors.
inline FlatMsaRows af3MsaFromA3mFlat(const Alignment& alignment, const std::vector<std::string>* columnKinds,
                                     int mainMsaCap = 0, const std::vector<int>* chainOfColumn = nullptr,
                                     bool protenixUnpairedMsa = false, bool rf3ProfileMsa = false, bool if2ProfileMsa = false,
                                     int pairing = -1, const std::string* expectedQuery = nullptr,
                                     bool mainMsaKeepRepeats = false, bool dedupeUnpaired = false) {
  struct Parsed { bool ok = false; detail::FlatA3m a; };
  auto parse = [&](bool has, const std::string& text, size_t threads = 8) {
    Parsed p;
    if (!has || detail::isBlankView(text)) return p;
    if (!detail::tryParseA3mFlat(text, columnKinds != nullptr, p.a, threads))
      p.a = detail::flatOf(parseA3m(text, columnKinds != nullptr));
    if (columnKinds && p.a.length != (int)columnKinds->size())
      throw std::runtime_error("the alignment is " + std::to_string(p.a.length) + " columns and its chains " + std::to_string(columnKinds->size()));
    if (expectedQuery && p.a.length != (int)expectedQuery->size())
      throw std::runtime_error("MSA query has wrong aligned length");
    p.ok = true;
    return p;
  };
  Parsed paired, unpaired, profileBlock;
  if (alignment.blocks) {
    // Run each block sequentially with full 8-core 2-pass parallel tryParseA3mFlat (zero nested parallelFor).
    paired = parse(alignment.hasPaired, alignment.paired, 8);
    unpaired = parse(alignment.hasUnpaired, alignment.unpaired, 8);
    profileBlock = parse(alignment.hasUnpairedProfile, alignment.unpairedProfile, 8);
  } else {
    unpaired = parse(true, alignment.single, 8);
  }
  return af3MsaFromPreparsedFlat(paired.ok, std::move(paired.a), unpaired.ok, std::move(unpaired.a),
                                 profileBlock.ok, std::move(profileBlock.a), columnKinds,
                                 mainMsaCap, chainOfColumn, protenixUnpairedMsa, rf3ProfileMsa, if2ProfileMsa,
                                 pairing, expectedQuery, mainMsaKeepRepeats, dedupeUnpaired);
}

}  // namespace lf
