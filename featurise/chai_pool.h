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
#elif !defined(LF_CHAI_X86_AVX2)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_CHAI_X86_AVX2 1
#else
#define LF_CHAI_X86_AVX2 0
#endif
#endif
#if LF_CHAI_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace lf {

struct ChaiTableRow { std::string seq, source, key; };

namespace chai_detail {

inline uint64_t hashBytes(const uint8_t* p, size_t n) {
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (n * 0xbf58476d1ce4e5b9ULL);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h ^= w;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
  }
  if (i < n) {
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, n - i);
    h ^= tail;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
  }
  return h;
}

inline uint64_t hashU64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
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
    while (cap < need) cap <<= 1;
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
    const size_t need = std::max<size_t>(8, expectedRows * 2);
    while (cap < need) cap <<= 1;
    slots.assign(cap, {0, -1});
    mask = cap - 1;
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
    const size_t need = std::max<size_t>(8, expected * 2);
    while (cap < need) cap <<= 1;
    slots.assign(cap, {0, 0, 0});
    mask = cap - 1;
    count = 0;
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
#endif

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
      bool hasWs = false;
      for (size_t k = 0; k < len; ++k) {
        const unsigned char ch = (unsigned char)p[k];
        if ((unsigned)(ch - 33u) >= 94u && detail::isWsChar(ch)) { hasWs = true; break; }
      }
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
      bool hasWs = false;
      for (size_t k = 0; k < len; ++k) {
        const unsigned char ch = (unsigned char)p[k];
        if ((unsigned)(ch - 33u) >= 94u && detail::isWsChar(ch)) { hasWs = true; break; }
      }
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

inline bool allGapsSv(std::string_view s) {
  const char* p = s.data();
  size_t n = s.size();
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
  auto processSlice = [&](const char* sliceData, size_t sliceLen, bool firstChunk, std::vector<std::string>& dstOut) {
    std::vector<std::string> piece(nChains);
    std::vector<uint8_t> hasUpper(nChains, 0);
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
      // Fast path: record with zero insertions/junk (all 'A'..'Z' or '-') slices directly without intermediate piece copies.
      bool allAligned = false;
#if LF_CHAI_X86_AVX2
      if (useAvx2 && n >= 32) {
        allAligned = chai_detail::isAllAlignedAvx2(s, n);
      } else
#endif
      {
        allAligned = true;
        for (size_t i = 0; i < n; ++i) {
          if (cls[(unsigned char)s[i]] != 1) { allAligned = false; break; }
        }
      }
      if (allAligned) {
        size_t pos = 0;
        for (size_t k = 0; k < nChains; ++k) {
          const size_t take = (k + 1 < nChains)
              ? (lengths[k] > 0 ? std::min<size_t>(n - pos, (size_t)lengths[k]) : (size_t)0)
              : (n - pos);
          const std::string_view sl(s + pos, take);
          pos += take;
          if (r > 0 && !keepGapRows && chai_detail::allGapsSv(sl)) continue;
          const std::string_view chHdr = chai_detail::chaiChainHeaderView(hdr, wantPrefixes[k]);
          std::string& dst = dstOut[k];
          dst.push_back('>');
          dst.append(chHdr.data(), chHdr.size());
          dst.push_back('\n');
          dst.append(sl.data(), sl.size());
          dst.push_back('\n');
        }
        ++r;
        return;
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
  std::vector<ChaiTableRow> t;
  const size_t totalBytes = paired.size() + unpaired.size();
  if (totalBytes < 131072) {
    chai_detail::FlatStrSet pairedSeqs;
    size_t pIdx = 0;
    std::string keyBuf;
    chai_detail::chaiFastaForEach(paired, [&](std::string_view hdr, std::string_view seq) {
      const size_t i = pIdx++;
      if (chai_detail::allGapsSv(seq)) return;
      const char* src = t.empty() ? "query"
          : (hdr.size() >= 6 && std::memcmp(hdr.data(), "UniRef", 6) == 0 ? "uniref90" : "bfd_uniclust");
      keyBuf.clear();
      chai_detail::appendUint(keyBuf, i);
      const size_t rowIdx = t.size();
      t.push_back({std::string(seq), src, keyBuf});
      pairedSeqs.insert(t, rowIdx);
    });
    size_t uIdx = 0;
    chai_detail::chaiFastaForEach(unpaired, [&](std::string_view hdr, std::string_view seq) {
      const size_t i = uIdx++;
      if (i == 0) return;
      if (chai_detail::allGapsSv(seq) || pairedSeqs.contains(t, seq)) return;
      const char* src = t.empty() ? "query"
          : (hdr.size() >= 6 && std::memcmp(hdr.data(), "UniRef", 6) == 0 ? "uniref90" : "bfd_uniclust");
      t.push_back({std::string(seq), src, ""});
    });
    return t;
  }
  struct RecView { std::string_view hdr, seq; };
  std::deque<std::string> ownedSeqs;
  auto collectViews = [&](const std::string& txt, std::vector<RecView>& outViews) {
    if (txt.empty()) return;
    outViews.reserve(txt.size() / 128 + 16);
    const char* const lo = txt.data();
    const char* const hi = lo + txt.size();
    const std::less_equal<const char*> ptrLe{};
    chai_detail::chaiFastaForEach(txt, [&](std::string_view hdr, std::string_view seq) {
      if (seq.empty() || (ptrLe(lo, seq.data()) && ptrLe(seq.data(), hi))) {
        outViews.push_back({hdr, seq});
      } else {
        ownedSeqs.emplace_back(seq.data(), seq.size());
        outViews.push_back({hdr, ownedSeqs.back()});
      }
    });
  };
  std::vector<RecView> pViews, uViews;
  if (!paired.empty() && !unpaired.empty()) {
    std::deque<std::string> ownedU;
    auto collectOne = [](const std::string& txt, std::vector<RecView>& outViews, std::deque<std::string>& storage) {
      outViews.reserve(txt.size() / 128 + 16);
      const char* const lo = txt.data();
      const char* const hi = lo + txt.size();
      const std::less_equal<const char*> ptrLe{};
      chai_detail::chaiFastaForEach(txt, [&](std::string_view hdr, std::string_view seq) {
        if (seq.empty() || (ptrLe(lo, seq.data()) && ptrLe(seq.data(), hi))) {
          outViews.push_back({hdr, seq});
        } else {
          storage.emplace_back(seq.data(), seq.size());
          outViews.push_back({hdr, storage.back()});
        }
      });
    };
    detail::parallelFor(2, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) {
        if (k == 0) collectOne(paired, pViews, ownedSeqs);
        else collectOne(unpaired, uViews, ownedU);
      }
    });
    const size_t nP = pViews.size(), nU = uViews.size();
    std::vector<uint8_t> pGap(nP, 0), uGap(nU, 0);
    std::vector<uint64_t> pHash(nP, 0), uHash(nU, 0);
    const size_t totalRecs = nP + (nU > 0 ? nU - 1 : 0);
    if (totalRecs >= 256) {
      detail::parallelFor(totalRecs, 128, [&](size_t lo, size_t hi, size_t) {
        for (size_t idx = lo; idx < hi; ++idx) {
          if (idx < nP) {
            const auto sv = pViews[idx].seq;
            if (chai_detail::allGapsSv(sv)) pGap[idx] = 1;
            else pHash[idx] = chai_detail::hashBytes(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
          } else {
            const size_t ui = (idx - nP) + 1;
            const auto sv = uViews[ui].seq;
            if (chai_detail::allGapsSv(sv)) uGap[ui] = 1;
            else uHash[ui] = chai_detail::hashBytes(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
          }
        }
      });
    } else {
      for (size_t i = 0; i < nP; ++i) {
        if (chai_detail::allGapsSv(pViews[i].seq)) pGap[i] = 1;
        else pHash[i] = chai_detail::hashBytes(reinterpret_cast<const uint8_t*>(pViews[i].seq.data()), pViews[i].seq.size());
      }
      for (size_t i = 1; i < nU; ++i) {
        if (chai_detail::allGapsSv(uViews[i].seq)) uGap[i] = 1;
        else uHash[i] = chai_detail::hashBytes(reinterpret_cast<const uint8_t*>(uViews[i].seq.data()), uViews[i].seq.size());
      }
    }
    size_t nKeepP = 0;
    for (size_t i = 0; i < nP; ++i) if (!pGap[i]) ++nKeepP;
    size_t estTotal = nKeepP;
    for (size_t i = 1; i < nU; ++i) if (!uGap[i]) ++estTotal;
    t.reserve(estTotal);
    chai_detail::FlatStrSet pairedSeqs;
    if (nKeepP > 0) pairedSeqs.init(nKeepP);
    std::string keyBuf;
    for (size_t i = 0; i < nP; ++i) {
      if (pGap[i]) continue;
      const auto hdr = pViews[i].hdr;
      const char* src = t.empty() ? "query"
          : (hdr.size() >= 6 && std::memcmp(hdr.data(), "UniRef", 6) == 0 ? "uniref90" : "bfd_uniclust");
      keyBuf.clear();
      chai_detail::appendUint(keyBuf, i);
      const size_t rowIdx = t.size();
      t.push_back({std::string(pViews[i].seq), src, keyBuf});
      pairedSeqs.insertWithHash(t, rowIdx, pHash[i]);
    }
    for (size_t i = 1; i < nU; ++i) {
      if (uGap[i] || pairedSeqs.containsWithHash(t, uViews[i].seq, uHash[i])) continue;
      const auto hdr = uViews[i].hdr;
      const char* src = t.empty() ? "query"
          : (hdr.size() >= 6 && std::memcmp(hdr.data(), "UniRef", 6) == 0 ? "uniref90" : "bfd_uniclust");
      t.push_back({std::string(uViews[i].seq), src, ""});
    }
    return t;
  }
  collectViews(paired, pViews);
  collectViews(unpaired, uViews);
  const size_t nP = pViews.size(), nU = uViews.size();
  std::vector<uint8_t> pGap(nP, 0), uGap(nU, 0);
  if (nP >= 256) {
    detail::parallelFor(nP, 128, [&](size_t lo, size_t hi, size_t) {
      for (size_t i = lo; i < hi; ++i) if (chai_detail::allGapsSv(pViews[i].seq)) pGap[i] = 1;
    });
  } else {
    for (size_t i = 0; i < nP; ++i) if (chai_detail::allGapsSv(pViews[i].seq)) pGap[i] = 1;
  }
  if (nU > 256) {
    detail::parallelFor(nU - 1, 128, [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) if (chai_detail::allGapsSv(uViews[k + 1].seq)) uGap[k + 1] = 1;
    });
  } else {
    for (size_t i = 1; i < nU; ++i) if (chai_detail::allGapsSv(uViews[i].seq)) uGap[i] = 1;
  }
  size_t estTotal = 0;
  for (size_t i = 0; i < nP; ++i) if (!pGap[i]) ++estTotal;
  for (size_t i = 1; i < nU; ++i) if (!uGap[i]) ++estTotal;
  t.reserve(estTotal);
  std::string keyBuf;
  for (size_t i = 0; i < nP; ++i) {
    if (pGap[i]) continue;
    const auto hdr = pViews[i].hdr;
    const char* src = t.empty() ? "query"
        : (hdr.size() >= 6 && std::memcmp(hdr.data(), "UniRef", 6) == 0 ? "uniref90" : "bfd_uniclust");
    keyBuf.clear();
    chai_detail::appendUint(keyBuf, i);
    t.push_back({std::string(pViews[i].seq), src, keyBuf});
  }
  for (size_t i = 1; i < nU; ++i) {
    if (uGap[i]) continue;
    const auto hdr = uViews[i].hdr;
    const char* src = t.empty() ? "query"
        : (hdr.size() >= 6 && std::memcmp(hdr.data(), "UniRef", 6) == 0 ? "uniref90" : "bfd_uniclust");
    t.push_back({std::string(uViews[i].seq), src, ""});
  }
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
    while (cap < need) cap <<= 1;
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

    rankOf.resize((size_t)d);
    hasRank.assign((size_t)d, 0);

    if (allNonNegSmall) {
      const size_t nKeys = (size_t)maxKey + 1;
      std::vector<int> cnt(nKeys, 0);
      for (int r = 1; r < d; ++r) {
        const int k = keyAt(c, r);
        if (k >= 0) ++cnt[(size_t)k];
      }
      std::vector<size_t> off(nKeys + 1, 0);
      for (size_t k = 0; k < nKeys; ++k) off[k + 1] = off[k] + (size_t)cnt[k];
      const size_t totalEntries = off[nKeys];
      rowList.resize(totalEntries);
      editsBuf.resize(totalEntries);
      std::vector<size_t> cur(off.begin(), off.end() - 1);
      for (int r = 1; r < d; ++r) {
        const int k = keyAt(c, r);
        if (k < 0) continue;
        const size_t p = cur[(size_t)k]++;
        rowList[p] = r;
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
        if (totalEntries * (size_t)w >= (size_t)262144 && totalEntries >= 256)
          detail::parallelFor(totalEntries, 256, computeEdits);
        else
          computeEdits(0, totalEntries, 0);
      }
      for (size_t k = 0; k < nKeys; ++k) {
        const size_t s = off[k], e = off[k + 1];
        const size_t n = e - s;
        if (n == 0) continue;
        if (n == 1) {
          const int r = rowList[s];
          rankOf[(size_t)r] = packUkey((int)k, 0);
          hasRank[(size_t)r] = 1;
        } else {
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
      }
    } else {
      std::unordered_map<int, std::vector<std::pair<int, int>>> byKey;
      byKey.reserve(keyedCount);
      for (int r = 1; r < d; ++r) {
        const int k = keyAt(c, r);
        if (k < 0) continue;
        int edits = 0;
        if (w > 0) {
          const uint8_t* rRow = tokPtrs[c] + (size_t)r * w;
          for (int col = 0; col < w; ++col) edits += (rRow[col] != qRow[col]);
        }
        byKey[k].push_back({edits, r});
      }
      for (auto& kv : byKey) {
        // torch.argsort over the edits, zipped with the rows in their own order (chai's: the argsort's VALUES, not
        // the inverse permutation, so with ties or more than one row a key the rank is the sort's index)
        const size_t n = kv.second.size();
        if (n == 1) {
          const int r = kv.second[0].second;
          rankOf[(size_t)r] = packUkey(kv.first, 0);
          hasRank[(size_t)r] = 1;
        } else {
          idxScratch.resize(n);
          for (size_t i = 0; i < n; ++i) idxScratch[i] = (int)i;
          const auto& vec = kv.second;
          std::stable_sort(idxScratch.begin(), idxScratch.end(),
                           [&vec](int x, int y) { return vec[x].first < vec[y].first; });
          for (size_t i = 0; i < n; ++i) {
            const int r = vec[i].second;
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

inline void chaiJoinIntoBatch(Batch& b,
                              const std::vector<ChaiCompactContext>& chains,
                              const std::vector<std::vector<int>>& tokenOf,
                              int tokens) {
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

  // Scatter uint8_t tokens directly into b.msa for in-place deduplication (zero extra tok buffer copy!).
  const size_t fullCells = (size_t)depth * (size_t)tokens;
  b.msa.resize(fullCells);
  uint8_t* msaU8 = reinterpret_cast<uint8_t*>(b.msa.data());
  if (fullCells > 0) {
    auto scatterMsaRows = [&](size_t lo, size_t hi, size_t) {
      if (!allCoveredOnce) {
        std::memset(msaU8 + lo * (size_t)tokens, PAD, (hi - lo) * (size_t)tokens);
      }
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

  // drop_duplicates over the joined tokens: the first of each, in order
  FlatByteRowSet distinct;
  distinct.init(msaU8, (size_t)tokens, (size_t)depth);
  std::vector<int> keptRows;
  keptRows.reserve((size_t)depth);
  if (fullCells >= (size_t)262144 && depth >= 256) {
    std::vector<uint64_t> rowHashes((size_t)depth);
    detail::parallelFor((size_t)depth, 128, [&](size_t lo, size_t hi, size_t) {
      for (size_t r = lo; r < hi; ++r) {
        rowHashes[r] = hashBytes(msaU8 + r * (size_t)tokens, (size_t)tokens);
      }
    });
    for (int r = 0; r < depth; ++r) {
      if (distinct.insertWithHash(r, rowHashes[(size_t)r])) keptRows.push_back(r);
    }
  } else {
    for (int r = 0; r < depth; ++r) {
      if (distinct.insert(r)) keptRows.push_back(r);
    }
  }

  const int outDepth = (int)keptRows.size();
  const size_t totalCells = (size_t)outDepth * (size_t)tokens;
  b.sequences = outDepth;

  // Compact kept token rows in place (outR <= r always).
  // Overlapped with the 4 output allocations below.
  auto compactMsa = [&]() {
    if (tokens > 0 && outDepth < depth) {
      for (int outR = 0; outR < outDepth; ++outR) {
        const int r = keptRows[outR];
        if (outR != r) {
          std::memcpy(msaU8 + (size_t)outR * (size_t)tokens,
                      msaU8 + (size_t)r * (size_t)tokens,
                      (size_t)tokens);
        }
      }
    }
    b.msa.resize(totalCells);
  };

  if (allCoveredOnce) {
    // Every token is owned by exactly one chain: skip full-matrix pre-fill and write each cell once, row-major.
    if (totalCells >= (size_t)262144) {
      detail::parallelFor(5, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t k = lo; k < hi; ++k) {
          if (k == 0) b.msaSource.resize(totalCells);
          else if (k == 1) b.msaPaired.resize(totalCells);
          else if (k == 2) b.msaMask.resize(totalCells);
          else if (k == 3) b.deletionMatrix.resize(totalCells);
          else compactMsa();
        }
      });
    } else {
      compactMsa();
      b.msaMask.resize(totalCells);
      b.deletionMatrix.resize(totalCells);
      b.msaSource.resize(totalCells);
      b.msaPaired.resize(totalCells);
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

  // Row-outer, chain-inner scatter keeps each output row hot in L1 cache and halves DRAM traffic.
  const bool fastExact = allCoveredOnce;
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
      uint8_t* rowDel = b.deletionMatrix.data() + rowBase;
      uint8_t* rowMask = b.msaMask.data() + rowBase;
      int* rowSrc = b.msaSource.data() + rowBase;
      int* rowPaired = b.msaPaired.data() + rowBase;
      for (size_t c = 0; c < nChains; ++c) {
        const ChaiCompactContext& m = chains[c];
        if (m.width == 0) continue;
        const int* tokMap = tokenOf[c].data();
        const size_t w = (size_t)m.width;
        const int r = (i < rows[c].size()) ? rows[c][i] : -1;
        if (r < 0) {
          if (fastExact) {
            if (isContig[c]) {
              const int dst0 = tokMap[0];
              std::memset(rowDel + dst0, 0, w);
              std::memset(rowMask + dst0, 0, w);
              std::fill_n(rowSrc + dst0, w, 4);
              std::fill_n(rowPaired + dst0, w, 0);
            } else {
              for (int k = 0; k < m.width; ++k) {
                const int t = tokMap[k];
                rowDel[t] = 0; rowMask[t] = 0; rowSrc[t] = 4; rowPaired[t] = 0;
              }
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
          std::memcpy(rowDel + dst0, dSrc, w);
          std::memset(rowMask + dst0, 1, w);
          std::fill_n(rowSrc + dst0, w, srcVal);
          std::fill_n(rowPaired + dst0, w, pVal);
        } else {
          for (int k = 0; k < m.width; ++k) {
            const int t = tokMap[k];
            rowDel[t] = dSrc[k];
            rowMask[t] = 1;
            rowSrc[t] = srcVal;
            rowPaired[t] = pVal;
          }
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
