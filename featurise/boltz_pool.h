// Boltz-2's MSA as genuine Boltz-2 2.2.1 builds it from a ColabFold-style search, row for row, and its per-cell
// msa_paired - the input that tells the model a species pairing from a row merely laid beside another chain's. The port
// read AlphaFold 3's pool and set msa_paired on the query row alone (af3-any-model's simplification: "an unpaired MSA,
// which is all this codebase builds"), so every species-paired row of a complex read 0.
//
//   main.py compute_msa: each chain's CSV is its paired rows that are not all gaps (at most 8,192), keyed by their
//     index in the paired a3m (the query 0), then its unpaired rows - without the query when there are paired ones -
//     keyed -1, to 16,384 rows in all
//   parse/csv.py parse_csv: a sequence seen before (gaps removed, upper-cased) skipped; at most 8,192 (--max_msa_seqs)
//   featurizerv2.py construct_paired_msa: rows sharing a key across chains are laid side by side - only keys at least
//     two chains' rows carry, those covering the most chains first (a stable sort), each key's rows rolled over to its
//     deepest chain - msa_paired 1 for the chains the key holds; a chain the key lacks takes its next unused sequence
//     (msa_paired 0), or a gap once it has none; then every chain's unused sequences side by side to 16,384 rows.
//     Its `visited` set never matches ({(c, s) for c, items ... for s in items} holds (chain, (chain, seq)) pairs), so a
//     paired sequence comes round again in the unpaired rows, as in AlphaFold 3's pool. The query row is msa_paired 1
//     on every chain; a chain without an alignment (a ligand, nucleic, a protein with none) its query, then gaps
//   prepare_msa_arrays: every cell's mask on; NO deletion survives - its deletion mapping reassigns the array it
//     slices (chain_deletions = chain_deletions[del_start:del_end]), and the first slice, the query's, is empty
//   process_msa_features: the profile over every row; the deletion mean (of pi/2 arctan(d/3)) is zero.
// Its MSA module then reads 1,024 rows drawn at random (subsample_msa), which the trunk's draw does: the flag rides in
// each cell (msaPacked bit 17) so a pass's rows carry their own.
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "featurise.h"
#include "chai_pool.h"   // (chaiFasta: the a3m records; chaiTokenise in chai_msa.h is the same alphabet)
#include "simd_detect.h"

#if !(defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && \
      (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && \
      (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#  undef LF_BOLTZ_ARM64_NEON
#  define LF_BOLTZ_ARM64_NEON 0
#elif !defined(LF_BOLTZ_ARM64_NEON)
#  define LF_BOLTZ_ARM64_NEON 1
#endif

#if !(LF_MSA_X86_AVX2 && LF_SIMD_X86_AVX512_CAPABLE && !defined(__CUDACC__))
#  undef LF_BOLTZ_AVX512VBMI2
#  define LF_BOLTZ_AVX512VBMI2 0
#elif !defined(LF_BOLTZ_AVX512VBMI2)
#  define LF_BOLTZ_AVX512VBMI2 1
#endif

#if LF_BOLTZ_ARM64_NEON
#include <arm_neon.h>
#endif

namespace lf {

struct BoltzSeq { int key; std::vector<int> tokens, deletions; };

// Flat zero-per-row-alloc representation of a chain's Boltz/IntelliFold MSA (1 byte/cell instead of 2x vector<int>).
struct FlatBoltzMsa {
  std::vector<int> keys;
  std::vector<size_t> rowOff;
  std::vector<int8_t> tokens;
  std::vector<uint8_t> deletions;  // empty when !hasDeletions (Boltz-2 drops all deletions)
  bool hasDeletions = false;
  size_t size() const noexcept { return keys.size(); }
  bool empty() const noexcept { return keys.empty(); }
};

namespace boltz_detail {

inline const std::array<uint8_t, 256>& wsLut() {
  static const std::array<uint8_t, 256> t = [] {
    std::array<uint8_t, 256> a{};
    for (int i = 0; i < 256; ++i) a[i] = detail::isWsChar((unsigned char)i) ? 1 : 0;
    return a;
  }();
  return t;
}

inline const std::array<uint8_t, 256>& upperLut() {
  static const std::array<uint8_t, 256> t = [] {
    std::array<uint8_t, 256> a{};
    for (int i = 0; i < 256; ++i) a[i] = (uint8_t)std::toupper(i);
    return a;
  }();
  return t;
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

// Fast 4-stripe unrolled 64-bit hash for deduplicating gap-stripped upper-cased rows.
inline uint64_t hashBytes(const char* p, size_t n) noexcept {
  constexpr uint64_t kP1 = 0x9e3779b97f4a7c15ULL;
  constexpr uint64_t kP2 = 0xbf58476d1ce4e5b9ULL;
  constexpr uint64_t kP3 = 0x94d049bb133111ebULL;
  uint64_t h = kP1 ^ (n * kP2);
  if (n >= 32) {
    uint64_t h0 = h, h1 = h ^ kP2, h2 = h ^ kP3, h3 = h + kP1;
    do {
      uint64_t w0, w1, w2, w3;
      std::memcpy(&w0, p + 0, 8);
      std::memcpy(&w1, p + 8, 8);
      std::memcpy(&w2, p + 16, 8);
      std::memcpy(&w3, p + 24, 8);
      h0 = (h0 ^ w0) * kP3;
      h1 = (h1 ^ w1) * kP2;
      h2 = (h2 ^ w2) * kP1;
      h3 = (h3 ^ w3) * kP3;
      p += 32;
      n -= 32;
    } while (n >= 32);
    h = (h0 ^ (h0 >> 31)) ^ ((h1 ^ (h1 >> 29)) * kP1) ^ ((h2 ^ (h2 >> 33)) * kP2) ^ (h3 ^ (h3 >> 30));
  }
  while (n >= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h ^= w;
    h *= kP3;
    h ^= h >> 31;
    p += 8;
    n -= 8;
  }
  if (n > 0) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, n);
    h ^= tail;
  }
  h *= kP3;
  h ^= h >> 32;
  h *= kP2;
  h ^= h >> 31;
  return h;
}

inline bool lineHasWs(const char* p, size_t n, const std::array<uint8_t, 256>& ws) noexcept {
  for (size_t i = 0; i < n; ++i) {
    if (ws[(unsigned char)p[i]]) return true;
  }
  return false;
}

// Zero-copy streaming equivalent of chaiFasta(text) yielding only sequence payloads.
// Single-line records return a raw view into `text` (whitespace is caught lazily in the
// fused scan pass); multi-line records strip whitespace as they assemble into `scratch`.
struct RecordCursor {
  const char* data;
  size_t total;
  size_t at = 0;
  bool open = false;
  bool done = false;
  bool inScratch = false;
  std::string_view curView;
  std::string scratch;
  const std::array<uint8_t, 256>& ws;

  RecordCursor(const std::string& text, const std::array<uint8_t, 256>& wsTable)
      : data(text.data()), total(text.size()), ws(wsTable) {}

  void appendStripped(const char* p, size_t n) {
    if (!lineHasWs(p, n, ws)) {
      scratch.append(p, n);
    } else {
      for (size_t k = 0; k < n; ++k) {
        const char ch = p[k];
        if (!ws[(unsigned char)ch]) scratch.push_back(ch);
      }
    }
  }

  void appendLine(const char* p, size_t n) {
    if (!inScratch) {
      scratch.clear();
      appendStripped(curView.data(), curView.size());
      inScratch = true;
    }
    appendStripped(p, n);
  }

  bool next(std::string_view& out, bool& maybeHasWs) {
    if (done) return false;
    curView = {};
    inScratch = false;
    scratch.clear();
    while (at <= total) {
      const void* nl = at < total ? std::memchr(data + at, '\n', total - at) : nullptr;
      const size_t end = nl ? (size_t)((const char*)nl - data) : total;
      size_t len = end - at;
      if (len > 0 && data[at + len - 1] == '\r') --len;
      const char* line = data + at;
      at = end + 1;
      if (len > 0 && line[0] == '>') {
        if (open) {
          if (inScratch) {
            out = std::string_view(scratch.data(), scratch.size());
            maybeHasWs = false;
          } else {
            out = curView;
            maybeHasWs = true;
          }
          return true;
        }
        open = true;
        curView = {};
        inScratch = false;
        scratch.clear();
      } else if (open && len > 0) {
        if (!inScratch && curView.empty()) {
          curView = std::string_view(line, len);
        } else {
          appendLine(line, len);
        }
      }
    }
    done = true;
    if (open) {
      if (inScratch) {
        out = std::string_view(scratch.data(), scratch.size());
        maybeHasWs = false;
      } else {
        out = curView;
        maybeHasWs = true;
      }
      open = false;
      return true;
    }
    return false;
  }
};

// Arena-backed open-addressing set of deduplicated sequences with 16-bit hash-tag prefilter in slots.
// Slot format: ~0ULL = empty; otherwise ((h & 0xFFFF000000000000ULL) | (uint64_t)(uint32_t)entryIdx).
struct FlatSeqSet {
  struct Entry { size_t off, len; uint64_t hash; };
  std::vector<char> arena;
  std::vector<Entry> entries;
  std::vector<uint64_t> slots;

  explicit FlatSeqSet(size_t reserveCount, size_t approxBytes) {
    const size_t cap = reserveCount ? reserveCount : 16;
    entries.reserve(cap);
    size_t nSlots = 32;
    while (nSlots < cap * 2) nSlots <<= 1;
    slots.assign(nSlots, ~0ULL);
    arena.reserve(approxBytes);
  }

  void rehash() {
    const size_t nSlots = slots.size() * 2;
    slots.assign(nSlots, ~0ULL);
    const size_t mask = nSlots - 1;
    for (size_t i = 0; i < entries.size(); ++i) {
      const uint64_t h = entries[i].hash;
      size_t idx = (size_t)h & mask;
      while (slots[idx] != ~0ULL) idx = (idx + 1) & mask;
      slots[idx] = (h & 0xFFFF000000000000ULL) | (uint64_t)(uint32_t)i;
    }
  }

  bool insertIfAbsent(const char* p, size_t n, uint64_t h) {
    if ((entries.size() + 1) * 2 > slots.size()) rehash();
    const size_t mask = slots.size() - 1;
    const uint64_t tag = h & 0xFFFF000000000000ULL;
    size_t idx = (size_t)h & mask;
    while (true) {
      const uint64_t s = slots[idx];
      if (s == ~0ULL) break;
      if ((s & 0xFFFF000000000000ULL) == tag) {
        const Entry& e = entries[(size_t)(uint32_t)s];
        if (e.hash == h && e.len == n && (n == 0 || std::memcmp(arena.data() + e.off, p, n) == 0)) {
          return false;
        }
      }
      idx = (idx + 1) & mask;
    }
    const size_t off = arena.size();
    if (n) {
      arena.resize(off + n);
      std::memcpy(arena.data() + off, p, n);
    }
    slots[idx] = tag | (uint64_t)(uint32_t)entries.size();
    entries.push_back({off, n, h});
    return true;
  }

  // Zero-copy commit when candidate bytes were already written at arena[arenaOff .. arenaOff + n).
  bool commitInPlace(size_t arenaOff, size_t n, uint64_t h) {
    if ((entries.size() + 1) * 2 > slots.size()) rehash();
    const size_t mask = slots.size() - 1;
    const uint64_t tag = h & 0xFFFF000000000000ULL;
    size_t idx = (size_t)h & mask;
    const char* p = arena.data() + arenaOff;
    while (true) {
      const uint64_t s = slots[idx];
      if (s == ~0ULL) break;
      if ((s & 0xFFFF000000000000ULL) == tag) {
        const Entry& e = entries[(size_t)(uint32_t)s];
        if (e.hash == h && e.len == n && (n == 0 || std::memcmp(arena.data() + e.off, p, n) == 0)) {
          return false;
        }
      }
      idx = (idx + 1) & mask;
    }
    slots[idx] = tag | (uint64_t)(uint32_t)entries.size();
    entries.push_back({arenaOff, n, h});
    return true;
  }
};

struct FusedScanResult { size_t flen, cols; bool foundWs; };

inline FusedScanResult scanAndTokeniseRowScalar(
    const unsigned char* s, size_t len, bool checkWs,
    char* fDst, int8_t* tDst, uint8_t* dDst,
    const std::array<uint8_t, 256>& up, const std::array<int8_t, 256>& pLut,
    const std::array<uint8_t, 256>& ws) noexcept {
  size_t flen = 0, cols = 0;
  int lower = 0;
  for (size_t k = 0; k < len; ++k) {
    const unsigned char ch = s[k];
    fDst[flen] = (char)up[ch];
    flen += (size_t)(ch != '-');
    const int8_t code = pLut[ch];
    if (code >= 0) {
      tDst[cols] = code;
      if (dDst) dDst[cols] = (uint8_t)(lower < 255 ? lower : 255);
      ++cols; lower = 0;
    } else if ((unsigned)(ch - 'a') < 26u) {
      if (lower < 255) ++lower;
    } else if (checkWs && ws[ch]) {
      return {0, 0, true};
    }
  }
  return {flen, cols, false};
}

#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
__attribute__((target("avx2")))
inline size_t compact32Avx2(__m256i v, uint32_t mask, void* dstPtr) noexcept {
  auto* dst = (char*)dstPtr;
  if (mask == 0xFFFFFFFFu) {
    _mm256_storeu_si256((__m256i*)dst, v);
    return 32;
  }
  if (mask == 0u) return 0;
  size_t out = 0;
  const __m128i lo128 = _mm256_castsi256_si128(v);
  const __m128i hi128 = _mm256_extracti128_si256(v, 1);
  const unsigned m0 = mask & 0xFFu, m1 = (mask >> 8) & 0xFFu,
                 m2 = (mask >> 16) & 0xFFu, m3 = mask >> 24;
  if (m0) {
    _mm_storel_epi64((__m128i*)(dst + out), _mm_shuffle_epi8(lo128, _mm_loadl_epi64((const __m128i*)&detail::COMPACT8_LUT[m0])));
    out += detail::POPCNT8_LUT[m0];
  }
  if (m1) {
    _mm_storel_epi64((__m128i*)(dst + out), _mm_shuffle_epi8(_mm_srli_si128(lo128, 8), _mm_loadl_epi64((const __m128i*)&detail::COMPACT8_LUT[m1])));
    out += detail::POPCNT8_LUT[m1];
  }
  if (m2) {
    _mm_storel_epi64((__m128i*)(dst + out), _mm_shuffle_epi8(hi128, _mm_loadl_epi64((const __m128i*)&detail::COMPACT8_LUT[m2])));
    out += detail::POPCNT8_LUT[m2];
  }
  if (m3) {
    _mm_storel_epi64((__m128i*)(dst + out), _mm_shuffle_epi8(_mm_srli_si128(hi128, 8), _mm_loadl_epi64((const __m128i*)&detail::COMPACT8_LUT[m3])));
    out += detail::POPCNT8_LUT[m3];
  }
  return out;
}

__attribute__((target("avx2")))
inline FusedScanResult scanAndTokeniseRowAvx2(
    const unsigned char* s, size_t len, bool checkWs,
    char* fDst, int8_t* tDst, uint8_t* dDst,
    const std::array<uint8_t, 256>& up, const std::array<int8_t, 256>& pLut,
    const std::array<uint8_t, 256>& ws) noexcept {
  const __m256i vShiftA = _mm256_set1_epi8((char)('A' - 128));
  const __m256i vShifta = _mm256_set1_epi8((char)('a' - 128));
  const __m256i vLimHi = _mm256_set1_epi8(-102);
  const __m256i vA = _mm256_set1_epi8('A'), v15 = _mm256_set1_epi8(15), v32 = _mm256_set1_epi8(0x20);
  const __m256i vDash = _mm256_set1_epi8('-'), vGap = _mm256_set1_epi8((char)MSA_GAP), vZero = _mm256_setzero_si256();
  const __m256i vLutLo = _mm256_setr_epi8(
      0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14,
      0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14);
  const __m256i vLutHi = _mm256_setr_epi8(
      5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 0, 0, 0, 0, 0, 0,
      5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 0, 0, 0, 0, 0, 0);

  size_t k = 0, flen = 0, cols = 0;
  int lower = 0;
  while (k < len) {
    size_t scalarStop = len;
    while (k + 32 <= len) {
      const __m256i v = _mm256_loadu_si256((const __m256i*)(s + k));
      const __m256i isUpper = _mm256_cmpgt_epi8(vLimHi, _mm256_sub_epi8(v, vShiftA));
      const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
      const __m256i isLower = _mm256_cmpgt_epi8(vLimHi, _mm256_sub_epi8(v, vShifta));
      const __m256i isMatch = _mm256_or_si256(isUpper, isDash);
      const uint32_t validMask = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(isMatch, isLower));
      if (validMask != 0xFFFFFFFFu) {
        scalarStop = k + (size_t)detail::ctz32(~validMask) + 1;
        break;
      }
      const __m256i upperV = _mm256_sub_epi8(v, _mm256_and_si256(isLower, v32));
      const uint32_t keepMask = ~(uint32_t)_mm256_movemask_epi8(isDash);
      flen += compact32Avx2(upperV, keepMask, fDst + flen);

      const __m256i vIdx = _mm256_sub_epi8(v, vA);
      const __m256i tok = _mm256_blendv_epi8(
          _mm256_blendv_epi8(_mm256_shuffle_epi8(vLutLo, vIdx), _mm256_shuffle_epi8(vLutHi, vIdx),
                             _mm256_cmpgt_epi8(vIdx, v15)),
          vGap, isDash);
      const uint32_t lowMask = (uint32_t)_mm256_movemask_epi8(isLower);
      if (lowMask == 0u && (!dDst || lower == 0)) {
        _mm256_storeu_si256((__m256i*)(tDst + cols), tok);
        if (dDst) _mm256_storeu_si256((__m256i*)(dDst + cols), vZero);
        cols += 32;
      } else {
        const uint32_t matchMask = ~lowMask;
        const size_t nMatch = compact32Avx2(tok, matchMask, tDst + cols);
        if (nMatch == 0) {
          lower = lower + 32 < 255 ? lower + 32 : 255;
        } else {
          if (dDst) {
            _mm256_storeu_si256((__m256i*)(dDst + cols), vZero);
            if (lower > 0) { dDst[cols] = (uint8_t)lower; lower = 0; }
            uint32_t lm = lowMask;
            while (lm) {
              const unsigned pos = (unsigned)detail::ctz32(lm);
              lm &= lm - 1u;
              const uint32_t before = matchMask & ((1u << pos) - 1u);
              const size_t mi = (size_t)detail::POPCNT8_LUT[before & 0xFFu] +
                                detail::POPCNT8_LUT[(before >> 8) & 0xFFu] +
                                detail::POPCNT8_LUT[(before >> 16) & 0xFFu] +
                                detail::POPCNT8_LUT[before >> 24];
              if (mi < nMatch) {
                uint8_t& d = dDst[cols + mi];
                if (d < 255) ++d;
              } else {
                if (lower < 255) ++lower;
              }
            }
          }
          cols += nMatch;
        }
      }
      k += 32;
    }
    while (k < len && k < scalarStop) {
      const unsigned char ch = s[k++];
      fDst[flen] = (char)up[ch];
      flen += (size_t)(ch != '-');
      const int8_t code = pLut[ch];
      if (code >= 0) {
        tDst[cols] = code;
        if (dDst) dDst[cols] = (uint8_t)(lower < 255 ? lower : 255);
        ++cols; lower = 0;
      } else if ((unsigned)(ch - 'a') < 26u) {
        if (lower < 255) ++lower;
      } else if (checkWs && ws[ch]) {
        return {0, 0, true};
      }
    }
  }
  return {flen, cols, false};
}

#if LF_BOLTZ_AVX512VBMI2
__attribute__((target("avx512f,avx512bw,avx512vbmi2,popcnt")))
inline FusedScanResult scanAndTokeniseRowAvx512(
    const unsigned char* s, size_t len, bool checkWs,
    char* fDst, int8_t* tDst, uint8_t* dDst,
    const std::array<uint8_t, 256>& up, const std::array<int8_t, 256>& pLut,
    const std::array<uint8_t, 256>& ws) noexcept {
  const __m512i vA = _mm512_set1_epi8('A'), va = _mm512_set1_epi8('a');
  const __m512i v26 = _mm512_set1_epi8(26), v15 = _mm512_set1_epi8(15), v32 = _mm512_set1_epi8(0x20);
  const __m512i vDash = _mm512_set1_epi8('-'), vGap = _mm512_set1_epi8((char)MSA_GAP), vZero = _mm512_setzero_si512();
  const __m128i lutLo128 = _mm_setr_epi8(0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14);
  const __m128i lutHi128 = _mm_setr_epi8(5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 0, 0, 0, 0, 0, 0);
  const __m512i vLutLo = _mm512_broadcast_i32x4(lutLo128);
  const __m512i vLutHi = _mm512_broadcast_i32x4(lutHi128);

  size_t k = 0, flen = 0, cols = 0;
  int lower = 0;
  while (k < len) {
    size_t scalarStop = len;
    while (k + 64 <= len) {
      const __m512i v = _mm512_loadu_si512((const void*)(s + k));
      const __mmask64 isUpperM = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, vA), v26);
      const __mmask64 isLowerM = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, va), v26);
      const __mmask64 isDashM = _mm512_cmpeq_epi8_mask(v, vDash);
      const __mmask64 matchM = isUpperM | isDashM;
      const __mmask64 validM = matchM | isLowerM;
      if (validM != ~(__mmask64)0ULL) {
        scalarStop = k + (size_t)__builtin_ctzll(~(uint64_t)validM) + 1;
        break;
      }
      const __m512i upperV = _mm512_mask_sub_epi8(v, isLowerM, v, v32);
      const __mmask64 keepM = ~isDashM;
      if (keepM == ~(__mmask64)0ULL) {
        _mm512_storeu_si512((void*)(fDst + flen), upperV);
        flen += 64;
      } else if (keepM != 0) {
        _mm512_mask_compressstoreu_epi8((void*)(fDst + flen), keepM, upperV);
        flen += (size_t)__builtin_popcountll((uint64_t)keepM);
      }

      const __m512i vIdx = _mm512_sub_epi8(v, vA);
      __m512i tok = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(vLutLo, vIdx),
                                             _mm512_cmpgt_epi8_mask(vIdx, v15), vLutHi, vIdx);
      tok = _mm512_mask_mov_epi8(tok, isDashM, vGap);
      if (isLowerM == 0 && (!dDst || lower == 0)) {
        _mm512_storeu_si512((void*)(tDst + cols), tok);
        if (dDst) _mm512_storeu_si512((void*)(dDst + cols), vZero);
        cols += 64;
      } else {
        const size_t nMatch = (size_t)__builtin_popcountll((uint64_t)matchM);
        if (nMatch == 0) {
          lower = lower + 64 < 255 ? lower + 64 : 255;
        } else {
          _mm512_mask_compressstoreu_epi8((void*)(tDst + cols), matchM, tok);
          if (dDst) {
            _mm512_storeu_si512((void*)(dDst + cols), vZero);
            if (lower > 0) { dDst[cols] = (uint8_t)lower; lower = 0; }
            uint64_t lm = (uint64_t)isLowerM;
            const uint64_t mm = (uint64_t)matchM;
            while (lm) {
              const unsigned pos = (unsigned)__builtin_ctzll(lm);
              lm &= lm - 1ULL;
              const size_t mi = (size_t)__builtin_popcountll(mm & ((1ULL << pos) - 1ULL));
              if (mi < nMatch) {
                uint8_t& d = dDst[cols + mi];
                if (d < 255) ++d;
              } else {
                if (lower < 255) ++lower;
              }
            }
          }
          cols += nMatch;
        }
      }
      k += 64;
    }
    while (k < len && k < scalarStop) {
      const unsigned char ch = s[k++];
      fDst[flen] = (char)up[ch];
      flen += (size_t)(ch != '-');
      const int8_t code = pLut[ch];
      if (code >= 0) {
        tDst[cols] = code;
        if (dDst) dDst[cols] = (uint8_t)(lower < 255 ? lower : 255);
        ++cols; lower = 0;
      } else if ((unsigned)(ch - 'a') < 26u) {
        if (lower < 255) ++lower;
      } else if (checkWs && ws[ch]) {
        return {0, 0, true};
      }
    }
  }
  return {flen, cols, false};
}
#endif

__attribute__((target("avx2")))
inline void packRunAvx2(int* dst, const int8_t* st, const uint8_t* sd, int n, int baseFlags) noexcept {
  const __m256i vFlags = _mm256_set1_epi32(baseFlags);
  int k = 0;
  if (!sd) {
    for (; k + 8 <= n; k += 8)
      _mm256_storeu_si256((__m256i*)(dst + k), _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(st + k))), vFlags));
    for (; k < n; ++k) dst[k] = (int)(uint8_t)st[k] | baseFlags;
  } else {
    for (; k + 8 <= n; k += 8) {
      const __m256i t = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(st + k)));
      const __m256i d = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(sd + k))), 8);
      _mm256_storeu_si256((__m256i*)(dst + k), _mm256_or_si256(_mm256_or_si256(t, d), vFlags));
    }
    for (; k < n; ++k) dst[k] = (int)(uint8_t)st[k] | ((int)sd[k] << 8) | baseFlags;
  }
}

#if LF_BOLTZ_AVX512VBMI2
__attribute__((target("avx512f")))
inline void packRunAvx512(int* dst, const int8_t* st, const uint8_t* sd, int n, int baseFlags) noexcept {
  const __m512i vFlags = _mm512_set1_epi32(baseFlags);
  int k = 0;
  if (!sd) {
    for (; k + 16 <= n; k += 16)
      _mm512_storeu_si512((void*)(dst + k), _mm512_or_si512(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(st + k))), vFlags));
    for (; k < n; ++k) dst[k] = (int)(uint8_t)st[k] | baseFlags;
  } else {
    for (; k + 16 <= n; k += 16) {
      const __m512i t = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(st + k)));
      const __m512i d = _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(sd + k))), 8);
      _mm512_storeu_si512((void*)(dst + k), _mm512_or_si512(_mm512_or_si512(t, d), vFlags));
    }
    for (; k < n; ++k) dst[k] = (int)(uint8_t)st[k] | ((int)sd[k] << 8) | baseFlags;
  }
}
#endif

__attribute__((target("avx2")))
inline void accumDelAvx2(uint32_t* colDel, const uint8_t* sd, int avail, uint32_t w) noexcept {
  int j = 0;
  if (w == 1u) {
    for (; j + 32 <= avail; j += 32) {
      const __m256i v = _mm256_loadu_si256((const __m256i*)(sd + j));
      const __m128i lo = _mm256_castsi256_si128(v);
      const __m128i hi = _mm256_extracti128_si256(v, 1);
      _mm256_storeu_si256((__m256i*)(colDel + j + 0), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(colDel + j + 0)), _mm256_cvtepu8_epi32(lo)));
      _mm256_storeu_si256((__m256i*)(colDel + j + 8), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(colDel + j + 8)), _mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))));
      _mm256_storeu_si256((__m256i*)(colDel + j + 16), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(colDel + j + 16)), _mm256_cvtepu8_epi32(hi)));
      _mm256_storeu_si256((__m256i*)(colDel + j + 24), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(colDel + j + 24)), _mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))));
    }
    for (; j < avail; ++j) colDel[j] += (uint32_t)sd[j];
  } else {
    const __m256i vw = _mm256_set1_epi32((int)w);
    for (; j + 32 <= avail; j += 32) {
      const __m256i v = _mm256_loadu_si256((const __m256i*)(sd + j));
      const __m128i lo = _mm256_castsi256_si128(v);
      const __m128i hi = _mm256_extracti128_si256(v, 1);
      _mm256_storeu_si256((__m256i*)(colDel + j + 0), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(colDel + j + 0)), _mm256_mullo_epi32(_mm256_cvtepu8_epi32(lo), vw)));
      _mm256_storeu_si256((__m256i*)(colDel + j + 8), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(colDel + j + 8)), _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), vw)));
      _mm256_storeu_si256((__m256i*)(colDel + j + 16), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(colDel + j + 16)), _mm256_mullo_epi32(_mm256_cvtepu8_epi32(hi), vw)));
      _mm256_storeu_si256((__m256i*)(colDel + j + 24), _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(colDel + j + 24)), _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), vw)));
    }
    for (; j < avail; ++j) colDel[j] += w * (uint32_t)sd[j];
  }
}

__attribute__((target("avx2")))
inline void narrowTokAvx2(int8_t* dst, const int* src, int n) noexcept {
  const __m256i vMask = _mm256_set1_epi32(0xFF);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256i a = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(src + i)), vMask);
    const __m256i b = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(src + i + 8)), vMask);
    const __m256i p16 = _mm256_packus_epi32(a, b);
    const __m256i p8 = _mm256_packus_epi16(p16, p16);
    const __m128i lo = _mm256_castsi256_si128(p8);
    const __m128i hi = _mm256_extracti128_si256(p8, 1);
    const __m128i res = _mm_unpacklo_epi32(lo, hi);
    // p16 has [a0..3, b0..3 | a4..7, b4..7]; p8 has [a0..3, b0..3, a0..3, b0..3 | a4..7, b4..7, ...].
    // res has [a0..3, a4..7, b0..3, b4..7] = exact order 0..15!
    _mm_storeu_si128((__m128i*)(dst + i), res);
  }
  for (; i < n; ++i) dst[i] = (int8_t)src[i];
}

__attribute__((target("avx2")))
inline void narrowDelAvx2(uint8_t* dst, const int* src, int n) noexcept {
  const __m256i v255 = _mm256_set1_epi32(255);
  const __m256i vMask = _mm256_set1_epi32(0xFF);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256i a = _mm256_and_si256(_mm256_min_epi32(_mm256_loadu_si256((const __m256i*)(src + i)), v255), vMask);
    const __m256i b = _mm256_and_si256(_mm256_min_epi32(_mm256_loadu_si256((const __m256i*)(src + i + 8)), v255), vMask);
    const __m256i p16 = _mm256_packus_epi32(a, b);
    const __m256i p8 = _mm256_packus_epi16(p16, p16);
    const __m128i res = _mm_unpacklo_epi32(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
    _mm_storeu_si128((__m128i*)(dst + i), res);
  }
  for (; i < n; ++i) dst[i] = (uint8_t)std::min(src[i], 255);
}

__attribute__((target("avx2")))
inline void widenRowAvx2(const int8_t* srcTok, const uint8_t* srcDel, int* dstTok, int* dstDel, size_t n) noexcept {
  size_t k = 0;
  for (; k + 8 <= n; k += 8) {
    _mm256_storeu_si256((__m256i*)(dstTok + k), _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(srcTok + k))));
    _mm256_storeu_si256((__m256i*)(dstDel + k), _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(srcDel + k))));
  }
  for (; k < n; ++k) { dstTok[k] = srcTok[k]; dstDel[k] = srcDel[k]; }
}
#endif

#if LF_BOLTZ_ARM64_NEON
inline size_t compact16Neon(uint8x16_t v, uint32_t m0, uint32_t m1, void* dstPtr) noexcept {
  auto* dst = (uint8_t*)dstPtr;
  if (m0 == 0xFFu && m1 == 0xFFu) {
    vst1q_u8(dst, v);
    return 16;
  }
  size_t out = 0;
  if (m0) {
    vst1_u8(dst, vtbl1_u8(vget_low_u8(v), vld1_u8(reinterpret_cast<const uint8_t*>(&detail::COMPACT8_LUT[m0]))));
    out += detail::POPCNT8_LUT[m0];
  }
  if (m1) {
    vst1_u8(dst + out, vtbl1_u8(vget_high_u8(v), vld1_u8(reinterpret_cast<const uint8_t*>(&detail::COMPACT8_LUT[m1]))));
    out += detail::POPCNT8_LUT[m1];
  }
  return out;
}

inline FusedScanResult scanAndTokeniseRowNeon(
    const unsigned char* s, size_t len, bool checkWs,
    char* fDst, int8_t* tDst, uint8_t* dDst,
    const std::array<uint8_t, 256>& up, const std::array<int8_t, 256>& pLut,
    const std::array<uint8_t, 256>& ws) noexcept {
  static constexpr uint8_t kLutLo[16] = {0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14};
  static constexpr uint8_t kLutHi[16] = {5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 0, 0, 0, 0, 0, 0};
  static constexpr uint8_t kBitW[8] = {1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16x2_t lut2 = {{vld1q_u8(kLutLo), vld1q_u8(kLutHi)}};
  const uint8x8_t vBit = vld1_u8(kBitW);
  const uint8x16_t vA = vdupq_n_u8('A'), va = vdupq_n_u8('a'), v26 = vdupq_n_u8(26), v32 = vdupq_n_u8(0x20);
  const uint8x16_t vDash = vdupq_n_u8('-'), vGap = vdupq_n_u8((uint8_t)MSA_GAP), vZero = vdupq_n_u8(0);

  size_t k = 0, flen = 0, cols = 0;
  int lower = 0;
  while (k < len) {
    size_t scalarStop = len;
    while (k + 16 <= len) {
      const uint8x16_t v = vld1q_u8(s + k);
      const uint8x16_t isUpper = vcltq_u8(vsubq_u8(v, vA), v26);
      const uint8x16_t isDash = vceqq_u8(v, vDash);
      const uint8x16_t isLower = vcltq_u8(vsubq_u8(v, va), v26);
      const uint8x16_t isMatch = vorrq_u8(isUpper, isDash);
      const uint8x16_t allValid = vorrq_u8(isMatch, isLower);
      if (vminvq_u8(allValid) == 0) {
        const uint32_t vm0 = vaddv_u8(vand_u8(vget_low_u8(allValid), vBit));
        const uint32_t vm1 = vaddv_u8(vand_u8(vget_high_u8(allValid), vBit));
        const uint32_t validMask = vm0 | (vm1 << 8);
        scalarStop = k + (size_t)detail::ctz32(~validMask) + 1;
        break;
      }

      const uint8x16_t upperV = vsubq_u8(v, vandq_u8(isLower, v32));
      if (vmaxvq_u8(isDash) == 0) {
        vst1q_u8((uint8_t*)(fDst + flen), upperV);
        flen += 16;
      } else {
        const uint8x16_t keepV = vmvnq_u8(isDash);
        const uint32_t km0 = vaddv_u8(vand_u8(vget_low_u8(keepV), vBit));
        const uint32_t km1 = vaddv_u8(vand_u8(vget_high_u8(keepV), vBit));
        flen += compact16Neon(upperV, km0, km1, fDst + flen);
      }

      const uint8x16_t tok = vbslq_u8(isDash, vGap, vqtbl2q_u8(lut2, vsubq_u8(v, vA)));
      if (vmaxvq_u8(isLower) == 0 && (!dDst || lower == 0)) {
        vst1q_u8((uint8_t*)(tDst + cols), tok);
        if (dDst) vst1q_u8(dDst + cols, vZero);
        cols += 16;
      } else {
        const uint32_t lm0 = vaddv_u8(vand_u8(vget_low_u8(isLower), vBit));
        const uint32_t lm1 = vaddv_u8(vand_u8(vget_high_u8(isLower), vBit));
        const uint32_t lowMask = lm0 | (lm1 << 8);
        const uint32_t mm0 = (~lm0) & 0xFFu, mm1 = (~lm1) & 0xFFu;
        const size_t nMatch = compact16Neon(tok, mm0, mm1, tDst + cols);
        if (nMatch == 0) {
          lower = lower + 16 < 255 ? lower + 16 : 255;
        } else {
          if (dDst) {
            vst1q_u8(dDst + cols, vZero);
            if (lower > 0) { dDst[cols] = (uint8_t)lower; lower = 0; }
            const uint32_t matchMask = mm0 | (mm1 << 8);
            uint32_t lm = lowMask;
            while (lm) {
              const unsigned pos = (unsigned)detail::ctz32(lm);
              lm &= lm - 1u;
              const uint32_t before = matchMask & ((1u << pos) - 1u);
              const size_t mi = (size_t)detail::POPCNT8_LUT[before & 0xFFu] + detail::POPCNT8_LUT[before >> 8];
              if (mi < nMatch) {
                uint8_t& d = dDst[cols + mi];
                if (d < 255) ++d;
              } else {
                if (lower < 255) ++lower;
              }
            }
          }
          cols += nMatch;
        }
      }
      k += 16;
    }
    while (k < len && k < scalarStop) {
      const unsigned char ch = s[k++];
      fDst[flen] = (char)up[ch];
      flen += (size_t)(ch != '-');
      const int8_t code = pLut[ch];
      if (code >= 0) {
        tDst[cols] = code;
        if (dDst) dDst[cols] = (uint8_t)(lower < 255 ? lower : 255);
        ++cols; lower = 0;
      } else if ((unsigned)(ch - 'a') < 26u) {
        if (lower < 255) ++lower;
      } else if (checkWs && ws[ch]) {
        return {0, 0, true};
      }
    }
  }
  return {flen, cols, false};
}

inline void packRunNeon(int* dst, const int8_t* st, const uint8_t* sd, int n, int baseFlags) noexcept {
  const uint32x4_t vFlags = vdupq_n_u32((uint32_t)baseFlags);
  int k = 0;
  if (!sd) {
    for (; k + 16 <= n; k += 16) {
      const uint8x16_t t = vld1q_u8((const uint8_t*)(st + k));
      const uint16x8_t tLo = vmovl_u8(vget_low_u8(t)), tHi = vmovl_u8(vget_high_u8(t));
      vst1q_s32(dst + k + 0, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_low_u16(tLo)), vFlags)));
      vst1q_s32(dst + k + 4, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_high_u16(tLo)), vFlags)));
      vst1q_s32(dst + k + 8, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_low_u16(tHi)), vFlags)));
      vst1q_s32(dst + k + 12, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_high_u16(tHi)), vFlags)));
    }
    for (; k < n; ++k) dst[k] = (int)(uint8_t)st[k] | baseFlags;
  } else {
    for (; k + 16 <= n; k += 16) {
      const uint8x16_t t = vld1q_u8((const uint8_t*)(st + k));
      const uint8x16_t d = vld1q_u8(sd + k);
      const uint16x8_t tdLo = vorrq_u16(vmovl_u8(vget_low_u8(t)), vshlq_n_u16(vmovl_u8(vget_low_u8(d)), 8));
      const uint16x8_t tdHi = vorrq_u16(vmovl_u8(vget_high_u8(t)), vshlq_n_u16(vmovl_u8(vget_high_u8(d)), 8));
      vst1q_s32(dst + k + 0, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_low_u16(tdLo)), vFlags)));
      vst1q_s32(dst + k + 4, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_high_u16(tdLo)), vFlags)));
      vst1q_s32(dst + k + 8, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_low_u16(tdHi)), vFlags)));
      vst1q_s32(dst + k + 12, vreinterpretq_s32_u32(vorrq_u32(vmovl_u16(vget_high_u16(tdHi)), vFlags)));
    }
    for (; k < n; ++k) dst[k] = (int)(uint8_t)st[k] | ((int)sd[k] << 8) | baseFlags;
  }
}

inline void accumDelNeon(uint32_t* colDel, const uint8_t* sd, int avail, uint32_t w) noexcept {
  int j = 0;
  if (w == 1u) {
    for (; j + 16 <= avail; j += 16) {
      const uint8x16_t v = vld1q_u8(sd + j);
      const uint16x8_t lo = vmovl_u8(vget_low_u8(v)), hi = vmovl_u8(vget_high_u8(v));
      vst1q_u32(colDel + j + 0, vaddq_u32(vld1q_u32(colDel + j + 0), vmovl_u16(vget_low_u16(lo))));
      vst1q_u32(colDel + j + 4, vaddq_u32(vld1q_u32(colDel + j + 4), vmovl_u16(vget_high_u16(lo))));
      vst1q_u32(colDel + j + 8, vaddq_u32(vld1q_u32(colDel + j + 8), vmovl_u16(vget_low_u16(hi))));
      vst1q_u32(colDel + j + 12, vaddq_u32(vld1q_u32(colDel + j + 12), vmovl_u16(vget_high_u16(hi))));
    }
    for (; j < avail; ++j) colDel[j] += (uint32_t)sd[j];
  } else {
    for (; j + 16 <= avail; j += 16) {
      const uint8x16_t v = vld1q_u8(sd + j);
      const uint16x8_t lo = vmovl_u8(vget_low_u8(v)), hi = vmovl_u8(vget_high_u8(v));
      vst1q_u32(colDel + j + 0, vmlaq_n_u32(vld1q_u32(colDel + j + 0), vmovl_u16(vget_low_u16(lo)), w));
      vst1q_u32(colDel + j + 4, vmlaq_n_u32(vld1q_u32(colDel + j + 4), vmovl_u16(vget_high_u16(lo)), w));
      vst1q_u32(colDel + j + 8, vmlaq_n_u32(vld1q_u32(colDel + j + 8), vmovl_u16(vget_low_u16(hi)), w));
      vst1q_u32(colDel + j + 12, vmlaq_n_u32(vld1q_u32(colDel + j + 12), vmovl_u16(vget_high_u16(hi)), w));
    }
    for (; j < avail; ++j) colDel[j] += w * (uint32_t)sd[j];
  }
}

inline void narrowTokNeon(int8_t* dst, const int* src, int n) noexcept {
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const uint16x8_t p0 = vcombine_u16(vmovn_u32(vld1q_u32((const uint32_t*)(src + i))),
                                       vmovn_u32(vld1q_u32((const uint32_t*)(src + i + 4))));
    const uint16x8_t p1 = vcombine_u16(vmovn_u32(vld1q_u32((const uint32_t*)(src + i + 8))),
                                       vmovn_u32(vld1q_u32((const uint32_t*)(src + i + 12))));
    vst1q_u8((uint8_t*)(dst + i), vcombine_u8(vmovn_u16(p0), vmovn_u16(p1)));
  }
  for (; i < n; ++i) dst[i] = (int8_t)src[i];
}

inline void narrowDelNeon(uint8_t* dst, const int* src, int n) noexcept {
  const int32x4_t v255 = vdupq_n_s32(255);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const uint16x8_t p0 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(vminq_s32(vld1q_s32(src + i), v255))),
                                       vmovn_u32(vreinterpretq_u32_s32(vminq_s32(vld1q_s32(src + i + 4), v255))));
    const uint16x8_t p1 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(vminq_s32(vld1q_s32(src + i + 8), v255))),
                                       vmovn_u32(vreinterpretq_u32_s32(vminq_s32(vld1q_s32(src + i + 12), v255))));
    vst1q_u8(dst + i, vcombine_u8(vmovn_u16(p0), vmovn_u16(p1)));
  }
  for (; i < n; ++i) dst[i] = (uint8_t)std::min(src[i], 255);
}

inline void widenRowNeon(const int8_t* srcTok, const uint8_t* srcDel, int* dstTok, int* dstDel, size_t n) noexcept {
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const int8x16_t t = vld1q_s8(srcTok + k);
    const int16x8_t tLo = vmovl_s8(vget_low_s8(t)), tHi = vmovl_s8(vget_high_s8(t));
    vst1q_s32(dstTok + k + 0, vmovl_s16(vget_low_s16(tLo)));
    vst1q_s32(dstTok + k + 4, vmovl_s16(vget_high_s16(tLo)));
    vst1q_s32(dstTok + k + 8, vmovl_s16(vget_low_s16(tHi)));
    vst1q_s32(dstTok + k + 12, vmovl_s16(vget_high_s16(tHi)));
    const uint8x16_t d = vld1q_u8(srcDel + k);
    const uint16x8_t dLo = vmovl_u8(vget_low_u8(d)), dHi = vmovl_u8(vget_high_u8(d));
    vst1q_s32(dstDel + k + 0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(dLo))));
    vst1q_s32(dstDel + k + 4, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(dLo))));
    vst1q_s32(dstDel + k + 8, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(dHi))));
    vst1q_s32(dstDel + k + 12, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(dHi))));
  }
  for (; k < n; ++k) { dstTok[k] = srcTok[k]; dstDel[k] = srcDel[k]; }
}
#endif

struct TokenRun {
  int tStart, tEnd, chain, colStart;
  bool active;
  bool contigCols;
};

struct PairingPlan {
  int C = 0;
  int R = 1;
  std::vector<int> chainIds;
  std::vector<int> depth;
  std::vector<int> pairing;
  std::vector<uint8_t> flag;
  std::vector<int> chainOf;
  std::vector<int8_t> query;
  std::vector<TokenRun> runs;
  bool allActive = false;
};

template <class GetKeyFn>
inline PairingPlan buildPairingPlan(const Batch& b, int nMsaChains, const std::vector<int>& msaSizes,
                                    GetKeyFn&& getKey, bool if2) {
  if (b.tokens < 0) throw std::invalid_argument("boltz_pool: negative token count");
  if (nMsaChains < 0 || (size_t)nMsaChains > msaSizes.size())
    throw std::invalid_argument("boltz_pool: nMsaChains out of range");
  const size_t needT = (size_t)b.tokens;
  if (b.seqMask.size() < needT || b.asymId.size() < needT ||
      b.msa.size() < needT || b.residueIndex.size() < needT ||
      b.profile.size() < needT * (size_t)RESTYPES || b.deletionMean.size() < needT) {
    throw std::invalid_argument("boltz_pool: Batch token arrays shorter than b.tokens");
  }
  PairingPlan plan;
  const int T = b.tokens;
  plan.chainIds.reserve(16);
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0) plan.chainIds.push_back(b.asymId[t]);
  std::sort(plan.chainIds.begin(), plan.chainIds.end());
  plan.chainIds.erase(std::unique(plan.chainIds.begin(), plan.chainIds.end()), plan.chainIds.end());
  const int C = (int)plan.chainIds.size();
  plan.C = C;
  plan.depth.assign((size_t)C, 1);
  std::vector<int> chainMsaIdx((size_t)C, -1);
  size_t totalPairedEntries = 0;
  size_t extraUnpairedCap = 0;
  for (int c = 0; c < C; ++c) {
    const int64_t idx = (int64_t)plan.chainIds[(size_t)c] - 1;
    if (idx >= 0 && idx < (int64_t)nMsaChains && msaSizes[(size_t)idx] > 0) {
      chainMsaIdx[(size_t)c] = (int)idx;
      plan.depth[(size_t)c] = msaSizes[(size_t)idx];
      extraUnpairedCap += (size_t)(plan.depth[(size_t)c] - 1);
    }
  }

  constexpr int DENSE_KEY_LIMIT = 65536;
  bool denseKeys = true;
  int maxDenseKey = -1;
  for (int c = 0; c < C; ++c) {
    const int mi = chainMsaIdx[(size_t)c];
    if (mi < 0) continue;
    const int dep = plan.depth[(size_t)c];
    for (int s = 0; s < dep; ++s) {
      const int key = getKey(mi, s);
      if (key == -1) continue;
      ++totalPairedEntries;
      if (key < 0 || key >= DENSE_KEY_LIMIT) denseKeys = false;
      else if (key > maxDenseKey) maxDenseKey = key;
    }
  }
  if (denseKeys && maxDenseKey >= 0 && (int64_t)maxDenseKey > (int64_t)totalPairedEntries * 8 + 4096) {
    denseKeys = false;
  }

  std::vector<int> groupCounts, groupChains, groupLastChain, groupOff;
  std::vector<std::pair<int, int>> groupItems(totalPairedEntries);
  int numGroups = 0;

  if (totalPairedEntries > 0) {
    if (denseKeys) {
      std::vector<int> keyToGroup((size_t)maxDenseKey + 1, -1);
      const size_t estG = std::min<size_t>(totalPairedEntries, (size_t)maxDenseKey + 1);
      groupCounts.reserve(estG);
      groupChains.reserve(estG);
      groupLastChain.reserve(estG);
      for (int c = 0; c < C; ++c) {
        const int mi = chainMsaIdx[(size_t)c];
        if (mi < 0) continue;
        const int dep = plan.depth[(size_t)c];
        for (int s = 0; s < dep; ++s) {
          const int key = getKey(mi, s);
          if (key == -1) continue;
          int g = keyToGroup[(size_t)key];
          if (g < 0) {
            g = numGroups++;
            keyToGroup[(size_t)key] = g;
            groupCounts.push_back(1);
            groupChains.push_back(1);
            groupLastChain.push_back(c);
          } else {
            ++groupCounts[(size_t)g];
            if (groupLastChain[(size_t)g] != c) { ++groupChains[(size_t)g]; groupLastChain[(size_t)g] = c; }
          }
        }
      }
      groupOff.resize((size_t)numGroups + 1, 0);
      for (int g = 0; g < numGroups; ++g) groupOff[(size_t)g + 1] = groupOff[(size_t)g] + groupCounts[(size_t)g];
      std::vector<int> cursor(groupOff.begin(), groupOff.begin() + numGroups);
      for (int c = 0; c < C; ++c) {
        const int mi = chainMsaIdx[(size_t)c];
        if (mi < 0) continue;
        const int dep = plan.depth[(size_t)c];
        for (int s = 0; s < dep; ++s) {
          const int key = getKey(mi, s);
          if (key == -1) continue;
          const int g = keyToGroup[(size_t)key];
          groupItems[(size_t)cursor[(size_t)g]++] = {c, s};
        }
      }
    } else {
      std::unordered_map<int, int> keyToGroup;
      keyToGroup.reserve(totalPairedEntries);
      for (int c = 0; c < C; ++c) {
        const int mi = chainMsaIdx[(size_t)c];
        if (mi < 0) continue;
        const int dep = plan.depth[(size_t)c];
        for (int s = 0; s < dep; ++s) {
          const int key = getKey(mi, s);
          if (key == -1) continue;
          auto [it, inserted] = keyToGroup.emplace(key, numGroups);
          if (inserted) {
            ++numGroups;
            groupCounts.push_back(1);
            groupChains.push_back(1);
            groupLastChain.push_back(c);
          } else {
            const int g = it->second;
            ++groupCounts[(size_t)g];
            if (groupLastChain[(size_t)g] != c) { ++groupChains[(size_t)g]; groupLastChain[(size_t)g] = c; }
          }
        }
      }
      groupOff.resize((size_t)numGroups + 1, 0);
      for (int g = 0; g < numGroups; ++g) groupOff[(size_t)g + 1] = groupOff[(size_t)g] + groupCounts[(size_t)g];
      std::vector<int> cursor(groupOff.begin(), groupOff.begin() + numGroups);
      for (int c = 0; c < C; ++c) {
        const int mi = chainMsaIdx[(size_t)c];
        if (mi < 0) continue;
        const int dep = plan.depth[(size_t)c];
        for (int s = 0; s < dep; ++s) {
          const int key = getKey(mi, s);
          if (key == -1) continue;
          const int g = keyToGroup.find(key)->second;
          groupItems[(size_t)cursor[(size_t)g]++] = {c, s};
        }
      }
    }
  }

  // O(numGroups + C) exact stable descending bucket sort by groupChains[g] (in [1, C]).
  std::vector<int> keptGroups;
  if (numGroups > 0 && C > 0) {
    std::vector<int> bucketCnt((size_t)C + 1, 0);
    int totalKept = 0;
    for (int g = 0; g < numGroups; ++g) {
      if (groupCounts[(size_t)g] > 1) {
        ++bucketCnt[(size_t)groupChains[(size_t)g]];
        ++totalKept;
      }
    }
    keptGroups.resize((size_t)totalKept);
    std::vector<int> bucketPos((size_t)C + 1, 0);
    int acc = 0;
    for (int nc = C; nc >= 1; --nc) {
      bucketPos[(size_t)nc] = acc;
      acc += bucketCnt[(size_t)nc];
    }
    for (int g = 0; g < numGroups; ++g) {
      if (groupCounts[(size_t)g] > 1) {
        keptGroups[(size_t)bucketPos[(size_t)groupChains[(size_t)g]]++] = g;
      }
    }
  }

  std::vector<int> availNext((size_t)C, 1);
  constexpr size_t MAX_PAIRS = 8192, MAX_TOTAL = 16384;
  const size_t estRows = std::min<size_t>(MAX_TOTAL, 1 + extraUnpairedCap + totalPairedEntries);
  plan.pairing.reserve(estRows * (size_t)C);
  plan.flag.reserve(estRows * (size_t)C);
  plan.pairing.assign((size_t)C, 0);
  plan.flag.assign((size_t)C, 1);
  size_t numRows = 1;

  // Compact per-chain occurrence lists for the current group (zero per-group heap allocations).
  std::vector<int> occStart((size_t)C, 0), occCount((size_t)C, 0), occOrder;
  occOrder.reserve((size_t)C);
  for (int g : keptGroups) {
    occOrder.clear();
    const int beg = groupOff[(size_t)g], end = groupOff[(size_t)g + 1];
    // groupItems[beg..end) is already sorted by ascending chain c.
    for (int idx = beg; idx < end; ) {
      const int c = groupItems[(size_t)idx].first;
      int j = idx + 1;
      while (j < end && groupItems[(size_t)j].first == c) ++j;
      occOrder.push_back(c);
      occStart[(size_t)c] = idx;
      occCount[(size_t)c] = j - idx;
      idx = j;
    }
    int most = 0;
    for (int c : occOrder) if (occCount[(size_t)c] > most) most = occCount[(size_t)c];
    for (int i = 0; i < most; ++i) {
      const size_t base = numRows * (size_t)C;
      plan.pairing.resize(base + (size_t)C, -2);
      plan.flag.resize(base + (size_t)C, 0);
      int* pRow = plan.pairing.data() + base;
      uint8_t* fRow = plan.flag.data() + base;
      for (int c : occOrder) {
        const int cnt = occCount[(size_t)c];
        pRow[c] = groupItems[(size_t)(occStart[(size_t)c] + (i % cnt))].second;
        fRow[c] = 1;
      }
      for (int c = 0; c < C; ++c) {
        if (pRow[c] == -2) {
          if (availNext[(size_t)c] < plan.depth[(size_t)c]) pRow[c] = availNext[(size_t)c]++;
          else pRow[c] = -1;
        }
      }
      ++numRows;
      if (numRows >= MAX_PAIRS) break;
    }
    if (numRows >= MAX_PAIRS) break;
  }

  size_t left = 0;
  for (int c = 0; c < C; ++c) {
    if (availNext[(size_t)c] < plan.depth[(size_t)c]) {
      left = std::max(left, (size_t)(plan.depth[(size_t)c] - availNext[(size_t)c]));
    }
  }
  const size_t unpairedRows = std::min(MAX_TOTAL - std::min(MAX_TOTAL, numRows), left);
  if (unpairedRows > 0 && C > 0) {
    const size_t baseStart = numRows * (size_t)C;
    plan.pairing.resize(baseStart + unpairedRows * (size_t)C, -1);
    plan.flag.resize(baseStart + unpairedRows * (size_t)C, 0);
    for (size_t r = 0; r < unpairedRows; ++r) {
      int* pRow = plan.pairing.data() + baseStart + r * (size_t)C;
      for (int c = 0; c < C; ++c) {
        if (availNext[(size_t)c] < plan.depth[(size_t)c]) pRow[c] = availNext[(size_t)c]++;
      }
    }
    numRows += unpairedRows;
  }
  if (numRows > MAX_TOTAL) {
    numRows = MAX_TOTAL;
    plan.pairing.resize(MAX_TOTAL * (size_t)C);
    plan.flag.resize(MAX_TOTAL * (size_t)C);
  }
  plan.R = (int)numRows;

  plan.chainOf.assign((size_t)T, -1);
  if (C > 0) {
    const int minId = plan.chainIds.front(), maxId = plan.chainIds.back();
    if (minId >= 0 && (int64_t)maxId - (int64_t)minId < 4096) {
      std::vector<int> idMap((size_t)(maxId - minId + 1), -1);
      for (int c = 0; c < C; ++c) idMap[(size_t)(plan.chainIds[(size_t)c] - minId)] = c;
      for (int t = 0; t < T; ++t) {
        const int aid = b.asymId[(size_t)t];
        if (aid >= minId && aid <= maxId) plan.chainOf[(size_t)t] = idMap[(size_t)(aid - minId)];
      }
    } else {
      for (int t = 0; t < T; ++t) {
        auto it = std::lower_bound(plan.chainIds.begin(), plan.chainIds.end(), b.asymId[(size_t)t]);
        if (it != plan.chainIds.end() && *it == b.asymId[(size_t)t]) {
          plan.chainOf[(size_t)t] = (int)(it - plan.chainIds.begin());
        }
      }
    }
  }

  plan.query.assign(b.msa.begin(), b.msa.begin() + T);
  if (!if2) {
    const int ligN = (int)b.isLigand.size();
    for (int t = 0; t < T; ++t) {
      if (t < ligN && b.isLigand[(size_t)t] && b.seqMask[(size_t)t] > 0) plan.query[(size_t)t] = 20;
    }
  }

  plan.runs.reserve((size_t)C + 4);
  plan.allActive = (T > 0);
  for (int t = 0; t < T; ) {
    const int c = plan.chainOf[(size_t)t];
    const bool act = (c >= 0 && b.seqMask[(size_t)t] > 0);
    if (!act) plan.allActive = false;
    if (!act) {
      int e = t + 1;
      while (e < T && !(plan.chainOf[(size_t)e] >= 0 && b.seqMask[(size_t)e] > 0)) ++e;
      plan.runs.push_back({t, e, -1, 0, false, false});
      t = e;
    } else {
      const int64_t col0 = (int64_t)b.residueIndex[(size_t)t] - 1;
      int e = t + 1;
      bool contig = (col0 >= 0 && col0 <= std::numeric_limits<int>::max());
      while (e < T && plan.chainOf[(size_t)e] == c && b.seqMask[(size_t)e] > 0) {
        if (contig && (int64_t)b.residueIndex[(size_t)e] - 1 != col0 + (int64_t)(e - t)) contig = false;
        ++e;
      }
      plan.runs.push_back({t, e, c, contig ? (int)col0 : 0, true, contig});
      t = e;
    }
  }
  return plan;
}

}  // namespace boltz_detail

// Flat zero-per-row-alloc twin of boltzChainMsa: fused 1-pass batched parallel SIMD scan + hash + tokenisation.
inline FlatBoltzMsa boltzChainMsaFlat(const std::string& paired, const std::string& unpaired,
                                      size_t maxSeqs = 8192, bool needDeletions = true, bool allowParallel = true) {
  const auto& ws = boltz_detail::wsLut();
  const auto& up = boltz_detail::upperLut();
  const auto& pLut = boltz_detail::protLut();
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = detail::hasAvx2();
#  if LF_BOLTZ_AVX512VBMI2
  const bool useAvx512 = useAvx2 && detail::hasAvx512Vbmi2();
#  endif
#endif

  const size_t target = maxSeqs == 0 ? 1 : maxSeqs;
  const size_t reserveCap = std::min<size_t>(target, 16384);

  // Estimate per-row sequence length from the first non-header line to avoid mid-run arena/token reallocations.
  auto estimateSeqLen = [](const std::string& s) -> size_t {
    const size_t n = s.size();
    size_t pos = 0;
    while (pos < n) {
      const void* nl = std::memchr(s.data() + pos, '\n', n - pos);
      const size_t end = nl ? (size_t)((const char*)nl - s.data()) : n;
      size_t len = end - pos;
      if (len > 0 && s[pos + len - 1] == '\r') --len;
      if (len > 0 && s[pos] == '>') {
        pos = end + 1;
        if (pos < n) {
          const void* nl2 = std::memchr(s.data() + pos, '\n', n - pos);
          const size_t end2 = nl2 ? (size_t)((const char*)nl2 - s.data()) : n;
          size_t l2 = end2 - pos;
          if (l2 > 0 && s[pos + l2 - 1] == '\r') --l2;
          if (l2 > 0 && s[pos] != '>') return l2;
        }
        continue;
      }
      pos = end + 1;
    }
    return 256;
  };
  const size_t estLen = std::max<size_t>(256, estimateSeqLen(!paired.empty() ? paired : unpaired) + 16);
  const size_t approxBytes = std::min<size_t>(paired.size() + unpaired.size(), reserveCap * estLen);
  boltz_detail::FlatSeqSet visited(reserveCap, approxBytes);

  FlatBoltzMsa out;
  out.hasDeletions = needDeletions;
  out.keys.reserve(reserveCap);
  out.rowOff.reserve(reserveCap + 1);
  out.rowOff.push_back(0);
  out.tokens.reserve(approxBytes);
  if (needDeletions) out.deletions.reserve(approxBytes);

  if (!allowParallel) {
    // Zero-copy single-threaded path: scan directly into visited.arena / out.tokens / out.deletions,
    // rolling back in O(1) on duplicates. Eliminates all intermediate batch pools and second memcpy.
    size_t arenaUsed = 0;
    size_t tokUsed = 0;
    std::vector<char> tmpClean;
    auto runScan = [&](const unsigned char* s, size_t len, bool checkWs,
                       char* fDst, int8_t* tDst, uint8_t* dDst) noexcept {
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
#  if LF_BOLTZ_AVX512VBMI2
      if (useAvx512 && len >= 64)
        return boltz_detail::scanAndTokeniseRowAvx512(s, len, checkWs, fDst, tDst, dDst, up, pLut, ws);
#  endif
      if (useAvx2 && len >= 32)
        return boltz_detail::scanAndTokeniseRowAvx2(s, len, checkWs, fDst, tDst, dDst, up, pLut, ws);
#elif LF_BOLTZ_ARM64_NEON
      if (len >= 16)
        return boltz_detail::scanAndTokeniseRowNeon(s, len, checkWs, fDst, tDst, dDst, up, pLut, ws);
#endif
      return boltz_detail::scanAndTokeniseRowScalar(s, len, checkWs, fDst, tDst, dDst, up, pLut, ws);
    };
    auto ensureCap = [](auto& vec, size_t need) {
      const size_t cur = vec.size();
      if (cur < need) vec.resize(std::max(need, std::max<size_t>(4096, cur * 2)));
    };
    auto consumeOne = [&](int key, std::string_view line, bool maybeHasWs,
                          bool isPairedBlock, size_t& havePaired) -> bool {
      const size_t len = line.size();
      ensureCap(visited.arena, arenaUsed + len + 64);
      ensureCap(out.tokens, tokUsed + len + 64);
      if (needDeletions) ensureCap(out.deletions, tokUsed + len + 64);
      char* fDst = visited.arena.data() + arenaUsed;
      int8_t* tDst = out.tokens.data() + tokUsed;
      uint8_t* dDst = needDeletions ? (out.deletions.data() + tokUsed) : nullptr;
      auto r = runScan((const unsigned char*)line.data(), len, maybeHasWs, fDst, tDst, dDst);
      if (r.foundWs) {
        tmpClean.clear();
        tmpClean.reserve(len);
        for (char ch : line) if (!ws[(unsigned char)ch]) tmpClean.push_back(ch);
        if (!isPairedBlock && tmpClean.empty()) return false;
        r = boltz_detail::scanAndTokeniseRowScalar(
            (const unsigned char*)tmpClean.data(), tmpClean.size(), false, fDst, tDst, dDst, up, pLut, ws);
      }
      if (isPairedBlock) {
        if (r.flen == 0) return false;
        ++havePaired;
      }
      const uint64_t h = boltz_detail::hashBytes(fDst, r.flen);
      if (!visited.commitInPlace(arenaUsed, r.flen, h)) return false;
      arenaUsed += r.flen;
      tokUsed += r.cols;
      out.keys.push_back(key);
      out.rowOff.push_back(tokUsed);
      return out.keys.size() >= maxSeqs;
    };

    size_t havePaired = 0;
    if (!paired.empty()) {
      boltz_detail::RecordCursor pCur(paired, ws);
      std::string_view line;
      bool maybeHasWs = false;
      size_t pIdx = 0;
      while (pIdx < 8192 && pCur.next(line, maybeHasWs)) {
        const int key = (int)pIdx++;
        if (line.empty()) continue;
        if (consumeOne(key, line, maybeHasWs, true, havePaired)) break;
      }
    }
    if (out.keys.size() < target && !unpaired.empty()) {
      const size_t maxUn = 16384 - havePaired;
      boltz_detail::RecordCursor uCur(unpaired, ws);
      std::string_view line;
      bool maybeHasWs = false;
      size_t uIdx = 0;
      while (uIdx < maxUn && uCur.next(line, maybeHasWs)) {
        const size_t idx = uIdx++;
        if (havePaired && idx == 0) continue;
        if (line.empty()) continue;
        if (consumeOne(-1, line, maybeHasWs, false, havePaired)) break;
      }
    }
    out.tokens.resize(tokUsed);
    if (needDeletions) out.deletions.resize(tokUsed);
    return out;
  }

  struct RawItem { int key; uint8_t src; uint8_t maybeWs; size_t off; size_t len; };
  struct PreRes { uint64_t hash; size_t flen; size_t cols; uint8_t foundWs; };
  struct AccCopy { size_t srcOff, dstOff, cols; };
  constexpr size_t kMaxBatch = 2048;
  std::vector<RawItem> batch;
  batch.reserve(kMaxBatch);
  std::vector<char> wsBuf;
  std::vector<PreRes> pres;
  std::vector<size_t> fOffsets, tOffsets;
  std::vector<char> flatPool, tmpClean, tmpFlat;
  std::vector<int8_t> tokPool;
  std::vector<uint8_t> delPool;
  std::vector<AccCopy> accCopies;
  accCopies.reserve(kMaxBatch);

  auto batchLimit = [&]() -> size_t {
    const size_t rem = target > out.keys.size() ? (target - out.keys.size()) : 1;
    return std::min<size_t>(kMaxBatch, std::max<size_t>(128, rem + 64));
  };

  auto processBatch = [&](const std::string& srcStr, bool isPairedBlock, size_t& havePaired) -> bool {
    const size_t bn = batch.size();
    if (bn == 0) return false;
    pres.resize(bn);
    fOffsets.resize(bn + 1);
    tOffsets.resize(bn + 1);
    fOffsets[0] = 0;
    tOffsets[0] = 0;
    for (size_t i = 0; i < bn; ++i) {
      const size_t l = batch[i].len;
      fOffsets[i + 1] = fOffsets[i] + l + 64;  // +64B slack for 8/16/32/64B SIMD stores & compaction
      tOffsets[i + 1] = tOffsets[i] + l + 64;
    }
    if (flatPool.size() < fOffsets[bn]) flatPool.resize(fOffsets[bn]);
    if (tokPool.size() < tOffsets[bn]) tokPool.resize(tOffsets[bn]);
    if (needDeletions && delPool.size() < tOffsets[bn]) delPool.resize(tOffsets[bn]);

    auto scanChunk = [&](size_t lo, size_t hi, size_t) {
      for (size_t i = lo; i < hi; ++i) {
        const RawItem& it = batch[i];
        const char* base = it.src == 2 ? wsBuf.data() : srcStr.data();
        const unsigned char* s = (const unsigned char*)(base + it.off);
        char* fDst = flatPool.data() + fOffsets[i];
        int8_t* tDst = tokPool.data() + tOffsets[i];
        uint8_t* dDst = needDeletions ? (delPool.data() + tOffsets[i]) : nullptr;
        boltz_detail::FusedScanResult r;
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
#  if LF_BOLTZ_AVX512VBMI2
        if (useAvx512 && it.len >= 64)
          r = boltz_detail::scanAndTokeniseRowAvx512(s, it.len, it.maybeWs != 0, fDst, tDst, dDst, up, pLut, ws);
        else
#  endif
        if (useAvx2 && it.len >= 32)
          r = boltz_detail::scanAndTokeniseRowAvx2(s, it.len, it.maybeWs != 0, fDst, tDst, dDst, up, pLut, ws);
        else
#elif LF_BOLTZ_ARM64_NEON
        if (it.len >= 16)
          r = boltz_detail::scanAndTokeniseRowNeon(s, it.len, it.maybeWs != 0, fDst, tDst, dDst, up, pLut, ws);
        else
#endif
          r = boltz_detail::scanAndTokeniseRowScalar(s, it.len, it.maybeWs != 0, fDst, tDst, dDst, up, pLut, ws);
        pres[i] = {r.foundWs ? 0ULL : boltz_detail::hashBytes(fDst, r.flen), r.flen, r.cols, (uint8_t)(r.foundWs ? 1 : 0)};
      }
    };
    if (bn >= 256 && tOffsets[bn] >= (size_t)64 * 1024)
      detail::parallelFor(bn, 128, scanChunk);
    else
      scanChunk(0, bn, 0);

    bool full = false;
    accCopies.clear();
    size_t curTokSz = out.tokens.size();
    for (size_t i = 0; i < bn; ++i) {
      const RawItem& it = batch[i];
      PreRes pr = pres[i];
      const char* fPtr = flatPool.data() + fOffsets[i];
      if (pr.foundWs) {
        tmpClean.clear();
        tmpClean.reserve(it.len);
        const char* base = it.src == 2 ? wsBuf.data() : srcStr.data();
        for (size_t k = 0; k < it.len; ++k) {
          const char ch = base[it.off + k];
          if (!ws[(unsigned char)ch]) tmpClean.push_back(ch);
        }
        if (!isPairedBlock && tmpClean.empty()) continue;
        if (tmpFlat.size() < tmpClean.size() + 64) tmpFlat.resize(tmpClean.size() + 64);
        int8_t* tDst = tokPool.data() + tOffsets[i];
        uint8_t* dDst = needDeletions ? (delPool.data() + tOffsets[i]) : nullptr;
        const auto r = boltz_detail::scanAndTokeniseRowScalar(
            (const unsigned char*)tmpClean.data(), tmpClean.size(), false,
            tmpFlat.data(), tDst, dDst, up, pLut, ws);
        pr.flen = r.flen;
        pr.cols = r.cols;
        pr.hash = boltz_detail::hashBytes(tmpFlat.data(), pr.flen);
        fPtr = tmpFlat.data();
      }
      if (isPairedBlock) {
        if (pr.flen == 0) continue;
        ++havePaired;
      }
      if (!visited.insertIfAbsent(fPtr, pr.flen, pr.hash)) continue;
      out.keys.push_back(it.key);
      if (pr.cols) {
        accCopies.push_back({tOffsets[i], curTokSz, pr.cols});
        curTokSz += pr.cols;
      }
      out.rowOff.push_back(curTokSz);
      if (out.keys.size() >= maxSeqs) { full = true; break; }
    }
    if (!accCopies.empty()) {
      out.tokens.resize(curTokSz);
      if (needDeletions) out.deletions.resize(curTokSz);
      int8_t* outTokP = out.tokens.data();
      uint8_t* outDelP = needDeletions ? out.deletions.data() : nullptr;
      const int8_t* srcTokP = tokPool.data();
      const uint8_t* srcDelP = delPool.data();
      auto copyChunk = [&](size_t lo, size_t hi, size_t) {
        for (size_t j = lo; j < hi; ++j) {
          const AccCopy& ac = accCopies[j];
          std::memcpy(outTokP + ac.dstOff, srcTokP + ac.srcOff, ac.cols);
          if (outDelP) std::memcpy(outDelP + ac.dstOff, srcDelP + ac.srcOff, ac.cols);
        }
      };
      if (accCopies.size() >= 256) detail::parallelFor(accCopies.size(), 128, copyChunk);
      else copyChunk(0, accCopies.size(), 0);
    }
    batch.clear();
    wsBuf.clear();
    return full;
  };

  size_t havePaired = 0;

  if (!paired.empty()) {
    boltz_detail::RecordCursor pCur(paired, ws);
    std::string_view line;
    bool maybeHasWs = false;
    size_t pIdx = 0;
    bool full = false;
    size_t curLim = batchLimit();
    while (pIdx < 8192 && pCur.next(line, maybeHasWs)) {
      const int key = (int)pIdx++;
      if (line.empty()) continue;
      uint8_t srcTag = 0;
      size_t off = 0, len = line.size();
      if (!maybeHasWs) {
        srcTag = 2;
        off = wsBuf.size();
        wsBuf.resize(off + len);
        std::memcpy(wsBuf.data() + off, line.data(), len);
      } else {
        off = (size_t)(line.data() - paired.data());
      }
      batch.push_back({key, srcTag, (uint8_t)(maybeHasWs ? 1 : 0), off, len});
      if (batch.size() >= curLim) {
        full = processBatch(paired, true, havePaired);
        if (full) break;
        curLim = batchLimit();
      }
    }
    if (!full && !batch.empty()) processBatch(paired, true, havePaired);
  }

  if (out.keys.size() < target && !unpaired.empty()) {
    const size_t maxUn = 16384 - havePaired;
    boltz_detail::RecordCursor uCur(unpaired, ws);
    std::string_view line;
    bool maybeHasWs = false;
    size_t uIdx = 0;
    bool full = false;
    size_t curLim = batchLimit();
    while (uIdx < maxUn && uCur.next(line, maybeHasWs)) {
      const size_t idx = uIdx++;
      if (havePaired && idx == 0) continue;
      if (line.empty()) continue;
      uint8_t srcTag = 1;
      size_t off = 0, len = line.size();
      if (!maybeHasWs) {
        srcTag = 2;
        off = wsBuf.size();
        wsBuf.resize(off + len);
        std::memcpy(wsBuf.data() + off, line.data(), len);
      } else {
        off = (size_t)(line.data() - unpaired.data());
      }
      batch.push_back({-1, srcTag, (uint8_t)(maybeHasWs ? 1 : 0), off, len});
      if (batch.size() >= curLim) {
        full = processBatch(unpaired, false, havePaired);
        if (full) break;
        curLim = batchLimit();
      }
    }
    if (!full && !batch.empty()) processBatch(unpaired, false, havePaired);
  }

  return out;
}

// one chain's sequences as parse_csv leaves them, from its paired and unpaired a3m (compute_msa's CSV, then parse_csv)
// (maxSeqs: parse_csv's --max_msa_seqs - Boltz-2's 8,192, IntelliFold-2's run_intellifold.py 16,384)
inline std::vector<BoltzSeq> boltzChainMsa(const std::string& paired, const std::string& unpaired, size_t maxSeqs = 8192) {
  FlatBoltzMsa flat = boltzChainMsaFlat(paired, unpaired, maxSeqs, /*needDeletions=*/true, /*allowParallel=*/true);
  const size_t nOut = flat.size();
  std::vector<BoltzSeq> out(nOut);
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = detail::hasAvx2();
#endif
  auto widenWorker = [&](size_t rBegin, size_t rEnd, size_t) {
    for (size_t r = rBegin; r < rEnd; ++r) {
      BoltzSeq& dst = out[r];
      dst.key = flat.keys[r];
      const size_t ro = flat.rowOff[r];
      const size_t len = flat.rowOff[r + 1] - ro;
      if (len == 0) continue;
      dst.tokens.resize(len);
      dst.deletions.resize(len);
      const int8_t* srcTok = flat.tokens.data() + ro;
      const uint8_t* srcDel = flat.deletions.data() + ro;
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2 && len >= 8) {
        boltz_detail::widenRowAvx2(srcTok, srcDel, dst.tokens.data(), dst.deletions.data(), len);
      } else
#elif LF_BOLTZ_ARM64_NEON
      if (len >= 16) {
        boltz_detail::widenRowNeon(srcTok, srcDel, dst.tokens.data(), dst.deletions.data(), len);
      } else
#endif
      {
        int* dt = dst.tokens.data();
        int* dd = dst.deletions.data();
        for (size_t k = 0; k < len; ++k) {
          dt[k] = srcTok[k];
          dd[k] = srcDel[k];
        }
      }
    }
  };
  if (nOut >= 512 && flat.tokens.size() >= 65536) detail::parallelFor(nOut, 256, widenWorker);
  else widenWorker(0, nOut, 0);
  return out;
}

// replaces the batch's MSA with Boltz-2's joined rows (b.msaPaired per cell, packed with them); `msas` one per fold
// chain (polymer chains in order; a chain with none, empty). False, the batch untouched, when no chain has an alignment
// if2: IntelliFold-2's fork of the same featuriser (intellifold/data/feature/featurizer.py): every sequence keeps its own
// deletions (its mapping slices each sequence's own), the query row stays the featuriser's (no UNK on a ligand), the
// profile and the deletion mean (raw counts) are each chain's own over the first rows its own sequence count covers
// (prepare_msa_arrays msa_valid_depths), and its model reads no msa_paired
inline bool applyBoltzMsa(Batch& b, const std::vector<std::vector<BoltzSeq>>& msas, bool if2 = false) {
  bool any = false;
  for (const auto& m : msas) if (m.size() > 1) any = true;
  if (!any) return false;
  std::vector<int> msaSizes(msas.size());
  for (size_t i = 0; i < msas.size(); ++i) msaSizes[i] = (int)msas[i].size();
  auto plan = boltz_detail::buildPairingPlan(
      b, (int)msas.size(), msaSizes,
      [&](int mi, int s) noexcept { return msas[(size_t)mi][(size_t)s].key; }, if2);

  const int T = b.tokens, C = plan.C, R = plan.R;
  std::vector<const std::vector<BoltzSeq>*> msa((size_t)C, nullptr);
  for (int c = 0; c < C; ++c) {
    const int64_t idx = (int64_t)plan.chainIds[(size_t)c] - 1;
    if (idx >= 0 && idx < (int64_t)msas.size() && !msas[(size_t)idx].empty()) msa[(size_t)c] = &msas[(size_t)idx];
  }

  const size_t totalCells = (size_t)R * (size_t)T;
  const bool usePar = totalCells >= 512 * 1024 && R >= 64;
  b.sequences = R;
  b.msaPairedBits = !if2;
  b.pairedRows = 0;
  if (if2) b.msaPaired.clear();
  if (totalCells >= 512 * 1024) {
    const uint8_t maskVal = plan.allActive ? (uint8_t)1 : (uint8_t)0;
    detail::parallelFor(if2 ? 3 : 4, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) {
        if (k == 0) b.msa.assign(totalCells, MSA_GAP);
        else if (k == 1) b.msaMask.assign(totalCells, maskVal);
        else if (k == 2) b.deletionMatrix.assign(totalCells, 0);
        else b.msaPaired.assign(totalCells, 0);
      }
    });
  } else {
    b.msa.assign(totalCells, MSA_GAP);
    b.msaMask.assign(totalCells, plan.allActive ? (uint8_t)1 : (uint8_t)0);
    b.deletionMatrix.assign(totalCells, 0);
    if (!if2) b.msaPaired.assign(totalCells, 0);
  }

  const size_t tStride = (size_t)T;
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = detail::hasAvx2();
#endif
  std::vector<int> chainRows((size_t)C, R);
  if (if2) for (int c = 0; c < C; ++c) chainRows[(size_t)c] = std::min(plan.depth[(size_t)c], R);

  static_assert(RESTYPES == 31, "32-stride counts use slot 31 as out-of-range sink");
  const size_t nThreads = usePar ? std::max<size_t>(1, detail::maxParallelThreads()) : 1;
  const bool useFusedProf = (T > 0 && T <= 4096);
  std::vector<std::vector<uint32_t>> tCnt(useFusedProf ? nThreads : 0);
  std::vector<std::vector<uint32_t>> tDel((useFusedProf && if2) ? nThreads : 0);
  std::vector<std::vector<uint32_t>> tGapRows(useFusedProf ? nThreads : 0);

  if (R > 0) {
    int8_t* mRow = b.msa.data();
    uint8_t* mkRow = plan.allActive ? nullptr : b.msaMask.data();
    int* prRow = if2 ? nullptr : b.msaPaired.data();
    const uint8_t* fRow = plan.flag.data();
    for (int t = 0; t < T; ++t) {
      const int c = plan.chainOf[(size_t)t];
      if (c >= 0 && b.seqMask[(size_t)t] > 0) {
        if (mkRow) mkRow[t] = 1;
        if (prRow) prRow[t] = (int)fRow[c];
        mRow[t] = plan.query[(size_t)t];
      }
    }
  }

  // Fused single-pass scatter + per-thread [T][32] histogram (reads each heap-allocated BoltzSeq once).
  auto scatterRange = [&](size_t lo, size_t hi, size_t tid) {
    uint32_t* cntData = nullptr;
    uint32_t* delData = nullptr;
    uint32_t* gapRows = nullptr;
    if (useFusedProf) {
      auto& lc = tCnt[tid];
      if (lc.empty()) lc.assign((size_t)T * 32u, 0u);
      cntData = lc.data();
      if (if2) {
        auto& ld = tDel[tid];
        if (ld.empty()) ld.assign((size_t)T, 0u);
        delData = ld.data();
      }
      auto& lg = tGapRows[tid];
      if (lg.empty()) lg.assign(plan.runs.size(), 0u);
      gapRows = lg.data();
    }
    for (size_t ur = lo; ur < hi; ++ur) {
      const int r = 1 + (int)ur;
      const int* pRow = plan.pairing.data() + (size_t)r * (size_t)C;
      const uint8_t* fRow = plan.flag.data() + (size_t)r * (size_t)C;
      const size_t rOff = (size_t)r * tStride;
      int8_t* mRow = b.msa.data() + rOff;
      uint8_t* mkRow = plan.allActive ? nullptr : (b.msaMask.data() + rOff);
      uint8_t* dRow = if2 ? (b.deletionMatrix.data() + rOff) : nullptr;
      int* prRow = if2 ? nullptr : (b.msaPaired.data() + rOff);
      for (size_t ri = 0; ri < plan.runs.size(); ++ri) {
        const auto& run = plan.runs[ri];
        if (!run.active) continue;
        const int c = run.chain;
        const int len = run.tEnd - run.tStart;
        if (mkRow) std::memset(mkRow + run.tStart, 1, (size_t)len);
        if (prRow) {
          const int fv = (int)fRow[c];
          if (fv) std::fill_n(prRow + run.tStart, len, fv);
        }
        const bool countRow = cntData && (!if2 || r < chainRows[(size_t)c]);
        const int s = pRow[c];
        if (s < 0 || !msa[(size_t)c]) {
          if (countRow) ++gapRows[ri];
          continue;
        }
        const BoltzSeq& seq = (*msa[(size_t)c])[(size_t)s];
        const int tokSz = (int)seq.tokens.size();
        const int delSz = (int)seq.deletions.size();
        const int* srcTok = seq.tokens.data();
        const int* srcDel = seq.deletions.data();
        if (run.contigCols) {
          const int col0 = run.colStart;
          const int avail = col0 < tokSz ? std::min(len, tokSz - col0) : 0;
          int8_t* mDst = mRow + run.tStart;
          if (avail > 0) {
            if (!countRow) {
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
              if (useAvx2 && avail >= 16) boltz_detail::narrowTokAvx2(mDst, srcTok + col0, avail);
              else
#elif LF_BOLTZ_ARM64_NEON
              if (avail >= 16) boltz_detail::narrowTokNeon(mDst, srcTok + col0, avail);
              else
#endif
              for (int i = 0; i < avail; ++i) mDst[i] = (int8_t)srcTok[col0 + i];
            } else {
              const int* st = srcTok + col0;
              uint32_t* cc = cntData + (size_t)run.tStart * 32u;
              int i = 0;
              for (; i + 4 <= avail; i += 4, cc += 128) {
                const uint8_t b0 = (uint8_t)st[i], b1 = (uint8_t)st[i + 1],
                              b2 = (uint8_t)st[i + 2], b3 = (uint8_t)st[i + 3];
                mDst[i] = (int8_t)b0; mDst[i + 1] = (int8_t)b1;
                mDst[i + 2] = (int8_t)b2; mDst[i + 3] = (int8_t)b3;
                if (((b0 | b1 | b2 | b3) & 0xE0u) == 0u) {
                  cc[b0] += 1u; cc[32u + b1] += 1u; cc[64u + b2] += 1u; cc[96u + b3] += 1u;
                } else {
                  if (b0 < (unsigned)RESTYPES) cc[b0] += 1u;
                  if (b1 < (unsigned)RESTYPES) cc[32u + b1] += 1u;
                  if (b2 < (unsigned)RESTYPES) cc[64u + b2] += 1u;
                  if (b3 < (unsigned)RESTYPES) cc[96u + b3] += 1u;
                }
              }
              for (; i < avail; ++i, cc += 32) {
                const uint8_t b0 = (uint8_t)st[i];
                mDst[i] = (int8_t)b0;
                if (b0 < (unsigned)RESTYPES) cc[b0] += 1u;
              }
            }
          }
          if (countRow && avail < len) {
            uint32_t* cc = cntData + (size_t)(run.tStart + avail) * 32u + (size_t)MSA_GAP;
            for (int i = avail; i < len; ++i, cc += 32) *cc += 1u;
          }
          if (dRow) {
            const int delAvail = col0 < delSz ? std::min(avail, delSz - col0) : 0;
            uint8_t* dDst = dRow + run.tStart;
            if (delAvail > 0) {
              if (!countRow) {
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
                if (useAvx2 && delAvail >= 16) boltz_detail::narrowDelAvx2(dDst, srcDel + col0, delAvail);
                else
#elif LF_BOLTZ_ARM64_NEON
                if (delAvail >= 16) boltz_detail::narrowDelNeon(dDst, srcDel + col0, delAvail);
                else
#endif
                for (int i = 0; i < delAvail; ++i) dDst[i] = (uint8_t)std::min(srcDel[col0 + i], 255);
              } else {
                const int* sd = srcDel + col0;
                uint32_t* dd = delData + run.tStart;
                for (int i = 0; i < delAvail; ++i) {
                  const uint8_t dv = (uint8_t)std::min(sd[i], 255);
                  dDst[i] = dv;
                  dd[i] += (uint32_t)dv;
                }
              }
            }
          }
        } else {
          for (int t = run.tStart; t < run.tEnd; ++t) {
            const int64_t col = (int64_t)b.residueIndex[(size_t)t] - 1;
            if (col >= 0 && col < (int64_t)tokSz) {
              const uint8_t bv = (uint8_t)srcTok[(size_t)col];
              mRow[t] = (int8_t)bv;
              if (countRow && bv < (unsigned)RESTYPES) cntData[(size_t)t * 32u + bv] += 1u;
              if (dRow && col < (int64_t)delSz) {
                const uint8_t dv = (uint8_t)std::min(srcDel[(size_t)col], 255);
                dRow[t] = dv;
                if (countRow) delData[t] += (uint32_t)dv;
              }
            } else if (countRow) {
              cntData[(size_t)t * 32u + (size_t)MSA_GAP] += 1u;
            }
          }
        }
      }
    }
  };
  if (R > 1) {
    if (usePar) detail::parallelFor((size_t)(R - 1), 64, scatterRange);
    else scatterRange(0, (size_t)(R - 1), 0);
  }

  if (useFusedProf) {
    std::vector<uint32_t> cntAll((size_t)T * 32u, 0u);
    std::vector<uint32_t> delAll(if2 ? (size_t)T : 0, 0u);
    std::vector<uint32_t> gapAll(plan.runs.size(), 0u);
    for (size_t tid = 0; tid < nThreads; ++tid) {
      if (!tCnt[tid].empty()) {
        const uint32_t* sc = tCnt[tid].data();
        for (size_t i = 0; i < cntAll.size(); ++i) cntAll[i] += sc[i];
      }
      if (if2 && !tDel[tid].empty()) {
        const uint32_t* sd = tDel[tid].data();
        for (int t = 0; t < T; ++t) delAll[(size_t)t] += sd[t];
      }
      if (!tGapRows[tid].empty()) {
        const uint32_t* sg = tGapRows[tid].data();
        for (size_t ri = 0; ri < plan.runs.size(); ++ri) gapAll[ri] += sg[ri];
      }
    }
    for (size_t ri = 0; ri < plan.runs.size(); ++ri) {
      const auto& run = plan.runs[ri];
      if (run.active) {
        const uint32_t g = gapAll[ri];
        if (g > 0) {
          for (int t = run.tStart; t < run.tEnd; ++t) cntAll[(size_t)t * 32u + (size_t)MSA_GAP] += g;
        }
      } else {
        for (int t = run.tStart; t < run.tEnd; ++t) {
          const int c = plan.chainOf[(size_t)t];
          if (c < 0) {
            if (if2) continue;
            float* pr = b.profile.data() + (size_t)t * RESTYPES;
            std::fill_n(pr, RESTYPES, 0.f);
            pr[MSA_GAP] = 1.f;
            b.deletionMean[(size_t)t] = 0.f;
          } else {
            const int rows = chainRows[(size_t)c];
            float* pr = b.profile.data() + (size_t)t * RESTYPES;
            std::fill_n(pr, RESTYPES, 0.f);
            pr[MSA_GAP] = rows > 0 ? 1.f : 0.f;
            b.deletionMean[(size_t)t] = 0.f;
          }
        }
      }
    }
    for (const auto& run : plan.runs) {
      if (!run.active) continue;
      const int rows = chainRows[(size_t)run.chain];
      for (int t = run.tStart; t < run.tEnd; ++t) {
        uint32_t* cc = cntAll.data() + (size_t)t * 32u;
        const unsigned qv = (unsigned)(int)plan.query[(size_t)t];
        if (qv < (unsigned)RESTYPES) cc[qv] += 1u;
        for (int j = 0; j < RESTYPES; ++j) b.profile[(size_t)t * RESTYPES + j] = (float)((double)cc[j] / rows);
        b.deletionMean[(size_t)t] = if2 ? (float)((double)delAll[(size_t)t] / rows) : 0.f;
      }
    }
    return true;
  }

  // Fallback for very large T (> 4096): frequency-weighted 256-col L1-tiled profile.
  std::vector<std::vector<uint32_t>> seqFreq((size_t)C);
  std::vector<uint32_t> gapFreq((size_t)C, 0);
  for (int c = 0; c < C; ++c) {
    const int lim = chainRows[(size_t)c];
    if (!msa[(size_t)c]) { gapFreq[(size_t)c] = (uint32_t)(lim > 0 ? lim - 1 : 0); continue; }
    seqFreq[(size_t)c].assign((size_t)plan.depth[(size_t)c], 0);
    for (int r = 1; r < lim; ++r) {
      const int s = plan.pairing[(size_t)r * (size_t)C + (size_t)c];
      if (s < 0) ++gapFreq[(size_t)c];
      else ++seqFreq[(size_t)c][(size_t)s];
    }
  }
  struct ProfTile { size_t runIdx; int t0, cw; };
  std::vector<ProfTile> tiles;
  tiles.reserve((size_t)(T / 256) + plan.runs.size() + 1);
  for (size_t ri = 0; ri < plan.runs.size(); ++ri) {
    const auto& run = plan.runs[ri];
    if (!run.active) {
      for (int t = run.tStart; t < run.tEnd; ++t) {
        if (if2 && plan.chainOf[(size_t)t] < 0) continue;
        float* pr = b.profile.data() + (size_t)t * RESTYPES;
        std::fill_n(pr, RESTYPES, 0.f);
        pr[MSA_GAP] = 1.f;
        b.deletionMean[(size_t)t] = 0.f;
      }
    } else {
      for (int t0 = run.tStart; t0 < run.tEnd; t0 += 256)
        tiles.push_back({ri, t0, std::min(256, run.tEnd - t0)});
    }
  }
  auto accumTiles = [&](size_t tLo, size_t tHi, size_t) {
    for (size_t ti = tLo; ti < tHi; ++ti) {
      const ProfTile& pt = tiles[ti];
      const auto& run = plan.runs[pt.runIdx];
      const int c = run.chain;
      const int t0 = pt.t0, cw = pt.cw;
      const int rows = chainRows[(size_t)c];
      uint32_t colCnt[256][32] = {};
      uint32_t colDel[256] = {};
      const uint32_t gAdd = gapFreq[(size_t)c];
      for (int k = 0; k < cw; ++k) {
        const unsigned qv = (unsigned)(int)plan.query[(size_t)(t0 + k)];
        if (qv < (unsigned)RESTYPES) colCnt[k][qv] = 1;
        colCnt[k][MSA_GAP] += gAdd;
      }
      if (msa[(size_t)c]) {
        const auto& vec = *msa[(size_t)c];
        const auto& freq = seqFreq[(size_t)c];
        const int nSeq = plan.depth[(size_t)c];
        for (int s = 0; s < nSeq; ++s) {
          const uint32_t w = freq[(size_t)s];
          if (!w) continue;
          const BoltzSeq& seq = vec[(size_t)s];
          const int tokSz = (int)seq.tokens.size();
          const int delSz = (int)seq.deletions.size();
          const int* srcTok = seq.tokens.data();
          const int* srcDel = seq.deletions.data();
          if (run.contigCols) {
            const int col0 = run.colStart + (t0 - run.tStart);
            const int avail = col0 < tokSz ? std::min(cw, tokSz - col0) : 0;
            if (avail > 0) {
              const int* st = srcTok + col0;
              int k = 0;
              for (; k < avail; ++k) {
                const uint8_t v = (uint8_t)st[k];
                if (v < (unsigned)RESTYPES) colCnt[k][v] += w;
              }
              if (if2) {
                const int delAvail = col0 < delSz ? std::min(avail, delSz - col0) : 0;
                const int* sd = srcDel + col0;
                for (int j = 0; j < delAvail; ++j) colDel[j] += w * (uint32_t)(uint8_t)std::min(sd[j], 255);
              }
            }
            for (int k = avail; k < cw; ++k) colCnt[k][MSA_GAP] += w;
          } else {
            for (int k = 0; k < cw; ++k) {
              const int64_t col = (int64_t)b.residueIndex[(size_t)(t0 + k)] - 1;
              if (col >= 0 && col < (int64_t)tokSz) {
                const uint8_t v = (uint8_t)srcTok[(size_t)col];
                if (v < (unsigned)RESTYPES) colCnt[k][v] += w;
                if (if2 && col < (int64_t)delSz) colDel[k] += w * (uint32_t)(uint8_t)std::min(srcDel[(size_t)col], 255);
              } else {
                colCnt[k][MSA_GAP] += w;
              }
            }
          }
        }
      }
      for (int k = 0; k < cw; ++k) {
        const int t = t0 + k;
        for (int j = 0; j < RESTYPES; ++j) b.profile[(size_t)t * RESTYPES + j] = (float)((double)colCnt[k][j] / rows);
        b.deletionMean[(size_t)t] = if2 ? (float)((double)colDel[k] / rows) : 0.f;
      }
    }
  };
  if (usePar && tiles.size() >= 2) detail::parallelFor(tiles.size(), 1, accumTiles);
  else accumTiles(0, tiles.size(), 0);
  return true;
}

// Flat zero-per-row-alloc twin of applyBoltzMsa: optional direct msaPacked scatter + unique-sequence profile.
inline bool applyBoltzMsaFlat(Batch& b, const std::vector<FlatBoltzMsa>& msas, bool if2 = false,
                              const std::function<int*(size_t)>& allocPacked = {}) {
  for (const auto& fm : msas) {
    if (fm.empty()) continue;
    if (fm.rowOff.size() < fm.keys.size() + 1)
      throw std::invalid_argument("applyBoltzMsaFlat: FlatBoltzMsa rowOff shorter than keys + 1");
    for (size_t s = 0; s < fm.keys.size(); ++s) {
      const size_t lo = fm.rowOff[s], hi = fm.rowOff[s + 1];
      if (lo > hi || hi > fm.tokens.size())
        throw std::invalid_argument("applyBoltzMsaFlat: FlatBoltzMsa rowOff out of bounds");
      if (if2 && fm.hasDeletions && hi > fm.deletions.size())
        throw std::invalid_argument("applyBoltzMsaFlat: FlatBoltzMsa deletions shorter than rowOff");
    }
  }
  bool any = false;
  for (const auto& m : msas) if (m.size() > 1) any = true;
  if (!any) return false;
  std::vector<int> msaSizes(msas.size());
  for (size_t i = 0; i < msas.size(); ++i) msaSizes[i] = (int)msas[i].size();
  auto plan = boltz_detail::buildPairingPlan(
      b, (int)msas.size(), msaSizes,
      [&](int mi, int s) noexcept { return msas[(size_t)mi].keys[(size_t)s]; }, if2);

  const int T = b.tokens, C = plan.C, R = plan.R;
  std::vector<const FlatBoltzMsa*> msa((size_t)C, nullptr);
  for (int c = 0; c < C; ++c) {
    const int64_t idx = (int64_t)plan.chainIds[(size_t)c] - 1;
    if (idx >= 0 && idx < (int64_t)msas.size() && !msas[(size_t)idx].empty()) msa[(size_t)c] = &msas[(size_t)idx];
  }

  const size_t totalCells = (size_t)R * (size_t)T;
  const bool usePar = totalCells >= 512 * 1024 && R >= 64;
  b.sequences = R;
  b.msaPairedBits = !if2;
  b.pairedRows = 0;
  int* const packedDst = (allocPacked && totalCells > 0) ? allocPacked(totalCells) : nullptr;
  if (packedDst) {
    // Keep only row 0 in b.msa / b.msaMask (for affinityProfile) and scatter packed words directly into packedDst.
    b.msa.assign((size_t)T, MSA_GAP);
    b.msaMask.assign((size_t)T, plan.allActive ? (uint8_t)1 : (uint8_t)0);
    b.deletionMatrix.clear();
    b.msaPaired.clear();
  } else {
    if (if2) b.msaPaired.clear();
    if (totalCells >= 512 * 1024) {
      const uint8_t maskVal = plan.allActive ? (uint8_t)1 : (uint8_t)0;
      detail::parallelFor(if2 ? 3 : 4, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t k = lo; k < hi; ++k) {
          if (k == 0) b.msa.assign(totalCells, MSA_GAP);
          else if (k == 1) b.msaMask.assign(totalCells, maskVal);
          else if (k == 2) b.deletionMatrix.assign(totalCells, 0);
          else b.msaPaired.assign(totalCells, 0);
        }
      });
    } else {
      b.msa.assign(totalCells, MSA_GAP);
      b.msaMask.assign(totalCells, plan.allActive ? (uint8_t)1 : (uint8_t)0);
      b.deletionMatrix.assign(totalCells, 0);
      if (!if2) b.msaPaired.assign(totalCells, 0);
    }
  }

  const size_t tStride = (size_t)T;
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = detail::hasAvx2();
#  if LF_BOLTZ_AVX512VBMI2
  const bool useAvx512 = useAvx2 && detail::hasAvx512Vbmi2();
#  endif
#endif
  if (R > 0) {
    int8_t* mRow = b.msa.data();
    uint8_t* mkRow = plan.allActive ? nullptr : b.msaMask.data();
    int* prRow = (packedDst || if2) ? nullptr : b.msaPaired.data();
    const uint8_t* fRow = plan.flag.data();
    for (int t = 0; t < T; ++t) {
      const int c = plan.chainOf[(size_t)t];
      if (c >= 0 && b.seqMask[(size_t)t] > 0) {
        if (mkRow) mkRow[t] = 1;
        if (prRow) prRow[t] = (int)fRow[c];
        mRow[t] = plan.query[(size_t)t];
        if (packedDst) packedDst[t] = (int)(uint8_t)plan.query[(size_t)t] | (1 << 16) | ((!if2 && fRow[c]) ? (1 << 17) : 0);
      } else if (packedDst) {
        packedDst[t] = MSA_GAP;
      }
    }
  }

  auto scatterRange = [&](size_t lo, size_t hi, size_t) {
    for (size_t ur = lo; ur < hi; ++ur) {
      const int r = 1 + (int)ur;
      const int* pRow = plan.pairing.data() + (size_t)r * (size_t)C;
      const uint8_t* fRow = plan.flag.data() + (size_t)r * (size_t)C;
      const size_t rOff = (size_t)r * tStride;
      if (packedDst) {
        int* pkRow = packedDst + rOff;
        for (const auto& run : plan.runs) {
          const int len = run.tEnd - run.tStart;
          if (!run.active) { std::fill_n(pkRow + run.tStart, len, (int)MSA_GAP); continue; }
          const int c = run.chain;
          const int baseFlags = (1 << 16) | ((!if2 && fRow[c]) ? (1 << 17) : 0);
          const int gapWord = (int)MSA_GAP | baseFlags;
          const int s = pRow[c];
          if (s < 0 || !msa[(size_t)c]) { std::fill_n(pkRow + run.tStart, len, gapWord); continue; }
          const FlatBoltzMsa& fm = *msa[(size_t)c];
          const size_t ro = fm.rowOff[(size_t)s];
          const int tokSz = (int)(fm.rowOff[(size_t)s + 1] - ro);
          const int8_t* srcTok = fm.tokens.data() + ro;
          const uint8_t* srcDel = (if2 && fm.hasDeletions) ? (fm.deletions.data() + ro) : nullptr;
          if (run.contigCols) {
            const int col0 = run.colStart;
            const int avail = col0 < tokSz ? std::min(len, tokSz - col0) : 0;
            int* dst = pkRow + run.tStart;
            if (avail > 0) {
              const int8_t* st = srcTok + col0;
              const uint8_t* sd = srcDel ? (srcDel + col0) : nullptr;
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
#  if LF_BOLTZ_AVX512VBMI2
              if (useAvx512 && avail >= 16) {
                boltz_detail::packRunAvx512(dst, st, sd, avail, baseFlags);
              } else
#  endif
              if (useAvx2 && avail >= 8) {
                boltz_detail::packRunAvx2(dst, st, sd, avail, baseFlags);
              } else
#elif LF_BOLTZ_ARM64_NEON
              if (avail >= 16) {
                boltz_detail::packRunNeon(dst, st, sd, avail, baseFlags);
              } else
#endif
              if (!sd) {
                for (int k = 0; k < avail; ++k) dst[k] = (int)(uint8_t)st[k] | baseFlags;
              } else {
                for (int k = 0; k < avail; ++k) dst[k] = (int)(uint8_t)st[k] | ((int)sd[k] << 8) | baseFlags;
              }
            }
            if (avail < len) std::fill_n(dst + avail, len - avail, gapWord);
          } else {
            for (int t = run.tStart; t < run.tEnd; ++t) {
              const int64_t col = (int64_t)b.residueIndex[(size_t)t] - 1;
              if (col >= 0 && col < (int64_t)tokSz)
                pkRow[t] = (int)(uint8_t)srcTok[(size_t)col] | (srcDel ? ((int)srcDel[(size_t)col] << 8) : 0) | baseFlags;
              else
                pkRow[t] = gapWord;
            }
          }
        }
        continue;
      }
      int8_t* mRow = b.msa.data() + rOff;
      uint8_t* mkRow = plan.allActive ? nullptr : (b.msaMask.data() + rOff);
      uint8_t* dRow = if2 ? (b.deletionMatrix.data() + rOff) : nullptr;
      int* prRow = if2 ? nullptr : (b.msaPaired.data() + rOff);
      for (const auto& run : plan.runs) {
        if (!run.active) continue;
        const int c = run.chain;
        const int len = run.tEnd - run.tStart;
        if (mkRow) std::memset(mkRow + run.tStart, 1, (size_t)len);
        if (prRow) {
          const int fv = (int)fRow[c];
          if (fv) std::fill_n(prRow + run.tStart, len, fv);
        }
        const int s = pRow[c];
        if (s < 0 || !msa[(size_t)c]) continue;
        const FlatBoltzMsa& fm = *msa[(size_t)c];
        const size_t ro = fm.rowOff[(size_t)s];
        const int tokSz = (int)(fm.rowOff[(size_t)s + 1] - ro);
        const int8_t* srcTok = fm.tokens.data() + ro;
        const uint8_t* srcDel = (if2 && fm.hasDeletions) ? (fm.deletions.data() + ro) : nullptr;
        if (run.contigCols) {
          const int col0 = run.colStart;
          const int avail = col0 < tokSz ? std::min(len, tokSz - col0) : 0;
          if (avail > 0) {
            std::memcpy(mRow + run.tStart, srcTok + col0, (size_t)avail);
            if (dRow && srcDel) std::memcpy(dRow + run.tStart, srcDel + col0, (size_t)avail);
          }
        } else {
          for (int t = run.tStart; t < run.tEnd; ++t) {
            const int64_t col = (int64_t)b.residueIndex[(size_t)t] - 1;
            if (col >= 0 && col < (int64_t)tokSz) {
              mRow[t] = srcTok[(size_t)col];
              if (dRow && srcDel) dRow[t] = srcDel[(size_t)col];
            }
          }
        }
      }
    }
  };
  if (R > 1) {
    if (usePar) detail::parallelFor((size_t)(R - 1), 64, scatterRange);
    else scatterRange(0, (size_t)(R - 1), 0);
  }

  // Frequency-weighted unique-sequence L1-tiled profile (colCnt[64][32] = 8 KB, stays L1D-resident).
  std::vector<int> chainRows((size_t)C, R);
  if (if2) for (int c = 0; c < C; ++c) chainRows[(size_t)c] = std::min(plan.depth[(size_t)c], R);
  std::vector<std::vector<uint32_t>> seqFreq((size_t)C);
  std::vector<uint32_t> gapFreq((size_t)C, 0);
  for (int c = 0; c < C; ++c) {
    const int lim = chainRows[(size_t)c];
    if (!msa[(size_t)c]) { gapFreq[(size_t)c] = (uint32_t)(lim > 0 ? lim - 1 : 0); continue; }
    seqFreq[(size_t)c].assign((size_t)plan.depth[(size_t)c], 0);
    for (int r = 1; r < lim; ++r) {
      const int s = plan.pairing[(size_t)r * (size_t)C + (size_t)c];
      if (s < 0) ++gapFreq[(size_t)c];
      else ++seqFreq[(size_t)c][(size_t)s];
    }
  }
  struct ProfTile { size_t runIdx; int t0, cw; };
  std::vector<ProfTile> tiles;
  tiles.reserve((size_t)(T / 64) + plan.runs.size() + 1);
  for (size_t ri = 0; ri < plan.runs.size(); ++ri) {
    const auto& run = plan.runs[ri];
    if (!run.active) {
      for (int t = run.tStart; t < run.tEnd; ++t) {
        if (if2 && plan.chainOf[(size_t)t] < 0) continue;
        float* pr = b.profile.data() + (size_t)t * RESTYPES;
        std::fill_n(pr, RESTYPES, 0.f);
        pr[MSA_GAP] = 1.f;
        b.deletionMean[(size_t)t] = 0.f;
      }
    } else {
      for (int t0 = run.tStart; t0 < run.tEnd; t0 += 64)
        tiles.push_back({ri, t0, std::min(64, run.tEnd - t0)});
    }
  }
  auto accumTiles = [&](size_t tLo, size_t tHi, size_t) {
    for (size_t ti = tLo; ti < tHi; ++ti) {
      const ProfTile& pt = tiles[ti];
      const auto& run = plan.runs[pt.runIdx];
      const int c = run.chain;
      const int t0 = pt.t0, cw = pt.cw;
      const int rows = chainRows[(size_t)c];
      static_assert(RESTYPES == 31, "colCnt[64][32] uses slot 31 as out-of-range sink");
      uint32_t colCnt[64][32] = {};
      uint32_t colDel[64] = {};
      const uint32_t gAdd = gapFreq[(size_t)c];
      for (int k = 0; k < cw; ++k) {
        const unsigned qv = (unsigned)(int)plan.query[(size_t)(t0 + k)];
        if (qv < (unsigned)RESTYPES) colCnt[k][qv] = 1;
        colCnt[k][MSA_GAP] += gAdd;
      }
      if (msa[(size_t)c]) {
        const FlatBoltzMsa& fm = *msa[(size_t)c];
        const auto& freq = seqFreq[(size_t)c];
        const int nSeq = plan.depth[(size_t)c];
        const bool withDel = if2 && fm.hasDeletions;
        for (int s = 0; s < nSeq; ++s) {
          const uint32_t w = freq[(size_t)s];
          if (!w) continue;
          const size_t ro = fm.rowOff[(size_t)s];
          const int tokSz = (int)(fm.rowOff[(size_t)s + 1] - ro);
          const int8_t* srcTok = fm.tokens.data() + ro;
          const uint8_t* srcDel = withDel ? (fm.deletions.data() + ro) : nullptr;
          if (run.contigCols) {
            const int col0 = run.colStart + (t0 - run.tStart);
            const int avail = col0 < tokSz ? std::min(cw, tokSz - col0) : 0;
            if (avail > 0) {
              const int8_t* st = srcTok + col0;
              int k = 0;
              uint32_t (*cc)[32] = colCnt;
              for (; k + 4 <= avail; k += 4, cc += 4) {
                const uint8_t b0 = (uint8_t)st[k], b1 = (uint8_t)st[k + 1],
                              b2 = (uint8_t)st[k + 2], b3 = (uint8_t)st[k + 3];
                if (((b0 | b1 | b2 | b3) & 0xE0u) == 0u) {
                  cc[0][b0] += w; cc[1][b1] += w; cc[2][b2] += w; cc[3][b3] += w;
                } else {
                  if (b0 < (unsigned)RESTYPES) cc[0][b0] += w;
                  if (b1 < (unsigned)RESTYPES) cc[1][b1] += w;
                  if (b2 < (unsigned)RESTYPES) cc[2][b2] += w;
                  if (b3 < (unsigned)RESTYPES) cc[3][b3] += w;
                }
              }
              for (; k < avail; ++k, ++cc) {
                const uint8_t b0 = (uint8_t)st[k];
                if (b0 < (unsigned)RESTYPES) cc[0][b0] += w;
              }
              if (srcDel) {
                const uint8_t* sd = srcDel + col0;
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
                if (useAvx2 && avail >= 32) {
                  boltz_detail::accumDelAvx2(colDel, sd, avail, w);
                } else
#elif LF_BOLTZ_ARM64_NEON
                if (avail >= 16) {
                  boltz_detail::accumDelNeon(colDel, sd, avail, w);
                } else
#endif
                {
                  for (int j = 0; j < avail; ++j) colDel[j] += w * (uint32_t)sd[j];
                }
              }
            }
            for (int k = avail; k < cw; ++k) colCnt[k][MSA_GAP] += w;
          } else {
            for (int k = 0; k < cw; ++k) {
              const int64_t col = (int64_t)b.residueIndex[(size_t)(t0 + k)] - 1;
              if (col >= 0 && col < (int64_t)tokSz) {
                const uint8_t v = (uint8_t)srcTok[(size_t)col];
                if (v < (unsigned)RESTYPES) colCnt[k][v] += w;
                if (srcDel) colDel[k] += w * (uint32_t)srcDel[(size_t)col];
              } else {
                colCnt[k][MSA_GAP] += w;
              }
            }
          }
        }
      }
      for (int k = 0; k < cw; ++k) {
        const int t = t0 + k;
        for (int j = 0; j < RESTYPES; ++j) b.profile[(size_t)t * RESTYPES + j] = (float)((double)colCnt[k][j] / rows);
        b.deletionMean[(size_t)t] = if2 ? (float)((double)colDel[k] / rows) : 0.f;
      }
    }
  };
  if (usePar && tiles.size() >= 2) detail::parallelFor(tiles.size(), 1, accumTiles);
  else accumTiles(0, tiles.size(), 0);
  return true;
}

}  // namespace lf
