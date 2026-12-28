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
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "featurise.h"
#include "chai_pool.h"   // (chaiFasta: the a3m records; chaiTokenise in chai_msa.h is the same alphabet)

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

// Fast 64-bit hash for deduplicating gap-stripped upper-cased rows.
inline uint64_t hashBytes(const char* p, size_t n) {
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (n * 0xbf58476d1ce4e5b9ULL);
  while (n >= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h ^= w;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    p += 8;
    n -= 8;
  }
  uint64_t tail = 0;
  for (size_t i = 0; i < n; ++i) tail |= (uint64_t)(unsigned char)p[i] << (i * 8);
  h ^= tail;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 32;
  return h;
}

inline bool lineHasWs(const char* p, size_t n, const std::array<uint8_t, 256>& ws) {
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

// Arena-backed open-addressing set of deduplicated sequences (zero per-row heap allocations).
struct FlatSeqSet {
  struct Entry { size_t off, len; uint64_t hash; };
  std::vector<char> arena;
  std::vector<Entry> entries;
  std::vector<int32_t> slots;

  explicit FlatSeqSet(size_t reserveCount, size_t approxBytes) {
    const size_t cap = reserveCount ? reserveCount : 16;
    entries.reserve(cap);
    size_t nSlots = 32;
    while (nSlots < cap * 2) nSlots <<= 1;
    slots.assign(nSlots, -1);
    arena.reserve(approxBytes);
  }

  void rehash() {
    const size_t nSlots = slots.size() * 2;
    slots.assign(nSlots, -1);
    const size_t mask = nSlots - 1;
    for (size_t i = 0; i < entries.size(); ++i) {
      size_t idx = (size_t)entries[i].hash & mask;
      while (slots[idx] != -1) idx = (idx + 1) & mask;
      slots[idx] = (int32_t)i;
    }
  }

  bool insertIfAbsent(const char* p, size_t n, uint64_t h) {
    if ((entries.size() + 1) * 2 > slots.size()) rehash();
    const size_t mask = slots.size() - 1;
    size_t idx = (size_t)h & mask;
    while (slots[idx] != -1) {
      const Entry& e = entries[(size_t)slots[idx]];
      if (e.hash == h && e.len == n && (n == 0 || std::memcmp(arena.data() + e.off, p, n) == 0)) {
        return false;
      }
      idx = (idx + 1) & mask;
    }
    const size_t off = arena.size();
    if (n) arena.insert(arena.end(), p, p + n);
    slots[idx] = (int32_t)entries.size();
    entries.push_back({off, n, h});
    return true;
  }
};

// Scans a record to build gap-stripped upper-cased `flat`, counting match columns and checking
// for lowercase insertions and (optionally) embedded whitespace.
struct FlatScanResult {
  size_t flen;
  size_t cols;
  bool hasLower;
  bool foundWs;
};

inline FlatScanResult scanFlatOnly(std::string_view line, bool checkWs,
                                   std::vector<char>& flat,
                                   const std::array<uint8_t, 256>& up,
                                   const std::array<int8_t, 256>& pLut,
                                   const std::array<uint8_t, 256>& ws) {
  const size_t n = line.size();
  if (flat.size() < n + 1) flat.resize(n + 1);
  char* fDst = flat.data();
  const unsigned char* src = (const unsigned char*)line.data();
  size_t flen = 0;
  size_t cols = 0;
  uint8_t hasLower = 0;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char ch = src[i];
    fDst[flen] = (char)up[ch];
    flen += (size_t)(ch != '-');
    const int8_t code = pLut[ch];
    if (code >= 0) {
      ++cols;
    } else if ((unsigned)(ch - 'a') < 26u) {
      hasLower = 1;
    } else if (checkWs && ws[ch]) {
      return {0, 0, false, true};
    }
  }
  return {flen, cols, hasLower != 0, false};
}

inline void tokeniseDirect(std::string_view line, size_t matchCols, bool hasLower,
                           std::vector<int>& tokens, std::vector<int>& deletions,
                           const std::array<int8_t, 256>& pLut) {
  if (matchCols == 0) return;
  tokens.resize(matchCols);
  deletions.resize(matchCols);
  int* tok = tokens.data();
  int* del = deletions.data();
  const unsigned char* src = (const unsigned char*)line.data();
  const size_t n = line.size();
  size_t col = 0;
  if (!hasLower) {
    size_t i = 0;
    while (i + 8 <= n) {
      const int8_t c0 = pLut[src[i + 0]], c1 = pLut[src[i + 1]];
      const int8_t c2 = pLut[src[i + 2]], c3 = pLut[src[i + 3]];
      const int8_t c4 = pLut[src[i + 4]], c5 = pLut[src[i + 5]];
      const int8_t c6 = pLut[src[i + 6]], c7 = pLut[src[i + 7]];
      if ((c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7) < 0) break;
      tok[col + 0] = c0; tok[col + 1] = c1; tok[col + 2] = c2; tok[col + 3] = c3;
      tok[col + 4] = c4; tok[col + 5] = c5; tok[col + 6] = c6; tok[col + 7] = c7;
      col += 8;
      i += 8;
    }
    for (; i < n; ++i) {
      const int8_t code = pLut[src[i]];
      if (code >= 0) tok[col++] = code;
    }
    return;
  }
  int lower = 0;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char ch = src[i];
    const int8_t code = pLut[ch];
    if (code >= 0) {
      tok[col] = code;
      del[col] = lower < 255 ? lower : 255;
      ++col;
      lower = 0;
    } else if ((unsigned)(ch - 'a') < 26u) {
      ++lower;
    }
  }
}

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
      ++lower;
    } else if (checkWs && ws[ch]) {
      return {0, 0, true};
    }
  }
  return {flen, cols, false};
}

#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
__attribute__((target("avx2")))
inline FusedScanResult scanAndTokeniseRowAvx2(
    const unsigned char* s, size_t len, bool checkWs,
    char* fDst, int8_t* tDst, uint8_t* dDst,
    const std::array<uint8_t, 256>& up, const std::array<int8_t, 256>& pLut,
    const std::array<uint8_t, 256>& ws) noexcept {
  const __m256i vShiftA = _mm256_set1_epi8((char)('A' - 128)), vLimHi = _mm256_set1_epi8(-102);
  const __m256i vA = _mm256_set1_epi8('A'), v15 = _mm256_set1_epi8(15);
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
    if (lower == 0) {
      while (k + 32 <= len) {
        const __m256i v = _mm256_loadu_si256((const __m256i*)(s + k));
        const __m256i isUpper = _mm256_cmpgt_epi8(vLimHi, _mm256_sub_epi8(v, vShiftA));
        const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
        const uint32_t validMask = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(isUpper, isDash));
        if (validMask != 0xFFFFFFFFu) { scalarStop = k + (size_t)detail::ctz32(~validMask) + 1; break; }
        const __m256i vIdx = _mm256_sub_epi8(v, vA);
        __m256i tok = _mm256_blendv_epi8(_mm256_shuffle_epi8(vLutLo, vIdx),
                                         _mm256_shuffle_epi8(vLutHi, vIdx), _mm256_cmpgt_epi8(vIdx, v15));
        _mm256_storeu_si256((__m256i*)(tDst + cols), _mm256_blendv_epi8(tok, vGap, isDash));
        if (dDst) _mm256_storeu_si256((__m256i*)(dDst + cols), vZero);
        cols += 32;
        const uint32_t keepMask = (uint32_t)_mm256_movemask_epi8(isUpper);
        if (keepMask == 0xFFFFFFFFu) {
          _mm256_storeu_si256((__m256i*)(fDst + flen), v);
          flen += 32;
        } else if (keepMask != 0u) {
          const __m128i lo128 = _mm256_castsi256_si128(v), hi128 = _mm256_extracti128_si256(v, 1);
          const unsigned m0 = keepMask & 0xFFu, m1 = (keepMask >> 8) & 0xFFu,
                         m2 = (keepMask >> 16) & 0xFFu, m3 = keepMask >> 24;
          _mm_storel_epi64((__m128i*)(fDst + flen), _mm_shuffle_epi8(lo128, _mm_loadl_epi64((const __m128i*)&detail::COMPACT8_LUT[m0])));
          flen += detail::POPCNT8_LUT[m0];
          _mm_storel_epi64((__m128i*)(fDst + flen), _mm_shuffle_epi8(_mm_srli_si128(lo128, 8), _mm_loadl_epi64((const __m128i*)&detail::COMPACT8_LUT[m1])));
          flen += detail::POPCNT8_LUT[m1];
          _mm_storel_epi64((__m128i*)(fDst + flen), _mm_shuffle_epi8(hi128, _mm_loadl_epi64((const __m128i*)&detail::COMPACT8_LUT[m2])));
          flen += detail::POPCNT8_LUT[m2];
          _mm_storel_epi64((__m128i*)(fDst + flen), _mm_shuffle_epi8(_mm_srli_si128(hi128, 8), _mm_loadl_epi64((const __m128i*)&detail::COMPACT8_LUT[m3])));
          flen += detail::POPCNT8_LUT[m3];
        }
        k += 32;
      }
    }
    while (k < len && (k < scalarStop || lower > 0)) {
      const unsigned char ch = s[k++];
      fDst[flen] = (char)up[ch];
      flen += (size_t)(ch != '-');
      const int8_t code = pLut[ch];
      if (code >= 0) {
        tDst[cols] = code;
        if (dDst) dDst[cols] = (uint8_t)(lower < 255 ? lower : 255);
        ++cols; lower = 0;
      } else if ((unsigned)(ch - 'a') < 26u) {
        ++lower;
      } else if (checkWs && ws[ch]) {
        return {0, 0, true};
      }
    }
  }
  return {flen, cols, false};
}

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
#endif

}  // namespace boltz_detail

// Flat zero-per-row-alloc twin of boltzChainMsa: fused 1-pass batched parallel scan + hash + tokenisation.
inline FlatBoltzMsa boltzChainMsaFlat(const std::string& paired, const std::string& unpaired,
                                      size_t maxSeqs = 8192, bool needDeletions = true, bool allowParallel = true) {
  const auto& ws = boltz_detail::wsLut();
  const auto& up = boltz_detail::upperLut();
  const auto& pLut = boltz_detail::protLut();
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = detail::msaHasAvx2();
#endif

  const size_t target = maxSeqs == 0 ? 1 : maxSeqs;
  const size_t reserveCap = std::min<size_t>(target, 16384);
  const size_t approxBytes = std::min<size_t>(paired.size() + unpaired.size(), reserveCap * 256);
  boltz_detail::FlatSeqSet visited(reserveCap, approxBytes);

  FlatBoltzMsa out;
  out.hasDeletions = needDeletions;
  out.keys.reserve(reserveCap);
  out.rowOff.reserve(reserveCap + 1);
  out.rowOff.push_back(0);
  out.tokens.reserve(approxBytes);
  if (needDeletions) out.deletions.reserve(approxBytes);

  struct RawItem { int key; uint8_t src; uint8_t maybeWs; size_t off; size_t len; };
  struct PreRes { uint64_t hash; size_t flen; size_t cols; uint8_t foundWs; };
  constexpr size_t kBatch = 1024;
  std::vector<RawItem> batch;
  batch.reserve(kBatch);
  std::vector<char> wsBuf;
  std::vector<PreRes> pres;
  std::vector<size_t> fOffsets, tOffsets;
  std::vector<char> flatPool, tmpClean, tmpFlat;
  std::vector<int8_t> tokPool, tmpTok;
  std::vector<uint8_t> delPool, tmpDel;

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
      fOffsets[i + 1] = fOffsets[i] + l + 8;  // +8B slack for AVX2 8-byte lane compaction stores
      tOffsets[i + 1] = tOffsets[i] + l;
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
        if (useAvx2 && it.len >= 32)
          r = boltz_detail::scanAndTokeniseRowAvx2(s, it.len, it.maybeWs != 0, fDst, tDst, dDst, up, pLut, ws);
        else
#endif
          r = boltz_detail::scanAndTokeniseRowScalar(s, it.len, it.maybeWs != 0, fDst, tDst, dDst, up, pLut, ws);
        pres[i] = {r.foundWs ? 0ULL : boltz_detail::hashBytes(fDst, r.flen), r.flen, r.cols, (uint8_t)(r.foundWs ? 1 : 0)};
      }
    };
    if (allowParallel && bn >= 256 && tOffsets[bn] >= (size_t)64 * 1024)
      detail::parallelFor(bn, 128, scanChunk);
    else
      scanChunk(0, bn, 0);

    bool full = false;
    for (size_t i = 0; i < bn; ++i) {
      const RawItem& it = batch[i];
      PreRes pr = pres[i];
      const char* fPtr = flatPool.data() + fOffsets[i];
      const int8_t* tPtr = tokPool.data() + tOffsets[i];
      const uint8_t* dPtr = needDeletions ? (delPool.data() + tOffsets[i]) : nullptr;
      if (pr.foundWs) {
        tmpClean.clear();
        tmpClean.reserve(it.len);
        const char* base = it.src == 2 ? wsBuf.data() : srcStr.data();
        for (size_t k = 0; k < it.len; ++k) {
          const char ch = base[it.off + k];
          if (!ws[(unsigned char)ch]) tmpClean.push_back(ch);
        }
        if (!isPairedBlock && tmpClean.empty()) continue;
        if (tmpFlat.size() < tmpClean.size() + 8) tmpFlat.resize(tmpClean.size() + 8);
        if (tmpTok.size() < tmpClean.size()) tmpTok.resize(tmpClean.size());
        if (needDeletions && tmpDel.size() < tmpClean.size()) tmpDel.resize(tmpClean.size());
        const auto r = boltz_detail::scanAndTokeniseRowScalar(
            (const unsigned char*)tmpClean.data(), tmpClean.size(), false,
            tmpFlat.data(), tmpTok.data(), needDeletions ? tmpDel.data() : nullptr, up, pLut, ws);
        pr.flen = r.flen;
        pr.cols = r.cols;
        pr.hash = boltz_detail::hashBytes(tmpFlat.data(), pr.flen);
        fPtr = tmpFlat.data();
        tPtr = tmpTok.data();
        dPtr = needDeletions ? tmpDel.data() : nullptr;
      }
      if (isPairedBlock) {
        if (pr.flen == 0) continue;
        ++havePaired;
      }
      if (!visited.insertIfAbsent(fPtr, pr.flen, pr.hash)) continue;
      out.keys.push_back(it.key);
      if (pr.cols) {
        out.tokens.insert(out.tokens.end(), tPtr, tPtr + pr.cols);
        if (needDeletions) out.deletions.insert(out.deletions.end(), dPtr, dPtr + pr.cols);
      }
      out.rowOff.push_back(out.tokens.size());
      if (out.keys.size() >= maxSeqs) { full = true; break; }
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
    while (pIdx < 8192 && pCur.next(line, maybeHasWs)) {
      const int key = (int)pIdx++;
      if (line.empty()) continue;
      uint8_t srcTag = 0;
      size_t off = 0, len = line.size();
      if (!maybeHasWs) {
        srcTag = 2;
        off = wsBuf.size();
        wsBuf.insert(wsBuf.end(), line.data(), line.data() + len);
      } else {
        off = (size_t)(line.data() - paired.data());
      }
      batch.push_back({key, srcTag, (uint8_t)(maybeHasWs ? 1 : 0), off, len});
      if (batch.size() >= kBatch) {
        full = processBatch(paired, true, havePaired);
        if (full) break;
      }
    }
    if (!full && !batch.empty()) processBatch(paired, true, havePaired);
    const bool hasPairedRows = pIdx > 1 || (pIdx == 1 && pCur.next(line, maybeHasWs));
    if (!hasPairedRows) for (auto& k : out.keys) k = -1;
  }

  if (out.keys.size() < target && !unpaired.empty()) {
    const size_t maxUn = 16384 - havePaired;
    boltz_detail::RecordCursor uCur(unpaired, ws);
    std::string_view line;
    bool maybeHasWs = false;
    size_t uIdx = 0;
    bool full = false;
    while (uIdx < maxUn && uCur.next(line, maybeHasWs)) {
      const size_t idx = uIdx++;
      if (havePaired && idx == 0) continue;
      if (line.empty()) continue;
      uint8_t srcTag = 1;
      size_t off = 0, len = line.size();
      if (!maybeHasWs) {
        srcTag = 2;
        off = wsBuf.size();
        wsBuf.insert(wsBuf.end(), line.data(), line.data() + len);
      } else {
        off = (size_t)(line.data() - unpaired.data());
      }
      batch.push_back({-1, srcTag, (uint8_t)(maybeHasWs ? 1 : 0), off, len});
      if (batch.size() >= kBatch) {
        full = processBatch(unpaired, false, havePaired);
        if (full) break;
      }
    }
    if (!full && !batch.empty()) processBatch(unpaired, false, havePaired);
  }

  return out;
}

// one chain's sequences as parse_csv leaves them, from its paired and unpaired a3m (compute_msa's CSV, then parse_csv)
// (maxSeqs: parse_csv's --max_msa_seqs - Boltz-2's 8,192, IntelliFold-2's run_intellifold.py 16,384)
inline std::vector<BoltzSeq> boltzChainMsa(const std::string& paired, const std::string& unpaired, size_t maxSeqs = 8192) {
  const auto& ws = boltz_detail::wsLut();
  const auto& up = boltz_detail::upperLut();
  const auto& pLut = boltz_detail::protLut();

  const size_t target = maxSeqs == 0 ? 1 : maxSeqs;
  const size_t reserveCap = std::min<size_t>(target, 16384);
  boltz_detail::FlatSeqSet visited(reserveCap, std::min<size_t>(paired.size() + unpaired.size(), reserveCap * 256));

  // Source tag: 0 = paired, 1 = unpaired, 2 = wsArena (for multi-line or whitespace-stripped records).
  struct AcceptedRow {
    int key;
    uint8_t src;
    uint8_t hasLower;
    size_t off;
    size_t len;
    size_t matchCols;
  };
  std::vector<AcceptedRow> accepted;     // (key, sequence)
  accepted.reserve(reserveCap);
  std::vector<char> flat;
  flat.reserve(1024);
  std::vector<char> wsArena;

  auto scanLine = [&](std::string_view& line, bool maybeHasWs, uint8_t& srcTag,
                      size_t& outOff, size_t& outLen) -> boltz_detail::FlatScanResult {
    auto res = boltz_detail::scanFlatOnly(line, maybeHasWs, flat, up, pLut, ws);
    if (res.foundWs) {
      outOff = wsArena.size();
      for (char c : line) {
        if (!ws[(unsigned char)c]) wsArena.push_back(c);
      }
      outLen = wsArena.size() - outOff;
      srcTag = 2;
      line = std::string_view(wsArena.data() + outOff, outLen);
      res = boltz_detail::scanFlatOnly(line, false, flat, up, pLut, ws);
    }
    return res;
  };

  auto acceptRow = [&](int key, uint8_t srcTag, size_t off, size_t len,
                       const boltz_detail::FlatScanResult& res) -> bool {
    const uint64_t h = boltz_detail::hashBytes(flat.data(), res.flen);
    if (!visited.insertIfAbsent(flat.data(), res.flen, h)) return false;
    accepted.push_back({key, srcTag, (uint8_t)(res.hasLower ? 1 : 0), off, len, res.cols});
    return accepted.size() >= maxSeqs;
  };

  auto captureOwned = [&](std::string_view line, bool fromScratch, uint8_t baseSrc,
                          uint8_t& srcTag, size_t& outOff, size_t& outLen) {
    if (fromScratch) {
      srcTag = 2;
      outOff = wsArena.size();
      outLen = line.size();
      wsArena.insert(wsArena.end(), line.data(), line.data() + outLen);
    } else {
      srcTag = baseSrc;
      const char* base = baseSrc == 0 ? paired.data() : unpaired.data();
      outOff = (size_t)(line.data() - base);
      outLen = line.size();
    }
  };

  size_t havePaired = 0;
  size_t totalCols = 0;
  if (!paired.empty()) {
    boltz_detail::RecordCursor pCur(paired, ws);
    std::string_view line;
    bool maybeHasWs = false;
    size_t pIdx = 0;
    while (pIdx < 8192 && pCur.next(line, maybeHasWs)) {
      const int key = (int)pIdx++;
      if (line.empty()) continue;
      uint8_t srcTag = 0;
      size_t off = 0, len = 0;
      const bool fromScratch = !maybeHasWs;
      if (fromScratch) captureOwned(line, true, 0, srcTag, off, len);
      else captureOwned(line, false, 0, srcTag, off, len);
      const auto res = scanLine(line, maybeHasWs, srcTag, off, len);
      if (res.flen == 0) continue;   // all '-' or pure whitespace
      ++havePaired;
      const bool full = acceptRow(key, srcTag, off, len, res);
      if (full) {
        totalCols += res.cols;
        break;
      }
      totalCols += res.cols;
    }
    const bool hasPairedRows = pIdx > 1 || (pIdx == 1 && pCur.next(line, maybeHasWs));
    if (!hasPairedRows) for (auto& ar : accepted) ar.key = -1;
  }

  if (accepted.size() < target && !unpaired.empty()) {
    const size_t maxUn = 16384 - havePaired;
    boltz_detail::RecordCursor uCur(unpaired, ws);
    std::string_view line;
    bool maybeHasWs = false;
    size_t uIdx = 0;
    while (uIdx < maxUn && uCur.next(line, maybeHasWs)) {
      const size_t idx = uIdx++;
      if (havePaired && idx == 0) continue;
      if (line.empty()) continue;
      uint8_t srcTag = 1;
      size_t off = 0, len = 0;
      const bool fromScratch = !maybeHasWs;
      if (fromScratch) captureOwned(line, true, 1, srcTag, off, len);
      else captureOwned(line, false, 1, srcTag, off, len);
      const auto res = scanLine(line, maybeHasWs, srcTag, off, len);
      if (line.empty()) continue;
      const bool full = acceptRow(-1, srcTag, off, len, res);
      totalCols += res.cols;
      if (full) break;
    }
  }

  std::vector<BoltzSeq> out(accepted.size());
  auto tokWorker = [&](size_t rBegin, size_t rEnd, size_t) {
    for (size_t r = rBegin; r < rEnd; ++r) {
      const AcceptedRow& ar = accepted[r];
      const char* base = ar.src == 0 ? paired.data() : (ar.src == 1 ? unpaired.data() : wsArena.data());
      std::string_view sv(base + ar.off, ar.len);
      BoltzSeq& dst = out[r];
      dst.key = ar.key;
      boltz_detail::tokeniseDirect(sv, ar.matchCols, ar.hasLower != 0, dst.tokens, dst.deletions, pLut);
    }
  };
  const size_t nOut = accepted.size();
  if (nOut >= 1024 && totalCols >= 65536) detail::parallelFor(nOut, 512, tokWorker);
  else tokWorker(0, nOut, 0);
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
  for (auto& m : msas) if (m.size() > 1) any = true;
  if (!any) return false;
  const int T = b.tokens;
  // the chains, in token order (Boltz's unique asym ids), each with its sequences (a chain without: its query alone)
  std::vector<int> chainIds;
  chainIds.reserve(16);
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0) chainIds.push_back(b.asymId[t]);
  std::sort(chainIds.begin(), chainIds.end());
  chainIds.erase(std::unique(chainIds.begin(), chainIds.end()), chainIds.end());
  const int C = (int)chainIds.size();
  std::vector<int> depth(C, 1);
  std::vector<const std::vector<BoltzSeq>*> msa(C, nullptr);
  size_t totalPairedEntries = 0;
  size_t extraUnpairedCap = 0;
  for (int c = 0; c < C; ++c) {
    const int64_t idx = (int64_t)chainIds[c] - 1;
    if (idx >= 0 && idx < (int64_t)msas.size() && !msas[(size_t)idx].empty()) {
      msa[c] = &msas[(size_t)idx];
      depth[c] = (int)msas[(size_t)idx].size();
      extraUnpairedCap += (size_t)(depth[c] - 1);
    }
  }
  // taxonomy_map: key -> (chain, seq), in the order first met; kept where two or more sequences carry it
  constexpr int DENSE_KEY_LIMIT = 65536;
  bool denseKeys = true;
  int maxDenseKey = -1;
  for (int c = 0; c < C; ++c) {
    if (!msa[c]) continue;
    const auto& vec = *msa[c];
    for (int s = 0; s < depth[c]; ++s) {
      const int key = vec[s].key;
      if (key == -1) continue;
      ++totalPairedEntries;
      if (key < 0 || key >= DENSE_KEY_LIMIT) denseKeys = false;
      else if (key > maxDenseKey) maxDenseKey = key;
    }
  }
  if (denseKeys && maxDenseKey >= 0 && (int64_t)maxDenseKey > (int64_t)totalPairedEntries * 8 + 4096) {
    denseKeys = false;
  }

  std::vector<int> groupCounts;
  std::vector<int> groupChains;
  std::vector<int> groupLastChain;
  std::vector<int> groupKeys;
  std::vector<int> groupOff;
  std::vector<std::pair<int, int>> groupItems(totalPairedEntries);
  int numGroups = 0;

  if (totalPairedEntries > 0) {
    if (denseKeys) {
      std::vector<int> keyToGroup((size_t)maxDenseKey + 1, -1);
      groupCounts.reserve((size_t)std::min<size_t>(totalPairedEntries, (size_t)maxDenseKey + 1));
      groupChains.reserve(groupCounts.capacity());
      groupLastChain.reserve(groupCounts.capacity());
      groupKeys.reserve(groupCounts.capacity());
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& vec = *msa[c];
        for (int s = 0; s < depth[c]; ++s) {
          const int key = vec[s].key;
          if (key == -1) continue;
          int g = keyToGroup[key];
          if (g < 0) {
            g = numGroups++;
            keyToGroup[key] = g;
            groupCounts.push_back(1);
            groupChains.push_back(1);
            groupLastChain.push_back(c);
            groupKeys.push_back(key);
          } else {
            ++groupCounts[g];
            // vec entries are grouped by ascending chain c, so distinct chain count is linear without allocations.
            if (groupLastChain[g] != c) { ++groupChains[g]; groupLastChain[g] = c; }
          }
        }
      }
      groupOff.resize((size_t)numGroups + 1, 0);
      for (int g = 0; g < numGroups; ++g) groupOff[g + 1] = groupOff[g] + groupCounts[g];
      std::vector<int> cursor(groupOff.begin(), groupOff.begin() + numGroups);
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& vec = *msa[c];
        for (int s = 0; s < depth[c]; ++s) {
          const int key = vec[s].key;
          if (key == -1) continue;
          const int g = keyToGroup[key];
          groupItems[(size_t)cursor[g]++] = {c, s};
        }
      }
    } else {
      std::unordered_map<int, int> keyToGroup;
      keyToGroup.reserve(totalPairedEntries);
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& vec = *msa[c];
        for (int s = 0; s < depth[c]; ++s) {
          const int key = vec[s].key;
          if (key == -1) continue;
          auto [it, inserted] = keyToGroup.emplace(key, numGroups);
          if (inserted) {
            ++numGroups;
            groupCounts.push_back(1);
            groupChains.push_back(1);
            groupLastChain.push_back(c);
            groupKeys.push_back(key);
          } else {
            const int g = it->second;
            ++groupCounts[g];
            if (groupLastChain[g] != c) { ++groupChains[g]; groupLastChain[g] = c; }
          }
        }
      }
      groupOff.resize((size_t)numGroups + 1, 0);
      for (int g = 0; g < numGroups; ++g) groupOff[g + 1] = groupOff[g] + groupCounts[g];
      std::vector<int> cursor(groupOff.begin(), groupOff.begin() + numGroups);
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& vec = *msa[c];
        for (int s = 0; s < depth[c]; ++s) {
          const int key = vec[s].key;
          if (key == -1) continue;
          const int g = keyToGroup.find(key)->second;
          groupItems[(size_t)cursor[g]++] = {c, s};
        }
      }
    }
  }

  std::vector<std::pair<int, int>> keptWithChains;
  keptWithChains.reserve((size_t)numGroups);
  bool anyPositiveKept = false;
  for (int g = 0; g < numGroups; ++g) {
    if (groupCounts[g] <= 1) continue;
    if (groupKeys[g] > 0) anyPositiveKept = true;
    keptWithChains.push_back({g, groupChains[g]});
  }
  if (!anyPositiveKept) keptWithChains.clear();
  std::stable_sort(keptWithChains.begin(), keptWithChains.end(),
                   [](const auto& a, const auto& b2) { return a.second > b2.second; });

  std::vector<int> availNext(C, 1);
  const size_t MAX_PAIRS = 8192, MAX_TOTAL = 16384;
  const size_t estRows = std::min<size_t>(MAX_TOTAL, 1 + extraUnpairedCap + totalPairedEntries);
  std::vector<int> pairing(C, 0);
  std::vector<uint8_t> flag(C, 1);
  pairing.reserve(estRows * (size_t)C);
  flag.reserve(estRows * (size_t)C);
  size_t numRows = 1;
  std::vector<std::vector<int>> occ(C);
  std::vector<int> occOrder;
  occOrder.reserve(C);
  for (const auto& [g, _nChains] : keptWithChains) {
    for (int c : occOrder) occ[c].clear();
    occOrder.clear();
    const int beg = groupOff[g], end = groupOff[g + 1];
    for (int idx = beg; idx < end; ++idx) {
      const auto& [c, s] = groupItems[(size_t)idx];
      if (occ[c].empty()) occOrder.push_back(c);
      occ[c].push_back(s);
    }
    size_t most = 0;
    for (int c : occOrder) most = std::max(most, occ[c].size());
    for (size_t i = 0; i < most; ++i) {
      const size_t base = numRows * (size_t)C;
      pairing.resize(base + (size_t)C, -2);
      flag.resize(base + (size_t)C, 0);
      for (int c : occOrder) {
        const auto& v = occ[c];
        pairing[base + c] = v[i % v.size()];
        flag[base + c] = 1;
      }
      for (int c = 0; c < C; ++c) {
        if (pairing[base + c] == -2) {
          if (availNext[c] < depth[c]) pairing[base + c] = availNext[c]++;
          else pairing[base + c] = -1;
        }
      }
      ++numRows;
      if (numRows >= MAX_PAIRS) break;
    }
    if (numRows >= MAX_PAIRS) break;
  }
  size_t left = 0;
  for (int c = 0; c < C; ++c) {
    if (availNext[c] < depth[c]) left = std::max(left, (size_t)(depth[c] - availNext[c]));
  }
  const size_t unpairedRows = std::min(MAX_TOTAL - std::min(MAX_TOTAL, numRows), left);   // (once, as Boltz's range)
  for (size_t r = 0; r < unpairedRows; ++r) {
    const size_t base = numRows * (size_t)C;
    pairing.resize(base + (size_t)C, -1);
    flag.resize(base + (size_t)C, 0);
    for (int c = 0; c < C; ++c) {
      if (availNext[c] < depth[c]) pairing[base + c] = availNext[c]++;
    }
    ++numRows;
    if (numRows >= MAX_TOTAL) break;
  }
  if (numRows > MAX_TOTAL) {
    numRows = MAX_TOTAL;
    pairing.resize(MAX_TOTAL * (size_t)C);
    flag.resize(MAX_TOTAL * (size_t)C);
  }
  // the cells: each token's chain and residue column; the query row the batch's own (a ligand's UNK); a chain without
  // an alignment its query and then gaps
  const int R = (int)numRows;
  std::vector<int> chainOf(T, -1);
  if (C > 0) {
    const int minId = chainIds.front(), maxId = chainIds.back();
    const bool denseIds = (minId >= 0 && (int64_t)maxId - (int64_t)minId < 4096);
    if (denseIds) {
      std::vector<int> idMap((size_t)(maxId - minId + 1), -1);
      for (int c = 0; c < C; ++c) idMap[(size_t)(chainIds[c] - minId)] = c;
      for (int t = 0; t < T; ++t) {
        const int aid = b.asymId[t];
        if (aid >= minId && aid <= maxId) chainOf[t] = idMap[(size_t)(aid - minId)];
      }
    } else {
      for (int t = 0; t < T; ++t) {
        auto it = std::lower_bound(chainIds.begin(), chainIds.end(), b.asymId[t]);
        if (it != chainIds.end() && *it == b.asymId[t]) chainOf[t] = (int)(it - chainIds.begin());
      }
    }
  }
  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  if (!if2) {
    const int ligN = (int)b.isLigand.size();
    for (int t = 0; t < T; ++t) if (t < ligN && b.isLigand[t] && b.seqMask[t] > 0) query[t] = 20;
  }

  // Group tokens into contiguous runs to eliminate per-cell chain/mask/residueIndex lookups.
  struct TokenRun {
    int tStart, tEnd, chain, colStart;
    bool active;
    bool contigCols;
  };
  std::vector<TokenRun> runs;
  runs.reserve((size_t)C + 4);
  bool allActive = (T > 0);
  for (int t = 0; t < T; ) {
    const int c = chainOf[t];
    const bool act = (c >= 0 && b.seqMask[t] > 0);
    if (!act) allActive = false;
    if (!act) {
      int e = t + 1;
      while (e < T && !(chainOf[e] >= 0 && b.seqMask[e] > 0)) ++e;
      runs.push_back({t, e, -1, 0, false, false});
      t = e;
    } else {
      const int64_t col0 = (int64_t)b.residueIndex[t] - 1;
      int e = t + 1;
      bool contig = (col0 >= 0 && col0 <= std::numeric_limits<int>::max());
      while (e < T && chainOf[e] == c && b.seqMask[e] > 0) {
        if (contig && (int64_t)b.residueIndex[e] - 1 != col0 + (int64_t)(e - t)) contig = false;
        ++e;
      }
      runs.push_back({t, e, c, contig ? (int)col0 : 0, true, contig});
      t = e;
    }
  }

  const size_t totalCells = (size_t)R * (size_t)T;
  const bool usePar = totalCells >= 1000000 && R >= 64;

  b.sequences = R;
  b.msaPairedBits = !if2;
  b.pairedRows = 0;
  if (if2) b.msaPaired.clear();
  if (totalCells >= 512 * 1024) {
    // Initialize disjoint output buffers in parallel to overlap OS page faults on deep MSAs.
    const uint8_t maskVal = allActive ? (uint8_t)1 : (uint8_t)0;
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
    b.msaMask.assign(totalCells, allActive ? (uint8_t)1 : (uint8_t)0);
    b.deletionMatrix.assign(totalCells, 0);
    if (!if2) b.msaPaired.assign(totalCells, 0);
  }

  if (if2) {
    std::vector<int> chainRows(C, 0);
    for (int c = 0; c < C; ++c) chainRows[c] = std::min(depth[c], R);
    // Transposed [RESTYPES][T] counts keep per-residue-class updates contiguous and cache-friendly.
    std::vector<int> counts((size_t)RESTYPES * (size_t)T, 0);
    std::vector<uint64_t> delSums((size_t)T, 0);
    const size_t tStride = (size_t)T;

    // Row 0 (query row)
    if (R > 0) {
      int8_t* mRow = b.msa.data();
      uint8_t* mkRow = allActive ? nullptr : b.msaMask.data();
      for (int t = 0; t < T; ++t) {
        const int c = chainOf[t];
        if (c < 0) continue;
        const bool act = b.seqMask[t] > 0;
        if (act) {
          if (mkRow) mkRow[t] = 1;
          mRow[t] = query[t];
        }
        if (0 < chainRows[c]) {
          const int v = mRow[t];
          if (v >= 0 && v < RESTYPES) counts[(size_t)v * tStride + (size_t)t] += 1;
        }
      }
    }

    // Track per-chain gap rows within [1, chainRows[c]) for inactive/out-of-bounds cells.
    auto workerIf2 = [&](int rBegin, int rEnd, int* cntData, uint64_t* dsData, int* runCounted) {
      int* gapRow = cntData + (size_t)MSA_GAP * tStride;
      for (int r = rBegin; r < rEnd; ++r) {
        const int* pRow = pairing.data() + (size_t)r * C;
        const size_t rOff = (size_t)r * tStride;
        int8_t* mRow = b.msa.data() + rOff;
        uint8_t* mkRow = allActive ? nullptr : (b.msaMask.data() + rOff);
        uint8_t* dRow = b.deletionMatrix.data() + rOff;
        for (size_t ri = 0; ri < runs.size(); ++ri) {
          const TokenRun& run = runs[ri];
          if (!run.active) continue;
          const int c = run.chain;
          const int len = run.tEnd - run.tStart;
          if (mkRow) std::memset(mkRow + run.tStart, 1, (size_t)len);
          const int s = pRow[c];
          const bool countRow = (r < chainRows[c]);
          if (s < 0 || !msa[c]) {
            if (countRow) ++runCounted[ri];
            continue;
          }
          const BoltzSeq& seq = (*msa[c])[s];
          const int tokSz = (int)seq.tokens.size();
          const int delSz = (int)seq.deletions.size();
          const int* srcTok = seq.tokens.data();
          const int* srcDel = seq.deletions.data();
          if (run.contigCols) {
            const int col0 = run.colStart;
            const int avail = col0 < tokSz ? std::min(len, tokSz - col0) : 0;
            const int delAvail = col0 < delSz ? std::min(avail, delSz - col0) : 0;
            int8_t* mDst = mRow + run.tStart;
            uint8_t* dDst = dRow + run.tStart;
            if (!countRow) {
              for (int i = 0; i < avail; ++i) {
                mDst[i] = (int8_t)srcTok[col0 + i];
                if (i < delAvail) dDst[i] = (uint8_t)std::min(srcDel[col0 + i], 255);
              }
            } else {
              int* cntBase = cntData + (size_t)run.tStart;
              uint64_t* dsBase = dsData + (size_t)run.tStart;
              for (int i = 0; i < avail; ++i) {
                const int8_t mv = (int8_t)srcTok[col0 + i];
                mDst[i] = mv;
                if ((unsigned)(int)mv < (unsigned)RESTYPES) cntBase[(size_t)(int)mv * tStride + (size_t)i] += 1;
                if (i < delAvail) {
                  const uint8_t dv = (uint8_t)std::min(srcDel[col0 + i], 255);
                  dDst[i] = dv;
                  dsBase[i] += dv;
                }
              }
              for (int i = avail; i < len; ++i) gapRow[run.tStart + i] += 1;
            }
          } else {
            for (int t = run.tStart; t < run.tEnd; ++t) {
              const int64_t col = (int64_t)b.residueIndex[t] - 1;
              if (col >= 0 && col < (int64_t)tokSz) {
                const int8_t mv = (int8_t)srcTok[(size_t)col];
                mRow[t] = mv;
                uint8_t dv = 0;
                if (col < (int64_t)delSz) {
                  dv = (uint8_t)std::min(srcDel[(size_t)col], 255);
                  dRow[t] = dv;
                }
                if (countRow) {
                  if ((unsigned)(int)mv < (unsigned)RESTYPES) cntData[(size_t)(int)mv * tStride + (size_t)t] += 1;
                  dsData[t] += dv;
                }
              } else if (countRow) {
                gapRow[t] += 1;
              }
            }
          }
        }
      }
    };

    std::vector<int> runCounted(runs.size(), 0);
    if (!usePar) {
      workerIf2(1, R, counts.data(), delSums.data(), runCounted.data());
    } else {
      std::mutex mergeMu;
      const size_t span = (size_t)(R - 1);
      detail::parallelFor(span, 32, [&](size_t lo, size_t hi, size_t) {
        std::vector<int> lc(counts.size(), 0);
        std::vector<uint64_t> ld(delSums.size(), 0);
        std::vector<int> lr(runs.size(), 0);
        workerIf2(1 + (int)lo, 1 + (int)hi, lc.data(), ld.data(), lr.data());
        std::lock_guard<std::mutex> lk(mergeMu);
        for (size_t i = 0; i < counts.size(); ++i) counts[i] += lc[i];
        for (size_t i = 0; i < delSums.size(); ++i) delSums[i] += ld[i];
        for (size_t i = 0; i < runCounted.size(); ++i) runCounted[i] += lr[i];
      });
    }

    int* cntData = counts.data();
    int* gapRow = cntData + (size_t)MSA_GAP * tStride;
    // Add gap counts from skipped gap rows on active runs and from inactive tokens with chainOf[t] >= 0.
    for (size_t ri = 0; ri < runs.size(); ++ri) {
      const TokenRun& run = runs[ri];
      if (run.active) {
        const int g = runCounted[ri];
        if (g > 0) {
          for (int t = run.tStart; t < run.tEnd; ++t) gapRow[t] += g;
        }
      } else {
        for (int t = run.tStart; t < run.tEnd; ++t) {
          const int c = chainOf[t];
          if (c >= 0 && chainRows[c] > 1) gapRow[t] += (chainRows[c] - 1);
        }
      }
    }

    for (int t = 0; t < T; ++t) {
      const int c = chainOf[t];
      if (c < 0) continue;
      const int rows = chainRows[c];
      for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = (float)((double)cntData[(size_t)k * tStride + (size_t)t] / rows);
      b.deletionMean[t] = (float)((double)delSums[t] / rows);
    }
    return true;
  }

  // the profile over every row (a one-hot mean, the gap its own class); the deletion mean zero
  std::vector<int> counts((size_t)RESTYPES * (size_t)T, 0);
  const size_t tStride = (size_t)T;

  // Row 0 (query row)
  if (R > 0) {
    int* cntData = counts.data();
    int* gapRow = cntData + (size_t)MSA_GAP * tStride;
    int8_t* mRow = b.msa.data();
    uint8_t* mkRow = allActive ? nullptr : b.msaMask.data();
    int* prRow = b.msaPaired.data();
    const uint8_t* fRow = flag.data();
    for (int t = 0; t < T; ++t) {
      const int c = chainOf[t];
      if (c >= 0 && b.seqMask[t] > 0) {
        if (mkRow) mkRow[t] = 1;
        prRow[t] = (int)fRow[c];
        const int8_t qv = query[t];
        mRow[t] = qv;
        if ((unsigned)(int)qv < (unsigned)RESTYPES) cntData[(size_t)(int)qv * tStride + (size_t)t] += 1;
      } else {
        gapRow[t] += 1;
      }
    }
  }

  // Accumulate per-run gap row counts instead of incrementing counts on every gap cell.
  auto workerBoltz = [&](int rBegin, int rEnd, int* cntData, int* runGapRows) {
    int* gapRow = cntData + (size_t)MSA_GAP * tStride;
    for (int r = rBegin; r < rEnd; ++r) {
      const int* pRow = pairing.data() + (size_t)r * C;
      const uint8_t* fRow = flag.data() + (size_t)r * C;
      const size_t rOff = (size_t)r * tStride;
      int8_t* mRow = b.msa.data() + rOff;
      uint8_t* mkRow = allActive ? nullptr : (b.msaMask.data() + rOff);
      int* prRow = b.msaPaired.data() + rOff;
      for (size_t ri = 0; ri < runs.size(); ++ri) {
        const TokenRun& run = runs[ri];
        if (!run.active) continue;
        const int c = run.chain;
        const int len = run.tEnd - run.tStart;
        if (mkRow) std::memset(mkRow + run.tStart, 1, (size_t)len);
        const int fv = (int)fRow[c];
        if (fv) std::fill_n(prRow + run.tStart, len, fv);
        const int s = pRow[c];
        if (s < 0 || !msa[c]) {
          ++runGapRows[ri];
          continue;
        }
        const BoltzSeq& seq = (*msa[c])[s];
        const int tokSz = (int)seq.tokens.size();
        const int* srcTok = seq.tokens.data();
        if (run.contigCols) {
          const int col0 = run.colStart;
          const int avail = col0 < tokSz ? std::min(len, tokSz - col0) : 0;
          int8_t* mDst = mRow + run.tStart;
          int* cntBase = cntData + (size_t)run.tStart;
          for (int i = 0; i < avail; ++i) {
            const int8_t mv = (int8_t)srcTok[col0 + i];
            mDst[i] = mv;
            if ((unsigned)(int)mv < (unsigned)RESTYPES) cntBase[(size_t)(int)mv * tStride + (size_t)i] += 1;
          }
          for (int i = avail; i < len; ++i) gapRow[run.tStart + i] += 1;
        } else {
          for (int t = run.tStart; t < run.tEnd; ++t) {
            const int64_t col = (int64_t)b.residueIndex[t] - 1;
            if (col >= 0 && col < (int64_t)tokSz) {
              const int8_t mv = (int8_t)srcTok[(size_t)col];
              mRow[t] = mv;
              if ((unsigned)(int)mv < (unsigned)RESTYPES) cntData[(size_t)(int)mv * tStride + (size_t)t] += 1;
            } else {
              gapRow[t] += 1;
            }
          }
        }
      }
    }
  };

  std::vector<int> runGapRows(runs.size(), 0);
  if (!usePar) {
    workerBoltz(1, R, counts.data(), runGapRows.data());
  } else {
    std::mutex mergeMu;
    const size_t span = (size_t)(R - 1);
    detail::parallelFor(span, 32, [&](size_t lo, size_t hi, size_t) {
      std::vector<int> lc(counts.size(), 0);
      std::vector<int> lr(runs.size(), 0);
      workerBoltz(1 + (int)lo, 1 + (int)hi, lc.data(), lr.data());
      std::lock_guard<std::mutex> lk(mergeMu);
      for (size_t i = 0; i < counts.size(); ++i) counts[i] += lc[i];
      for (size_t i = 0; i < runGapRows.size(); ++i) runGapRows[i] += lr[i];
    });
  }

  int* cntData = counts.data();
  int* gapRow = cntData + (size_t)MSA_GAP * tStride;
  for (size_t ri = 0; ri < runs.size(); ++ri) {
    const TokenRun& run = runs[ri];
    const int g = run.active ? runGapRows[ri] : (R - 1);
    if (g > 0) {
      for (int t = run.tStart; t < run.tEnd; ++t) gapRow[t] += g;
    }
  }

  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = (float)((double)cntData[(size_t)k * tStride + (size_t)t] / R);
    b.deletionMean[t] = 0.f;
  }
  return true;
}

// Flat zero-per-row-alloc twin of applyBoltzMsa: optional direct msaPacked scatter + unique-sequence profile.
inline bool applyBoltzMsaFlat(Batch& b, const std::vector<FlatBoltzMsa>& msas, bool if2 = false,
                              const std::function<int*(size_t)>& allocPacked = {}) {
  bool any = false;
  for (const auto& m : msas) if (m.size() > 1) any = true;
  if (!any) return false;
  const int T = b.tokens;
  std::vector<int> chainIds;
  chainIds.reserve(16);
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0) chainIds.push_back(b.asymId[t]);
  std::sort(chainIds.begin(), chainIds.end());
  chainIds.erase(std::unique(chainIds.begin(), chainIds.end()), chainIds.end());
  const int C = (int)chainIds.size();
  std::vector<int> depth(C, 1);
  std::vector<const FlatBoltzMsa*> msa(C, nullptr);
  size_t totalPairedEntries = 0;
  size_t extraUnpairedCap = 0;
  for (int c = 0; c < C; ++c) {
    const int64_t idx = (int64_t)chainIds[c] - 1;
    if (idx >= 0 && idx < (int64_t)msas.size() && !msas[(size_t)idx].empty()) {
      msa[c] = &msas[(size_t)idx];
      depth[c] = (int)msas[(size_t)idx].size();
      extraUnpairedCap += (size_t)(depth[c] - 1);
    }
  }
  constexpr int DENSE_KEY_LIMIT = 65536;
  bool denseKeys = true;
  int maxDenseKey = -1;
  for (int c = 0; c < C; ++c) {
    if (!msa[c]) continue;
    const auto& keys = msa[c]->keys;
    for (int s = 0; s < depth[c]; ++s) {
      const int key = keys[(size_t)s];
      if (key == -1) continue;
      ++totalPairedEntries;
      if (key < 0 || key >= DENSE_KEY_LIMIT) denseKeys = false;
      else if (key > maxDenseKey) maxDenseKey = key;
    }
  }
  if (denseKeys && maxDenseKey >= 0 && (int64_t)maxDenseKey > (int64_t)totalPairedEntries * 8 + 4096) denseKeys = false;

  std::vector<int> groupCounts, groupChains, groupLastChain, groupKeys, groupOff;
  std::vector<std::pair<int, int>> groupItems(totalPairedEntries);
  int numGroups = 0;
  if (totalPairedEntries > 0) {
    if (denseKeys) {
      std::vector<int> keyToGroup((size_t)maxDenseKey + 1, -1);
      const size_t estG = std::min<size_t>(totalPairedEntries, (size_t)maxDenseKey + 1);
      groupCounts.reserve(estG); groupChains.reserve(estG); groupLastChain.reserve(estG); groupKeys.reserve(estG);
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& keys = msa[c]->keys;
        for (int s = 0; s < depth[c]; ++s) {
          const int key = keys[(size_t)s];
          if (key == -1) continue;
          int g = keyToGroup[(size_t)key];
          if (g < 0) {
            g = numGroups++;
            keyToGroup[(size_t)key] = g;
            groupCounts.push_back(1); groupChains.push_back(1); groupLastChain.push_back(c); groupKeys.push_back(key);
          } else {
            ++groupCounts[g];
            if (groupLastChain[g] != c) { ++groupChains[g]; groupLastChain[g] = c; }
          }
        }
      }
      groupOff.resize((size_t)numGroups + 1, 0);
      for (int g = 0; g < numGroups; ++g) groupOff[g + 1] = groupOff[g] + groupCounts[g];
      std::vector<int> cursor(groupOff.begin(), groupOff.begin() + numGroups);
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& keys = msa[c]->keys;
        for (int s = 0; s < depth[c]; ++s) {
          const int key = keys[(size_t)s];
          if (key == -1) continue;
          const int g = keyToGroup[(size_t)key];
          groupItems[(size_t)cursor[g]++] = {c, s};
        }
      }
    } else {
      std::unordered_map<int, int> keyToGroup;
      keyToGroup.reserve(totalPairedEntries);
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& keys = msa[c]->keys;
        for (int s = 0; s < depth[c]; ++s) {
          const int key = keys[(size_t)s];
          if (key == -1) continue;
          auto [it, inserted] = keyToGroup.emplace(key, numGroups);
          if (inserted) {
            ++numGroups;
            groupCounts.push_back(1); groupChains.push_back(1); groupLastChain.push_back(c); groupKeys.push_back(key);
          } else {
            const int g = it->second;
            ++groupCounts[g];
            if (groupLastChain[g] != c) { ++groupChains[g]; groupLastChain[g] = c; }
          }
        }
      }
      groupOff.resize((size_t)numGroups + 1, 0);
      for (int g = 0; g < numGroups; ++g) groupOff[g + 1] = groupOff[g] + groupCounts[g];
      std::vector<int> cursor(groupOff.begin(), groupOff.begin() + numGroups);
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& keys = msa[c]->keys;
        for (int s = 0; s < depth[c]; ++s) {
          const int key = keys[(size_t)s];
          if (key == -1) continue;
          const int g = keyToGroup.find(key)->second;
          groupItems[(size_t)cursor[g]++] = {c, s};
        }
      }
    }
  }

  std::vector<std::pair<int, int>> keptWithChains;
  keptWithChains.reserve((size_t)numGroups);
  bool anyPositiveKept = false;
  for (int g = 0; g < numGroups; ++g) {
    if (groupCounts[g] <= 1) continue;
    if (groupKeys[g] > 0) anyPositiveKept = true;
    keptWithChains.push_back({g, groupChains[g]});
  }
  if (!anyPositiveKept) keptWithChains.clear();
  std::stable_sort(keptWithChains.begin(), keptWithChains.end(),
                   [](const auto& a, const auto& b2) { return a.second > b2.second; });

  std::vector<int> availNext(C, 1);
  const size_t MAX_PAIRS = 8192, MAX_TOTAL = 16384;
  const size_t estRows = std::min<size_t>(MAX_TOTAL, 1 + extraUnpairedCap + totalPairedEntries);
  std::vector<int> pairing(C, 0);
  std::vector<uint8_t> flag(C, 1);
  pairing.reserve(estRows * (size_t)C);
  flag.reserve(estRows * (size_t)C);
  size_t numRows = 1;
  std::vector<std::vector<int>> occ(C);
  std::vector<int> occOrder;
  occOrder.reserve((size_t)C);
  for (const auto& [g, _nChains] : keptWithChains) {
    for (int c : occOrder) occ[c].clear();
    occOrder.clear();
    const int beg = groupOff[g], end = groupOff[g + 1];
    for (int idx = beg; idx < end; ++idx) {
      const auto& [c, s] = groupItems[(size_t)idx];
      if (occ[c].empty()) occOrder.push_back(c);
      occ[c].push_back(s);
    }
    size_t most = 0;
    for (int c : occOrder) most = std::max(most, occ[c].size());
    for (size_t i = 0; i < most; ++i) {
      const size_t base = numRows * (size_t)C;
      pairing.resize(base + (size_t)C, -2);
      flag.resize(base + (size_t)C, 0);
      for (int c : occOrder) {
        const auto& v = occ[c];
        pairing[base + (size_t)c] = v[i % v.size()];
        flag[base + (size_t)c] = 1;
      }
      for (int c = 0; c < C; ++c) {
        if (pairing[base + (size_t)c] == -2) {
          if (availNext[c] < depth[c]) pairing[base + (size_t)c] = availNext[c]++;
          else pairing[base + (size_t)c] = -1;
        }
      }
      ++numRows;
      if (numRows >= MAX_PAIRS) break;
    }
    if (numRows >= MAX_PAIRS) break;
  }
  size_t left = 0;
  for (int c = 0; c < C; ++c) if (availNext[c] < depth[c]) left = std::max(left, (size_t)(depth[c] - availNext[c]));
  const size_t unpairedRows = std::min(MAX_TOTAL - std::min(MAX_TOTAL, numRows), left);
  for (size_t r = 0; r < unpairedRows; ++r) {
    const size_t base = numRows * (size_t)C;
    pairing.resize(base + (size_t)C, -1);
    flag.resize(base + (size_t)C, 0);
    for (int c = 0; c < C; ++c) if (availNext[c] < depth[c]) pairing[base + (size_t)c] = availNext[c]++;
    ++numRows;
    if (numRows >= MAX_TOTAL) break;
  }
  if (numRows > MAX_TOTAL) {
    numRows = MAX_TOTAL;
    pairing.resize(MAX_TOTAL * (size_t)C);
    flag.resize(MAX_TOTAL * (size_t)C);
  }
  const int R = (int)numRows;
  std::vector<int> chainOf(T, -1);
  if (C > 0) {
    const int minId = chainIds.front(), maxId = chainIds.back();
    if (minId >= 0 && (int64_t)maxId - (int64_t)minId < 4096) {
      std::vector<int> idMap((size_t)(maxId - minId + 1), -1);
      for (int c = 0; c < C; ++c) idMap[(size_t)(chainIds[c] - minId)] = c;
      for (int t = 0; t < T; ++t) {
        const int aid = b.asymId[t];
        if (aid >= minId && aid <= maxId) chainOf[t] = idMap[(size_t)(aid - minId)];
      }
    } else {
      for (int t = 0; t < T; ++t) {
        auto it = std::lower_bound(chainIds.begin(), chainIds.end(), b.asymId[t]);
        if (it != chainIds.end() && *it == b.asymId[t]) chainOf[t] = (int)(it - chainIds.begin());
      }
    }
  }
  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  if (!if2) {
    const int ligN = (int)b.isLigand.size();
    for (int t = 0; t < T; ++t) if (t < ligN && b.isLigand[t] && b.seqMask[t] > 0) query[t] = 20;
  }

  struct TokenRun { int tStart, tEnd, chain, colStart; bool active; bool contigCols; };
  std::vector<TokenRun> runs;
  runs.reserve((size_t)C + 4);
  bool allActive = (T > 0);
  for (int t = 0; t < T; ) {
    const int c = chainOf[t];
    const bool act = (c >= 0 && b.seqMask[t] > 0);
    if (!act) allActive = false;
    if (!act) {
      int e = t + 1;
      while (e < T && !(chainOf[e] >= 0 && b.seqMask[e] > 0)) ++e;
      runs.push_back({t, e, -1, 0, false, false});
      t = e;
    } else {
      const int64_t col0 = (int64_t)b.residueIndex[t] - 1;
      int e = t + 1;
      bool contig = (col0 >= 0 && col0 <= std::numeric_limits<int>::max());
      while (e < T && chainOf[e] == c && b.seqMask[e] > 0) {
        if (contig && (int64_t)b.residueIndex[e] - 1 != col0 + (int64_t)(e - t)) contig = false;
        ++e;
      }
      runs.push_back({t, e, c, contig ? (int)col0 : 0, true, contig});
      t = e;
    }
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
    b.msaMask.assign((size_t)T, allActive ? (uint8_t)1 : (uint8_t)0);
    b.deletionMatrix.clear();
    b.msaPaired.clear();
  } else {
    if (if2) b.msaPaired.clear();
    if (totalCells >= 512 * 1024) {
      const uint8_t maskVal = allActive ? (uint8_t)1 : (uint8_t)0;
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
      b.msaMask.assign(totalCells, allActive ? (uint8_t)1 : (uint8_t)0);
      b.deletionMatrix.assign(totalCells, 0);
      if (!if2) b.msaPaired.assign(totalCells, 0);
    }
  }

  const size_t tStride = (size_t)T;
#if LF_MSA_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = detail::msaHasAvx2();
#endif
  if (R > 0) {
    int8_t* mRow = b.msa.data();
    uint8_t* mkRow = allActive ? nullptr : b.msaMask.data();
    int* prRow = (packedDst || if2) ? nullptr : b.msaPaired.data();
    const uint8_t* fRow = flag.data();
    for (int t = 0; t < T; ++t) {
      const int c = chainOf[t];
      if (c >= 0 && b.seqMask[t] > 0) {
        if (mkRow) mkRow[t] = 1;
        if (prRow) prRow[t] = (int)fRow[c];
        mRow[t] = query[t];
        if (packedDst) packedDst[t] = (int)(uint8_t)query[t] | (1 << 16) | ((!if2 && fRow[c]) ? (1 << 17) : 0);
      } else if (packedDst) {
        packedDst[t] = MSA_GAP;
      }
    }
  }
  auto scatterRange = [&](size_t lo, size_t hi, size_t) {
    for (size_t ur = lo; ur < hi; ++ur) {
      const int r = 1 + (int)ur;
      const int* pRow = pairing.data() + (size_t)r * (size_t)C;
      const uint8_t* fRow = flag.data() + (size_t)r * (size_t)C;
      const size_t rOff = (size_t)r * tStride;
      if (packedDst) {
        int* pkRow = packedDst + rOff;
        for (const auto& run : runs) {
          const int len = run.tEnd - run.tStart;
          if (!run.active) { std::fill_n(pkRow + run.tStart, len, (int)MSA_GAP); continue; }
          const int c = run.chain;
          const int baseFlags = (1 << 16) | ((!if2 && fRow[c]) ? (1 << 17) : 0);
          const int gapWord = (int)MSA_GAP | baseFlags;
          const int s = pRow[c];
          if (s < 0 || !msa[c]) { std::fill_n(pkRow + run.tStart, len, gapWord); continue; }
          const FlatBoltzMsa& fm = *msa[c];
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
              if (useAvx2 && avail >= 8) {
                boltz_detail::packRunAvx2(dst, st, sd, avail, baseFlags);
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
              const int64_t col = (int64_t)b.residueIndex[t] - 1;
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
      uint8_t* mkRow = allActive ? nullptr : (b.msaMask.data() + rOff);
      uint8_t* dRow = if2 ? (b.deletionMatrix.data() + rOff) : nullptr;
      int* prRow = if2 ? nullptr : (b.msaPaired.data() + rOff);
      for (const auto& run : runs) {
        if (!run.active) continue;
        const int c = run.chain;
        const int len = run.tEnd - run.tStart;
        if (mkRow) std::memset(mkRow + run.tStart, 1, (size_t)len);
        if (prRow) {
          const int fv = (int)fRow[c];
          if (fv) std::fill_n(prRow + run.tStart, len, fv);
        }
        const int s = pRow[c];
        if (s < 0 || !msa[c]) continue;
        const FlatBoltzMsa& fm = *msa[c];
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
            const int64_t col = (int64_t)b.residueIndex[t] - 1;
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

  // Frequency-weighted unique-sequence profile directly over compact per-chain FlatBoltzMsa:
  // skips ligand/gap rows in O(1) and avoids reading b.msa/packedDst back from RAM.
  std::vector<int> chainRows(C, R);
  if (if2) for (int c = 0; c < C; ++c) chainRows[c] = std::min(depth[c], R);
  std::vector<std::vector<uint32_t>> seqFreq(C);
  std::vector<uint32_t> gapFreq(C, 0);
  for (int c = 0; c < C; ++c) {
    const int lim = chainRows[c];
    if (!msa[c]) { gapFreq[c] = (uint32_t)(lim > 0 ? lim - 1 : 0); continue; }
    seqFreq[c].assign((size_t)depth[c], 0);
    for (int r = 1; r < lim; ++r) {
      const int s = pairing[(size_t)r * (size_t)C + (size_t)c];
      if (s < 0) ++gapFreq[c];
      else ++seqFreq[c][(size_t)s];
    }
  }
  struct ProfTile { size_t runIdx; int t0, cw; };
  std::vector<ProfTile> tiles;
  tiles.reserve((size_t)(T / 64) + runs.size() + 1);
  for (size_t ri = 0; ri < runs.size(); ++ri) {
    const TokenRun& run = runs[ri];
    if (!run.active) {
      for (int t = run.tStart; t < run.tEnd; ++t) {
        if (if2 && chainOf[t] < 0) continue;
        float* pr = b.profile.data() + (size_t)t * RESTYPES;
        std::fill_n(pr, RESTYPES, 0.f);
        pr[MSA_GAP] = 1.f;
        b.deletionMean[t] = 0.f;
      }
    } else {
      for (int t0 = run.tStart; t0 < run.tEnd; t0 += 64)
        tiles.push_back({ri, t0, std::min(64, run.tEnd - t0)});
    }
  }
  auto accumTiles = [&](size_t tLo, size_t tHi, size_t) {
    for (size_t ti = tLo; ti < tHi; ++ti) {
      const ProfTile& pt = tiles[ti];
      const TokenRun& run = runs[pt.runIdx];
      const int c = run.chain;
      const int t0 = pt.t0, cw = pt.cw;
      const int rows = chainRows[c];
      static_assert(RESTYPES == 31, "colCnt[64][32] uses slot 31 as out-of-range sink");
      uint32_t colCnt[64][32] = {};
      uint32_t colDel[64] = {};
      const uint32_t gAdd = gapFreq[c];
      for (int k = 0; k < cw; ++k) {
        const unsigned qv = (unsigned)(int)query[t0 + k];
        if (qv < (unsigned)RESTYPES) colCnt[k][qv] = 1;
        colCnt[k][MSA_GAP] += gAdd;
      }
      if (msa[c]) {
        const FlatBoltzMsa& fm = *msa[c];
        const auto& freq = seqFreq[c];
        const int nSeq = depth[c];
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
                const unsigned v = (unsigned)(int)st[k];
                if (v < (unsigned)RESTYPES) cc[0][v] += w;
              }
              if (srcDel) {
                const uint8_t* sd = srcDel + col0;
                for (int j = 0; j < avail; ++j) colDel[j] += w * (uint32_t)sd[j];
              }
            }
            for (int k = avail; k < cw; ++k) colCnt[k][MSA_GAP] += w;
          } else {
            for (int k = 0; k < cw; ++k) {
              const int64_t col = (int64_t)b.residueIndex[t0 + k] - 1;
              if (col >= 0 && col < (int64_t)tokSz) {
                const unsigned v = (unsigned)(int)srcTok[(size_t)col];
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
        b.deletionMean[t] = if2 ? (float)((double)colDel[k] / rows) : 0.f;
      }
    }
  };
  if (usePar && tiles.size() >= 2) detail::parallelFor(tiles.size(), 1, accumTiles);
  else accumTiles(0, tiles.size(), 0);
  return true;
}

}  // namespace lf
