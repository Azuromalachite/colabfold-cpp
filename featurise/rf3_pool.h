// RoseTTAFold3's MSA as atomworks 2.2.1 builds it (af3-any-model's model_features._rf3_msa, held there to atomworks'
// own batch), and its residue_is_paired a cell. The port read AlphaFold 3's pool with its own profile rule and left the
// is_paired column zero but for the query - so every species-paired row of a heteromer read 0.
//
//   one a3m per protein or RNA ENTITY (its paired rows, then its unpaired rows without the query): parse_a3m keeps the first
//     10,000, no deduplication. Paired row r is keyed 900000+r - ColabFold's MMseqs2 pairing, row r one organism in
//     every chain - and an unpaired row pairs nothing: a header's `TaxID=N` is not read (every model here takes
//     ColabFold's pairs as given, 2026-12-05)
//   several entities: join_multiple_msas_by_tax_id(dense=True), left to right - each join keeps the rows whose TaxIDs
//     both sides share, ordered by (is the query's TaxID, the TaxID as a string, identity to the query) all
//     descending (ties in reverse row order: a reversed lexsort), the k-th copy of a TaxID with the other side's k-th;
//     the rows paired in any join first, then each entity's never-paired rows - less those all gap in its own columns
//     - stacked side by side, padded (gap, `padded`) to the deepest entity
//   residue_is_paired: the whole query row once any chain has an alignment, and a paired row's own unpadded residues
//   the profile and the insertion mean (raw counts) over the unpadded cells only; every row's mask on (padding is not
//     masked, only left out of the two means); an atomised residue reads no alignment
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "featurise.h"
#include "chai_pool.h"
#include "jsmath.h"
#include "msa.h"

#if defined(__CUDACC__)
#undef LF_RF3_X86_AVX2
#define LF_RF3_X86_AVX2 0
#elif !defined(LF_RF3_X86_AVX2)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_RF3_X86_AVX2 1
#else
#define LF_RF3_X86_AVX2 0
#endif
#endif
#if LF_RF3_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace lf {

struct Rf3Msa {
  int rows = 0, width = 0;
  std::vector<int> msa, ins;          // rows x width
  std::vector<char> padded;           // rows x width
  std::vector<std::string> tax;       // rows
  std::vector<char> anyPaired;        // rows (a join's)
  std::vector<char> isPaired;         // rows x width (the dense result's)
};

namespace rf3_detail {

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

inline const std::array<int8_t, 256>& rnaLut() {
  static const std::array<int8_t, 256> t = [] {
    std::array<int8_t, 256> a;
    a.fill(-1);
    for (int i = 0; i < 256; ++i) {
      int code = nucleicMsaCode("rna", (char)i == 'T' ? 'U' : (char)i);
      if (code >= 0) a[i] = (int8_t)code;
    }
    return a;
  }();
  return t;
}

inline int measureWidth(const char* s, const char* e, const std::array<int8_t, 256>& pLut) {
  int w = 0;
  for (const char* p = s; p < e; ++p) {
    if (pLut[(unsigned char)*p] >= 0) ++w;
  }
  return w;
}

#if LF_RF3_X86_AVX2
inline bool rf3HasAvx2() noexcept {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
}

__attribute__((target("avx2")))
inline void parseProtRunAvx2(const char*& p, const char* e, int8_t* mRow, uint8_t* iRow,
                             int& col, int curW) noexcept {
  // Exact rf3_detail::protLut() mapping for 'A'..'Z' (ARNDCQEGHILKMFPSTWYV -> 0..19, others -> 20) and '-' -> MSA_GAP.
  const __m256i vLutLo = _mm256_setr_epi8(
      0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14,
      0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14);
  const __m256i vLutHi = _mm256_setr_epi8(
      5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20, 20,
      5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20, 20);
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vGap = _mm256_set1_epi8((char)MSA_GAP);
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m256i vZero = _mm256_setzero_si256();
  while (e - p >= 32 && curW - col >= 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    if (_mm256_movemask_epi8(_mm256_or_si256(isUp, isDash)) != -1) break;
    const __m256i idx = _mm256_sub_epi8(v, vA);
    const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
    const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
    const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
    const __m256i res = _mm256_blendv_epi8(_mm256_blendv_epi8(loRes, hiRes, isHi), vGap, isDash);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(mRow + col), res);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(iRow + col), vZero);
    col += 32;
    p += 32;
  }
}

__attribute__((target("avx2")))
inline void packRf3RunAvx2(int* dst, const int8_t* mSrc, const uint8_t* iSrc, size_t n, int flags) noexcept {
  const __m256i vFlags = _mm256_set1_epi32(flags);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m128i m16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mSrc + k));
    const __m128i d16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iSrc + k));
    const __m256i r0 = _mm256_or_si256(_mm256_or_si256(_mm256_cvtepu8_epi32(m16),
        _mm256_slli_epi32(_mm256_cvtepu8_epi32(d16), 8)), vFlags);
    const __m256i r1 = _mm256_or_si256(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(m16, 8)),
        _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(d16, 8)), 8)), vFlags);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), r0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k + 8), r1);
  }
  for (; k + 8 <= n; k += 8) {
    const __m256i vM = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mSrc + k)));
    const __m256i vD = _mm256_slli_epi32(
        _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(iSrc + k))), 8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_or_si256(_mm256_or_si256(vM, vD), vFlags));
  }
  for (; k < n; ++k) dst[k] = ((int)(uint8_t)mSrc[k]) | ((int)iSrc[k] << 8) | flags;
}

__attribute__((target("avx2")))
inline void fillInt32Rf3Avx2(int* dst, size_t n, int val) noexcept {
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
#endif

template <class MsaT, class InsT>
inline bool parseRowInto(const char* s, const char* e, const std::array<int8_t, 256>& pLut,
                         const std::array<int8_t, 256>& tLut, MsaT* mRow, InsT* iRow, int curW, int& outCol) {
  if (s == e) { outCol = 0; return true; }
  while (e > s && (e[-1] == '\n' || e[-1] == '\r')) --e;
  const bool sameLut = (&pLut == &tLut);
#if LF_RF3_X86_AVX2
  const bool useAvx2Prot = sameLut && std::is_same_v<MsaT, int8_t> && std::is_same_v<InsT, uint8_t> &&
                           (&pLut == &protLut()) && rf3HasAvx2();
#endif
  int col = 0, lower = 0;
  const char* p = s;
  while (p < e) {
    if (sameLut && lower == 0) {
#if LF_RF3_X86_AVX2
      if constexpr (std::is_same_v<MsaT, int8_t> && std::is_same_v<InsT, uint8_t>) {
        if (useAvx2Prot && e - p >= 32 && curW - col >= 32) {
          parseProtRunAvx2(p, e, mRow, iRow, col, curW);
          if (p >= e) break;
        }
      }
#endif
      // Fast 8-byte chunk path: valid aligned protein residues ('A'-'Z', '-') all have pLut[ch] >= 0.
      while (e - p >= 8 && curW - col >= 8) {
        const int8_t c0 = pLut[(unsigned char)p[0]];
        const int8_t c1 = pLut[(unsigned char)p[1]];
        const int8_t c2 = pLut[(unsigned char)p[2]];
        const int8_t c3 = pLut[(unsigned char)p[3]];
        const int8_t c4 = pLut[(unsigned char)p[4]];
        const int8_t c5 = pLut[(unsigned char)p[5]];
        const int8_t c6 = pLut[(unsigned char)p[6]];
        const int8_t c7 = pLut[(unsigned char)p[7]];
        if ((c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7) < 0) break;
        if constexpr (std::is_same_v<MsaT, int8_t> && std::is_same_v<InsT, uint8_t>) {
          mRow[col + 0] = c0; mRow[col + 1] = c1; mRow[col + 2] = c2; mRow[col + 3] = c3;
          mRow[col + 4] = c4; mRow[col + 5] = c5; mRow[col + 6] = c6; mRow[col + 7] = c7;
          uint64_t zero = 0;
          std::memcpy(iRow + col, &zero, 8);
        } else {
          mRow[col + 0] = (MsaT)c0; mRow[col + 1] = (MsaT)c1; mRow[col + 2] = (MsaT)c2; mRow[col + 3] = (MsaT)c3;
          mRow[col + 4] = (MsaT)c4; mRow[col + 5] = (MsaT)c5; mRow[col + 6] = (MsaT)c6; mRow[col + 7] = (MsaT)c7;
          iRow[col + 0] = 0; iRow[col + 1] = 0; iRow[col + 2] = 0; iRow[col + 3] = 0;
          iRow[col + 4] = 0; iRow[col + 5] = 0; iRow[col + 6] = 0; iRow[col + 7] = 0;
        }
        col += 8;
        p += 8;
      }
      if (p >= e) break;
    }
    const unsigned char ch = (unsigned char)*p++;
    const int8_t pcode = pLut[ch];
    if (pcode >= 0) {
      if (col >= curW) { outCol = col + 1; return false; }
      mRow[col] = (MsaT)(sameLut ? pcode : tLut[ch]);
      iRow[col] = (InsT)(lower < 255 ? lower : 255);
      ++col;
      lower = 0;
    } else if ((unsigned)(ch - 'a') < 26u) {
      ++lower;
      while (p < e && (unsigned)((unsigned char)*p - 'a') < 26u) { ++lower; ++p; }
    }
  }
  outCol = col;
  return true;
}

inline bool hasTwoRecords(std::string_view text) {
  const char* data = text.data();
  const size_t total = text.size();
  size_t pos = 0;
  int count = 0;
  while (pos < total) {
    if (data[pos] == '>') {
      if (++count >= 2) return true;
    }
    const void* nl = std::memchr(data + pos, '\n', total - pos);
    if (!nl) break;
    pos = (size_t)((const char*)nl - data) + 1;
  }
  return false;
}

struct RecSlice {
  size_t begin = 0, end = 0;
  int32_t pairedIdx = -1;  // >= 0 for paired record index r, -1 for unpaired or fallback
};

// Zero-copy line scanner matching chaiFasta's record boundaries (lines starting with '>')
// and whitespace stripping (detail::isWsChar) without allocating per-record strings.
inline void scanA3mRecords(std::string_view text, bool isPaired, size_t limit,
                           std::vector<RecSlice>& out, bool& hadPaired) {
  const char* data = text.data();
  const size_t total = text.size();
  size_t pos = 0;
  while (pos < total) {
    if (data[pos] == '>') break;
    const void* nl = std::memchr(data + pos, '\n', total - pos);
    if (!nl) return;
    pos = (size_t)((const char*)nl - data) + 1;
  }
  int64_t r = 0;
  while (pos < total && out.size() < limit) {
    const void* hnl = std::memchr(data + pos, '\n', total - pos);
    const size_t seqBegin = hnl ? (size_t)((const char*)hnl - data) + 1 : total;
    size_t scan = seqBegin;
    while (scan < total && data[scan] != '>') {
      const void* snl = std::memchr(data + scan, '\n', total - scan);
      if (!snl) { scan = total; break; }
      scan = (size_t)((const char*)snl - data) + 1;
    }
    const size_t seqEnd = scan;
    if (isPaired) {
      bool hasUpper = false;
      for (size_t i = seqBegin; i < seqEnd; ++i) {
        if ((unsigned)((unsigned char)data[i] - 'A') < 26u) { hasUpper = true; break; }
      }
      if (hasUpper) {
        hadPaired = true;
        out.push_back({seqBegin, seqEnd, (int32_t)r});
      }
    } else if (!(hadPaired && r == 0)) {
      bool nonEmpty = false;
      for (size_t i = seqBegin; i < seqEnd; ++i) {
        if (!detail::isWsChar((unsigned char)data[i])) { nonEmpty = true; break; }
      }
      if (nonEmpty) out.push_back({seqBegin, seqEnd, -1});
    }
    ++r;
    pos = seqEnd;
  }
}

struct CompactMsa {
  int rows = 0, width = 0;
  std::unique_ptr<int8_t[]> msa; // rows x width (uninitialized alloc; fully populated on parse)
  std::unique_ptr<uint8_t[]> ins;// rows x width (uninitialized alloc; fully populated on parse)
  std::vector<uint32_t> taxKey;  // 0 = "", 1 = "query", else 900000 + pairedIdx
  bool sixDigitFast = true;      // true iff every taxKey >= 2 is in [900000, 999999]
  bool msaInRange = true;        // true iff every entry in msa is in [0, RESTYPES)
};

inline CompactMsa parseCompactEntityFromKept(std::string_view paired, std::string_view unpaired,
                                             std::string_view sequence, bool rna,
                                             const std::vector<RecSlice>& kept) {
  const auto& pLut = protLut();
  const auto& tLut = rna ? rnaLut() : pLut;

  const bool useFallback = kept.empty();
  const int rows = useFallback ? 1 : (int)kept.size();

  auto slicePtrs = [&](int r) -> std::pair<const char*, const char*> {
    if (useFallback) return {sequence.data(), sequence.data() + sequence.size()};
    const RecSlice& rs = kept[(size_t)r];
    const char* base = rs.pairedIdx >= 0 ? paired.data() : unpaired.data();
    return {base + rs.begin, base + rs.end};
  };

  CompactMsa m;
  m.rows = rows;
  m.msaInRange = !rna;
  if (rna) {
    bool ok = true;
    for (int i = 'A'; i <= 'Z'; ++i) if (tLut[(unsigned)i] < 0 || tLut[(unsigned)i] >= RESTYPES) ok = false;
    if (tLut[(unsigned)'-'] < 0 || tLut[(unsigned)'-'] >= RESTYPES) ok = false;
    m.msaInRange = ok;
  }
  m.taxKey.assign((size_t)rows, 0);
  m.taxKey[0] = 1;  // "query"
  for (int r = 1; r < rows; ++r) {
    const int32_t pidx = kept[(size_t)r].pairedIdx;
    if (pidx > 0) {
      const uint32_t tk = 900000u + (uint32_t)pidx;
      m.taxKey[(size_t)r] = tk;
      if (pidx > 99999) m.sixDigitFast = false;
    }
  }

  auto [s0, e0] = slicePtrs(0);
  int curW = measureWidth(s0, e0, pLut);
  if (curW > 0) {
    const size_t total = (size_t)rows * (size_t)curW;
    m.msa.reset(new int8_t[total]);
    m.ins.reset(new uint8_t[total]);
  }

  // Speculative parallel decode for large uniform-width alignments; falls back to sequential widening on overflow.
  if (curW > 0 && rows >= 256 && (size_t)rows * (size_t)curW >= (size_t)131072) {
    std::atomic<bool> overflow{false};
    detail::parallelFor((size_t)rows, 128, [&](size_t lo, size_t hi, size_t) {
      for (size_t ru = lo; ru < hi; ++ru) {
        if (overflow.load(std::memory_order_relaxed)) return;
        auto [sr, er] = slicePtrs((int)ru);
        int col = 0;
        int8_t* mRow = m.msa.get() + ru * (size_t)curW;
        uint8_t* iRow = m.ins.get() + ru * (size_t)curW;
        if (!parseRowInto(sr, er, pLut, tLut, mRow, iRow, curW, col)) {
          overflow.store(true, std::memory_order_relaxed);
          return;
        }
        if (col < curW) {
          std::memset(mRow + col, MSA_GAP, (size_t)(curW - col));
          std::memset(iRow + col, 0, (size_t)(curW - col));
        }
      }
    });
    if (!overflow.load(std::memory_order_relaxed)) {
      m.width = curW;
      return m;
    }
  }

  for (int r = 0; r < rows; ++r) {
    auto [sr, er] = slicePtrs(r);
    int col = 0;
    int8_t* mRow = curW > 0 ? (m.msa.get() + (size_t)r * (size_t)curW) : nullptr;
    uint8_t* iRow = curW > 0 ? (m.ins.get() + (size_t)r * (size_t)curW) : nullptr;
    if (!parseRowInto(sr, er, pLut, tLut, mRow, iRow, curW, col)) {
      int maxW = col;
      for (int rr = r; rr < rows; ++rr) {
        auto [sx, ex] = slicePtrs(rr);
        const int w = measureWidth(sx, ex, pLut);
        if (w > maxW) maxW = w;
      }
      const size_t newTotal = (size_t)rows * (size_t)maxW;
      std::unique_ptr<int8_t[]> newMsa(new int8_t[newTotal]);
      std::unique_ptr<uint8_t[]> newIns(new uint8_t[newTotal]);
      for (int rr = 0; rr < r; ++rr) {
        if (curW > 0) {
          std::memcpy(newMsa.get() + (size_t)rr * (size_t)maxW,
                      m.msa.get() + (size_t)rr * (size_t)curW, (size_t)curW);
          std::memcpy(newIns.get() + (size_t)rr * (size_t)maxW,
                      m.ins.get() + (size_t)rr * (size_t)curW, (size_t)curW);
        }
        // (rows of no width too: a first record without a residue leaves them wholly unwritten)
        std::memset(newMsa.get() + (size_t)rr * (size_t)maxW + curW, MSA_GAP, (size_t)(maxW - curW));
        std::memset(newIns.get() + (size_t)rr * (size_t)maxW + curW, 0, (size_t)(maxW - curW));
      }
      m.msa = std::move(newMsa);
      m.ins = std::move(newIns);
      curW = maxW;
      for (int rr = r; rr < rows; ++rr) {
        auto [sx, ex] = slicePtrs(rr);
        int c2 = 0;
        int8_t* mr = m.msa.get() + (size_t)rr * (size_t)curW;
        uint8_t* ir = m.ins.get() + (size_t)rr * (size_t)curW;
        parseRowInto(sx, ex, pLut, tLut, mr, ir, curW, c2);
        if (c2 < curW) {
          std::memset(mr + c2, MSA_GAP, (size_t)(curW - c2));
          std::memset(ir + c2, 0, (size_t)(curW - c2));
        }
      }
      break;
    }
    if (col < curW) {
      std::memset(mRow + col, MSA_GAP, (size_t)(curW - col));
      std::memset(iRow + col, 0, (size_t)(curW - col));
    }
  }
  m.width = curW;
  return m;
}

inline CompactMsa parseCompactEntity(std::string_view paired, std::string_view unpaired,
                                     std::string_view sequence, bool rna) {
  std::vector<RecSlice> kept;
  kept.reserve(10000);
  bool hadPaired = false;
  if (!paired.empty()) scanA3mRecords(paired, true, 10000, kept, hadPaired);
  if (!unpaired.empty() && kept.size() < 10000) scanA3mRecords(unpaired, false, 10000, kept, hadPaired);
  return parseCompactEntityFromKept(paired, unpaired, sequence, rna, kept);
}

template <class SimFn>
inline void sortBucketBySimDesc(int* buf, int n, SimFn&& simFn) {
  if (n <= 1) return;
  std::vector<std::pair<int, int>> tmp((size_t)n);
  for (int i = 0; i < n; ++i) tmp[(size_t)i] = {simFn(buf[i]), buf[i]};
  std::sort(tmp.begin(), tmp.end(), [](const auto& x, const auto& y) {
    if (x.first != y.first) return x.first > y.first;
    return x.second > y.second;
  });
  for (int i = 0; i < n; ++i) buf[i] = tmp[(size_t)i].second;
}

// Compute CSR-grouped matched index lists ia2/ib2 given per-row shared tax rank in [0, S),
// where ranks 0..S-1 are sorted strictly ascending by tax string.
// Returns ia2/ib2 ordered (isQueryTax, taxString, simToQuery, rowIndex) all descending.
template <class SimAFn, class SimBFn>
inline void buildMatchedPairs(int rowsA, const std::vector<int32_t>& rankA, int32_t qRankA,
                              int rowsB, const std::vector<int32_t>& rankB, int32_t qRankB,
                              const std::vector<int32_t>& countA, const std::vector<int32_t>& countB,
                              SimAFn&& simA, SimBFn&& simB,
                              std::vector<int32_t>& ia2, std::vector<int32_t>& ib2) {
  const int S = (int)countA.size();
  if (S == 0) { ia2.clear(); ib2.clear(); return; }

  std::vector<int32_t> offA((size_t)S + 1, 0), offB((size_t)S + 1, 0);
  size_t totalKeep = 0;
  for (int s = 0; s < S; ++s) {
    offA[(size_t)s + 1] = offA[(size_t)s] + countA[(size_t)s];
    offB[(size_t)s + 1] = offB[(size_t)s] + countB[(size_t)s];
    totalKeep += (size_t)std::min(countA[(size_t)s], countB[(size_t)s]);
  }
  std::vector<int32_t> rowsByA((size_t)offA[(size_t)S]);
  std::vector<int32_t> rowsByB((size_t)offB[(size_t)S]);
  std::vector<int32_t> curA = offA, curB = offB;
  for (int r = 0; r < rowsA; ++r) {
    const int32_t s = rankA[(size_t)r];
    if (s >= 0) rowsByA[(size_t)curA[(size_t)s]++] = r;
  }
  for (int r = 0; r < rowsB; ++r) {
    const int32_t s = rankB[(size_t)r];
    if (s >= 0) rowsByB[(size_t)curB[(size_t)s]++] = r;
  }

  // Within each bucket, rows were inserted in ascending row index order.
  // For unique buckets (count == 1) no sim or sort is needed.
  // For duplicate buckets, sort by (sim DESC, rowIdx DESC).
  for (int s = 0; s < S; ++s) {
    const int na = countA[(size_t)s];
    if (na > 1) sortBucketBySimDesc(rowsByA.data() + offA[(size_t)s], na, simA);
    const int nb = countB[(size_t)s];
    if (nb > 1) sortBucketBySimDesc(rowsByB.data() + offB[(size_t)s], nb, simB);
  }

  ia2.clear(); ib2.clear();
  ia2.reserve(totalKeep); ib2.reserve(totalKeep);
  auto emitSide = [&](std::vector<int32_t>& out, int32_t qRank,
                      const std::vector<int32_t>& off, const std::vector<int32_t>& rowsBy) {
    auto emitBucket = [&](int s) {
      const int k = std::min(countA[(size_t)s], countB[(size_t)s]);
      const int32_t* p = rowsBy.data() + off[(size_t)s];
      out.insert(out.end(), p, p + k);
    };
    if (qRank >= 0) emitBucket(qRank);
    for (int s = S - 1; s >= 0; --s) {
      if (s != qRank) emitBucket(s);
    }
  };
  emitSide(ia2, qRankA, offA, rowsByA);
  emitSide(ib2, qRankB, offB, rowsByB);
}

// Compute shared tax ranks (0..S-1 in strictly ascending string order) for two string_view tax arrays.
inline void computeSharedStringRanks(const std::vector<std::string_view>& taxA,
                                     const std::vector<std::string_view>& taxB,
                                     std::vector<int32_t>& rankA, std::vector<int32_t>& rankB,
                                     std::vector<int32_t>& countA, std::vector<int32_t>& countB,
                                     int32_t& qRankA, int32_t& qRankB) {
  const int rowsA = (int)taxA.size();
  const int rowsB = (int)taxB.size();
  rankA.assign((size_t)rowsA, -1);
  rankB.assign((size_t)rowsB, -1);
  countA.clear(); countB.clear();
  qRankA = -1; qRankB = -1;

  std::unordered_map<std::string_view, int32_t> idB;
  idB.reserve((size_t)rowsB);
  std::vector<int32_t> rawB((size_t)rowsB, -1);
  std::vector<std::string_view> uniqB;
  uniqB.reserve((size_t)rowsB);
  for (int r = 0; r < rowsB; ++r) {
    const std::string_view t = taxB[(size_t)r];
    if (t.empty()) continue;
    auto [it, ins] = idB.emplace(t, (int32_t)uniqB.size());
    if (ins) uniqB.push_back(t);
    rawB[(size_t)r] = it->second;
  }
  if (uniqB.empty()) return;

  std::vector<uint8_t> isShared(uniqB.size(), 0);
  std::vector<int32_t> rawA((size_t)rowsA, -1);
  for (int r = 0; r < rowsA; ++r) {
    const std::string_view t = taxA[(size_t)r];
    if (t.empty()) continue;
    auto it = idB.find(t);
    if (it != idB.end()) {
      rawA[(size_t)r] = it->second;
      isShared[(size_t)it->second] = 1;
    }
  }

  std::vector<int32_t> sharedRawIds;
  sharedRawIds.reserve(uniqB.size());
  for (size_t i = 0; i < uniqB.size(); ++i) {
    if (isShared[i]) sharedRawIds.push_back((int32_t)i);
  }
  if (sharedRawIds.empty()) return;

  std::sort(sharedRawIds.begin(), sharedRawIds.end(), [&](int32_t x, int32_t y) {
    return uniqB[(size_t)x] < uniqB[(size_t)y];
  });
  std::vector<int32_t> rawToRank(uniqB.size(), -1);
  const int S = (int)sharedRawIds.size();
  for (int s = 0; s < S; ++s) rawToRank[(size_t)sharedRawIds[(size_t)s]] = s;

  countA.assign((size_t)S, 0);
  countB.assign((size_t)S, 0);
  for (int r = 0; r < rowsA; ++r) {
    const int32_t raw = rawA[(size_t)r];
    if (raw >= 0) {
      const int32_t s = rawToRank[(size_t)raw];
      rankA[(size_t)r] = s;
      ++countA[(size_t)s];
    }
  }
  for (int r = 0; r < rowsB; ++r) {
    const int32_t raw = rawB[(size_t)r];
    if (raw >= 0) {
      const int32_t s = rawToRank[(size_t)raw];
      if (s >= 0) {
        rankB[(size_t)r] = s;
        ++countB[(size_t)s];
      }
    }
  }
  if (rowsA > 0) qRankA = rankA[0];
  if (rowsB > 0) qRankB = rankB[0];
}

// Fast direct-mapped shared tax rank builder for compact uint32_t keys (0="", 1="query",
// else 6-digit 900000..999999 where ASCII string order == numeric order, and 'q' > '9').
inline bool computeSharedCompactRanks(const std::vector<uint32_t>& taxA,
                                      const std::vector<uint32_t>& taxB,
                                      std::vector<int32_t>& rankA, std::vector<int32_t>& rankB,
                                      std::vector<int32_t>& countA, std::vector<int32_t>& countB,
                                      int32_t& qRankA, int32_t& qRankB) {
  const int rowsA = (int)taxA.size();
  const int rowsB = (int)taxB.size();
  uint32_t minK = std::numeric_limits<uint32_t>::max(), maxK = 0;
  bool anyNumA = false, anyNumB = false;
  for (uint32_t k : taxA) {
    if (k >= 900000u) { if (k < minK) minK = k; if (k > maxK) maxK = k; anyNumA = true; }
  }
  for (uint32_t k : taxB) {
    if (k >= 900000u) { if (k < minK) minK = k; if (k > maxK) maxK = k; anyNumB = true; }
  }
  const bool hasQueryA = rowsA > 0 && taxA[0] == 1u;
  const bool hasQueryB = rowsB > 0 && taxB[0] == 1u;
  const uint32_t spanNum = (anyNumA && anyNumB) ? (maxK - minK + 1u) : 0u;
  if (spanNum > 131072u) return false;  // sparse range: fall back to string hash map

  const uint32_t span = spanNum + 1u;  // +1 slot at index spanNum for "query" (key == 1, > "999999")
  std::vector<uint8_t> seenB(span, 0), shared(span, 0);
  if (hasQueryB) seenB[spanNum] = 1;
  if (spanNum > 0) {
    for (uint32_t k : taxB) if (k >= minK && k <= maxK) seenB[k - minK] = 1;
  }
  if (hasQueryA && seenB[spanNum]) shared[spanNum] = 1;
  if (spanNum > 0) {
    for (uint32_t k : taxA) if (k >= minK && k <= maxK && seenB[k - minK]) shared[k - minK] = 1;
  }
  // Map dense slots to 0..S-1 in ascending ASCII string order (900000..999999 < "query")
  std::vector<int32_t> slotToRank(span, -1);
  int32_t S = 0;
  for (uint32_t i = 0; i < span; ++i) {
    if (shared[i]) slotToRank[i] = S++;
  }
  rankA.assign((size_t)rowsA, -1);
  rankB.assign((size_t)rowsB, -1);
  countA.assign((size_t)S, 0);
  countB.assign((size_t)S, 0);
  qRankA = -1; qRankB = -1;
  if (S == 0) return true;

  for (int r = 0; r < rowsA; ++r) {
    const uint32_t k = taxA[(size_t)r];
    int32_t s = -1;
    if (k == 1u) s = slotToRank[spanNum];
    else if (spanNum > 0 && k >= minK && k <= maxK) s = slotToRank[k - minK];
    if (s >= 0) { rankA[(size_t)r] = s; ++countA[(size_t)s]; }
  }
  for (int r = 0; r < rowsB; ++r) {
    const uint32_t k = taxB[(size_t)r];
    int32_t s = -1;
    if (k == 1u) s = slotToRank[spanNum];
    else if (spanNum > 0 && k >= minK && k <= maxK) s = slotToRank[k - minK];
    if (s >= 0) { rankB[(size_t)r] = s; ++countB[(size_t)s]; }
  }
  if (rowsA > 0) qRankA = rankA[0];
  if (rowsB > 0) qRankB = rankB[0];
  return true;
}

template <class T>
inline int countEqualRow(const T* a, const T* b, int w) {
  int same = 0;
  for (int k = 0; k < w; ++k) same += (a[k] == b[k]);
  return same;
}

template <class T>
inline bool isAllGapRow(const T* row, int w) {
  for (int k = 0; k < w; ++k) if (row[k] != (T)MSA_GAP) return false;
  return true;
}

// Result of index-only dense multi-entity join (no wide msa/ins/padded matrices allocated).
struct JoinIndexResult {
  std::vector<int32_t> pairedRows;               // row indices in final joined order where anyPaired != 0
  std::vector<std::vector<int32_t>> cols;        // cols[e][r] = source row in entity e, or -1 if padded
  std::vector<std::vector<int32_t>> keep;        // keep[e] = row indices (into cols) of entity e's unpaired non-gap rows
  size_t depth = 0;
};

template <class MsaVec>
inline const auto* msaDataPtr(const MsaVec& m) {
  if constexpr (std::is_same_v<MsaVec, CompactMsa>) return m.msa.get();
  else return m.msa.data();
}

template <class MsaVec, class TaxMode>
inline JoinIndexResult joinEntitiesByIndex(const std::vector<MsaVec>& entities, TaxMode /*tag*/,
                                           bool useCompactFast) {
  const size_t E = entities.size();
  JoinIndexResult res;
  if (E == 0) return res;

  struct State {
    int rows = 0;
    std::vector<std::vector<int32_t>> cols;
    std::vector<uint8_t> anyPaired;
    std::vector<uint32_t> taxKey;          // used when useCompactFast
    std::vector<std::string_view> taxStr;  // used when !useCompactFast
  } st;

  // String storage when falling back to string tax keys on compact entities
  std::vector<std::vector<std::string>> synthTax;
  if (!useCompactFast) {
    if constexpr (std::is_same_v<TaxMode, uint32_t>) {
      synthTax.resize(E);
      for (size_t e = 0; e < E; ++e) {
        const auto& tk = entities[e].taxKey;
        synthTax[e].resize(tk.size());
        for (size_t r = 0; r < tk.size(); ++r) {
          if (tk[r] == 1u) synthTax[e][r] = "query";
          else if (tk[r] >= 2u) synthTax[e][r] = std::to_string(tk[r]);
        }
      }
    }
  }
  auto entityTaxStr = [&](size_t e) -> std::vector<std::string_view> {
    std::vector<std::string_view> out;
    if constexpr (std::is_same_v<TaxMode, uint32_t>) {
      out.reserve(synthTax[e].size());
      for (const auto& s : synthTax[e]) out.emplace_back(s);
    } else {
      out.reserve(entities[e].tax.size());
      for (const auto& s : entities[e].tax) out.emplace_back(s);
    }
    return out;
  };

  st.rows = entities[0].rows;
  st.cols.resize(1);
  st.cols[0].resize((size_t)st.rows);
  std::iota(st.cols[0].begin(), st.cols[0].end(), 0);
  if constexpr (std::is_same_v<TaxMode, uint32_t>) {
    st.anyPaired.assign((size_t)st.rows, 0);
    if (useCompactFast) st.taxKey = entities[0].taxKey;
    else st.taxStr = entityTaxStr(0);
  } else {
    if (entities[0].anyPaired.empty()) st.anyPaired.assign((size_t)st.rows, 0);
    else st.anyPaired.assign(entities[0].anyPaired.begin(), entities[0].anyPaired.end());
    st.taxStr = entityTaxStr(0);
  }

  std::vector<int32_t> rankA, rankB, countA, countB, ia2, ib2, ua, ub;
  std::vector<uint8_t> usedA, usedB;

  for (size_t e = 1; e < E; ++e) {
    const auto& right = entities[e];
    int32_t qRankA = -1, qRankB = -1;
    std::vector<std::string_view> rTaxStr;

    bool didFast = false;
    if constexpr (std::is_same_v<TaxMode, uint32_t>) {
      if (useCompactFast) {
        didFast = computeSharedCompactRanks(st.taxKey, right.taxKey, rankA, rankB, countA, countB, qRankA, qRankB);
      }
    }
    if (!didFast) {
      if constexpr (std::is_same_v<TaxMode, uint32_t>) {
        if (st.taxStr.empty() && !st.taxKey.empty()) {
          // Rare switch from compact fast to string fallback mid-join
          synthTax.resize(E);
          for (size_t ee = 0; ee < E; ++ee) {
            const auto& tk = entities[ee].taxKey;
            synthTax[ee].resize(tk.size());
            for (size_t r = 0; r < tk.size(); ++r) {
              if (tk[r] == 1u) synthTax[ee][r] = "query";
              else if (tk[r] >= 2u) synthTax[ee][r] = std::to_string(tk[r]);
            }
          }
          st.taxStr.resize((size_t)st.rows);
          for (int r = 0; r < st.rows; ++r) {
            const uint32_t k = st.taxKey[(size_t)r];
            if (k == 1u) st.taxStr[(size_t)r] = "query";
            else if (k >= 2u) {
              for (size_t ee = 0; ee < e; ++ee) {
                const int32_t sr = st.cols[ee][(size_t)r];
                if (sr >= 0 && entities[ee].taxKey[(size_t)sr] == k) {
                  st.taxStr[(size_t)r] = synthTax[ee][(size_t)sr];
                  break;
                }
              }
            }
          }
          useCompactFast = false;
        }
      }
      rTaxStr = entityTaxStr(e);
      computeSharedStringRanks(st.taxStr, rTaxStr, rankA, rankB, countA, countB, qRankA, qRankB);
    }

    auto simLeft = [&](int r) -> int {
      int same = 0;
      for (size_t k = 0; k < e; ++k) {
        const auto& ek = entities[k];
        const auto* ekData = msaDataPtr(ek);
        const int32_t sr = st.cols[k][(size_t)r];
        const int32_t sq = st.cols[k][0];
        if (sr >= 0 && sq >= 0) {
          same += countEqualRow(ekData + (size_t)sr * (size_t)ek.width,
                                ekData + (size_t)sq * (size_t)ek.width, ek.width);
        } else if (sr < 0 && sq < 0) {
          same += ek.width;
        } else {
          const int32_t live = sr >= 0 ? sr : sq;
          const auto* row = ekData + (size_t)live * (size_t)ek.width;
          for (int c = 0; c < ek.width; ++c) same += (row[c] == MSA_GAP);
        }
      }
      return same;
    };
    auto simRight = [&](int r) -> int {
      const auto* rData = msaDataPtr(right);
      return countEqualRow(rData + (size_t)r * (size_t)right.width, rData, right.width);
    };

    buildMatchedPairs(st.rows, rankA, qRankA, right.rows, rankB, qRankB,
                      countA, countB, simLeft, simRight, ia2, ib2);

    usedA.assign((size_t)st.rows, 0);
    usedB.assign((size_t)right.rows, 0);
    for (int32_t r : ia2) usedA[(size_t)r] = 1;
    for (int32_t r : ib2) usedB[(size_t)r] = 1;
    ua.clear(); ub.clear();
    ua.reserve((size_t)st.rows - ia2.size());
    ub.reserve((size_t)right.rows - ib2.size());
    for (int r = 0; r < st.rows; ++r) if (!usedA[(size_t)r]) ua.push_back(r);
    for (int r = 0; r < right.rows; ++r) if (!usedB[(size_t)r]) ub.push_back(r);

    const int nPaired = (int)ia2.size();
    const int nUa = (int)ua.size();
    const int nUb = (int)ub.size();
    const int newRows = nPaired + nUa + nUb;

    std::vector<std::vector<int32_t>> newCols(e + 1);
    for (size_t k = 0; k < e; ++k) {
      auto& dst = newCols[k];
      const auto& src = st.cols[k];
      dst.resize((size_t)newRows);
      int pos = 0;
      for (int i = 0; i < nPaired; ++i, ++pos) dst[(size_t)pos] = src[(size_t)ia2[(size_t)i]];
      for (int i = 0; i < nUa; ++i, ++pos) dst[(size_t)pos] = src[(size_t)ua[(size_t)i]];
      for (int i = 0; i < nUb; ++i, ++pos) dst[(size_t)pos] = -1;
    }
    {
      auto& dst = newCols[e];
      dst.resize((size_t)newRows);
      int pos = 0;
      for (int i = 0; i < nPaired; ++i, ++pos) dst[(size_t)pos] = ib2[(size_t)i];
      for (int i = 0; i < nUa; ++i, ++pos) dst[(size_t)pos] = -1;
      for (int i = 0; i < nUb; ++i, ++pos) dst[(size_t)pos] = ub[(size_t)i];
    }

    std::vector<uint8_t> newAp((size_t)newRows, 0);
    std::memset(newAp.data(), 1, (size_t)nPaired);
    for (int i = 0; i < nUa; ++i) newAp[(size_t)(nPaired + i)] = st.anyPaired[(size_t)ua[(size_t)i]];

    if constexpr (std::is_same_v<TaxMode, uint32_t>) {
      if (useCompactFast) {
        std::vector<uint32_t> newTax((size_t)newRows, 0);
        int pos = 0;
        for (int i = 0; i < nPaired; ++i, ++pos) newTax[(size_t)pos] = st.taxKey[(size_t)ia2[(size_t)i]];
        for (int i = 0; i < nUa; ++i, ++pos) newTax[(size_t)pos] = st.taxKey[(size_t)ua[(size_t)i]];
        for (int i = 0; i < nUb; ++i, ++pos) newTax[(size_t)pos] = right.taxKey[(size_t)ub[(size_t)i]];
        st.taxKey.swap(newTax);
      } else {
        std::vector<std::string_view> newTax((size_t)newRows);
        int pos = 0;
        for (int i = 0; i < nPaired; ++i, ++pos) newTax[(size_t)pos] = st.taxStr[(size_t)ia2[(size_t)i]];
        for (int i = 0; i < nUa; ++i, ++pos) newTax[(size_t)pos] = st.taxStr[(size_t)ua[(size_t)i]];
        for (int i = 0; i < nUb; ++i, ++pos) newTax[(size_t)pos] = rTaxStr[(size_t)ub[(size_t)i]];
        st.taxStr.swap(newTax);
      }
    } else {
      std::vector<std::string_view> newTax((size_t)newRows);
      int pos = 0;
      for (int i = 0; i < nPaired; ++i, ++pos) newTax[(size_t)pos] = st.taxStr[(size_t)ia2[(size_t)i]];
      for (int i = 0; i < nUa; ++i, ++pos) newTax[(size_t)pos] = st.taxStr[(size_t)ua[(size_t)i]];
      for (int i = 0; i < nUb; ++i, ++pos) newTax[(size_t)pos] = rTaxStr[(size_t)ub[(size_t)i]];
      st.taxStr.swap(newTax);
    }

    st.rows = newRows;
    st.cols.swap(newCols);
    st.anyPaired.swap(newAp);
  }

  std::vector<int32_t> unpairedRows;
  res.pairedRows.reserve((size_t)st.rows);
  unpairedRows.reserve((size_t)st.rows);
  for (int r = 0; r < st.rows; ++r) {
    (st.anyPaired[(size_t)r] ? res.pairedRows : unpairedRows).push_back(r);
  }
  res.keep.resize(E);
  size_t depth = 0;
  for (size_t e = 0; e < E; ++e) {
    const auto& ent = entities[e];
    const auto& col = st.cols[e];
    std::vector<uint8_t> gapCache((size_t)ent.rows, 2);  // 2 = unknown, 1 = all gap, 0 = non-gap
    res.keep[e].reserve(unpairedRows.size());
    for (int32_t r : unpairedRows) {
      const int32_t sr = col[(size_t)r];
      if (sr < 0) continue;
      uint8_t g = gapCache[(size_t)sr];
      if (g == 2) {
        g = isAllGapRow(msaDataPtr(ent) + (size_t)sr * (size_t)ent.width, ent.width) ? 1 : 0;
        gapCache[(size_t)sr] = g;
      }
      if (!g) res.keep[e].push_back(r);
    }
    depth = std::max(depth, res.keep[e].size());
  }
  res.depth = depth;
  res.cols.swap(st.cols);
  return res;
}

}  // namespace rf3_detail

// one entity's a3m rows, parsed (AF3's a3m parser: capitals and '-' columns, the lower-case before a column its count)
inline Rf3Msa rf3EntityMsaFromRecords(const std::vector<std::pair<std::string, std::string>>& P,
                                      const std::vector<std::pair<std::string, std::string>>& U,
                                      const std::string& sequence, bool rna) {
  std::vector<std::pair<std::string_view, std::string>> kept;
  kept.reserve(std::min<size_t>(P.size() + U.size() + 1, 10000));
  auto stripView = [](const std::string& s) -> std::string_view {
    size_t a = s.find_first_not_of(" \t\r");
    if (a == std::string::npos) return {};
    size_t z = s.find_last_not_of(" \t\r");
    return std::string_view(s.data() + a, z - a + 1);
  };
  bool hadPaired = false;
  for (size_t r = 0; r < P.size() && kept.size() < 10000; ++r) {
    if (std::any_of(P[r].second.begin(), P[r].second.end(), [](char ch) { return ch >= 'A' && ch <= 'Z'; })) {
      hadPaired = true;
      std::string_view sv = stripView(P[r].second);
      if (!sv.empty()) kept.push_back({sv, r ? std::to_string(900000 + (long)r) : std::string()});
    }
  }
  for (size_t r = hadPaired ? 1 : 0; r < U.size() && kept.size() < 10000; ++r) {
    std::string_view sv = stripView(U[r].second);
    if (!sv.empty()) kept.push_back({sv, std::string()});
  }
  if (kept.empty()) kept.push_back({sequence, ""});
  const auto& pLut = rf3_detail::protLut();
  const auto& tokLut = rna ? rf3_detail::rnaLut() : pLut;
  Rf3Msa m;
  m.rows = (int)kept.size();
  int curW = rf3_detail::measureWidth(kept[0].first.data(), kept[0].first.data() + kept[0].first.size(), pLut);
  m.msa.resize((size_t)m.rows * (size_t)curW);
  m.ins.resize((size_t)m.rows * (size_t)curW);
  m.anyPaired.assign((size_t)m.rows, 0);
  for (int r = 0; r < m.rows; ++r) {
    const std::string_view sv = kept[(size_t)r].first;
    int col = 0;
    int* mRow = m.msa.data() + (size_t)r * (size_t)curW;
    int* iRow = m.ins.data() + (size_t)r * (size_t)curW;
    if (!rf3_detail::parseRowInto(sv.data(), sv.data() + sv.size(), pLut, tokLut, mRow, iRow, curW, col)) {
      int maxW = col;
      for (int rr = r; rr < m.rows; ++rr) {
        const std::string_view sx = kept[(size_t)rr].first;
        const int w = rf3_detail::measureWidth(sx.data(), sx.data() + sx.size(), pLut);
        if (w > maxW) maxW = w;
      }
      std::vector<int> newMsa((size_t)m.rows * (size_t)maxW, MSA_GAP);
      std::vector<int> newIns((size_t)m.rows * (size_t)maxW, 0);
      if (curW > 0) {
        for (int rr = 0; rr < r; ++rr) {
          std::memcpy(newMsa.data() + (size_t)rr * (size_t)maxW,
                      m.msa.data() + (size_t)rr * (size_t)curW, (size_t)curW * sizeof(int));
          std::memcpy(newIns.data() + (size_t)rr * (size_t)maxW,
                      m.ins.data() + (size_t)rr * (size_t)curW, (size_t)curW * sizeof(int));
        }
      }
      m.msa.swap(newMsa);
      m.ins.swap(newIns);
      curW = maxW;
      for (int rr = r; rr < m.rows; ++rr) {
        const std::string_view sx = kept[(size_t)rr].first;
        int c2 = 0;
        rf3_detail::parseRowInto(sx.data(), sx.data() + sx.size(), pLut, tokLut,
                                 m.msa.data() + (size_t)rr * (size_t)curW,
                                 m.ins.data() + (size_t)rr * (size_t)curW, curW, c2);
      }
      break;
    }
    if (col < curW) {
      std::fill(mRow + col, mRow + curW, MSA_GAP);
    }
  }
  m.width = curW;
  m.padded.assign((size_t)m.rows * (size_t)m.width, 0);
  m.tax.reserve((size_t)m.rows);
  m.tax.push_back("query");
  for (int r = 1; r < m.rows; ++r) m.tax.push_back(std::move(kept[(size_t)r].second));
  return m;
}
inline Rf3Msa rf3EntityMsa(const std::string& paired, const std::string& unpaired, const std::string& sequence, bool rna) {
  auto P = chaiFasta(paired), U = chaiFasta(unpaired);
  return rf3EntityMsaFromRecords(P, U, sequence, rna);
}

inline Rf3Msa rf3Join(const Rf3Msa& a, const Rf3Msa& b) {
  std::vector<std::string_view> taxA, taxB;
  taxA.reserve(a.tax.size());
  taxB.reserve(b.tax.size());
  for (const auto& t : a.tax) taxA.emplace_back(t);
  for (const auto& t : b.tax) taxB.emplace_back(t);

  // the rows whose TaxIDs are shared, sorted (is the query's TaxID, TaxID, identity to the query) descending - np.lexsort
  // is stable, so equal keys keep row order, and the reversal puts them last-first
  std::vector<int32_t> rankA, rankB, countA, countB, ia2, ib2;
  int32_t qRankA = -1, qRankB = -1;
  rf3_detail::computeSharedStringRanks(taxA, taxB, rankA, rankB, countA, countB, qRankA, qRankB);
  auto simA = [&](int r) {
    return rf3_detail::countEqualRow(a.msa.data() + (size_t)r * (size_t)a.width, a.msa.data(), a.width);
  };
  auto simB = [&](int r) {
    return rf3_detail::countEqualRow(b.msa.data() + (size_t)r * (size_t)b.width, b.msa.data(), b.width);
  };
  rf3_detail::buildMatchedPairs(a.rows, rankA, qRankA, b.rows, rankB, qRankB,
                                countA, countB, simA, simB, ia2, ib2);

  std::vector<uint8_t> usedA((size_t)a.rows, 0), usedB((size_t)b.rows, 0);
  for (int32_t r : ia2) usedA[(size_t)r] = 1;
  for (int32_t r : ib2) usedB[(size_t)r] = 1;
  std::vector<int32_t> ua, ub;
  ua.reserve((size_t)a.rows - ia2.size());
  ub.reserve((size_t)b.rows - ib2.size());
  for (int r = 0; r < a.rows; ++r) if (!usedA[(size_t)r]) ua.push_back(r);
  for (int r = 0; r < b.rows; ++r) if (!usedB[(size_t)r]) ub.push_back(r);

  Rf3Msa o;
  o.width = a.width + b.width;
  o.rows = (int)(ia2.size() + ua.size() + ub.size());
  const size_t totalCells = (size_t)o.rows * (size_t)o.width;
  o.msa.resize(totalCells);
  o.ins.resize(totalCells);
  o.padded.resize(totalCells);
  o.tax.reserve((size_t)o.rows);
  o.anyPaired.reserve((size_t)o.rows);
  auto put = [&](int to, const Rf3Msa& m, int from, int off) {
    const size_t d = (size_t)to * (size_t)o.width + (size_t)off;
    const size_t s = (size_t)from * (size_t)m.width;
    std::memcpy(o.msa.data() + d, m.msa.data() + s, (size_t)m.width * sizeof(int));
    std::memcpy(o.ins.data() + d, m.ins.data() + s, (size_t)m.width * sizeof(int));
    std::memcpy(o.padded.data() + d, m.padded.data() + s, (size_t)m.width);
  };
  auto fillGap = [&](int to, int off, int len) {
    const size_t d = (size_t)to * (size_t)o.width + (size_t)off;
    std::fill(o.msa.data() + d, o.msa.data() + d + len, MSA_GAP);
    std::memset(o.ins.data() + d, 0, (size_t)len * sizeof(int));
    std::memset(o.padded.data() + d, 1, (size_t)len);
  };
  int r = 0;
  for (size_t i = 0; i < ia2.size(); ++i, ++r) {
    put(r, a, ia2[i], 0);
    put(r, b, ib2[i], a.width);
    o.tax.push_back(a.tax[(size_t)ia2[i]]);
    o.anyPaired.push_back(1);
  }
  for (int32_t u : ua) {
    put(r, a, u, 0);
    fillGap(r, a.width, b.width);
    o.tax.push_back(a.tax[(size_t)u]);
    o.anyPaired.push_back(a.anyPaired.empty() ? 0 : a.anyPaired[(size_t)u]);
    ++r;
  }
  for (int32_t u : ub) {
    fillGap(r, 0, a.width);
    put(r, b, u, a.width);
    o.tax.push_back(b.tax[(size_t)u]);
    o.anyPaired.push_back(0);
    ++r;
  }
  return o;
}

// the dense join over the entities, back into each entity's own columns (with its isPaired)
inline std::vector<Rf3Msa> rf3JoinByTaxId(const std::vector<Rf3Msa>& msas) {
  if (msas.empty()) return {};
  const auto plan = rf3_detail::joinEntitiesByIndex(msas, char{}, false);
  const size_t nPaired = plan.pairedRows.size();
  const int outRows = (int)(nPaired + plan.depth);
  std::vector<Rf3Msa> result;
  result.reserve(msas.size());
  for (size_t e = 0; e < msas.size(); ++e) {
    const Rf3Msa& src = msas[e];
    const auto& col = plan.cols[e];
    Rf3Msa m;
    m.width = src.width;
    m.rows = outRows;
    const size_t total = (size_t)m.rows * (size_t)m.width;
    m.msa.resize(total);
    m.ins.resize(total);
    m.padded.resize(total);
    m.isPaired.assign(total, 0);
    int r = 0;
    for (int32_t p : plan.pairedRows) {
      const size_t d = (size_t)r * (size_t)m.width;
      const int32_t sr = col[(size_t)p];
      if (sr >= 0) {
        const size_t s = (size_t)sr * (size_t)src.width;
        std::memcpy(m.msa.data() + d, src.msa.data() + s, (size_t)m.width * sizeof(int));
        std::memcpy(m.ins.data() + d, src.ins.data() + s, (size_t)m.width * sizeof(int));
        std::memcpy(m.padded.data() + d, src.padded.data() + s, (size_t)m.width);
        const char* pSrc = src.padded.data() + s;
        char* ipDst = m.isPaired.data() + d;
        for (int k = 0; k < m.width; ++k) ipDst[k] = !pSrc[k];
      } else {
        std::fill(m.msa.data() + d, m.msa.data() + d + m.width, MSA_GAP);
        std::memset(m.ins.data() + d, 0, (size_t)m.width * sizeof(int));
        std::memset(m.padded.data() + d, 1, (size_t)m.width);
      }
      ++r;
    }
    for (int32_t u : plan.keep[e]) {
      const size_t d = (size_t)r * (size_t)m.width;
      const size_t s = (size_t)col[(size_t)u] * (size_t)src.width;
      std::memcpy(m.msa.data() + d, src.msa.data() + s, (size_t)m.width * sizeof(int));
      std::memcpy(m.ins.data() + d, src.ins.data() + s, (size_t)m.width * sizeof(int));
      std::memset(m.padded.data() + d, 0, (size_t)m.width);
      ++r;
    }
    if (r < m.rows) {
      const size_t d = (size_t)r * (size_t)m.width;
      const size_t rem = (size_t)(m.rows - r) * (size_t)m.width;
      std::fill(m.msa.data() + d, m.msa.data() + d + rem, MSA_GAP);
      std::memset(m.ins.data() + d, 0, rem * sizeof(int));
      std::memset(m.padded.data() + d, 1, rem);
    }
    result.push_back(std::move(m));
  }
  return result;
}

// each fold chain's modifications as an entity key: (position, code) pairs in position order
template <class Mods>
inline std::vector<std::string> rf3ModificationKeys(const Mods& modifications, size_t chains) {
  std::vector<std::vector<std::pair<int, std::string>>> per(chains);
  for (auto& m : modifications)
    if (m.chain >= 0 && (size_t)m.chain < chains) per[m.chain].push_back({m.position, m.component.code});
  std::vector<std::string> out(chains);
  for (size_t c = 0; c < chains; ++c) {
    std::sort(per[c].begin(), per[c].end());
    for (auto& [position, code] : per[c]) out[c] += std::to_string(position) + ":" + code + ";";
  }
  return out;
}

// replaces the batch's MSA with RoseTTAFold3's (b.msaPaired, packed with the rows); `paired`/`unpaired` one per fold
// chain. False, the batch untouched, when no protein or RNA chain has an alignment. `modified` is each fold chain's
// modifications, written as a key (rf3ModificationKeys)
inline bool applyRf3Msa(Batch& b, const std::vector<std::string>& sequences, const std::vector<std::string>& kinds,
                        const std::vector<std::string>& paired, const std::vector<std::string>& unpaired,
                        const std::vector<std::string>& modified,
                        const std::function<int*(size_t)>& allocPacked = {}) {
  const int T = b.tokens;
  using EntKey = std::tuple<std::string_view, std::string_view, std::string_view, std::string_view, std::string_view>;
  std::vector<EntKey> keys;
  std::vector<rf3_detail::CompactMsa> entities;
  std::vector<std::pair<int, int>> chainEntity;       // fold chain -> entity (ascending c)
  struct EntitySpec { std::string_view paired, unpaired, seq; bool rna; };
  std::vector<EntitySpec> entitySpecs;
  size_t totalSpecBytes = 0;
  static const std::string_view kProtein("protein"), kRna("rna"), kEmpty;
  bool allSixDigit = true;
  for (size_t c = 0; c < sequences.size(); ++c) {
    const std::string_view kind = c < kinds.size() ? std::string_view(kinds[c]) : kProtein;
    if (kind != kProtein && kind != kRna) continue;
    const std::string_view pp = c < paired.size() ? std::string_view(paired[c]) : kEmpty;
    const std::string_view up = c < unpaired.size() ? std::string_view(unpaired[c]) : kEmpty;
    if (!rf3_detail::hasTwoRecords(pp) && !rf3_detail::hasTwoRecords(up)) continue;
    // (atomworks' entity is the chain's residue NAMES: a copy carrying a modified residue is an entity of its own,
    // which pairs with its unmodified copies, and a protein never shares one with an RNA chain of the same letters)
    const std::string_view mod = c < modified.size() ? std::string_view(modified[c]) : kEmpty;
    const EntKey key(kind, sequences[c], mod, pp, up);
    int eIdx = -1;
    for (size_t i = 0; i < keys.size(); ++i) {
      if (keys[i] == key) { eIdx = (int)i; break; }
    }
    if (eIdx < 0) {
      keys.push_back(key);
      entitySpecs.push_back({pp, up, sequences[c], kind == kRna});
      totalSpecBytes += pp.size() + up.size();
      eIdx = (int)entitySpecs.size() - 1;
    }
    chainEntity.push_back({(int)c, eIdx});
  }
  if (entitySpecs.empty()) return false;
  const size_t nEnt = entitySpecs.size();
  entities.reserve(nEnt);
  {
    std::vector<std::vector<rf3_detail::RecSlice>> entityKept(nEnt);
    auto scanOneEntity = [&](size_t ei) {
      auto& kept = entityKept[ei];
      bool hadPaired = false;
      const auto& sp = entitySpecs[ei];
      if (!sp.paired.empty()) rf3_detail::scanA3mRecords(sp.paired, true, 10000, kept, hadPaired);
      if (!sp.unpaired.empty() && kept.size() < 10000) rf3_detail::scanA3mRecords(sp.unpaired, false, 10000, kept, hadPaired);
    };
    if (nEnt >= 2 && totalSpecBytes >= (size_t)262144) {
      detail::parallelFor(nEnt, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t ei = lo; ei < hi; ++ei) scanOneEntity(ei);
      });
    } else {
      for (size_t ei = 0; ei < nEnt; ++ei) scanOneEntity(ei);
    }
    for (size_t ei = 0; ei < nEnt; ++ei) {
      const auto& sp = entitySpecs[ei];
      entities.push_back(rf3_detail::parseCompactEntityFromKept(sp.paired, sp.unpaired, sp.seq, sp.rna, entityKept[ei]));
      std::vector<rf3_detail::RecSlice>{}.swap(entityKept[ei]);
      if (!entities.back().sixDigitFast) allSixDigit = false;
    }
  }

  const bool singleEntity = (entities.size() == 1);
  rf3_detail::JoinIndexResult plan;
  int rows = 1;
  int nPaired = 0;
  if (singleEntity) {
    rows = std::max(1, entities[0].rows);                    // (1 + the rows past each query)
  } else {
    plan = rf3_detail::joinEntitiesByIndex(entities, uint32_t{}, allSixDigit);
    nPaired = (int)plan.pairedRows.size();
    rows = std::max(1, nPaired + (int)plan.depth);
  }

  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  for (int t = 0; t < T; ++t) if (query[(size_t)t] == MSA_GAP) query[(size_t)t] = (int8_t)b.aatype[(size_t)t];
  // an atomised residue (several tokens on one residue) reads no alignment
  std::unordered_map<uint64_t, int> perResidue;
  perResidue.reserve((size_t)T);
  auto resKey = [&](int t) -> uint64_t {
    return ((uint64_t)(uint32_t)b.asymId[(size_t)t] << 32) | (uint32_t)b.residueIndex[(size_t)t];
  };
  for (int t = 0; t < T; ++t) ++perResidue[resKey(t)];
  std::vector<uint8_t> atomised((size_t)T, 0);
  for (int t = 0; t < T; ++t) {
    atomised[(size_t)t] = (b.seqMask[(size_t)t] > 0 && perResidue[resKey(t)] > 1) ? 1 : 0;
  }

  b.sequences = rows;
  const size_t totalCells = (size_t)rows * (size_t)T;

  // the profile and the insertion mean over the unpadded cells (row-major accumulation for cache locality;
  // m.ins is already clipped to [0, 255] in rf3EntityMsa, so b.deletionMatrix holds exact insertion counts)
  std::vector<int> counts((size_t)T * RESTYPES, 0);
  std::vector<uint64_t> delSums((size_t)T, 0);
  std::vector<int> liveCounts((size_t)T, 0);

  auto clampRestype = [](int v) -> int {
    return v <= 0 ? 0 : (v >= RESTYPES ? RESTYPES - 1 : v);
  };

  bool allMaskOn = true;
  for (int t = 0; t < T; ++t) {
    const int8_t qv = query[(size_t)t];
    if (!(b.seqMask[(size_t)t] > 0)) allMaskOn = false;
    liveCounts[(size_t)t] = 1;
    counts[(size_t)t * RESTYPES + clampRestype((int)qv)] = 1;
  }
  const bool usePrepack = (bool)allocPacked;
  int* pkDst = nullptr;
  std::vector<int> baseRow, queryRow;
  if (usePrepack) {
    baseRow.resize((size_t)T);
    queryRow.resize((size_t)T);
    for (int t = 0; t < T; ++t) {
      const int maskBit = b.seqMask[(size_t)t] > 0 ? (1 << 16) : 0;
      baseRow[(size_t)t] = (int)MSA_GAP | maskBit;
      queryRow[(size_t)t] = ((int)(uint8_t)query[(size_t)t]) | maskBit | (1 << 17);
    }
    std::vector<int8_t>{}.swap(b.msa);
    std::vector<uint8_t>{}.swap(b.deletionMatrix);
    std::vector<uint8_t>{}.swap(b.msaMask);
    std::vector<int>{}.swap(b.msaPaired);
    if (totalCells > 0 && !(pkDst = allocPacked(totalCells))) throw std::runtime_error("no room for the packed alignment");
  } else {
    auto initMask = [&]() {
      if (allMaskOn) {
        b.msaMask.assign(totalCells, 1);
      } else {
        b.msaMask.resize(totalCells);
        for (int t = 0; t < T; ++t) b.msaMask[(size_t)t] = b.seqMask[(size_t)t] > 0 ? 1 : 0;
        for (int r = 1; r < rows; ++r)
          std::memcpy(b.msaMask.data() + (size_t)r * (size_t)T, b.msaMask.data(), (size_t)T);
      }
    };
    if (totalCells >= (size_t)262144) {
      detail::parallelFor(4, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t k = lo; k < hi; ++k) {
          if (k == 0) b.msaPaired.assign(totalCells, 0);
          else if (k == 1) b.msa.assign(totalCells, MSA_GAP);
          else if (k == 2) b.deletionMatrix.assign(totalCells, 0);
          else initMask();
        }
      });
    } else {
      b.msa.assign(totalCells, MSA_GAP);
      b.deletionMatrix.assign(totalCells, 0);
      b.msaPaired.assign(totalCells, 0);
      initMask();
    }
    for (int t = 0; t < T; ++t) {
      b.msa[(size_t)t] = query[(size_t)t];
      b.msaPaired[(size_t)t] = 1;
    }
  }

  // (a fold chain's tokens by their ORIGINAL chain: rf3's asym_id ranks the units by their ids as text, so chain c is
  // not asym c + 1 when the ids are out of order - featurise.h)
  const std::vector<int>& chainOf = b.outputAsymId.size() >= (size_t)T ? b.outputAsymId : b.asymId;
  struct Rf3Span { int t0, c0, len, selOff; };
  struct ChainScatterPlan { int e; std::vector<Rf3Span> spans; };
  std::vector<ChainScatterPlan> scatterPlans;
  scatterPlans.reserve(chainEntity.size());
  int coveredTokens = 0;
  struct EntStatsCache {
    int entity = -1, nSel = 0, liveRows = 0;
    std::vector<int> selCols;
    std::vector<int> counts;
    std::vector<uint64_t> del64;
  };
  std::vector<EntStatsCache> statsCache;
  std::vector<int> sel, selCols;
  std::vector<int> localCounts;
  std::vector<uint64_t> localDel64;

  // Build per-chain contiguous spans (handles PTMs/atomised residues as multiple spans instead of scalar fallback)
  // and compute per-entity profile/deletion stats once per unique (entity, selCols) in 32-stride L1-hot tiles.
  for (const auto& [c, e] : chainEntity) {
    const rf3_detail::CompactMsa& m = entities[(size_t)e];
    sel.clear();
    selCols.clear();
    int colMax = -1;
    for (int t = 0; t < T; ++t) {
      if (b.seqMask[(size_t)t] > 0 && chainOf[(size_t)t] == c + 1 && !atomised[(size_t)t]) {
        const int col = b.residueIndex[(size_t)t] - 1;
        sel.push_back(t);
        selCols.push_back(col);
        if (col > colMax) colMax = col;
      }
    }
    const int nSel = (int)sel.size();
    if (nSel == 0) continue;

    const int mRows = singleEntity ? m.rows : (nPaired + (int)plan.depth);
    if (m.width <= colMax) {
      const int add = mRows - 1;
      if (add > 0) {
        for (int t : sel) {
          liveCounts[(size_t)t] += add;
          counts[(size_t)t * RESTYPES + MSA_GAP] += add;
        }
      }
      continue;
    }

    std::vector<Rf3Span> spans;
    for (int i = 0; i < nSel; ++i) {
      const int col = selCols[(size_t)i];
      if (col < 0 || col >= m.width) continue;
      const int t = sel[(size_t)i];
      if (!spans.empty() && t == spans.back().t0 + spans.back().len &&
          col == spans.back().c0 + spans.back().len) {
        ++spans.back().len;
      } else {
        spans.push_back({t, col, 1, i});
      }
      ++coveredTokens;
    }
    scatterPlans.push_back({e, spans});

    const EntStatsCache* cached = nullptr;
    for (const auto& sc : statsCache) {
      if (sc.entity == e && sc.nSel == nSel && sc.selCols == selCols) { cached = &sc; break; }
    }
    if (cached) {
      for (int i = 0; i < nSel; ++i) {
        const int t = sel[(size_t)i];
        liveCounts[(size_t)t] += cached->liveRows;
        delSums[(size_t)t] += cached->del64[(size_t)i];
        int* cDst = counts.data() + (size_t)t * RESTYPES;
        const int* cSrc = cached->counts.data() + (size_t)i * RESTYPES;
        for (int k = 0; k < RESTYPES; ++k) cDst[k] += cSrc[k];
      }
      continue;
    }

    std::vector<int32_t> liveSrcRows;
    if (singleEntity) {
      if (mRows > 1) {
        liveSrcRows.resize((size_t)(mRows - 1));
        for (int r = 1; r < mRows; ++r) liveSrcRows[(size_t)(r - 1)] = r;
      }
    } else {
      const auto& colIdx = plan.cols[(size_t)e];
      const auto& keepE = plan.keep[(size_t)e];
      liveSrcRows.reserve((size_t)std::max(0, nPaired - 1) + keepE.size());
      for (int r = 1; r < nPaired; ++r) {
        const int32_t sr = colIdx[(size_t)plan.pairedRows[(size_t)r]];
        if (sr >= 0) liveSrcRows.push_back(sr);
      }
      for (size_t j = 0; j < keepE.size(); ++j) {
        if (nPaired + (int)j < 1) continue;
        const int32_t sr = colIdx[(size_t)keepE[j]];
        if (sr >= 0) liveSrcRows.push_back(sr);
      }
    }
    const int liveRows = (int)liveSrcRows.size();
    localCounts.assign((size_t)nSel * RESTYPES, 0);
    localDel64.assign((size_t)nSel, 0);
    if (liveRows > 0) {
      constexpr int kTile = 64;
      struct StatTile { int c0, len, selOff; };
      std::vector<StatTile> tiles;
      for (const auto& sp : spans) {
        for (int off = 0; off < sp.len; off += kTile)
          tiles.push_back({sp.c0 + off, std::min(kTile, sp.len - off), sp.selOff + off});
      }
      const bool inRange = m.msaInRange;
      const size_t nLive = liveSrcRows.size();
      const size_t mw = (size_t)m.width;
      auto runTiles = [&](size_t tLo, size_t tHi, size_t) {
        for (size_t ti = tLo; ti < tHi; ++ti) {
          const int col0 = tiles[ti].c0, len = tiles[ti].len, sOff = tiles[ti].selOff;
          uint32_t colCnt[kTile][32] = {};
          uint64_t colDel[kTile] = {};
          for (size_t r0 = 0; r0 < nLive; r0 += 255) {
            const size_t rEnd = std::min(nLive, r0 + 255);
            uint8_t tile[kTile][32] = {};
            uint16_t dTile[kTile] = {};
            for (size_t ri = r0; ri < rEnd; ++ri) {
              const size_t mOff = (size_t)liveSrcRows[ri] * mw + (size_t)col0;
              const uint8_t* ms = reinterpret_cast<const uint8_t*>(m.msa.get() + mOff);
              const uint8_t* is = m.ins.get() + mOff;
              uint8_t (*tc)[32] = tile;
              int k = 0;
              if (inRange) {
                for (; k + 4 <= len; k += 4, tc += 4) {
                  ++tc[0][ms[k + 0]]; ++tc[1][ms[k + 1]]; ++tc[2][ms[k + 2]]; ++tc[3][ms[k + 3]];
                  dTile[k + 0] += is[k + 0]; dTile[k + 1] += is[k + 1];
                  dTile[k + 2] += is[k + 2]; dTile[k + 3] += is[k + 3];
                }
                for (; k < len; ++k, ++tc) { ++tc[0][ms[k]]; dTile[k] += is[k]; }
              } else {
                for (; k < len; ++k, ++tc) {
                  ++tc[0][clampRestype((int)(int8_t)ms[k])];
                  dTile[k] += is[k];
                }
              }
            }
            for (int k = 0; k < len; ++k) {
              colDel[k] += dTile[k];
              for (int q = 0; q < RESTYPES; ++q) colCnt[k][q] += tile[k][q];
            }
          }
          for (int k = 0; k < len; ++k) {
            localDel64[(size_t)(sOff + k)] = colDel[k];
            int* dst = localCounts.data() + (size_t)(sOff + k) * RESTYPES;
            for (int q = 0; q < RESTYPES; ++q) dst[q] = (int)colCnt[k][q];
          }
        }
      };
      if (tiles.size() >= 2 && nLive * (size_t)nSel >= (size_t)131072)
        detail::parallelFor(tiles.size(), 1, runTiles);
      else
        runTiles(0, tiles.size(), 0);
      for (int i = 0; i < nSel; ++i) {
        if (selCols[(size_t)i] < 0 || selCols[(size_t)i] >= m.width)
          localCounts[(size_t)i * RESTYPES + MSA_GAP] += liveRows;
      }
    }
    for (int i = 0; i < nSel; ++i) {
      const int t = sel[(size_t)i];
      liveCounts[(size_t)t] += liveRows;
      delSums[(size_t)t] += localDel64[(size_t)i];
      int* cDst = counts.data() + (size_t)t * RESTYPES;
      const int* cSrc = localCounts.data() + (size_t)i * RESTYPES;
      for (int k = 0; k < RESTYPES; ++k) cDst[k] += cSrc[k];
    }
    bool reusedLater = false;
    for (const auto& [c2, e2] : chainEntity) if (c2 > c && e2 == e) { reusedLater = true; break; }
    if (reusedLater) {
      statsCache.push_back({e, nSel, liveRows, selCols, localCounts, localDel64});
    }
  }

  // Single row-outer, chain-inner parallel scatter across all chains (packs directly into RawWords when prepacking).
  if (rows > 0 && T > 0) {
    const bool allCovered = (coveredTokens == T);
#if LF_RF3_X86_AVX2
    const bool useAvx2 = pkDst != nullptr && rf3_detail::rf3HasAvx2();
#endif
    auto packRun = [&](int* dst, const int8_t* mSrc, const uint8_t* iSrc, size_t n, int flags) {
#if LF_RF3_X86_AVX2
      if (useAvx2 && n >= 8) { rf3_detail::packRf3RunAvx2(dst, mSrc, iSrc, n, flags); return; }
#endif
      for (size_t k = 0; k < n; ++k) dst[k] = ((int)(uint8_t)mSrc[k]) | ((int)iSrc[k] << 8) | flags;
    };
    auto fillGap = [&](int* dst, size_t n) {
      constexpr int kGapWord = (int)MSA_GAP | (1 << 16);
#if LF_RF3_X86_AVX2
      if (useAvx2 && n >= 8) { rf3_detail::fillInt32Rf3Avx2(dst, n, kGapWord); return; }
#endif
      std::fill_n(dst, n, kGapWord);
    };
    auto scatterRows = [&](size_t lo, size_t hi, size_t) {
      for (size_t ur = lo; ur < hi; ++ur) {
        const int r = (int)ur;
        const size_t rOff = ur * (size_t)T;
        if (pkDst) {
          int* pkRow = pkDst + rOff;
          if (r == 0) { std::memcpy(pkRow, queryRow.data(), (size_t)T * sizeof(int)); continue; }
          if (!allCovered) std::memcpy(pkRow, baseRow.data(), (size_t)T * sizeof(int));
          for (const auto& cp : scatterPlans) {
            const rf3_detail::CompactMsa& m = entities[(size_t)cp.e];
            int32_t srcRow = -1;
            bool isPairedCell = false;
            if (singleEntity) {
              if (r < m.rows) srcRow = r;
            } else if (r < nPaired) {
              srcRow = plan.cols[(size_t)cp.e][(size_t)plan.pairedRows[(size_t)r]];
              isPairedCell = true;
            } else {
              const size_t j = (size_t)(r - nPaired);
              if (j < plan.keep[(size_t)cp.e].size()) srcRow = plan.cols[(size_t)cp.e][(size_t)plan.keep[(size_t)cp.e][j]];
            }
            if (srcRow < 0) {
              if (allCovered) for (const auto& sp : cp.spans) fillGap(pkRow + sp.t0, (size_t)sp.len);
              continue;
            }
            const size_t mOff = (size_t)srcRow * (size_t)m.width;
            const int8_t* mSrc = m.msa.get() + mOff;
            const uint8_t* iSrc = m.ins.get() + mOff;
            const int flags = (1 << 16) | (isPairedCell ? (1 << 17) : 0);
            for (const auto& sp : cp.spans) packRun(pkRow + sp.t0, mSrc + sp.c0, iSrc + sp.c0, (size_t)sp.len, flags);
          }
          continue;
        }
        if (r == 0) continue;
        int8_t* mDst = b.msa.data() + rOff;
        uint8_t* dDst = b.deletionMatrix.data() + rOff;
        int* pDst = b.msaPaired.data() + rOff;
        for (const auto& cp : scatterPlans) {
          const rf3_detail::CompactMsa& m = entities[(size_t)cp.e];
          int32_t srcRow = -1;
          bool isPairedCell = false;
          if (singleEntity) {
            if (r < m.rows) srcRow = r;
          } else if (r < nPaired) {
            srcRow = plan.cols[(size_t)cp.e][(size_t)plan.pairedRows[(size_t)r]];
            isPairedCell = true;
          } else {
            const size_t j = (size_t)(r - nPaired);
            if (j < plan.keep[(size_t)cp.e].size()) srcRow = plan.cols[(size_t)cp.e][(size_t)plan.keep[(size_t)cp.e][j]];
          }
          if (srcRow < 0) continue;
          const size_t mOff = (size_t)srcRow * (size_t)m.width;
          const int8_t* mSrc = m.msa.get() + mOff;
          const uint8_t* iSrc = m.ins.get() + mOff;
          for (const auto& sp : cp.spans) {
            std::memcpy(mDst + sp.t0, mSrc + sp.c0, (size_t)sp.len);
            std::memcpy(dDst + sp.t0, iSrc + sp.c0, (size_t)sp.len);
            if (isPairedCell) std::fill_n(pDst + sp.t0, sp.len, 1);
          }
        }
      }
    };
    if (totalCells >= (size_t)262144 && rows >= 256)
      detail::parallelFor((size_t)rows, 128, scatterRows);
    else
      scatterRows(0, (size_t)rows, 0);
  }

  for (int t = 0; t < T; ++t) {
    const int live = std::max(liveCounts[(size_t)t], 1);
    const int* col = counts.data() + (size_t)t * RESTYPES;
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = (float)((double)col[k] / live);
    // (atomworks transforms the mean as it does each cell's count - msa.py featurize_msa_like_af3:
    // `ins_mean = transform_ins_counts(ins_mean)`, 2/pi atan(m/3); RF3 reads deletion_mean that way)
    b.deletionMean[(size_t)t] = (float)(2 / 3.141592653589793 * jsmath::atan((double)delSums[(size_t)t] / live / 3));   // (Math.PI, Math.atan)
  }
  b.msaPairedBits = true;
  b.pairedRows = 0;
  return true;
}

}  // namespace lf
