// Which alignment rows a trunk pass reads: AlphaFold 3's per-pass MSA draw, and the slot draw filled per chain over it. The C++ twin of shared/af3/msa-draw.js,
// integer for integer - read its header for why (AF3 shuffles and truncates to num_msa inside every trunk pass, and
// this port drew once for the whole fold) and for the three modes. test/msa-draw.test.js pins the values; af3
// (trunk.cuh drawMsa) and metal/af3 (trunk.mm drawMsa) gather these rows before each pass's MSA embedding.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_MSA_DRAW_X86_AVX2
#define LF_MSA_DRAW_X86_AVX2 0
#elif !defined(LF_MSA_DRAW_X86_AVX2)
#define LF_MSA_DRAW_X86_AVX2 1
#endif
#if LF_MSA_DRAW_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace lf {

inline uint32_t msaMix32(uint32_t x) {      // lowbias32
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}

// a pass's rows: `count` distinct indices of `rows`, ascending (every index when rows <= count)
inline std::vector<int> msaDraw(uint64_t seed, int pass, int rows, int count) {
  if (rows <= 0 || count <= 0) return {};
  std::vector<int> order(rows);
  for (int r = 0; r < rows; ++r) order[r] = r;
  if (rows <= count) return order;
  uint32_t state = msaMix32(msaMix32((uint32_t)seed ^ msaMix32((uint32_t)(seed >> 32))) + (uint32_t)(pass + 1) * 0x9e3779b9u);
  for (int at = 0; at < count; ++at) {
    state += 0x9e3779b9u;
    uint32_t span = (uint32_t)(rows - at);
    int swap = at + (int)(((uint64_t)msaMix32(state) * span) >> 32);
    std::swap(order[at], order[swap]);
  }
  order.resize(count);
  std::sort(order.begin(), order.end());
  return order;
}

inline uint32_t msaSeedKey(uint64_t seed) { return msaMix32((uint32_t)seed ^ msaMix32((uint32_t)(seed >> 32))); }

// protenix's rows for a pass (msa-draw.js msaNativeRows): a count uniform in [1, rows], then that many rows, ascending
// - at most cutoff of them (its sample_cutoff; --max-msa)
inline std::vector<int> msaNativeRows(uint64_t seed, int pass, int rows, int cutoff = INT32_MAX) {
  if (rows <= 0 || cutoff <= 0) return {};
  uint32_t state = msaMix32(msaSeedKey(seed) + (uint32_t)(pass + 1) * 0x9e3779b9u + 0x632be5abu);
  auto next = [&]() { state += 0x9e3779b9u; return msaMix32(state); };
  const int count = std::min(cutoff, 1 + (int)(((uint64_t)next() * (uint32_t)rows) >> 32));
  std::vector<int> order(rows);
  for (int r = 0; r < rows; ++r) order[r] = r;
  for (int at = 0; at < count; ++at) {
    int swap = at + (int)(((uint64_t)next() * (uint32_t)(rows - at)) >> 32);
    std::swap(order[at], order[swap]);
  }
  order.resize(count);
  std::sort(order.begin(), order.end());
  return order;
}

// protenix's MC dropout on the recycled pair's projection (msa-draw.js): whether a seed applies it, a pass's key, the
// keep threshold at a rate, and the element hash a kernel compares with it - (pair row, channel), so nothing overflows
inline bool mcDropoutApplies(uint64_t seed, double odds) {
  if (!(odds > 0.0)) return false;
  if (odds >= 1.0) return true;
  return msaMix32(msaSeedKey(seed) ^ 0x2545f491u) < (uint32_t)std::floor(odds * 4294967296.0);
}
inline uint32_t mcDropoutKey(uint64_t seed, int pass) {
  return msaMix32(msaSeedKey(seed) + (uint32_t)(pass + 1) * 0x9e3779b9u + 0x6d2b79f5u);
}
inline uint32_t mcDropoutThreshold(double rate) {
  if (!(rate > 0.0)) return 0u;
  if (rate >= 1.0) return UINT32_MAX;
  return (uint32_t)std::floor(rate * 4294967296.0);
}

// mode: "pass" (a fresh draw every pass, AF3's), "once" (pass 0's for every pass), "prefix" (the first rows: chai-1),
// "native" (protenix's: msaNativeRows); "slot" draws as "pass" here and is then filled per chain (msaSlotSources)
inline std::vector<int> msaDrawRows(const std::string& mode, uint64_t seed, int pass, int rows, int count) {
  if (mode != "pass" && mode != "once" && mode != "slot" && mode != "prefix" && mode != "native")
    throw std::runtime_error("--msa-draw=" + mode + ": not slot, pass, once, prefix or native");
  if (mode == "native") return msaNativeRows(seed, pass, rows, count);
  if (rows <= 0 || count <= 0) return {};
  if (mode == "prefix" || rows <= count) {
    std::vector<int> v(std::min(rows, count));
    for (int r = 0; r < (int)v.size(); ++r) v[r] = r;
    return v;
  }
  return msaDraw(seed, mode == "once" ? 0 : pass, rows, count);
}

// The pool as an input carries it: `batch.msaPacked`, an int32 a cell (code | deletion << 8 | mask << 16 -
// shared/af3/msa-draw.js packMsa - and, where the input says batch.msaPairedBits, paired << 17: Boltz-2's per-cell
// msa_paired, boltz_pool.h), or an older input's three entries. A trunk widens only the rows a pass reads.
struct MsaPoolView {
  const int32_t* packed = nullptr;                             // batch.msaPacked, or
  const int32_t* codes = nullptr; const float* deletion = nullptr; const float* mask = nullptr;   // the three entries
};
inline void unpackMsaRow(const MsaPoolView& pool, size_t row, size_t n, int* codes, float* deletion, float* mask,
                         int* paired = nullptr) {
  const size_t at = row * n;
  if (pool.packed) {
    for (size_t k = 0; k < n; ++k) {
      const int32_t v = pool.packed[at + k];
      codes[k] = (int8_t)(v & 0xff); deletion[k] = (float)((v >> 8) & 0xff); mask[k] = (float)((v >> 16) & 1);
      if (paired) paired[k] = (v >> 17) & 1;
    }
    return;
  }
  for (size_t k = 0; k < n; ++k) { codes[k] = pool.codes[at + k]; deletion[k] = pool.deletion[at + k]; mask[k] = pool.mask[at + k]; }
  if (paired) std::fill(paired, paired + n, 0);
}


// 🔴 THE SLOT DRAW, EVERY FOLD'S DEFAULT (msa-draw.js msaSlotSources is the twin): the alignment merged per chain AT
// DRAW TIME, not before it. A pass draws its rows as above (chai-1: its prefix), then every chain whose part of a
// drawn row holds no residue - a gap row for that chain, as an unpaired row of another chain is - takes that part
// from one of the chain's OWN rows that has residues there and that the pass did not draw, in a fresh order every
// pass (chai-1, which never shuffles: file order). A paired row stays whole; only gaps are filled, the query row
// never. Why: AF3's featuriser stacks every chain's unpaired rows into one pool before any draw, so a chain with 13
// homologs beside chains with 10-14k (CASP17's 9oef/9oeg antigen) is in ~1 of a pass's 1,024 rows, and every model
// of the lineage - AlphaFold 3 itself included - docks it at DockQ ~0.03; drawn per chain it is in every pass, and
// the antigen interface goes to 0.5-0.7. Boltz-2's own featuriser fills a paired row's missing chain the same way,
// once (construct_paired_msa). Protenix keeps its own draw (msaNativeRows).
//
// chainOf: each token's chain, 0..chains-1 (msaChainIndex). A cell holds a residue where its mask is on and its code
// is neither the gap (21) nor 31 (the no-residue code).
inline int msaChainIndex(const int* asymId, size_t n, std::vector<int>& chainOf) {
  std::vector<int> seen;
  chainOf.resize(n);
  int prevAsym = 0, prevIdx = -1;
  for (size_t k = 0; k < n; ++k) {
    const int aid = asymId[k];
    if (prevIdx >= 0 && aid == prevAsym) { chainOf[k] = prevIdx; continue; }
    int at = (int)(std::find(seen.begin(), seen.end(), aid) - seen.begin());
    if (at == (int)seen.size()) seen.push_back(aid);
    chainOf[k] = at;
    prevAsym = aid;
    prevIdx = at;
  }
  return (int)seen.size();
}

namespace msa_draw_detail {

#if LF_MSA_DRAW_X86_AVX2
inline bool hasAvx2() noexcept { return lf::detail::hasAvx2(); }

__attribute__((target("avx2")))
inline bool packedSpanHasResidueAvx2(const int32_t* p, size_t len) {
  const __m256i vMaskBit = _mm256_set1_epi32(1 << 16);
  const __m256i vByteMask = _mm256_set1_epi32(0xff);
  const __m256i vGap21 = _mm256_set1_epi32(21);
  const __m256i vGap31 = _mm256_set1_epi32(31);
  size_t k = 0;
  for (; k + 8 <= len; k += 8) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + k));
    const __m256i masked = _mm256_cmpeq_epi32(_mm256_and_si256(v, vMaskBit), vMaskBit);
    const __m256i code = _mm256_and_si256(v, vByteMask);
    const __m256i isGap = _mm256_or_si256(_mm256_cmpeq_epi32(code, vGap21), _mm256_cmpeq_epi32(code, vGap31));
    const __m256i live = _mm256_andnot_si256(isGap, masked);
    if (!_mm256_testz_si256(live, live)) return true;
  }
  for (; k < len; ++k) {
    const int32_t v = p[k];
    if (((v >> 16) & 1) != 0) {
      const int8_t c = (int8_t)(v & 0xff);
      if (c != 21 && c != 31) return true;
    }
  }
  return false;
}
#endif

inline bool packedSpanHasResidueScalar(const int32_t* p, size_t len) {
  // Fast unrolled check: hits on k==0 for populated chains, streams 4 int32s/iter for gap chains.
  size_t k = 0;
  if (len > 0) {
    const int32_t v0 = p[0];
    if (((v0 >> 16) & 1) != 0) {
      const int8_t c0 = (int8_t)(v0 & 0xff);
      if (c0 != 21 && c0 != 31) return true;
    }
    k = 1;
  }
  for (; k + 4 <= len; k += 4) {
    const int32_t a = p[k], b = p[k + 1], c = p[k + 2], d = p[k + 3];
    const int32_t ba = a & 0xff, bb = b & 0xff, bc = c & 0xff, bd = d & 0xff;
    if ((((a >> 16) & 1) && ba != 21 && ba != 31) ||
        (((b >> 16) & 1) && bb != 21 && bb != 31) ||
        (((c >> 16) & 1) && bc != 21 && bc != 31) ||
        (((d >> 16) & 1) && bd != 21 && bd != 31)) {
      return true;
    }
  }
  for (; k < len; ++k) {
    const int32_t v = p[k];
    if (((v >> 16) & 1) != 0) {
      const int8_t c = (int8_t)(v & 0xff);
      if (c != 21 && c != 31) return true;
    }
  }
  return false;
}

}  // namespace msa_draw_detail

// which pool rows hold a residue in which chain: rows x chains, once a fold
inline std::vector<uint8_t> msaChainOccupancy(const MsaPoolView& pool, int rows, size_t n, const std::vector<int>& chainOf,
                                              int chains) {
  if (rows <= 0 || n == 0 || chains <= 0) return {};
  std::vector<uint8_t> occ((size_t)rows * (size_t)chains, 0);
  struct Span { int chain; size_t beg, len; };
  std::vector<Span> spans;
  spans.reserve((size_t)chains + 4);
  for (size_t i = 0; i < n;) {
    const int c = chainOf[i];
    size_t j = i + 1;
    while (j < n && chainOf[j] == c) ++j;
    spans.push_back({c, i, j - i});
    i = j;
  }
  const size_t nSpans = spans.size();
  const Span* sp = spans.data();
  if (pool.packed) {
#if LF_MSA_DRAW_X86_AVX2
    const bool useAvx2 = msa_draw_detail::hasAvx2();
#endif
    const int32_t* const base = pool.packed;
    for (int r = 0; r < rows; ++r) {
      const int32_t* const rowPtr = base + (size_t)r * n;
      uint8_t* const occRow = occ.data() + (size_t)r * (size_t)chains;
      for (size_t s = 0; s < nSpans; ++s) {
        const int c = sp[s].chain;
        if (occRow[c]) continue;
        const int32_t* const p = rowPtr + sp[s].beg;
        const size_t len = sp[s].len;
        // Quick 1-cell probe catches active chains in O(1) before SIMD setup.
        const int32_t v0 = p[0];
        if (((v0 >> 16) & 1) != 0 && (v0 & 0xff) != 21 && (v0 & 0xff) != 31) {
          occRow[c] = 1;
          continue;
        }
        if (len == 1) continue;
        bool hit = false;
#if LF_MSA_DRAW_X86_AVX2
        if (useAvx2 && len >= 16) hit = msa_draw_detail::packedSpanHasResidueAvx2(p + 1, len - 1);
        else
#endif
          hit = msa_draw_detail::packedSpanHasResidueScalar(p + 1, len - 1);
        if (hit) occRow[c] = 1;
      }
    }
    return occ;
  }
  const int32_t* const cBase = pool.codes;
  const float* const mBase = pool.mask;
  for (int r = 0; r < rows; ++r) {
    const int32_t* const cRow = cBase + (size_t)r * n;
    const float* const mRow = mBase + (size_t)r * n;
    uint8_t* const occRow = occ.data() + (size_t)r * (size_t)chains;
    for (size_t s = 0; s < nSpans; ++s) {
      const int c = sp[s].chain;
      if (occRow[c]) continue;
      const size_t beg = sp[s].beg, end = beg + sp[s].len;
      for (size_t k = beg; k < end; ++k) {
        if (mRow[k] > 0 && cRow[k] != 21 && cRow[k] != 31) { occRow[c] = 1; break; }
      }
    }
  }
  return occ;
}
// for each drawn row k and chain c, the pool row chain c's part of row k is read from (chosen[k] where it already
// holds the chain, or no donor is left); shuffle: a fresh donor order each pass (false for chai-1)
inline std::vector<int> msaSlotSources(const std::vector<int>& chosen, const std::vector<uint8_t>& occ, int rows, int chains,
                                       uint64_t seed, int pass, bool shuffle) {
  const int S = (int)chosen.size();
  if (chains <= 0 || S == 0) return {};
  std::vector<int> src((size_t)S * (size_t)chains);
  for (int k = 0; k < S; ++k) {
    int* rowDst = src.data() + (size_t)k * (size_t)chains;
    const int ch = chosen[(size_t)k];
    for (int c = 0; c < chains; ++c) rowDst[c] = ch;
  }
  if (rows <= 1) return src;
  const size_t nCh = (size_t)chains;
  if ((size_t)rows > occ.size() / nCh) return src;
  const uint8_t* const occPtr = occ.data();
  std::vector<int> need(nCh, 0);
  bool anyNeed = false;
  for (int k = 0; k < S; ++k) {
    const int ch = chosen[(size_t)k];
    if (ch <= 0 || ch >= rows) continue;
    const uint8_t* const rowOcc = occPtr + (size_t)ch * nCh;
    for (int c = 0; c < chains; ++c) {
      if (!rowOcc[(size_t)c]) { ++need[(size_t)c]; anyNeed = true; }
    }
  }
  if (!anyNeed) return src;
  std::vector<uint8_t> picked((size_t)rows, 0);
  for (int r : chosen) if (r >= 0 && r < rows) picked[(size_t)r] = 1;
  std::vector<int> donors;
  donors.reserve(shuffle ? (size_t)rows : std::min((size_t)rows, (size_t)S));
  const uint32_t seedBase = msaSeedKey(seed) + (uint32_t)(pass + 1) * 0x9e3779b9u;
  for (int c = 0; c < chains; ++c) {
    const size_t want = (size_t)need[(size_t)c];
    if (want == 0) continue;
    donors.clear();
    const uint8_t* oCol = occPtr + (size_t)c;
    if (!shuffle) {
      for (int r = 1; r < rows; ++r) {
        if (!picked[(size_t)r] && oCol[(size_t)r * nCh]) {
          donors.push_back(r);
          if (donors.size() == want) break;
        }
      }
    } else {
      for (int r = 1; r < rows; ++r) if (!picked[(size_t)r] && oCol[(size_t)r * nCh]) donors.push_back(r);
    }
    if (donors.empty()) continue;
    const size_t dn = donors.size();
    if (shuffle) {
      uint32_t state = msaMix32(seedBase + (uint32_t)(c + 1) * 0x85ebca6bu);
      const size_t stop = std::min(want, dn - 1);
      for (size_t a = 0; a < stop; ++a) {
        state += 0x9e3779b9u;
        const size_t b = a + (size_t)(((uint64_t)msaMix32(state) * (uint32_t)(dn - a)) >> 32);
        std::swap(donors[a], donors[b]);
      }
    }
    size_t d = 0;
    for (int k = 0; k < S && d < dn; ++k) {
      const int ch = chosen[(size_t)k];
      if (ch > 0 && ch < rows && !occPtr[(size_t)ch * nCh + (size_t)c]) src[(size_t)k * nCh + (size_t)c] = donors[d++];
    }
  }
  return src;
}
// drawn row k widened: chosen[k], with each chain's cells from that chain's source (msaSlotSources)
// (paired: a filled chain's cells are filler, never a pairing - 0, as Boltz-2 marks a paired row's filled chain)
inline void unpackSlotRow(const MsaPoolView& pool, int row, const int* src, const std::vector<int>& chainOf, int chains,
                          size_t n, int* codes, float* deletion, float* mask, int* tc, float* td, float* tm,
                          int* paired = nullptr) {
  (void)chains; (void)tc; (void)td; (void)tm;
  const int* const co = chainOf.data();
  if (pool.packed) {
    const int32_t* const base = pool.packed;
    for (size_t i = 0; i < n;) {
      const int c = co[i];
      size_t j = i + 1;
      while (j < n && co[j] == c) ++j;
      const int sr = src[c];
      const int32_t* const pRow = base + (size_t)sr * n;
      if (!paired) {
        for (size_t k = i; k < j; ++k) {
          const int32_t v = pRow[k];
          codes[k] = (int8_t)(v & 0xff);
          deletion[k] = (float)((v >> 8) & 0xff);
          mask[k] = (float)((v >> 16) & 1);
        }
      } else if (sr == row) {
        for (size_t k = i; k < j; ++k) {
          const int32_t v = pRow[k];
          codes[k] = (int8_t)(v & 0xff);
          deletion[k] = (float)((v >> 8) & 0xff);
          mask[k] = (float)((v >> 16) & 1);
          paired[k] = (v >> 17) & 1;
        }
      } else {
        for (size_t k = i; k < j; ++k) {
          const int32_t v = pRow[k];
          codes[k] = (int8_t)(v & 0xff);
          deletion[k] = (float)((v >> 8) & 0xff);
          mask[k] = (float)((v >> 16) & 1);
          paired[k] = 0;
        }
      }
      i = j;
    }
    return;
  }
  for (size_t i = 0; i < n;) {
    const int c = co[i];
    size_t j = i + 1;
    while (j < n && co[j] == c) ++j;
    const size_t sr = (size_t)src[c];
    const size_t at = sr * n + i;
    const size_t cnt = j - i;
    std::memcpy(codes + i, pool.codes + at, cnt * sizeof(int));
    std::memcpy(deletion + i, pool.deletion + at, cnt * sizeof(float));
    std::memcpy(mask + i, pool.mask + at, cnt * sizeof(float));
    if (paired) std::memset(paired + i, 0, cnt * sizeof(int));
    i = j;
  }
}

}  // namespace lf
