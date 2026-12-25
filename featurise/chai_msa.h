// chai-1's MSA inputs where AlphaFold 3's differ, once there is an alignment: shared/af3/featurise/chai-msa.js, whose
// header says what and why (af3-any-model 1f9b3cf _chai_msa; a query-only alignment is none, ColabFold ebbd90d).
// test:featurise holds the two to the same bytes.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "featurise.h"
#include "chai_pool.h"

namespace lf {

struct ChaiRow { std::vector<int> tokens, deletions; };

namespace chai_detail {

inline const std::array<int8_t, 256>& chaiAaLut() {
  static const std::array<int8_t, 256> LUT = [] {
    std::array<int8_t, 256> t; t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[c] = 20;
    const char* PROTEIN = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) t[(unsigned char)PROTEIN[i]] = (int8_t)i;
    t[(unsigned char)'-'] = (int8_t)MSA_GAP;
    return t;
  }();
  return LUT;
}

#if LF_CHAI_X86_AVX2
__attribute__((target("avx2")))
inline void chaiTokeniseExactBytesAvx2(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  const int8_t* LUT = chaiAaLut().data();
  // Mapping for 'A'..'Z' (offset 0..25): ARNDCQEGHILKMFPSTWYV -> 0..19, B/J/O/U/X/Z -> 20.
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
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m256i vZero = _mm256_setzero_si256();
  size_t out = 0;
  int lower = 0;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(row.data());
  const unsigned char* const end = p + row.size();
  while (p < end) {
    if (lower == 0 && (size_t)(end - p) >= 32 && out + 32 <= width) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
      const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
      const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
      if (_mm256_movemask_epi8(_mm256_or_si256(isUp, isDash)) == -1) {
        const __m256i idx = _mm256_sub_epi8(v, vA);
        const __m256i isHi = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8(15));
        const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
        const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
        const __m256i aaRes = _mm256_blendv_epi8(loRes, hiRes, isHi);
        const __m256i res = _mm256_blendv_epi8(aaRes, vGap, isDash);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(tokOut + out), res);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(delOut + out), vZero);
        p += 32;
        out += 32;
        continue;
      }
    }
    const unsigned char ch = *p++;
    const int8_t code = LUT[ch];
    if (code >= 0) {
      if (out >= width) return;
      tokOut[out] = (uint8_t)code;
      delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
      ++out;
      lower = 0;
    } else {
      lower += (unsigned)(ch - (unsigned char)'a') < 26u ? 1 : 0;
    }
  }
  if (out < width) {
    std::memset(tokOut + out, MSA_GAP, width - out);
    std::memset(delOut + out, 0, width - out);
  }
}
#endif

// Tokenise directly into caller-provided uint8_t buffers of length `width` (padded with MSA_GAP / 0).
inline void chaiTokeniseExactBytes(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
#if LF_CHAI_X86_AVX2
  if (width >= 32 && row.size() >= 32 && chaiHasAvx2()) {
    chaiTokeniseExactBytesAvx2(row, width, tokOut, delOut);
    return;
  }
#endif
  const int8_t* LUT = chaiAaLut().data();
  size_t out = 0;
  int lower = 0;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(row.data());
  const unsigned char* end = p + row.size();
  while (p < end) {
    const unsigned char ch = *p++;
    const int8_t code = LUT[ch];
    if (code >= 0) {
      if (out >= width) return;
      tokOut[out] = (uint8_t)code;
      delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
      ++out;
      lower = 0;
    } else {
      lower += (unsigned)(ch - (unsigned char)'a') < 26u ? 1 : 0;
    }
  }
  if (out < width) {
    std::memset(tokOut + out, MSA_GAP, width - out);
    std::memset(delOut + out, 0, width - out);
  }
}

inline void chaiTokeniseBytes(std::string_view row, long width, std::vector<uint8_t>& tokOut, std::vector<uint8_t>& delOut) {
  const auto& LUT = chaiAaLut();
  tokOut.clear();
  delOut.clear();
  const size_t hint = width >= 0 ? (size_t)width : row.size();
  tokOut.reserve(hint);
  delOut.reserve(hint);
  int lower = 0;
  for (unsigned char ch : row) {
    const int8_t code = LUT[ch];
    if (code >= 0) {
      if (width >= 0 && (long)tokOut.size() >= width) break;
      tokOut.push_back((uint8_t)code);
      delOut.push_back((uint8_t)(lower > 255 ? 255 : lower));
      lower = 0;
    } else if (ch >= 'a' && ch <= 'z') {
      ++lower;
    }
  }
  if (width >= 0 && (long)tokOut.size() < width) {
    const size_t pad = (size_t)width - tokOut.size();
    tokOut.insert(tokOut.end(), pad, (uint8_t)MSA_GAP);
    delOut.insert(delOut.end(), pad, (uint8_t)0);
  }
}

}  // namespace chai_detail

// chai's a3m tokeniser over one row (width < 0: every column)
inline ChaiRow chaiTokenise(std::string_view row, long width = -1) {
  const auto& LUT = chai_detail::chaiAaLut();
  ChaiRow out;
  const size_t hint = width >= 0 ? (size_t)width : row.size();
  out.tokens.reserve(hint);
  out.deletions.reserve(hint);
  int lower = 0;
  for (unsigned char ch : row) {
    const int8_t code = LUT[ch];
    if (code >= 0) {
      if (width >= 0 && (long)out.tokens.size() >= width) break;
      out.tokens.push_back((int)code);
      out.deletions.push_back(std::min(lower, 255));
      lower = 0;
    } else if (ch >= 'a' && ch <= 'z') {
      ++lower;
    }
  }
  while (width >= 0 && (long)out.tokens.size() < width) { out.tokens.push_back(MSA_GAP); out.deletions.push_back(0); }
  return out;
}

inline std::vector<std::string> chaiRecords(const std::string& text) {
  std::vector<std::string> out;
  bool open = false;
  std::string current;
  size_t at = 0;
  while (at <= text.size()) {
    size_t end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    std::string line = text.substr(at, end - at);
    size_t a = line.find_first_not_of(" \t\r\f\v"), z = line.find_last_not_of(" \t\r\f\v");
    line = a == std::string::npos ? "" : line.substr(a, z - a + 1);
    if (!line.empty() && line[0] == '>') { if (open) out.push_back(current); current.clear(); open = true; }
    else { open = true; current += line; }
    at = end + 1;
  }
  if (open) out.push_back(current);
  std::vector<std::string> kept;
  for (auto& r : out) if (!r.empty()) kept.push_back(r);
  return kept;
}

// an A3M's records with their headers (chai-msa.js headedRecords)
struct HeadedRecord { std::string header, row; };
inline std::vector<HeadedRecord> chaiHeadedRecords(const std::string& text) {
  std::vector<HeadedRecord> out;
  bool open = false;
  HeadedRecord current;
  size_t at = 0;
  while (at <= text.size()) {
    size_t end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    std::string line = text.substr(at, end - at);
    size_t a = line.find_first_not_of(" \t\r\f\v"), z = line.find_last_not_of(" \t\r\f\v");
    line = a == std::string::npos ? "" : line.substr(a, z - a + 1);
    if (!line.empty() && line[0] == '>') { if (open) out.push_back(current); current = {line.substr(1), ""}; open = true; }
    else { open = true; current.row += line; }
    at = end + 1;
  }
  if (open) out.push_back(current);
  std::vector<HeadedRecord> kept;
  for (auto& r : out) if (!r.row.empty()) kept.push_back(r);
  return kept;
}
// chain `chain`'s (1-based) own header out of a merged one (chai-msa.js chainHeader)
// (ColabFold joins a paired row's headers with tabs, DUMMY for a chain with no hit; its hits share one database)
// header.split(/ (?=\d+:)/): a piece starts at the beginning or after a space followed by digits and a colon
inline std::string chaiChainHeader(const std::string& header, int chain) {
  const std::string want = std::to_string(chain) + ":";
  return std::string(chai_detail::chaiChainHeaderView(header, want));
}

struct ChaiChain { std::string sequence, kind; };

// false, the batch untouched, where no chain has a row but its own query. `tables` holds each chain's chai-lab
// table (chai_pool.h: chaiA3mTable or chaiServerTable over its own alignment), empty for a chain with none; the
// batch's MSA is replaced by chai-lab's joined rows, every cell with its database (msaSource) and IsPairedMSA
// (msaPaired), and the profile and deletion mean are over each chain's own rows after the quota, deduplicated
inline bool applyChaiMsa(Batch& b, const std::vector<ChaiChain>& chains,
                         const std::vector<std::vector<ChaiTableRow>>& tables, bool coversNucleic) {
  const int tokens = b.tokens;
  const size_t nChains = chains.size();
  chai_detail::FlatStrViewIntMap keyIds;
  std::vector<chai_detail::ChaiCompactContext> contexts(nChains);
  std::vector<std::vector<int>> tokenOf(nChains);
  std::vector<uint8_t> alignedFlag(nChains, 0);
  std::vector<size_t> alignedChains;
  size_t totalTableRows = 0;
  for (size_t c = 0; c < nChains; ++c) {
    for (int t = 0; t < tokens; ++t) if (b.asymId[t] == (int)c + 1) tokenOf[c].push_back(t);
    contexts[c].width = (int)tokenOf[c].size();
    const bool aligned = chains[c].kind == "protein" && c < tables.size() && !tables[c].empty()
                         && (coversNucleic || chains[c].kind == "protein");
    if (aligned) {
      alignedFlag[c] = 1;
      alignedChains.push_back(c);
      totalTableRows += tables[c].size();
    }
  }
  std::vector<std::vector<long>> orders(nChains);
  if (alignedChains.size() >= 2 && totalTableRows >= 4096) {
    detail::parallelFor(alignedChains.size(), 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t idx = lo; idx < hi; ++idx) {
        const size_t c = alignedChains[idx];
        orders[c] = chai_detail::chaiParseIndices(tables[c]);
      }
    });
  } else {
    for (size_t c : alignedChains) orders[c] = chai_detail::chaiParseIndices(tables[c]);
  }

  std::vector<uint8_t> queryTok, queryDel, scratchTok, scratchDel;
  bool any = false;
  for (size_t c = 0; c < nChains; ++c) {
    chai_detail::ChaiCompactContext& m = contexts[c];
    if (alignedFlag[c]) {
      const auto& tbl = tables[c];
      const auto& order = orders[c];
      const size_t seqLen = chains[c].sequence.size();
      m.depth = (int)order.size();
      const size_t cells = (size_t)m.depth * (size_t)m.width;
      if (cells > 0) {
        // Uninitialized alloc: every byte is written below before any read (parallel first-touch).
        m.tokens.reset(new uint8_t[cells]);
        m.deletions.reset(new uint8_t[cells]);
      }
      m.rowKey.resize((size_t)m.depth);
      m.rowSource.resize((size_t)m.depth);
      for (int r = 0; r < m.depth; ++r) {
        const ChaiTableRow& tr = tbl[(size_t)order[(size_t)r]];
        m.rowKey[(size_t)r] = tr.key.empty() ? -1 : keyIds.getOrInsert(tr.key, (int)keyIds.count);
      }

      chai_detail::chaiTokeniseBytes(chains[c].sequence, -1, queryTok, queryDel);
      const bool querySameLen = queryTok.size() == seqLen;

      bool identityCols = (m.width == (int)seqLen);
      for (int k = 0; identityCols && k < m.width; ++k) {
        if (b.residueIndex[tokenOf[c][k]] - 1 != k) identityCols = false;
      }

      std::atomic<uint8_t> anyFound{any ? (uint8_t)1 : (uint8_t)0};
      const bool usePar = cells >= (size_t)262144 && m.depth >= 256;
      if (identityCols) {
        const size_t w = (size_t)m.width;
        uint8_t* tokBase = m.tokens.get();
        uint8_t* delBase = m.deletions.get();
        auto tokRange = [&](size_t lo, size_t hi, size_t) {
          bool localAny = anyFound.load(std::memory_order_relaxed) != 0;
          for (size_t ru = lo; ru < hi; ++ru) {
            const ChaiTableRow& tr = tbl[(size_t)order[ru]];
            uint8_t* tDst = tokBase ? (tokBase + ru * w) : nullptr;
            uint8_t* dDst = delBase ? (delBase + ru * w) : nullptr;
            chai_detail::chaiTokeniseExactBytes(tr.seq, w, tDst, dDst);
            if (!localAny && (!querySameLen || (w > 0 && std::memcmp(tDst, queryTok.data(), w) != 0))) {
              localAny = true;
              anyFound.store(1, std::memory_order_relaxed);
            }
            m.rowSource[ru] = (uint8_t)chaiSourceInt(tr.source);
          }
        };
        if (usePar) detail::parallelFor((size_t)m.depth, 128, tokRange);
        else tokRange(0, (size_t)m.depth, 0);
      } else {
        uint8_t* tokBase = m.tokens.get();
        uint8_t* delBase = m.deletions.get();
        auto tokRange = [&](size_t lo, size_t hi, size_t) {
          std::vector<uint8_t> wTok, wDel;
          bool localAny = anyFound.load(std::memory_order_relaxed) != 0;
          for (size_t ru = lo; ru < hi; ++ru) {
            const ChaiTableRow& tr = tbl[(size_t)order[ru]];
            chai_detail::chaiTokeniseBytes(tr.seq, (long)seqLen, wTok, wDel);
            if (!localAny && (wTok.size() != queryTok.size() ||
                              (!wTok.empty() && std::memcmp(wTok.data(), queryTok.data(), wTok.size()) != 0))) {
              localAny = true;
              anyFound.store(1, std::memory_order_relaxed);
            }
            m.rowSource[ru] = (uint8_t)chaiSourceInt(tr.source);
            const int rowLen = (int)wTok.size();
            const size_t base = ru * (size_t)m.width;
            for (int k = 0; k < m.width; ++k) {
              const int col = std::min(b.residueIndex[tokenOf[c][k]] - 1, rowLen - 1);
              tokBase[base + (size_t)k] = col >= 0 ? wTok[(size_t)col] : (uint8_t)MSA_GAP;
              delBase[base + (size_t)k] = col >= 0 ? wDel[(size_t)col] : (uint8_t)0;
            }
          }
        };
        if (usePar) detail::parallelFor((size_t)m.depth, 128, tokRange);
        else tokRange(0, (size_t)m.depth, 0);
      }
      if (anyFound.load(std::memory_order_relaxed)) any = true;
    } else {
      // chai's single-sequence context: the sequence string (one letter a residue, modified or not) through the PROTEIN
      // a3m tokeniser - a DNA A/C/G/T reads ALA/CYS/GLY/THR - as the query row, the query's database
      chai_detail::chaiTokeniseBytes(chains[c].sequence, -1, scratchTok, scratchDel);
      m.depth = 1;
      if (m.width > 0) {
        m.tokens.reset(new uint8_t[(size_t)m.width]);
        m.deletions.reset(new uint8_t[(size_t)m.width]);
      }
      m.rowKey.assign(1, -1);
      m.rowSource.assign(1, (uint8_t)chaiSourceInt("query"));
      const int rowLen = (int)scratchTok.size();
      uint8_t* tokBase = m.tokens.get();
      uint8_t* delBase = m.deletions.get();
      for (int k = 0; k < m.width; ++k) {
        const int col = std::min(b.residueIndex[tokenOf[c][k]] - 1, rowLen - 1);
        tokBase[(size_t)k] = col >= 0 ? scratchTok[(size_t)col] : (uint8_t)MSA_GAP;
        delBase[(size_t)k] = col >= 0 ? scratchDel[(size_t)col] : (uint8_t)0;
      }
    }
  }
  if (!any) return false;
  // a ligand chain's own context, as chai-lab's get_msa_contexts_for_seq builds one for any chain that is not a
  // protein with an MSA (MSAContext.create_single_seq): one query row, UNK, live - joined and deduplicated with the
  // rest, so the query row is live on its tokens and a hit equal to the query on the protein columns is kept
  // (30zq's alignment carries its own query as a hit: 9,991 rows with the ligands, 9,990 without)
  {
    std::map<int, std::vector<int>> ligandTokens;
    for (int t = 0; t < tokens; ++t)
      if (t < (int)b.isLigand.size() && b.isLigand[t] && b.seqMask[t]) ligandTokens[b.asymId[t]].push_back(t);
    for (auto& [asym, ts] : ligandTokens) {
      chai_detail::ChaiCompactContext m;
      m.depth = 1; m.width = (int)ts.size();
      if (!ts.empty()) {
        m.tokens.reset(new uint8_t[ts.size()]);
        m.deletions.reset(new uint8_t[ts.size()]);
        std::memset(m.tokens.get(), 20, ts.size());
        std::memset(m.deletions.get(), 0, ts.size());
      }
      m.rowKey.assign(1, -1);
      m.rowSource.assign(1, (uint8_t)chaiSourceInt("query"));
      contexts.push_back(std::move(m));
      tokenOf.push_back(ts);
    }
  }
  chai_detail::chaiJoinIntoBatch(b, contexts, tokenOf, tokens);
  b.pairedRows = 0;
  // the profile and deletion mean: each chain's own rows, deduplicated, counted in chai's uint8 (a count wraps at
  // 256 before it is normalised by their sum: MSAProfileGenerator's scatter_add), the mean over the same rows
  std::vector<int> counts;
  std::vector<int64_t> deletions;
  std::vector<int> kept;
  chai_detail::FlatByteRowSet seen;
  for (size_t c = 0; c < nChains; ++c) {
    const chai_detail::ChaiCompactContext& m = contexts[c];
    if (!m.width) continue;
    const uint8_t* tokBase = m.tokens.get();
    const uint8_t* delBase = m.deletions.get();
    seen.init(tokBase, (size_t)m.width, (size_t)m.depth);
    kept.clear();
    kept.reserve((size_t)m.depth);
    if ((size_t)m.depth * (size_t)m.width >= (size_t)262144 && m.depth >= 256) {
      std::vector<uint64_t> rowHashes((size_t)m.depth);
      detail::parallelFor((size_t)m.depth, 128, [&](size_t lo, size_t hi, size_t) {
        for (size_t r = lo; r < hi; ++r) {
          rowHashes[r] = chai_detail::hashBytes(tokBase + r * (size_t)m.width, (size_t)m.width);
        }
      });
      for (int r = 0; r < m.depth; ++r) {
        if (seen.insertWithHash(r, rowHashes[(size_t)r])) kept.push_back(r);
      }
    } else {
      for (int r = 0; r < m.depth; ++r) {
        if (seen.insert(r)) kept.push_back(r);
      }
    }
    const double nKept = (double)kept.size();
    const size_t work = kept.size() * (size_t)m.width;
    if (work >= (size_t)262144 && m.width >= 64) {
      constexpr int TILE = 64;
      const size_t nTiles = ((size_t)m.width + TILE - 1) / TILE;
      const int* tokMap = tokenOf[c].data();
      const int* keptPtr = kept.data();
      const size_t nKeptSz = kept.size();
      const size_t w = (size_t)m.width;
      detail::parallelFor(nTiles, 1, [&](size_t tLo, size_t tHi, size_t) {
        // Chai-1 wraps counts mod 256 (MSAProfileGenerator scatter_add in uint8); 2 KB tile stays hot in L1.
        uint8_t tileCounts[TILE * RESTYPES];
        int64_t tileDel[TILE];
        for (size_t ti = tLo; ti < tHi; ++ti) {
          const int k0 = (int)(ti * TILE);
          const int k1 = std::min(m.width, k0 + TILE);
          const int len = k1 - k0;
          std::memset(tileCounts, 0, (size_t)len * RESTYPES * sizeof(uint8_t));
          std::memset(tileDel, 0, (size_t)len * sizeof(int64_t));
          for (size_t ri = 0; ri < nKeptSz; ++ri) {
            const size_t rowOff = (size_t)keptPtr[ri] * w + (size_t)k0;
            const uint8_t* tRow = tokBase + rowOff;
            const uint8_t* dRow = delBase + rowOff;
            for (int kk = 0; kk < len; ++kk) {
              const int v = (int)tRow[kk];
              if (v < RESTYPES) ++tileCounts[(size_t)kk * RESTYPES + (size_t)v];
              tileDel[kk] += (int64_t)dRow[kk];
            }
          }
          for (int kk = 0; kk < len; ++kk) {
            const uint8_t* col = tileCounts + (size_t)kk * RESTYPES;
            long total = 0;
            for (int q = 0; q < RESTYPES; ++q) total += (long)col[q];
            const int t = tokMap[k0 + kk];
            const double denom = (double)std::max(total, 1L);
            float* pDst = b.profile.data() + (size_t)t * RESTYPES;
            for (int q = 0; q < RESTYPES; ++q) pDst[q] = (float)((double)col[q] / denom);
            b.deletionMean[t] = (float)((double)tileDel[kk] / nKept);
          }
        }
      });
    } else {
      counts.assign((size_t)m.width * RESTYPES, 0);
      deletions.assign((size_t)m.width, 0);
      for (int r : kept) {
        const uint8_t* tRow = tokBase + (size_t)r * (size_t)m.width;
        const uint8_t* dRow = delBase + (size_t)r * (size_t)m.width;
        for (int k = 0; k < m.width; ++k) {
          const int v = (int)tRow[k];
          if (v < RESTYPES) counts[(size_t)k * RESTYPES + v] += 1;
          deletions[(size_t)k] += (int64_t)dRow[k];
        }
      }
      for (int k = 0; k < m.width; ++k) {
        int* col = counts.data() + (size_t)k * RESTYPES;
        long total = 0;
        for (int q = 0; q < RESTYPES; ++q) { col[q] %= 256; total += col[q]; }
        const int t = tokenOf[c][k];
        const double denom = (double)std::max(total, 1L);
        float* pDst = b.profile.data() + (size_t)t * RESTYPES;
        for (int q = 0; q < RESTYPES; ++q) pDst[q] = (float)((double)col[q] / denom);
        b.deletionMean[t] = (float)((double)deletions[(size_t)k] / nKept);
      }
    }
  }
  // a ligand token: UNK in the query row, masked padding in the others, UNK's profile (chai-msa.js)
  for (int t = 0; t < tokens; ++t) {
    if (t >= (int)b.isLigand.size() || !b.isLigand[t] || !b.seqMask[t]) continue;
    b.msa[t] = 20;
    for (int row = 1; row < b.sequences; ++row) b.msa[(size_t)row * tokens + t] = 31;
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = k == 20 ? 1.f : 0.f;
  }
  return true;
}

}  // namespace lf
