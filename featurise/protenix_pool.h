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
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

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
  return h;
}
struct PxCompact {
  int rows = 0, cols = 0;
  std::vector<uint8_t> msa;
  std::vector<int> del;
};
inline PxCompact pxFeaturizeCompact(const PxMsa& m, const std::string& kind) {
  const auto& lut = kind == "rna" ? pxRnaLut() : kind == "dna" ? pxDnaLut() : pxProtLut();
  PxCompact f;
  f.rows = (int)m.seqs.size();
  for (char c : m.seqs[0]) if (c >= 0 && lut[(unsigned char)c] >= 0) ++f.cols;
  const int cols = f.cols;
  f.msa.assign((size_t)f.rows * cols, 0);
  f.del.assign((size_t)f.rows * cols, 0);
  for (int r = 0; r < f.rows; ++r) {
    int col = 0, ins = 0;
    uint8_t* mRow = f.msa.data() + (size_t)r * cols;
    int* dRow = f.del.data() + (size_t)r * cols;
    for (char c : m.seqs[r]) {
      const int v = c >= 0 ? (int)lut[(unsigned char)c] : -1;
      if (v < 0) { ++ins; continue; }
      if (col < cols) { mRow[col] = (uint8_t)v; dRow[col] = ins; }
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
  std::unordered_set<std::string> seen;
  seen.reserve(m.seqs.size());
  std::string key;
  for (size_t i = 0; i < m.seqs.size(); ++i) {
    const std::string& s = m.seqs[i];
    key.clear();
    key.reserve(s.size());
    for (char c : s) if (!(c >= 'a' && c <= 'z')) key.push_back(c);
    if (seen.find(key) == seen.end()) {
      seen.emplace(key);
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

struct PxChain { std::string sequence, kind, paired, unpaired; };

// replaces the batch's MSA with Protenix's; `chains` one per fold chain (polymer chains in order). False, the batch
// untouched, when no protein or RNA chain has an alignment
inline bool applyProtenixMsa(Batch& b, const std::vector<PxChain>& chains) {
  const int T = b.tokens, C = (int)chains.size();
  std::vector<PxMsa> parsedU(C), parsedP(C);
  bool any = false;
  for (int c = 0; c < C; ++c) {
    if (chains[c].kind == "protein") {
      if (!chains[c].unpaired.empty()) parsedU[c] = pxParse(chains[c].unpaired);
      if (!chains[c].paired.empty()) parsedP[c] = pxParse(chains[c].paired);
      if (parsedU[c].seqs.size() > 1 || parsedP[c].seqs.size() > 1) any = true;
    } else if (chains[c].kind == "rna") {
      if (!chains[c].unpaired.empty()) parsedU[c] = pxParse(chains[c].unpaired);
      if (parsedU[c].seqs.size() > 1) any = true;
    }
  }
  if (!any) return false;
  std::set<std::string> uniqueProteins;
  for (auto& c : chains) if (c.kind == "protein") uniqueProteins.insert(c.sequence);
  const bool needPairing = uniqueProteins.size() > 1;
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
  // 1. each chain's unpaired (paired rows in it) and paired MSAs, featurised; the profile and deletion mean
  std::vector<detail::PxCompact> up(C), pp(C);
  std::vector<std::vector<double>> prof(C); std::vector<std::vector<double>> delMean(C);
  for (int c = 0; c < C; ++c) {
    const auto& ch = chains[c];
    const bool polymer = ch.kind == "protein" || ch.kind == "rna" || ch.kind == "dna";
    const bool skip = !polymer || (int)ch.sequence.size() <= 4;
    auto withQuery = [&](PxMsa m) { if (m.seqs.empty()) { m.seqs = {ch.sequence}; m.descs = {"Original query"}; } return m; };
    const std::string kind = polymer ? ch.kind : "protein";
    PxMsa um, pm;
    if (!skip && (ch.kind == "protein" || ch.kind == "rna")) {
      if (ch.kind == "protein" && !ch.paired.empty()) {
        if (parsedP[c].seqs.empty() || startsWithHeaderOrEmpty(ch.unpaired)) {
          // Deduplicate paired + unpaired directly in memory without serializing and re-parsing.
          const size_t est = parsedP[c].seqs.size() + parsedU[c].seqs.size();
          um.seqs.reserve(est); um.descs.reserve(est);
          std::unordered_set<std::string> seen;
          seen.reserve(est);
          std::string key;
          auto addFrom = [&](PxMsa& src, bool moveSrc) {
            for (size_t i = 0; i < src.seqs.size(); ++i) {
              std::string& s = src.seqs[i];
              key.clear(); key.reserve(s.size());
              for (char ch2 : s) if (!(ch2 >= 'a' && ch2 <= 'z')) key.push_back(ch2);
              if (seen.find(key) == seen.end()) {
                seen.emplace(key);
                if (moveSrc) { um.seqs.push_back(std::move(s)); um.descs.push_back(std::move(src.descs[i])); }
                else { um.seqs.push_back(s); um.descs.push_back(src.descs[i]); }
              }
            }
          };
          addFrom(parsedP[c], !needPairing);
          addFrom(parsedU[c], true);
        } else {
          um = pxDedup(pxParse(ch.paired + (ch.paired.back() == '\n' ? "" : "\n") + ch.unpaired));
        }
      } else {
        um = pxDedup(parsedU[c]);
      }
    }
    um = withQuery(std::move(um));
    pm = withQuery(!skip && needPairing && ch.kind == "protein" ? std::move(parsedP[c]) : PxMsa{});
    up[c] = detail::pxFeaturizeCompact(um, kind); pp[c] = detail::pxFeaturizeCompact(pm, kind);
    const int L = up[c].cols;
    prof[c].assign((size_t)L * 32, 0); delMean[c].assign(L, 0);
    double* pDst = prof[c].data();
    double* dDst = delMean[c].data();
    for (int r = 0; r < up[c].rows; ++r) {
      const uint8_t* mRow = up[c].msa.data() + (size_t)r * L;
      const int* dRow = up[c].del.data() + (size_t)r * L;
      for (int k = 0; k < L; ++k) {
        pDst[(size_t)k * 32 + mRow[k]] += 1;
        dDst[k] += dRow[k];
      }
    }
    for (auto& v : prof[c]) v /= up[c].rows;
    for (auto& v : delMean[c]) v /= up[c].rows;
  }
  // 2. the paired rows as ColabFold's MMseqs2 pairing aligned them - row k of every chain one organism - not re-paired
  // by the species in their headers; then the unpaired rows a paired row repeats dropped
  std::vector<std::vector<int>> pairedRows(C);        // rows of pp[c] the paired block takes (-1: padding)
  for (int c = 0; c < C; ++c) {
    pairedRows[c].resize((size_t)pp[c].rows);
    for (int r = 0; r < pp[c].rows; ++r) pairedRows[c][r] = r;
  }
  if (needPairing) {
    int depth = 0;
    for (int c = 0; c < C; ++c) if (chains[c].kind == "protein" && pp[c].rows > 1) {
      if (depth && pp[c].rows != depth)
        throw std::runtime_error("the protein chains' paired MSAs are " + std::to_string(depth) + " and " +
                                 std::to_string(pp[c].rows) + " rows deep: a paired block is row-aligned across the "
                                 "chains (ColabFold's MMseqs2 pairing), each row one organism");
      depth = pp[c].rows;
    }
    const int rows = std::min(std::max(depth, 1), MAXP);
    for (int c = 0; c < C; ++c) {
      pairedRows[c].assign(rows, -1);
      for (int r = 0; r < rows; ++r) if (r < pp[c].rows) pairedRows[c][r] = r;
    }
  }
  auto pairedCell = [&](int c, int i, int k, bool del) -> int {    // row i of chain c's paired block, column k
    const int r = pairedRows[c][i];
    if (r < 0) return del ? 0 : 31;
    return del ? pp[c].del[(size_t)r * pp[c].cols + k] : (int)pp[c].msa[(size_t)r * pp[c].cols + k];
  };
  std::vector<std::vector<int>> unpairedKeep(C);
  for (int c = 0; c < C; ++c) {
    const int L = up[c].cols;
    unpairedKeep[c].reserve((size_t)up[c].rows);
    if (!needPairing) {
      for (int r = 0; r < up[c].rows; ++r) unpairedKeep[c].push_back(r);
      continue;
    }
    std::vector<uint8_t> gapRow((size_t)L, 31);
    struct RowHash {
      size_t len;
      size_t operator()(const uint8_t* p) const { return (size_t)detail::hashByteSlice(p, len); }
    };
    struct RowEq {
      size_t len;
      bool operator()(const uint8_t* a, const uint8_t* b) const { return len == 0 || std::memcmp(a, b, len) == 0; }
    };
    std::unordered_set<const uint8_t*, RowHash, RowEq> seen(pairedRows[c].size() + 1, RowHash{(size_t)L}, RowEq{(size_t)L});
    const int pCols = pp[c].cols;
    if (pCols != L) {
      std::set<std::vector<int>> seenFallback;
      for (size_t i = 0; i < pairedRows[c].size(); ++i) {
        std::vector<int> row(L); for (int k = 0; k < L; ++k) row[k] = pairedCell(c, (int)i, k, false); seenFallback.insert(std::move(row));
      }
      for (int r = 0; r < up[c].rows; ++r) {
        std::vector<int> row(up[c].msa.begin() + (size_t)r * L, up[c].msa.begin() + (size_t)(r + 1) * L);
        if (!seenFallback.count(row)) unpairedKeep[c].push_back(r);
      }
    } else {
      for (size_t i = 0; i < pairedRows[c].size(); ++i) {
        const int pr = pairedRows[c][i];
        seen.insert(pr < 0 ? gapRow.data() : pp[c].msa.data() + (size_t)pr * pCols);
      }
      for (int r = 0; r < up[c].rows; ++r) {
        const uint8_t* rowPtr = up[c].msa.data() + (size_t)r * L;
        if (!seen.count(rowPtr)) unpairedKeep[c].push_back(r);
      }
    }
  }
  // 3. paired rows all gap over the chains go
  std::vector<int> keepPaired;
  keepPaired.reserve(pairedRows[0].size());
  for (size_t i = 0; i < pairedRows[0].size(); ++i) {
    bool gaps = true;
    for (int c = 0; c < C && gaps; ++c) {
      const int pr = pairedRows[c][i];
      if (pr < 0) continue;
      const uint8_t* pRow = pp[c].msa.data() + (size_t)pr * pp[c].cols;
      for (int k = 0; k < pp[c].cols; ++k) if (pRow[k] != 31) { gaps = false; break; }
    }
    if (!gaps) keepPaired.push_back((int)i);
  }
  // 4. the crop and the stack
  int maxP = 0, maxU = 0;
  std::vector<int> us(C);
  const int ps = std::min((int)keepPaired.size(), MAXP);
  for (int c = 0; c < C; ++c) { us[c] = std::max(0, std::min((int)unpairedKeep[c].size(), MAX - ps)); maxU = std::max(maxU, us[c]); }
  maxP = ps;
  const int R = maxP + maxU;
  // each token's chain and column (the batch's polymer chains in order: asym c + 1)
  std::vector<int> chainOf(T, -1), colOf(T, -1);
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0 && b.asymId[t] >= 1 && b.asymId[t] <= C && t < (int)b.residueOfToken.size()
                                   && b.residueOfToken[t] >= 0) { chainOf[t] = b.asymId[t] - 1; colOf[t] = b.residueIndex[t] - 1; }
  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  std::vector<int8_t> msa((size_t)R * T, MSA_GAP); std::vector<uint8_t> del((size_t)R * T, 0);
  auto readsMsa = [&](int c) { return chains[c].kind == "protein" || chains[c].kind == "rna"; };
  std::memcpy(msa.data(), query.data(), (size_t)T);
  struct TokMap { int t, c, k; };
  std::vector<TokMap> active;
  active.reserve((size_t)T);
  for (int t = 0; t < T; ++t) {
    const int c = chainOf[t], k = colOf[t];
    if (c >= 0 && k >= 0 && k < up[c].cols && readsMsa(c)) active.push_back({t, c, k});
  }
  // Group contiguous tokens belonging to the same chain for row-major cache-friendly scatter.
  struct Span { int c, t0, count; };
  std::vector<Span> spans;
  for (size_t i = 0; i < active.size();) {
    size_t j = i + 1;
    while (j < active.size() && active[j].c == active[i].c) ++j;
    spans.push_back({active[i].c, (int)i, (int)(j - i)});
    i = j;
  }
  for (int r = 0; r < R; ++r) {
    int8_t* mDst = msa.data() + (size_t)r * T;
    uint8_t* dDst = del.data() + (size_t)r * T;
    const bool isPaired = r < maxP;
    for (const auto& sp : spans) {
      const int c = sp.c;
      const uint8_t* mSrc = nullptr;
      const int* dSrc = nullptr;
      if (isPaired) {
        const int pr = pairedRows[c][keepPaired[r]];
        if (pr >= 0) {
          mSrc = pp[c].msa.data() + (size_t)pr * pp[c].cols;
          dSrc = pp[c].del.data() + (size_t)pr * pp[c].cols;
        }
      } else if (r - maxP < us[c]) {
        const int row = unpairedKeep[c][r - maxP];
        mSrc = up[c].msa.data() + (size_t)row * up[c].cols;
        dSrc = up[c].del.data() + (size_t)row * up[c].cols;
      }
      if (!mSrc) continue;
      if (r == 0) {
        for (int i = sp.t0; i < sp.t0 + sp.count; ++i) {
          const int t = active[i].t, k = active[i].k;
          dDst[t] = (uint8_t)std::min(dSrc[k], 127);
        }
      } else {
        for (int i = sp.t0; i < sp.t0 + sp.count; ++i) {
          const int t = active[i].t, k = active[i].k;
          mDst[t] = (int8_t)pxToAf3(mSrc[k]);
          dDst[t] = (uint8_t)std::min(dSrc[k], 127);
        }
      }
    }
  }
  // Protenix's patch: a non-protein chain's rows that are all gap in its columns read its query (a ligand's and a DNA
  // chain's every row; an RNA chain's past its alignment)
  std::map<int, std::vector<int>> tokensOfChain;
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0) tokensOfChain[b.asymId[t]].push_back(t);
  for (auto& [asym, toks] : tokensOfChain) {
    const int c = asym - 1;
    if (c >= 0 && c < C && chains[c].kind == "protein") continue;
    for (int r = 1; r < R; ++r) {
      int8_t* mRow = msa.data() + (size_t)r * T;
      bool gaps = true;
      for (int t : toks) if (mRow[t] != MSA_GAP) { gaps = false; break; }
      if (gaps) for (int t : toks) mRow[t] = query[t];
    }
  }
  b.sequences = R; b.msa = std::move(msa); b.deletionMatrix = std::move(del);
  b.msaMask.resize((size_t)R * T);
  if (R > 0) {
    for (int t = 0; t < T; ++t) b.msaMask[t] = b.seqMask[t] > 0 ? 1 : 0;
    for (int r = 1; r < R; ++r) std::memcpy(b.msaMask.data() + (size_t)r * T, b.msaMask.data(), (size_t)T);
  }
  b.pairedRows = maxP;
  for (int t = 0; t < T; ++t) {
    const int c = chainOf[t], k = colOf[t];
    if (c < 0 || k < 0 || k >= up[c].cols || !(chains[c].kind == "protein" || chains[c].kind == "rna")) continue;
    double acc[RESTYPES] = {};
    const double* pCol = prof[c].data() + (size_t)k * 32;
    for (int j = 0; j < 32; ++j) acc[pxToAf3(j)] += pCol[j];
    float* dst = b.profile.data() + (size_t)t * RESTYPES;
    for (int j = 0; j < RESTYPES; ++j) dst[j] = (float)acc[j];
    b.deletionMean[t] = (float)delMean[c][k];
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
