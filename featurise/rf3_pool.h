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
#include <cstring>
#include <map>
#include <numeric>
#include <regex>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "featurise.h"
#include "chai_pool.h"
#include "jsmath.h"
#include "msa.h"

namespace lf {

struct Rf3Msa {
  int rows = 0, width = 0;
  std::vector<int> msa, ins;          // rows x width
  std::vector<char> padded;           // rows x width
  std::vector<std::string> tax;       // rows
  std::vector<char> anyPaired;        // rows (a join's)
  std::vector<char> isPaired;         // rows x width (the dense result's)
};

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
  static const std::array<int8_t, 256> PROT_LUT = [] {
    std::array<int8_t, 256> t; t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[c] = 20;
    const char* PROTEIN = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) t[(unsigned char)PROTEIN[i]] = (int8_t)i;
    t[(unsigned char)'-'] = (int8_t)MSA_GAP;
    return t;
  }();
  static const std::array<int8_t, 256> RNA_LUT = [] {
    std::array<int8_t, 256> t; t.fill(-1);
    for (int i = 0; i < 256; ++i) {
      int code = nucleicMsaCode("rna", (char)i == 'T' ? 'U' : (char)i);
      if (code >= 0) t[i] = (int8_t)code;
    }
    return t;
  }();
  const auto& tokLut = rna ? RNA_LUT : PROT_LUT;
  Rf3Msa m;
  m.rows = (int)kept.size();
  std::vector<int> rowWidths((size_t)m.rows, 0);
  for (int r = 0; r < m.rows; ++r) {
    int w = 0;
    for (unsigned char ch : kept[r].first) if (PROT_LUT[ch] >= 0) ++w;
    rowWidths[r] = w;
    if (w > m.width) m.width = w;
  }
  m.msa.assign((size_t)m.rows * m.width, MSA_GAP);
  m.ins.assign((size_t)m.rows * m.width, 0);
  m.padded.assign((size_t)m.rows * m.width, 0);
  m.anyPaired.assign((size_t)m.rows, 0);
  for (int r = 0; r < m.rows; ++r) {
    int* mRow = m.msa.data() + (size_t)r * m.width;
    int* iRow = m.ins.data() + (size_t)r * m.width;
    int col = 0, lower = 0;
    for (unsigned char ch : kept[r].first) {
      const int8_t pcode = PROT_LUT[ch];
      if (pcode >= 0) {
        mRow[col] = (int)tokLut[ch];
        iRow[col] = std::min(lower, 255);
        ++col;
        lower = 0;
      } else if (ch >= 'a' && ch <= 'z') {
        ++lower;
      }
    }
  }
  m.tax.reserve((size_t)m.rows);
  m.tax.push_back("query");
  for (int r = 1; r < m.rows; ++r) m.tax.push_back(std::move(kept[r].second));
  return m;
}
inline Rf3Msa rf3EntityMsa(const std::string& paired, const std::string& unpaired, const std::string& sequence, bool rna) {
  auto P = chaiFasta(paired), U = chaiFasta(unpaired);
  return rf3EntityMsaFromRecords(P, U, sequence, rna);
}

inline Rf3Msa rf3Join(const Rf3Msa& a, const Rf3Msa& b) {
  std::unordered_set<std::string_view> inB, shared;
  inB.reserve(b.tax.size());
  for (auto& t : b.tax) if (!t.empty()) inB.emplace(t);
  shared.reserve(std::min(a.tax.size(), inB.size()));
  for (auto& t : a.tax) if (!t.empty() && inB.count(t)) shared.emplace(t);
  // the rows whose TaxIDs are shared, sorted (is the query's TaxID, TaxID, identity to the query) descending - np.lexsort
  // is stable, so equal keys keep row order, and the reversal puts them last-first
  auto matched = [&](const Rf3Msa& m) {
    std::vector<int> idx;
    idx.reserve((size_t)m.rows);
    for (int r = 0; r < m.rows; ++r) if (shared.count(m.tax[r])) idx.push_back(r);
    std::vector<int> sim(idx.size());
    const int* qRow = m.msa.data();
    for (size_t i = 0; i < idx.size(); ++i) {
      int same = 0;
      const int* rRow = m.msa.data() + (size_t)idx[i] * m.width;
      for (int k = 0; k < m.width; ++k) same += rRow[k] == qRow[k];
      sim[i] = same;
    }
    std::vector<size_t> order(idx.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
      const int qx = m.tax[idx[x]] == m.tax[0], qy = m.tax[idx[y]] == m.tax[0];
      if (qx != qy) return qx < qy;
      if (m.tax[idx[x]] != m.tax[idx[y]]) return m.tax[idx[x]] < m.tax[idx[y]];
      return sim[x] < sim[y];
    });
    std::vector<int> out;
    out.reserve(order.size());
    for (auto it = order.rbegin(); it != order.rend(); ++it) out.push_back(idx[*it]);
    return out;
  };
  std::vector<int> ia = matched(a), ib = matched(b);
  std::unordered_map<std::string_view, int> countA, countB;
  countA.reserve(shared.size()); countB.reserve(shared.size());
  for (int r : ia) ++countA[a.tax[r]];
  for (int r : ib) ++countB[b.tax[r]];
  std::vector<int> ia2, ib2;
  ia2.reserve(std::min(ia.size(), ib.size()));
  ib2.reserve(std::min(ia.size(), ib.size()));
  {
    std::unordered_map<std::string_view, int> seenA, seenB;
    seenA.reserve(shared.size()); seenB.reserve(shared.size());
    for (int r : ia) {
      std::string_view t = a.tax[r];
      if (seenA[t]++ < countB[t]) ia2.push_back(r);
    }
    for (int r : ib) {
      std::string_view t = b.tax[r];
      if (seenB[t]++ < countA[t]) ib2.push_back(r);
    }
  }
  std::vector<uint8_t> usedA((size_t)a.rows, 0), usedB((size_t)b.rows, 0);
  for (int r : ia2) usedA[r] = 1;
  for (int r : ib2) usedB[r] = 1;
  std::vector<int> ua, ub;
  ua.reserve((size_t)a.rows - ia2.size());
  ub.reserve((size_t)b.rows - ib2.size());
  for (int r = 0; r < a.rows; ++r) if (!usedA[r]) ua.push_back(r);
  for (int r = 0; r < b.rows; ++r) if (!usedB[r]) ub.push_back(r);
  Rf3Msa o;
  o.width = a.width + b.width;
  o.rows = (int)(ia2.size() + ua.size() + ub.size());
  o.msa.assign((size_t)o.rows * o.width, MSA_GAP); o.ins.assign((size_t)o.rows * o.width, 0);
  o.padded.assign((size_t)o.rows * o.width, 1);
  o.tax.reserve((size_t)o.rows);
  o.anyPaired.reserve((size_t)o.rows);
  auto put = [&](int to, const Rf3Msa& m, int from, int off) {
    const size_t d = (size_t)to * o.width + off, s = (size_t)from * m.width;
    std::memcpy(o.msa.data() + d, m.msa.data() + s, (size_t)m.width * sizeof(int));
    std::memcpy(o.ins.data() + d, m.ins.data() + s, (size_t)m.width * sizeof(int));
    std::memcpy(o.padded.data() + d, m.padded.data() + s, (size_t)m.width);
  };
  int r = 0;
  for (size_t i = 0; i < ia2.size(); ++i, ++r) { put(r, a, ia2[i], 0); put(r, b, ib2[i], a.width); o.tax.push_back(a.tax[ia2[i]]); o.anyPaired.push_back(1); }
  for (int u : ua) { put(r, a, u, 0); o.tax.push_back(a.tax[u]); o.anyPaired.push_back(a.anyPaired.empty() ? 0 : a.anyPaired[u]); ++r; }
  for (int u : ub) { put(r, b, u, a.width); o.tax.push_back(b.tax[u]); o.anyPaired.push_back(0); ++r; }
  return o;
}

// the dense join over the entities, back into each entity's own columns (with its isPaired)
inline std::vector<Rf3Msa> rf3JoinByTaxId(const std::vector<Rf3Msa>& msas) {
  Rf3Msa out = msas[0];
  for (size_t e = 1; e < msas.size(); ++e) out = rf3Join(out, msas[e]);
  std::vector<int> pairedRows, unpairedRows;
  for (int r = 0; r < out.rows; ++r) (out.anyPaired[r] ? pairedRows : unpairedRows).push_back(r);
  std::vector<int> bounds{0};
  for (auto& m : msas) bounds.push_back(bounds.back() + m.width);
  std::vector<std::vector<int>> keep(msas.size());
  size_t depth = 0;
  for (size_t e = 0; e < msas.size(); ++e) {
    for (int r : unpairedRows) {
      bool gaps = true;
      for (int k = bounds[e]; k < bounds[e + 1] && gaps; ++k) gaps = out.msa[(size_t)r * out.width + k] == MSA_GAP;
      if (!gaps) keep[e].push_back(r);
    }
    depth = std::max(depth, keep[e].size());
  }
  std::vector<Rf3Msa> result;
  for (size_t e = 0; e < msas.size(); ++e) {
    Rf3Msa m; m.width = msas[e].width; m.rows = (int)(pairedRows.size() + depth);
    m.msa.assign((size_t)m.rows * m.width, MSA_GAP); m.ins.assign((size_t)m.rows * m.width, 0);
    m.padded.assign((size_t)m.rows * m.width, 1); m.isPaired.assign((size_t)m.rows * m.width, 0);
    int r = 0;
    auto take = [&](int from, bool paired) {
      const size_t d = (size_t)r * m.width, s = (size_t)from * out.width + bounds[e];
      std::memcpy(m.msa.data() + d, out.msa.data() + s, (size_t)m.width * sizeof(int));
      std::memcpy(m.ins.data() + d, out.ins.data() + s, (size_t)m.width * sizeof(int));
      if (paired) {
        std::memcpy(m.padded.data() + d, out.padded.data() + s, (size_t)m.width);
        for (int k = 0; k < m.width; ++k) m.isPaired[d + k] = !out.padded[s + k];
      } else {
        std::memset(m.padded.data() + d, 0, (size_t)m.width);
      }
      ++r;
    };
    for (int p : pairedRows) take(p, true);
    for (int u : keep[e]) take(u, false);
    result.push_back(m);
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
                        const std::vector<std::string>& modified) {
  const int T = b.tokens;
  std::vector<std::tuple<std::string, std::string, std::string, std::string, std::string>> keys;
  std::vector<Rf3Msa> entities;
  std::map<int, int> chainEntity;                     // fold chain -> entity
  for (size_t c = 0; c < sequences.size(); ++c) {
    const std::string kind = c < kinds.size() ? kinds[c] : "protein";
    if (kind != "protein" && kind != "rna") continue;
    const std::string pp = c < paired.size() ? paired[c] : "", up = c < unpaired.size() ? unpaired[c] : "";
    auto P = chaiFasta(pp), U = chaiFasta(up);
    if (P.size() < 2 && U.size() < 2) continue;
    // (atomworks' entity is the chain's residue NAMES: a copy carrying a modified residue is an entity of its own,
    // which pairs with its unmodified copies, and a protein never shares one with an RNA chain of the same letters)
    auto key = std::make_tuple(kind, sequences[c], c < modified.size() ? modified[c] : std::string(), pp, up);
    auto it = std::find(keys.begin(), keys.end(), key);
    if (it == keys.end()) { keys.push_back(key); entities.push_back(rf3EntityMsaFromRecords(P, U, sequences[c], kind == "rna")); it = keys.end() - 1; }
    chainEntity[(int)c] = (int)(it - keys.begin());
  }
  if (entities.empty()) return false;
  if (entities.size() > 1) entities = rf3JoinByTaxId(entities);
  else entities[0].isPaired.assign((size_t)entities[0].rows * entities[0].width, 0);
  int rows = 1;
  for (auto& e : entities) rows = std::max(rows, e.rows);      // (1 + the rows past each query)
  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  for (int t = 0; t < T; ++t) if (query[t] == MSA_GAP) query[t] = (int8_t)b.aatype[t];
  // an atomised residue (several tokens on one residue) reads no alignment
  std::map<std::pair<int, int>, int> perResidue;
  for (int t = 0; t < T; ++t) ++perResidue[{b.asymId[t], b.residueIndex[t]}];
  std::vector<char> atomised(T, 0);
  for (int t = 0; t < T; ++t) atomised[t] = b.seqMask[t] > 0 && perResidue[{b.asymId[t], b.residueIndex[t]}] > 1;
  b.sequences = rows;
  b.msa.assign((size_t)rows * T, MSA_GAP); b.msaMask.assign((size_t)rows * T, 0);
  b.deletionMatrix.assign((size_t)rows * T, 0); b.msaPaired.assign((size_t)rows * T, 0);
  std::vector<char> padded((size_t)rows * T, 1);
  for (int t = 0; t < T; ++t) {
    b.msa[t] = query[t]; padded[t] = 0; b.msaPaired[t] = 1;
    b.msaMask[t] = b.seqMask[t] > 0 ? 1 : 0;
  }
  for (int r = 1; r < rows; ++r) std::memcpy(b.msaMask.data() + (size_t)r * T, b.msaMask.data(), (size_t)T);
  // (a fold chain's tokens by their ORIGINAL chain: rf3's asym_id ranks the units by their ids as text, so chain c is
  // not asym c + 1 when the ids are out of order - featurise.h)
  const std::vector<int>& chainOf = b.outputAsymId.size() >= (size_t)T ? b.outputAsymId : b.asymId;
  for (auto& [c, e] : chainEntity) {
    const Rf3Msa& m = entities[e];
    std::vector<int> sel;
    for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0 && chainOf[t] == c + 1 && !atomised[t]) sel.push_back(t);
    int colMax = -1;
    for (int t : sel) colMax = std::max(colMax, b.residueIndex[t] - 1);
    for (int r = 1; r < m.rows; ++r) {
      if (m.width > colMax) {
        const size_t rOff = (size_t)r * T, mOff = (size_t)r * m.width;
        for (int t : sel) {
          const int col = b.residueIndex[t] - 1;
          const size_t at = rOff + t, s = mOff + col;
          b.msa[at] = (int8_t)m.msa[s];
          b.deletionMatrix[at] = (uint8_t)std::min(m.ins[s], 255);
          padded[at] = m.padded[s];
          b.msaPaired[at] = m.isPaired[s];
        }
      } else for (int t : sel) padded[(size_t)r * T + t] = 0;
    }
  }
  // the profile and the insertion mean over the unpadded cells (row-major accumulation for cache locality;
  // m.ins is already clipped to [0, 255] in rf3EntityMsa, so b.deletionMatrix holds exact insertion counts)
  std::vector<int> counts((size_t)T * RESTYPES, 0);
  std::vector<double> delSums(T, 0.0);
  std::vector<int> liveCounts(T, 0);
  for (int r = 0; r < rows; ++r) {
    const size_t rowOff = (size_t)r * T;
    const char* pRow = padded.data() + rowOff;
    const uint8_t* dRow = b.deletionMatrix.data() + rowOff;
    const int8_t* mRow = b.msa.data() + rowOff;
    for (int t = 0; t < T; ++t) {
      if (pRow[t]) continue;
      ++liveCounts[t];
      delSums[t] += dRow[t];
      const int v = mRow[t];
      counts[(size_t)t * RESTYPES + std::min(std::max(v, 0), RESTYPES - 1)] += 1;
    }
  }
  for (int t = 0; t < T; ++t) {
    const int live = std::max(liveCounts[t], 1);
    const int* col = counts.data() + (size_t)t * RESTYPES;
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = (float)((double)col[k] / live);
    // (atomworks transforms the mean as it does each cell's count - msa.py featurize_msa_like_af3:
    // `ins_mean = transform_ins_counts(ins_mean)`, 2/pi atan(m/3); RF3 reads deletion_mean that way)
    b.deletionMean[t] = (float)(2 / 3.141592653589793 * jsmath::atan(delSums[t] / live / 3));   // (Math.PI, Math.atan)
  }
  b.msaPairedBits = true;
  b.pairedRows = 0;
  return true;
}

}  // namespace lf
