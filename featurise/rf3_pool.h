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
#include <map>
#include <numeric>
#include <regex>
#include <set>
#include <string>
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
inline Rf3Msa rf3EntityMsa(const std::string& paired, const std::string& unpaired, const std::string& sequence, bool rna) {
  auto P = chaiFasta(paired), U = chaiFasta(unpaired);
  std::vector<std::pair<std::string, std::string>> rows;       // (sequence, TaxID)
  auto strip = [](const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r"), z = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? std::string() : s.substr(a, z - a + 1);
  };
  for (size_t r = 0; r < P.size(); ++r)      // (a row with no aligned residue is ColabFold's placeholder for an organism this chain lacks)
    if (std::any_of(P[r].second.begin(), P[r].second.end(), [](char ch) { return ch >= 'A' && ch <= 'Z'; }))
      rows.push_back({strip(P[r].second), r ? std::to_string(900000 + (long)r) : std::string()});
  for (size_t r = rows.empty() ? 0 : 1; r < U.size(); ++r) rows.push_back({strip(U[r].second), std::string()});
  std::vector<std::pair<std::string, std::string>> kept;
  for (auto& r : rows) if (!r.first.empty()) kept.push_back(r);
  if (kept.empty()) kept.push_back({sequence, ""});
  if (kept.size() > 10000) kept.resize(10000);
  Rf3Msa m;
  std::vector<ChaiRow> parsed;
  for (auto& r : kept) { parsed.push_back(chaiTokenise(r.first)); m.width = std::max(m.width, (int)parsed.back().tokens.size()); }
  for (size_t r = 0; rna && r < kept.size(); ++r) {             // (an RNA chain's letters; T reads U, as in atomworks)
    parsed[r].tokens.clear();
    for (char ch : kept[r].first) if (int code = nucleicMsaCode("rna", ch == 'T' ? 'U' : ch); code >= 0) parsed[r].tokens.push_back(code);
  }
  m.rows = (int)kept.size();
  m.msa.assign((size_t)m.rows * m.width, MSA_GAP); m.ins.assign((size_t)m.rows * m.width, 0);
  m.padded.assign((size_t)m.rows * m.width, 0); m.anyPaired.assign(m.rows, 0);
  for (int r = 0; r < m.rows; ++r)
    for (size_t k = 0; k < parsed[r].tokens.size(); ++k) {
      m.msa[(size_t)r * m.width + k] = parsed[r].tokens[k]; m.ins[(size_t)r * m.width + k] = parsed[r].deletions[k];
    }
  m.tax.push_back("query");
  for (int r = 1; r < m.rows; ++r) m.tax.push_back(kept[r].second);
  return m;
}

inline Rf3Msa rf3Join(const Rf3Msa& a, const Rf3Msa& b) {
  std::set<std::string> inB(b.tax.begin(), b.tax.end()), shared;
  for (auto& t : a.tax) if (!t.empty() && inB.count(t)) shared.insert(t);
  // the rows whose TaxIDs are shared, sorted (is the query's TaxID, TaxID, identity to the query) descending - np.lexsort
  // is stable, so equal keys keep row order, and the reversal puts them last-first
  auto matched = [&](const Rf3Msa& m) {
    std::vector<int> idx;
    for (int r = 0; r < m.rows; ++r) if (shared.count(m.tax[r])) idx.push_back(r);
    std::vector<double> sim(idx.size());
    for (size_t i = 0; i < idx.size(); ++i) {
      int same = 0;
      for (int k = 0; k < m.width; ++k) same += m.msa[(size_t)idx[i] * m.width + k] == m.msa[k];
      sim[i] = (double)same / m.width;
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
    for (auto it = order.rbegin(); it != order.rend(); ++it) out.push_back(idx[*it]);
    return out;
  };
  auto numbered = [](const Rf3Msa& m, const std::vector<int>& rows) {
    std::map<std::string, int> seen; std::vector<std::string> out;
    for (int r : rows) { const std::string& t = m.tax[r]; out.push_back(t + "_" + std::to_string(seen[t]++)); }
    return out;
  };
  std::vector<int> ia = matched(a), ib = matched(b);
  std::vector<std::string> na = numbered(a, ia), nb = numbered(b, ib);
  std::set<std::string> sa(na.begin(), na.end()), sb(nb.begin(), nb.end());
  std::vector<int> ia2, ib2;
  for (size_t i = 0; i < ia.size(); ++i) if (sb.count(na[i])) ia2.push_back(ia[i]);
  for (size_t i = 0; i < ib.size(); ++i) if (sa.count(nb[i])) ib2.push_back(ib[i]);
  std::set<int> usedA(ia2.begin(), ia2.end()), usedB(ib2.begin(), ib2.end());
  std::vector<int> ua, ub;
  for (int r = 0; r < a.rows; ++r) if (!usedA.count(r)) ua.push_back(r);
  for (int r = 0; r < b.rows; ++r) if (!usedB.count(r)) ub.push_back(r);
  Rf3Msa o;
  o.width = a.width + b.width;
  o.rows = (int)(ia2.size() + ua.size() + ub.size());
  o.msa.assign((size_t)o.rows * o.width, MSA_GAP); o.ins.assign((size_t)o.rows * o.width, 0);
  o.padded.assign((size_t)o.rows * o.width, 1);
  auto put = [&](int to, const Rf3Msa& m, int from, int off) {
    for (int k = 0; k < m.width; ++k) {
      size_t d = (size_t)to * o.width + off + k, s = (size_t)from * m.width + k;
      o.msa[d] = m.msa[s]; o.ins[d] = m.ins[s]; o.padded[d] = m.padded[s];
    }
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
      for (int k = 0; k < m.width; ++k) {
        size_t d = (size_t)r * m.width + k, s = (size_t)from * out.width + bounds[e] + k;
        m.msa[d] = out.msa[s]; m.ins[d] = out.ins[s]; m.padded[d] = paired ? out.padded[s] : 0;
        m.isPaired[d] = paired && !out.padded[s];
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
    if (chaiFasta(pp).size() < 2 && chaiFasta(up).size() < 2) continue;
    // (atomworks' entity is the chain's residue NAMES: a copy carrying a modified residue is an entity of its own,
    // which pairs with its unmodified copies, and a protein never shares one with an RNA chain of the same letters)
    auto key = std::make_tuple(kind, sequences[c], c < modified.size() ? modified[c] : std::string(), pp, up);
    auto it = std::find(keys.begin(), keys.end(), key);
    if (it == keys.end()) { keys.push_back(key); entities.push_back(rf3EntityMsa(pp, up, sequences[c], kind == "rna")); it = keys.end() - 1; }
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
  std::vector<int> ins((size_t)rows * T, 0);
  for (int t = 0; t < T; ++t) {
    b.msa[t] = query[t]; padded[t] = 0; b.msaPaired[t] = 1;
    for (int r = 0; r < rows; ++r) if (b.seqMask[t] > 0) b.msaMask[(size_t)r * T + t] = 1;
  }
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
        for (int t : sel) {
          const int col = b.residueIndex[t] - 1;
          const size_t at = (size_t)r * T + t, s = (size_t)r * m.width + col;
          b.msa[at] = (int8_t)m.msa[s]; ins[at] = m.ins[s]; padded[at] = m.padded[s]; b.msaPaired[at] = m.isPaired[s];
        }
      } else for (int t : sel) padded[(size_t)r * T + t] = 0;
    }
  }
  for (size_t k = 0; k < ins.size(); ++k) b.deletionMatrix[k] = (uint8_t)std::min(ins[k], 255);
  // the profile and the insertion mean over the unpadded cells
  for (int t = 0; t < T; ++t) {
    std::vector<double> counts(RESTYPES, 0.0); double del = 0; int live = 0;
    for (int r = 0; r < rows; ++r) {
      const size_t at = (size_t)r * T + t;
      if (padded[at]) continue;
      ++live; del += ins[at];
      int v = b.msa[at]; counts[std::min(std::max(v, 0), RESTYPES - 1)] += 1;
    }
    live = std::max(live, 1);
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = (float)(counts[k] / live);
    // (atomworks transforms the mean as it does each cell's count - msa.py featurize_msa_like_af3:
    // `ins_mean = transform_ins_counts(ins_mean)`, 2/pi atan(m/3); RF3 reads deletion_mean that way)
    b.deletionMean[t] = (float)(2 / 3.141592653589793 * jsmath::atan(del / live / 3));   // (Math.PI, Math.atan)
  }
  b.msaPairedBits = true;
  b.pairedRows = 0;
  return true;
}

}  // namespace lf
