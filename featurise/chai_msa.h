// chai-1's MSA inputs where AlphaFold 3's differ, once there is an alignment: shared/af3/featurise/chai-msa.js, whose
// header says what and why (af3-any-model 1f9b3cf _chai_msa; a query-only alignment is none, ColabFold ebbd90d).
// test:featurise holds the two to the same bytes.
#pragma once
#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "featurise.h"
#include "chai_pool.h"

namespace lf {

struct ChaiRow { std::vector<int> tokens, deletions; };

// chai's a3m tokeniser over one row (width < 0: every column)
inline ChaiRow chaiTokenise(std::string_view row, long width = -1) {
  static const std::array<int8_t, 256> LUT = [] {
    std::array<int8_t, 256> t; t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[c] = 20;
    const char* PROTEIN = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) t[(unsigned char)PROTEIN[i]] = (int8_t)i;
    t[(unsigned char)'-'] = (int8_t)MSA_GAP;
    return t;
  }();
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
inline std::string chaiChainHeader(const std::string& header, int chain) {
  if (header.rfind("chain_", 0) == 0) {
    size_t bar = header.find('|');
    bool digits = bar != std::string::npos && bar > 6;
    for (size_t k = 6; digits && k < bar; ++k) digits = std::isdigit((unsigned char)header[k]) || header[k] == '+';
    if (digits) return header.substr(bar + 1);
  }
  // (ColabFold joins a paired row's headers with tabs, DUMMY for a chain with no hit; its hits share one database)
  if (const size_t hit = header.find("\tUniRef"); header.rfind("DUMMY\t", 0) == 0 && hit != std::string::npos) return header.substr(hit + 1);
  size_t colon = header.find(':');
  bool numbered = colon != std::string::npos && colon > 0;
  for (size_t k = 0; numbered && k < colon; ++k) numbered = std::isdigit((unsigned char)header[k]);
  if (numbered) {
    // header.split(/ (?=\d+:)/): a piece starts at the beginning or after a space followed by digits and a colon
    std::vector<std::string> parts;
    size_t from = 0;
    for (size_t k = 0; k < header.size(); ++k) {
      if (header[k] != ' ') continue;
      size_t d = k + 1;
      while (d < header.size() && std::isdigit((unsigned char)header[d])) ++d;
      if (d > k + 1 && d < header.size() && header[d] == ':') { parts.push_back(header.substr(from, k - from)); from = k + 1; }
    }
    parts.push_back(header.substr(from));
    const std::string want = std::to_string(chain) + ":";
    for (auto& p : parts) if (p.rfind(want, 0) == 0) return p.substr(want.size());
    return "";
  }
  return header;
}

struct ChaiChain { std::string sequence, kind; };

// false, the batch untouched, where no chain has a row but its own query. `tables` holds each chain's chai-lab
// table (chai_pool.h: chaiA3mTable or chaiServerTable over its own alignment), empty for a chain with none; the
// batch's MSA is replaced by chai-lab's joined rows, every cell with its database (msaSource) and IsPairedMSA
// (msaPaired), and the profile and deletion mean are over each chain's own rows after the quota, deduplicated
inline bool applyChaiMsa(Batch& b, const std::vector<ChaiChain>& chains,
                         const std::vector<std::vector<ChaiTableRow>>& tables, bool coversNucleic) {
  const int tokens = b.tokens;
  std::unordered_map<std::string, int> keyIds;
  std::vector<ChaiContext> contexts(chains.size());
  std::vector<std::vector<int>> tokenOf(chains.size());
  std::vector<char> homologs(chains.size(), 0);
  bool any = false;
  for (size_t c = 0; c < chains.size(); ++c) {
    for (int t = 0; t < tokens; ++t) if (b.asymId[t] == (int)c + 1) tokenOf[c].push_back(t);
    ChaiContext& m = contexts[c];
    m.width = (int)tokenOf[c].size();
    const bool aligned = chains[c].kind == "protein" && c < tables.size() && !tables[c].empty()
                         && (coversNucleic || chains[c].kind == "protein");
    std::vector<ChaiRow> rows;
    std::vector<ChaiTableRow> parsed;
    if (aligned) {
      parsed = chaiParse(tables[c]);
      for (auto& r : parsed) rows.push_back(chaiTokenise(r.seq, (long)chains[c].sequence.size()));
      std::vector<int> query = chaiTokenise(chains[c].sequence).tokens;
      for (auto& r : rows) if (r.tokens != query) { homologs[c] = 1; any = true; break; }
    } else {
      // chai's single-sequence context: the sequence string (one letter a residue, modified or not) through the PROTEIN
      // a3m tokeniser - a DNA A/C/G/T reads ALA/CYS/GLY/THR - as the query row, the query's database
      rows.push_back(chaiTokenise(chains[c].sequence));
      parsed.push_back({"", "query", ""});
    }
    m.depth = (int)rows.size();
    m.tokens.resize((size_t)m.depth * m.width); m.deletions.resize(m.tokens.size());
    m.key.resize(m.tokens.size()); m.source.resize(m.tokens.size()); m.mask.assign(m.tokens.size(), 1);
    for (int r = 0; r < m.depth; ++r) {
      int key = -1;
      if (!parsed[r].key.empty()) key = keyIds.emplace(parsed[r].key, (int)keyIds.size()).first->second;
      const int source = chaiSourceInt(parsed[r].source);
      for (int k = 0; k < m.width; ++k) {
        int col = std::min(b.residueIndex[tokenOf[c][k]] - 1, (int)rows[r].tokens.size() - 1);
        size_t at = (size_t)r * m.width + k;
        m.tokens[at] = col >= 0 ? rows[r].tokens[col] : MSA_GAP;
        m.deletions[at] = col >= 0 ? rows[r].deletions[col] : 0;
        m.key[at] = key; m.source[at] = source;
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
      ChaiContext m;
      m.depth = 1; m.width = (int)ts.size();
      m.tokens.assign(ts.size(), 20); m.deletions.assign(ts.size(), 0); m.key.assign(ts.size(), -1);
      m.source.assign(ts.size(), chaiSourceInt("query")); m.mask.assign(ts.size(), 1);
      contexts.push_back(m); tokenOf.push_back(ts);
    }
  }
  ChaiJoined j = chaiJoin(contexts, tokenOf, tokens);
  b.sequences = j.depth;
  b.msa.assign(j.tokens.begin(), j.tokens.end());
  b.msaMask.assign(j.mask.begin(), j.mask.end());
  b.deletionMatrix.resize(j.deletions.size());
  for (size_t i = 0; i < j.deletions.size(); ++i) b.deletionMatrix[i] = (uint8_t)std::min(j.deletions[i], 255);
  b.msaSource = j.source;
  b.msaPaired = j.paired;
  b.pairedRows = 0;
  // the profile and deletion mean: each chain's own rows, deduplicated, counted in chai's uint8 (a count wraps at
  // 256 before it is normalised by their sum: MSAProfileGenerator's scatter_add), the mean over the same rows
  for (size_t c = 0; c < chains.size(); ++c) {
    const ChaiContext& m = contexts[c];
    if (!m.width) continue;
    struct RowHash {
      const int* base;
      size_t width;
      size_t operator()(int r) const {
        const int* p = base + (size_t)r * width;
        uint64_t h = 14695981039346656037ULL;
        for (size_t k = 0; k < width; ++k) { h ^= (uint64_t)(uint32_t)p[k]; h *= 1099511628211ULL; }
        return (size_t)h;
      }
    };
    struct RowEq {
      const int* base;
      size_t width;
      bool operator()(int a, int b) const {
        return std::memcmp(base + (size_t)a * width, base + (size_t)b * width, width * sizeof(int)) == 0;
      }
    };
    std::unordered_set<int, RowHash, RowEq> seen((size_t)m.depth + 1, RowHash{m.tokens.data(), (size_t)m.width}, RowEq{m.tokens.data(), (size_t)m.width});
    std::vector<int> kept;
    kept.reserve((size_t)m.depth);
    for (int r = 0; r < m.depth; ++r) {
      if (seen.insert(r).second) kept.push_back(r);
    }
    std::vector<int> counts((size_t)m.width * RESTYPES, 0);
    std::vector<long> deletions((size_t)m.width, 0);
    for (int r : kept) {
      const int* tRow = m.tokens.data() + (size_t)r * m.width;
      const int* dRow = m.deletions.data() + (size_t)r * m.width;
      for (int k = 0; k < m.width; ++k) {
        const int v = tRow[k];
        if (v >= 0 && v < RESTYPES) counts[(size_t)k * RESTYPES + v] += 1;
        deletions[k] += dRow[k];
      }
    }
    for (int k = 0; k < m.width; ++k) {
      int* col = counts.data() + (size_t)k * RESTYPES;
      long total = 0;
      for (int q = 0; q < RESTYPES; ++q) { col[q] %= 256; total += col[q]; }
      const int t = tokenOf[c][k];
      const double denom = (double)std::max(total, 1L);
      for (int q = 0; q < RESTYPES; ++q) b.profile[(size_t)t * RESTYPES + q] = (float)((double)col[q] / denom);
      b.deletionMean[t] = (float)((double)deletions[k] / (double)kept.size());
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
