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
#include <cctype>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "featurise.h"

namespace lf {

struct ChaiTableRow { std::string seq, source, key; };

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
  const char* data = text.data();
  const size_t total = text.size();
  size_t at = 0;
  bool open = false;
  while (at <= total) {
    const void* nl = at < total ? std::memchr(data + at, '\n', total - at) : nullptr;
    size_t end = nl ? (size_t)((const char*)nl - data) : total;
    size_t len = end - at;
    if (len > 0 && data[at + len - 1] == '\r') --len;
    if (len > 0 && data[at] == '>') {
      out.emplace_back(std::string(data + at + 1, len - 1), std::string());
      open = true;
    } else if (open && len > 0) {
      std::string& dst = out.back().second;
      bool hasWs = false;
      for (size_t k = 0; k < len; ++k) if (detail::isWsChar((unsigned char)data[at + k])) { hasWs = true; break; }
      if (!hasWs) {
        dst.append(data + at, len);
      } else {
        dst.reserve(dst.size() + len);
        for (size_t k = 0; k < len; ++k) {
          char ch = data[at + k];
          if (!detail::isWsChar((unsigned char)ch)) dst.push_back(ch);
        }
      }
    }
    at = end + 1;
  }
  return out;
}
inline bool chaiAllGap(const std::string& s) {
  for (char c : s) if (c != '-') return false;
  return true;
}

// each chain's own a3m out of an alignment merged over the chains (chain k's `lengths[k]` columns, in order): its
// header (chaiChainHeader) and its columns with the insertions before them; a record that is only gaps in a chain is
// another chain's row and is left out of it, the first (the query) kept in all
inline std::string chaiChainHeader(const std::string& header, int chain);
// (keepGapRows: every record kept in every chain - a paired block, whose row index is its pairing key: boltz_pool.h)
inline std::vector<std::string> chaiSplitMerged(const std::string& text, const std::vector<int>& lengths,
                                                const std::vector<int>& chainIds, bool keepGapRows = false) {
  std::vector<std::string> out(lengths.size());
  auto recs = chaiFasta(text);
  for (size_t k = 0; k < lengths.size(); ++k) out[k].reserve(recs.size() * ((size_t)lengths[k] + 32));
  std::vector<std::string> piece(lengths.size());
  std::string pending;
  for (size_t r = 0; r < recs.size(); ++r) {
    for (auto& p : piece) p.clear();
    pending.clear();
    size_t chain = 0; int column = 0;
    for (char ch : recs[r].second) {
      if ((ch >= 'A' && ch <= 'Z') || ch == '-') {
        while (chain + 1 < lengths.size() && column >= lengths[chain]) { ++chain; column = 0; }
        piece[chain] += pending; pending.clear(); piece[chain] += ch; ++column;
      } else if (ch >= 'a' && ch <= 'z') pending += ch;
    }
    if (!piece.empty()) piece.back() += pending;
    for (size_t k = 0; k < lengths.size(); ++k) {
      bool gaps = true;
      for (char ch : piece[k]) if (ch != '-' && !(ch >= 'a' && ch <= 'z')) { gaps = false; break; }
      if (r > 0 && gaps && !keepGapRows) continue;
      out[k] += '>';
      out[k] += chaiChainHeader(recs[r].first, chainIds[k]);
      out[k] += '\n';
      out[k] += piece[k];
      out[k] += '\n';
    }
  }
  return out;
}

// the a3m route: one file, its first record the query and the rest `source`, no key (insert_keys_for_sources
// "uniprot" keys a uniprot file only)
inline std::vector<ChaiTableRow> chaiA3mTable(const std::string& a3m, const std::string& source = "uniref90") {
  auto recs = chaiFasta(a3m);
  std::vector<ChaiTableRow> t;
  t.reserve(recs.size());
  for (size_t i = 0; i < recs.size(); ++i) t.push_back({std::move(recs[i].second), i == 0 ? "query" : source, ""});
  return t;
}
// the ColabFold-server route (colabfold.py): the paired rows that are not all gaps, keyed by their index in the
// paired a3m; then the unpaired rows after the first, neither all gaps nor among the paired ones; the database
// uniref90 for a UniRef header, else bfd_uniclust; the first row named query whatever it is (with no paired rows
// that is the first HIT - chai-lab 0.6.1 drops the query of a single-protein job, and so does this)
inline std::vector<ChaiTableRow> chaiServerTable(const std::string& paired, const std::string& unpaired) {
  auto P = chaiFasta(paired);
  auto U = chaiFasta(unpaired);
  std::vector<ChaiTableRow> t;
  t.reserve(P.size() + U.size());
  std::unordered_set<std::string_view> pairedSeqs;
  pairedSeqs.reserve(P.size());
  for (size_t i = 0; i < P.size(); ++i) {
    if (chaiAllGap(P[i].second)) continue;
    pairedSeqs.emplace(P[i].second);
    const char* src = t.empty() ? "query" : (P[i].first.rfind("UniRef", 0) == 0 ? "uniref90" : "bfd_uniclust");
    t.push_back({P[i].second, src, std::to_string(i)});
  }
  for (size_t i = 1; i < U.size(); ++i) {
    if (chaiAllGap(U[i].second) || pairedSeqs.count(U[i].second)) continue;
    const char* src = t.empty() ? "query" : (U[i].first.rfind("UniRef", 0) == 0 ? "uniref90" : "bfd_uniclust");
    t.push_back({std::move(U[i].second), src, ""});
  }
  return t;
}

inline int chaiPriority(const std::string& s) {
  static const std::map<std::string, int> p = {{"query", -1}, {"uniref90", 0}, {"uniprot", 1}, {"bfd_uniclust", 2},
                                               {"BFD", 3}, {"mgnify", 4}};
  auto it = p.find(s);
  return it == p.end() ? 5 : it->second;
}
inline int chaiSourceInt(const std::string& s) {   // msa_dataset_source_to_int, the query to none (chai-1)
  if (s == "bfd_uniclust") return 0;
  if (s == "mgnify") return 1;
  if (s == "uniref90") return 2;
  if (s == "uniprot") return 3;
  return 4;
}
// aligned_pqt.py parse_aligned_pqt_to_msa_context: the quota over the groups in sorted name order, then the sort
inline std::vector<ChaiTableRow> chaiParse(const std::vector<ChaiTableRow>& table) {
  static const std::map<std::string, long> quota = {{"uniref90", 10000}, {"uniprot", 50000},
                                                    {"bfd_uniclust", 1000000}, {"BFD", 5000}, {"mgnify", 5000}};
  std::map<std::string, std::vector<const ChaiTableRow*>> groups;   // (std::map: sorted by name, as groupby)
  for (auto& r : table) groups[r.source].push_back(&r);
  std::vector<const ChaiTableRow*> q;
  for (auto& g : groups) {
    auto it = quota.find(g.first);
    long take = (it == quota.end() ? 1000000 : it->second) - 1;
    for (long i = 0; i < (long)g.second.size() && i < take; ++i) q.push_back(g.second[i]);
  }
  std::vector<int> pri;
  for (auto* r : q) pri.push_back(chaiPriority(r->source));
  std::vector<ChaiTableRow> out;
  for (long i : npArgsortQuick(pri)) out.push_back(*q[i]);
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

inline ChaiJoined chaiJoin(const std::vector<ChaiContext>& chains, const std::vector<std::vector<int>>& tokenOf,
                           int tokens) {
  constexpr int PAD = 31;                    // chai's ':' (32) in this port's alphabet, whose gap 21 is chai's 31
  const long FULL_DEPTH = 16384, MAX_PAIRED = 8192;
  // prepair_ukey: (key, rank among the chain's rows with that key by edit distance to its query) -> row
  using Ukey = std::pair<int, int>;
  struct UkeyHash {
    size_t operator()(const Ukey& u) const {
      uint64_t x = ((uint64_t)(uint32_t)u.first << 32) ^ (uint32_t)u.second;
      x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; x ^= x >> 31;
      return (size_t)x;
    }
  };
  const Ukey QUERY{-999, -999};
  std::vector<std::unordered_map<Ukey, int, UkeyHash>> ukeys(chains.size());
  std::vector<std::vector<Ukey>> order(chains.size());
  for (size_t c = 0; c < chains.size(); ++c) {
    const ChaiContext& m = chains[c];
    std::unordered_map<int, std::vector<std::pair<int, int>>> byKey;   // key -> (edit distance, row)
    byKey.reserve((size_t)m.depth);
    const int* qRow = m.tokens.data();
    for (int r = 1; r < m.depth; ++r) {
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
      if (m.key[(size_t)r * m.width] < 0) continue;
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
  // Compact tok (0..31 -> uint8_t) & src (0..4 -> uint8_t) cut peak memory and speed up dedup hashing 4x.
  std::vector<uint8_t> tok((size_t)depth * tokens, (uint8_t)PAD), src((size_t)depth * tokens, 4);
  std::vector<int> del((size_t)depth * tokens, 0), key((size_t)depth * tokens, -1);
  std::vector<char> mask((size_t)depth * tokens, 0);
  for (size_t c = 0; c < chains.size(); ++c) {
    const ChaiContext& m = chains[c];
    const int* tokMap = tokenOf[c].data();
    for (size_t i = 0; i < rows[c].size(); ++i) {
      int r = rows[c][i];
      if (r < 0) continue;
      const size_t dstBase = i * tokens, srcBase = (size_t)r * m.width;
      for (int k = 0; k < m.width; ++k) {
        size_t at = dstBase + tokMap[k], from = srcBase + k;
        tok[at] = (uint8_t)m.tokens[from]; del[at] = m.deletions[from]; src[at] = (uint8_t)m.source[from];
        key[at] = m.key[from]; mask[at] = m.mask[from];
      }
    }
  }
  // drop_duplicates over the joined tokens: the first of each, in order
  struct RowHash {
    const uint8_t* base;
    size_t width;
    size_t operator()(int r) const {
      const uint8_t* p = base + (size_t)r * width;
      uint64_t h = 14695981039346656037ULL;
      size_t k = 0;
      for (; k + 8 <= width; k += 8) {
        uint64_t w; std::memcpy(&w, p + k, 8); h ^= w; h *= 1099511628211ULL;
      }
      for (; k < width; ++k) { h ^= p[k]; h *= 1099511628211ULL; }
      return (size_t)h;
    }
  };
  struct RowEq {
    const uint8_t* base;
    size_t width;
    bool operator()(int a, int b) const {
      return width == 0 || std::memcmp(base + (size_t)a * width, base + (size_t)b * width, width) == 0;
    }
  };
  std::unordered_set<int, RowHash, RowEq> distinct((size_t)depth + 1, RowHash{tok.data(), (size_t)tokens}, RowEq{tok.data(), (size_t)tokens});
  std::vector<int> keptRows;
  keptRows.reserve((size_t)depth);
  for (int r = 0; r < depth; ++r) {
    if (distinct.insert(r).second) keptRows.push_back(r);
  }
  j.depth = (int)keptRows.size();
  const size_t totalCells = (size_t)j.depth * tokens;
  j.tokens.resize(totalCells);
  j.deletions.resize(totalCells);
  j.mask.resize(totalCells);
  j.source.resize(totalCells);
  j.paired.resize(totalCells);
  for (int outR = 0; outR < j.depth; ++outR) {
    const int r = keptRows[outR];
    const size_t srcOff = (size_t)r * tokens, dstOff = (size_t)outR * tokens;
    std::memcpy(j.deletions.data() + dstOff, del.data() + srcOff, (size_t)tokens * sizeof(int));
    std::memcpy(j.mask.data() + dstOff, mask.data() + srcOff, (size_t)tokens);
    const int rowKey0 = key[srcOff];
    for (int t = 0; t < tokens; ++t) {
      const size_t at = srcOff + t, d = dstOff + t;
      j.tokens[d] = (int)tok[at];
      j.source[d] = mask[at] ? (int)src[at] : 4;
      j.paired[d] = mask[at] && key[at] >= 0 && key[at] == rowKey0 ? 1 : 0;
    }
  }
  return j;
}

}  // namespace lf
