// Alignments, as the page reads them: shared/input/a3m.js parseA3m, shared/input/chains.js's row-aligned merges,
// shared/af3/featurise/msa-features.js af3MsaFromA3m (the seeded row choice and the profile's rows) and the
// seeded generator it draws from (shared/af3/random.js uniformFrom).
#pragma once
#include <set>
#include <map>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ccd.h"
#include "tables.h"

namespace lf {

namespace detail {
inline bool allGaps(std::string_view sv) {
  for (char c : sv) if (c != '-') return false;
  return true;
}
inline bool isWsChar(unsigned char c) {
  static const std::array<uint8_t, 256> SPACE = [] {
    std::array<uint8_t, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = std::isspace(i) ? 1 : 0;
    return t;
  }();
  return SPACE[c] != 0;
}
}  // namespace detail

// uniformFrom(seed): an LCG, exact in 64-bit integers as JavaScript's doubles are exact below 2^53
struct Uniform {
  uint64_t state;
  static uint64_t seedBits(double seed) {
    if (!std::isfinite(seed)) return 0;
    double t = std::fmod(std::trunc(seed), 4294967296.0);
    if (t < 0) t += 4294967296.0;
    return (uint64_t)t & 0xFFFFFFFFu;
  }
  explicit Uniform(double seed) : state(seedBits(seed)) {}
  double operator()() {
    state = (state * 1664525u + 1013904223u) & 0xFFFFFFFFu;
    return (double)(state + 1) / 4294967297.0;
  }
};

struct A3m {
  std::vector<std::string> descriptions, raw, sequences;
  std::vector<std::vector<int>> deletions;
  int depth = 0, length = 0;
};

inline A3m parseA3m(const std::string& text, bool anyLetter = false) {
  static const std::array<uint8_t, 256> RESIDUE = [] {
    std::array<uint8_t, 256> t{};
    for (char c : std::string("ACDEFGHIKLMNPQRSTVWYX-")) t[(unsigned char)c] = 1;
    return t;
  }();
  static const std::array<uint8_t, 256> ANY_RESIDUE = [] {
    std::array<uint8_t, 256> t{};
    for (int c = 'A'; c <= 'Z'; ++c) t[c] = 1;
    t[(unsigned char)'-'] = 1;
    return t;
  }();
  static const std::array<uint8_t, 256> AMBIG = [] {
    std::array<uint8_t, 256> t{};
    t[(unsigned char)'B'] = 'D'; t[(unsigned char)'Z'] = 'E'; t[(unsigned char)'U'] = 'C';
    t[(unsigned char)'J'] = 'X'; t[(unsigned char)'O'] = 'X';
    return t;
  }();
  const auto& allowedTbl = anyLetter ? ANY_RESIDUE : RESIDUE;
  A3m a;
  int current = -1;
  const char* data = text.data();
  const size_t totalSize = text.size();
  for (size_t pos = 0; pos <= totalSize;) {
    const void* nl = pos < totalSize ? std::memchr(data + pos, '\n', totalSize - pos) : nullptr;
    size_t lineEnd = nl ? (size_t)((const char*)nl - data) : totalSize;
    size_t s = pos, e = lineEnd;
    if (e > s && data[e - 1] == '\r') --e;
    while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
    while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
    pos = lineEnd + 1;
    if (s == e || data[s] == '#') continue;
    if (data[s] == '>') {
      size_t ds = s + 1, de = e;
      while (ds < de && detail::isWsChar((unsigned char)data[ds])) ++ds;
      while (de > ds && detail::isWsChar((unsigned char)data[de - 1])) --de;
      if (ds == de) throw std::runtime_error("A3M contains an empty FASTA header");
      a.descriptions.emplace_back(data + ds, de - ds);
      a.raw.emplace_back();
      ++current;
      continue;
    }
    if (current < 0) throw std::runtime_error("A3M sequence data appears before the first FASTA header");
    for (size_t k = s; k < e; ++k)
      if (detail::isWsChar((unsigned char)data[k]))
        throw std::runtime_error("A3M sequence " + a.descriptions[current] + " contains whitespace");
    a.raw[current].append(data + s, e - s);
  }
  if (a.raw.empty()) throw std::runtime_error("A3M contains no sequences");
  a.sequences.reserve(a.raw.size());
  a.deletions.reserve(a.raw.size());
  for (size_t row = 0; row < a.raw.size(); ++row) {
    std::string& r = a.raw[row];
    if (r.empty()) throw std::runtime_error("A3M sequence " + a.descriptions[row] + " is empty");
    const size_t hint = row == 0 ? r.size() : a.sequences[0].size();
    std::string seq;
    std::vector<int> del;
    seq.reserve(hint);
    del.reserve(hint);
    int insertions = 0;
    const size_t rlen = r.size();
    char* rdata = r.data();
    for (size_t i = 0; i < rlen; ++i) {
      unsigned char c = (unsigned char)rdata[i];
      if (c >= 'a' && c <= 'z') { ++insertions; continue; }
      if (!anyLetter) {   // a3m.js AMBIGUOUS: B, Z to the acid, U to cysteine, J, O to unknown (AF2's and AF3's maps)
        unsigned char to = AMBIG[c];
        if (to) { c = to; rdata[i] = (char)to; }
      }
      if (c > 127 || !allowedTbl[c]) {
        throw std::runtime_error("A3M sequence " + a.descriptions[row] + " contains invalid residue \"" + std::string(1, (char)c) + "\"");
      }
      seq.push_back((char)c);
      del.push_back(insertions);
      insertions = 0;
    }
    a.sequences.push_back(std::move(seq));
    a.deletions.push_back(std::move(del));
  }
  a.length = (int)a.sequences[0].size();
  if (a.length == 0 || a.sequences[0].find('-') != std::string::npos)
    throw std::runtime_error("the first A3M sequence must be a non-empty, ungapped query");
  for (size_t row = 0; row < a.sequences.size(); ++row)
    if ((int)a.sequences[row].size() != a.length)
      throw std::runtime_error("A3M row " + a.descriptions[row] + " has aligned length " + std::to_string(a.sequences[row].size())
                               + "; expected " + std::to_string(a.length));
  a.depth = (int)a.sequences.size();
  return a;
}

inline void validateA3mQuery(const std::string& text, const std::string& query, bool anyLetter = false) {
  const auto parsed = parseA3m(text, anyLetter);
  // Use the same ambiguity normalization as the consuming parser; RNA U must stay U.
  if (parsed.sequences[0] != parseA3m(">query\n" + query + "\n", anyLetter).sequences[0])
    throw std::runtime_error("MSA query is not its sequence");
}

// A trailing insertion would count toward the next chain's first column.
inline void trimTrailingInsertions(std::string& row) {
  while (!row.empty() && row.back() >= 'a' && row.back() <= 'z') row.pop_back();
}

// mergeRowAlignedChainA3ms: each chain's rows side by side, row k beside row k, a short one padded with gaps
inline std::string mergeRowAlignedChainA3ms(const std::vector<std::string>& texts, bool anyLetter = false) {
  if (texts.empty()) throw std::runtime_error("at least one chain A3M is required");
  std::vector<A3m> al;
  al.reserve(texts.size());
  for (auto& t : texts) al.push_back(parseA3m(t, anyLetter));
  int depth = 0;
  size_t estLen = 0;
  std::vector<std::string> gapPad(al.size()), chainPrefix(al.size());
  for (size_t c = 0; c < al.size(); ++c) {
    depth = std::max(depth, al[c].depth);
    gapPad[c].assign((size_t)al[c].length, '-');
    chainPrefix[c] = (c ? " " : "") + std::to_string(c + 1) + ":";
    estLen += (size_t)al[c].length + 24;
  }
  std::string out, label, parts;
  out.reserve((size_t)depth * estLen);
  parts.reserve(estLen);
  for (int row = 0; row < depth; ++row) {
    label.clear(); parts.clear();
    for (size_t c = 0; c < al.size(); ++c) {
      trimTrailingInsertions(parts);
      if (row < al[c].depth) parts += al[c].raw[row];
      else parts += gapPad[c];
      if (row > 0) {
        label += chainPrefix[c];
        if (row < al[c].depth) label += al[c].descriptions[row];
        else label += '-';
      }
    }
    out += '>';
    if (row == 0) out += "query";
    else out += label;
    out += '\n';
    out += parts;
    out += '\n';
  }
  return out;
}

// chains.js uniprotSpecies: AF3's ExtractSpeciesIds - `sp|ID|NAME_SPECIES` / `tr|...`, "" for anything else
inline std::string_view uniprotSpeciesView(std::string_view description) {
  size_t a = 0, b = description.size();
  while (a < b && detail::isWsChar((unsigned char)description[a])) ++a;
  while (b > a && detail::isWsChar((unsigned char)description[b - 1])) --b;
  std::string_view part = description.substr(a, b - a);
  size_t sp = part.find(' ');
  if (sp != std::string_view::npos) part = part.substr(0, sp);
  if (part.size() < 3 || (part.compare(0, 3, "sp|") != 0 && part.compare(0, 3, "tr|") != 0)) return {};
  size_t b1 = 2;
  size_t b2 = part.find('|', b1 + 1);
  if (b2 == std::string_view::npos || part.find('|', b2 + 1) != std::string_view::npos) return {};
  std::string_view f1 = part.substr(b1 + 1, b2 - b1 - 1);
  if (f1.find('-') != std::string_view::npos) return {};
  std::string_view f2 = part.substr(b2 + 1);
  size_t underscore = f2.find('_');
  if (underscore == std::string_view::npos) return {};
  std::string_view species = f2.substr(underscore + 1);
  size_t u2 = species.find('_');
  if (u2 != std::string_view::npos) species = species.substr(0, u2);
  size_t sl = species.find('/');
  if (sl != std::string_view::npos) species = species.substr(0, sl);
  return species;
}
inline std::string uniprotSpecies(const std::string& description) {
  return std::string(uniprotSpeciesView(description));
}

// chains.js pairA3msBySpecies: AF3's create_paired_features over per-chain paired A3Ms; empty (no value) when no
// chain names a species. `picked` gets each paired row's record in every chain (-1: none)
inline bool pairA3msBySpecies(const std::vector<std::string>& texts, bool anyLetter, const std::vector<bool>& pairable,
                              std::string& out, std::vector<std::vector<int>>* picked = nullptr) {
  const int maxHits = 600, maxRows = 8192;
  std::vector<A3m> al;
  al.reserve(texts.size());
  for (auto& t : texts) al.push_back(parseA3m(t, anyLetter));
  std::vector<std::unordered_map<std::string_view, std::vector<int>>> speciesRows(al.size());
  bool any = false;
  for (size_t c = 0; c < al.size(); ++c) {
    if (!pairable.empty() && !pairable[c]) continue;
    speciesRows[c].reserve((size_t)al[c].depth);
    for (int row = 1; row < al[c].depth; ++row) {
      std::string_view sp = uniprotSpeciesView(al[c].descriptions[row]);
      if (sp.empty()) continue;
      speciesRows[c][sp].push_back(row);
      any = true;
    }
  }
  if (!any) return false;
  std::vector<std::string_view> order;   // chain by chain, each chain's species sorted (the JS Map's insertion order)
  std::unordered_map<std::string_view, int> chainsOf, minHits;
  for (auto& rows : speciesRows) {
    std::vector<std::string_view> keys;
    keys.reserve(rows.size());
    for (auto& kv : rows) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (auto sp : keys) {
      auto& list = rows[sp];
      auto [it, inserted] = chainsOf.emplace(sp, 0);
      if (inserted) { order.push_back(sp); minHits[sp] = maxHits; }
      it->second += 1;
      int& mh = minHits[sp];
      if ((int)list.size() < mh) mh = (int)list.size();
    }
  }
  std::map<int, std::vector<std::string_view>, std::greater<int>> byCount;
  for (auto sp : order) if (chainsOf[sp] > 1) byCount[chainsOf[sp]].push_back(sp);
  std::vector<std::vector<int>> selected{std::vector<int>(al.size(), 0)};
  int seen = 0;
  for (auto& [count, list] : byCount) {
    std::vector<std::vector<int>> block;
    for (auto sp : list) {
      int mh = minHits[sp];
      std::vector<const std::vector<int>*> ptrs(al.size(), nullptr);
      for (size_t c = 0; c < al.size(); ++c) {
        auto f = speciesRows[c].find(sp);
        if (f != speciesRows[c].end()) ptrs[c] = &f->second;
      }
      for (int k = 0; k < mh; ++k) {
        std::vector<int> row(al.size());
        for (size_t c = 0; c < al.size(); ++c) row[c] = ptrs[c] ? (*ptrs[c])[k] : -1;
        block.push_back(std::move(row));
      }
    }
    std::vector<double> key;
    key.reserve(block.size());
    for (auto& row : block) { double p = 1; for (int i : row) p = p * (double)std::abs(i); key.push_back(p); }
    std::vector<int> at(block.size());
    for (size_t i = 0; i < at.size(); ++i) at[i] = (int)i;
    std::stable_sort(at.begin(), at.end(), [&](int a, int b) { return key[a] < key[b]; });
    for (int i : at) selected.push_back(std::move(block[i]));
    seen += (int)block.size();
    if (seen >= maxRows) break;
  }
  if ((int)selected.size() > maxRows) selected.resize(maxRows);
  std::vector<std::string> gapPad(al.size()), chainPrefix(al.size());
  size_t estLen = 0;
  for (size_t c = 0; c < al.size(); ++c) {
    gapPad[c].assign((size_t)al[c].length, '-');
    chainPrefix[c] = (c ? " " : "") + std::to_string(c + 1) + ":";
    estLen += (size_t)al[c].length + 24;
  }
  out.clear();
  out.reserve(selected.size() * estLen);
  std::string parts, label;
  parts.reserve(estLen);
  bool first = true;
  for (auto& row : selected) {
    parts.clear(); label.clear();
    for (size_t c = 0; c < al.size(); ++c) {
      trimTrailingInsertions(parts);
      if (row[c] < 0) parts += gapPad[c];
      else parts += al[c].raw[row[c]];
      label += chainPrefix[c];
      if (row[c] < 0) label += '-';
      else label += al[c].descriptions[row[c]];
    }
    if (!first && std::none_of(parts.begin(), parts.end(), [](char ch) { return ch >= 'A' && ch <= 'Z'; })) continue;
    out += '>';
    if (first) out += "query";
    else out += label;
    out += '\n';
    out += parts;
    out += '\n';
    first = false;
  }
  if (picked) *picked = std::move(selected);
  return true;
}

// That pairing written back into each chain's own A3Ms, for the pools that read row k of every chain as one organism; a
// hit with no partner joins its chain's unpaired rows. Only for raw hit lists: some row names two species, and the depths
// are unequal (unless the pool refuses those) or at the pipeline's cap. Anything else stays as given, and returns false
// (training: the lists are known to be raw, so either a row of two species or unequal depths is enough)
inline bool rowAlignBySpecies(const std::vector<std::vector<int>>& picked, bool refusesUnequal, bool training,
                              std::vector<std::string>& paired, std::vector<std::string>& unpaired) {
  const int pipelineCap = 50000;             // (AF3's data/pipeline.py: its UniProt search's max_sequences)
  std::vector<A3m> al;
  for (auto& t : paired) al.push_back(t.empty() ? A3m{} : parseA3m(t, true));
  std::set<int> depths;
  std::map<int, std::string> speciesOf;      // each row's, in the first chain that names one
  bool mixed = false;
  for (auto& a : al) {
    if (a.depth > 1) depths.insert(a.depth);
    for (int row = 1; row < a.depth && !mixed; ++row) {
      const std::string species = uniprotSpecies(a.descriptions[row]);
      mixed = !species.empty() && speciesOf.emplace(row, species).first->second != species;
    }
  }
  if (training ? !mixed && depths.size() < 2 : !mixed || (depths.size() > 1 ? refusesUnequal : *depths.begin() < pipelineCap)) return false;
  for (size_t c = 0; c < al.size(); ++c) {
    const A3m& a = al[c];
    if (a.depth < 2) continue;
    auto record = [&](int row) { return ">" + a.descriptions[row] + "\n" + a.raw[row] + "\n"; };
    std::set<int> used;
    paired[c].clear();
    for (auto& row : picked) {
      paired[c] += row[c] < 0 ? ">-\n" + std::string(a.length, '-') + "\n" : record(row[c]);
      used.insert(row[c]);
    }
    unpaired[c] += unpaired[c].empty() ? record(0) : "\n";
    for (int row = 1; row < a.depth; ++row) if (!used.count(row)) unpaired[c] += record(row);
  }
  return true;
}

// The alignment af3MsaFromA3m reads: one text, or a paired and an unpaired block (each may be absent)
struct Alignment {
  bool present = false;            // null alignment: no rows at all
  bool blocks = false;             // {paired, unpaired} rather than one text
  std::string single;
  bool hasPaired = false, hasUnpaired = false, hasUnpairedProfile = false;
  std::string paired, unpaired, unpairedProfile;   // the profile's own rows: the search's block before deduplication
};

struct MsaRows {
  std::vector<std::vector<int8_t>> msa;
  std::vector<std::vector<uint8_t>> deletionMatrix;
  std::vector<std::vector<int>> profileMsa;
  std::vector<std::vector<float>> profileDeletionMatrix;
  bool hasProfile = false;
  int unpairedFrom = 0;
};

// AF3_RNA_MSA_CODES / AF3_DNA_MSA_CODES: every letter 30 but the kind's four, the gap 21
inline int nucleicMsaCode(const std::string& kind, char c) {
  if (c == '-') return 21;
  if (kind == "rna") { if (c == 'A') return 22; if (c == 'G') return 23; if (c == 'C') return 24; if (c == 'U') return 25; }
  else { if (c == 'A') return 26; if (c == 'G') return 27; if (c == 'C') return 28; if (c == 'T') return 29; }
  return (c >= 'A' && c <= 'Z') ? 30 : -1;
}

// msa-features.js capMainMsa: EACH CHAIN'S OWN rows (its query, then every row whose segment is not a pad), the first
// `cap` of them, deduplicated on the aligned segment, the chains stacked side by side again (the block is dense, AF3's
// layout: a row is not one chain's). Protein and RNA chains; a DNA chain's rows pass through. keepRepeats: the first
// `cap` as they are - OpenFold3 0.4.5 (openfold3), whose main MSA has no np.unique; 0.5.0 (openbind0) added it
inline A3m capMainMsa(const A3m& parsed, int cap, const std::vector<int>* chainOfColumn,
                      const std::vector<std::string>* columnKinds = nullptr, bool keepRepeats = false) {
  // (a chain per column: an alignment wider than the chains it is read against - another query's - would read past
  // the map, and which garbage it read decided the rows kept)
  if (chainOfColumn && (int)chainOfColumn->size() < parsed.length)
    throw std::runtime_error("the alignment has " + std::to_string(parsed.length) + " columns and the chains " +
                             std::to_string(chainOfColumn->size()) + ": it is not this sequence's alignment");
  struct Range { int chain, from, to; };
  std::vector<Range> ranges;
  for (int c = 0; c < parsed.length; ++c) {
    int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
    if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
    ranges.back().to = c + 1;
  }
  std::vector<std::vector<int>> lists;
  lists.reserve(ranges.size());
  bool identity = true;
  for (auto& r : ranges) {
    const bool capped = !(columnKinds && (*columnKinds)[r.from] == "dna");
    const int w = r.to - r.from;
    std::vector<int> kept;
    if (capped) {
      const int limit = std::min(cap, parsed.depth);
      kept.reserve((size_t)limit);
      std::unordered_set<std::string_view> seen;
      seen.reserve((size_t)limit);
      int taken = 0;
      for (int row = 0; row < parsed.depth && taken < cap; ++row) {
        std::string_view sv(parsed.sequences[row].data() + r.from, (size_t)w);
        if (row > 0 && detail::allGaps(sv)) continue;
        ++taken;
        if (keepRepeats || seen.insert(sv).second) kept.push_back(row);
      }
    } else {
      kept.reserve((size_t)parsed.depth);
      for (int row = 0; row < parsed.depth; ++row) {
        std::string_view sv(parsed.sequences[row].data() + r.from, (size_t)w);
        if (row > 0 && detail::allGaps(sv)) continue;
        kept.push_back(row);
      }
    }
    if ((int)kept.size() != parsed.depth) identity = false;
    else for (int row = 0; row < parsed.depth; ++row) if (kept[row] != row) { identity = false; break; }
    lists.push_back(std::move(kept));
  }
  if (identity) return parsed;
  int depth = 0;
  for (auto& l : lists) depth = std::max(depth, (int)l.size());
  A3m out; out.length = parsed.length; out.depth = depth;
  out.descriptions.reserve((size_t)depth); out.raw.reserve((size_t)depth);
  out.sequences.reserve((size_t)depth); out.deletions.reserve((size_t)depth);
  for (int row = 0; row < depth; ++row) {
    std::string seq((size_t)parsed.length, '-');
    std::vector<int> del((size_t)parsed.length, 0);
    for (size_t k = 0; k < ranges.size(); ++k) {
      if (row < (int)lists[k].size()) {
        const int src = lists[k][row];
        const int from = ranges[k].from, w = ranges[k].to - from;
        std::memcpy(seq.data() + from, parsed.sequences[src].data() + from, (size_t)w);
        std::memcpy(del.data() + from, parsed.deletions[src].data() + from, (size_t)w * sizeof(int));
      }
    }
    out.descriptions.push_back("row " + std::to_string(row));
    out.raw.push_back(seq);
    out.sequences.push_back(std::move(seq));
    out.deletions.push_back(std::move(del));
  }
  if (depth == parsed.depth && out.sequences == parsed.sequences) return parsed;
  return out;
}

// msa-features.js pairedIntoUnpaired: protenix's unpaired MSA - each protein chain's paired rows, then its unpaired
// rows (a pad past the query skipped), deduplicated on the aligned row, the chains stacked side by side again
inline A3m pairedIntoUnpaired(const A3m* unpaired, const A3m* paired, const std::vector<int>* chainOfColumn,
                              const std::vector<std::string>* columnKinds, int dedupe = 1) {   // 0 none, 1 rows, 2 letters
  const A3m& base = unpaired ? *unpaired : *paired;
  int length = base.length;
  struct Range { int chain, from, to; };
  std::vector<Range> ranges;
  for (int column = 0; column < length; ++column) {
    int chain = chainOfColumn ? (*chainOfColumn)[column] : 0;
    if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, column, column});
    ranges.back().to = column + 1;
  }
  struct Ref { const A3m* src; int row; };
  std::vector<std::vector<Ref>> lists;
  lists.reserve(ranges.size());
  std::string keyBuf;
  for (auto& range : ranges) {
    const int from = range.from, w = range.to - from;
    bool protein = !columnKinds || from >= (int)columnKinds->size() || (*columnKinds)[from] == "protein";
    const size_t est = (size_t)((protein && paired ? paired->depth : 0) + (unpaired ? unpaired->depth : 0));
    std::vector<Ref> kept;
    kept.reserve(est);
    if (protein && dedupe == 1) {
      std::unordered_set<std::string_view> seen;
      seen.reserve(est);
      if (paired) for (int row = 0; row < paired->depth; ++row) {
        std::string_view sv(paired->sequences[row].data() + from, (size_t)w);
        if (seen.insert(sv).second) kept.push_back({paired, row});
      }
      if (unpaired) for (int row = 0; row < unpaired->depth; ++row) {
        std::string_view sv(unpaired->sequences[row].data() + from, (size_t)w);
        if (row > 0 && detail::allGaps(sv)) continue;
        if (seen.insert(sv).second) kept.push_back({unpaired, row});
      }
    } else if (protein && dedupe == 2) {
      std::unordered_set<std::string> seen;
      seen.reserve(est);
      auto add = [&](const A3m* src, int row) {
        const char* p = src->sequences[row].data() + from;
        keyBuf.clear();
        keyBuf.reserve((size_t)w);
        for (int i = 0; i < w; ++i) if (p[i] != '-') keyBuf.push_back(p[i]);
        if (seen.find(keyBuf) == seen.end()) {
          seen.emplace(keyBuf);
          kept.push_back({src, row});
        }
      };
      if (paired) for (int row = 0; row < paired->depth; ++row) add(paired, row);
      if (unpaired) for (int row = 0; row < unpaired->depth; ++row) {
        std::string_view sv(unpaired->sequences[row].data() + from, (size_t)w);
        if (row > 0 && detail::allGaps(sv)) continue;
        add(unpaired, row);
      }
    } else {
      if (protein && paired) for (int row = 0; row < paired->depth; ++row) kept.push_back({paired, row});
      if (unpaired)   // (without the dedupe - rf3's - the unpaired block's own query is skipped after the paired rows)
        for (int row = dedupe || !protein || !paired ? 0 : 1; row < unpaired->depth; ++row) {
          std::string_view sv(unpaired->sequences[row].data() + from, (size_t)w);
          if (row > 0 && detail::allGaps(sv)) continue;
          kept.push_back({unpaired, row});
        }
    }
    lists.push_back(std::move(kept));
  }
  int depth = 0;
  for (auto& rows : lists) depth = std::max(depth, (int)rows.size());
  A3m out;
  out.length = length; out.depth = depth;
  out.descriptions.reserve((size_t)depth); out.raw.reserve((size_t)depth);
  out.sequences.reserve((size_t)depth); out.deletions.reserve((size_t)depth);
  for (int row = 0; row < depth; ++row) {
    std::string sequence((size_t)length, '-');
    std::vector<int> deletions((size_t)length, 0);
    for (size_t k = 0; k < ranges.size(); ++k) {
      if (row < (int)lists[k].size()) {
        const Ref ref = lists[k][row];
        const int from = ranges[k].from, w = ranges[k].to - from;
        std::memcpy(sequence.data() + from, ref.src->sequences[ref.row].data() + from, (size_t)w);
        std::memcpy(deletions.data() + from, ref.src->deletions[ref.row].data() + from, (size_t)w * sizeof(int));
      }
    }
    out.descriptions.push_back("row " + std::to_string(row));
    out.raw.push_back(sequence);
    out.sequences.push_back(std::move(sequence));
    out.deletions.push_back(std::move(deletions));
  }
  return out;
}

// msa-features.js pairedByHits: a complex's paired rows as AF3's species pairing keeps them (rows being the species):
// the query, then rows with a hit in at least two chains, those in more chains first, then in their own order
inline A3m pairedByHits(const A3m& paired, const std::vector<int>* chainOfColumn) {
  struct Range { int chain, from, to; };
  std::vector<Range> ranges;
  for (int c = 0; c < paired.length; ++c) {
    int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
    if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
    ranges.back().to = c + 1;
  }
  std::vector<std::pair<int, int>> order;   // (row, hits)
  for (int row = 1; row < paired.depth; ++row) {
    int k = 0;
    for (auto& r : ranges) {
      const std::string& s = paired.sequences[row];
      for (int c = r.from; c < r.to; ++c) if (s[c] != '-') { ++k; break; }
    }
    if (k >= 2) order.push_back({row, k});
  }
  std::stable_sort(order.begin(), order.end(), [](auto& a, auto& b) { return a.second > b.second; });
  std::vector<int> keep{0};
  for (auto& o : order) keep.push_back(o.first);
  bool same = (int)keep.size() == paired.depth;
  for (size_t i = 0; same && i < keep.size(); ++i) same = keep[i] == (int)i;
  if (same) return paired;
  A3m out; out.length = paired.length; out.depth = (int)keep.size();
  for (int r : keep) {
    out.descriptions.push_back(paired.descriptions[r]); out.raw.push_back(paired.raw[r]);
    out.sequences.push_back(paired.sequences[r]); out.deletions.push_back(paired.deletions[r]);
  }
  return out;
}

// msa-features.js dedupeUnpairedAgainstPaired: AF3's resolve_msa_overlaps on a complex - each chain's unpaired rows that
// repeat its query or one of its paired rows (its own columns, code for code: `keyOf`) dropped, the chains stacked side
// by side again. keepGapRows: in a job's own unpairedMsa a gap row holds a hand-paired row's place, and AF3 keeps it
template <class KeyOf>
inline A3m dedupeUnpairedAgainstPaired(const A3m& unpaired, const A3m* paired, const std::vector<int>* chainOfColumn,
                                       KeyOf keyOf, bool keepGapRows = false, int pairedLimit = -1) {
  struct Range { int chain, from, to; };
  std::vector<Range> ranges;
  for (int c = 0; c < unpaired.length; ++c) {
    int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
    if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
    ranges.back().to = c + 1;
  }
  const int pDepth = paired ? (pairedLimit >= 0 ? std::min(paired->depth, pairedLimit) : paired->depth) : 0;
  std::vector<std::vector<int>> lists;
  lists.reserve(ranges.size());
  for (auto& r : ranges) {
    const int from = r.from, w = r.to - from;
    std::unordered_set<std::string> seen;
    seen.reserve((size_t)pDepth + 1);
    seen.insert(keyOf(unpaired.sequences[0], r.from, r.to));
    for (int row = 0; row < pDepth; ++row) seen.insert(keyOf(paired->sequences[row], r.from, r.to));
    std::vector<int> rows;
    rows.reserve((size_t)std::max(0, unpaired.depth - 1));
    for (int row = 1; row < unpaired.depth; ++row) {
      std::string_view sv(unpaired.sequences[row].data() + from, (size_t)w);
      if (!keepGapRows && detail::allGaps(sv)) continue;          // (a pad)
      if (seen.count(keyOf(unpaired.sequences[row], r.from, r.to))) continue;
      rows.push_back(row);
    }
    while (!rows.empty() && detail::allGaps(std::string_view(unpaired.sequences[rows.back()].data() + from, (size_t)w)))
      rows.pop_back();   // (pads either way)
    lists.push_back(std::move(rows));
  }
  int depth = 0;
  for (auto& l : lists) depth = std::max(depth, (int)l.size());
  A3m out; out.length = unpaired.length; out.depth = depth;
  out.descriptions.reserve((size_t)depth); out.raw.reserve((size_t)depth);
  out.sequences.reserve((size_t)depth); out.deletions.reserve((size_t)depth);
  for (int row = 0; row < depth; ++row) {
    std::string seq((size_t)unpaired.length, '-');
    std::vector<int> del((size_t)unpaired.length, 0);
    for (size_t k = 0; k < ranges.size(); ++k) {
      if (row < (int)lists[k].size()) {
        const int src = lists[k][row];
        const int from = ranges[k].from, w = ranges[k].to - from;
        std::memcpy(seq.data() + from, unpaired.sequences[src].data() + from, (size_t)w);
        std::memcpy(del.data() + from, unpaired.deletions[src].data() + from, (size_t)w * sizeof(int));
      }
    }
    out.descriptions.push_back("row " + std::to_string(row));
    out.raw.push_back(seq);
    out.sequences.push_back(std::move(seq));
    out.deletions.push_back(std::move(del));
  }
  return out;
}

inline MsaRows af3MsaFromA3m(const Alignment& alignment, const std::vector<std::string>* columnKinds,
                             int mainMsaCap = 0, const std::vector<int>* chainOfColumn = nullptr,
                             bool protenixUnpairedMsa = false, bool rf3ProfileMsa = false, bool if2ProfileMsa = false,
                             int pairing = -1, const std::string* expectedQuery = nullptr,   // (pairing: AF3's need_msa_pairing)
                             bool mainMsaKeepRepeats = false, bool dedupeUnpaired = false) {
  static const std::array<int8_t, 256> PROT_LUT = [] {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) { int c = af3MsaCode((char)i); t[i] = (int8_t)(c >= 0 ? c : 20); }
    return t;
  }();
  static const std::array<int8_t, 256> RNA_LUT = [] {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) { int c = nucleicMsaCode("rna", (char)i); t[i] = (int8_t)(c >= 0 ? c : 30); }
    return t;
  }();
  static const std::array<int8_t, 256> DNA_LUT = [] {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) { int c = nucleicMsaCode("dna", (char)i); t[i] = (int8_t)(c >= 0 ? c : 30); }
    return t;
  }();
  std::vector<uint8_t> colKind;
  if (columnKinds) {
    colKind.resize(columnKinds->size(), 0);
    for (size_t c = 0; c < columnKinds->size(); ++c) {
      if ((*columnKinds)[c] == "rna") colKind[c] = 1;
      else if ((*columnKinds)[c] == "dna") colKind[c] = 2;
    }
  }
  auto codeOfChar = [&](unsigned char ch, int column) -> int8_t {
    if (colKind.empty()) return PROT_LUT[ch];
    const uint8_t k = colKind[column];
    return k == 0 ? PROT_LUT[ch] : k == 1 ? RNA_LUT[ch] : DNA_LUT[ch];
  };
  auto codeOf = [&](const std::string& aligned, int column) -> int {
    return (int)codeOfChar((unsigned char)aligned[column], column);
  };
  struct Parsed { bool ok = false; A3m a; };
  auto isBlank = [](const std::string& s) {
    for (unsigned char c : s) if (!detail::isWsChar(c)) return false;
    return true;
  };
  auto parse = [&](bool has, const std::string& text) {
    Parsed p;
    if (!has || isBlank(text)) return p;
    p.a = parseA3m(text, columnKinds != nullptr);
    if (columnKinds && p.a.length != (int)columnKinds->size())
      throw std::runtime_error("the alignment is " + std::to_string(p.a.length) + " columns and its chains " + std::to_string(columnKinds->size()));
    if (expectedQuery) {
      if (p.a.length != (int)expectedQuery->size()) throw std::runtime_error("MSA query has wrong aligned length");
      for (int c = 0; c < p.a.length; ++c)
        if (codeOf(p.a.sequences[0], c) != codeOf(*expectedQuery, c)) throw std::runtime_error("MSA query is not its sequence");
    }
    p.ok = true;
    return p;
  };
  Parsed paired = alignment.blocks ? parse(alignment.hasPaired, alignment.paired) : Parsed{};
  Parsed unpaired = alignment.blocks ? parse(alignment.hasUnpaired, alignment.unpaired) : parse(true, alignment.single);
  Parsed profileBlock = alignment.blocks ? parse(alignment.hasUnpairedProfile, alignment.unpairedProfile) : Parsed{};
  if (mainMsaCap > 0) {                           // (openbind0's main MSA: the unpaired block and the profile's rows)
    if (unpaired.ok) unpaired.a = capMainMsa(unpaired.a, mainMsaCap, chainOfColumn, columnKinds, mainMsaKeepRepeats);
    if (profileBlock.ok) profileBlock.a = capMainMsa(profileBlock.a, mainMsaCap, chainOfColumn, columnKinds, mainMsaKeepRepeats);
  }
  if (protenixUnpairedMsa && (unpaired.ok || paired.ok)) {   // (protenix, opendde: pairedIntoUnpaired)
    const A3m* p = paired.ok ? &paired.a : nullptr;
    unpaired.a = pairedIntoUnpaired(unpaired.ok ? &unpaired.a : nullptr, p, chainOfColumn, columnKinds); unpaired.ok = true;
    if (profileBlock.ok) profileBlock.a = pairedIntoUnpaired(&profileBlock.a, p, chainOfColumn, columnKinds);
  }
  // helixfold3: each protein chain's unpaired rows deduplicated ignoring insertions (AF2's make_msa_features; colabfold-jax
  // model_features.py dedupe_unpaired_msa), the paired block as given
  if (dedupeUnpaired && unpaired.ok) {
    unpaired.a = pairedIntoUnpaired(&unpaired.a, nullptr, chainOfColumn, columnKinds);
    if (profileBlock.ok) profileBlock.a = pairedIntoUnpaired(&profileBlock.a, nullptr, chainOfColumn, columnKinds);
  }
  if (rf3ProfileMsa && paired.ok) {   // (rf3: the profile over each chain's query, paired and unpaired rows - msa-features.js)
    profileBlock.a = pairedIntoUnpaired(profileBlock.ok ? &profileBlock.a : (unpaired.ok ? &unpaired.a : nullptr), &paired.a,
                                        chainOfColumn, columnKinds, 0);
    profileBlock.ok = true;
  }
  if (if2ProfileMsa && paired.ok) {   // (intellifold2: each chain's own sequences, repeats gone - msa-features.js)
    profileBlock.a = pairedIntoUnpaired(profileBlock.ok ? &profileBlock.a : (unpaired.ok ? &unpaired.a : nullptr), &paired.a,
                                        chainOfColumn, columnKinds, 2);
    profileBlock.ok = true;
  }
  auto fillProfile = [&](MsaRows& out, const Parsed& prof) {
    if (!prof.ok) return;
    const int L = prof.a.length;
    out.profileMsa.reserve((size_t)prof.a.depth);
    out.profileDeletionMatrix.reserve((size_t)prof.a.depth);
    for (int row = 0; row < prof.a.depth; ++row) {
      std::vector<int> codes((size_t)L);
      const char* s = prof.a.sequences[row].data();
      if (colKind.empty()) {
        for (int c = 0; c < L; ++c) codes[c] = (int)PROT_LUT[(unsigned char)s[c]];
      } else {
        for (int c = 0; c < L; ++c) codes[c] = (int)codeOfChar((unsigned char)s[c], c);
      }
      out.profileMsa.push_back(std::move(codes));
      out.profileDeletionMatrix.emplace_back(prof.a.deletions[row].begin(), prof.a.deletions[row].end());
    }
  };
  // 🔴 OpenBind-0 IS OpenFold3 v0.5.0, AND ITS PAIRED ROWS ARE NOT AF3's: a precomputed (ColabFold) paired alignment is
  // taken AS GIVEN - row-aligned by the server, cropped to max_rows_paired 8,191 with no hit filter - behind one query
  // row, and each chain's main rows (capped and deduplicated above, as create_main does) lose those its own paired rows
  // repeat, the stack cut at max_rows 16,384 (sample_processing/msa.py create_paired_from_precomputed, create_main;
  // featurization/msa.py). AF3's two-chain hit rule had cut 9yw4's paired block to 6,443 rows where OpenFold3 keeps
  // 8,191; held to OpenFold3's own featuriser row for row.
  if (mainMsaCap > 0 && paired.ok && pairing != 0) {
    const int maxRows = 16384, maxPaired = 8191;
    struct Range { int from, to; };
    std::vector<Range> ranges;
    for (int c = 0, last = -1; c < paired.a.length; ++c) {
      int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
      if (ranges.empty() || chain != last) ranges.push_back({c, c});
      ranges.back().to = c + 1; last = chain;
    }
    const int nPaired = std::min(paired.a.depth, maxPaired);   // (its own query, row 0, included: create_paired's truncate)
    MsaRows out;
    const A3m& query = unpaired.ok ? unpaired.a : paired.a;   // (its row: the exporter's own query row 0, above these)
    const int L = paired.a.length;
    std::vector<std::vector<int>> lists;
    lists.reserve(ranges.size());
    int depth = 0;
    for (auto& r : ranges) {
      const int from = r.from, w = r.to - from;
      // (the query is its own row above: a main row repeating it goes too)
      std::unordered_set<std::string_view> inPaired;
      inPaired.reserve((size_t)nPaired + 1);
      inPaired.emplace(query.sequences[0].data() + from, (size_t)w);
      for (int row = 0; row < nPaired; ++row) inPaired.emplace(paired.a.sequences[row].data() + from, (size_t)w);
      std::vector<int> rows;
      if (unpaired.ok) {
        rows.reserve((size_t)unpaired.a.depth);
        for (int row = 0; row < unpaired.a.depth; ++row) {
          std::string_view sv(unpaired.a.sequences[row].data() + from, (size_t)w);
          if (row > 0 && detail::allGaps(sv)) continue;    // (capMainMsa's pad)
          if (inPaired.count(sv)) continue;
          rows.push_back(row);
        }
      }
      depth = std::max(depth, (int)rows.size());
      lists.push_back(std::move(rows));
    }
    depth = std::min(depth, std::max(0, maxRows - nPaired - 1));
    out.msa.reserve((size_t)(nPaired + depth));
    out.deletionMatrix.reserve((size_t)(nPaired + depth));
    for (int row = 0; row < nPaired; ++row) {
      std::vector<int8_t> codes((size_t)L);
      const char* s = paired.a.sequences[row].data();
      for (int c = 0; c < L; ++c) codes[c] = codeOfChar((unsigned char)s[c], c);
      out.msa.push_back(std::move(codes));
      std::vector<uint8_t> d((size_t)L);
      const int* srcD = paired.a.deletions[row].data();
      for (int c = 0; c < L; ++c) d[c] = (uint8_t)std::min(srcD[c], 255);
      out.deletionMatrix.push_back(std::move(d));
    }
    out.unpairedFrom = depth == 0 ? 0 : (int)out.msa.size() + 1;
    for (int row = 0; row < depth; ++row) {
      std::vector<int8_t> codes((size_t)L, (int8_t)21);
      std::vector<uint8_t> d((size_t)L, 0);
      for (size_t k = 0; k < ranges.size(); ++k) {
        if (row < (int)lists[k].size()) {
          const int src = lists[k][row];
          const int from = ranges[k].from, to = ranges[k].to;
          const char* s = unpaired.a.sequences[src].data();
          const int* srcD = unpaired.a.deletions[src].data();
          for (int c = from; c < to; ++c) {
            codes[c] = codeOfChar((unsigned char)s[c], c);
            d[c] = (uint8_t)std::min(srcD[c], 255);
          }
        }
      }
      out.msa.push_back(std::move(codes));
      out.deletionMatrix.push_back(std::move(d));
    }
    fillProfile(out, profileBlock.ok ? profileBlock : unpaired);
    out.hasProfile = true;
    return out;
  }
  MsaRows out;
  // Fill profile from the pre-dedup unpaired block (or separate profile block) before dedupe mutates unpaired.a,
  // avoiding a full deep copy of `unpaired`.
  fillProfile(out, profileBlock.ok ? profileBlock : unpaired);
  // AF3's pairing rule (msa-features.js): no paired MSA without it; with it each chain's unpaired rows that repeat its
  // query or a paired row go. Protenix's / OpenDDE's unpaired MSA carries their paired rows by design and is left as is
  Parsed pairedRows = pairing == 0 && !protenixUnpairedMsa ? Parsed{} : std::move(paired);
  const bool resolved = pairing == 1 && unpaired.ok && !protenixUnpairedMsa;
  if (resolved && pairedRows.ok) pairedRows.a = pairedByHits(pairedRows.a, chainOfColumn);
  if (resolved) {
    // (against the paired block as AF3 keeps it: create_paired_features' all_rows[:max_paired_sequences], the query
    // included - 9yrb's paired alignment runs past 8,192 rows, and a sequence only beyond the cap stays unpaired there)
    const bool fromJob = columnKinds != nullptr;      // (only a job's alignments name their columns' kinds)
    struct Range { int chain, from, to; };
    std::vector<Range> ranges;
    for (int c = 0; c < unpaired.a.length; ++c) {
      int chain = chainOfColumn ? (*chainOfColumn)[c] : 0;
      if (ranges.empty() || ranges.back().chain != chain) ranges.push_back({chain, c, c});
      ranges.back().to = c + 1;
    }
    const int pDepth = pairedRows.ok ? std::min(pairedRows.a.depth, 16384 / 2) : 0;
    std::vector<std::vector<int>> lists;
    lists.reserve(ranges.size());
    std::string keyBuf;
    auto fillKey = [&](const std::string& aligned, int from, int to) {
      keyBuf.resize((size_t)(to - from));
      const char* s = aligned.data();
      char* dst = keyBuf.data();
      if (colKind.empty()) {
        for (int c = from; c < to; ++c) dst[c - from] = (char)(65 + PROT_LUT[(unsigned char)s[c]]);
      } else {
        for (int c = from; c < to; ++c) dst[c - from] = (char)(65 + codeOfChar((unsigned char)s[c], c));
      }
    };
    for (auto& r : ranges) {
      const int from = r.from, w = r.to - from;
      std::unordered_set<std::string> seen;
      seen.reserve((size_t)pDepth + 1);
      fillKey(unpaired.a.sequences[0], from, r.to);
      seen.emplace(keyBuf);
      for (int row = 0; row < pDepth; ++row) {
        fillKey(pairedRows.a.sequences[row], from, r.to);
        seen.emplace(keyBuf);
      }
      std::vector<int> rows;
      rows.reserve((size_t)std::max(0, unpaired.a.depth - 1));
      for (int row = 1; row < unpaired.a.depth; ++row) {
        std::string_view sv(unpaired.a.sequences[row].data() + from, (size_t)w);
        if (!fromJob && detail::allGaps(sv)) continue;
        fillKey(unpaired.a.sequences[row], from, r.to);
        if (seen.find(keyBuf) != seen.end()) continue;
        rows.push_back(row);
      }
      while (!rows.empty() && detail::allGaps(std::string_view(unpaired.a.sequences[rows.back()].data() + from, (size_t)w)))
        rows.pop_back();
      lists.push_back(std::move(rows));
    }
    int depth = 0;
    for (auto& l : lists) depth = std::max(depth, (int)l.size());
    A3m deduped; deduped.length = unpaired.a.length; deduped.depth = depth;
    deduped.descriptions.reserve((size_t)depth); deduped.raw.reserve((size_t)depth);
    deduped.sequences.reserve((size_t)depth); deduped.deletions.reserve((size_t)depth);
    for (int row = 0; row < depth; ++row) {
      std::string seq((size_t)unpaired.a.length, '-');
      std::vector<int> del((size_t)unpaired.a.length, 0);
      for (size_t k = 0; k < ranges.size(); ++k) {
        if (row < (int)lists[k].size()) {
          const int src = lists[k][row];
          const int from = ranges[k].from, w = ranges[k].to - from;
          std::memcpy(seq.data() + from, unpaired.a.sequences[src].data() + from, (size_t)w);
          std::memcpy(del.data() + from, unpaired.a.deletions[src].data() + from, (size_t)w * sizeof(int));
        }
      }
      deduped.descriptions.push_back("row " + std::to_string(row));
      deduped.raw.push_back(seq);
      deduped.sequences.push_back(std::move(seq));
      deduped.deletions.push_back(std::move(del));
    }
    unpaired.a = std::move(deduped);
  }
  // (msa-features.js: the rows are AF3's whole 16384-row MSA - features.py's crop, paired to half - and the trunk
  // draws num_msa of them afresh every pass, shared/af3/msa-draw.js and msa_draw.h)
  // (on a complex the paired block holds the query once: the paired A3M's own first row carries no species - msa-features.js)
  const int pairedFrom = resolved && pairedRows.ok ? 1 : 0;
  int pairedBlock = !pairedRows.ok ? 1 : pairedRows.a.depth + 1 - pairedFrom;
  const int msaSize = 16384;
  int pairedPool = !pairedRows.ok ? 0
                   : pairedFrom + std::min(pairedRows.a.depth - pairedFrom, std::min(pairedBlock, msaSize / 2) - 1);
  int unpairedPool = !unpaired.ok ? 0 : std::min(unpaired.a.depth, msaSize - std::min(pairedBlock, msaSize / 2));
  int unpairedStart = resolved || !pairedRows.ok ? 0 : 1;
  const size_t estMsa = (size_t)std::max(0, pairedPool - pairedFrom) + (size_t)std::max(0, unpairedPool - unpairedStart);
  out.msa.reserve(estMsa);
  out.deletionMatrix.reserve(estMsa);
  auto append = [&](const Parsed& p, int from, int upTo) {
    if (!p.ok) return;
    const int L = p.a.length;
    for (int row = from; row < upTo; ++row) {
      std::vector<int8_t> codes((size_t)L);
      const char* s = p.a.sequences[row].data();
      if (colKind.empty()) {
        for (int c = 0; c < L; ++c) codes[c] = PROT_LUT[(unsigned char)s[c]];
      } else {
        for (int c = 0; c < L; ++c) codes[c] = codeOfChar((unsigned char)s[c], c);
      }
      out.msa.push_back(std::move(codes));
      // (a deletion count is AF3's int8, clipped at 127 - msa-features.js; the profile's rows keep the true count)
      const int* srcD = p.a.deletions[row].data();
      const size_t dlen = p.a.deletions[row].size();
      std::vector<uint8_t> del(dlen);
      for (size_t c = 0; c < dlen; ++c) del[c] = (uint8_t)std::min(srcD[c], 127);
      out.deletionMatrix.push_back(std::move(del));
    }
  };
  append(pairedRows, pairedFrom, pairedPool);
  int unpairedFrom = (int)out.msa.size() + 1;
  append(unpaired, unpairedStart, unpairedPool);
  int unpairedRows = (int)out.msa.size() + 1 - unpairedFrom;
  out.hasProfile = true;
  out.unpairedFrom = unpairedRows == 0 ? 0 : unpairedFrom;
  return out;
}

}  // namespace lf
