// species_pairing.h - AlphaFold-Multimer 2.3's MSA pairing of per-chain alignments by species (--pair-by=species|taxid)
//
// One A3M a chain in, each chain's paired rows (row i of every chain from one organism) and its unpaired rows out, as
// AlphaFold-Multimer's own pipeline makes them (alphafold/data: pipeline.make_msa_features, msa_pairing.
// create_paired_features and deduplicate_unpaired_sequences, feature_processing.crop_chains with MSA_CROP_SIZE 2048):
//   1. a chain's rows: '#' lines dropped, then duplicate sequences (insertions aside) dropped, the first kept;
//   2. a row's label from its header: species - the UniProt mnemonic ending RepID= in a UniRef100 header
//      ("UniRef100_<acc> ... TaxID=<n> RepID=<id>_<MNEMONIC>"), as AF_cache labels MMseqs2 hits - or taxid, the
//      TaxID=<n> of that header. The query and a row without one (an environmental hit, RepID=UPI...) are never paired;
//   3. for a label on at least two chains and on no chain more than 600 times: each chain's rows of that label by
//      descending identity to its query (the fraction of columns equal), the first min(count) of each paired in turn,
//      a chain without the label given an all-gap row;
//   4. the pairs ordered by how many chains they span, most first, then by the product of their row numbers (the
//      query's pair first), and cropped to 1024;
//   5. a chain's unpaired rows: its rows that are not among its paired ones (before that crop) (compared as AlphaFold codes them, so B is
//      D), cropped to 2048 less its paired rows that are not all gap.
//
// 🔴 TIES ARE BROKEN BY ROW ORDER, WHICH ALPHAFOLD DOES NOT PROMISE. Steps 3 and 4 sort with pandas'/numpy's quicksort,
// which is not stable and whose order among equal keys depends on numpy's version and the CPU (an 8-row sort came out
// unstable in the run behind colabfold-cuda#41's example). Here equal identities keep their alignment order - the
// better-scoring hit first - so the same input always pairs the same way. Measured on that example: every pair agrees
// with AlphaFold-Multimer's as (label, identity on each chain), 950 of 950; which of two equally similar rows is taken,
// and so the row order, can differ.
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace lf::pairing {

struct Row {
  std::string header, text;     // the row as written (its insertions kept)
  std::string aligned;          // its aligned columns: upper case and '-', the insertions dropped
};

// AlphaFold's HHblits code for an aligned column (residue_constants.HHBLITS_AA_TO_ID): B is D, Z is E, U is C, J and O are X
inline int hhblitsCode(char c) {
  static const std::string order = "ACDEFGHIKLMNPQRSTVWYX-";
  switch (c) { case 'B': return 2; case 'Z': return 3; case 'U': return 1; case 'J': case 'O': return 20; default: break; }
  const size_t at = order.find(c);
  if (at == std::string::npos) throw std::runtime_error(std::string("an alignment column holds '") + c + "', not a residue or '-'");
  return (int)at;
}

inline std::vector<Row> readRows(const std::string& a3m) {
  std::vector<Row> rows;
  size_t at = 0;
  while (at < a3m.size()) {
    size_t end = a3m.find('\n', at);
    if (end == std::string::npos) end = a3m.size();
    std::string line = a3m.substr(at, end - at);
    at = end + 1;
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
    size_t lead = line.find_first_not_of(" \t");
    if (lead == std::string::npos || line[lead] == '#') continue;
    line = line.substr(lead);
    if (line[0] == '>') { rows.push_back({line.substr(1), "", ""}); continue; }
    if (rows.empty()) throw std::runtime_error("an alignment has residues before its first '>' header");
    rows.back().text += line;
  }
  for (auto& r : rows)
    for (char c : r.text) if (!(c >= 'a' && c <= 'z') && c != '.') r.aligned += c;
  return rows;
}

// a row's label, or "" for none (the rule in the header comment)
inline std::string labelOf(const std::string& header, const std::string& key) {
  if (header.compare(0, 10, "UniRef100_") != 0) return "";
  const size_t tax = header.find(" TaxID=");
  if (tax == std::string::npos) return "";
  size_t end = tax + 7;
  while (end < header.size() && header[end] >= '0' && header[end] <= '9') ++end;
  if (end == tax + 7 || (end < header.size() && header[end] != ' ')) return "";
  const std::string taxid = header.substr(tax + 7, end - tax - 7);
  const size_t rep = header.rfind(" RepID=");
  if (rep == std::string::npos || rep < end) return "";
  const std::string id = header.substr(rep + 7);
  const size_t under = id.rfind('_');
  if (id.find_first_of(" \t") != std::string::npos || under == std::string::npos || under == 0) return "";
  const std::string mnemonic = id.substr(under + 1);
  if (mnemonic.empty() || mnemonic.size() > 5) return "";
  for (char c : mnemonic) if (!isalnum((unsigned char)c)) return "";
  return key == "taxid" ? taxid : mnemonic;
}

struct Paired {
  std::vector<std::string> paired, unpaired;   // one A3M a chain, each opening with the chain's query
  size_t pairs = 0;                            // paired rows, the query's aside
};

inline Paired pairBySpecies(const std::vector<std::string>& a3ms, const std::string& key) {
  if (key != "species" && key != "taxid") throw std::runtime_error("--pair-by takes species or taxid, not " + key);
  const size_t chains = a3ms.size();
  if (chains < 2) throw std::runtime_error("--pair-by pairs a complex's chains: give one --a3m a chain");
  std::vector<std::vector<Row>> rows(chains);
  std::vector<std::vector<std::vector<int>>> codes(chains);
  for (size_t c = 0; c < chains; ++c) {
    std::set<std::string> seen;
    for (auto& r : readRows(a3ms[c])) if (seen.insert(r.aligned).second) rows[c].push_back(r);   // step 1
    if (rows[c].empty()) throw std::runtime_error("alignment " + std::to_string(c + 1) + " has no rows");
    for (auto& r : rows[c]) {
      if (r.aligned.size() != rows[c][0].aligned.size())
        throw std::runtime_error("alignment " + std::to_string(c + 1) + ": a row of " + std::to_string(r.aligned.size()) +
                                 " columns against its query's " + std::to_string(rows[c][0].aligned.size()));
      std::vector<int> code;
      for (char ch : r.aligned) code.push_back(hhblitsCode(ch));
      codes[c].push_back(code);
    }
  }
  bool homomer = true;
  for (size_t c = 1; c < chains; ++c) if (rows[c][0].aligned != rows[0][0].aligned) homomer = false;
  if (homomer) throw std::runtime_error("--pair-by: every chain is the same sequence, and AlphaFold-Multimer does not pair a homomer");

  // steps 2-3: per label, each chain's rows by descending identity (ties in row order)
  std::vector<std::map<std::string, std::vector<int>>> byLabel(chains);
  for (size_t c = 0; c < chains; ++c) {
    const auto& query = codes[c][0];
    std::vector<int> same(rows[c].size(), 0);
    for (size_t r = 0; r < rows[c].size(); ++r)
      for (size_t k = 0; k < query.size(); ++k) same[r] += codes[c][r][k] == query[k];
    for (size_t r = 1; r < rows[c].size(); ++r) {
      std::string label = labelOf(rows[c][r].header, key);
      if (!label.empty()) byLabel[c][label].push_back((int)r);
    }
    for (auto& [label, list] : byLabel[c])
      std::stable_sort(list.begin(), list.end(), [&](int a, int b) { return same[a] > same[b]; });
  }
  std::set<std::string> labels;
  for (auto& m : byLabel) for (auto& [label, list] : m) labels.insert(label);
  std::map<size_t, std::vector<std::vector<int>>> bySpan;   // chains spanned -> pairs (row a chain, -1 for none)
  bySpan[chains].push_back(std::vector<int>(chains, 0));     // the query's pair
  for (auto& label : labels) {
    size_t present = 0, take = SIZE_MAX;
    bool tooMany = false;
    for (size_t c = 0; c < chains; ++c) {
      auto it = byLabel[c].find(label);
      if (it == byLabel[c].end()) continue;
      ++present;
      take = std::min(take, it->second.size());
      if (it->second.size() > 600) tooMany = true;
    }
    if (present <= 1 || tooMany) continue;
    for (size_t i = 0; i < take; ++i) {
      std::vector<int> pair(chains, -1);
      for (size_t c = 0; c < chains; ++c) {
        auto it = byLabel[c].find(label);
        if (it != byLabel[c].end()) pair[c] = it->second[i];
      }
      bySpan[present].push_back(pair);
    }
  }
  // step 4: most chains first, then by |product of row numbers| (ties in the order made)
  std::vector<std::vector<int>> pairs;
  for (auto it = bySpan.rbegin(); it != bySpan.rend(); ++it) {
    auto list = it->second;
    std::vector<long long> product(list.size());
    for (size_t i = 0; i < list.size(); ++i) {
      // (numpy's int64 product and abs: a product past 2^63 wraps, as np.prod's does, and abs leaves INT64_MIN negative)
      uint64_t p = 1;
      for (int r : list[i]) p *= (uint64_t)(int64_t)r;
      const long long v = (long long)p;
      product[i] = v < 0 && v != LLONG_MIN ? -v : v;
    }
    std::vector<size_t> order(list.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return product[a] < product[b]; });
    for (size_t i : order) pairs.push_back(list[i]);
  }
  // (step 5 drops the unpaired rows that repeat ANY paired row, the crop's casualties included: AlphaFold's
  // deduplicate_unpaired_sequences runs before crop_chains)
  const std::vector<std::vector<int>> uncropped = pairs;
  if (pairs.size() > 1024) pairs.resize(1024);      // crop_chains: MSA_CROP_SIZE / 2

  Paired out;
  out.pairs = pairs.size() - 1;
  for (size_t c = 0; c < chains; ++c) {
    const size_t width = codes[c][0].size();
    std::string paired;
    std::set<std::vector<int>> pairedCodes;
    for (auto& pair : uncropped) pairedCodes.insert(pair[c] < 0 ? std::vector<int>(width, 21) : codes[c][pair[c]]);
    size_t nonGap = 0;
    for (auto& pair : pairs) {
      const int r = pair[c];
      if (r < 0) paired += ">gap\n" + std::string(width, '-') + "\n";
      else { paired += ">" + rows[c][r].header + "\n" + rows[c][r].text + "\n"; ++nonGap; }
    }
    // step 5
    const size_t room = nonGap >= 2048 ? 0 : 2048 - nonGap;
    std::string unpaired = ">" + rows[c][0].header + "\n" + rows[c][0].text + "\n";
    size_t kept = 0;
    for (size_t r = 0; r < rows[c].size() && kept < room; ++r) {
      if (pairedCodes.count(codes[c][r])) continue;
      unpaired += ">" + rows[c][r].header + "\n" + rows[c][r].text + "\n";
      ++kept;
    }
    out.paired.push_back(paired);
    out.unpaired.push_back(unpaired);
  }
  return out;
}

}  // namespace lf::pairing
