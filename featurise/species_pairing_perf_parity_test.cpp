// Standalone 0-ULP / byte-for-byte parity test for featurise/species_pairing.h and featurise/af2_export.h.
// Compile: g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -Ifeaturise featurise/species_pairing_perf_parity_test.cpp -o /tmp/species_pairing_perf_parity_test && /tmp/species_pairing_perf_parity_test
#include "species_pairing.h"
#include "af2_export.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ref_pairing {

struct Row {
  std::string header, text;
  std::string aligned;
};

static int hhblitsCode(char c) {
  static const std::string order = "ACDEFGHIKLMNPQRSTVWYX-";
  switch (c) { case 'B': return 2; case 'Z': return 3; case 'U': return 1; case 'J': case 'O': return 20; default: break; }
  const size_t at = order.find(c);
  if (at == std::string::npos) throw std::runtime_error(std::string("an alignment column holds '") + c + "', not a residue or '-'");
  return (int)at;
}

static std::vector<Row> readRows(const std::string& a3m) {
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

static std::string labelOf(const std::string& header, const std::string& key) {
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
  for (char c : mnemonic) if (!std::isalnum((unsigned char)c)) return "";
  return key == "taxid" ? taxid : mnemonic;
}

static lf::pairing::Paired pairBySpecies(const std::vector<std::string>& a3ms, const std::string& key) {
  if (key != "species" && key != "taxid") throw std::runtime_error("--pair-by takes species or taxid, not " + key);
  const size_t chains = a3ms.size();
  if (chains < 2) throw std::runtime_error("--pair-by pairs a complex's chains: give one --a3m a chain");
  std::vector<std::vector<Row>> rows(chains);
  std::vector<std::vector<std::vector<int>>> codes(chains);
  for (size_t c = 0; c < chains; ++c) {
    std::set<std::string> seen;
    for (auto& r : readRows(a3ms[c])) if (seen.insert(r.aligned).second) rows[c].push_back(r);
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
  std::map<size_t, std::vector<std::vector<int>>> bySpan;
  bySpan[chains].push_back(std::vector<int>(chains, 0));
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
  std::vector<std::vector<int>> pairs;
  for (auto it = bySpan.rbegin(); it != bySpan.rend(); ++it) {
    auto list = it->second;
    std::vector<long long> product(list.size());
    for (size_t i = 0; i < list.size(); ++i) {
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
  const std::vector<std::vector<int>> uncropped = pairs;
  if (pairs.size() > 1024) pairs.resize(1024);

  lf::pairing::Paired out;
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

}  // namespace ref_pairing

namespace ref_af2 {

static lf::Af2Features makeA3mFeatures(const std::string& a3mText, const lf::Af2Options& o) {
  lf::A3m parsed = lf::parseA3m(a3mText);
  std::vector<int> keep;
  {
    std::set<std::string> seen;
    for (int row = 0; row < parsed.depth; ++row) if (seen.insert(parsed.sequences[row]).second) keep.push_back(row);
  }
  int length = parsed.length, depth = (int)keep.size();
  static const std::string RESTYPES = "ARNDCQEGHILKMFPSTWYV";
  std::vector<uint8_t> encoded((size_t)depth * length);
  std::vector<float> deletions((size_t)depth * length);
  static const std::array<uint8_t, 256> CODE = [] {
    std::array<uint8_t, 256> t; t.fill(20);
    for (size_t i = 0; i < RESTYPES.size(); ++i) t[(unsigned char)RESTYPES[i]] = (uint8_t)i;
    t['-'] = 21; return t;
  }();
  for (int row = 0; row < depth; ++row) {
    const std::string& seq = parsed.sequences[keep[row]];
    const std::vector<int>& del = parsed.deletions[keep[row]];
    uint8_t* e = &encoded[(size_t)row * length]; float* d = &deletions[(size_t)row * length];
    for (int r = 0; r < length; ++r) { e[r] = CODE[(unsigned char)seq[r]]; d[r] = (float)del[r]; }
  }
  lf::Af2Features F;
  F.length = length;
  {
    std::string query = lf::trimWs(parsed.sequences[0]);
    for (auto& c : query) c = (char)std::toupper((unsigned char)c);
    for (char c : query) if (c != 'X' && RESTYPES.find(c) == std::string::npos)
      throw std::runtime_error("query must contain only the 20 standard amino acids or X");
    for (char c : query) { size_t at = RESTYPES.find(c); F.aatype.push_back(at == std::string::npos ? 20 : (int)at); }
    F.seqMask.assign(length, 1);
    std::vector<int> lengths = o.chainLengths.empty() ? std::vector<int>{length} : o.chainLengths;
    int sum = 0;
    for (int l : lengths) { if (l <= 0) throw std::runtime_error("chain lengths must be positive integers"); sum += l; }
    if (sum != length) throw std::runtime_error("chain lengths sum to " + std::to_string(sum) + "; expected " + std::to_string(length));
    F.chainAware = o.chainAware && o.chainLengths.size() > 1;
    int residue = 0;
    std::vector<std::string> entities;
    std::map<int, int> copies;
    for (size_t chain = 0; chain < lengths.size(); ++chain) {
      std::string key = o.chainSequences.empty() ? "chain-" + std::to_string(chain) : o.chainSequences[chain];
      int entity = (int)(std::find(entities.begin(), entities.end(), key) - entities.begin());
      if (entity == (int)entities.size()) entities.push_back(key);
      int copy = copies[entity]++;
      for (int w = 0; w < lengths[chain]; ++w, ++residue) {
        F.residueIndex.push_back(F.chainAware ? w : residue + (int)chain * 200);
        if (F.chainAware) { F.asymId.push_back((int)chain); F.entityId.push_back(entity); F.symId.push_back(copy); }
      }
    }
  }
  std::vector<float> msaProfile((size_t)length * 23, 0.0f);
  for (int row = 0; row < depth; ++row)
    for (int r = 0; r < length; ++r) msaProfile[(size_t)r * 23 + encoded[(size_t)row * length + r]] += 1.0f;
  for (auto& v : msaProfile) v = (float)((double)v / depth);
  auto sampleProfile = [&](int residue, double uniform) {
    double cumulative = 0;
    for (int code = 0; code < 23; ++code) {
      cumulative += msaProfile[(size_t)residue * 23 + code];
      if (uniform < cumulative) return code;
    }
    return 20;
  };
  int maxMsa = std::min(o.maxMsa, depth);
  struct Plan { std::vector<int> centers, extras, pool; std::vector<uint8_t> centerCodes; };
  std::vector<Plan> plans;
  auto seed32 = [](double s) -> uint32_t {
    if (!std::isfinite(s) || s == 0.0) return 0u;
    double m = std::fmod(std::trunc(s), 4294967296.0);
    if (m < 0.0) m += 4294967296.0;
    return (uint32_t)m;
  };
  for (int recycle = 0; recycle <= o.recycles; ++recycle) {
    uint32_t seed = seed32(o.seed) ^ (uint32_t)((uint64_t)(uint32_t)(recycle + 1) * 0x9e3779b9u);
    lf::Mulberry random(seed);
    auto shuffle = [&](std::vector<int>& v) {
      for (int i = (int)v.size() - 1; i > 0; --i) { int other = (int)std::floor(random() * (i + 1)); std::swap(v[i], v[other]); }
    };
    std::vector<int> remainder;
    for (int i = 1; i < depth; ++i) remainder.push_back(i);
    shuffle(remainder);
    Plan p;
    int take = std::max(0, maxMsa - 1);
    p.centers.push_back(0);
    for (int i = 0; i < std::min(take, (int)remainder.size()); ++i) p.centers.push_back(remainder[i]);
    std::vector<int> pool(remainder.begin() + std::min(take, (int)remainder.size()), remainder.end());
    shuffle(pool);
    p.extras.assign(pool.begin(), pool.begin() + std::min((int)pool.size(), o.maxExtra));
    p.pool = pool;
    p.centerCodes.resize(p.centers.size() * length);
    for (size_t c = 0; c < p.centers.size(); ++c)
      std::copy(encoded.begin() + (size_t)p.centers[c] * length, encoded.begin() + (size_t)(p.centers[c] + 1) * length, p.centerCodes.begin() + c * length);
    for (size_t index = 0; index < p.centerCodes.size(); ++index) {
      if (random() >= o.maskFraction) continue;
      uint8_t original = p.centerCodes[index];
      double draw = random();
      if (draw < 0.7) p.centerCodes[index] = 22;
      else if (draw < 0.8) p.centerCodes[index] = (uint8_t)sampleProfile((int)(index % length), random());
      else if (draw < 0.9) p.centerCodes[index] = original;
      else p.centerCodes[index] = (uint8_t)std::floor(random() * 20);
    }
    plans.push_back(std::move(p));
  }
  auto deletionValue = [](double v) { return lf::jsmath::atan(v / 3) * 2 / M_PI; };
  F.passes.resize(plans.size());
  for (size_t k = 0; k < plans.size(); ++k) {
    const Plan& p = plans[k];
    int centres = (int)p.centers.size(), extras = (int)p.extras.size(), members = (int)p.pool.size();
    const bool multimer = o.multimerClustering;
    int stride = (length + 7) / 8 * 8, words = stride / 8;
    std::vector<uint64_t> centreWords((size_t)centres * words), extraWords((size_t)std::max(1, members) * words);
    {
      std::vector<uint8_t> padded((size_t)centres * stride, 255);
      for (int c = 0; c < centres; ++c)
        for (int r = 0; r < length; ++r) { uint8_t code = p.centerCodes[(size_t)c * length + r]; if (code <= 20) padded[(size_t)c * stride + r] = code; }
      std::memcpy(centreWords.data(), padded.data(), padded.size());
      std::vector<uint8_t> rows((size_t)members * stride, 254);
      for (int e = 0; e < members; ++e) std::memcpy(&rows[(size_t)e * stride], &encoded[(size_t)p.pool[e] * length], length);
      if (members) std::memcpy(extraWords.data(), rows.data(), rows.size());
    }
    const int tieWords = multimer ? (centres + 31) / 32 : 0;
    std::vector<int> assignments(members);
    std::vector<uint32_t> ties((size_t)members * tieWords, 0u);
    std::vector<int> scores(multimer ? centres : 0);
    for (int e = 0; e < members; ++e) {
      const uint64_t* row = &extraWords[(size_t)e * words];
      int best = 0, bestScore = -1;
      for (int c = 0; c < centres; ++c) {
        const uint64_t* centre = &centreWords[(size_t)c * words];
        int score = 0;
        for (int w = 0; w < words; ++w) {
          uint64_t d = centre[w] ^ row[w];
          uint64_t zeros = ~(((d & 0x7f7f7f7f7f7f7f7fULL) + 0x7f7f7f7f7f7f7f7fULL) | d) & 0x8080808080808080ULL;
          score += __builtin_popcountll(zeros);
        }
        if (score > bestScore) { bestScore = score; best = c; }
        if (multimer) scores[c] = score;
      }
      assignments[e] = best;
      if (multimer)
        for (int c = 0; c < centres; ++c) if (scores[c] == bestScore) ties[(size_t)e * tieWords + (c >> 5)] |= 1u << (c & 31);
    }
    std::vector<float> profile((size_t)centres * length * 23, 0.0f), deletionSums((size_t)centres * length, 0.0f);
    std::vector<float> counts((size_t)centres * length, (float)(1 + 1e-6));
    std::vector<float> share(multimer ? centres : 0, 0.0f);
    if (!multimer)
      for (int c = 0; c < centres; ++c)
        for (int r = 0; r < length; ++r) {
          profile[((size_t)c * length + r) * 23 + p.centerCodes[(size_t)c * length + r]] = 1;
          deletionSums[(size_t)c * length + r] = deletions[(size_t)p.centers[c] * length + r];
        }
    for (int e = 0; e < members; ++e) {
      int row = p.pool[e];
      if (!multimer) {
        int c = assignments[e];
        for (int r = 0; r < length; ++r) {
          size_t slot = (size_t)c * length + r;
          counts[slot] = counts[slot] + 1.0f;
          size_t ps = slot * 23 + encoded[(size_t)row * length + r];
          profile[ps] = profile[ps] + 1.0f;
          deletionSums[slot] = deletionSums[slot] + deletions[(size_t)row * length + r];
        }
        continue;
      }
      int tied = 0;
      for (int w = 0; w < tieWords; ++w) tied += __builtin_popcount(ties[(size_t)e * tieWords + w]);
      const float weight = (float)(1.0 / tied);
      for (int c = 0; c < centres; ++c) {
        if (!((ties[(size_t)e * tieWords + (c >> 5)] >> (c & 31)) & 1u)) continue;
        share[c] = share[c] + weight;
        for (int r = 0; r < length; ++r) {
          size_t slot = (size_t)c * length + r;
          size_t ps = slot * 23 + encoded[(size_t)row * length + r];
          profile[ps] = profile[ps] + weight;
          deletionSums[slot] = deletionSums[slot] + weight * deletions[(size_t)row * length + r];
        }
      }
    }
    lf::Af2Pass& out = F.passes[k];
    out.centres = centres;
    out.msaFeat.assign((size_t)centres * length * 49, 0.0f);
    for (int c = 0; c < centres; ++c)
      for (int r = 0; r < length; ++r) {
        size_t slot = (size_t)c * length + r, o49 = slot * 49;
        out.msaFeat[o49 + p.centerCodes[slot]] = 1;
        double deletion = deletions[(size_t)p.centers[c] * length + r];
        out.msaFeat[o49 + 23] = (float)std::min(deletion, 1.0);
        out.msaFeat[o49 + 24] = (float)deletionValue(deletion);
        if (multimer) {
          double denominator = (double)length * share[c] + 1;
          for (int code = 0; code < 23; ++code)
            out.msaFeat[o49 + 25 + code] = (float)(((double)length * profile[slot * 23 + code]
                                                     + (code == p.centerCodes[slot] ? 1 : 0)) / denominator);
          out.msaFeat[o49 + 48] = (float)deletionValue(((double)length * deletionSums[slot] + deletion) / denominator);
        } else {
          for (int code = 0; code < 23; ++code) out.msaFeat[o49 + 25 + code] = (float)((double)profile[slot * 23 + code] / counts[slot]);
          out.msaFeat[o49 + 48] = (float)deletionValue((double)deletionSums[slot] / counts[slot]);
        }
      }
    out.msaMask.assign((size_t)centres * length, 1.0f);
    int extraSequences = std::max(1, extras);
    out.extras = extraSequences;
    out.extraMsa.assign((size_t)extraSequences * length, 0.0f);
    out.extraHasDeletion.assign((size_t)extraSequences * length, 0.0f);
    out.extraDeletionValue.assign((size_t)extraSequences * length, 0.0f);
    out.extraMsaMask.assign((size_t)extraSequences * length, 0.0f);
    for (int e = 0; e < extras; ++e)
      for (int r = 0; r < length; ++r) {
        size_t slot = (size_t)e * length + r;
        int row = p.extras[e];
        double deletion = deletions[(size_t)row * length + r];
        out.extraMsa[slot] = encoded[(size_t)row * length + r];
        out.extraHasDeletion[slot] = (float)std::min(deletion, 1.0);
        out.extraDeletionValue[slot] = (float)deletionValue(deletion);
        out.extraMsaMask[slot] = 1;
      }
  }
  return F;
}

}  // namespace ref_af2

static void checkPairedExact(const std::vector<std::string>& a3ms, const std::string& key, const char* label) {
  const auto expect = ref_pairing::pairBySpecies(a3ms, key);
  const auto actual = lf::pairing::pairBySpecies(a3ms, key);
  if (actual.pairs != expect.pairs || actual.paired != expect.paired || actual.unpaired != expect.unpaired) {
    std::fprintf(stderr, "FAIL species_pairing parity [%s] key=%s: pairs=%zu vs %zu\n",
                 label, key.c_str(), actual.pairs, expect.pairs);
    assert(false);
  }
}

static void checkThrowsSame(const std::vector<std::string>& a3ms, const std::string& key, const char* label) {
  std::string refMsg, gotMsg;
  bool refThrew = false, gotThrew = false;
  try { (void)ref_pairing::pairBySpecies(a3ms, key); } catch (const std::exception& e) { refThrew = true; refMsg = e.what(); }
  try { (void)lf::pairing::pairBySpecies(a3ms, key); } catch (const std::exception& e) { gotThrew = true; gotMsg = e.what(); }
  if (!refThrew || !gotThrew || refMsg != gotMsg) {
    std::fprintf(stderr, "FAIL exception parity [%s]: ref=(%d,'%s') got=(%d,'%s')\n",
                 label, (int)refThrew, refMsg.c_str(), (int)gotThrew, gotMsg.c_str());
    assert(false);
  }
}

template <class T>
static bool vecBitEqual(const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) return false;
  return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

static void checkAf2Exact(const std::string& a3m, const lf::Af2Options& o, const char* label) {
  const auto expect = ref_af2::makeA3mFeatures(a3m, o);
  const auto actual = lf::makeA3mFeatures(a3m, o);
  bool ok = actual.length == expect.length &&
            actual.chainAware == expect.chainAware &&
            vecBitEqual(actual.aatype, expect.aatype) &&
            vecBitEqual(actual.residueIndex, expect.residueIndex) &&
            vecBitEqual(actual.asymId, expect.asymId) &&
            vecBitEqual(actual.entityId, expect.entityId) &&
            vecBitEqual(actual.symId, expect.symId) &&
            vecBitEqual(actual.seqMask, expect.seqMask) &&
            actual.passes.size() == expect.passes.size();
  for (size_t k = 0; ok && k < expect.passes.size(); ++k) {
    const auto& ep = expect.passes[k];
    const auto& ap = actual.passes[k];
    ok = ap.centres == ep.centres && ap.extras == ep.extras &&
         vecBitEqual(ap.msaFeat, ep.msaFeat) &&
         vecBitEqual(ap.msaMask, ep.msaMask) &&
         vecBitEqual(ap.extraMsa, ep.extraMsa) &&
         vecBitEqual(ap.extraHasDeletion, ep.extraHasDeletion) &&
         vecBitEqual(ap.extraDeletionValue, ep.extraDeletionValue) &&
         vecBitEqual(ap.extraMsaMask, ep.extraMsaMask);
  }
  if (!ok) {
    std::fprintf(stderr, "FAIL af2_export 0-ULP parity [%s]\n", label);
    assert(false);
  }
}

static std::string randSeq(int L, std::mt19937& rng, const char* alpha = "ACDEFGHIKLMNPQRSTVWY") {
  const size_t n = std::strlen(alpha);
  std::string s((size_t)L, alpha[0]);
  for (int i = 0; i < L; ++i) s[i] = alpha[rng() % n];
  return s;
}

int main() {
  const auto tStart = std::chrono::steady_clock::now();
  int checks = 0;

  // 1. Exhaustive hhblitsCode + labelOf + readRows parity
  {
    for (int ch = 0; ch < 256; ++ch) {
      bool rThrow = false, aThrow = false;
      int rVal = -99, aVal = -99;
      try { rVal = ref_pairing::hhblitsCode((char)ch); } catch (const std::exception&) { rThrow = true; }
      try { aVal = lf::pairing::hhblitsCode((char)ch); } catch (const std::exception&) { aThrow = true; }
      assert(rThrow == aThrow && rVal == aVal);
    }
    const std::vector<std::string> headers = {
      "UniRef100_P12345 n=1 Tax=Homo sapiens TaxID=9606 RepID=A_HUMAN",
      "UniRef100_Q99999 TaxID=83333 RepID=P0_ECOLI",
      "UniRef100_UPI0001 n=1 Tax=root TaxID=1 RepID=UPI0001",
      "UniRef90_P12345 TaxID=9606 RepID=A_HUMAN",
      "UniRef100_P1 TaxID= RepID=A_HUMAN",
      "UniRef100_P1 TaxID=96a6 RepID=A_HUMAN",
      "UniRef100_P1 RepID=A_HUMAN TaxID=9606",
      "UniRef100_P1 TaxID=9606 RepID=A_HUMAN extra",
      "UniRef100_P1 TaxID=9606 RepID=_HUMAN",
      "UniRef100_P1 TaxID=9606 RepID=A_HUMANN",
      "UniRef100_P1 TaxID=9606 RepID=A_HUM-N",
      "UniRef100_P1 TaxID=9606 RepID=A_1",
      "UniRef100_P1 TaxID=9606 RepID=A_B_C1234",
      "UniRef100_P1 TaxID=9606 RepID=A_HUMAN\t",
      "UniRef100_P1 TaxID=007 RepID=X_9A8B7",
      "",
      "short",
    };
    for (const auto& h : headers) {
      assert(lf::pairing::labelOf(h, "species") == ref_pairing::labelOf(h, "species"));
      assert(lf::pairing::labelOf(h, "taxid") == ref_pairing::labelOf(h, "taxid"));
    }
    const std::string wrapped = "  # comment\r\n\t\r\n >q1  \t\r\n  ACde.FG \r\n# mid\nHIjk-\r\n>q2\nLM\n";
    auto rr = ref_pairing::readRows(wrapped);
    auto ar = lf::pairing::readRows(wrapped);
    assert(rr.size() == ar.size());
    for (size_t i = 0; i < rr.size(); ++i) {
      assert(rr[i].header == ar[i].header && rr[i].text == ar[i].text && rr[i].aligned == ar[i].aligned);
    }
    ++checks;
  }

  // 2. Alias chars (B/D, Z/E, U/C, J/O/X), wrapped lines, CRLF, comments, ties, and all-gap unpaired exclusion
  {
    std::string c0 =
      "# comment\r\n"
      ">query0\r\nACDEFG\r\n"
      ">UniRef100_A1 TaxID=10 RepID=P1_SP001\r\n"
      "ACa.dB\r\nEFG\r\n"                         // aligned = ACBEFG (B -> D in codes, 5/6 match)
      ">UniRef100_A2 TaxID=10 RepID=P2_SP001\r\n"
      "ACDEFG\r\n"                                // duplicate of query -> dropped in step 1!
      ">UniRef100_A3 TaxID=10 RepID=P3_SP001\r\n"
      "ACDEZG\r\n"                                // Z -> E, 5/6 match (tie with A1 -> row order)
      ">UniRef100_A4 TaxID=11 RepID=P4_SP002\r\n"
      "ACDEFU\r\n"                                // U -> C
      ">UniRef100_A5 TaxID=12 RepID=P5_SP003\r\n"
      "ACJEFG\r\n"                                // J -> X
      ">UniRef100_A6 TaxID=99 RepID=P6_UNPAI\r\n"
      "ACOEFG\r\n"                                // O -> X (same HHblits code as A5! must be dropped in step 5 if A5 paired!)
      ">UniRef100_A7 TaxID=99 RepID=P7_UNPAI\r\n"
      "------\r\n";                               // all-gap row: dropped in step 5 if chain 0 gets any gap pair!

    std::string c1 =
      ">query1\nGHIKLM\n"
      ">UniRef100_B1 TaxID=10 RepID=Q1_SP001\nGHIKLM\n"  // dup of query1
      ">UniRef100_B2 TaxID=10 RepID=Q2_SP001\nGHIKLA\n"
      ">UniRef100_B3 TaxID=12 RepID=Q3_SP003\nGHIKLB\n"
      ">UniRef100_B4 TaxID=20 RepID=Q4_SP004\nGHIKLC\n";

    std::string c2 =
      ">query2\nNPQRST\n"
      ">UniRef100_C1 TaxID=11 RepID=R1_SP002\nNPQRSA\n"
      ">UniRef100_C2 TaxID=12 RepID=R2_SP003\nNPQRSB\n"
      ">UniRef100_C3 TaxID=20 RepID=R3_SP004\nNPQRSC\n";

    checkPairedExact({c0, c1, c2}, "species", "alias_wrapped_3chain");
    checkPairedExact({c0, c1, c2}, "taxid", "alias_wrapped_3chain");
    ++checks;
  }

  // 3. Exact 600 vs 601 per-chain cap, 1024 pair crop + uncropped unpaired dedup + 2048 room cap
  {
    std::mt19937 rng(777);
    const int L = 12;
    std::string q0 = randSeq(L, rng), q1 = randSeq(L, rng);
    std::string a0 = ">q0\n" + q0 + "\n", a1 = ">q1\n" + q1 + "\n";
    // 600 rows for CAP60 (must pair!) + 601 rows for CAP61 (must be skipped!) + 600 more for CAP62 (total > 1024 pairs!)
    auto addBlock = [&](const char* sp, int tax, int n0, int n1) {
      for (int i = 0; i < n0; ++i) {
        std::string s = randSeq(L, rng);
        a0 += ">UniRef100_X" + std::to_string(tax) + "_" + std::to_string(i)
            + " TaxID=" + std::to_string(tax) + " RepID=R" + std::to_string(i) + "_" + sp + "\n" + s + "\n";
      }
      for (int i = 0; i < n1; ++i) {
        std::string s = randSeq(L, rng);
        a1 += ">UniRef100_Y" + std::to_string(tax) + "_" + std::to_string(i)
            + " TaxID=" + std::to_string(tax) + " RepID=S" + std::to_string(i) + "_" + sp + "\n" + s + "\n";
      }
    };
    addBlock("CAP60", 600, 600, 600);
    addBlock("CAP61", 601, 601, 601);
    addBlock("CAP62", 602, 500, 500);
    // Add unpaired rows beyond 2048 to exercise room crop
    for (int i = 0; i < 1200; ++i) {
      a0 += ">env_" + std::to_string(i) + "\n" + randSeq(L, rng) + "\n";
      a1 += ">env_" + std::to_string(i) + "\n" + randSeq(L, rng) + "\n";
    }
    checkPairedExact({a0, a1}, "species", "cap600_601_crop1024");
    checkPairedExact({a0, a1}, "taxid", "cap600_601_crop1024");
    ++checks;
  }

  // 4. Multi-chain parallel path (>256 KB total input), unequal depths & lengths, product ties, empty matches
  {
    std::mt19937 rng(2026);
    const int chains = 4;
    const int lengths[4] = {45, 70, 33, 64};
    const int depths[4] = {1400, 900, 1200, 1100};
    std::vector<std::string> a3ms(chains);
    for (int c = 0; c < chains; ++c) {
      std::string q = randSeq(lengths[c], rng);
      std::string& out = a3ms[c];
      out.reserve((size_t)depths[c] * (lengths[c] + 64));
      out += ">q" + std::to_string(c) + "\n" + q + "\n";
      for (int r = 1; r < depths[c]; ++r) {
        int sp = (r % 7 == 0) ? (r % 25) : (int)(rng() % 300);
        char mn[6];
        mn[0] = (char)('A' + (sp / 26) % 26);
        mn[1] = (char)('A' + (sp % 26));
        mn[2] = (char)('0' + (sp % 10));
        mn[3] = 'X';
        mn[4] = 0;
        if (r % 11 == 0) out += ">UniRef100_UPI" + std::to_string(r) + " TaxID=1 RepID=UPI" + std::to_string(r) + "\n";
        else out += ">UniRef100_A" + std::to_string(r) + " TaxID=" + std::to_string(500 + sp) + " RepID=P" + std::to_string(r) + "_" + mn + "\n";
        std::string row = q;
        int muts = 1 + (int)(rng() % (lengths[c] / 2));
        for (int m = 0; m < muts; ++m) {
          static const char AL[] = "ACDEFGHIKLMNPQRSTVWYBZUJOX-";
          row[rng() % lengths[c]] = AL[rng() % 27];
        }
        if (r % 5 == 0) row.insert(row.begin() + 2, 'a');
        if (r % 13 == 0) row.insert(row.begin() + 1, '.');
        out += row + "\n";
      }
    }
    checkPairedExact(a3ms, "species", "parallel_4chain_unequal");
    checkPairedExact(a3ms, "taxid", "parallel_4chain_unequal");
    ++checks;
  }

  // 5. No-matching-species heteromer + empty-width query edge case
  {
    checkPairedExact({">q0\nACDE\n>h1\nACDF\n", ">q1\nGHIK\n>h2\nGHIL\n"}, "species", "no_shared_species");
    checkPairedExact({">q0\n\n>UniRef100_A TaxID=1 RepID=X_SP1\n\n", ">q1\nA\n>UniRef100_B TaxID=1 RepID=Y_SP1\nC\n"},
                     "species", "zero_width_chain0");
    ++checks;
  }

  // 6. Exception parity across all error branches
  {
    checkThrowsSame({">q\nAC\n", ">q\nDF\n"}, "invalid", "bad_key");
    checkThrowsSame({">q\nAC\n"}, "species", "single_chain");
    checkThrowsSame({"ACDE\n>q\nACDE\n", ">q\nDFGH\n"}, "species", "residues_before_header");
    checkThrowsSame({"# only comments\n\n", ">q\nDF\n"}, "species", "empty_alignment");
    checkThrowsSame({">q\nACDE\n>h\nACD\n", ">q\nDFGH\n"}, "species", "width_mismatch");
    checkThrowsSame({">q\nAC*E\n", ">q\nDFGH\n"}, "species", "invalid_residue");
    checkThrowsSame({">q\nACDE\n>h\nAC*E\n", ">q\nDFGH\n"}, "species", "invalid_residue_row1");
    checkThrowsSame({">q0\nACDE\n", ">q1\nACDE\n"}, "species", "homomer");
    // High-bit (>127) invalid byte inside 64B SIMD decode window (both len == width and len > width)
    {
      std::string q0(65, 'A'), q1(65, 'C'), bad = q0, badIns = "abc" + q0;
      bad[37] = (char)(unsigned char)0x80;
      badIns[40] = (char)(unsigned char)0xFF;
      checkThrowsSame({">q0\n" + q0 + "\n>h\n" + bad + "\n", ">q1\n" + q1 + "\n"}, "species", "high_bit_noins_65");
      checkThrowsSame({">q0\n" + q0 + "\n>h\n" + badIns + "\n", ">q1\n" + q1 + "\n"}, "species", "high_bit_ins_65");
    }
    ++checks;
  }

  // 6b. SIMD boundary widths (0..129), readRows insertion compaction, mixed >8-digit taxids,
  //     early-exhausting chain K-way merge, CRLF/no-trailing-NL/wrapped emit, and adversarial TaxID headers
  {
    std::mt19937 rng(98765);
    // Boundary widths for readRows + pairBySpecies (no-insertion fast path + branchless insertion path + aliases)
    const int widths[] = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129};
    for (int W : widths) {
      std::string q0 = randSeq(W, rng), q1 = randSeq(W, rng);
      if (q0 == q1) q1[0] = (q1[0] == 'A') ? 'C' : 'A';
      std::string a0 = ">q0\r\n" + q0 + "\r\n";
      std::string a1 = "  >q1  \n" + q1 + "\n";
      for (int r = 1; r <= 12; ++r) {
        std::string hdr0 = "UniRef100_A" + std::to_string(r) + " Ion channel I1 Tax=Item TaxID=" +
                           std::to_string(100 + (r % 4)) + " RepID=P" + std::to_string(r) + "_SP" + std::to_string(r % 4);
        std::string hdr1 = "UniRef100_B" + std::to_string(r) + " Tax=Item TaxID=" +
                           std::to_string(100 + (r % 4)) + " RepID=Q" + std::to_string(r) + "_SP" + std::to_string(r % 4);
        std::string s0 = q0, s1 = q1;
        s0[(size_t)(r % W)] = "ACDEFGHIKLMNPQRSTVWY-"[r % 21];
        s1[(size_t)(r % W)] = "ACDEFGHIKLMNPQRSTVWY-"[(r + 3) % 21];
        if (r % 3 == 0) { s0.insert(0, "ab.z"); s0.push_back('m'); }
        if (r % 4 == 0) { s1.insert((size_t)(W / 2), "xy.pq"); }
        if (r == 11) { s0[0] = 'B'; s1[0] = 'Z'; }  // alias fallback parity
        a0 += ">" + hdr0 + (r == 12 ? "\n" : "\r\n") + s0 + (r == 12 ? "" : "\r\n");
        a1 += ">" + hdr1 + "\n" + s1 + (r == 12 ? "" : "\n");
      }
      // Verify readRows SIMD insertion stripping exactness
      const auto rrRef = ref_pairing::readRows(a0);
      const auto rrGot = lf::pairing::readRows(a0);
      assert(rrRef.size() == rrGot.size());
      for (size_t i = 0; i < rrRef.size(); ++i) {
        assert(rrRef[i].header == rrGot[i].header);
        assert(rrRef[i].text == rrGot[i].text);
        assert(rrRef[i].aligned == rrGot[i].aligned);
      }
      checkPairedExact({a0, a1}, "species", "simd_width_species");
      checkPairedExact({a0, a1}, "taxid", "simd_width_taxid");
    }

    // Early-exhausting chain in 3-chain K-way merge + parallel path (>131 KB) + mixed >8-digit taxids
    {
      const int W = 72;
      std::string q0 = randSeq(W, rng), q1 = randSeq(W, rng), q2 = randSeq(W, rng);
      q0[0] = 'A'; q1[0] = 'C'; q2[0] = 'D';
      std::string a0 = ">q0\n" + q0 + "\n";
      std::string a1 = ">q1\n" + q1 + "\n";
      std::string a2 = ">q2\n" + q2 + "\n";
      // Chain 0 only has early labels "AAA01".."AAA05" (exhausts quickly in K-way merge)
      for (int r = 1; r <= 8; ++r) {
        std::string s = q0; s[(size_t)(r % W)] = 'W';
        a0 += ">UniRef100_C0_" + std::to_string(r) + " Tax=Foo TaxID=100" + std::to_string(r % 5) +
              " RepID=X" + std::to_string(r) + "_AAA0" + std::to_string(r % 5) + "\n" + s + "\n";
      }
      // Chains 1 and 2 have 1200 rows spanning both early and late labels (including 10-digit taxids)
      for (int r = 1; r <= 1200; ++r) {
        int sp = r % 200;
        char mn[6] = {(char)('A' + (sp / 26) % 26), (char)('A' + sp % 26), 'A', '0', (char)('0' + sp % 10), 0};
        std::string tid = (r % 17 == 0) ? ("123456789" + std::to_string(sp)) : std::to_string(1000 + sp);
        std::string s1 = q1, s2 = q2;
        s1[(size_t)(r % W)] = "ACDEFGHIKLMNPQRSTVWY-"[r % 21];
        s1[(size_t)((r * 7) % W)] = "ACDEFGHIKLMNPQRSTVWY-"[(r + 5) % 21];
        s2[(size_t)(r % W)] = "ACDEFGHIKLMNPQRSTVWY-"[(r + 2) % 21];
        s2[(size_t)((r * 11) % W)] = "ACDEFGHIKLMNPQRSTVWY-"[(r + 9) % 21];
        if (r % 5 == 0) { s1.insert(3, "ins"); s2.insert(5, "a.b"); }
        a1 += ">UniRef100_C1_" + std::to_string(r) + " Info I Tax=Org TaxID=" + tid +
              " RepID=Y" + std::to_string(r) + "_" + (r <= 5 ? ("AAA0" + std::to_string(r % 5)) : std::string(mn)) + "\n" + s1 + "\n";
        a2 += ">UniRef100_C2_" + std::to_string(r) + " Info I Tax=Org TaxID=" + tid +
              " RepID=Z" + std::to_string(r) + "_" + (r <= 5 ? ("AAA0" + std::to_string(r % 5)) : std::string(mn)) + "\n" + s2 + "\n";
      }
      checkPairedExact({a0, a1, a2}, "species", "early_exhaust_3chain_species");
      checkPairedExact({a0, a1, a2}, "taxid", "early_exhaust_3chain_long_taxid");
    }
    ++checks;
  }

  // 7. AF2 makeA3mFeatures 0-ULP bit-exact parity across monomer & multimer, odd widths/centres, ties, and large deletions
  {
    const int testLengths[] = {1, 7, 16, 31, 32, 33, 65, 137};
    std::mt19937 rng(314159);
    for (int L : testLengths) {
      std::string q = randSeq(L, rng);
      std::string a3m = ">q\n" + q + "\n";
      // Add duplicates, identical/tied-score rows, large deletions (>64 lowercase chars), and random rows
      for (int r = 1; r < 60; ++r) {
        a3m += ">h" + std::to_string(r) + "\n";
        if (r == 5) {
          // Exact duplicate of query with 70 insertions before pos 0 (tests >64 deletion fallback + dedup)
          a3m += std::string(70, 'a') + q + "\n";
          continue;
        }
        std::string row = q;
        if (r <= 6) {
          // Engineered single-mutation rows to create frequent exact score ties between centres
          row[(size_t)(r % L)] = (row[(size_t)(r % L)] == 'A') ? 'C' : 'A';
        } else {
          for (int k = 0; k < L; ++k) {
            if ((rng() % 3) == 0) row[(size_t)k] = "ACDEFGHIKLMNPQRSTVWY-"[rng() % 21];
          }
        }
        if (r == 7) a3m += std::string(68, 'g') + row + "\n";
        else if (r % 4 == 0) a3m += "abc" + row + "\n";
        else a3m += row + "\n";
      }
      for (bool multimer : {false, true}) {
        for (int maxMsa : {1, 3, 5, 13}) {
          lf::Af2Options o;
          o.recycles = (L == 65) ? 2 : 1;
          o.maxMsa = maxMsa;
          o.maxExtra = (maxMsa == 1) ? 0 : 12;
          o.seed = 12345;
          o.maskFraction = (maxMsa == 3) ? 0.0 : 0.15;
          o.multimerClustering = multimer;
          if (multimer && L >= 2) {
            o.chainAware = true;
            o.chainLengths = {L / 2, L - L / 2};
            o.chainSequences = {q.substr(0, (size_t)(L / 2)), q.substr((size_t)(L / 2))};
          }
          checkAf2Exact(a3m, o, multimer ? "af2_multimer" : "af2_monomer");
          ++checks;
        }
      }
    }
    // Larger threaded AF2 pass (members > 256 so multi-thread assign + buildCentres both execute)
    {
      const int L = 73;
      std::string q = randSeq(L, rng);
      std::string a3m = ">q\n" + q + "\n";
      for (int r = 1; r < 600; ++r) {
        a3m += ">h" + std::to_string(r) + "\n";
        std::string row = q;
        for (int k = 0; k < L; ++k) {
          if ((rng() % 4) == 0) row[(size_t)k] = "ACDEFGHIKLMNPQRSTVWY-"[rng() % 21];
        }
        if (r % 9 == 0) row.insert(row.begin(), 'z');
        a3m += row + "\n";
      }
      for (bool multimer : {false, true}) {
        lf::Af2Options o;
        o.recycles = 1;
        o.maxMsa = 37;
        o.maxExtra = 64;
        o.seed = 77;
        o.maskFraction = 0.2;
        o.multimerClustering = multimer;
        checkAf2Exact(a3m, o, multimer ? "af2_threaded_multimer" : "af2_threaded_monomer");
        ++checks;
      }
    }
    // 8. Dense-tie multimer clustering stress tests (0-ULP parity + bounded-memory fallback)
    auto shuffledCentreOrder = [](int depth, int nCentres, double optSeed) {
      // Exact recycle-0 centre placement from af2_export.h:340-358
      uint32_t s32 = 0u;
      if (std::isfinite(optSeed) && optSeed != 0.0) {
        double m = std::fmod(std::trunc(optSeed), 4294967296.0);
        if (m < 0.0) m += 4294967296.0;
        s32 = (uint32_t)m;
      }
      const uint32_t seed = s32 ^ 0x9e3779b9u;
      lf::Mulberry random(seed);
      std::vector<int> remainder;
      remainder.reserve((size_t)(depth - 1));
      for (int i = 1; i < depth; ++i) remainder.push_back(i);
      for (int i = (int)remainder.size() - 1; i > 0; --i) {
        const int other = (int)std::floor(random() * (i + 1));
        std::swap(remainder[i], remainder[other]);
      }
      std::vector<int> centres;
      centres.reserve((size_t)nCentres);
      centres.push_back(0);
      for (int i = 0; i < nCentres - 1; ++i) centres.push_back(remainder[i]);
      return centres;
    };
    auto emitA3mRows = [](const std::vector<std::string>& headers, const std::vector<std::string>& seqs) {
      std::string a3m;
      size_t bytes = 0;
      for (size_t i = 0; i < seqs.size(); ++i) bytes += headers[i].size() + seqs[i].size() + 3;
      a3m.reserve(bytes);
      for (size_t i = 0; i < seqs.size(); ++i) {
        a3m += '>';
        a3m += headers[i];
        a3m += '\n';
        a3m += seqs[i];
        a3m += '\n';
      }
      return a3m;
    };
    auto makeBipartiteA3m = [&](int nAC, int nGT, int width, double optSeed) {
      const int depth = nAC + nGT;
      const auto centres = shuffledCentreOrder(depth, nAC, optSeed);
      std::vector<std::string> headers((size_t)depth), seqs((size_t)depth);
      std::vector<bool> isCentre((size_t)depth, false);
      auto pattern = [width](int idx, char c0, char c1) {
        std::string s((size_t)width, c0);
        for (int b = 0; b < width; ++b) s[(size_t)b] = ((idx >> b) & 1) ? c1 : c0;
        return s;
      };
      for (int c = 0; c < nAC; ++c) {
        const int row = centres[(size_t)c];
        isCentre[(size_t)row] = true;
        headers[(size_t)row] = "ac" + std::to_string(c);
        seqs[(size_t)row] = pattern(c, 'A', 'C');
      }
      int m = 0;
      for (int row = 0; row < depth; ++row) {
        if (isCentre[(size_t)row]) continue;
        headers[(size_t)row] = "gt" + std::to_string(m);
        seqs[(size_t)row] = pattern(m, 'G', 'T');
        ++m;
      }
      assert(m == nGT);
      return emitA3mRows(headers, seqs);
    };
    {
      // R0, maskFraction=0, 64 centres, 1,024 members, width 10, true 100% all-tie A/C vs G/T
      const std::string a3m = makeBipartiteA3m(64, 1024, 10, 0.0);
      lf::Af2Options o;
      o.recycles = 0;
      o.maxMsa = 64;
      o.maxExtra = 0;
      o.seed = 0;
      o.maskFraction = 0.0;
      o.multimerClustering = true;
      checkAf2Exact(a3m, o, "af2_dense_tie_64x1024");
      ++checks;
    }
    {
      // Guaranteed dense-tie fallback trigger: 508 A/C centres + 2,048 G/T members, width 11
      const std::string a3m = makeBipartiteA3m(508, 2048, 11, 0.0);
      lf::Af2Options o;
      o.recycles = 0;
      o.maxMsa = 508;
      o.maxExtra = 0;
      o.seed = 0;
      o.maskFraction = 0.0;
      o.multimerClustering = true;
      checkAf2Exact(a3m, o, "af2_dense_tie_508x2048");
      ++checks;
    }
    {
      // Large dense-tie check: 508 centres x 16,384 members, width 14
      const std::string a3m = makeBipartiteA3m(508, 16384, 14, 0.0);
      lf::Af2Options o;
      o.recycles = 0;
      o.maxMsa = 508;
      o.maxExtra = 0;
      o.seed = 0;
      o.maskFraction = 0.0;
      o.multimerClustering = true;
      const auto tDense = std::chrono::steady_clock::now();
      const auto F = lf::makeA3mFeatures(a3m, o);
      const double denseMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tDense).count();
      assert(F.passes.size() == 1 && F.passes[0].centres == 508);
      for (float v : F.passes[0].msaFeat) assert(std::isfinite(v));
      std::printf("af2_dense_tie_508x16384: passed in %.1f ms\n", denseMs);
      ++checks;
    }
    {
      // Mixed unequal, non-power-of-two tie-count dense-tie test:
      // 7 centres x 1,024 members, width 11, seed=0, R0, maskFraction=0:
      // - 3 centres start with 'D', 4 centres start with 'E' (all 7 have unique 10-bit A/C suffixes)
      // - 256 members start with 'D' -> score 1 on first 3 centres (3-way tie, weight 1/3)
      // - 768 members start with 'F' -> score 0 on all 7 centres (7-way tie, weight 1/7)
      // Total extra ties = 256*2 + 768*6 = 5,120 > aggregate cap (<= 4,100), triggering denseTies.
      const int nCentres = 7, nMembers = 1024, depth = nCentres + nMembers, suffixWidth = 10;
      const auto centres = shuffledCentreOrder(depth, nCentres, 0.0);
      std::vector<std::string> headers((size_t)depth), seqs((size_t)depth);
      std::vector<bool> isCentre((size_t)depth, false);
      auto patternWithLead = [suffixWidth](char lead, int idx, char c0, char c1) {
        std::string s((size_t)(suffixWidth + 1), c0);
        s[0] = lead;
        for (int b = 0; b < suffixWidth; ++b) s[(size_t)(b + 1)] = ((idx >> b) & 1) ? c1 : c0;
        return s;
      };
      for (int c = 0; c < nCentres; ++c) {
        const int row = centres[(size_t)c];
        isCentre[(size_t)row] = true;
        headers[(size_t)row] = "c" + std::to_string(c);
        seqs[(size_t)row] = patternWithLead(c < 3 ? 'D' : 'E', c, 'A', 'C');
      }
      int m = 0;
      for (int row = 0; row < depth; ++row) {
        if (isCentre[(size_t)row]) continue;
        headers[(size_t)row] = "m" + std::to_string(m);
        seqs[(size_t)row] = patternWithLead(m < 256 ? 'D' : 'F', m, 'G', 'T');
        ++m;
      }
      assert(m == nMembers);
      const std::string a3m = emitA3mRows(headers, seqs);
      lf::Af2Options o;
      o.recycles = 0;
      o.maxMsa = 7;
      o.maxExtra = 0;
      o.seed = 0;
      o.maskFraction = 0.0;
      o.multimerClustering = true;
      checkAf2Exact(a3m, o, "af2_dense_tie_mixed_7x1024");
      ++checks;
    }
  }

  const double elapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
  std::printf("species_pairing_perf_parity_test: %d parity checks passed in %.1f ms\n", checks, elapsedMs);
  return 0;
}
