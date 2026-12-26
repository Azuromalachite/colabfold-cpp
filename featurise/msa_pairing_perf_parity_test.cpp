// Standalone differential fuzzer, gate-hitting coverage, and exact error-text parity test for:
//   - featurise/msa.h
//   - featurise/species_pairing.h
//   - featurise/chai_msa.h
//   - featurise/chai_pool.h
//
// Compile & run (example):
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -I. featurise/msa_pairing_perf_parity_test.cpp -o /tmp/msa_pairing_perf_parity_test && /tmp/msa_pairing_perf_parity_test
#include <algorithm>
#include <array>
#include <cassert>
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
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "featurise/msa.h"
#include "featurise/species_pairing.h"
#include "featurise/chai_pool.h"
#include "featurise/chai_msa.h"

namespace {

static int g_checks = 0;

static void require(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL at line %d: %s\n", line, msg);
    std::fflush(stderr);
    std::abort();
  }
  ++g_checks;
}

#define REQ(cond) require((cond), #cond, __LINE__)

static const char* kProt20 = "ACDEFGHIKLMNPQRSTVWY";
static const char* kProtAll = "ACDEFGHIKLMNPQRSTVWYX-";
static const char* kLower26 = "abcdefghijklmnopqrstuvwxyz";

static std::string randQuery(std::mt19937& rng, int L, bool allowNuc = false) {
  const char* alpha = allowNuc ? "ACGUTN" : kProt20;
  const int n = (int)std::strlen(alpha);
  std::string s((size_t)L, 'A');
  for (int i = 0; i < L; ++i) s[(size_t)i] = alpha[rng() % (unsigned)n];
  return s;
}

static std::string randA3mRow(std::mt19937& rng, const std::string& query,
                              int gapPct, int mutPct, int insPct,
                              bool allowAlias = false, bool allowDot = false) {
  std::string out;
  out.reserve(query.size() + 32);
  const char* aliasChars = "BZUJO";
  for (size_t i = 0; i < query.size(); ++i) {
    if (insPct > 0 && (int)(rng() % 100) < insPct) {
      int run = 1 + (int)(rng() % 4);
      for (int k = 0; k < run; ++k) {
        if (allowDot && (rng() % 5 == 0)) out.push_back('.');
        else out.push_back(kLower26[rng() % 26]);
      }
    }
    int r = (int)(rng() % 100);
    if (r < gapPct) {
      out.push_back('-');
    } else if (r < gapPct + mutPct) {
      if (allowAlias && (rng() % 6 == 0)) out.push_back(aliasChars[rng() % 5]);
      else out.push_back(kProtAll[rng() % 21]);
    } else {
      out.push_back(query[i]);
    }
  }
  if (insPct > 0 && (int)(rng() % 100) < insPct) {
    out.push_back(kLower26[rng() % 26]);
    if (allowDot) out.push_back('.');
  }
  return out;
}

// ============================================================================
// Independent Scalar Reference Implementations
// ============================================================================

namespace ref_msa {

static bool isWs(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

static lf::A3m parseA3m(const std::string& text, bool anyLetter = false) {
  static const std::string RESIDUE = "ACDEFGHIKLMNPQRSTVWYX-";
  lf::A3m a;
  int current = -1;
  size_t pos = 0;
  while (pos <= text.size()) {
    size_t nl = text.find('\n', pos);
    size_t lineEnd = (nl == std::string::npos) ? text.size() : nl;
    size_t s = pos, e = lineEnd;
    if (e > s && text[e - 1] == '\r') --e;
    while (s < e && isWs((unsigned char)text[s])) ++s;
    while (e > s && isWs((unsigned char)text[e - 1])) --e;
    pos = lineEnd + 1;
    if (s == e || text[s] == '#') continue;
    if (text[s] == '>') {
      size_t ds = s + 1, de = e;
      while (ds < de && isWs((unsigned char)text[ds])) ++ds;
      while (de > ds && isWs((unsigned char)text[de - 1])) --de;
      if (ds == de) throw std::runtime_error("A3M contains an empty FASTA header");
      a.descriptions.emplace_back(text.data() + ds, de - ds);
      a.raw.emplace_back();
      ++current;
      continue;
    }
    if (current < 0) throw std::runtime_error("A3M sequence data appears before the first FASTA header");
    for (size_t k = s; k < e; ++k) {
      if (isWs((unsigned char)text[k]))
        throw std::runtime_error("A3M sequence " + a.descriptions[current] + " contains whitespace");
    }
    a.raw[current].append(text.data() + s, e - s);
  }
  if (a.raw.empty()) throw std::runtime_error("A3M contains no sequences");
  for (size_t row = 0; row < a.raw.size(); ++row) {
    std::string& r = a.raw[row];
    if (r.empty()) throw std::runtime_error("A3M sequence " + a.descriptions[row] + " is empty");
    std::string seq;
    std::vector<int> del;
    int ins = 0;
    for (size_t i = 0; i < r.size(); ++i) {
      unsigned char c = (unsigned char)r[i];
      if (c >= 'a' && c <= 'z') { ++ins; continue; }
      if (c == '.') continue;
      if (!anyLetter) {
        if (c == 'B') { c = 'D'; r[i] = 'D'; }
        else if (c == 'Z') { c = 'E'; r[i] = 'E'; }
        else if (c == 'U') { c = 'C'; r[i] = 'C'; }
        else if (c == 'J' || c == 'O') { c = 'X'; r[i] = 'X'; }
      }
      bool ok = anyLetter ? ((c >= 'A' && c <= 'Z') || c == '-')
                          : (c <= 127 && RESIDUE.find((char)c) != std::string::npos);
      if (!ok) {
        throw std::runtime_error("A3M sequence " + a.descriptions[row] +
                                 " contains invalid residue \"" + std::string(1, (char)c) + "\"");
      }
      seq.push_back((char)c);
      del.push_back(ins);
      ins = 0;
    }
    a.sequences.push_back(std::move(seq));
    a.deletions.push_back(std::move(del));
  }
  a.length = (int)a.sequences[0].size();
  if (a.length == 0 || a.sequences[0].find('-') != std::string::npos)
    throw std::runtime_error("the first A3M sequence must be a non-empty, ungapped query");
  for (size_t row = 0; row < a.sequences.size(); ++row) {
    if ((int)a.sequences[row].size() != a.length) {
      throw std::runtime_error("A3M row " + a.descriptions[row] + " has aligned length " +
                               std::to_string(a.sequences[row].size()) + "; expected " +
                               std::to_string(a.length));
    }
  }
  a.depth = (int)a.sequences.size();
  return a;
}

static std::string uniprotSpecies(const std::string& desc) {
  size_t a = 0, b = desc.size();
  while (a < b && isWs((unsigned char)desc[a])) ++a;
  while (b > a && isWs((unsigned char)desc[b - 1])) --b;
  std::string part = desc.substr(a, b - a);
  size_t sp = part.find(' ');
  if (sp != std::string::npos) part.resize(sp);
  if (part.size() < 3 || (part.compare(0, 3, "sp|") != 0 && part.compare(0, 3, "tr|") != 0)) return "";
  size_t b2 = part.find('|', 3);
  if (b2 == std::string::npos || part.find('|', b2 + 1) != std::string::npos) return "";
  std::string f1 = part.substr(3, b2 - 3);
  if (f1.find('-') != std::string::npos) return "";
  std::string f2 = part.substr(b2 + 1);
  size_t us = f2.find('_');
  if (us == std::string::npos) return "";
  std::string species = f2.substr(us + 1);
  size_t u2 = species.find('_');
  if (u2 != std::string::npos) species.resize(u2);
  size_t sl = species.find('/');
  if (sl != std::string::npos) species.resize(sl);
  return species;
}

static std::string trimTrailingLower(const std::string& s) {
  size_t e = s.size();
  while (e > 0 && ((s[e - 1] >= 'a' && s[e - 1] <= 'z') || s[e - 1] == '.')) --e;
  return s.substr(0, e);
}

static bool pairA3msBySpecies(const std::vector<std::string>& texts, bool anyLetter,
                              const std::vector<bool>& pairable,
                              std::string& out, std::vector<std::vector<int>>* picked = nullptr) {
  const int maxHits = 600, maxRows = 8192;
  const size_t nChains = texts.size();
  std::vector<lf::A3m> al;
  al.reserve(nChains);
  for (const auto& t : texts) al.push_back(parseA3m(t, anyLetter));
  std::vector<std::unordered_map<std::string, std::vector<int>>> spRows(nChains);
  bool any = false;
  for (size_t c = 0; c < nChains; ++c) {
    if (!pairable.empty() && !pairable[c]) continue;
    for (int r = 1; r < al[c].depth; ++r) {
      std::string sp = uniprotSpecies(al[c].descriptions[(size_t)r]);
      if (sp.empty()) continue;
      spRows[c][sp].push_back(r);
      any = true;
    }
  }
  if (!any) return false;
  std::vector<std::string> order;
  std::unordered_map<std::string, int> chainsOf, minHits;
  for (size_t c = 0; c < nChains; ++c) {
    std::vector<std::string> keys;
    for (const auto& kv : spRows[c]) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (const auto& sp : keys) {
      if (!chainsOf.count(sp)) { order.push_back(sp); minHits[sp] = maxHits; }
      chainsOf[sp] += 1;
      minHits[sp] = std::min(minHits[sp], (int)spRows[c][sp].size());
    }
  }
  std::map<int, std::vector<std::string>, std::greater<int>> byCount;
  for (const auto& sp : order) {
    int k = chainsOf[sp];
    if (k > 1) byCount[k].push_back(sp);
  }
  std::vector<std::vector<int>> selected;
  selected.push_back(std::vector<int>(nChains, 0));
  int seen = 0;
  for (const auto& kv : byCount) {
    std::vector<std::vector<int>> block;
    std::vector<double> key;
    for (const auto& sp : kv.second) {
      int mh = minHits[sp];
      for (int h = 0; h < mh; ++h) {
        std::vector<int> row(nChains, -1);
        double p = 1.0;
        for (size_t c = 0; c < nChains; ++c) {
          auto fit = spRows[c].find(sp);
          int idx = (fit != spRows[c].end()) ? fit->second[(size_t)h] : -1;
          row[c] = idx;
          p *= (double)std::abs(idx);
        }
        block.push_back(std::move(row));
        key.push_back(p);
      }
    }
    std::vector<int> at(block.size());
    std::iota(at.begin(), at.end(), 0);
    std::stable_sort(at.begin(), at.end(), [&](int a, int b) { return key[(size_t)a] < key[(size_t)b]; });
    for (int i : at) selected.push_back(std::move(block[(size_t)i]));
    seen += (int)block.size();
    if (seen >= maxRows) break;
  }
  if ((int)selected.size() > maxRows) selected.resize((size_t)maxRows);
  std::vector<std::string> gaps(nChains);
  for (size_t c = 0; c < nChains; ++c) gaps[c].assign((size_t)al[c].length, '-');
  out.clear();
  bool first = true;
  for (size_t r = 0; r < selected.size(); ++r) {
    std::string seq;
    bool hasUpper = false;
    for (size_t c = 0; c < nChains; ++c) {
      int idx = selected[r][c];
      if (idx < 0) {
        seq += gaps[c];
      } else {
        std::string piece = (c + 1 == nChains) ? al[c].raw[(size_t)idx] : trimTrailingLower(al[c].raw[(size_t)idx]);
        if (!first && !hasUpper) {
          for (char ch : piece) if (ch >= 'A' && ch <= 'Z') { hasUpper = true; break; }
        }
        seq += piece;
      }
    }
    if (!first && !hasUpper) continue;
    if (first) {
      out += ">query\n";
    } else {
      out += ">";
      for (size_t c = 0; c < nChains; ++c) {
        if (c) out += " ";
        out += std::to_string(c + 1) + ":";
        int idx = selected[r][c];
        out += (idx < 0) ? "-" : al[c].descriptions[(size_t)idx];
      }
      out += "\n";
    }
    out += seq + "\n";
    first = false;
  }
  if (picked) *picked = selected;
  return true;
}

static bool rowAlignBySpecies(const std::vector<std::vector<int>>& picked, bool prependUnpaired, bool training,
                              std::vector<std::string>& paired, std::vector<std::string>& unpaired) {
  const int pipelineCap = 50000;
  const size_t nChains = paired.size();
  std::vector<lf::A3m> pal(nChains);
  std::vector<bool> hasP(nChains, false);
  for (size_t c = 0; c < nChains; ++c) {
    if (!paired[c].empty()) { pal[c] = parseA3m(paired[c], true); hasP[c] = true; }
  }
  std::set<int> depths;
  std::unordered_map<int, std::string> speciesOf;
  bool mixed = false;
  for (size_t c = 0; c < nChains; ++c) {
    int d = hasP[c] ? pal[c].depth : 0;
    if (d > 1) depths.insert(d);
    for (int row = 1; row < d && !mixed; ++row) {
      std::string sp = uniprotSpecies(pal[c].descriptions[(size_t)row]);
      if (!sp.empty()) {
        auto res = speciesOf.emplace(row, sp);
        if (res.first->second != sp) mixed = true;
      }
    }
  }
  if (training ? (!mixed && depths.size() < 2) : (!mixed || (depths.size() < 2 && (depths.empty() || *depths.begin() < pipelineCap))))
    return false;
  for (size_t c = 0; c < nChains; ++c) {
    int d = hasP[c] ? pal[c].depth : 0;
    if (d < 2) continue;
    const lf::A3m& p = pal[c];
    std::string gap((size_t)p.length, '-');
    std::vector<uint8_t> used((size_t)d, 0);
    std::string newPaired;
    for (const auto& row : picked) {
      int idx = row[c];
      if (idx < 0) {
        newPaired += ">-\n" + gap + "\n";
      } else {
        newPaired += ">" + p.descriptions[(size_t)idx] + "\n" + p.raw[(size_t)idx] + "\n";
        if (idx < d) used[(size_t)idx] = 1;
      }
    }
    std::string later;
    if (prependUnpaired) {
      bool anyUnused = false;
      for (int row = 1; row < d; ++row) if (!used[(size_t)row]) { anyUnused = true; break; }
      if (!anyUnused) { paired[c] = std::move(newPaired); continue; }
      later = std::move(unpaired[c]);
      unpaired[c].clear();
    }
    if (unpaired[c].empty()) {
      unpaired[c] += ">" + p.descriptions[0] + "\n" + p.raw[0] + "\n";
    } else {
      unpaired[c] += "\n";
    }
    for (int row = 1; row < d; ++row) {
      if (!used[(size_t)row]) {
        unpaired[c] += ">" + p.descriptions[(size_t)row] + "\n" + p.raw[(size_t)row] + "\n";
      }
    }
    if (!later.empty()) {
      if (later.front() != '\n') unpaired[c] += "\n";
      unpaired[c] += later;
    }
    paired[c] = std::move(newPaired);
  }
  return true;
}

}  // namespace ref_msa

namespace ref_sp {

struct Row { std::string header, text, aligned; };

static int hhblitsCode(char c) {
  static const std::string order = "ACDEFGHIKLMNPQRSTVWYX-";
  switch (c) { case 'B': return 2; case 'Z': return 3; case 'U': return 1; case 'J': case 'O': return 20; default: break; }
  size_t at = order.find(c);
  if (at == std::string::npos)
    throw std::runtime_error(std::string("an alignment column holds '") + c + "', not a residue or '-'");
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
  if (header.size() < 10 || header.compare(0, 10, "UniRef100_") != 0) return "";
  size_t tax = header.find(" TaxID=", 10);
  if (tax == std::string::npos) return "";
  size_t end = tax + 7;
  while (end < header.size() && header[end] >= '0' && header[end] <= '9') ++end;
  if (end == tax + 7 || (end < header.size() && header[end] != ' ')) return "";
  size_t rep = header.rfind(" RepID=");
  if (rep == std::string::npos || rep < end) return "";
  std::string id = header.substr(rep + 7);
  size_t under = id.rfind('_');
  if (id.find_first_of(" \t") != std::string::npos || under == std::string::npos || under == 0) return "";
  std::string mnemonic = id.substr(under + 1);
  if (mnemonic.empty() || mnemonic.size() > 5) return "";
  for (char c : mnemonic) {
    unsigned char uc = (unsigned char)c;
    if (!((uc >= 'A' && uc <= 'Z') || (uc >= 'a' && uc <= 'z') || (uc >= '0' && uc <= '9'))) return "";
  }
  return key == "taxid" ? header.substr(tax + 7, end - tax - 7) : mnemonic;
}

static lf::pairing::Paired pairBySpecies(const std::vector<std::string>& a3ms, const std::string& key) {
  if (key != "species" && key != "taxid")
    throw std::runtime_error("--pair-by takes species or taxid, not " + key);
  const size_t chains = a3ms.size();
  if (chains < 2)
    throw std::runtime_error("--pair-by pairs a complex's chains: give one --a3m a chain");
  std::vector<std::vector<Row>> rows(chains);
  std::vector<std::vector<std::vector<uint8_t>>> codes(chains);
  std::vector<size_t> widths(chains, 0);
  std::vector<std::map<std::string, std::vector<int>>> byLabel(chains);
  for (size_t c = 0; c < chains; ++c) {
    auto all = readRows(a3ms[c]);
    if (all.empty()) throw std::runtime_error("alignment " + std::to_string(c + 1) + " has no rows");
    std::set<std::string> seen;
    for (auto& r : all) {
      if (!seen.insert(r.aligned).second) continue;
      if (rows[c].empty()) widths[c] = r.aligned.size();
      else if (r.aligned.size() != widths[c])
        throw std::runtime_error("alignment " + std::to_string(c + 1) + ": a row of " + std::to_string(r.aligned.size())
                                 + " columns against its query's " + std::to_string(widths[c]));
      std::vector<uint8_t> code(widths[c]);
      for (size_t j = 0; j < widths[c]; ++j) code[j] = (uint8_t)hhblitsCode(r.aligned[j]);
      int idx = (int)rows[c].size();
      rows[c].push_back(std::move(r));
      codes[c].push_back(std::move(code));
      if (idx > 0) {
        std::string lab = labelOf(rows[c][(size_t)idx].header, key);
        if (!lab.empty()) byLabel[c][lab].push_back(idx);
      }
    }
  }
  bool same = true;
  for (size_t c = 1; c < chains; ++c)
    if (rows[c][0].aligned != rows[0][0].aligned) { same = false; break; }
  if (same)
    throw std::runtime_error("--pair-by: every chain is the same sequence, and AlphaFold-Multimer does not pair a homomer");

  std::map<std::string, std::vector<size_t>> counts;
  for (size_t c = 0; c < chains; ++c)
    for (const auto& kv : byLabel[c]) {
      auto& vec = counts[kv.first];
      if (vec.empty()) vec.assign(chains, 0);
      vec[c] = kv.second.size();
    }
  std::vector<std::string> labels;
  std::vector<size_t> takePerLabel;
  for (const auto& kv : counts) {
    size_t present = 0, tk = 600;
    bool tooMany = false;
    for (size_t c = 0; c < chains; ++c) {
      size_t n = kv.second[c];
      if (n == 0) continue;
      ++present;
      if (n > 600) { tooMany = true; break; }
      if (n < tk) tk = n;
    }
    if (present > 1 && !tooMany) {
      labels.push_back(kv.first);
      takePerLabel.push_back(tk);
    }
  }

  std::vector<std::vector<std::vector<int>>> ranked(chains);
  for (size_t c = 0; c < chains; ++c) {
    ranked[c].resize(labels.size());
    const auto& qCode = codes[c][0];
    for (size_t li = 0; li < labels.size(); ++li) {
      auto it = byLabel[c].find(labels[li]);
      if (it == byLabel[c].end()) continue;
      std::vector<std::pair<int, int>> scored;
      for (int idx : it->second) {
        int match = 0;
        for (size_t j = 0; j < widths[c]; ++j) match += (codes[c][(size_t)idx][j] == qCode[j]);
        scored.push_back({match, idx});
      }
      std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
      });
      size_t take = std::min(scored.size(), takePerLabel[li]);
      ranked[c][li].resize(take);
      for (size_t i = 0; i < take; ++i) ranked[c][li][i] = scored[i].second;
    }
  }

  std::vector<std::vector<std::vector<int>>> byCount(chains + 1);
  for (size_t li = 0; li < labels.size(); ++li) {
    size_t tk = takePerLabel[li];
    for (size_t k = 0; k < tk; ++k) {
      std::vector<int> row(chains, -1);
      size_t count = 0;
      for (size_t c = 0; c < chains; ++c) {
        if (k < ranked[c][li].size()) { row[c] = ranked[c][li][k]; ++count; }
      }
      if (count >= 2) byCount[count].push_back(std::move(row));
    }
  }
  std::vector<std::vector<int>> uncropped;
  uncropped.push_back(std::vector<int>(chains, 0));
  for (size_t count = chains; count >= 2; --count) {
    auto& list = byCount[count];
    std::vector<long long> product(list.size());
    for (size_t i = 0; i < list.size(); ++i) {
      uint64_t p = 1;
      for (int idx : list[i]) p *= (uint64_t)(int64_t)idx;
      long long v = (long long)p;
      product[i] = v < 0 && v != LLONG_MIN ? -v : v;
    }
    std::vector<size_t> order(list.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return product[a] != product[b] ? product[a] < product[b] : a < b;
    });
    for (size_t i : order) uncropped.push_back(std::move(list[i]));
  }
  size_t croppedPairs = std::min(uncropped.size(), (size_t)1024);
  lf::pairing::Paired out;
  out.pairs = croppedPairs - 1;
  out.paired.resize(chains);
  out.unpaired.resize(chains);
  for (size_t c = 0; c < chains; ++c) {
    std::set<std::vector<uint8_t>> pairedCodes;
    for (const auto& prow : uncropped) {
      if (prow[c] < 0) pairedCodes.insert(std::vector<uint8_t>(widths[c], 21));
      else pairedCodes.insert(codes[c][(size_t)prow[c]]);
    }
    size_t nonGap = 0;
    for (size_t p = 0; p < croppedPairs; ++p) {
      int r = uncropped[p][c];
      if (r < 0) {
        out.paired[c] += ">gap\n" + std::string(widths[c], '-') + "\n";
      } else {
        ++nonGap;
        out.paired[c] += ">" + rows[c][(size_t)r].header + "\n" + rows[c][(size_t)r].text + "\n";
      }
    }
    size_t room = nonGap >= 2048 ? 0 : 2048 - nonGap;
    out.unpaired[c] += ">" + rows[c][0].header + "\n" + rows[c][0].text + "\n";
    size_t kept = 0;
    for (size_t r = 0; r < rows[c].size() && kept < room; ++r) {
      if (pairedCodes.count(codes[c][r])) continue;
      out.unpaired[c] += ">" + rows[c][r].header + "\n" + rows[c][r].text + "\n";
      ++kept;
    }
  }
  return out;
}

}  // namespace ref_sp

namespace ref_chai {

static size_t tokeniseExact(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  static const std::string PROTEIN = "ARNDCQEGHILKMFPSTWYV";
  size_t out = 0;
  int lower = 0;
  for (unsigned char ch : row) {
    int code = -1;
    if (ch == '-') code = lf::MSA_GAP;
    else if (ch >= 'A' && ch <= 'Z') {
      size_t p = PROTEIN.find((char)ch);
      code = (p == std::string::npos) ? 20 : (int)p;
    }
    if (code >= 0) {
      if (out >= width) return out;
      tokOut[out] = (uint8_t)code;
      delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
      ++out;
      lower = 0;
    } else if (ch >= 'a' && ch <= 'z') {
      ++lower;
    }
  }
  for (size_t k = out; k < width; ++k) {
    tokOut[k] = (uint8_t)lf::MSA_GAP;
    delOut[k] = 0;
  }
  return out;
}

static std::vector<std::string> splitMerged(const std::string& text, const std::vector<int>& lengths,
                                            const std::vector<int>& chainIds, bool keepGapRows = false) {
  std::vector<std::string> out(lengths.size());
  if (lengths.empty()) return out;
  auto recs = lf::chaiFasta(text);
  for (size_t r = 0; r < recs.size(); ++r) {
    std::vector<std::string> piece(lengths.size());
    std::vector<bool> hasUpper(lengths.size(), false);
    size_t chain = 0;
    int col = 0;
    std::string pending;
    for (char ch : recs[r].second) {
      if (ch == '.' || (ch >= 'a' && ch <= 'z')) { pending.push_back(ch); continue; }
      if (!((ch >= 'A' && ch <= 'Z') || ch == '-')) continue;
      while (chain + 1 < lengths.size() && col >= lengths[chain]) { ++chain; col = 0; }
      if (!pending.empty()) { piece[chain] += pending; pending.clear(); }
      piece[chain].push_back(ch);
      if (ch != '-') hasUpper[chain] = true;
      ++col;
    }
    if (!pending.empty()) piece.back() += pending;
    for (size_t k = 0; k < lengths.size(); ++k) {
      if (!keepGapRows && r > 0 && !hasUpper[k]) continue;
      out[k] += ">" + lf::chaiChainHeader(recs[r].first, chainIds[k]) + "\n" + piece[k] + "\n";
    }
  }
  return out;
}

static std::vector<lf::ChaiTableRow> serverTable(const std::string& paired, const std::string& unpaired) {
  std::vector<lf::ChaiTableRow> t;
  std::set<std::string> pairedSeqs;
  auto pr = lf::chaiFasta(paired);
  for (size_t i = 0; i < pr.size(); ++i) {
    if (lf::chaiAllGap(pr[i].second)) continue;
    std::string src = t.empty() ? "query"
        : (pr[i].first.compare(0, 6, "UniRef") == 0 ? "uniref90" : "bfd_uniclust");
    t.push_back({pr[i].second, src, std::to_string(i)});
    pairedSeqs.insert(pr[i].second);
  }
  auto ur = lf::chaiFasta(unpaired);
  for (size_t i = 1; i < ur.size(); ++i) {
    if (lf::chaiAllGap(ur[i].second) || pairedSeqs.count(ur[i].second)) continue;
    std::string src = t.empty() ? "query"
        : (ur[i].first.compare(0, 6, "UniRef") == 0 ? "uniref90" : "bfd_uniclust");
    t.push_back({ur[i].second, src, ""});
  }
  return t;
}

static std::vector<std::string> records(const std::string& text) {
  std::vector<std::string> out;
  std::string current;
  size_t pos = 0;
  while (pos <= text.size()) {
    size_t nl = text.find('\n', pos);
    size_t end = nl == std::string::npos ? text.size() : nl;
    size_t a = pos, z = end;
    while (a < z && ref_msa::isWs((unsigned char)text[a])) ++a;
    while (z > a && ref_msa::isWs((unsigned char)text[z - 1])) --z;
    if (a < z && text[a] == '>') {
      if (!current.empty()) { out.push_back(current); current.clear(); }
    } else if (a < z) {
      current.append(text.data() + a, z - a);
    }
    pos = end + 1;
  }
  if (!current.empty()) out.push_back(current);
  return out;
}

static std::vector<lf::HeadedRecord> headedRecords(const std::string& text) {
  std::vector<lf::HeadedRecord> out;
  lf::HeadedRecord current;
  size_t pos = 0;
  while (pos <= text.size()) {
    size_t nl = text.find('\n', pos);
    size_t end = nl == std::string::npos ? text.size() : nl;
    size_t a = pos, z = end;
    while (a < z && ref_msa::isWs((unsigned char)text[a])) ++a;
    while (z > a && ref_msa::isWs((unsigned char)text[z - 1])) --z;
    if (a < z && text[a] == '>') {
      if (!current.row.empty()) out.push_back(current);
      current.header.assign(text.data() + a + 1, z - a - 1);
      current.row.clear();
    } else if (a < z) {
      current.row.append(text.data() + a, z - a);
    }
    pos = end + 1;
  }
  if (!current.row.empty()) out.push_back(current);
  return out;
}

static bool applyChaiMsa(lf::Batch& b, const std::vector<lf::ChaiChain>& chains,
                         const std::vector<std::vector<lf::ChaiTableRow>>& tables, bool coversNucleic) {
  const int tokens = b.tokens;
  const size_t nChains = chains.size();
  std::vector<std::vector<int>> tokenOf(nChains);
  for (int t = 0; t < tokens; ++t) {
    int c = b.asymId[t] - 1;
    if (c >= 0 && (size_t)c < nChains && b.seqMask[t]) tokenOf[(size_t)c].push_back(t);
  }
  struct Ctx {
    int depth = 0, width = 0;
    std::vector<std::vector<int>> tok, del;
    std::vector<int> key, src;
  };
  std::vector<Ctx> contexts(nChains);
  std::map<std::string, int> keyMap;
  bool any = false;
  for (size_t c = 0; c < nChains; ++c) {
    Ctx& m = contexts[c];
    m.width = (int)tokenOf[c].size();
    bool hasTable = (chains[c].kind == "protein" || coversNucleic) && c < tables.size() && !tables[c].empty();
    if (hasTable) {
      const auto& tbl = tables[c];
      auto order = lf::chai_detail::chaiParseIndices(tbl);
      const size_t seqLen = chains[c].sequence.size();
      std::vector<uint8_t> qTok, qDel;
      lf::chai_detail::chaiTokeniseBytes(chains[c].sequence, -1, qTok, qDel);
      m.depth = (int)order.size();
      m.tok.assign((size_t)m.depth, std::vector<int>((size_t)m.width, lf::MSA_GAP));
      m.del.assign((size_t)m.depth, std::vector<int>((size_t)m.width, 0));
      m.key.assign((size_t)m.depth, -1);
      m.src.assign((size_t)m.depth, 4);
      for (int ru = 0; ru < m.depth; ++ru) {
        const auto& tr = tbl[(size_t)order[(size_t)ru]];
        std::vector<uint8_t> wTok(seqLen), wDel(seqLen);
        (void)tokeniseExact(tr.seq, seqLen, wTok.data(), wDel.data());
        if (wTok != qTok) any = true;
        if (!tr.key.empty()) {
          auto it = keyMap.find(tr.key);
          if (it == keyMap.end()) {
            int id = (int)keyMap.size();
            keyMap.emplace(tr.key, id);
            m.key[(size_t)ru] = id;
          } else {
            m.key[(size_t)ru] = it->second;
          }
        }
        m.src[(size_t)ru] = lf::chaiSourceInt(tr.source);
        const int rowLen = (int)seqLen;
        for (int k = 0; k < m.width; ++k) {
          int col = std::min(b.residueIndex[tokenOf[c][(size_t)k]] - 1, rowLen - 1);
          m.tok[(size_t)ru][(size_t)k] = col >= 0 ? (int)wTok[(size_t)col] : lf::MSA_GAP;
          m.del[(size_t)ru][(size_t)k] = col >= 0 ? (int)wDel[(size_t)col] : 0;
        }
      }
    } else {
      std::vector<uint8_t> wTok, wDel;
      lf::chai_detail::chaiTokeniseBytes(chains[c].sequence, -1, wTok, wDel);
      m.depth = 1;
      m.tok.assign(1, std::vector<int>((size_t)m.width, lf::MSA_GAP));
      m.del.assign(1, std::vector<int>((size_t)m.width, 0));
      m.key.assign(1, -1);
      m.src.assign(1, lf::chaiSourceInt("query"));
      for (int k = 0; k < m.width; ++k) {
        int col = std::min(b.residueIndex[tokenOf[c][(size_t)k]] - 1, (int)wTok.size() - 1);
        m.tok[0][(size_t)k] = col >= 0 ? (int)wTok[(size_t)col] : lf::MSA_GAP;
        m.del[0][(size_t)k] = col >= 0 ? (int)wDel[(size_t)col] : 0;
      }
    }
  }
  if (!any) return false;
  std::map<int, std::vector<int>> ligandTokens;
  for (int t = 0; t < tokens; ++t)
    if (t < (int)b.isLigand.size() && b.isLigand[t] && b.seqMask[t]) ligandTokens[b.asymId[t]].push_back(t);
  for (auto& kv : ligandTokens) {
    Ctx m;
    m.depth = 1;
    m.width = (int)kv.second.size();
    m.tok.assign(1, std::vector<int>((size_t)m.width, 20));
    m.del.assign(1, std::vector<int>((size_t)m.width, 0));
    m.key.assign(1, -1);
    m.src.assign(1, lf::chaiSourceInt("query"));
    contexts.push_back(std::move(m));
    tokenOf.push_back(kv.second);
  }
  // Independent scalar reference Chai-1 prepair_ukey join + drop_duplicates
  const long FULL_DEPTH = 16384, MAX_PAIRED = 8192;
  const int PAD = 31;
  const size_t totalCtx = contexts.size();
  using Ukey = std::pair<int, int>;
  const Ukey QUERY{-999, -999};
  std::vector<std::map<Ukey, int>> ukeys(totalCtx);
  std::vector<std::vector<Ukey>> orders(totalCtx);
  for (size_t c = 0; c < totalCtx; ++c) {
    const auto& m = contexts[c];
    if (m.depth <= 0) continue;
    std::map<int, std::vector<std::pair<int, int>>> byKey;
    for (int r = 1; r < m.depth; ++r) {
      if (m.width == 0) break;
      int edits = 0;
      for (int k = 0; k < m.width; ++k) edits += (m.tok[(size_t)r][(size_t)k] != m.tok[0][(size_t)k]);
      byKey[m.key[(size_t)r]].push_back({edits, r});
    }
    std::vector<Ukey> rankOf((size_t)m.depth);
    for (const auto& kv : byKey) {
      const auto& vec = kv.second;
      std::vector<int> idx(vec.size());
      std::iota(idx.begin(), idx.end(), 0);
      std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return vec[(size_t)x].first < vec[(size_t)y].first; });
      for (size_t i = 0; i < vec.size(); ++i) rankOf[(size_t)vec[i].second] = {kv.first, idx[i]};
    }
    ukeys[c][QUERY] = 0;
    orders[c].push_back(QUERY);
    for (int r = 1; r < m.depth; ++r) {
      if (m.width == 0 || m.key[(size_t)r] < 0) continue;
      Ukey u = rankOf[(size_t)r];
      auto res = ukeys[c].emplace(u, r);
      if (res.second) orders[c].push_back(u);
      else res.first->second = r;
    }
  }
  int nMsas = 0;
  for (const auto& m : contexts) nMsas += (m.depth > 1);
  std::map<Ukey, int> count;
  std::vector<Ukey> seen;
  for (size_t c = 0; c < totalCtx; ++c) {
    for (const auto& u : orders[c]) {
      auto res = count.emplace(u, 0);
      if (res.second) seen.push_back(u);
      ++res.first->second;
    }
  }
  std::vector<Ukey> selected;
  for (const auto& u : seen)
    if (count[u] >= nMsas && (long)selected.size() < MAX_PAIRED) selected.push_back(u);
  std::vector<std::vector<int>> rows(totalCtx);
  int depth = 0;
  for (size_t c = 0; c < totalCtx; ++c) {
    std::vector<uint8_t> used((size_t)contexts[c].depth, 0);
    for (const auto& u : selected) {
      auto it = ukeys[c].find(u);
      int r = (it == ukeys[c].end()) ? -1 : it->second;
      rows[c].push_back(r);
      if (r >= 0) used[(size_t)r] = 1;
    }
    for (int r = 0; r < contexts[c].depth && (long)rows[c].size() < FULL_DEPTH; ++r)
      if (!used[(size_t)r]) rows[c].push_back(r);
    if ((long)rows[c].size() > FULL_DEPTH) rows[c].resize((size_t)FULL_DEPTH);
    depth = std::max(depth, (int)rows[c].size());
  }
  std::set<std::vector<int>> seenMerged;
  std::vector<std::vector<int>> keptTok, keptDel, keptPaired, keptSrc, keptMask;
  for (int i = 0; i < depth; ++i) {
    std::vector<int> mt((size_t)tokens, PAD), md((size_t)tokens, 0);
    std::vector<int> ms((size_t)tokens, 4), mm((size_t)tokens, 0), mk((size_t)tokens, -1);
    for (size_t c = 0; c < totalCtx; ++c) {
      if ((size_t)i >= rows[c].size()) continue;
      int r = rows[c][(size_t)i];
      if (r < 0) continue;
      for (int k = 0; k < contexts[c].width; ++k) {
        int t = tokenOf[c][(size_t)k];
        mt[(size_t)t] = contexts[c].tok[(size_t)r][(size_t)k];
        md[(size_t)t] = contexts[c].del[(size_t)r][(size_t)k];
        ms[(size_t)t] = contexts[c].src[(size_t)r];
        mk[(size_t)t] = contexts[c].key[(size_t)r];
        mm[(size_t)t] = 1;
      }
    }
    if (!seenMerged.insert(mt).second) continue;
    std::vector<int> mp((size_t)tokens, 0);
    int rk0 = tokens > 0 ? mk[0] : -1;
    for (int t = 0; t < tokens; ++t) {
      if (!mm[(size_t)t]) ms[(size_t)t] = 4;
      mp[(size_t)t] = (mm[(size_t)t] && mk[(size_t)t] >= 0 && mk[(size_t)t] == rk0) ? 1 : 0;
    }
    keptTok.push_back(std::move(mt));
    keptDel.push_back(std::move(md));
    keptPaired.push_back(std::move(mp));
    keptSrc.push_back(std::move(ms));
    keptMask.push_back(std::move(mm));
  }
  int S = (int)keptTok.size();
  b.sequences = S;
  b.msa.assign((size_t)S * (size_t)tokens, (int8_t)lf::MSA_GAP);
  b.deletionMatrix.assign((size_t)S * (size_t)tokens, 0);
  b.msaPaired.assign((size_t)S * (size_t)tokens, 0);
  b.msaSource.assign((size_t)S * (size_t)tokens, 4);
  b.msaMask.assign((size_t)S * (size_t)tokens, 0);
  for (int r = 0; r < S; ++r) {
    for (int t = 0; t < tokens; ++t) {
      size_t idx = (size_t)r * (size_t)tokens + (size_t)t;
      b.msa[idx] = (int8_t)keptTok[(size_t)r][(size_t)t];
      b.deletionMatrix[idx] = (uint8_t)keptDel[(size_t)r][(size_t)t];
      b.msaPaired[idx] = (uint8_t)keptPaired[(size_t)r][(size_t)t];
      b.msaSource[idx] = (int8_t)keptSrc[(size_t)r][(size_t)t];
      b.msaMask[idx] = (uint8_t)keptMask[(size_t)r][(size_t)t];
    }
  }
  b.pairedRows = 0;
  // Profile & deletion mean
  for (size_t c = 0; c < nChains; ++c) {
    const auto& m = contexts[c];
    if (!m.width) continue;
    std::set<std::vector<int>> seen;
    std::vector<int> kept;
    for (int r = 0; r < m.depth; ++r)
      if (seen.insert(m.tok[(size_t)r]).second) kept.push_back(r);
    std::vector<int> counts((size_t)m.width * lf::RESTYPES, 0);
    std::vector<int64_t> dels((size_t)m.width, 0);
    for (int r : kept) {
      for (int k = 0; k < m.width; ++k) {
        int v = m.tok[(size_t)r][(size_t)k];
        if (v < lf::RESTYPES) counts[(size_t)k * lf::RESTYPES + (size_t)v] += 1;
        dels[(size_t)k] += m.del[(size_t)r][(size_t)k];
      }
    }
    for (int k = 0; k < m.width; ++k) {
      long total = 0;
      for (int q = 0; q < lf::RESTYPES; ++q) {
        counts[(size_t)k * lf::RESTYPES + (size_t)q] %= 256;
        total += counts[(size_t)k * lf::RESTYPES + (size_t)q];
      }
      int t = tokenOf[c][(size_t)k];
      double denom = (double)std::max(total, 1L);
      for (int q = 0; q < lf::RESTYPES; ++q)
        b.profile[(size_t)t * lf::RESTYPES + (size_t)q] = (float)((double)counts[(size_t)k * lf::RESTYPES + (size_t)q] / denom);
      b.deletionMean[(size_t)t] = (float)((double)dels[(size_t)k] / (double)kept.size());
    }
  }
  for (int t = 0; t < tokens; ++t) {
    if (t >= (int)b.isLigand.size() || !b.isLigand[t] || !b.seqMask[t]) continue;
    b.msa[(size_t)t] = 20;
    for (int row = 1; row < b.sequences; ++row) b.msa[(size_t)row * (size_t)tokens + (size_t)t] = 31;
    for (int k = 0; k < lf::RESTYPES; ++k) b.profile[(size_t)t * lf::RESTYPES + (size_t)k] = k == 20 ? 1.f : 0.f;
  }
  return true;
}

}  // namespace ref_chai

// ============================================================================
// Comparison Helpers
// ============================================================================

static void checkA3mEq(const lf::A3m& a, const lf::A3m& b) {
  REQ(a.depth == b.depth);
  REQ(a.length == b.length);
  REQ(a.descriptions == b.descriptions);
  REQ(a.raw == b.raw);
  REQ(a.sequences == b.sequences);
  REQ(a.deletions == b.deletions);
}

static void checkFlatVsA3m(const lf::detail::FlatA3m& f, const lf::A3m& a) {
  REQ(f.depth == a.depth);
  REQ(f.length == a.length);
  for (int r = 0; r < a.depth; ++r) {
    REQ(std::memcmp(f.rowSeq(r), a.sequences[(size_t)r].data(), (size_t)a.length) == 0);
    for (int c = 0; c < a.length; ++c) {
      const size_t idx = (size_t)r * (size_t)a.length + (size_t)c;
      const uint8_t d8 = f.del8.data()[idx];
      const int dVal = (d8 < 255 || !f.hasOverflow()) ? (int)d8 : lf::detail::lookupOverflow(f.delOverflow, idx);
      REQ(dVal == a.deletions[(size_t)r][(size_t)c]);
    }
  }
}

static void checkFlatMsaRowsVsMsaRows(const lf::FlatMsaRows& fm, const lf::MsaRows& mm) {
  REQ(fm.rows == (int)mm.msa.size());
  REQ(fm.unpairedFrom == mm.unpairedFrom);
  REQ(fm.hasProfile == mm.hasProfile);
  if (fm.rows > 0) {
    REQ(fm.width == (int)mm.msa[0].size());
    for (int r = 0; r < fm.rows; ++r) {
      REQ((int)mm.msa[(size_t)r].size() == fm.width);
      REQ(std::memcmp(fm.msa.data() + (size_t)r * (size_t)fm.width,
                      mm.msa[(size_t)r].data(), (size_t)fm.width) == 0);
      REQ(std::memcmp(fm.deletionMatrix.data() + (size_t)r * (size_t)fm.width,
                      mm.deletionMatrix[(size_t)r].data(), (size_t)fm.width) == 0);
    }
  }
  REQ(fm.profileRows == (int)mm.profileMsa.size());
  if (fm.profileRows > 0) {
    REQ(fm.profileWidth == (int)mm.profileMsa[0].size());
    for (int r = 0; r < fm.profileRows; ++r) {
      REQ((int)mm.profileMsa[(size_t)r].size() == fm.profileWidth);
      for (int c = 0; c < fm.profileWidth; ++c) {
        const size_t idx = (size_t)r * (size_t)fm.profileWidth + (size_t)c;
        REQ((int)fm.profileMsa[idx] == mm.profileMsa[(size_t)r][(size_t)c]);
        const uint8_t d8 = fm.profileDel8[idx];
        const int dVal = (d8 < 255 || fm.profileDelOverflow.empty())
                             ? (int)d8
                             : lf::detail::lookupOverflow(fm.profileDelOverflow, idx);
        REQ((float)dVal == mm.profileDeletionMatrix[(size_t)r][(size_t)c]);
      }
    }
  }
}

static void checkBatchChaiEq(const lf::Batch& a, const lf::Batch& b) {
  REQ(a.sequences == b.sequences);
  REQ(a.pairedRows == b.pairedRows);
  REQ(a.msa == b.msa);
  REQ(a.msaPaired == b.msaPaired);
  REQ(a.msaSource == b.msaSource);
  REQ(a.msaMask == b.msaMask);
  REQ(a.deletionMatrix == b.deletionMatrix);
  REQ(a.profile.size() == b.profile.size());
  if (!a.profile.empty()) {
    REQ(std::memcmp(a.profile.data(), b.profile.data(), a.profile.size() * sizeof(float)) == 0);
  }
  REQ(a.deletionMean.size() == b.deletionMean.size());
  if (!a.deletionMean.empty()) {
    REQ(std::memcmp(a.deletionMean.data(), b.deletionMean.data(),
                    a.deletionMean.size() * sizeof(float)) == 0);
  }
}

// ============================================================================
// Test 1: msa.h Parsing, Decoding, Flat/Raw/Merged, a3mQueryMatches
// ============================================================================

static void testMsaParsingAndDecoding() {
  std::mt19937 rng(4001);

  // 1a. All critical AVX2 / SWAR / scalar lengths + adversarial insertion & overflow patterns
  const int lengths[] = {1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256, 257};
  for (int L : lengths) {
    for (int anyLetter = 0; anyLetter <= 1; ++anyLetter) {
      std::string q = randQuery(rng, L, anyLetter != 0);
      std::string a3m;
      a3m += "# leading comment\r\n";
      a3m += "  >query  \r\n" + q + "\r\n";
      // Row with all-lowercase 40B & 72B blocks (hits aMask == 0 path), dots, BZUJO, overflow deletions 254/255/256/512
      std::string rowAdv;
      rowAdv.append(254, 'a');
      rowAdv.push_back(anyLetter ? 'B' : 'B');  // first residue
      if (L >= 2) {
        rowAdv.append(255, 'b');
        rowAdv.push_back('Z');
      }
      if (L >= 3) {
        rowAdv.append(256, 'c');
        rowAdv.push_back('U');
      }
      if (L >= 4) {
        rowAdv.append(512, 'd');
        rowAdv.push_back('J');
      }
      if (L >= 5) {
        rowAdv.append(40, 'e');
        rowAdv.append(10, '.');
        rowAdv.push_back('O');
      }
      for (int i = std::min(L, 5); i < L; ++i) {
        if (i % 7 == 0) rowAdv.append("ab.c");
        rowAdv.push_back((i % 3 == 0) ? '-' : q[(size_t)i]);
      }
      rowAdv.append(35, 'z');  // trailing lowercase > 32B
      a3m += ">adv_overflow\n" + rowAdv + "\n";
      // Multi-line wrapped sequence with CRLF and comments
      std::string rowWrap = randA3mRow(rng, q, 20, 30, 35, true, true);
      a3m += ">wrapped\r\n";
      for (size_t off = 0; off < rowWrap.size(); off += 19) {
        a3m += rowWrap.substr(off, 19) + "\r\n";
      }
      // Dense random rows
      for (int r = 0; r < 6; ++r) {
        a3m += ">hit_" + std::to_string(r) + "\n";
        a3m += randA3mRow(rng, q, 15, 25, (r == 0) ? 0 : 25, true, true) + "\n";
      }

      lf::A3m ref = ref_msa::parseA3m(a3m, anyLetter != 0);
      lf::A3m got = lf::parseA3m(a3m, anyLetter != 0);
      checkA3mEq(got, ref);

      lf::detail::FlatA3m flat;
      bool flatOk = lf::detail::tryParseA3mFlat(a3m, anyLetter != 0, flat, 4);
      REQ(flatOk);
      checkFlatVsA3m(flat, ref);

      REQ(lf::a3mQueryMatches(a3m, q, anyLetter != 0));
      std::string badQ = q;
      badQ[0] = (badQ[0] == 'A') ? 'C' : 'A';
      REQ(!lf::a3mQueryMatches(a3m, badQ, anyLetter != 0));
    }
  }

  // 1b. Parallel chunk gates: below (< 256 KB), mid (~320 KB, hits parseA3m parallel), above (>= 512 KB, hits tryParseA3mRaw/Flat/a3mQueryMatches/buildMergedFlatA3m chunk-parallel!)
  const int rowCounts[] = {300, 1200, 2600};  // ~100 KB, ~380 KB, ~830 KB for L=260
  for (int N : rowCounts) {
    const int L = 260;
    std::string q = randQuery(rng, L);
    std::string a3m;
    a3m.reserve((size_t)N * (size_t)(L + 60));
    a3m += ">query\n" + q + "\n";
    for (int r = 1; r < N; ++r) {
      a3m += ">sp|P" + std::to_string(r) + "|PROT_HUMAN\n";
      if (r == N / 2) {
        // Overflow deletion in the middle chunk!
        std::string s(300, 'k');
        s += q;
        s[300 + 33] = 'B';
        s[300 + 65] = 'U';
        a3m += s + "\n";
      } else {
        a3m += randA3mRow(rng, q, 12, 20, 12, true, true) + "\n";
      }
    }
    lf::A3m ref = ref_msa::parseA3m(a3m, false);
    lf::A3m got = lf::parseA3m(a3m, false);
    checkA3mEq(got, ref);

    lf::detail::FlatA3m flat;
    REQ(lf::detail::tryParseA3mFlat(a3m, false, flat, 8));
    checkFlatVsA3m(flat, ref);

    lf::detail::RawA3m raw;
    REQ(lf::detail::tryParseA3mRaw(a3m, false, raw, 8));
    REQ(raw.depth() == ref.depth);
    REQ(raw.length == ref.length);
    for (int r = 0; r < raw.depth(); ++r) {
      REQ(raw.desc(r) == ref.descriptions[(size_t)r]);
    }

    REQ(lf::a3mQueryMatches(a3m, q, false));
    std::string badQ = q;
    badQ.back() = (badQ.back() == 'W') ? 'Y' : 'W';
    REQ(!lf::a3mQueryMatches(a3m, badQ, false));
  }

  // 1c. buildMergedFlatA3m vs mergeRowAlignedChainA3ms + refParseA3m (1, 2, 3, 4 chains, fallback chains, <512KB & >=512KB)
  for (int scale = 0; scale < 2; ++scale) {
    const int nRows = (scale == 0) ? 40 : 1200;
    const int lens[4] = {33, 64, 15, 130};
    std::vector<std::string> qs(4), texts(4);
    for (int c = 0; c < 4; ++c) {
      qs[(size_t)c] = randQuery(rng, lens[c]);
      if (c == 2) continue;  // test fallback-only chain!
      texts[(size_t)c] = ">query\n" + qs[(size_t)c] + "\n";
      for (int r = 1; r < nRows; ++r) {
        texts[(size_t)c] += ">h" + std::to_string(r) + "\n";
        if (r == nRows / 2 && c == 1) {
          texts[(size_t)c] += std::string(270, 'a') + qs[(size_t)c] + "\n";
        } else {
          texts[(size_t)c] += randA3mRow(rng, qs[(size_t)c], 15, 20, 15, true, true) + "\n";
        }
      }
    }
    // First test all non-empty chains against mergeRowAlignedChainA3ms
    std::vector<std::string> nonEmpty = {texts[0], texts[1], texts[3]};
    std::string mergedStr = lf::mergeRowAlignedChainA3ms(nonEmpty, false);
    lf::A3m mergedRef = ref_msa::parseA3m(mergedStr, false);
    std::vector<const std::string*> ptrs = {&texts[0], &texts[1], &texts[3]};
    std::vector<std::string> fbs = {qs[0], qs[1], qs[3]};
    lf::detail::FlatA3m mergedFlat;
    REQ(lf::detail::buildMergedFlatA3m(ptrs, fbs, false, mergedFlat));
    checkFlatVsA3m(mergedFlat, mergedRef);

    // Also test with fallback-only chain (texts[2] is nullptr)
    std::string fbA3m = ">query\n" + qs[2] + "\n";
    for (int r = 1; r < nRows; ++r) fbA3m += ">gap\n" + std::string((size_t)lens[2], '-') + "\n";
    std::vector<std::string> all4 = {texts[0], texts[1], fbA3m, texts[3]};
    lf::A3m merged4Ref = ref_msa::parseA3m(lf::mergeRowAlignedChainA3ms(all4, false), false);
    std::vector<const std::string*> ptrs4 = {&texts[0], &texts[1], nullptr, &texts[3]};
    lf::detail::FlatA3m merged4Flat;
    REQ(lf::detail::buildMergedFlatA3m(ptrs4, qs, false, merged4Flat));
    checkFlatVsA3m(merged4Flat, merged4Ref);
  }
}

// ============================================================================
// Test 2: msa.h Species Pairing, Row Alignment, Dedup, Encoding, AF3 Flat
// ============================================================================

static void testMsaSpeciesPairingAndAf3() {
  std::mt19937 rng(4002);

  // 2a. Species pairing edge cases: <=8B & >8B identical-prefix species, last-chain-only species,
  // partial overlaps (cc=4,3,2,1), 600 vs 601 maxHits cap, pairable mask, small and >600KB large.
  const std::vector<std::string> speciesPool = {
      "A", "HUMAN", "MOUSE_EXTRA", "ECOLI", "12345678",
      "HUMAN000", "HUMAN000A", "HUMAN0001", "HUMAN0002", "LONGSPECIESALPHA1", "LONGSPECIESALPHA2"
  };

  for (int big = 0; big <= 1; ++big) {
    const int nChains = 4;
    const int lens[4] = {33, 64, 48, 97};
    const int rowsPerChainBase = big ? 2200 : 120;
    std::vector<std::string> texts(nChains);
    for (int c = 0; c < nChains; ++c) {
      const int rowsPerChain = rowsPerChainBase + c * 17;  // unequal depths so rowAlignBySpecies fires in all modes!
      std::string q = randQuery(rng, lens[c]);
      texts[(size_t)c] = ">query_" + std::to_string(c) + "\n" + q + "\n";
      if (big && c < 2) {
        // Push 605 hits for "HUMAN" on chains 0 & 1 to hit the 600-hit cap boundary!
        for (int h = 0; h < 605; ++h) {
          texts[(size_t)c] += ">sp|Q" + std::to_string(h) + "|P" + std::to_string(h) + "_HUMAN/1-10 desc\n";
          texts[(size_t)c] += randA3mRow(rng, q, 10, 20, 8, true, true) + "\n";
        }
      }
      for (int r = 1; r < rowsPerChain; ++r) {
        std::string sp;
        if (c == nChains - 1 && r % 7 == 0) {
          sp = "LASTONLY" + std::to_string(r % 19);  // last-chain-only species (>8B!)
        } else if (r % 5 == 0) {
          sp = "";  // no species header
        } else {
          // Vary chain overlap counts (cc = 4, 3, 2, 1)
          size_t idx = (size_t)(rng() % speciesPool.size());
          if (idx == 1 && c == 3) idx = 2;
          if (idx == 9 && c >= 2) idx = 10;
          sp = speciesPool[idx];
        }
        if (sp.empty()) {
          texts[(size_t)c] += ">no_species_hdr_" + std::to_string(r) + "\n";
        } else {
          texts[(size_t)c] += ">tr|A" + std::to_string(r) + "|ENT_" + sp + " OS=Org\n";
        }
        if (r == rowsPerChain / 2) {
          texts[(size_t)c] += std::string(260, 'g') + q + "\n";  // overflow deletion
        } else {
          texts[(size_t)c] += randA3mRow(rng, q, 12, 20, 10, true, true) + "\n";
        }
      }
    }

    // Test both all-pairable and partially-pairable masks
    for (int maskIdx = 0; maskIdx < 2; ++maskIdx) {
      std::vector<bool> pairable = (maskIdx == 0)
          ? std::vector<bool>{true, true, true, true}
          : std::vector<bool>{true, false, true, true};
      std::string refOut, gotOut;
      std::vector<std::vector<int>> refPicked, gotPicked, flatPicked;
      bool refOk = ref_msa::pairA3msBySpecies(texts, false, pairable, refOut, &refPicked);
      bool gotOk = lf::pairA3msBySpecies(texts, false, pairable, gotOut, &gotPicked);
      REQ(gotOk == refOk);
      REQ(gotOut == refOut);
      REQ(gotPicked == refPicked);

      lf::detail::FlatA3m gotFlat;
      bool flatOk = lf::pairA3msBySpeciesFlat(texts, false, pairable, gotFlat, &flatPicked);
      REQ(flatOk == refOk);
      REQ(flatPicked == refPicked);
      if (refOk) {
        lf::A3m parsedOut = ref_msa::parseA3m(refOut, false);
        checkFlatVsA3m(gotFlat, parsedOut);
      }

      // Test rowAlignBySpecies across all 4 (prependUnpaired, training) combinations
      if (refOk && maskIdx == 0) {
        std::vector<std::string> baseUnpaired(nChains);
        for (int c = 0; c < nChains; ++c) {
          lf::A3m p = ref_msa::parseA3m(texts[(size_t)c], false);
          baseUnpaired[(size_t)c] = ">uq\n" + p.sequences[0] + "\n";
          for (int u = 0; u < (big ? 300 : 15); ++u) {
            baseUnpaired[(size_t)c] += ">uh_" + std::to_string(u) + "\n" +
                                       randA3mRow(rng, p.sequences[0], 15, 25, 10) + "\n";
          }
        }
        for (int prep = 0; prep <= 1; ++prep) {
          for (int train = 0; train <= 1; ++train) {
            auto refP = texts, refU = baseUnpaired;
            auto gotP = texts, gotU = baseUnpaired;
            bool rOk = ref_msa::rowAlignBySpecies(refPicked, prep != 0, train != 0, refP, refU);
            bool gOk = lf::rowAlignBySpecies(gotPicked, prep != 0, train != 0, gotP, gotU);
            REQ(gOk == rOk);
            REQ(gotP == refP);
            REQ(gotU == refU);
          }
        }
      }
    }
  }

  // 2b. capMainMsaFlat, pairedIntoUnpairedFlat (dedupe=0,1,2), encodeFlatInPlace (<128KB & >=128KB), af3MsaFromA3mFlat
  for (int big = 0; big <= 1; ++big) {
    const int L0 = 65, L1 = 33, L2 = 32;  // 130 total cols (protein + RNA + DNA!)
    const int L = L0 + L1 + L2;
    const int nUnp = big ? 2600 : 80;
    const int nPair = big ? 600 : 30;
    std::string q0 = randQuery(rng, L0, false);
    std::string q1 = randQuery(rng, L1, true);
    std::string q2 = randQuery(rng, L2, true);
    std::string qAll = q0 + q1 + q2;

    std::vector<int> chainOfCol((size_t)L);
    std::vector<std::string> colKinds((size_t)L);
    for (int i = 0; i < L0; ++i) { chainOfCol[(size_t)i] = 0; colKinds[(size_t)i] = "protein"; }
    for (int i = 0; i < L1; ++i) { chainOfCol[(size_t)(L0 + i)] = 1; colKinds[(size_t)(L0 + i)] = "rna"; }
    for (int i = 0; i < L2; ++i) { chainOfCol[(size_t)(L0 + L1 + i)] = 2; colKinds[(size_t)(L0 + L1 + i)] = "dna"; }

    auto makeBlock = [&](int N, bool pairedLike) {
      std::string s = ">query\n" + qAll + "\n";
      std::vector<std::string> prevRows;
      for (int r = 1; r < N; ++r) {
        std::string row;
        if (r % 9 == 0 && !prevRows.empty()) {
          // Exact duplicate row (and sometimes with different gaps/insertions to test dedupe=1 vs 2)
          row = prevRows[(size_t)(rng() % prevRows.size())];
          if (r % 18 == 0) row = "ab" + row;
        } else if (r % 11 == 0) {
          // Gap-only on chain 1
          row = randA3mRow(rng, q0, 10, 20, 8) + std::string((size_t)L1, '-') + randA3mRow(rng, q2, 10, 20, 8);
        } else if (pairedLike && r % 13 == 0) {
          // Single-chain hit only (should be filtered in AF3 resolved pairedOrder)
          row = randA3mRow(rng, q0, 10, 20, 5) + std::string((size_t)(L1 + L2), '-');
        } else {
          row = randA3mRow(rng, q0, 15, 25, 10, false, true) +
                randA3mRow(rng, q1, 15, 25, 8, false, true) +
                randA3mRow(rng, q2, 15, 25, 8, false, true);
        }
        if (r == N / 2) row = std::string(260, 'x') + row;
        s += ">r_" + std::to_string(r) + "\n" + row + "\n";
        if (prevRows.size() < 40) prevRows.push_back(row);
      }
      return s;
    };

    std::string unpA3m = makeBlock(nUnp, false);
    std::string pairA3m = makeBlock(nPair, true);

    lf::A3m uRef = lf::parseA3m(unpA3m, true);
    lf::A3m pRef = lf::parseA3m(pairA3m, true);
    lf::detail::FlatA3m uFlat, pFlat;
    REQ(lf::detail::tryParseA3mFlat(unpA3m, true, uFlat, 8));
    REQ(lf::detail::tryParseA3mFlat(pairA3m, true, pFlat, 8));

    // capMainMsaFlat vs capMainMsa (both keepRepeats=false & true)
    for (int kr = 0; kr <= 1; ++kr) {
      lf::A3m cRef = lf::capMainMsa(uRef, big ? 1500 : 40, &chainOfCol, &colKinds, kr != 0);
      lf::detail::FlatA3m cFlat = lf::detail::capMainMsaFlat(uFlat, big ? 1500 : 40, &chainOfCol, &colKinds, kr != 0);
      checkFlatVsA3m(cFlat, cRef);
    }

    // pairedIntoUnpairedFlat vs pairedIntoUnpaired across dedupe = 0, 1, 2 (multi-chain AND single-chain!)
    for (int dedupe = 0; dedupe <= 2; ++dedupe) {
      lf::A3m mRef = lf::pairedIntoUnpaired(&uRef, &pRef, &chainOfCol, &colKinds, dedupe);
      lf::detail::FlatA3m mFlat = lf::detail::pairedIntoUnpairedFlat(&uFlat, &pFlat, &chainOfCol, &colKinds, dedupe);
      checkFlatVsA3m(mFlat, mRef);

      lf::A3m mRef1 = lf::pairedIntoUnpaired(&uRef, &pRef, nullptr, nullptr, dedupe);
      lf::detail::FlatA3m mFlat1 = lf::detail::pairedIntoUnpairedFlat(&uFlat, &pFlat, nullptr, nullptr, dedupe);
      checkFlatVsA3m(mFlat1, mRef1);
    }

    // af3MsaFromA3mFlat vs af3MsaFromA3m across single-A3M AND blocks (paired+unpaired) modes
    {
      lf::Alignment singleAln;
      singleAln.present = true;
      singleAln.blocks = false;
      singleAln.single = unpA3m;
      lf::MsaRows mmS = lf::af3MsaFromA3m(singleAln, &colKinds, big ? 1200 : 40, &chainOfCol);
      lf::FlatMsaRows fmS = lf::af3MsaFromA3mFlat(singleAln, &colKinds, big ? 1200 : 40, &chainOfCol);
      REQ(fmS.rows > 1);
      checkFlatMsaRowsVsMsaRows(fmS, mmS);
    }

    lf::Alignment aln;
    aln.present = true;
    aln.blocks = true;
    aln.unpaired = unpA3m;
    aln.paired = pairA3m;
    aln.hasUnpaired = true;
    aln.hasPaired = true;

    struct Mode { int pairing; bool px; bool rf3; bool dedupU; bool useKinds; };
    const Mode modes[] = {
        {0, false, false, false, true},
        {1, false, false, false, true},
        {1, false, false, false, false},  // protein-only (null columnKinds -> PROT_LUT AVX2 fast path!)
        {1, true,  false, false, true},   // Protenix
        {1, false, true,  false, true},   // RF3 profile
        {1, false, false, true,  true},   // OpenBind dedupeUnpaired
    };
    for (const auto& m : modes) {
      lf::Alignment aUse = aln;
      const std::vector<std::string>* ck = m.useKinds ? &colKinds : nullptr;
      if (!m.useKinds) {
        // Build protein-only A3M for null columnKinds test
        std::string pq = randQuery(rng, L, false);
        std::string pu = ">q\n" + pq + "\n", pp = ">q\n" + pq + "\n";
        for (int r = 1; r < (big ? 1400 : 50); ++r)
          pu += ">u" + std::to_string(r) + "\n" + randA3mRow(rng, pq, 15, 20, 8, true, true) + "\n";
        for (int r = 1; r < (big ? 400 : 25); ++r)
          pp += ">p" + std::to_string(r) + "\n" + randA3mRow(rng, pq, 15, 20, 8, true, true) + "\n";
        aUse.unpaired = std::move(pu);
        aUse.paired = std::move(pp);
      }
      lf::MsaRows mm = lf::af3MsaFromA3m(aUse, ck, big ? 1200 : 40, &chainOfCol, m.px, m.rf3, false, m.pairing, nullptr, false, m.dedupU);
      lf::FlatMsaRows fm = lf::af3MsaFromA3mFlat(aUse, ck, big ? 1200 : 40, &chainOfCol, m.px, m.rf3, false, m.pairing, nullptr, false, m.dedupU);
      REQ(fm.rows > 1);
      checkFlatMsaRowsVsMsaRows(fm, mm);
    }
  }
}

// ============================================================================
// Test 3: species_pairing.h (PackedLabelTable, LabelTable, Zero-Alias Bypass,
//         Alias Collision, Chunk Parallelism, 600/1024/2048 Boundaries)
// ============================================================================

static void testSpeciesPairing() {
  std::mt19937 rng(4003);

  // 3a. labelOfView boundary checks (header len 27 vs 28, duplicate TaxID=, UPI reject, trailing spaces/tabs)
  {
    auto makeEdgeChain = [&](int seedOff, const std::string& q) {
      std::string a = ">query\n" + q + "\n";
      auto mk = [&](int idx) {
        std::string s = q;
        s[(size_t)(idx % q.size())] = kProt20[(idx + seedOff) % 20];
        s[(size_t)((idx * 3 + 1) % q.size())] = kProt20[(idx * 7 + seedOff) % 20];
        return s;
      };
      // 28 bytes exact minimum valid header vs 27 bytes (rejected!)
      a += ">UniRef100_ TaxID=0 RepID=A_B\n" + mk(1) + "\n";          // len = 28 exact -> valid!
      a += ">UniRef100_ TaxID=0 RepID=_B\n" + mk(2) + "\n";           // len = 27 -> invalid (also under==0)!
      // Duplicate " TaxID=" (must take FIRST!)
      a += ">UniRef100_P12345 n=1 TaxID=9606 TaxID=10090 RepID=A1_HUMAN\n" + mk(3) + "\n";
      // Trailing spaces/tabs trimmed by line parser vs tab inside RepID (rejected!)
      a += ">UniRef100_P22345 n=1 TaxID=10090 RepID=A2_MOUSE\t  \n" + mk(4) + "\n";
      a += ">UniRef100_P22346 n=1 TaxID=10090 RepID=A2\t_MOUSE\n" + mk(5) + "\n";
      // 6-char mnemonic (rejected!) vs 5-char mnemonic (accepted!)
      a += ">UniRef100_P22347 n=1 TaxID=9606 RepID=A3_HUMANS\n" + mk(6) + "\n";
      // > 8-digit TaxIDs sharing identical 8-byte prefix (forces LabelTable fallback!)
      a += ">UniRef100_P30001 n=1 TaxID=123456789012 RepID=P1_SP1\n" + mk(7) + "\n";
      a += ">UniRef100_P30002 n=1 TaxID=123456789013 RepID=P2_SP2\n" + mk(8) + "\n";
      // Non-UniRef header & UPI header without RepID
      a += ">BFD_12345 n=1 TaxID=9606 RepID=B1_HUMAN\n" + mk(9) + "\n";
      a += ">UniRef100_UPI0001234 n=1 TaxID=9606\n" + mk(10) + "\n";
      return a;
    };
    std::string qA = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN";  // L=32
    std::string qB = "VWYACDEFGHIKLMNPQRSTACDEFGHIKLMN";  // distinct heteromer chain B!
    std::vector<std::string> a3ms = {makeEdgeChain(1, qA), makeEdgeChain(2, qB)};
    for (const std::string& key : {std::string("species"), std::string("taxid")}) {
      auto ref = ref_sp::pairBySpecies(a3ms, key);
      auto got = lf::pairing::pairBySpecies(a3ms, key);
      REQ(got.pairs == ref.pairs);
      REQ(got.paired == ref.paired);
      REQ(got.unpaired == ref.unpaired);
    }
  }

  // 3b. Zero-Alias Step-5 Bijection Bypass (chainHasAlias == 0) vs Alias Collision (chainHasAlias == 1: B vs D!)
  // Also tests all-gap paired row -> Step 5 all-gap unpaired drop!
  {
    std::string q0 = randQuery(rng, 40);
    std::string q1 = randQuery(rng, 40);
    std::string q2 = randQuery(rng, 40);
    std::string sWithB = q0; sWithB[5] = 'B';  // HHblits code 2 ('D')
    std::string sWithD = q0; sWithD[5] = 'D';  // HHblits code 2 ('D')!
    std::string sWithU = q0; sWithU[7] = 'U';  // HHblits code 1 ('C')
    std::string sWithC = q0; sWithC[7] = 'C';  // HHblits code 1 ('C')!
    std::string sGap(40, '-');

    std::string c0 = ">q0\n" + q0 + "\n"
                     ">UniRef100_A1 n=1 TaxID=9606 RepID=A1_HUMAN\n" + sWithB + "\n"
                     ">UniRef100_A2 n=1 TaxID=10090 RepID=A2_MOUSE\n" + sWithU + "\n"
                     ">unpaired_alias_D\n" + sWithD + "\n"   // MUST be dropped in Step 5 because sWithB paired!
                     ">unpaired_alias_C\n" + sWithC + "\n"   // MUST be dropped in Step 5 because sWithU paired!
                     ">unpaired_allgap\n" + sGap + "\n";     // MUST be dropped in Step 5 when chain 0 has a >gap paired row!
    std::string c1 = ">q1\n" + q1 + "\n"
                     ">UniRef100_B1 n=1 TaxID=9606 RepID=B1_HUMAN\n" + randA3mRow(rng, q1, 5, 10, 5) + "\n"
                     ">UniRef100_B2 n=1 TaxID=10090 RepID=B2_MOUSE\n" + randA3mRow(rng, q1, 5, 10, 5) + "\n"
                     ">UniRef100_B3 n=1 TaxID=559292 RepID=B3_YEAST\n" + randA3mRow(rng, q1, 5, 10, 5) + "\n";
    std::string c2 = ">q2\n" + q2 + "\n"
                     ">UniRef100_C3 n=1 TaxID=559292 RepID=C3_YEAST\n" + randA3mRow(rng, q2, 5, 10, 5) + "\n";
    std::vector<std::string> a3ms = {c0, c1, c2};
    for (const std::string& key : {std::string("species"), std::string("taxid")}) {
      auto ref = ref_sp::pairBySpecies(a3ms, key);
      auto got = lf::pairing::pairBySpecies(a3ms, key);
      REQ(got.pairs == ref.pairs);
      REQ(got.paired == ref.paired);
      REQ(got.unpaired == ref.unpaired);
    }
  }

  // 3c. Zero-width query paired with non-zero query (heteromer!)
  {
    std::vector<std::string> zw = {">q0\naaa\n>UniRef100_A1 n=1 TaxID=9606 RepID=A1_HUMAN\nbbb\n",
                                   ">q1\nACDE\n>UniRef100_B1 n=1 TaxID=9606 RepID=B1_HUMAN\nACDF\n"};
    auto ref = ref_sp::pairBySpecies(zw, "species");
    auto got = lf::pairing::pairBySpecies(zw, "species");
    REQ(got.pairs == ref.pairs);
    REQ(got.paired == ref.paired);
    REQ(got.unpaired == ref.unpaired);
  }

  // 3d. Large parallel chunk-path (>= 131072 B):
  //   - Tests PackedLabelTable (all <= 8B) AND LabelTable (> 8B long taxid)
  //   - Tests Zero-Alias Bypass (allowAlias=false) AND Alias Path (allowAlias=true)
  //   - Tests 600 exact (kept!) vs 601 (excluded!), asymmetric counts (take < len partial_sort!),
  //     >1024 paired rows crop + Step-5 uncropped dedup, 2048 room cap, multi-line wrapped rows, 40B all-lowercase blocks!
  for (int variant = 0; variant < 2; ++variant) {
    const bool useLongTaxid = (variant == 1);
    const bool allowAlias = (variant == 1);
    const int nChains = (variant == 0) ? 2 : 3;
    const int L = 140;
    std::vector<std::string> a3ms((size_t)nChains);
    for (int c = 0; c < nChains; ++c) {
      std::string q = randQuery(rng, L);
      std::string s = ">query_" + std::to_string(c) + "\n" + q + "\n";
      // 600 exact rows of species S0 on chain 0, 520 on other chains -> hits take < len partial_sort & 600 kept!
      const int nS0 = (c == 0) ? 600 : 520;
      for (int i = 0; i < nS0; ++i) {
        std::string tx = useLongTaxid ? "123456789000" : "9606";
        s += ">UniRef100_P" + std::to_string(i) + " n=1 TaxID=" + tx + " RepID=P" + std::to_string(i) + "_S0\n";
        std::string row = randA3mRow(rng, q, 10, 25, 10, allowAlias, true);
        if (i == 100) row = std::string(40, 'a') + row;  // >32B all-lowercase block
        if (i % 41 == 0) {
          s += row.substr(0, row.size() / 2) + "\n" + row.substr(row.size() / 2) + "\n";
        } else {
          s += row + "\n";
        }
      }
      // 601 rows of species SOVER on chain 0 (must be excluded by > 600 rule!)
      const int nOver = (c == 0) ? 601 : 10;
      for (int i = 0; i < nOver; ++i) {
        std::string tx = useLongTaxid ? "123456789999" : "9999";
        s += ">UniRef100_O" + std::to_string(i) + " n=1 TaxID=" + tx + " RepID=O" + std::to_string(i) + "_SOVER\n";
        s += randA3mRow(rng, q, 10, 25, 6, allowAlias, true) + "\n";
      }
      // 650 more rows across S1..S11 (pushing total pairs > 1024 so crop_chains + uncropped Step-5 dedup fire!)
      for (int i = 0; i < 650; ++i) {
        int spId = 1 + (i % 11);
        std::string tx = useLongTaxid ? ("1234567890" + std::to_string(10 + spId)) : std::to_string(10000 + spId);
        s += ">UniRef100_Q" + std::to_string(i) + " n=1 TaxID=" + tx + " RepID=Q" + std::to_string(i) + "_S" + std::to_string(spId) + "\n";
        s += randA3mRow(rng, q, 12, 25, 8, allowAlias, true) + "\n";
      }
      // Extra unpaired non-UniRef rows (so > 2048 room cap is tested too)
      for (int i = 0; i < 1200; ++i) {
        s += ">BFD_" + std::to_string(i) + "\n" + randA3mRow(rng, q, 15, 30, 8, allowAlias, true) + "\n";
      }
      a3ms[(size_t)c] = std::move(s);
    }
    const std::string key = useLongTaxid ? "taxid" : "species";
    auto ref = ref_sp::pairBySpecies(a3ms, key);
    auto got = lf::pairing::pairBySpecies(a3ms, key);
    REQ(got.pairs == ref.pairs);
    REQ(got.pairs == 1023);  // confirms > 1024 crop was actually hit!
    REQ(got.paired == ref.paired);
    REQ(got.unpaired == ref.unpaired);
  }
}

// ============================================================================
// Test 4: chai_msa.h & chai_pool.h (chaiTokeniseExactBytes, chaiRecords,
//         chaiHeadedRecords, chaiSplitMerged, chaiServerTable, applyChaiMsa)
// ============================================================================

static void testChaiMsaAndPool() {
  std::mt19937 rng(4004);

  // 4a. chaiTokeniseExactBytes: exhaustive ALL 256 byte values across all 32 lane offsets + boundaries
  {
    const size_t widths[] = {0, 1, 7, 31, 32, 33, 64, 65};
    for (size_t w : widths) {
      std::vector<uint8_t> rTok(w + 1, 0xCC), rDel(w + 1, 0xCC);
      std::vector<uint8_t> gTok(w + 1, 0xCC), gDel(w + 1, 0xCC);
      // Row containing every byte 0..255 (shifted by lane offset)
      for (int off = 0; off < 32; off += 7) {
        std::string row;
        for (int k = 0; k < 256; ++k) row.push_back((char)((k + off) & 0xFF));
        (void)ref_chai::tokeniseExact(row, w, rTok.data(), rDel.data());
        lf::chai_detail::chaiTokeniseExactBytes(row, w, gTok.data(), gDel.data());
        REQ(std::memcmp(gTok.data(), rTok.data(), w) == 0);
        REQ(std::memcmp(gDel.data(), rDel.data(), w) == 0);
        REQ(gTok[w] == 0xCC && gDel[w] == 0xCC);  // canary untouched (zero OOB write!)
      }
      // Deletion clamp boundaries 254, 255, 256, 300 + short row + 40B all-lowercase block
      std::string insRow;
      insRow.append(254, 'a'); insRow.push_back('A');
      insRow.append(255, 'b'); insRow.push_back('C');
      insRow.append(256, 'c'); insRow.push_back('X');
      insRow.append(300, 'd'); insRow.push_back('-');
      insRow.append(40, 'e');  insRow.push_back('B');
      (void)ref_chai::tokeniseExact(insRow, w, rTok.data(), rDel.data());
      lf::chai_detail::chaiTokeniseExactBytes(insRow, w, gTok.data(), gDel.data());
      REQ(std::memcmp(gTok.data(), rTok.data(), w) == 0);
      REQ(std::memcmp(gDel.data(), rDel.data(), w) == 0);
      REQ(gTok[w] == 0xCC && gDel[w] == 0xCC);
    }
  }

  // 4b. chaiRecords & chaiHeadedRecords (small & > 128 KB parallel gate, leading junk, empty records, ws, CRLF)
  for (int big = 0; big <= 1; ++big) {
    std::string txt = "leading_before_header\r\n>empty_rec\r\n>h1 desc\r\nAC DE\tFG\r\nHIJK\r\n";
    const int N = big ? 1200 : 15;
    std::string q = randQuery(rng, 180);
    for (int i = 0; i < N; ++i) {
      txt += ">rec_" + std::to_string(i) + "\n";
      if (i % 13 == 0) txt += q.substr(0, 60) + "  \t " + q.substr(60) + "\r\n";
      else txt += randA3mRow(rng, q, 10, 20, 8) + "\n";
    }
    REQ(lf::chaiRecords(txt) == ref_chai::records(txt));
    auto gH = lf::chaiHeadedRecords(txt);
    auto rH = ref_chai::headedRecords(txt);
    REQ(gH.size() == rH.size());
    for (size_t i = 0; i < gH.size(); ++i) {
      REQ(gH[i].header == rH[i].header);
      REQ(gH[i].row == rH[i].row);
    }
  }

  // 4c. chaiSplitMerged (insertions, dots, junk fallback, short-row fallback, lengths[k]==0 fallback, keepGapRows, <256KB & >=256KB)
  {
    // Edge case with lengths[k] == 0 (!allPosLens fallback) + junk bytes + short row
    std::vector<int> lens0 = {0, 33, 32};
    std::vector<int> cids0 = {101, 102, 103};
    std::string qA = randQuery(rng, 33), qB = randQuery(rng, 32);
    std::string merged0 = ">101:q0 102:q1 103:q2\n" + qA + qB + "\n"
                          ">101:h0 102:h1 103:h2\nab." + qA + "cd" + qB + "ef\n"
                          ">101:j0 102:j1 103:j2\n" + qA.substr(0, 10) + "*?" + qA.substr(12) + qB + "\n"
                          ">101:s0 102:s1 103:s2\n" + qA.substr(0, 15) + "\n";
    REQ(lf::chaiSplitMerged(merged0, lens0, cids0, false) == ref_chai::splitMerged(merged0, lens0, cids0, false));
    REQ(lf::chaiSplitMerged(merged0, lens0, cids0, true) == ref_chai::splitMerged(merged0, lens0, cids0, true));

    // Normal positive lengths, both small (< 256 KB) and large (>= 256 KB parallel chunk gate!)
    for (int big = 0; big <= 1; ++big) {
      std::vector<int> lens = {31, 64, 33};
      std::vector<int> cids = {101, 102, 103};
      std::string q0 = randQuery(rng, 31), q1 = randQuery(rng, 64), q2 = randQuery(rng, 33);
      std::string txt = ">101:q0 102:q1 103:q2\n" + q0 + q1 + q2 + "\n";
      const int N = big ? 2400 : 40;
      for (int r = 1; r < N; ++r) {
        txt += ">101:UniRef100_A" + std::to_string(r) + " 102:UniRef100_B" + std::to_string(r) +
               " 103:BFD_" + std::to_string(r) + "\n";
        if (r == 5) {
          // Non-A3M junk byte '*' triggers fallback inside positive-length path!
          txt += q0.substr(0, 5) + "*" + q0.substr(6) + q1 + q2 + "\n";
        } else if (r == 6) {
          // Short row triggers fallback!
          txt += q0 + q1.substr(0, 10) + "\n";
        } else if (r % 7 == 0) {
          txt += std::string(31, '-') + randA3mRow(rng, q1, 10, 20, 12, false, true) + std::string(33, '-') + "\n";
        } else {
          txt += randA3mRow(rng, q0, 10, 20, 12, false, true) +
                 randA3mRow(rng, q1, 10, 20, 12, false, true) +
                 randA3mRow(rng, q2, 10, 20, 12, false, true) + "\n";
        }
      }
      REQ(lf::chaiSplitMerged(txt, lens, cids, false) == ref_chai::splitMerged(txt, lens, cids, false));
      REQ(lf::chaiSplitMerged(txt, lens, cids, true) == ref_chai::splitMerged(txt, lens, cids, true));
    }
  }

  // 4d. chaiServerTable (< 131072 B vs >= 131072 B, paired-only, unpaired-only, both, wrapped lines, empty paired)
  for (int big = 0; big <= 1; ++big) {
    const int L = 120;
    std::string q = randQuery(rng, L);
    std::string pA3m = ">query\n" + q + "\n";
    std::string uA3m = ">query\n" + q + "\n";
    const int nP = big ? 700 : 12;
    const int nU = big ? 900 : 18;
    std::vector<std::string> pSeqs;
    for (int i = 1; i < nP; ++i) {
      pA3m += (i % 2 == 0 ? ">UniRef100_P" : ">BFD_P") + std::to_string(i) + "\n";
      if (i % 11 == 0) {
        pA3m += std::string((size_t)L, '-') + "\n";
      } else {
        std::string row = randA3mRow(rng, q, 10, 20, 8);
        if (i % 17 == 0) pA3m += row.substr(0, 50) + "\n" + row.substr(50) + "\n";  // wrapped -> ownedSeqs
        else pA3m += row + "\n";
        pSeqs.push_back(row);
      }
    }
    for (int i = 1; i < nU; ++i) {
      uA3m += (i % 3 == 0 ? ">UniRef100_U" : ">MGNIFY_U") + std::to_string(i) + "\n";
      if (i % 9 == 0) {
        uA3m += std::string((size_t)L, '-') + "\n";
      } else if (i % 5 == 0 && !pSeqs.empty()) {
        uA3m += pSeqs[(size_t)(i % pSeqs.size())] + "\n";  // duplicate of paired row!
      } else {
        std::string row = randA3mRow(rng, q, 10, 25, 8);
        if (i % 19 == 0) uA3m += row.substr(0, 40) + "\n" + row.substr(40) + "\n";  // wrapped -> ownedU
        else uA3m += row + "\n";
      }
    }
    auto checkTbl = [](const std::vector<lf::ChaiTableRow>& g, const std::vector<lf::ChaiTableRow>& r) {
      REQ(g.size() == r.size());
      for (size_t i = 0; i < g.size(); ++i) {
        REQ(g[i].seq == r[i].seq);
        REQ(g[i].source == r[i].source);
        REQ(g[i].key == r[i].key);
      }
    };
    checkTbl(lf::chaiServerTable(pA3m, uA3m), ref_chai::serverTable(pA3m, uA3m));
    checkTbl(lf::chaiServerTable(pA3m, ""), ref_chai::serverTable(pA3m, ""));
    checkTbl(lf::chaiServerTable("", uA3m), ref_chai::serverTable("", uA3m));
  }

  // 4e. applyChaiMsa: small (< 262144) & large (>= 262144 parallel + AVX2 del tile!),
  //     identityCols=true & false (discontinuous residueIndex + short row clamp),
  //     ligand chain, non-protein chain, query-only false return, uint8 mod-256 wrap (>256 kept rows),
  //     and pre-populated dirty Batch vectors!
  auto buildBatchAndRun = [&](bool big, bool identityCols, bool queryOnly) {
    const int L0 = big ? 130 : 35;
    const int L1 = big ? 96 : 33;
    const int L2 = 12;  // non-protein single-seq chain
    const int nLig = 3;
    std::string q0 = randQuery(rng, L0);
    std::string q1 = randQuery(rng, L1);
    std::string q2 = randQuery(rng, L2, true);
    std::vector<lf::ChaiChain> chains = {
        {q0, "protein"},
        {q1, "protein"},
        {q2, "rna"},
    };
    lf::Batch bBase;
    auto pushTok = [&](int asym, int resIdx, uint8_t lig) {
      bBase.asymId.push_back(asym);
      bBase.residueIndex.push_back(resIdx);
      bBase.seqMask.push_back(1);
      bBase.isLigand.push_back(lig);
    };
    if (identityCols) {
      for (int i = 0; i < L0; ++i) pushTok(1, i + 1, 0);
      for (int i = 0; i < L1; ++i) pushTok(2, i + 1, 0);
    } else {
      // Discontinuous residueIndex (skips residue 2, repeats residue 5, reaches end of chain!)
      for (int i = 0; i < L0; ++i) {
        int ri = (i == 1) ? 3 : ((i == 5) ? 5 : (i + 1));
        pushTok(1, ri, 0);
      }
      for (int i = 0; i < L1; ++i) pushTok(2, std::min(L1, i + 2), 0);
    }
    for (int i = 0; i < L2; ++i) pushTok(3, i + 1, 0);
    for (int i = 0; i < nLig; ++i) pushTok(4, i + 1, 1);
    bBase.tokens = (int)bBase.asymId.size();
    bBase.profile.assign((size_t)bBase.tokens * lf::RESTYPES, 0.f);
    bBase.deletionMean.assign((size_t)bBase.tokens, 0.f);

    // Build tables
    std::vector<std::vector<lf::ChaiTableRow>> tables(2);
    if (queryOnly) {
      tables[0].push_back({q0, "query", "0"});
      tables[1].push_back({q1, "query", "0"});
    } else {
      const int nP = big ? 400 : 15;
      const int nU = big ? 1300 : 300;  // >= 260 rows even in small case -> exercises uint8 mod-256 wrap!
      tables[0].push_back({q0, "query", "0"});
      tables[1].push_back({q1, "query", "0"});
      for (int i = 1; i < nP; ++i) {
        std::string key = std::to_string(i);
        tables[0].push_back({randA3mRow(rng, q0, 12, 20, 10), (i % 2 ? "uniref90" : "bfd_uniclust"), key});
        tables[1].push_back({randA3mRow(rng, q1, 12, 20, 10), (i % 2 ? "uniref90" : "bfd_uniclust"), key});
      }
      for (int i = 0; i < nU; ++i) {
        std::string s0 = (!identityCols && i == 3) ? q0.substr(0, 10) : randA3mRow(rng, q0, 12, 22, 10);
        std::string s1 = (!identityCols && i == 4) ? q1.substr(0, 8) : randA3mRow(rng, q1, 12, 22, 10);
        tables[0].push_back({std::move(s0), (i % 3 == 0 ? "mgnify" : "bfd_uniclust"), ""});
        tables[1].push_back({std::move(s1), (i % 4 == 0 ? "uniprot" : "uniref90"), ""});
      }
    }

    // Dirty pre-populated Batch vectors to prove clear()+resize() leaves zero stale data!
    lf::Batch bGot = bBase;
    bGot.msa.assign((size_t)bGot.tokens * 10, 99);
    bGot.deletionMatrix.assign((size_t)bGot.tokens * 10, 77);
    bGot.msaPaired.assign((size_t)bGot.tokens * 10, 99);
    bGot.msaSource.assign((size_t)bGot.tokens * 10, 99);
    bGot.msaMask.assign((size_t)bGot.tokens * 10, 99);

    lf::Batch bRef = bBase;
    bool rOk = ref_chai::applyChaiMsa(bRef, chains, tables, false);
    bool gOk = lf::applyChaiMsa(bGot, chains, tables, false);
    REQ(gOk == rOk);
    if (rOk) checkBatchChaiEq(bGot, bRef);
  };

  buildBatchAndRun(false, true, true);   // query-only -> false
  buildBatchAndRun(false, true, false);  // small + identityCols + mod-256 wrap
  buildBatchAndRun(false, false, false); // small + !identityCols + short-row clamp
  buildBatchAndRun(true, true, false);   // large (>=262144 parallel + AVX2 del tile!) + identityCols
  buildBatchAndRun(true, false, false);  // large (>=262144 parallel + AVX2 del tile!) + !identityCols

  // 4f. chaiJoinIntoBatch !allCoveredOnce regression: chain 1 (pVal == 0) overlapping token 1 from chain 0 (pVal == 1)
  //     must overwrite b.msaPaired[t] back to 0 (last-writer-wins parity with chaiJoin).
  {
    lf::Batch b;
    b.tokens = 2;
    std::vector<lf::chai_detail::ChaiCompactContext> ctxs(2);
    ctxs[0].depth = 1; ctxs[0].width = 2;
    ctxs[0].tokens.reset(new uint8_t[2]{0, 1});
    ctxs[0].deletions.reset(new uint8_t[2]{0, 0});
    ctxs[0].rowKey = {7};
    ctxs[0].rowSource = {0};

    ctxs[1].depth = 1; ctxs[1].width = 1;
    ctxs[1].tokens.reset(new uint8_t[1]{2});
    ctxs[1].deletions.reset(new uint8_t[1]{0});
    ctxs[1].rowKey = {-1};  // unpaired -> pVal == 0 on overlapping token 1!
    ctxs[1].rowSource = {1};

    std::vector<std::vector<int>> tokOf = {{0, 1}, {1}};  // token 1 covered twice -> !allCoveredOnce
    lf::chai_detail::chaiJoinIntoBatch(b, ctxs, tokOf, 2);
    REQ(b.sequences == 1);
    REQ(b.msaPaired.size() == 2);
    REQ(b.msaPaired[0] == 1);
    REQ(b.msaPaired[1] == 0);  // chain 1 must overwrite chain 0's paired=1 with 0!
    REQ(b.msaSource[1] == 1);
  }
}

// ============================================================================
// Test 5: Exact Error-Text Parity Suite (both < and >= parallel thresholds!)
// ============================================================================

template <typename Fn>
static std::string catchErr(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "<NO_THROW>";
}

static void testErrorTextParity() {
  std::mt19937 rng(4005);
  const std::string q64 = randQuery(rng, 64);

  // Helper to build a valid prefix > 550 KB so the error lands deep in a later parallel chunk!
  std::string bigPrefix = ">query\n" + q64 + "\n";
  bigPrefix.reserve(620000);
  for (int i = 0; i < 8200; ++i) {
    bigPrefix += ">UniRef100_P" + std::to_string(i) + "_HUMAN TaxID=9606\n";
    bigPrefix += q64 + "\n";
  }
  REQ(bigPrefix.size() > (size_t)550 * 1024);

  // 5a. msa.h parseA3m + a3mQueryMatches error-text parity (small AND > 550 KB!)
  const std::vector<std::string> badSmall = {
      "",
      "# only comments\n  \t \r\n",
      "ACDEFG\n>q\nACDEFG\n",
      ">   \n" + q64 + "\n",
      ">q\nAC DE\n",
      ">q\n" + q64 + "\n>empty_seq\n",
      ">q\n" + q64 + "\n>bad_char\n" + q64.substr(0, 10) + "1" + q64.substr(11) + "\n",
      ">q\n" + q64 + "\n>bad_hi\n" + q64.substr(0, 10) + std::string(1, (char)0xFF) + q64.substr(11) + "\n",
      ">q\n" + q64.substr(0, 10) + "-" + q64.substr(11) + "\n",
      ">q\naaa\n",
      ">q\n" + q64 + "\n>short_row\n" + q64.substr(0, 60) + "\n",
      ">q\n" + q64 + "\n>ws_row\n" + q64.substr(0, 10) + " " + q64.substr(10) + "\n",
  };
  for (const auto& txt : badSmall) {
    for (int any = 0; any <= 1; ++any) {
      std::string rErr = catchErr([&] { (void)ref_msa::parseA3m(txt, any != 0); });
      std::string gErr = catchErr([&] { (void)lf::parseA3m(txt, any != 0); });
      REQ(rErr != "<NO_THROW>");
      REQ(gErr == rErr);

      std::string qErr = catchErr([&] { (void)lf::a3mQueryMatches(txt, q64, any != 0); });
      REQ(qErr == rErr);
    }
  }

  // Same errors injected AFTER bigPrefix (> 550 KB, hitting parallel chunk fallback!)
  const std::vector<std::string> badBigTails = {
      ">   \n" + q64 + "\n",
      ">empty_tail\n",
      ">bad_char_tail\n" + q64.substr(0, 35) + "!" + q64.substr(36) + "\n",
      ">bad_hi_tail\n" + q64.substr(0, 35) + std::string(1, (char)0xFE) + q64.substr(36) + "\n",
      ">short_tail\n" + q64.substr(0, 63) + "\n",
      ">long_tail\n" + q64 + "A\n",
      ">ws_tail\n" + q64.substr(0, 35) + "\t" + q64.substr(35) + "\n",
  };
  for (const auto& tail : badBigTails) {
    std::string txt = bigPrefix + tail;
    for (int any = 0; any <= 1; ++any) {
      std::string rErr = catchErr([&] { (void)ref_msa::parseA3m(txt, any != 0); });
      std::string gErr = catchErr([&] { (void)lf::parseA3m(txt, any != 0); });
      REQ(rErr != "<NO_THROW>");
      REQ(gErr == rErr);

      std::string qErr = catchErr([&] { (void)lf::a3mQueryMatches(txt, q64, any != 0); });
      REQ(qErr == rErr);
    }
  }

  // 5b. af3MsaFromA3m vs af3MsaFromA3mFlat error-text parity on malformed inputs
  {
    lf::Alignment badAln;
    badAln.present = true;
    badAln.blocks = true;
    badAln.unpaired = bigPrefix + ">bad_tail\n" + q64.substr(0, 10) + "*\n";
    badAln.hasUnpaired = true;
    std::string e1 = catchErr([&] { (void)lf::af3MsaFromA3m(badAln, nullptr); });
    std::string e2 = catchErr([&] { (void)lf::af3MsaFromA3mFlat(badAln, nullptr); });
    REQ(e1 != "<NO_THROW>");
    REQ(e2 == e1);

    lf::Alignment badLen;
    badLen.present = true;
    badLen.blocks = true;
    badLen.unpaired = ">q\n" + q64 + "\n";
    badLen.hasUnpaired = true;
    std::string wrongQ = q64.substr(0, 30);
    std::string e3 = catchErr([&] { (void)lf::af3MsaFromA3m(badLen, nullptr, 0, nullptr, false, false, false, -1, &wrongQ); });
    std::string e4 = catchErr([&] { (void)lf::af3MsaFromA3mFlat(badLen, nullptr, 0, nullptr, false, false, false, -1, &wrongQ); });
    REQ(e3 != "<NO_THROW>");
    REQ(e4 == e3);
  }

  // 5c. capMainMsaFlat & pairedIntoUnpairedFlat error-text parity
  {
    lf::A3m u = lf::parseA3m(">q\n" + q64 + "\n");
    lf::detail::FlatA3m uf;
    REQ(lf::detail::tryParseA3mFlat(">q\n" + q64 + "\n", false, uf, 1));
    std::vector<int> shortChains(10, 0);
    std::string e1 = catchErr([&] { (void)lf::capMainMsa(u, 5, &shortChains); });
    std::string e2 = catchErr([&] { (void)lf::detail::capMainMsaFlat(uf, 5, &shortChains); });
    REQ(e1 != "<NO_THROW>");
    REQ(e2 == e1);

    lf::detail::FlatA3m pf;
    REQ(lf::detail::tryParseA3mFlat(">q\n" + q64.substr(0, 32) + "\n", false, pf, 1));
    std::string e4 = catchErr([&] { (void)lf::detail::pairedIntoUnpairedFlat(&uf, &pf, nullptr, nullptr, 1); });
    REQ(e4 == "paired and unpaired alignments have different lengths (32 vs 64)");
  }

  // 5d. species_pairing::pairBySpecies exact error-text parity (invalid mode, <2 chains, homomer, small & > 131072 B malformed A3M!)
  {
    std::string q64b = randQuery(rng, 64);
    std::vector<std::string> ok2 = {">q\n" + q64 + "\n", ">q\n" + q64b + "\n"};
    for (const std::string& badKey : {std::string(""), std::string("both"), std::string("SPECIES")}) {
      std::string rErr = catchErr([&] { (void)ref_sp::pairBySpecies(ok2, badKey); });
      std::string gErr = catchErr([&] { (void)lf::pairing::pairBySpecies(ok2, badKey); });
      REQ(rErr != "<NO_THROW>");
      REQ(gErr == rErr);
    }
    // < 2 chains & homomer errors
    const std::vector<std::vector<std::string>> badSpStruct = {
        {">q\n" + q64 + "\n"},
        {">q\n" + q64 + "\n", ">q\n" + q64 + "\n"},
    };
    for (const auto& inp : badSpStruct) {
      std::string rErr = catchErr([&] { (void)ref_sp::pairBySpecies(inp, "species"); });
      std::string gErr = catchErr([&] { (void)lf::pairing::pairBySpecies(inp, "species"); });
      REQ(rErr != "<NO_THROW>");
      REQ(gErr == rErr);
    }

    // Small malformed chains
    const std::vector<std::vector<std::string>> badSpSmall = {
        {"", ">q\n" + q64b + "\n"},
        {"ACDEFG\n>q\nACDEFG\n", ">q\n" + q64b + "\n"},
        {">q\n" + q64 + "\n", ">q\n" + q64b + "\n>bad_w\n" + q64b.substr(0, 50) + "\n"},
        {">q\n" + q64 + "\n", ">q\n" + q64b + "\n>bad_c\n" + q64b.substr(0, 20) + "7" + q64b.substr(21) + "\n"},
    };
    for (const auto& inp : badSpSmall) {
      std::string rErr = catchErr([&] { (void)ref_sp::pairBySpecies(inp, "species"); });
      std::string gErr = catchErr([&] { (void)lf::pairing::pairBySpecies(inp, "species"); });
      REQ(rErr != "<NO_THROW>");
      REQ(gErr == rErr);
    }

    // Large (>= 131072 B) malformed chains with error in chunk 2 of chain 1 (tests parallel fallback error precedence!)
    std::string bigPrefixB = ">query\n" + q64b + "\n";
    bigPrefixB.reserve(620000);
    for (int i = 0; i < 8200; ++i) {
      bigPrefixB += ">UniRef100_Q" + std::to_string(i) + "_HUMAN TaxID=9606\n";
      bigPrefixB += q64b + "\n";
    }
    std::string badBigWidth = bigPrefixB + ">bad_w_tail\n" + q64b.substr(0, 63) + "\n";
    std::string badBigChar = bigPrefixB + ">bad_c_tail\n" + q64b.substr(0, 35) + "*" + q64b.substr(36) + "\n";
    for (const std::string& badChain : {badBigWidth, badBigChar}) {
      std::vector<std::string> inp = {bigPrefix, badChain};
      std::string rErr = catchErr([&] { (void)ref_sp::pairBySpecies(inp, "species"); });
      std::string gErr = catchErr([&] { (void)lf::pairing::pairBySpecies(inp, "species"); });
      REQ(rErr != "<NO_THROW>");
      REQ(gErr == rErr);
    }

    // Embedded NUL byte tests: packedSvLess, uniprotSpeciesView, pairA3msBySpecies/Flat, labelOfView, and NUL in sequences
    {
      // packedSvLess with embedded NUL & high bytes (>= 0x80)
      const std::vector<std::string> syms = {
          std::string("A", 1),
          std::string("A\0", 2),
          std::string("A\0\0", 3),
          std::string("A\0B", 3),
          std::string("A\0\0B", 4),
          std::string("AB", 2),
          std::string("A\0\0\0\0\0\0\0", 8),
          std::string("A\0\0\0\0\0\0\0X", 9),
          std::string("A\x80", 2),
          std::string("A\xFF", 2),
      };
      for (const auto& a : syms) {
        for (const auto& b : syms) {
          const uint64_t pa = lf::detail::packPrefix64(a);
          const uint64_t pb = lf::detail::packPrefix64(b);
          REQ(lf::detail::packedSvLess(pa, a, pb, b) == (std::string_view(a) < std::string_view(b)));
        }
      }
      // Embedded NUL in UniProt species headers: "A" vs "A\0" must remain distinct species & sort identically
      const std::string sp1("A", 1);
      const std::string sp2("A\0", 2);
      const std::string sp3("A\0B", 3);
      REQ(lf::uniprotSpeciesView(std::string("sp|P1|N_") + sp2) == std::string_view(sp2));
      REQ(lf::uniprotSpeciesView(std::string("sp|P1|N_") + sp3 + "/1-5") == std::string_view(sp3));
      std::string a0 = ">q\n" + q64 + "\n>sp|P1|N_" + sp2 + "\n" + q64 + "\n>sp|P2|N_" + sp1 + "\n" + q64 + "\n";
      std::string a1 = ">q\n" + q64b + "\n>sp|P3|N_" + sp1 + "\n" + q64b + "\n>sp|P4|N_" + sp2 + "\n" + q64b + "\n";
      std::string outG, outR;
      std::vector<std::vector<int>> pG, pR;
      REQ(lf::pairA3msBySpecies({a0, a1}, false, {}, outG, &pG) == ref_msa::pairA3msBySpecies({a0, a1}, false, {}, outR, &pR));
      REQ(outG == outR);
      REQ(pG == pR);
      // Embedded NUL in A3M sequence must throw exact error (small & > 550 KB)
      std::string nulSeqSmall = ">q\n" + q64 + "\n>nul_row\n" + q64.substr(0, 10) + std::string(1, '\0') + q64.substr(11) + "\n";
      std::string nulSeqBig = bigPrefix + ">nul_row\n" + q64.substr(0, 35) + std::string(1, '\0') + q64.substr(36) + "\n";
      for (const auto& ns : {nulSeqSmall, nulSeqBig}) {
        REQ(catchErr([&] { (void)lf::parseA3m(ns, false); }) == catchErr([&] { (void)ref_msa::parseA3m(ns, false); }));
        REQ(catchErr([&] { (void)lf::a3mQueryMatches(ns, q64, false); }) == catchErr([&] { (void)ref_msa::parseA3m(ns, false); }));
      }
      // Embedded NUL in species_pairing header/sequence
      std::string nulHdr("UniRef100_P1 TaxID=9606 RepID=A_HU\0M", 36);
      REQ(lf::pairing::detail::labelOfView(nulHdr, false).empty());
      REQ(lf::pairing::detail::labelOfView(nulHdr, true).empty());
      std::string spNulSmall = ">q\n" + q64b + "\n>r1\n" + q64b.substr(0, 10) + std::string(1, '\0') + q64b.substr(11) + "\n";
      std::string spNulBig = bigPrefixB + ">r1\n" + q64b.substr(0, 35) + std::string(1, '\0') + q64b.substr(36) + "\n";
      for (const auto& bad : {spNulSmall, spNulBig}) {
        std::vector<std::string> inp = {bigPrefix, bad};
        REQ(catchErr([&] { (void)lf::pairing::pairBySpecies(inp, "species"); }) ==
            catchErr([&] { (void)ref_sp::pairBySpecies(inp, "species"); }));
      }
    }
  }
}

}  // namespace

int main() {
  testMsaParsingAndDecoding();
  testMsaSpeciesPairingAndAf3();
  testSpeciesPairing();
  testChaiMsaAndPool();
  testErrorTextParity();
  std::printf("PASS msa_pairing_perf_parity_test (%d checks)\n", g_checks);
  return 0;
}
