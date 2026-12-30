// Standalone 0-ULP bit-exact parity, #535 prefSeen bug regression, and 10-cycle paired ABBA
// benchmark for rfd4p::fresh::selectAltlocsClashAware (flat CSR 3D spatial hash + online DSU).
//
// Compile & run (debug STL parity):
//   g++ -O1 -std=c++20 -Wall -Wextra -Werror -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -D_GLIBCXX_DEBUG -pthread -I. -Ifeaturise -Irfd4p/featurise rfd4p/featurise/fresh_altloc_perf_parity_test.cpp -o /tmp/fresh_altloc_test && /tmp/fresh_altloc_test
//
// Compile & run (release parity + 10-cycle ABBA benchmark vs verbatim origin/next #535):
//   g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -D_USE_MATH_DEFINES -ffp-contract=off -pthread -I. -Ifeaturise -Irfd4p/featurise rfd4p/featurise/fresh_altloc_perf_parity_test.cpp -o /tmp/fresh_altloc_bench && /tmp/fresh_altloc_bench --bench

#include "fresh.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rfd4p {
namespace ref_stock_4014fd17 {
using namespace rfd4p::fresh;
inline vector<Row> selectAltlocsClashAware(const vector<Row>& rows, const cif::Block& b, const Lookup& lookup) {
  auto isDefault = [](const string& a) { return a.empty() || a == "." || a == "?" || a == " "; };
  vector<char> isAlt(rows.size());
  bool any = false;
  for (size_t i = 0; i < rows.size(); ++i) { isAlt[i] = !isDefault(rows[i].alt); any = any || isAlt[i]; }
  if (!any) return rows;
  struct Group { string chain; int seq; vector<string> letterOrder; std::map<string, vector<size_t>> letters; };
  vector<Group> residues;
  std::map<std::pair<string, int>, size_t> index;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (!isAlt[i]) continue;
    auto key = std::make_pair(rows[i].chain, rows[i].seq);
    auto it = index.find(key);
    if (it == index.end()) { index[key] = residues.size(); residues.push_back({rows[i].chain, rows[i].seq, {}, {}}); it = index.find(key); }
    Group& g = residues[it->second];
    if (!g.letters.count(rows[i].alt)) g.letterOrder.push_back(rows[i].alt);
    g.letters[rows[i].alt].push_back(i);
  }
  std::set<string> scBonds;
  if (const vector<string>* a1 = col(b, "struct_conn", "ptnr1_label_asym_id")) {
    for (size_t k = 0; k < a1->size(); ++k) {
      auto side = [&](int p) {
        const string pre = "ptnr" + std::to_string(p);
        string s = cell(col(b, "struct_conn", pre + "_label_seq_id"), k);
        if (s == ".") { const vector<string>* au = col(b, "struct_conn", pre + "_auth_seq_id"); if (au) s = cell(au, k); }
        return cell(col(b, "struct_conn", pre + "_label_asym_id"), k) + '\x00' + s + '\x00' +
               cell(col(b, "struct_conn", pre + "_label_atom_id"), k);
      };
      scBonds.insert(side(1) + '\x01' + side(2));
      scBonds.insert(side(2) + '\x01' + side(1));
    }
  }
  auto typeOf = [&](const string& comp) { return lookup.typeOfFast(comp); };
  auto bonded = [&](size_t i, size_t j) {
    const Row& a = rows[i];
    const Row& c = rows[j];
    const auto [outA, inA] = polymerizationAtoms(typeOf(a.comp));
    const auto [outB, inB] = polymerizationAtoms(typeOf(c.comp));
    if ((!outA.empty() && a.atom == outA && c.atom == inB) || (!outB.empty() && c.atom == outB && a.atom == inA)) return true;
    return scBonds.count(a.chain + '\x00' + std::to_string(a.seq) + '\x00' + a.atom + '\x01' + c.chain + '\x00' +
                         std::to_string(c.seq) + '\x00' + c.atom) > 0;
  };
  struct Item { size_t i, g; string letter; };
  vector<Item> valid;
  for (size_t g = 0; g < residues.size(); ++g) {
    for (const string& l : residues[g].letterOrder) {
      for (size_t i : residues[g].letters[l]) {
        if (std::isfinite(rows[i].xyz[0]) && std::isfinite(rows[i].xyz[1]) && std::isfinite(rows[i].xyz[2])) valid.push_back({i, g, l});
      }
    }
  }
  std::map<std::array<int64_t, 3>, vector<size_t>> grid;
  auto cellOf = [](const double* c) {
    std::array<int64_t, 3> out{};
    for (int k = 0; k < 3; ++k) {
      const double q = std::floor(c[k] / 5.0);
      // Keep +/-1 neighbour lookups inside signed int64 range.
      if (!std::isfinite(q) || q < (double)(INT64_MIN / 2) || q > (double)(INT64_MAX / 2))
        refuse("Coordinates out of range for altloc clash grid");
      out[k] = (int64_t)q;
    }
    return out;
  };
  for (size_t k = 0; k < valid.size(); ++k) grid[cellOf(rows[valid[k].i].xyz)].push_back(k);
  struct Clash { size_t gi; string li; size_t gj; string lj; };
  vector<Clash> clashList;
  std::set<string> seenClash, prefSeen;
  vector<std::pair<size_t, size_t>> prefs;
  for (size_t k = 0; k < valid.size(); ++k) {
    const double* c = rows[valid[k].i].xyz;
    const auto base = cellOf(c);
    for (int64_t dx = -1; dx <= 1; ++dx) for (int64_t dy = -1; dy <= 1; ++dy) for (int64_t dz = -1; dz <= 1; ++dz) {
      auto it = grid.find({base[0] + dx, base[1] + dy, base[2] + dz});
      if (it == grid.end()) continue;
      for (size_t m : it->second) {
        if (m <= k) continue;
        const Item& v = valid[k];
        const Item& w = valid[m];
        if (w.g == v.g) continue;
        const double* d2 = rows[w.i].xyz;
        const double d = lf::jsmath::hypot(c[0] - d2[0], c[1] - d2[1], c[2] - d2[2]);
        if (d <= 1.5 && !bonded(v.i, w.i)) {
          const string e1 = std::to_string(v.g) + "|" + v.letter + "|" + std::to_string(w.g) + "|" + w.letter;
          const string e2 = std::to_string(w.g) + "|" + w.letter + "|" + std::to_string(v.g) + "|" + v.letter;
          if (!seenClash.count(e1) && !seenClash.count(e2)) { seenClash.insert(e1); clashList.push_back({v.g, v.letter, w.g, w.letter}); }
        }
        if (d <= 5) {
          const Group& gv = residues[v.g];
          const Group& gw = residues[w.g];
          const bool less = gv.chain < gw.chain || (gv.chain == gw.chain && gv.seq < gw.seq);
          const size_t a = less ? v.g : w.g, c2 = less ? w.g : v.g;
          const string pk = std::to_string(a) + "|" + std::to_string(c2);
          if (!prefSeen.count(pk)) { prefSeen.insert(pk); prefs.push_back({a, c2}); }
        }
      }
    }
  }
  std::set<std::pair<size_t, size_t>> prefPairs;
  for (auto [a, c2] : prefs) { prefPairs.insert({a, c2}); prefPairs.insert({c2, a}); }
  std::map<std::pair<size_t, string>, std::set<std::pair<size_t, string>>> clashes;
  for (const Clash& c : clashList) {
    if (prefPairs.count({c.gi, c.gj})) continue;
    clashes[{c.gi, c.li}].insert({c.gj, c.lj});
    clashes[{c.gj, c.lj}].insert({c.gi, c.li});
  }
  PyRandom rng(0);
  vector<vector<string>> options(residues.size());
  for (size_t g = 0; g < residues.size(); ++g) { options[g] = residues[g].letterOrder; rng.shuffle(options[g]); }
  vector<size_t> parent(residues.size());
  for (size_t g = 0; g < residues.size(); ++g) parent[g] = g;
  std::function<size_t(size_t)> find = [&](size_t x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  for (auto [a, c2] : prefs) parent[find(a)] = find(c2);
  vector<size_t> rootOrder;
  std::map<size_t, vector<size_t>> groupMap;
  for (size_t g = 0; g < residues.size(); ++g) {
    const size_t r = find(g);
    if (!groupMap.count(r)) rootOrder.push_back(r);
    groupMap[r].push_back(g);
  }
  vector<vector<size_t>> unions;
  for (size_t r : rootOrder) unions.push_back(groupMap[r]);
  rng.shuffle(unions);
  std::map<size_t, string> assignment;
  auto countClashes = [&](size_t g, const string& l) {
    int n = 0;
    auto it = clashes.find({g, l});
    if (it == clashes.end()) return 0;
    for (const auto& [og, ol] : it->second) {
      auto a = assignment.find(og);
      if (a != assignment.end() && a->second == ol) ++n;
    }
    return n;
  };
  for (auto& group : unions) {
    rng.shuffle(group);
    if (group.size() == 1) {
      const size_t g = group[0];
      string best = options[g][0];
      int bestScore = countClashes(g, best);
      for (size_t q = 1; q < options[g].size(); ++q) {
        const int s = countClashes(g, options[g][q]);
        if (s < bestScore) { best = options[g][q]; bestScore = s; }
      }
      assignment[g] = best;
    } else {
      std::set<string> all;
      for (size_t g : group) for (const string& l : options[g]) all.insert(l);
      vector<string> candidates(all.begin(), all.end());
      rng.shuffle(candidates);
      auto score = [&](const string& l) {
        int supporters = 0, total = 0;
        for (size_t g : group) {
          if (std::find(options[g].begin(), options[g].end(), l) != options[g].end()) { ++supporters; total += countClashes(g, l); }
        }
        return std::make_pair(-supporters, total);
      };
      string best = candidates[0];
      auto bestScore = score(best);
      for (size_t q = 1; q < candidates.size(); ++q) {
        const auto s = score(candidates[q]);
        if (s < bestScore) { best = candidates[q]; bestScore = s; }
      }
      for (size_t g : group) {
        if (std::find(options[g].begin(), options[g].end(), best) != options[g].end()) assignment[g] = best;
      }
    }
  }
  int unresolved = 0;
  for (const auto& [g, l] : assignment) unresolved += countClashes(g, l);
  if (unresolved > 0) {
    refuse("No fully clash-free altloc assignment found for " + std::to_string(residues.size()) + " residues. " +
           std::to_string(unresolved / 2) + " unresolved clashes remain.");
  }
  vector<char> keep(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) keep[i] = !isAlt[i];
  for (const auto& [g, l] : assignment) for (size_t i : residues[g].letters.at(l)) keep[i] = 1;
  vector<Row> out;
  for (size_t i = 0; i < rows.size(); ++i) if (keep[i]) out.push_back(rows[i]);
  return out;
}

}  // namespace ref_stock_4014fd17

namespace ref_next_535 {
using namespace rfd4p::fresh;
inline vector<Row> selectAltlocsClashAware(const vector<Row>& rows, const cif::Block& b, const Lookup& lookup) {
  auto isDefault = [](const string& a) { return a.empty() || (a.size() == 1 && (a[0] == '.' || a[0] == '?' || a[0] == ' ')); };
  vector<char> isAlt(rows.size());
  bool any = false;
  for (size_t i = 0; i < rows.size(); ++i) { isAlt[i] = !isDefault(rows[i].alt); any = any || isAlt[i]; }
  if (!any) return rows;

  struct ChainSeqKey {
    std::string_view chain;
    int seq;
    bool operator==(const ChainSeqKey& o) const noexcept { return seq == o.seq && chain == o.chain; }
  };
  struct ChainSeqHash {
    size_t operator()(const ChainSeqKey& k) const noexcept {
      uint64_t h = (uint64_t)std::hash<std::string_view>{}(k.chain);
      h ^= (uint64_t)(uint32_t)k.seq * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return (size_t)h;
    }
  };
  struct IntPairKey {
    size_t a, c;
    bool operator==(const IntPairKey& o) const noexcept { return a == o.a && c == o.c; }
  };
  struct IntPairHash {
    size_t operator()(const IntPairKey& k) const noexcept {
      uint64_t x = (uint64_t)k.a * 0x9e3779b97f4a7c15ULL;
      uint64_t y = (uint64_t)k.c * 0xbf58476d1ce4e5b9ULL;
      x ^= (y + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2));
      return (size_t)x;
    }
  };
  struct CellKey {
    int64_t x, y, z;
    bool operator==(const CellKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
  };
  struct CellHash {
    size_t operator()(const CellKey& k) const noexcept {
      uint64_t h = (uint64_t)k.x * 73856093ULL;
      h ^= (uint64_t)k.y * 19349663ULL;
      h ^= (uint64_t)k.z * 83492791ULL;
      h ^= h >> 33;
      h *= 0xff51afd7ed558ccdULL;
      h ^= h >> 33;
      return (size_t)h;
    }
  };

  struct Group { string chain; int seq; vector<string> letterOrder; std::map<string, vector<size_t>> letters; };
  vector<Group> residues;
  std::unordered_map<ChainSeqKey, size_t, ChainSeqHash> index;
  std::string_view prevChain;
  int prevSeq = 0;
  size_t prevG = 0;
  bool havePrevG = false;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (!isAlt[i]) continue;
    const std::string_view ch(rows[i].chain);
    const int sq = rows[i].seq;
    size_t gIdx;
    if (havePrevG && sq == prevSeq && ch == prevChain) {
      gIdx = prevG;
    } else {
      auto [it, inserted] = index.try_emplace(ChainSeqKey{ch, sq}, residues.size());
      if (inserted) residues.push_back({rows[i].chain, sq, {}, {}});
      gIdx = it->second;
      prevChain = ch;
      prevSeq = sq;
      prevG = gIdx;
      havePrevG = true;
    }
    Group& g = residues[gIdx];
    auto [lit, lIns] = g.letters.try_emplace(rows[i].alt);
    if (lIns) g.letterOrder.push_back(rows[i].alt);
    lit->second.push_back(i);
  }
  std::unordered_set<string> scBonds;
  if (const vector<string>* a1 = col(b, "struct_conn", "ptnr1_label_asym_id")) {
    const vector<string>* s1L = col(b, "struct_conn", "ptnr1_label_seq_id");
    const vector<string>* s1A = col(b, "struct_conn", "ptnr1_auth_seq_id");
    const vector<string>* at1 = col(b, "struct_conn", "ptnr1_label_atom_id");
    const vector<string>* a2 = col(b, "struct_conn", "ptnr2_label_asym_id");
    const vector<string>* s2L = col(b, "struct_conn", "ptnr2_label_seq_id");
    const vector<string>* s2A = col(b, "struct_conn", "ptnr2_auth_seq_id");
    const vector<string>* at2 = col(b, "struct_conn", "ptnr2_label_atom_id");
    scBonds.reserve(a1->size() * 2 + 4);
    auto side = [](const vector<string>* asym, const vector<string>* lseq, const vector<string>* aseq,
                   const vector<string>* atom, size_t k) {
      string s = cell(lseq, k);
      if (s == "." && aseq) s = cell(aseq, k);
      string out = cell(asym, k);
      out.push_back('\x00');
      out.append(s);
      out.push_back('\x00');
      out.append(cell(atom, k));
      return out;
    };
    for (size_t k = 0; k < a1->size(); ++k) {
      const string p1 = side(a1, s1L, s1A, at1, k);
      const string p2 = side(a2, s2L, s2A, at2, k);
      string k1 = p1; k1.push_back('\x01'); k1.append(p2);
      string k2 = p2; k2.push_back('\x01'); k2.append(p1);
      scBonds.insert(std::move(k1));
      scBonds.insert(std::move(k2));
    }
  }
  const size_t nG = residues.size();
  vector<size_t> resOptOffset(nG + 1, 0);
  for (size_t g = 0; g < nG; ++g) resOptOffset[g + 1] = resOptOffset[g] + residues[g].letterOrder.size();
  const size_t totalOpts = resOptOffset[nG];
  vector<size_t> optGroup(totalOpts);
  vector<const string*> optLetter(totalOpts);
  vector<const vector<size_t>*> optAtoms(totalOpts);
  for (size_t g = 0; g < nG; ++g) {
    const Group& gr = residues[g];
    const size_t off = resOptOffset[g];
    for (size_t li = 0; li < gr.letterOrder.size(); ++li) {
      const size_t opt = off + li;
      const string& l = gr.letterOrder[li];
      optGroup[opt] = g;
      optLetter[opt] = &l;
      optAtoms[opt] = &gr.letters.at(l);
    }
  }
  string scKeyBuf;
  char numBuf[32];
  auto bonded = [&](size_t i, uint8_t pkA, size_t j, uint8_t pkB) {
    const Row& a = rows[i];
    const Row& c = rows[j];
    auto polyOut = [](uint8_t pk) -> std::string_view {
      return pk == 1 ? std::string_view("C") : (pk == 2 ? std::string_view("O3'") : std::string_view{});
    };
    auto polyIn = [](uint8_t pk) -> std::string_view {
      return pk == 1 ? std::string_view("N") : (pk == 2 ? std::string_view("P") : std::string_view{});
    };
    const std::string_view outA = polyOut(pkA), inA = polyIn(pkA);
    const std::string_view outB = polyOut(pkB), inB = polyIn(pkB);
    if ((!outA.empty() && a.atom == outA && c.atom == inB) || (!outB.empty() && c.atom == outB && a.atom == inA)) return true;
    if (scBonds.empty()) return false;
    auto appendKey = [&](const Row& r) {
      scKeyBuf.append(r.chain);
      scKeyBuf.push_back('\x00');
      auto [p, ec] = std::to_chars(numBuf, numBuf + sizeof numBuf, r.seq);
      (void)ec;
      scKeyBuf.append(numBuf, (size_t)(p - numBuf));
      scKeyBuf.push_back('\x00');
      scKeyBuf.append(r.atom);
    };
    scKeyBuf.clear();
    appendKey(a);
    scKeyBuf.push_back('\x01');
    appendKey(c);
    return scBonds.count(scKeyBuf) > 0;
  };
  struct Item { size_t i, g, opt; uint8_t polyKind; };
  vector<Item> valid;
  valid.reserve(rows.size());
  string prevComp;
  uint8_t prevPolyKind = 0;
  bool havePrevComp = false;
  for (size_t g = 0; g < nG; ++g) {
    const size_t off = resOptOffset[g];
    const size_t nL = residues[g].letterOrder.size();
    for (size_t li = 0; li < nL; ++li) {
      const size_t opt = off + li;
      for (size_t ri : *optAtoms[opt]) {
        const Row& r = rows[ri];
        if (std::isfinite(r.xyz[0]) && std::isfinite(r.xyz[1]) && std::isfinite(r.xyz[2])) {
          if (!havePrevComp || r.comp != prevComp) {
            prevComp = r.comp;
            prevPolyKind = lookup.polyKindOfFast(r.comp);
            havePrevComp = true;
          }
          valid.push_back({ri, g, opt, prevPolyKind});
        }
      }
    }
  }
  auto cellOf = [](const double* c) {
    CellKey out{0, 0, 0};
    int64_t* dst[3] = {&out.x, &out.y, &out.z};
    for (int k = 0; k < 3; ++k) {
      const double q = std::floor(c[k] / 5.0);
      // Keep +/-1 neighbour lookups inside signed int64 range.
      if (!std::isfinite(q) || q < (double)(INT64_MIN / 2) || q > (double)(INT64_MAX / 2))
        refuse("Coordinates out of range for altloc clash grid");
      *dst[k] = (int64_t)q;
    }
    return out;
  };
  vector<CellKey> validCells(valid.size());
  std::unordered_map<CellKey, vector<size_t>, CellHash> grid;
  grid.reserve(valid.size() + 16);
  for (size_t k = 0; k < valid.size(); ++k) {
    validCells[k] = cellOf(rows[valid[k].i].xyz);
    grid[validCells[k]].push_back(k);
  }
  struct Clash { size_t oi, oj, gi, gj; };
  vector<Clash> clashList;
  std::unordered_set<IntPairKey, IntPairHash> seenClash, prefSeen;
  vector<std::pair<size_t, size_t>> prefs;
  for (size_t k = 0; k < valid.size(); ++k) {
    const Item& v = valid[k];
    const double* c = rows[v.i].xyz;
    const CellKey base = validCells[k];
    for (int64_t dx = -1; dx <= 1; ++dx) for (int64_t dy = -1; dy <= 1; ++dy) for (int64_t dz = -1; dz <= 1; ++dz) {
      auto it = grid.find({base.x + dx, base.y + dy, base.z + dz});
      if (it == grid.end()) continue;
      for (size_t m : it->second) {
        if (m <= k) continue;
        const Item& w = valid[m];
        if (w.g == v.g) continue;
        const double* d2 = rows[w.i].xyz;
        const double dx0 = c[0] - d2[0];
        if (std::abs(dx0) > 5.0) continue;
        const double dy0 = c[1] - d2[1];
        if (std::abs(dy0) > 5.0) continue;
        const double dz0 = c[2] - d2[2];
        if (std::abs(dz0) > 5.0) continue;
        if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 > 26.0) continue;
        const double d = lf::jsmath::hypot(dx0, dy0, dz0);
        if (d <= 1.5 && !bonded(v.i, v.polyKind, w.i, w.polyKind)) {
          const size_t lo = v.opt < w.opt ? v.opt : w.opt;
          const size_t hi = v.opt < w.opt ? w.opt : v.opt;
          if (seenClash.insert({lo, hi}).second) clashList.push_back({v.opt, w.opt, v.g, w.g});
        }
        if (d <= 5) {
          const Group& gv = residues[v.g];
          const Group& gw = residues[w.g];
          const bool less = gv.chain < gw.chain || (gv.chain == gw.chain && gv.seq < gw.seq);
          const size_t a = less ? v.g : w.g, c2 = less ? w.g : v.g;
          if (prefSeen.insert({a, c2}).second) prefs.push_back({a, c2});
        }
      }
    }
  }
  vector<vector<size_t>> clashAdj(totalOpts);
  for (const Clash& c : clashList) {
    const size_t lo = c.gi < c.gj ? c.gi : c.gj;
    const size_t hi = c.gi < c.gj ? c.gj : c.gi;
    if (prefSeen.count({lo, hi})) continue;
    clashAdj[c.oi].push_back(c.oj);
    clashAdj[c.oj].push_back(c.oi);
  }
  PyRandom rng(0);
  vector<vector<size_t>> options(nG);
  for (size_t g = 0; g < nG; ++g) {
    const size_t off = resOptOffset[g];
    const size_t nL = residues[g].letterOrder.size();
    options[g].resize(nL);
    for (size_t li = 0; li < nL; ++li) options[g][li] = off + li;
    rng.shuffle(options[g]);
  }
  vector<size_t> parent(nG);
  for (size_t g = 0; g < nG; ++g) parent[g] = g;
  auto find = [&](size_t x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  for (auto [a, c2] : prefs) parent[find(a)] = find(c2);
  vector<size_t> rootOrder;
  vector<vector<size_t>> groupMap(nG);
  vector<uint8_t> hasGroup(nG, 0);
  for (size_t g = 0; g < nG; ++g) {
    const size_t r = find(g);
    if (!hasGroup[r]) { hasGroup[r] = 1; rootOrder.push_back(r); }
    groupMap[r].push_back(g);
  }
  vector<vector<size_t>> unions;
  unions.reserve(rootOrder.size());
  for (size_t r : rootOrder) unions.push_back(std::move(groupMap[r]));
  rng.shuffle(unions);
  vector<int64_t> assignedOpt(nG, -1);
  auto countClashes = [&](size_t opt) {
    int n = 0;
    for (size_t other : clashAdj[opt]) {
      if (assignedOpt[optGroup[other]] == (int64_t)other) ++n;
    }
    return n;
  };
  auto findOptForLetter = [&](size_t g, const string& l) -> int64_t {
    for (size_t opt : options[g]) if (*optLetter[opt] == l) return (int64_t)opt;
    return -1;
  };
  for (auto& group : unions) {
    rng.shuffle(group);
    if (group.size() == 1) {
      const size_t g = group[0];
      size_t best = options[g][0];
      int bestScore = countClashes(best);
      for (size_t q = 1; q < options[g].size(); ++q) {
        const int s = countClashes(options[g][q]);
        if (s < bestScore) { best = options[g][q]; bestScore = s; }
      }
      assignedOpt[g] = (int64_t)best;
    } else {
      std::set<string> all;
      for (size_t g : group) for (size_t opt : options[g]) all.insert(*optLetter[opt]);
      vector<string> candidates(all.begin(), all.end());
      rng.shuffle(candidates);
      auto score = [&](const string& l) {
        int supporters = 0, total = 0;
        for (size_t g : group) {
          const int64_t opt = findOptForLetter(g, l);
          if (opt >= 0) { ++supporters; total += countClashes((size_t)opt); }
        }
        return std::make_pair(-supporters, total);
      };
      string best = candidates[0];
      auto bestScore = score(best);
      for (size_t q = 1; q < candidates.size(); ++q) {
        const auto s = score(candidates[q]);
        if (s < bestScore) { best = candidates[q]; bestScore = s; }
      }
      for (size_t g : group) {
        const int64_t opt = findOptForLetter(g, best);
        if (opt >= 0) assignedOpt[g] = opt;
      }
    }
  }
  int unresolved = 0;
  for (size_t g = 0; g < nG; ++g) if (assignedOpt[g] >= 0) unresolved += countClashes((size_t)assignedOpt[g]);
  if (unresolved > 0) {
    refuse("No fully clash-free altloc assignment found for " + std::to_string(nG) + " residues. " +
           std::to_string(unresolved / 2) + " unresolved clashes remain.");
  }
  vector<char> keep(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) keep[i] = !isAlt[i];
  for (size_t g = 0; g < nG; ++g) {
    if (assignedOpt[g] >= 0) for (size_t i : *optAtoms[(size_t)assignedOpt[g]]) keep[i] = 1;
  }
  vector<Row> out;
  out.reserve(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) if (keep[i]) out.push_back(rows[i]);
  return out;
}

}  // namespace ref_next_535
}  // namespace rfd4p

namespace {

using std::string;
using std::vector;
namespace cif = rfd4p::cif;
namespace fresh = rfd4p::fresh;

int gChecks = 0;

void require(bool cond, const string& msg) {
  ++gChecks;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

struct Rng64 {
  uint64_t s;
  explicit Rng64(uint64_t seed) : s(seed) {}
  uint64_t next() {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform(double lo, double hi) {
    return lo + (double)(next() >> 11) * (1.0 / 9007199254740992.0) * (hi - lo);
  }
  int randint(int lo, int hi) {
    return lo + (int)(next() % (uint64_t)(hi - lo + 1));
  }
};

bool sameDoubleBits(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  return ua == ub;
}

void requireRowsEqual(const vector<fresh::Row>& a, const vector<fresh::Row>& b, const string& tag) {
  require(a.size() == b.size(), tag + ": row count mismatch (" + std::to_string(a.size()) + " vs " + std::to_string(b.size()) + ")");
  for (size_t i = 0; i < a.size(); ++i) {
    const auto& x = a[i];
    const auto& y = b[i];
    require(x.group == y.group && x.element == y.element && x.atom == y.atom && x.alt == y.alt &&
            x.comp == y.comp && x.chain == y.chain && x.entity == y.entity && x.auth == y.auth &&
            x.occupancy == y.occupancy && x.b == y.b && x.charge == y.charge &&
            x.seq == y.seq && x.labelled == y.labelled &&
            sameDoubleBits(x.xyz[0], y.xyz[0]) && sameDoubleBits(x.xyz[1], y.xyz[1]) && sameDoubleBits(x.xyz[2], y.xyz[2]),
            tag + ": row[" + std::to_string(i) + "] mismatch");
  }
}

fresh::Row makeRow(const string& chain, int seq, const string& comp, const string& atom,
                   const string& alt, double x, double y, double z) {
  fresh::Row r;
  r.group = "ATOM"; r.element = "C"; r.atom = atom; r.alt = alt;
  r.comp = comp; r.chain = chain; r.entity = "1"; r.auth = std::to_string(seq);
  r.occupancy = "0.5"; r.b = "20.0"; r.charge = "?";
  r.seq = seq; r.labelled = true;
  r.xyz[0] = x; r.xyz[1] = y; r.xyz[2] = z;
  return r;
}

void checkParityAgainstStock(const vector<fresh::Row>& rows, const cif::Block& blk,
                             const fresh::Lookup& lk, const string& tag) {
  bool refThrew = false, optThrew = false;
  string refMsg, optMsg;
  vector<fresh::Row> rOut, oOut;
  try { rOut = rfd4p::ref_stock_4014fd17::selectAltlocsClashAware(rows, blk, lk); }
  catch (const std::exception& e) { refThrew = true; refMsg = e.what(); }
  try { oOut = fresh::selectAltlocsClashAware(rows, blk, lk); }
  catch (const std::exception& e) { optThrew = true; optMsg = e.what(); }
  require(refThrew == optThrew, tag + ": throw mismatch ref=" + std::to_string(refThrew) + " opt=" + std::to_string(optThrew));
  if (refThrew) {
    require(refMsg == optMsg, tag + ": throw msg mismatch: " + refMsg + " vs " + optMsg);
  } else {
    requireRowsEqual(rOut, oOut, tag);
  }
}

// Build a sorted (chain, seq) altloc workload where both #535 and our solver succeed, for ABBA timing.
vector<fresh::Row> makeSortedAltlocWorkload(int nRes, int atomsPerAlt, uint64_t seed) {
  Rng64 rng(seed);
  vector<fresh::Row> rows;
  rows.reserve((size_t)nRes * (size_t)atomsPerAlt * 2 + (size_t)nRes * 4);
  const int nChains = 4;
  const int perChain = (nRes + nChains - 1) / nChains;
  int resDone = 0;
  for (int ch = 0; ch < nChains && resDone < nRes; ++ch) {
    const string cid(1, (char)('A' + ch));
    for (int s = 1; s <= perChain && resDone < nRes; ++s, ++resDone) {
      const double cx = (double)(resDone % 25) * 4.2 + rng.uniform(-0.8, 0.8);
      const double cy = (double)((resDone / 25) % 25) * 4.2 + rng.uniform(-0.8, 0.8);
      const double cz = (double)(resDone / 625) * 4.2 + rng.uniform(-0.8, 0.8);
      // 4 non-altloc backbone atoms
      for (int b = 0; b < 4; ++b) {
        rows.push_back(makeRow(cid, s, "ALA", "B" + std::to_string(b), ".", cx + b * 0.4, cy, cz));
      }
      const int nAlts = (resDone % 5 == 0) ? 3 : 2;
      for (int al = 0; al < nAlts; ++al) {
        const string letter(1, (char)('A' + al));
        for (int a = 0; a < atomsPerAlt; ++a) {
          rows.push_back(makeRow(cid, s, "ALA", "S" + std::to_string(a), letter,
                                 cx + rng.uniform(-2.0, 2.0), cy + rng.uniform(-2.0, 2.0), cz + rng.uniform(-2.0, 2.0)));
        }
      }
    }
  }
  return rows;
}

void testParityAndRegression() {
  cif::Block emptyBlk;
  fresh::Lookup lk;

  // 1. Regression test for #535's prefSeen asymmetric-key bug:
  // Chain B appears before chain A in _atom_site, with two altloc atoms within 1.5 A.
  // Stock 4014fd17 inserts both {a,c2} and {c2,a} into prefPairs -> suppresses clash -> succeeds.
  // #535 inserts {A,B} (sorted by chain) into prefSeen, then queries {min(gi,gj),max(gi,gj)} = {B,A} -> miss -> throws!
  {
    vector<fresh::Row> rows;
    rows.push_back(makeRow("B", 1, "ALA", "CA", "A", 0.0, 0.0, 0.0));
    rows.push_back(makeRow("B", 1, "ALA", "CA", "B", 0.5, 0.0, 0.0));
    rows.push_back(makeRow("A", 1, "ALA", "CA", "A", 0.2, 0.0, 0.0));
    rows.push_back(makeRow("A", 1, "ALA", "CA", "B", 0.7, 0.0, 0.0));
    bool nextThrew = false;
    try { (void)rfd4p::ref_next_535::selectAltlocsClashAware(rows, emptyBlk, lk); }
    catch (const std::runtime_error&) { nextThrew = true; }
    require(nextThrew, "expected verbatim #535 to trigger prefSeen asymmetric-key crash on B-before-A");
    checkParityAgainstStock(rows, emptyBlk, lk, "regression_535_B_before_A");
  }

  // 2. Empty, no-altloc, single-atom, and NaN/Inf coord edge cases
  checkParityAgainstStock({}, emptyBlk, lk, "empty");
  checkParityAgainstStock({makeRow("A", 1, "ALA", "CA", ".", 0, 0, 0)}, emptyBlk, lk, "no_alt");
  checkParityAgainstStock({makeRow("A", 1, "ALA", "CA", "A", 0, 0, 0)}, emptyBlk, lk, "single_alt");
  checkParityAgainstStock({
      makeRow("A", 1, "ALA", "CA", "A", NAN, 0.0, 0.0),
      makeRow("A", 1, "ALA", "CA", "B", 0.0, 0.0, 0.0),
      makeRow("A", 2, "ALA", "CA", "A", std::numeric_limits<double>::infinity(), 0.0, 0.0),
      makeRow("A", 2, "ALA", "CA", "B", 1.0, 0.0, 0.0),
  }, emptyBlk, lk, "nan_inf_coords");

  // 3. Out-of-range grid coordinate refusal message parity
  checkParityAgainstStock({
      makeRow("A", 1, "ALA", "CA", "A", 1e30, 0.0, 0.0),
      makeRow("A", 2, "ALA", "CA", "A", 0.0, 0.0, 0.0),
  }, emptyBlk, lk, "huge_coords_refuse");

  // 4. Exact 1.5 A and 5.0 A +/- 1 ULP boundaries
  for (int du = -2; du <= 2; ++du) {
    const double d5 = std::nextafter(5.0, du < 0 ? 0.0 : (du > 0 ? 10.0 : 5.0));
    const double dist = (du == 0) ? 5.0 : (du == -2 ? std::nextafter(d5, 0.0) : (du == 2 ? std::nextafter(d5, 10.0) : d5));
    checkParityAgainstStock({
        makeRow("A", 1, "ALA", "CA", "A", 0.0, 0.0, 0.0),
        makeRow("A", 1, "ALA", "CA", "B", 0.0, 0.0, 0.0),
        makeRow("A", 2, "ALA", "CA", "A", dist, 0.0, 0.0),
        makeRow("A", 2, "ALA", "CA", "C", dist, 0.0, 0.0),
    }, emptyBlk, lk, "ulp_5A_" + std::to_string(du));
  }

  // 5. >16 altloc letters (triggers letterIndex hash table) + unassigned union members
  {
    vector<fresh::Row> rows;
    for (int k = 0; k < 22; ++k) {
      const string lt = "L" + std::to_string(k);
      rows.push_back(makeRow("A", 1, "ALA", "CA", lt, 0.0, 0.0, 0.0));
    }
    rows.push_back(makeRow("A", 2, "ALA", "CA", "L0", 2.0, 0.0, 0.0));
    rows.push_back(makeRow("A", 2, "ALA", "CA", "Z_ONLY", 2.0, 0.0, 0.0));
    rows.push_back(makeRow("A", 3, "ALA", "CA", "UNMATCHED", 3.5, 0.0, 0.0));
    checkParityAgainstStock(rows, emptyBlk, lk, "gt16_letters_and_unassigned");
  }

  // 6. 50 randomized fuzz cases (including non-monotonic seqs, multi-chain, close clashes, negative coords)
  Rng64 rng(0x530535ULL);
  for (int tc = 0; tc < 50; ++tc) {
    const int nRes = rng.randint(5, 80);
    const double box = rng.uniform(6.0, 25.0);
    vector<fresh::Row> rows;
    for (int r = 0; r < nRes; ++r) {
      const string ch(1, (char)('A' + rng.randint(0, 3)));
      const int seq = rng.randint(-5, 60);
      const int nL = rng.randint(1, 4);
      const double rx = rng.uniform(-box, box), ry = rng.uniform(-box, box), rz = rng.uniform(-box, box);
      for (int l = 0; l < nL; ++l) {
        const string lt(1, (char)('A' + rng.randint(0, 4)));
        const int nA = rng.randint(1, 4);
        for (int a = 0; a < nA; ++a) {
          rows.push_back(makeRow(ch, seq, "ALA", "A" + std::to_string(a), lt,
                                 rx + rng.uniform(-1.5, 1.5), ry + rng.uniform(-1.5, 1.5), rz + rng.uniform(-1.5, 1.5)));
        }
      }
    }
    checkParityAgainstStock(rows, emptyBlk, lk, "fuzz_" + std::to_string(tc));
  }
}

struct AbbaResult {
  string name;
  double baseMedMs = 0, optMedMs = 0, speedup = 0;
  int optWins = 0, cycles = 0;
};

template <class FnA, class FnB>
AbbaResult runAbba(const string& name, FnA&& fnA, FnB&& fnB, int cycles = 10, int inner = 1) {
  using Clock = std::chrono::steady_clock;
  auto msOf = [&](auto&& fn) {
    uint64_t sink = 0;
    const auto t0 = Clock::now();
    for (int r = 0; r < inner; ++r) sink ^= fn();
    const auto t1 = Clock::now();
    if (sink == 0xdeadbeefcafebabeULL) std::fprintf(stderr, "sink=%llu\n", (unsigned long long)sink);
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)inner;
  };
  (void)msOf(fnA);
  (void)msOf(fnB);
  vector<double> aT, bT;
  int wins = 0;
  for (int c = 0; c < cycles; ++c) {
    const double ta1 = msOf(fnA), tb1 = msOf(fnB), tb2 = msOf(fnB), ta2 = msOf(fnA);
    const double aAvg = 0.5 * (ta1 + ta2), bAvg = 0.5 * (tb1 + tb2);
    aT.push_back(aAvg); bT.push_back(bAvg);
    if (bAvg < aAvg) ++wins;
  }
  auto med = [](vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  };
  const double am = med(aT), bm = med(bT);
  return {name, am, bm, am / std::max(bm, 1e-9), wins, cycles};
}

void runBenchmarks() {
  cif::Block emptyBlk;
  fresh::Lookup lk;
  struct Case { string name; int nRes; int atomsPerAlt; int inner; };
  const vector<Case> cases = {
      {"selectAltlocs_med_200res_2400atoms", 200, 4, 3},
      {"selectAltlocs_large_1000res_12000atoms", 1000, 4, 1},
      {"selectAltlocs_dense_500res_8000atoms", 500, 6, 1},
  };
  std::printf("\n=== 10-Cycle Paired ABBA Benchmark (BASE=origin/next #535, OPT=fresh.h) ===\n");
  std::printf("%-42s %10s %10s %9s %8s\n", "Workload", "Next(ms)", "Opt(ms)", "Speedup", "ABBA");
  std::printf("------------------------------------------------------------------------------------\n");
  for (const auto& cs : cases) {
    const auto rows = makeSortedAltlocWorkload(cs.nRes, cs.atomsPerAlt, 12345ULL + (uint64_t)cs.nRes);
    // Pre-timing 0-ULP parity check against BOTH stock 4014fd17 and verbatim origin/next #535
    const auto rStock = rfd4p::ref_stock_4014fd17::selectAltlocsClashAware(rows, emptyBlk, lk);
    const auto rNext = rfd4p::ref_next_535::selectAltlocsClashAware(rows, emptyBlk, lk);
    const auto rOpt = fresh::selectAltlocsClashAware(rows, emptyBlk, lk);
    requireRowsEqual(rStock, rOpt, cs.name + "_vs_stock");
    requireRowsEqual(rNext, rOpt, cs.name + "_vs_next535");
    const auto s = runAbba(
        cs.name,
        [&]() -> uint64_t { return rfd4p::ref_next_535::selectAltlocsClashAware(rows, emptyBlk, lk).size(); },
        [&]() -> uint64_t { return fresh::selectAltlocsClashAware(rows, emptyBlk, lk).size(); },
        10, cs.inner);
    std::printf("%-42s %10.3f %10.3f %8.2fx %5d/%d\n",
                s.name.c_str(), s.baseMedMs, s.optMedMs, s.speedup, s.optWins, s.cycles);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  testParityAndRegression();
  std::printf("fresh_altloc_perf_parity_test: PASS (%d parity checks, 0 diffs)\n", gChecks);
  if (bench) runBenchmarks();
  return 0;
}
