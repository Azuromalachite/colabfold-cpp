// Standalone 0-ULP / bit-exact parity, edge-case, fuzz, and ABBA benchmark test for
// featurise/bioemu2_steering.h (Graph, nonbondedExclusions, parseStereoTables,
// tier2::component, componentBounds, ligandTables, and steeringTables).
//
// Compile & run (default < 2 s; pass --bench for ABBA timings):
//   g++ -O2 -std=c++20 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -Ifeaturise featurise/bioemu2_steering_perf_parity_test.cpp -o /tmp/bioemu2_steering_test && /tmp/bioemu2_steering_test
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "bioemu2_steering.h"

namespace {

using Clock = std::chrono::steady_clock;
double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

bool bitEqD(const double& a, const double& b) {
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}
bool bitEqF(const float& a, const float& b) {
  return std::memcmp(&a, &b, sizeof(float)) == 0;
}

// ---- Exact verbatim pre-optimization reference implementations ----
namespace ref {
using namespace lf::bioemu2;

bool isStandard(const std::string& label) {
  static const std::set<std::string> s = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                          "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
                                          "A", "C", "G", "U", "DA", "DC", "DG", "DT"};
  return s.count(label) > 0;
}

struct RefGraph {
  std::vector<std::pair<int, int>> bonds;
  std::set<std::pair<int, int>> bondSet;
  std::vector<std::pair<std::string, std::string>> labels;
  std::vector<std::pair<int, int>> residue;
  std::vector<int> mol;
  std::set<int> ordinaryX;
  std::map<int, std::set<int>> neighbors;
  std::vector<int> neighborOrder;
  std::vector<std::array<int, 3>> angles;
  std::set<std::pair<int, int>> peptideEdges;

  explicit RefGraph(const Features& F) {
    const auto& names = F.names;
    int n = (int)names.size();
    std::map<std::pair<int, int>, bool> set;
    auto add = [&](int a, int b) { set[{std::min(a, b), std::max(a, b)}] = true; };
    auto residues = residueSpans(F.residueIdx);
    std::map<std::string, std::vector<std::pair<std::string, std::string>>> standardBonds;
    for (auto [lo, hi] : residues) {
      if (!isStandard(F.labels[lo])) continue;
      std::map<std::string, int> where;
      for (int i = lo; i < hi; ++i) where[names[i]] = i;
      auto [it, inserted] = standardBonds.try_emplace(F.labels[lo]);
      if (inserted) {
        lf::CifLoop loop = lf::loopOf(lf::standardComponentTexts().at(F.labels[lo]), "_chem_comp_bond");
        auto c1 = std::find(loop.columns.begin(), loop.columns.end(), "atom_id_1") - loop.columns.begin();
        auto c2 = std::find(loop.columns.begin(), loop.columns.end(), "atom_id_2") - loop.columns.begin();
        for (const auto& row : loop.rows) it->second.emplace_back(row[c1], row[c2]);
      }
      for (const auto& [a, b] : it->second) {
        auto x = where.find(a), y = where.find(b);
        if (x != where.end() && y != where.end()) add(x->second, y->second);
      }
    }
    for (auto& [a, b] : F.bondIndex) add(a, b);
    std::set<int> nucleicChains;
    for (auto [lo, hi] : residues) if (F.molType[lo] == DNA || F.molType[lo] == RNA) nucleicChains.insert(F.atomAsym[lo]);
    std::pair<int, int> prev{-1, -1};
    for (auto [lo, hi] : residues) {
      if (prev.first >= 0 && F.atomAsym[prev.first] == F.atomAsym[lo]
          && modelPosition(F, lo) == modelPosition(F, prev.first) + 1LL) {
        std::map<std::string, int> pa, ca;
        for (int i = prev.first; i < prev.second; ++i) pa[names[i]] = i;
        for (int i = lo; i < hi; ++i) ca[names[i]] = i;
        if (nucleicChains.count(F.atomAsym[lo]) && pa.count("O3'") && ca.count("P")) add(pa["O3'"], ca["P"]);
        if (F.molType[prev.first] == PROTEIN && F.molType[lo] == PROTEIN && pa.count("N") && pa.count("C") && ca.count("N"))
          add(pa["C"], ca["N"]);
      }
      prev = {lo, hi};
    }
    for (auto& [k, v] : set) bonds.push_back(k);
    bondSet = std::set<std::pair<int, int>>(bonds.begin(), bonds.end());
    labels.resize(n);
    residue.resize(n);
    mol = F.molType;
    for (auto [lo, hi] : residues) {
      bool protein = F.molType[lo] == PROTEIN;
      int token = protein ? F.residueType[lo] : -1;
      std::set<int> tokens;
      for (int i = lo; i < hi; ++i) tokens.insert(F.tokenIdxAtAtom[i]);
      bool isX = protein && token == UNK_PROT && tokens.size() == 1;
      std::string name = nucleicToCcd(F.residueType[lo]);
      if (name.empty()) name = dAminoToL(F.labels[lo]);
      if (name.empty()) name = F.labels[lo];
      for (int i = lo; i < hi; ++i) {
        labels[i] = {isX ? tokenName(token) : name, names[i]};
        residue[i] = {F.atomAsym[lo], F.residueIdx[lo]};
        if (isX) ordinaryX.insert(i);
      }
    }
    for (auto& [i, j] : bonds) {
      if (!neighbors.count(i)) { neighbors[i]; neighborOrder.push_back(i); }
      if (!neighbors.count(j)) { neighbors[j]; neighborOrder.push_back(j); }
      neighbors[i].insert(j);
      neighbors[j].insert(i);
    }
    std::vector<int> centres(neighborOrder);
    std::sort(centres.begin(), centres.end());
    for (int c : centres) {
      std::vector<int> b(neighbors[c].begin(), neighbors[c].end());
      for (size_t x = 0; x < b.size(); ++x)
        for (size_t y = x + 1; y < b.size(); ++y) angles.push_back({b[x], b[y], c});
    }
    for (auto& [i, j] : bonds) {
      auto& ni = labels[i].second;
      auto& nj = labels[j].second;
      if (!sameResidue(i, j) && residue[i].first == residue[j].first && mol[i] == PROTEIN && mol[j] == PROTEIN && ni != nj
          && (ni == "C" || nj == "C") && (ni == "N" || nj == "N") && std::abs(residue[i].second - residue[j].second) == 1)
        peptideEdges.insert({i, j});
    }
  }
  bool sameResidue(int i, int j) const { return residue[i] == residue[j]; }
  bool hasFollowing(int i, int j, std::string& out) const {
    if (!peptideEdges.count({std::min(i, j), std::max(i, j)})) return false;
    out = labels[i].second == "N" ? labels[i].first : labels[j].first;
    return true;
  }
  bool angleFollowing(int oi, int c, int ok, std::string& out) const {
    bool found = false;
    if (sameResidue(c, ok)) found = hasFollowing(oi, c, out);
    if (!found && sameResidue(c, oi)) found = hasFollowing(c, ok, out);
    return found;
  }
  bool isNaLinkBond(int i, int j) const {
    auto& a = labels[i].second;
    auto& b = labels[j].second;
    return !sameResidue(i, j) && mol[i] == mol[j] && (mol[i] == DNA || mol[i] == RNA) && a != b
           && (a == "O3'" || b == "O3'") && (a == "P" || b == "P") && residue[i].first == residue[j].first
           && std::abs(residue[i].second - residue[j].second) == 1;
  }
  bool isDisulfide(int i, int j) const {
    return labels[i] == std::make_pair(std::string("CYS"), std::string("SG")) && labels[j] == labels[i] && mol[i] == PROTEIN && mol[j] == PROTEIN;
  }
  bool isNaLinkAngle(int oi, int c, int ok) const {
    if (!(mol[oi] == mol[c] && mol[c] == mol[ok])) return false;
    return (sameResidue(c, ok) && isNaLinkBond(oi, c)) || (sameResidue(c, oi) && isNaLinkBond(ok, c));
  }
  std::vector<std::pair<int, int>> nonbondedExclusions(int maxBonds = 3) const {
    std::vector<std::pair<int, int>> out;
    std::vector<int> depth(labels.size(), -1), queue;
    for (const auto& entry : neighbors) {
      const int source = entry.first;
      queue.clear();
      queue.push_back(source);
      depth[source] = 0;
      for (size_t q = 0; q < queue.size(); ++q) {
        int node = queue[q];
        if (depth[node] >= maxBonds) break;
        for (int other : neighbors.at(node))
          if (depth[other] < 0) { depth[other] = depth[node] + 1; queue.push_back(other); }
      }
      std::sort(queue.begin(), queue.end());
      for (int other : queue) {
        depth[other] = -1;
        if (source < other) out.emplace_back(source, other);
      }
    }
    return out;
  }
};

Stereo parseStereoTables(const std::string& text) {
  Stereo out;
  std::string section, data, residue, key;
  std::vector<double> list;
  StereoTable* table = nullptr;
  auto flush = [&]() {
    if (table && !key.empty() && list.size() == 2) (*table)[residue][canonicalKey(splitUnderscore(key))] = {list[0], list[1]};
    list.clear();
  };
  for (auto& raw : lf::splitLines(text)) {
    std::string line = lf::trimWs(raw);
    if (line.empty() || line[0] == '#') continue;
    size_t indent = raw.find_first_not_of(' ');
    if (line.compare(0, 2, "- ") == 0) { list.push_back(std::strtod(line.c_str() + 2, nullptr)); continue; }
    flush();
    size_t colon = line.rfind(':');
    std::string k = line.substr(0, colon);
    if (!k.empty() && (k[0] == '\'' || k[0] == '"')) k = k.substr(1, k.size() - 2);
    if (indent == 0) { section = k; table = nullptr; }
    else if (indent == 2) {
      data = k;
      bool link = section == "monlib_link";
      table = data == "bond_data" ? (link ? &out.linkBonds : &out.bonds) : data == "angle_data" ? (link ? &out.linkAngles : &out.angles) : nullptr;
    } else if (indent == 4) { residue = k; key.clear(); }
    else key = k;
  }
  flush();
  return out;
}

Ref3 bondReference(const RefGraph& g, int i, int j, const Stereo& t, std::map<std::string, std::pair<bool, Ref3>>& pooled) {
  static const Ref3 fallback = {1.1, 2.2, 0.03};
  std::vector<std::string> names = {g.labels[i].second, g.labels[j].second};
  bool same = g.sameResidue(i, j);
  std::string following;
  bool hasF = g.hasFollowing(i, j, following);
  if (g.ordinaryX.count(i) || g.ordinaryX.count(j)) {
    if (same || hasF) {
      std::string k = canonicalKey(names) + "|" + (hasF ? "true" : "false");
      if (!pooled.count(k)) { Ref3 r; bool ok = pooledOf(hasF ? t.linkBonds : t.bonds, names, hasF, r); pooled[k] = {ok, r}; }
      return pooled[k].first ? pooled[k].second : fallback;
    }
    return fallback;
  }
  const Reference* ref = nullptr;
  if (hasF) ref = lookup(t.linkBonds, peptideLinkKey(following), names);
  else if (g.isNaLinkBond(i, j)) ref = lookup(t.linkBonds, "NA", names);
  else if (same) ref = lookup(t.bonds, g.labels[i].first, names);
  else if (g.isDisulfide(i, j)) ref = lookup(t.linkBonds, "PEPTIDE", names);
  return ref ? Ref3{(*ref)[0], (*ref)[0], (*ref)[1]} : fallback;
}

Ref3 angleReference(const RefGraph& g, int oi, int c, int ok, const Stereo& t, std::map<std::string, std::pair<bool, Ref3>>& pooled) {
  static const Ref3 fallback = {60.0, 180.0, 3.0};
  std::vector<std::string> names = {g.labels[oi].second, g.labels[c].second, g.labels[ok].second};
  bool same = g.sameResidue(oi, c) && g.sameResidue(c, ok);
  std::string following;
  bool peptide = g.angleFollowing(oi, c, ok, following);
  if (g.ordinaryX.count(oi) || g.ordinaryX.count(c) || g.ordinaryX.count(ok)) {
    if (same || peptide) {
      std::string k = canonicalKey(names) + "|" + (peptide ? "true" : "false");
      if (!pooled.count(k)) { Ref3 r; bool ok2 = pooledOf(peptide ? t.linkAngles : t.angles, names, peptide, r); pooled[k] = {ok2, r}; }
      return pooled[k].first ? pooled[k].second : fallback;
    }
    return fallback;
  }
  const Reference* ref = nullptr;
  static const Reference disulfide = {104.2, 2.1};
  if (peptide) ref = lookup(t.linkAngles, peptideLinkKey(following), names);
  else if (g.isNaLinkAngle(oi, c, ok)) ref = lookup(t.linkAngles, "NA", names);
  else if (same) ref = lookup(t.angles, g.labels[c].first, names);
  else if (canonicalKey(names) == "CB_SG_SG" && (g.isDisulfide(c, oi) || g.isDisulfide(c, ok))) ref = &disulfide;
  return ref ? Ref3{(*ref)[0], (*ref)[0], (*ref)[1]} : fallback;
}

ComponentBounds componentBounds(const tier2::Comp& c) {
  using namespace tier2;
  ComponentBounds out;
  const int n = (int)c.names.size();
  out.topo = topological(c.neighbours);
  const auto& topo = out.topo;
  out.lower.assign(n, std::vector<double>(n, 0.0));
  out.upper.assign(n, std::vector<double>(n, 1000.0));
  auto& lower = out.lower;
  auto& upper = out.upper;
  auto rvdwRef = [](const std::string& e) {
    static const std::map<std::string, double> r = {{"H", 1.2}, {"B", 1.8}, {"C", 1.7}, {"N", 1.6}, {"O", 1.55}, {"F", 1.5},
                                                    {"SI", 2.1}, {"P", 1.8}, {"S", 1.8}, {"CL", 1.8}, {"BR", 1.9}, {"I", 2.1}, {"SE", 1.9}};
    auto it = r.find(e);
    return it == r.end() ? 1.8 : it->second;
  };
  auto angleAt = [&](int i, int j, int k) {
    V3 u = sub(c.xyz[i], c.xyz[j]), v = sub(c.xyz[k], c.xyz[j]);
    return lf::jsmath::acos(std::max(-1.0, std::min(1.0, dot(u, v) / std::sqrt(dot(u, u) * dot(v, v)))));
  };
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      double d = dist(c.xyz[i], c.xyz[j]), l, h;
      if (topo[i][j] == 1) { l = d - 0.01; h = d + 0.01; }
      else if (topo[i][j] == 2) { l = d - 0.04; h = d + 0.04; }
      else if (topo[i][j] == 3) {
        int b = -1, cc = -1;
        for (int x : c.neighbours[i]) if (topo[x][j] == 2) { b = x; break; }
        if (b >= 0) for (int x : c.neighbours[j]) if (topo[x][i] == 2 && std::find(c.neighbours[b].begin(), c.neighbours[b].end(), x) != c.neighbours[b].end()) { cc = x; break; }
        if (b < 0 || cc < 0) { l = d; h = d; }
        else {
          auto [cis, trans] = cisTrans(dist(c.xyz[i], c.xyz[b]), dist(c.xyz[b], c.xyz[cc]), dist(c.xyz[cc], c.xyz[j]),
                                       angleAt(i, b, cc), angleAt(b, cc, j));
          l = std::min(cis, trans);
          h = std::max(cis, trans);
        }
      } else {
        double vdw = rvdwRef(c.element[i]) + rvdwRef(c.element[j]);
        l = topo[i][j] == 4 ? vdw * 0.7 : vdw;
        l = std::min(l, d);
        h = 1000;
      }
      lower[i][j] = lower[j][i] = l;
      upper[i][j] = upper[j][i] = h;
    }
  for (int k = 0; k < n; ++k)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        if (i == j) continue;
        double u = upper[i][k] + upper[k][j];
        if (u < upper[i][j]) upper[i][j] = u;
        double l = std::max(lower[i][k] - upper[k][j], lower[k][j] - upper[i][k]);
        if (l > lower[i][j]) lower[i][j] = l;
      }
  return out;
}

SteeringTables steeringTables(const Features& F, const Stereo& stereo, const CcdReader* ccd, double sigmaTolerance = 10.0,
                              const std::map<std::string, std::string>* userCcd = nullptr) {
  SteeringTables T;
  int n = (int)F.names.size(), nPad = F.atomsPadded;
  RefGraph g(F);
  std::vector<int> chain(nPad, 0), pad(nPad, 0);
  std::vector<float> radius(nPad, 0.f);
  for (int a = 0; a < n; ++a) {
    chain[a] = F.atomAsym[a];
    pad[a] = 1;
    int z = std::min(F.element[a], 118);
    radius[a] = (float)(z == 0 ? 0.0 : vdwRadii()[z - 1]);
  }
  const auto& asym = F.ints.at("asym_id");
  const auto& entity = F.ints.at("entity_id");
  int nChains = asym.empty() ? 0 : *std::max_element(asym.begin(), asym.end()) + 1;
  std::vector<int> sizes(nChains, 0);
  for (int a = 0; a < nPad; ++a) if (pad[a]) sizes[chain[a]] += 1;
  T.ints["atom_pad_mask"] = pad;
  T.ints["atom_chain_id"] = chain;
  T.floats["atom_vdw_radius"] = radius;
  T.ints["chain_sizes"] = sizes;
  std::set<std::pair<int, int>> pairSet;
  for (size_t t = 0; t < asym.size(); ++t) pairSet.insert({asym[t], entity[t]});
  std::vector<std::pair<int, int>> pairs(pairSet.begin(), pairSet.end());
  std::vector<int> symA, symB;
  for (size_t x = 0; x < pairs.size(); ++x)
    for (size_t y = x + 1; y < pairs.size(); ++y)
      if (pairs[x].second == pairs[y].second) { symA.push_back(pairs[x].first); symB.push_back(pairs[y].first); }
  auto rows2 = [](const std::vector<int>& a, const std::vector<int>& b) { std::vector<int> o(a); o.insert(o.end(), b.begin(), b.end()); return o; };
  T.ints["symmetric_chain_index"] = rows2(symA, symB);
  auto excl = g.nonbondedExclusions();
  std::vector<int> cross, ikey;
  ikey.reserve(excl.size());
  for (auto [a, b] : excl) {
    const int64_t key = int64_t(a) * nPad + b;
    if (key > INT32_MAX) throw std::runtime_error("BioEmu2: bonded pair key exceeds the int32 steering table range");
    ikey.push_back((int)key);
    if (chain[a] != chain[b]) cross.push_back((int)key);
  }
  T.ints["interchain_bonded_pair_key"] = cross;
  std::vector<int> interMask(nPad, 0);
  for (int a = 0; a < nPad; ++a) interMask[a] = pad[a] && sizes[chain[a]] > 1 ? 1 : 0;
  T.ints["interchain_steric_atom_mask"] = interMask;
  std::vector<int> eligible(nPad, 0);
  for (int a = 0; a < n; ++a) {
    int mol = F.molType[a], rt = F.residueType[a];
    bool protein = mol == PROTEIN && (isCanonicalProtein(rt) || g.ordinaryX.count(a));
    bool nucleic = (mol == DNA || mol == RNA) && !nucleicToCcd(rt).empty();
    eligible[a] = protein || nucleic ? 1 : 0;
  }
  T.ints["polymer_steric_atom_mask"] = eligible;
  T.ints["polymer_bonded_pair_key"] = ikey;
  std::vector<int> la, lb;
  for (auto& [a, b] : excl)
    if (!g.bondSet.count({a, b}) && eligible[a] && eligible[b] && F.residueIdx[a] != F.residueIdx[b]) { la.push_back(a); lb.push_back(b); }
  T.ints["polymer_local_clash_index"] = rows2(la, lb);
  std::map<std::string, std::pair<bool, Ref3>> pooled;
  std::vector<double> bondRef, angleRef;
  std::vector<float> bondLower, bondUpper, angleLower, angleUpper;
  std::vector<int> bi, bj;
  for (auto& [i, j] : g.bonds) {
    Ref3 r = bondReference(g, i, j, stereo, pooled);
    bondRef.insert(bondRef.end(), r.begin(), r.end());
    auto [lo2, hi2] = geometryBounds(r, sigmaTolerance, false);
    bondLower.push_back(lo2); bondUpper.push_back(hi2);
    bi.push_back(i); bj.push_back(j);
  }
  pooled.clear();
  std::vector<int> ai, ak, ac;
  for (auto& [i, k, c] : g.angles) {
    Ref3 r = angleReference(g, i, c, k, stereo, pooled);
    angleRef.insert(angleRef.end(), r.begin(), r.end());
    auto [lo2, hi2] = geometryBounds(r, sigmaTolerance, true);
    angleLower.push_back(lo2); angleUpper.push_back(hi2);
    ai.push_back(i); ak.push_back(k); ac.push_back(c);
  }
  T.doubles["bond_ref"] = bondRef;
  T.doubles["angle_ref"] = angleRef;
  T.ints["bond_index"] = rows2(bi, bj);
  T.floats["bond_lower"] = bondLower;
  T.floats["bond_upper"] = bondUpper;
  std::vector<int> angleIndex(ai);
  angleIndex.insert(angleIndex.end(), ak.begin(), ak.end());
  angleIndex.insert(angleIndex.end(), ac.begin(), ac.end());
  T.ints["angle_index"] = angleIndex;
  T.floats["angle_lower"] = angleLower;
  T.floats["angle_upper"] = angleUpper;
  LigandTables L;
  if (ccd && !F.ligandCcd.empty()) L = ligandTables(F, *ccd, userCcd);
  T.ints["rdkit_bounds_index"] = rows2(L.boundsI, L.boundsJ);
  T.ints["rdkit_bounds_bond_mask"] = L.bondMask;
  T.ints["rdkit_bounds_angle_mask"] = L.angleMask;
  T.floats["rdkit_upper_bounds"] = L.upper;
  T.floats["rdkit_lower_bounds"] = L.lower;
  auto rowsK = [](const auto& tuples, int k) {
    std::vector<int> out;
    for (int r = 0; r < k; ++r) for (auto& t : tuples) out.push_back(t[r]);
    return out;
  };
  T.ints["chiral_atom_index"] = rowsK(L.chiral, 4);
  T.ints["chiral_atom_orientations"] = L.chiralOrientation;
  T.ints["stereo_bond_index"] = rowsK(L.stereo, 4);
  T.ints["stereo_bond_orientations"] = L.stereoOrientation;
  T.ints["planar_bond_index"] = rowsK(L.planar, 6);
  int K = (int)L.planar.size();
  static const int improper[4][2] = {{1, 4}, {2, 5}, {3, 0}, {0, 3}};
  std::vector<int> imp;
  for (int r = 0; r < 4; ++r)
    for (int k = 0; k < K; ++k)
      for (int m = 0; m < 2; ++m) imp.push_back(L.planar[k][improper[r][m]]);
  T.ints["planar_improper_index"] = imp;
  std::vector<int> pa, pb;
  for (size_t k = 0; k < symA.size(); ++k)
    if (sizes[symA[k]] > 1 && sizes[symB[k]] > 1) { pa.push_back(symA[k]); pb.push_back(symB[k]); }
  T.ints["symmetric_chain_pairs"] = rows2(pa, pb);
  T.floats["bond_lower.8"] = bondLower;
  T.floats["bond_upper.8"] = bondUpper;
  T.floats["angle_lower.9"] = angleLower;
  T.floats["angle_upper.9"] = angleUpper;
  return T;
}
}  // namespace ref

void requireStereoEqual(const lf::bioemu2::Stereo& a, const lf::bioemu2::Stereo& b, const char* ctx) {
  auto cmp = [&](const lf::bioemu2::StereoTable& x, const lf::bioemu2::StereoTable& y) {
    check(x.size() == y.size(), ctx);
    auto ix = x.begin(), iy = y.begin();
    for (; ix != x.end(); ++ix, ++iy) {
      check(ix->first == iy->first && ix->second.size() == iy->second.size(), ctx);
      auto jx = ix->second.begin(), jy = iy->second.begin();
      for (; jx != ix->second.end(); ++jx, ++jy) {
        check(jx->first == jy->first, ctx);
        check(bitEqD(jx->second[0], jy->second[0]) && bitEqD(jx->second[1], jy->second[1]), ctx);
      }
    }
  };
  cmp(a.bonds, b.bonds); cmp(a.angles, b.angles);
  cmp(a.linkBonds, b.linkBonds); cmp(a.linkAngles, b.linkAngles);
}

void requireTablesBitEqual(const lf::bioemu2::SteeringTables& a, const lf::bioemu2::SteeringTables& b, const char* ctx) {
  check(a.ints == b.ints, ctx);
  check(a.floats.size() == b.floats.size(), ctx);
  for (const auto& [k, va] : a.floats) {
    auto it = b.floats.find(k);
    check(it != b.floats.end() && va.size() == it->second.size(), ctx);
    for (size_t i = 0; i < va.size(); ++i) check(bitEqF(va[i], it->second[i]), ctx);
  }
  check(a.doubles.size() == b.doubles.size(), ctx);
  for (const auto& [k, va] : a.doubles) {
    auto it = b.doubles.find(k);
    check(it != b.doubles.end() && va.size() == it->second.size(), ctx);
    for (size_t i = 0; i < va.size(); ++i) check(bitEqD(va[i], it->second[i]), ctx);
  }
}

void requireBoundsBitEqual(const lf::bioemu2::ComponentBounds& a, const lf::bioemu2::ComponentBounds& b, const char* ctx) {
  check(a.topo == b.topo, ctx);
  check(a.lower.size() == b.lower.size() && a.upper.size() == b.upper.size(), ctx);
  for (size_t i = 0; i < a.lower.size(); ++i) {
    check(a.lower[i].size() == b.lower[i].size() && a.upper[i].size() == b.upper[i].size(), ctx);
    for (size_t j = 0; j < a.lower[i].size(); ++j) {
      check(bitEqD(a.lower[i][j], b.lower[i][j]), ctx);
      check(bitEqD(a.upper[i][j], b.upper[i][j]), ctx);
    }
  }
}

std::string makeStereoYaml() {
  static const char* aas[20] = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
                                "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
  std::string y = "# stereo_chemistry synthetic test\r\nmonlib_residue:\r\n  bond_data:\r\n";
  for (int i = 0; i < 20; ++i) {
    y += "    " + std::string(aas[i]) + ":\n";
    y += "      'CA_N':\n      - 1.458\n      - 0.019\n";
    y += "      CA_C:\n      - 1.525\n      - 0.021\n";
    y += "      \"O_C\":\n      - 1.231\n      - 0.020\n";
    y += "      CB_CA:\n      - 1.530\n      - 0.020\n";
    y += "      CG_CB:\n      - 1.520\n      - 0.022\n";
    y += "      CD_CG:\n      - 1.520\n      - 0.022\n";
    y += "      CG_CD1:\n      - 1.390\n      - 0.020\n";
    y += "      CG_CD2:\n      - 1.390\n      - 0.020\n";
    y += "      SG_CB:\n      - 1.808\n      - 0.016\n";
    y += "      A_B_C_D:\n      - 1.500\n      - 0.050\n";
  }
  y += "    A:\n      O3'_C3':\n      - 1.425\n      - 0.020\n      P_OP1:\n      - 1.485\n      - 0.020\n";
  y += "    DA:\n      O3'_C3':\n      - 1.425\n      - 0.020\n";
  y += "  angle_data:\n";
  for (int i = 0; i < 20; ++i) {
    y += "    " + std::string(aas[i]) + ":\n";
    y += "      N_CA_C:\n      - 111.2\n      - 2.8\n";
    y += "      O_C_CA:\n      - 120.8\n      - 1.7\n";
    y += "      CB_CA_N:\n      - 110.5\n      - 1.7\n";
    y += "      C_CA_CB:\n      - 110.1\n      - 1.9\n";
    y += "      CA_CB_CG:\n      - 113.8\n      - 2.0\n";
    y += "      CA_CB_SG:\n      - 114.4\n      - 1.6\n";
  }
  y += "monlib_link:\n  bond_data:\n";
  y += "    PEPTIDE:\n      C_N:\n      - 1.329\n      - 0.014\n      SG_SG:\n      - 2.031\n      - 0.020\n";
  y += "    GLY:\n      C_N:\n      - 1.329\n      - 0.014\n";
  y += "    PRO_TRANS:\n      C_N:\n      - 1.341\n      - 0.016\n";
  y += "    PRO_CIS:\n      C_N:\n      - 1.338\n      - 0.018\n";
  y += "    NA:\n      O3'_P:\n      - 1.607\n      - 0.015\n";
  y += "  angle_data:\n";
  y += "    PEPTIDE:\n      CA_C_N:\n      - 116.2\n      - 2.0\n      O_C_N:\n      - 123.0\n      - 1.6\n      C_N_CA:\n      - 121.7\n      - 1.8\n";
  y += "    GLY:\n      CA_C_N:\n      - 116.2\n      - 2.0\n      O_C_N:\n      - 123.0\n      - 1.6\n      C_N_CA:\n      - 121.7\n      - 1.8\n";
  y += "    PRO_TRANS:\n      CA_C_N:\n      - 116.9\n      - 1.5\n      O_C_N:\n      - 122.0\n      - 1.4\n      C_N_CA:\n      - 122.6\n      - 5.0\n";
  y += "    NA:\n      C3'_O3'_P:\n      - 120.0\n      - 2.5\n      O3'_P_OP1:\n      - 108.0\n      - 2.0\n";
  return y;
}

lf::bioemu2::tier2::Comp makeLigandComp(int nAtoms, uint32_t seed, bool withDegenerate = false, bool withNaN = false) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  static const char* els[] = {"C", "N", "O", "S", "P", "F", "CL", "BR", "I", "SI", "SE", "B", "H", "ZN"};
  lf::bioemu2::tier2::Comp c;
  c.names.resize(nAtoms); c.element.resize(nAtoms); c.xyz.resize(nAtoms);
  c.chiral.assign(nAtoms, false); c.neighbours.resize(nAtoms);
  for (int i = 0; i < nAtoms; ++i) {
    c.names[i] = "A" + std::to_string(i + 1);
    c.element[i] = els[(i + seed) % 14];
    c.xyz[i] = {i * 1.15 + u(rng) * 0.4, std::sin(i * 0.7) * 2.3 + u(rng) * 0.4, std::cos(i * 0.7) * 2.3 + u(rng) * 0.4};
    if (i > 0) { c.bonds.push_back({i - 1, i, "SING", false, false}); c.neighbours[i - 1].push_back(i); c.neighbours[i].push_back(i - 1); }
    if (i >= 5 && (i % 5 == 0)) { c.bonds.push_back({i - 4, i, "SING", false, false}); c.neighbours[i - 4].push_back(i); c.neighbours[i].push_back(i - 4); }
  }
  if (withDegenerate && nAtoms >= 3) c.xyz[1] = c.xyz[0];
  if (withNaN && nAtoms >= 3) c.xyz[2][0] = std::numeric_limits<double>::quiet_NaN();
  return c;
}

lf::bioemu2::Features makeProteinFeatures(int nChains, int lenPerChain) {
  static const std::string aaStr = "ARNDCEQGHILKMFPSTWYV";
  lf::bioemu2::Job job;
  for (int c = 0; c < nChains; ++c) {
    lf::bioemu2::Chain ch; ch.kind = "protein"; ch.id = std::string(1, (char)('A' + c));
    ch.sequence.reserve(lenPerChain);
    for (int i = 0; i < lenPerChain; ++i) ch.sequence.push_back(aaStr[(i * 7 + c * 3) % 20]);
    job.chains.push_back(std::move(ch));
  }
  lf::bioemu2::CcdReader ccd = [](const std::string& code) -> std::string {
    auto& st = lf::standardComponentTexts(); auto it = st.find(code);
    return it != st.end() ? it->second : "";
  };
  return lf::bioemu2::featurise(job, ccd, "structure", nullptr, {}, 32);
}

void testAllParity() {
  using namespace lf::bioemu2;
  const double nanD = std::numeric_limits<double>::quiet_NaN();
  const float nanF = std::numeric_limits<float>::quiet_NaN();
  check(!bitEqD(-0.0, 0.0) && !bitEqF(-0.f, 0.f), "signed zero representations");
  check(!bitEqD(nanD, -nanD) && !bitEqF(nanF, -nanF), "NaN representations");

  // 1. parseStereoTables parity (normal, CRLF, quotes, 1-4 underscores, edge cases)
  const std::string yaml = makeStereoYaml();
  Stereo stFast = parseStereoTables(yaml);
  Stereo stRef = ref::parseStereoTables(yaml);
  requireStereoEqual(stFast, stRef, "parseStereoTables standard");
  for (const std::string& edge : {
           std::string(""),
           std::string("# only comments\n   \r\n"),
           std::string("monlib_residue:\n  bond_data:\n    ALA:\n      '\n      - 1.0\n      - 0.1\n      X:\n      - -0.0\n      - 1e-3\n      A_B_C_D_E:\n      - 2.0\n      - 0.5\n      " + std::string(70, 'A') + "_" + std::string(70, 'B') + ":\n      - 1.234567890123456\n      - 0.000000000000000000000000000000000000000000000000000000000000000001\n")}) {
    requireStereoEqual(parseStereoTables(edge), ref::parseStereoTables(edge), "parseStereoTables edge");
  }

  // 2. Empty Features parity
  {
    Features empty;
    empty.atoms = 0; empty.atomsPadded = 0;
    empty.ints["asym_id"] = {}; empty.ints["entity_id"] = {}; empty.ints["residue_index"] = {};
    requireTablesBitEqual(steeringTables(empty, stFast, nullptr), ref::steeringTables(empty, stRef, nullptr), "empty Features");
  }

  // 3. Rich multi-entity Features: protein (with GLY, PRO, CYS disulfide, X ordinaryX), RNA, DNA, ligand with chiral/stereo/planar
  {
    const std::string ligCif = R"CIF(data_LGX
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
LGX C1 C 0 R 0.000 0.000 0.000
LGX C2 C 0 N 1.500 0.000 0.000
LGX C3 C 0 N 2.200 1.200 0.000
LGX N1 N 0 N -0.500 1.200 0.500
LGX O1 O 0 N -0.500 -1.000 0.800
LGX CL1 CL 0 N -0.500 -0.200 -1.300
LGX C4 C 0 N 3.600 1.200 0.100
LGX F1 F 0 N 1.800 2.400 0.000
LGX BR1 BR 0 N 4.300 2.400 0.100
LGX SI1 SI 0 N 4.300 0.000 0.100
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
LGX C1 C2 SING N N
LGX C1 N1 SING N N
LGX C1 O1 SING N N
LGX C1 CL1 SING N N
LGX C2 C3 SING N N
LGX C3 C4 DOUB N E
LGX C3 F1 SING N N
LGX C4 BR1 SING N N
LGX C4 SI1 SING N N
)CIF";
    // ref::steeringTables also calls the optimized ligand parser. Check this
    // input against literal fields before comparing the two table builders.
    const auto parsed = tier2::component(ligCif);
    check(parsed.names == std::vector<std::string>{"C1","C2","C3","N1","O1","CL1","C4","F1","BR1","SI1"}, "component IDs");
    check(parsed.element == std::vector<std::string>{"C","C","C","N","O","CL","C","F","BR","SI"}, "component elements");
    check(parsed.chiral == std::vector<bool>{true,false,false,false,false,false,false,false,false,false}, "component chirality");
    const tier2::V3 xyz[] = {{0,0,0},{1.5,0,0},{2.2,1.2,0},{-0.5,1.2,0.5},{-0.5,-1,0.8},
                            {-0.5,-0.2,-1.3},{3.6,1.2,0.1},{1.8,2.4,0},{4.3,2.4,0.1},{4.3,0,0.1}};
    check(parsed.xyz.size() == 10, "component coordinate count");
    for (size_t i = 0; i < parsed.xyz.size(); ++i)
      for (int j = 0; j < 3; ++j) check(bitEqD(parsed.xyz[i][j], xyz[i][j]), "component ideal coordinates");
    const int edges[][2] = {{0,1},{0,3},{0,4},{0,5},{1,2},{2,6},{2,7},{6,8},{6,9}};
    check(parsed.bonds.size() == 9, "component bond count");
    for (size_t i = 0; i < parsed.bonds.size(); ++i) {
      const auto& b = parsed.bonds[i];
      check(b.a == edges[i][0] && b.b == edges[i][1] && b.order == (i == 5 ? "DOUB" : "SING") &&
            !b.aromatic && b.stereo == (i == 5), "component bond fields");
    }
    check(parsed.neighbours == std::vector<std::vector<int>>{{1,3,4,5},{0,2},{1,6,7},{0},{0},{0},{2,8,9},{2},{6},{6}},
          "component neighbour order");
    requireBoundsBitEqual(componentBounds(parsed), ref::componentBounds(parsed), "component ideal bounds");

    // One bad ideal coordinate switches *all* rows to model coordinates.
    // The final row with the same ID wins, and unknown endpoints are ignored.
    const auto alt = tier2::component(R"CIF(data_ALT
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
_chem_comp_atom.model_Cartn_z
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
A 9 8 7 3 -0.0 2
B 6 5 ? 6 4 5
A 3 2 1 9 7 8
loop_
_chem_comp_bond.atom_id_2
_chem_comp_bond.atom_id_1
B A
B NO_SUCH_ATOM
)CIF");
    check(alt.element == std::vector<std::string>{"C","C","C"} &&
          alt.chiral == std::vector<bool>{false,false,false}, "component defaults");
    check(alt.xyz == std::vector<tier2::V3>{{0,2,3},{4,5,6},{7,8,9}} && bitEqD(alt.xyz[0][0], -0.0),
          "component fallback and signed zero");
    check(alt.bonds.size() == 1 && alt.bonds[0].a == 2 && alt.bonds[0].b == 1 &&
          alt.bonds[0].order == "SING" && !alt.bonds[0].aromatic && !alt.bonds[0].stereo, "component fallback bonds");
    requireBoundsBitEqual(componentBounds(alt), ref::componentBounds(alt), "component fallback bounds");

    Job job;
    { Chain c; c.kind = "protein"; c.id = "A"; c.sequence = "ACGPXWYC"; job.chains.push_back(c); }
    { Chain c; c.kind = "protein"; c.id = "B"; c.sequence = "ACGPXWYC"; job.chains.push_back(c); }
    { Chain c; c.kind = "rna"; c.id = "C"; c.sequence = "ACGU"; job.chains.push_back(c); }
    { Chain c; c.kind = "dna"; c.id = "D"; c.sequence = "ACGT"; job.chains.push_back(c); }
    { Chain c; c.kind = "ligand"; c.id = "L"; c.ccdCodes = {"LGX"}; job.chains.push_back(c); }
    job.bonds.push_back({{"A", 2, "SG"}, {"A", 8, "SG"}});
    job.bonds.push_back({{"A", 2, "SG"}, {"B", 2, "SG"}});
    std::map<std::string, std::string> userCcd = {{"LGX", ligCif}};
    CcdReader ccd = [&](const std::string& code) -> std::string {
      if (code == "LGX") return ligCif;
      auto& st = lf::standardComponentTexts(); auto it = st.find(code);
      return it != st.end() ? it->second : "";
    };
    Features F = featurise(job, ccd, "structure", nullptr, {}, 32);

    // Check full Graph parity (populateSets=true) AND all nonbondedExclusions depths
    Graph gFast(F);
    ref::RefGraph gRef(F);
    check(gFast.bonds == gRef.bonds, "Graph.bonds");
    check(Graph::bondsOnly(F) == gRef.bonds, "physicality metadata bonds");
    check(gFast.bondSet == gRef.bondSet, "Graph.bondSet");
    check(gFast.labels == gRef.labels, "Graph.labels");
    check(gFast.residue == gRef.residue, "Graph.residue");
    check(gFast.mol == gRef.mol, "Graph.mol");
    check(gFast.ordinaryX == gRef.ordinaryX, "Graph.ordinaryX");
    check(gFast.neighbors == gRef.neighbors, "Graph.neighbors");
    check(gFast.neighborOrder == gRef.neighborOrder, "Graph.neighborOrder");
    check(gFast.angles == gRef.angles, "Graph.angles");
    check(gFast.peptideEdges == gRef.peptideEdges, "Graph.peptideEdges");
    for (int d : {-1, 0, 1, 2, 3, 4}) {
      check(gFast.nonbondedExclusions(d) == gRef.nonbondedExclusions(d), "nonbondedExclusions depth");
    }

    // Check steeringTables bit-exact parity!
    requireTablesBitEqual(steeringTables(F, stFast, &ccd, 10.0, &userCcd),
                          ref::steeringTables(F, stRef, &ccd, 10.0, &userCcd),
                          "rich multi-entity steeringTables");
  }

  // The first bucket in both lookups has an empty key. The following
  // residue on the explicit C-N edge also has an empty label.
  {
    Features f;
    f.names = {"U", "V", "W", "C", "N", "X"};
    f.atoms = f.atomsPadded = (int)f.names.size();
    f.labels.resize(f.atoms);
    f.residueIdx = {0, 0, 0, 0, 1, 1};
    f.atomAsym.assign(f.atoms, 0);
    f.molType.assign(f.atoms, PROTEIN);
    f.residueType.assign(f.atoms, 2);
    f.tokenIdxAtAtom = {0, 0, 0, 0, 1, 1};
    f.element.assign(f.atoms, 6);
    f.ints["asym_id"] = f.ints["entity_id"] = {0, 0};
    f.ints["residue_index"] = {0, 1};
    f.bondIndex = {{0, 1}, {1, 2}, {3, 4}, {4, 5}};
    Stereo t;
    t.bonds[""]["U_V"] = {1.25, 0.1};
    t.angles[""]["U_V_W"] = {111.0, 0.2};
    t.linkBonds["PEPTIDE"]["C_N"] = {1.5, 0.3};
    t.linkAngles["PEPTIDE"]["C_N_X"] = {112.0, 0.4};
    requireTablesBitEqual(steeringTables(f, t, nullptr), ref::steeringTables(f, t, nullptr), "empty label");
  }

  // 4. Synthetic edge cases: duplicate atom names, >32 atoms in a residue, D-amino acid, self-loop bond, long atom names (>64 chars)
  {
    Features F;
    // Residue 0: ALA with duplicate "CA" atom name (keeps last index) + 35 atoms (>32 triggers unordered_map path)
    const int n0 = 35;
    for (int i = 0; i < n0; ++i) {
      F.names.push_back(i == 0 ? "N" : i == 1 ? "CA" : i == 2 ? "C" : i == 3 ? "O" : i == 4 ? "CB" : i == 5 ? "CA" : ("X" + std::to_string(i)));
      F.labels.push_back("ALA");
      F.residueIdx.push_back(0);
      F.atomAsym.push_back(0);
      F.molType.push_back(PROTEIN);
      F.residueType.push_back(2);
      F.tokenIdxAtAtom.push_back(0);
      F.element.push_back(6);
    }
    // Residue 1: D-amino acid DAL with long atom names (>64 chars to exercise keyOvf)
    const std::string longA(40, 'A'), longB(40, 'B');
    for (const std::string& nm : {std::string("N"), std::string("CA"), std::string("C"), longA, longB}) {
      F.names.push_back(nm);
      F.labels.push_back("DAL");
      F.residueIdx.push_back(1);
      F.atomAsym.push_back(0);
      F.molType.push_back(PROTEIN);
      F.residueType.push_back(2);
      F.tokenIdxAtAtom.push_back(1);
      F.element.push_back(6);
    }
    F.atoms = (int)F.names.size();
    F.atomsPadded = F.atoms + 4;
    F.ints["asym_id"] = {0, 0};
    F.ints["entity_id"] = {0, 0};
    F.ints["residue_index"] = {0, 1};
    // Add explicit bonds including self-loop, duplicate, and long-name edges
    F.bondIndex.push_back({n0 + 1, n0 + 3});
    F.bondIndex.push_back({n0 + 1, n0 + 4});
    F.bondIndex.push_back({n0 + 3, n0 + 4});
    F.bondIndex.push_back({n0 + 3, n0 + 3}); // self-loop
    F.bondIndex.push_back({n0 + 4, n0 + 3}); // duplicate reversed

    Graph gFast(F);
    ref::RefGraph gRef(F);
    check(gFast.bonds == gRef.bonds, "edge Graph.bonds");
    check(gFast.angles == gRef.angles, "edge Graph.angles");
    check(gFast.nonbondedExclusions(3) == gRef.nonbondedExclusions(3), "edge nonbondedExclusions");
    requireTablesBitEqual(steeringTables(F, stFast, nullptr), ref::steeringTables(F, stRef, nullptr), "edge steeringTables");
  }

  // 5. componentBounds parity: n=0, 1, 2, degenerate (d=0 -> l<0), NaN coords, and 15 randomized fuzz graphs
  {
    for (int n : {0, 1, 2, 6, 15, 30}) {
      auto comp = makeLigandComp(n, 100 + (uint32_t)n);
      requireBoundsBitEqual(componentBounds(comp), ref::componentBounds(comp), "componentBounds normal");
    }
    auto deg = makeLigandComp(12, 777, /*withDegenerate=*/true, /*withNaN=*/false);
    requireBoundsBitEqual(componentBounds(deg), ref::componentBounds(deg), "componentBounds degenerate d=0");
    auto nanC = makeLigandComp(10, 888, /*withDegenerate=*/false, /*withNaN=*/true);
    requireBoundsBitEqual(componentBounds(nanC), ref::componentBounds(nanC), "componentBounds NaN");
    {
      auto huge = makeLigandComp(10, 901);
      huge.xyz[0] = {-0.0, -0.0, -0.0};
      huge.xyz[1] = {2000.0, 0.0, 0.0};
      requireBoundsBitEqual(componentBounds(huge), ref::componentBounds(huge), "componentBounds d=2000/-0.0");
      huge.xyz[3][1] = std::numeric_limits<double>::infinity();
      requireBoundsBitEqual(componentBounds(huge), ref::componentBounds(huge), "componentBounds +Inf");
    }
    for (uint32_t seed = 1; seed <= 15; ++seed) {
      auto comp = makeLigandComp(8 + (int)(seed % 18), seed * 37);
      requireBoundsBitEqual(componentBounds(comp), ref::componentBounds(comp), "componentBounds fuzz");
    }
  }

  // 6. Larger realistic protein parity (L=200)
  {
    Features F = makeProteinFeatures(2, 100);
    requireTablesBitEqual(steeringTables(F, stFast, nullptr), ref::steeringTables(F, stRef, nullptr), "L=200 protein parity");
  }

  // A large row with smaller and larger neighbours, a self edge,
  // duplicates in both directions, and one isolated atom.
  {
    Features f;
    const int n = 41, centre = 18;
    f.names.assign(n, "Z"); f.labels.assign(n, "UNK");
    f.residueIdx.assign(n, 0); f.atomAsym.assign(n, 0);
    f.molType.assign(n, NONPOLYMER); f.residueType.assign(n, 0);
    f.tokenIdxAtAtom.assign(n, 0);
    for (int i = n - 2; i >= 0; --i) {
      f.bondIndex.emplace_back(centre, i);
      f.bondIndex.emplace_back(i, centre);
    }
    ref::RefGraph old(f);
    Graph g(f, false);
    check(g.angles == old.angles, "sorted high-degree row");
    check(g.nonbondedExclusions() == old.nonbondedExclusions(), "high-degree exclusions");
    for (int end : {-1, n}) {
      f.bondIndex.emplace_back(centre, end);
      bool rejected = false;
      try { (void)Graph(f, false); } catch (const std::runtime_error&) { rejected = true; }
      check(rejected, "invalid bond endpoint");
      f.bondIndex.pop_back();
    }
  }

  // 7. Error-path parity: bonded pair key int32 overflow
  {
    // 32768 * 65536 + 32769 exceeds INT32_MAX with only 65536 padded atoms.
    Features Fov;
    const int A = 32770;
    Fov.names.assign(A, "C"); Fov.labels.assign(A, "UNK"); Fov.residueIdx.assign(A, 0); Fov.atomAsym.assign(A, 0);
    Fov.molType.assign(A, NONPOLYMER); Fov.residueType.assign(A, 0); Fov.tokenIdxAtAtom.assign(A, 0); Fov.element.assign(A, 6);
    Fov.atoms = A; Fov.atomsPadded = 65536;
    Fov.ints["asym_id"] = {0}; Fov.ints["entity_id"] = {0}; Fov.ints["residue_index"] = {0};
    Fov.bondIndex = {{32768, 32769}};
    std::string eFast, eRef;
    try { (void)steeringTables(Fov, stFast, nullptr); } catch (const std::exception& e) { eFast = e.what(); }
    try { (void)ref::steeringTables(Fov, stRef, nullptr); } catch (const std::exception& e) { eRef = e.what(); }
    check(!eFast.empty() && eFast == eRef, "int32 key overflow error parity");
  }
}

void runBench() {
  using namespace lf::bioemu2;
  const std::string yaml = makeStereoYaml();
  const Stereo st = parseStereoTables(yaml);

  std::printf("\n=== ABBA Benchmark: featurise/bioemu2_steering.h ===\n");
  // ABBA helper: run A, B, B, A and report medians
  auto abba = [](const char* name, int reps, auto fnRef, auto fnOpt) {
    double tR[2], tO[2];
    double sink = 0.0;
    auto run = [&](auto&& fn) {
      auto t0 = Clock::now();
      for (int r = 0; r < reps; ++r) sink += fn();
      return elapsedMs(t0, Clock::now()) / reps;
    };
    tR[0] = run(fnRef);
    tO[0] = run(fnOpt);
    tO[1] = run(fnOpt);
    tR[1] = run(fnRef);
    const double rMs = 0.5 * (tR[0] + tR[1]), oMs = 0.5 * (tO[0] + tO[1]);
    std::printf("  %-38s  ref=%7.3f ms  opt=%7.3f ms  speedup=%5.2fx  (sink=%.1f)\n",
                name, rMs, oMs, rMs / oMs, sink);
  };

  for (int L : {500, 1000, 2000}) {
    Features F = makeProteinFeatures(2, L / 2);
    // Warm up static tables once
    (void)steeringTables(F, st, nullptr);
    char label[64];
    std::snprintf(label, sizeof(label), "metadata bonds L=%d", L);
    abba(label, L <= 1000 ? 6 : 3,
         [&] { return (double)Graph(F).bonds.size(); },
         [&] { return (double)Graph::bondsOnly(F).size(); });
    std::snprintf(label, sizeof(label), "steeringTables L=%d (%d atoms)", L, F.atoms);
    abba(label, L <= 1000 ? 6 : 3,
         [&] { return (double)ref::steeringTables(F, st, nullptr).ints["bond_index"].size(); },
         [&] { return (double)steeringTables(F, st, nullptr).ints["bond_index"].size(); });
  }

  for (int N : {50, 100, 150, 200}) {
    auto comp = makeLigandComp(N, 42);
    char label[64];
    std::snprintf(label, sizeof(label), "componentBounds N=%d atoms", N);
    abba(label, N <= 100 ? 12 : 4,
         [&] { return ref::componentBounds(comp).upper[0][N - 1]; },
         [&] { return componentBounds(comp).upper[0][N - 1]; });
  }
}

}  // namespace

int main(int argc, char** argv) {
  testAllParity();
  std::printf("bioemu2_steering_perf_parity_test: ALL PARITY & EDGE-CASE CHECKS PASSED (DIFFS=0)\n");
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) runBench();
  }
  return 0;
}
