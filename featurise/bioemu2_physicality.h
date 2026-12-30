// BioEmu2 @7846769's physicality report, matching LocalFold's
// shared/bioemu2/physicality.js. No coordinates are changed or samples removed.
#pragma once
#include <array>
#include <cstring>
#include <string_view>
#include <type_traits>
#include "bioemu2_steering.h"
#include "input_files.h"

namespace lf::bioemu2::physicality {
using namespace lf::input;
using Pair = std::pair<int, int>;
using Window = std::pair<double, double>;
using Point = std::array<double, 3>;

inline Pair pair(int a, int b) { return std::minmax(a, b); }
inline std::pair<std::string, std::string> pair(std::string a, std::string b) { return std::minmax(a, b); }

inline const std::array<std::string_view, 20>& standards() {
  static constexpr std::array<std::string_view, 20> names = {
      "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  return names;
}
inline int standardIndex(std::string_view name) {
  const auto& s = standards();
  auto it = std::lower_bound(s.begin(), s.end(), name);
  return (it != s.end() && *it == name) ? (int)(it - s.begin()) : -1;
}
inline bool standard(std::string_view name) { return standardIndex(name) >= 0; }
inline bool isBackboneAtom(std::string_view s) { return s == "N" || s == "CA" || s == "C" || s == "O"; }
inline bool isLigandName(std::string_view s) {
  return s == "LIG" || (s.size() == 3 && s[0] == 'L' && s[1] == '0' && s[2] >= '1' && s[2] <= '9');
}

struct Reference {
  std::vector<std::string> atoms;
  std::vector<std::pair<std::string, std::string>> side;
  bool hasAtom(std::string_view name) const {
    auto it = std::lower_bound(atoms.begin(), atoms.end(), name);
    return it != atoms.end() && *it == name;
  }
};
inline const std::array<Reference, 20>& references() {
  static const auto refs = [] {
    std::array<Reference, 20> out;
    const auto& names = standards();
    for (size_t i = 0; i < names.size(); ++i) {
      const auto c = parseCcdComponent(standardComponentTexts().at(std::string(names[i])));
      auto& r = out[i];
      for (const auto& a : c.atoms) if (a.element != 1 && a.name != "OXT") r.atoms.push_back(a.name);
      std::sort(r.atoms.begin(), r.atoms.end());
      r.atoms.erase(std::unique(r.atoms.begin(), r.atoms.end()), r.atoms.end());
      for (const auto& b : c.bonds) {
        const auto& a = c.atoms.at(b.from).name;
        const auto& d = c.atoms.at(b.to).name;
        auto key = pair(a, d);
        if (r.hasAtom(a) && r.hasAtom(d) && key != pair("N", "CA") && key != pair("CA", "C") && key != pair("C", "O"))
          r.side.push_back(std::move(key));
      }
      std::sort(r.side.begin(), r.side.end());
      r.side.erase(std::unique(r.side.begin(), r.side.end()), r.side.end());
    }
    return out;
  }();
  return refs;
}

template <class T> inline Json list(const std::vector<T>& values) {
  Json out = array();
  out.a.reserve(values.size());
  for (const auto& v : values) {
    if constexpr (std::is_same_v<T, std::string>) out.a.push_back(value(v));
    else out.a.push_back(number(v));
  }
  return out;
}
inline Json pairs(const std::vector<Pair>& values) {
  Json out = array();
  out.a.reserve(values.size());
  for (auto [a, b] : values) { Json row = array(); row.a = {number(a), number(b)}; out.a.push_back(std::move(row)); }
  return out;
}

// Save the exact consumed topology before GPU execution, including atoms a
// predictor might omit. Coordinates are joined to these identities afterward.
template <class Numbering> inline Json metadata(const Features& f, const Job& job, Numbering numbering) {
  Json out = object();
  field(out, "names") = list(f.names);
  field(out, "labels") = list(f.labels);
  field(out, "residueIdx") = list(f.residueIdx);
  field(out, "atomAsym") = list(f.atomAsym);
  field(out, "element") = list(f.element);
  std::vector<int> positions;
  positions.reserve(f.atomKeys.size());
  for (size_t i = 0; i < f.atomKeys.size(); ++i) positions.push_back(modelPosition(f, i));
  if (positions != f.residueIdx) field(out, "modelResidueIdx") = list(positions);
  field(out, "bonds") = pairs(Graph::bondsOnly(f));
  Json keys = array();
  keys.a.reserve(f.atomKeys.size());
  std::map<std::tuple<std::string, int, std::string>, int> index;
  for (size_t i = 0; i < f.atomKeys.size(); ++i) {
    const auto& [chain, residue, atom] = f.atomKeys[i];
    index[f.atomKeys[i]] = (int)i;
    Json row = array();
    row.a = {value(chain), number(numbering(chain, residue)), value(atom)};
    keys.a.push_back(std::move(row));
  }
  field(out, "atomKeys") = std::move(keys);
  std::vector<Pair> declared;
  const auto rings = ringBonds(job);   // (a cyclic chain's head-to-tail bond is one more: the featuriser declared it)
  for (const auto* edges : {&job.bonds, &job.coordination, &rings})  // (every declared bond, as colabfold-jax reads bonded_atom_pairs)
    for (const auto& [a, b] : *edges) declared.push_back({index.at({a.chain, a.residue, a.atom}), index.at({b.chain, b.residue, b.atom})});
  field(out, "declared") = pairs(declared);
  return out;
}

struct Protein {
  std::vector<int> idx, res, chain, resOf, position;
  std::vector<std::string> names, labels, elements;
  std::vector<Pair> spans, bonds, declared;
  std::vector<uint8_t> isLigand, hasBackbone, atomIsLigand;
  std::vector<int8_t> stdIdx, atomStdIdx;

  explicit Protein(const Json& data) {
    auto requireArray = [&](const char* key) -> const std::vector<Json>& {
      const auto* node = data.get(key);
      if (!node || !node->isArray()) throw std::runtime_error(std::string("Missing physicality ") + key);
      return node->a;
    };
    const auto& all = requireArray("names");
    const size_t nAll = all.size();
    auto requireSameLength = [&](const char* key) -> const std::vector<Json>& {
      const auto& arr = requireArray(key);
      if (arr.size() != nAll) throw std::runtime_error(std::string("Invalid physicality ") + key + " length");
      return arr;
    };
    const auto& allAsym = requireSameLength("atomAsym");
    const auto& allRes = requireSameLength("residueIdx");
    const auto& allLabels = requireSameLength("labels");
    const auto& allElem = requireSameLength("element");
    const auto* model = data.get("modelResidueIdx");
    if (model && (!model->isArray() || model->a.size() != nAll))
      throw std::runtime_error("Invalid physicality model residue positions");
    std::map<int, std::set<int>> chains;
    std::set<int> hasStandard;
    for (size_t i = 0; i < nAll; ++i) {
      if (!all[i].isString()) throw std::runtime_error("physicality atom name must be a string");
      int c = integer(allAsym[i], "physicality chain");
      chains[c].insert(integer(allRes[i], "physicality residue", INT32_MIN));
      if (!allLabels[i].isString()) throw std::runtime_error("physicality residue label must be a string");
      if (standard(allLabels[i].s)) hasStandard.insert(c);
    }
    std::vector<int> where(nAll, -1);
    const auto& syms = elementSymbols();
    idx.reserve(nAll); names.reserve(nAll); labels.reserve(nAll);
    res.reserve(nAll); chain.reserve(nAll); position.reserve(nAll); elements.reserve(nAll);
    for (size_t i = 0; i < nAll; ++i) {
      int c = (int)allAsym[i].n;
      if (chains[c].size() < 2 || !hasStandard.count(c)) continue;
      where[i] = (int)idx.size();
      idx.push_back((int)i);
      names.push_back(all[i].s);
      labels.push_back(allLabels[i].s);
      res.push_back((int)allRes[i].n);
      chain.push_back(c);
      position.push_back(model ? integer(model->a[i], "physicality model residue", INT32_MIN) : res.back());
      int z = integer(allElem[i], "physicality element");
      if (z < 0 || (size_t)z > syms.size()) throw std::runtime_error("Invalid physicality element");
      elements.push_back(z ? syms[z - 1] : "X");
    }
    auto readEdges = [&](const char* key) {
      const auto& rows = requireArray(key);
      std::vector<Pair> out;
      out.reserve(rows.size());
      for (const auto& row : rows) {
        if (!row.isArray() || row.a.size() != 2) throw std::runtime_error("Invalid physicality edge");
        int a = integer(row.a[0], "physicality atom"), b = integer(row.a[1], "physicality atom");
        if ((size_t)a >= nAll || (size_t)b >= nAll) throw std::runtime_error("Physicality edge outside topology");
        if (where[a] >= 0 && where[b] >= 0) out.push_back(pair(where[a], where[b]));
      }
      std::sort(out.begin(), out.end());
      out.erase(std::unique(out.begin(), out.end()), out.end());
      return out;
    };
    bonds = readEdges("bonds");
    declared = readEdges("declared");
    const int n = (int)idx.size();
    for (int lo = 0, k = 1; k <= n; ++k)
      if (k == n || res[k] != res[lo] || chain[k] != chain[lo]) { spans.push_back({lo, k}); lo = k; }
    resOf.resize(n);
    for (size_t k = 0; k < spans.size(); ++k)
      for (int a = spans[k].first; a < spans[k].second; ++a) resOf[a] = (int)k;
    std::vector<uint8_t> bbMask(spans.size(), 0);
    auto isNamePair = [](std::string_view a, std::string_view b, std::string_view x, std::string_view y) {
      return (a == x && b == y) || (a == y && b == x);
    };
    for (auto [a, b] : bonds) {
      if (resOf[a] != resOf[b]) continue;
      uint8_t& m = bbMask[resOf[a]];
      if (isNamePair(names[a], names[b], "N", "CA")) m |= 1;
      else if (isNamePair(names[a], names[b], "CA", "C")) m |= 2;
      else if (isNamePair(names[a], names[b], "C", "O")) m |= 4;
    }
    isLigand.assign(spans.size(), 0);
    hasBackbone.assign(spans.size(), 0);
    stdIdx.assign(spans.size(), -1);
    atomIsLigand.assign(n, 0);
    atomStdIdx.assign(n, -1);
    for (size_t k = 0; k < spans.size(); ++k) {
      const auto [lo, hi] = spans[k];
      const std::string& lbl = labels[lo];
      const int8_t si = (int8_t)standardIndex(lbl);
      const uint8_t lig = isLigandName(lbl) ? 1 : 0;
      stdIdx[k] = si;
      isLigand[k] = lig;
      hasBackbone[k] = (si >= 0 || bbMask[k] == 7) ? 1 : 0;
      for (int a = lo; a < hi; ++a) {
        if (labels[a] == lbl) { atomStdIdx[a] = si; atomIsLigand[a] = lig; }
        else { atomStdIdx[a] = (int8_t)standardIndex(labels[a]); atomIsLigand[a] = isLigandName(labels[a]) ? 1 : 0; }
      }
    }
  }
};

inline Window window(const Protein& p, int a, int b) {
  std::string_view ea = p.elements[a], eb = p.elements[b];
  if (ea > eb) std::swap(ea, eb);
  if (ea == "S" && eb == "S") return {1.8, 2.25};
  if (ea == "C") {
    if (eb == "C") return {1.1, 1.8};
    if (eb == "N") return {1.1, 1.7};
    if (eb == "O") return {1.0, 1.6};
    if (eb == "S") return {1.55, 2.1};
    if (eb == "SE") return {1.7, 2.25};
  }
  return {1.0, 1.9};
}
inline int maxValence(std::string_view el) {
  if (el.size() == 1) {
    if (el[0] == 'O') return 2;
    if (el[0] == 'S') return 6;
    if (el[0] == 'P') return 5;
  }
  return 4;
}

using Stats = std::map<std::string, int>;

inline Stats topology(const Protein& p) {
  struct EdgeKey {
    int r1; std::string_view a1; int r2; std::string_view a2;
    bool operator<(const EdgeKey& o) const {
      return std::tie(r1, a1, r2, a2) < std::tie(o.r1, o.a1, o.r2, o.a2);
    }
    bool operator==(const EdgeKey& o) const {
      return r1 == o.r1 && a1 == o.a1 && r2 == o.r2 && a2 == o.a2;
    }
  };
  auto makeEdge = [](int r1, std::string_view a1, int r2, std::string_view a2) -> EdgeKey {
    return (r1 > r2 || (r1 == r2 && a1 > a2)) ? EdgeKey{r2, a2, r1, a1} : EdgeKey{r1, a1, r2, a2};
  };
  int duplicates = 0, mismatch = 0;
  std::vector<EdgeKey> expected, current;
  expected.reserve(p.bonds.size() + p.declared.size() + 32);
  current.reserve(p.bonds.size());
  std::vector<std::string_view> have;
  have.reserve(24);
  std::map<int, int> previous;
  const auto& refs = references();
  for (size_t k = 0; k < p.spans.size(); ++k) {
    auto [lo, hi] = p.spans[k];
    int c = p.chain[lo];
    if (p.isLigand[k]) { previous.erase(c); continue; }
    have.clear();
    for (int a = lo; a < hi; ++a) have.push_back(p.names[a]);
    std::sort(have.begin(), have.end());
    have.erase(std::unique(have.begin(), have.end()), have.end());
    duplicates += (int)have.size() != hi - lo;
    const int si = p.stdIdx[k];
    if (si >= 0) {
      const auto& refAtoms = refs[si].atoms;
      bool eq = have.size() == refAtoms.size();
      for (size_t i = 0; eq && i < have.size(); ++i) eq = (have[i] == refAtoms[i]);
      mismatch += !eq;
    }
    if (p.hasBackbone[k]) {
      const int rk = (int)k;
      expected.push_back(makeEdge(rk, "N", rk, "CA"));
      expected.push_back(makeEdge(rk, "CA", rk, "C"));
      expected.push_back(makeEdge(rk, "C", rk, "O"));
      if (si >= 0)
        for (const auto& [a, b] : refs[si].side) expected.push_back(makeEdge(rk, a, rk, b));
      auto pit = previous.find(c);
      if (pit != previous.end() && p.position[lo] == p.position[p.spans[pit->second].first] + 1LL)
        expected.push_back(makeEdge(pit->second, "C", rk, "N"));
      previous[c] = rk;
    } else previous.erase(c);
  }
  for (auto [a, b] : p.declared)
    if (p.atomStdIdx[a] >= 0 && p.atomStdIdx[b] >= 0)
      expected.push_back(makeEdge(p.resOf[a], p.names[a], p.resOf[b], p.names[b]));
  std::sort(expected.begin(), expected.end());
  expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
  for (auto [a, b] : p.bonds) {
    const int ra = p.resOf[a], rb = p.resOf[b];
    EdgeKey edge = makeEdge(ra, p.names[a], rb, p.names[b]);
    if ((p.atomStdIdx[a] >= 0 && p.atomStdIdx[b] >= 0 && !p.atomIsLigand[a] && !p.atomIsLigand[b]) ||
        std::binary_search(expected.begin(), expected.end(), edge))
      current.push_back(edge);
  }
  std::sort(current.begin(), current.end());
  current.erase(std::unique(current.begin(), current.end()), current.end());
  int different = 0;
  size_t i = 0, j = 0;
  while (i < expected.size() && j < current.size()) {
    if (expected[i] == current[j]) { ++i; ++j; }
    else if (expected[i] < current[j]) { ++different; ++i; }
    else { ++different; ++j; }
  }
  different += (int)(expected.size() - i) + (int)(current.size() - j);
  return {{"duplicate_atoms", duplicates}, {"atoms_mismatch", mismatch}, {"bonds_mismatch", different}};
}

inline double distance2(const std::vector<Point>& c, int a, int b) {
  const double dx = c[a][0] - c[b][0], dy = c[a][1] - c[b][1], dz = c[a][2] - c[b][2];
  return dx * dx + dy * dy + dz * dz;
}

inline Stats geometry(const Protein& p, const std::vector<Point>& c) {
  int badBackbone = 0, badSidechain = 0, badSulfur = 0, withinClashes = 0, valenceExceeded = 0;
  int isolatedAtoms = 0, sameChainClashes = 0, crossChainClashes = 0, nonFinite = 0;
  auto makeStats = [&]() -> Stats {
    return {{"bad_bonds_backbone", badBackbone}, {"bad_bonds_sidechain", badSidechain},
            {"bad_bonds_sulfur", badSulfur}, {"within_residue_clashes", withinClashes},
            {"valence_exceeded", valenceExceeded}, {"isolated_atoms", isolatedAtoms},
            {"same_chain_residue_clashes", sameChainClashes},
            {"cross_chain_residue_clashes", crossChainClashes}, {"non_finite_atoms", nonFinite}};
  };
  for (const auto& xyz : c)
    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) ++nonFinite;
  if (nonFinite) return makeStats();

  auto outside = [&](int a, int b, Window w) {
    double d = std::sqrt(distance2(c, a, b));
    return d < w.first || d > w.second;
  };
  const auto& refs = references();
  std::vector<uint8_t> bad(p.spans.size(), 0);
  std::vector<Pair> covered;
  covered.reserve(p.bonds.size());
  std::map<int, int> previous;
  std::vector<std::pair<std::string_view, int>> by;
  by.reserve(24);
  auto findBy = [&](std::string_view name) -> int {
    for (const auto& kv : by) if (kv.first == name) return kv.second;
    return -1;
  };
  static constexpr std::array<std::tuple<std::string_view, std::string_view, Window>, 4> mainBonds = {{
      {"N", "CA", {1.25, 1.70}}, {"CA", "C", {1.35, 1.70}}, {"C", "O", {0.95, 1.5}}, {"C", "OXT", {0.95, 1.5}}}};

  for (size_t k = 0; k < p.spans.size(); ++k) {
    auto [lo, hi] = p.spans[k];
    int ch = p.chain[lo];
    if (p.isLigand[k]) { previous.erase(ch); continue; }
    by.clear();
    for (int a = lo; a < hi; ++a) {
      std::string_view nm = p.names[a];
      bool found = false;
      for (auto& kv : by) if (kv.first == nm) { kv.second = a; found = true; break; }
      if (!found) by.push_back({nm, a});
    }
    const int si = p.stdIdx[k];
    if (si >= 0) {
      bad[k] = ((int)by.size() != hi - lo) ? 1 : 0;
      for (const auto& name : refs[si].atoms)
        if (!isBackboneAtom(name) && findBy(name) < 0) bad[k] = 1;
    }
    if (p.hasBackbone[k]) {
      auto add = [&](int a, int b, Window w) { badBackbone += outside(a, b, w); covered.push_back(pair(a, b)); };
      for (const auto& [na, nb, w] : mainBonds) {
        int ia = findBy(na), ib = findBy(nb);
        if (ia >= 0 && ib >= 0) add(ia, ib, w);
      }
      int iN = findBy("N"), iC = findBy("C");
      auto pit = previous.find(ch);
      if (pit != previous.end() && iN >= 0 && p.position[lo] == p.position[pit->second] + 1LL)
        add(pit->second, iN, {1.05, 1.65});
      if (iC >= 0) previous[ch] = iC;
      else previous.erase(ch);
    } else previous.erase(ch);
    if (si < 0) continue;
    for (const auto& [na, nb] : refs[si].side) {
      int ia = findBy(na), ib = findBy(nb);
      if (ia >= 0 && ib >= 0) {
        if (!bad[k] && outside(ia, ib, window(p, ia, ib))) bad[k] = 1;
        covered.push_back(pair(ia, ib));
      }
    }
    for (size_t i = 0; !bad[k] && i < by.size(); ++i)
      for (size_t j = i + 1; j < by.size(); ++j)
        if (distance2(c, by[i].second, by[j].second) < 0.25) { bad[k] = 1; break; }
  }

  std::sort(covered.begin(), covered.end());
  for (auto [a, b] : p.bonds) {
    if (p.elements[a] == "S" && p.elements[b] == "S") badSulfur += outside(a, b, {1.8, 2.25});
    if (p.isLigand[p.resOf[a]] || p.isLigand[p.resOf[b]] || std::binary_search(covered.begin(), covered.end(), Pair{a, b}))
      continue;
    if (outside(a, b, window(p, a, b))) bad[p.resOf[a]] = bad[p.resOf[b]] = 1;
  }
  for (size_t k = 0; k < p.spans.size(); ++k) if (!p.isLigand[k]) badSidechain += bad[k];

  const int n = (int)c.size();
  std::vector<int> bondOff(n + 1, 0);
  for (auto [a, b] : p.bonds) ++bondOff[a + 1];
  for (int i = 0; i < n; ++i) bondOff[i + 1] += bondOff[i];
  std::vector<int> bondNbr(bondOff[n]);
  {
    std::vector<int> cur(bondOff.begin(), bondOff.begin() + n);
    for (auto [a, b] : p.bonds) bondNbr[cur[a]++] = b;
  }
  auto isBonded = [&](int a, int b) {
    for (int i = bondOff[a], e = bondOff[a + 1]; i < e; ++i) if (bondNbr[i] == b) return true;
    return false;
  };

  std::vector<uint8_t> protein(n), eligible(n), cys(n);
  std::vector<int> inferred(n, 0), neighbors(n, 0), partners(n, 0), cysAtoms;
  for (int a = 0; a < n; ++a) {
    const int si = p.atomStdIdx[a];
    protein[a] = !p.atomIsLigand[a];
    eligible[a] = protein[a] && !isBackboneAtom(p.names[a]) && p.names[a] != "OXT" &&
                  (si < 0 || refs[si].hasAtom(p.names[a]));
    cys[a] = (p.labels[a] == "CYS" && p.names[a] == "SG" && p.elements[a] == "S") ? 1 : 0;
    if (cys[a]) cysAtoms.push_back(a);
  }

  // Open-addressed cell list with intrusive linked lists (zero per-cell heap allocations).
  struct Cell {
    double x, y, z;
    bool operator==(const Cell& o) const { return x == o.x && y == o.y && z == o.z; }
  };
  auto normZero = [](double v) { return v == 0.0 ? 0.0 : v; };
  auto hashCell = [](const Cell& k) -> size_t {
    uint64_t a, b, d;
    std::memcpy(&a, &k.x, 8); std::memcpy(&b, &k.y, 8); std::memcpy(&d, &k.z, 8);
    uint64_t h = a * 0x9e3779b97f4a7c15ULL ^ (b * 0xbf58476d1ce4e5b9ULL) ^ (d * 0x94d049bb133111ebULL);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
    return (size_t)h;
  };
  size_t cap = 16;
  while (cap < (size_t)n * 4) cap <<= 1;
  const size_t mask = cap - 1;
  struct Slot { Cell key; int head = -1; uint8_t used = 0; };
  std::vector<Slot> table(cap);
  std::vector<Cell> atomCell(n);
  std::vector<int> nextAtom(n, -1);
  for (int a = 0; a < n; ++a) {
    Cell cell{normZero(std::floor(c[a][0] / 2.25)), normZero(std::floor(c[a][1] / 2.25)),
              normZero(std::floor(c[a][2] / 2.25))};
    atomCell[a] = cell;
    size_t s = hashCell(cell) & mask;
    while (table[s].used && !(table[s].key == cell)) s = (s + 1) & mask;
    if (!table[s].used) { table[s].key = cell; table[s].used = 1; }
    nextAtom[a] = table[s].head;
    table[s].head = a;
  }
  auto visitFrom = [&](int a, auto&& fn) {
    const Cell& at = atomCell[a];
    double xs[3], ys[3], zs[3];
    int nx = 0, ny = 0, nz = 0;
    for (int d = -1; d <= 1; ++d) {
      double vx = normZero(at.x + d), vy = normZero(at.y + d), vz = normZero(at.z + d);
      if (!nx || vx != xs[nx - 1]) xs[nx++] = vx;
      if (!ny || vy != ys[ny - 1]) ys[ny++] = vy;
      if (!nz || vz != zs[nz - 1]) zs[nz++] = vz;
    }
    for (int ix = 0; ix < nx; ++ix)
      for (int iy = 0; iy < ny; ++iy)
        for (int iz = 0; iz < nz; ++iz) {
          Cell near{xs[ix], ys[iy], zs[iz]};
          size_t s = hashCell(near) & mask;
          while (table[s].used && !(table[s].key == near)) s = (s + 1) & mask;
          if (!table[s].used) continue;
          for (int b = table[s].head; b != -1; b = nextAtom[b])
            if (b > a) { double d = distance2(c, a, b); if (d <= 2.25 * 2.25) fn(a, b, d); }
        }
  };

  for (int a : cysAtoms) {
    visitFrom(a, [&](int u, int v, double d) {
      if (cys[v] && p.resOf[u] != p.resOf[v] && d >= 1.8 * 1.8) { ++partners[u]; ++partners[v]; }
    });
  }
  for (int a = 0; a < n; ++a) {
    visitFrom(a, [&](int u, int v, double d) {
      const bool bond = isBonded(u, v), pp = protein[u] && protein[v];
      if (pp && d < 1.0) ++withinClashes;
      if (pp && d <= 1.9 * 1.9) { ++inferred[u]; ++inferred[v]; }
      if (pp) {
        const double maxNeighbor = bond ? std::max(2.0, window(p, u, v).second) : 2.0;
        if (d <= maxNeighbor * maxNeighbor) { ++neighbors[u]; ++neighbors[v]; }
      }
      bool clash = d < 4.0;
      if (clash && cys[u] && cys[v] && p.resOf[u] != p.resOf[v] && d >= 1.8 * 1.8 && partners[u] == 1 && partners[v] == 1)
        clash = false;
      if (p.resOf[u] != p.resOf[v] && !bond && clash) {
        if (p.chain[u] == p.chain[v]) { if (eligible[u] && eligible[v]) ++sameChainClashes; }
        else ++crossChainClashes;
      }
    });
  }
  for (int a = 0; a < n; ++a) {
    valenceExceeded += inferred[a] > maxValence(p.elements[a]);
    isolatedAtoms += protein[a] && neighbors[a] == 0;
  }
  return makeStats();
}

inline Json check(const Json& data, const std::vector<Point>& coordinates, const std::string& mode) {
  static constexpr std::array<const char*, 11> checks = {
      "bad_bonds_backbone", "bad_bonds_sidechain", "bad_bonds_sulfur", "within_residue_clashes",
      "valence_exceeded", "isolated_atoms", "same_chain_residue_clashes", "cross_chain_residue_clashes",
      "duplicate_atoms", "atoms_mismatch", "bonds_mismatch"};
  static const std::map<std::string, std::array<double, 11>> presets = {
      {"no_violations", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"high_quality", {5, 10, 0, 5, 10, 1, 10, 5, 0, 0, 0}},
      {"high_quality_per_residue", {.05, .1, 0, .05, .1, .01, .1, .05, 0, 0, 0}}};
  if (mode != "no_filter" && !presets.count(mode)) throw std::runtime_error("Invalid --physicality preset: " + mode);
  Json result = object();
  field(result, "status") = value("not_checked");
  field(result, "reason") = {};
  field(result, "mode") = value(mode);
  field(result, "stats") = object();
  if (mode == "no_filter") return result;
  Protein p(data);
  if (p.idx.empty()) return result;
  const auto* namesNode = data.get("names");
  if (!namesNode || !namesNode->isArray() || coordinates.size() != namesNode->a.size())
    throw std::runtime_error("Physicality coordinates do not match the expected topology");
  std::vector<Point> selected;
  selected.reserve(p.idx.size());
  for (int i : p.idx) selected.push_back(coordinates.at(i));
  auto stats = geometry(p, selected);
  const auto graph = topology(p);
  stats.insert(graph.begin(), graph.end());
  std::string reason = stats["non_finite_atoms"] ? "non_finite_atoms" : "";
  if (reason.empty()) {
    const auto& limits = presets.at(mode);
    for (size_t i = 0; i < checks.size(); ++i) {
      double v = stats.at(checks[i]);
      if (mode == "high_quality_per_residue") v /= p.spans.size();
      if (v > limits[i]) { reason = checks[i]; break; }
    }
  }
  field(result, "status") = value(reason.empty() ? "passed" : "rejected");
  if (!reason.empty()) field(result, "reason") = value(reason);
  for (const auto& [k, v] : stats) field(field(result, "stats"), k) = number(v);
  return result;
}

}  // namespace lf::bioemu2::physicality
