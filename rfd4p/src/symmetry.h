#pragma once
// Chemically equivalent atoms and identical subunits, resolved as RFD4-Proteina's
// `StructureComparisonMetric` resolves them before a motif RMSD: the C++ twin of
// shared/rfd4p/symmetry.js, which has the notes (atomworks' automorphism units, RDKit's
// conjugation and `fix_mol`'s charge repair behind the bond orders, the 1000-automorphism cap).
// Every loop runs in the page's order, so a tie breaks the same way and gate.py can hold the two
// metrics to the same bits.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "superpose.h"

namespace rfd4p {
namespace symmetry {

// biotite's `BondType`, as shared/rfd4p/pipeline/cif.js numbers it.
enum BondType { ANY = 0, SINGLE = 1, DOUBLE = 2, TRIPLE = 3, QUADRUPLE = 4, AROMATIC_SINGLE = 5,
                AROMATIC_DOUBLE = 6, AROMATIC_TRIPLE = 7, COORDINATION = 8, AROMATIC = 9 };
constexpr double RESONANT = 1.5;

struct Bond { int i, j, type; };

/** A structure the searches read: an array slice's atoms and its bonds, re-indexed. */
struct View {
  int n = 0;
  std::vector<std::string> element, chainId, chainIid, insCode, resName, atomName, pnUnit;
  std::vector<int> charge, resId, molIid, molEntity;
  std::vector<uint8_t> isPolymer;
  std::vector<Bond> bonds;
};

inline bool aromaticType(int t) {
  return t == AROMATIC || t == AROMATIC_SINGLE || t == AROMATIC_DOUBLE || t == AROMATIC_TRIPLE;
}
inline double orderByType(int t, double fallback) {
  switch (t) {
    case SINGLE: return 1;
    case DOUBLE: return 2;
    case TRIPLE: return 3;
    case QUADRUPLE: return 4;
    default: return fallback;
  }
}
/** `_bond_order`. */
inline double bondOrder(int t) { return aromaticType(t) ? RESONANT : orderByType(t, -1.0 - t); }

struct Periodic { int z, dv; std::vector<int> valences; int nouter; };

namespace detail {

struct FastPeriodic {
  int z, dv, nVal, valences[3], nouter;
};

inline FastPeriodic fastPeriodic(const std::string& el) {
  const size_t len = el.size();
  if (len == 1) {
    switch (el[0]) {
      case 'H': return {1, 1, 1, {1, 0, 0}, 1};
      case 'B': return {5, 3, 1, {3, 0, 0}, 3};
      case 'C': return {6, 4, 1, {4, 0, 0}, 4};
      case 'N': return {7, 3, 1, {3, 0, 0}, 5};
      case 'O': return {8, 2, 1, {2, 0, 0}, 6};
      case 'F': return {9, 1, 1, {1, 0, 0}, 7};
      case 'P': return {15, 3, 2, {3, 5, 0}, 5};
      case 'S': return {16, 2, 3, {2, 4, 6}, 6};
      case 'K': return {19, 1, 2, {1, -1, 0}, 1};
      case 'I': return {53, 1, 3, {1, 3, 5}, 7};
      default: break;
    }
  } else if (len == 2) {
    const unsigned code = ((unsigned)(unsigned char)el[0] << 8) | (unsigned)(unsigned char)el[1];
    switch (code) {
      case ('N' << 8) | 'A': return {11, 1, 2, {1, -1, 0}, 1};
      case ('M' << 8) | 'G': return {12, 2, 2, {2, -1, 0}, 2};
      case ('A' << 8) | 'L': return {13, 3, 1, {3, 0, 0}, 3};
      case ('S' << 8) | 'I': return {14, 4, 1, {4, 0, 0}, 4};
      case ('C' << 8) | 'L': return {17, 1, 1, {1, 0, 0}, 7};
      case ('C' << 8) | 'A': return {20, 2, 2, {2, -1, 0}, 2};
      case ('A' << 8) | 'S': return {33, 3, 2, {3, 5, 0}, 5};
      case ('S' << 8) | 'E': return {34, 2, 3, {2, 4, 6}, 6};
      case ('B' << 8) | 'R': return {35, 1, 1, {1, 0, 0}, 7};
      default: break;
    }
  }
  return {0, -1, 1, {-1, 0, 0}, 0};
}

inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

inline uint64_t hashCombine(uint64_t h, uint64_t v) {
  return mix64(h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
}

inline std::vector<std::vector<int>> automorphismsCore(
    const std::vector<int>& initCls, const std::vector<Bond>& edges,
    const std::vector<double>& labels, int max) {
  const int n = (int)initCls.size();
  std::vector<int> identity(n);
  for (int i = 0; i < n; ++i) identity[i] = i;
  if (n == 0 || max <= 0) return {identity};

  // Map distinct edge labels to dense integer IDs (0 = no edge / NONE).
  std::vector<double> uniqLabels;
  bool anyNan = false;
  auto labelIdOf = [&](double v) -> int {
    if (std::isnan(v)) { anyNan = true; return -1; }
    if (v == 0.0) v = 0.0;  // normalize -0.0
    for (size_t k = 0; k < uniqLabels.size(); ++k) if (uniqLabels[k] == v) return (int)k + 1;
    uniqLabels.push_back(v);
    return (int)uniqLabels.size();
  };

  std::vector<int> edgeId((size_t)n * n, 0);
  std::vector<std::vector<int>> adj(n);
  bool simpleGraph = true;
  for (size_t k = 0; k < edges.size(); ++k) {
    const int u = edges[k].i, v = edges[k].j;
    const int lid = labelIdOf(labels[k]);
    if (u == v || edgeId[(size_t)u * n + v] != 0) simpleGraph = false;
    edgeId[(size_t)u * n + v] = lid;
    edgeId[(size_t)v * n + u] = lid;
    adj[u].push_back(v);
    adj[v].push_back(u);
  }
  if (anyNan) simpleGraph = false;

  // Compact initial color classes to 0..numClasses-1.
  std::vector<int> cls = initCls;
  int numClasses = 0;
  {
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return cls[a] < cls[b]; });
    std::vector<int> next(n);
    for (int i = 0; i < n; ++i) {
      if (i > 0 && cls[idx[i]] != cls[idx[i - 1]]) ++numClasses;
      next[idx[i]] = numClasses;
    }
    ++numClasses;
    cls.swap(next);
  }

  // Integer Weisfeiler-Lehman refinement (zero snprintf / zero std::string).
  // Partition equivalence is exact: (cls[i], sorted multiset of (cls[j], edgeId[i,j])).
  if (numClasses < n) {
    std::vector<int> off(n + 1, 0);
    for (int i = 0; i < n; ++i) off[i + 1] = off[i] + (int)adj[i].size();
    std::vector<std::pair<int, int>> nbrBuf(off[n]);
    std::vector<int> idx(n);
    std::vector<int> next(n);
    for (int round = 0; round < n; ++round) {
      for (int i = 0; i < n; ++i) {
        const int base = off[i];
        int p = base;
        for (const int j : adj[i]) {
          nbrBuf[p++] = {cls[j], edgeId[(size_t)i * n + j]};
        }
        std::sort(nbrBuf.begin() + base, nbrBuf.begin() + p);
      }
      std::iota(idx.begin(), idx.end(), 0);
      auto lessSig = [&](int a, int b) {
        if (cls[a] != cls[b]) return cls[a] < cls[b];
        const int da = off[a + 1] - off[a], db = off[b + 1] - off[b];
        if (da != db) return da < db;
        const auto* pa = nbrBuf.data() + off[a];
        const auto* pb = nbrBuf.data() + off[b];
        for (int k = 0; k < da; ++k) {
          if (pa[k] != pb[k]) return pa[k] < pb[k];
        }
        return false;
      };
      std::sort(idx.begin(), idx.end(), lessSig);
      int nextClasses = 0;
      next[idx[0]] = 0;
      for (int i = 1; i < n; ++i) {
        if (lessSig(idx[i - 1], idx[i])) ++nextClasses;
        next[idx[i]] = nextClasses;
      }
      ++nextClasses;
      cls.swap(next);
      if (nextClasses == numClasses) break;
      numClasses = nextClasses;
      if (numClasses == n) break;
    }
  }

  // Every vertex uniquely coloured -> only the identity automorphism exists.
  if (numClasses == n) return {identity};

  // BFS order, identical to original.
  std::vector<int> order;
  order.reserve(n);
  std::vector<uint8_t> seen(n, 0);
  std::vector<int> queue;
  queue.reserve(n);
  for (int s = 0; s < n; ++s) {
    if (seen[s]) continue;
    seen[s] = 1;
    queue.clear();
    queue.push_back(s);
    for (size_t q = 0; q < queue.size(); ++q) {
      const int v = queue[q];
      order.push_back(v);
      for (const int w : adj[v]) if (!seen[w]) { seen[w] = 1; queue.push_back(w); }
    }
  }

  // Group vertices by WL class in strictly ascending vertex index order so
  // trying w=v first then classMembers[cls[v]]\{v} visits the exact same
  // candidate sequence as `for (t = -1; t < n; ++t)`.
  std::vector<std::vector<int>> classMembers(numClasses);
  for (int i = 0; i < n; ++i) classMembers[cls[i]].push_back(i);

  std::vector<std::vector<std::pair<int, int>>> prevAdj(n);
  std::vector<int> posInOrder(n, 0);
  for (int d = 0; d < n; ++d) posInOrder[order[d]] = d;
  if (simpleGraph) {
    for (int d = 0; d < n; ++d) {
      const int v = order[d];
      for (const int u : adj[v]) {
        if (posInOrder[u] < d) prevAdj[d].push_back({u, edgeId[(size_t)v * n + u]});
      }
    }
  }

  std::vector<std::vector<int>> out;
  out.push_back(identity);
  std::vector<int> map(n, -1);
  std::vector<uint8_t> used(n, 0);
  std::vector<int> placedAdjCount(n, 0);
  int examined = 0;

  auto compatible = [&](int depth, int v, int w) -> bool {
    if (simpleGraph) {
      const auto& pa = prevAdj[depth];
      if (placedAdjCount[w] != (int)pa.size()) return false;
      const int* rowW = edgeId.data() + (size_t)w * n;
      for (const auto& [u, eid] : pa) {
        if (rowW[map[u]] != eid) return false;
      }
      return true;
    }
    const int* rowV = edgeId.data() + (size_t)v * n;
    const int* rowW = edgeId.data() + (size_t)w * n;
    for (int d = 0; d < depth; ++d) {
      const int u = order[d];
      const int ev = rowV[u], ew = rowW[map[u]];
      if (ev < 0 || ew < 0 || ev != ew) return false;
    }
    return true;
  };

  auto search = [&](auto& self, int depth) -> void {
    if (examined >= max) return;
    if (depth == n) {
      ++examined;
      if (map != identity) out.push_back(map);
      return;
    }
    const int v = order[depth];
    const auto& members = classMembers[cls[v]];
    auto tryVertex = [&](int w) {
      if (used[w] || !compatible(depth, v, w)) return;
      map[v] = w;
      used[w] = 1;
      if (simpleGraph) for (const int nb : adj[w]) ++placedAdjCount[nb];
      self(self, depth + 1);
      if (simpleGraph) for (const int nb : adj[w]) --placedAdjCount[nb];
      used[w] = 0;
      map[v] = -1;
    };
    tryVertex(v);
    if (examined >= max) return;
    for (const int w : members) {
      if (examined >= max) break;
      if (w == v) continue;
      tryVertex(w);
    }
  };
  search(search, 0);
  return out;
}

struct UnitSig {
  int n = 0;
  std::vector<int> atoms;  // 4 ints per atom: elemId, charge, nHeavy, rank
  std::vector<int> bonds;  // 3 ints per bond: i, j, type
  uint64_t hash = 0;
  bool operator==(const UnitSig& o) const {
    return hash == o.hash && n == o.n && atoms == o.atoms && bonds == o.bonds;
  }
};

struct UnitSigHash {
  size_t operator()(const UnitSig& s) const { return (size_t)s.hash; }
};

struct UnitPermEntry {
  std::vector<int> indices;
  const std::vector<std::vector<int>>* localPerms = nullptr;
};

}  // namespace detail

inline Periodic periodic(const std::string& el) {
  const detail::FastPeriodic fp = detail::fastPeriodic(el);
  return {fp.z, fp.dv, std::vector<int>(fp.valences, fp.valences + fp.nVal), fp.nouter};
}
inline bool earlyAtom(const std::string& el) {
  return el == "LI" || el == "BE" || el == "B" || el == "NA" || el == "MG" || el == "AL" ||
         el == "K" || el == "CA";
}

/** `conjugatedBonds` (symmetry.js): RDKit's conjugation over a unit's Kekulé bonds. */
inline std::vector<uint8_t> conjugatedBonds(const std::vector<std::string>& element,
                                            std::vector<int> charge, const std::vector<Bond>& bonds) {
  const int n = (int)element.size();
  if ((int)charge.size() != n) throw std::invalid_argument("conjugatedBonds: charge size mismatch");
  std::vector<detail::FastPeriodic> ptab(n);
  std::vector<uint8_t> isEarly(n);
  for (int i = 0; i < n; ++i) {
    ptab[i] = detail::fastPeriodic(element[i]);
    isEarly[i] = earlyAtom(element[i]) ? 1 : 0;
  }
  std::vector<double> contrib(bonds.size());
  for (size_t k = 0; k < bonds.size(); ++k) {
    if (bonds[k].i < 0 || bonds[k].i >= n || bonds[k].j < 0 || bonds[k].j >= n)
      throw std::out_of_range("conjugatedBonds: bond atom index out of range");
    const int t = bonds[k].type;
    contrib[k] = t == AROMATIC ? 1.5 : t == AROMATIC_SINGLE ? 1 : t == AROMATIC_DOUBLE ? 2
               : t == AROMATIC_TRIPLE ? 3 : t == COORDINATION ? 0 : orderByType(t, 1);
  }
  std::vector<std::vector<int>> incident(n);
  for (size_t k = 0; k < bonds.size(); ++k) {
    incident[bonds[k].i].push_back((int)k);
    incident[bonds[k].j].push_back((int)k);
  }
  std::vector<int> degree(n), explicitV(n);
  for (int i = 0; i < n; ++i) {
    double s = 0;
    for (const int k : incident[i]) {
      if (bonds[k].type != COORDINATION) ++degree[i];
      s += contrib[k];
    }
    explicitV[i] = (int)std::round(s + 0.1);
  }
  auto implicit = [&](int i, int chgIn) -> int64_t {
    const auto& p = ptab[i];
    if (p.dv == -1 || p.valences[p.nVal - 1] == -1) return 0;
    int64_t chg = chgIn;
    if (isEarly[i]) chg = -chg;
    if (p.z == 6 && chg > 0) chg = -chg;
    for (int k = 0; k < p.nVal; ++k) if ((int64_t)explicitV[i] <= (int64_t)p.valences[k] + chg) return (int64_t)p.valences[k] + chg - explicitV[i];
    return -1;
  };
  std::vector<int> violators;
  for (int i = 0; i < n; ++i) if (implicit(i, charge[i]) < 0) violators.push_back(i);
  if (!violators.empty()) {
    std::vector<int> fixed = charge;
    for (const int i : violators) fixed[i] = explicitV[i] - ptab[i].dv;
    for (int i = 0; i < n; ++i) if (implicit(i, fixed[i]) < 0) return std::vector<uint8_t>(bonds.size(), 0);
    charge = std::move(fixed);
  }
  std::vector<int64_t> hydrogens(n);
  for (int i = 0; i < n; ++i) hydrogens[i] = implicit(i, charge[i]);
  auto electrons = [&](int i) -> int64_t {
    const auto& p = ptab[i];
    if (p.dv <= 1) return -1;
    const int64_t deg = (int64_t)degree[i] + hydrogens[i];
    if (deg > 3) return -1;
    const int64_t nlp = std::max<int64_t>((int64_t)p.nouter - p.dv - (int64_t)charge[i], 0);
    int64_t res = ((int64_t)p.dv - deg) + nlp;
    if (res > 1 && explicitV[i] - degree[i] > 1) res = 1;
    return res;
  };
  std::vector<uint8_t> cand(n, 0);
  for (int i = 0; i < n; ++i) {
    const auto& p = ptab[i];
    cand[i] = ((p.z <= 10 || (p.nouter != 5 && p.nouter != 6) || (p.nouter == 6 && p.z < 52)) && electrons(i) > 0) ? 1 : 0;
  }
  std::vector<uint8_t> conj(bonds.size());
  for (size_t k = 0; k < bonds.size(); ++k) conj[k] = aromaticType(bonds[k].type);
  for (int i = 0; i < n; ++i) {
    if (!cand[i]) continue;
    const int64_t sbo = (int64_t)degree[i] + hydrogens[i];
    if (sbo < 2 || sbo > 3) continue;
    for (const int b1 : incident[i]) {
      if (contrib[b1] < 1.5) continue;
      for (const int b2 : incident[i]) {
        if (b1 == b2) continue;
        const int other = bonds[b2].i == i ? bonds[b2].j : bonds[b2].i;
        if ((int64_t)degree[other] + hydrogens[other] > 3) continue;
        if (cand[other]) { conj[b1] = 1; conj[b2] = 1; }
      }
    }
  }
  return conj;
}

/** `_resonance_normalized_bond_orders`. */
inline std::vector<double> normalizedBondOrders(const std::vector<std::string>& element,
                                                const std::vector<int>& charge,
                                                const std::vector<Bond>& bonds,
                                                const std::vector<int>& nHeavy) {
  const int n = (int)element.size();
  std::vector<double> raw(bonds.size()), orders(bonds.size());
  for (size_t k = 0; k < bonds.size(); ++k) raw[k] = orders[k] = bondOrder(bonds[k].type);
  const std::vector<uint8_t> conj = conjugatedBonds(element, charge, bonds);
  for (size_t k = 0; k < bonds.size(); ++k) {
    if (conj[k] && (raw[k] == 1 || raw[k] == 2 || aromaticType(bonds[k].type))) orders[k] = RESONANT;
  }
  std::vector<std::vector<std::pair<int, int>>> neighbours(n);
  for (size_t k = 0; k < bonds.size(); ++k) {
    neighbours[bonds[k].i].push_back({bonds[k].j, (int)k});
    neighbours[bonds[k].j].push_back({bonds[k].i, (int)k});
  }
  for (int centre = 0; centre < n; ++centre) {
    const auto& adjacent = neighbours[centre];
    if (adjacent.size() < 2) continue;
    // Group terminal (nHeavy == 1) non-carbon neighbours by element.
    for (size_t a = 0; a < adjacent.size(); ++a) {
      const int nb = adjacent[a].first;
      if (nHeavy[nb] != 1 || element[nb] == "C") continue;
      // Check if we already processed this element on `centre`.
      bool seenEl = false;
      for (size_t p = 0; p < a; ++p) {
        if (nHeavy[adjacent[p].first] == 1 && element[adjacent[p].first] == element[nb]) {
          seenEl = true;
          break;
        }
      }
      if (seenEl) continue;
      int cnt = 0;
      bool triple = false;
      for (size_t q = a; q < adjacent.size(); ++q) {
        if (nHeavy[adjacent[q].first] == 1 && element[adjacent[q].first] == element[nb]) {
          ++cnt;
          if (raw[adjacent[q].second] == 3) triple = true;
        }
      }
      if (cnt < 2 || triple) continue;
      for (size_t q = a; q < adjacent.size(); ++q) {
        if (nHeavy[adjacent[q].first] == 1 && element[adjacent[q].first] == element[nb]) {
          orders[adjacent[q].second] = RESONANT;
        }
      }
    }
  }
  return orders;
}

/** `automorphisms` (symmetry.js): identity first, at most `max` mappings examined. */
inline std::vector<std::vector<int>> automorphisms(const std::vector<std::string>& colour,
                                                   const std::vector<Bond>& edges,
                                                   const std::vector<double>& labels, int max = 1000) {
  const int n = (int)colour.size();
  std::vector<int> initCls(n);
  std::unordered_map<std::string, int> colId;
  colId.reserve((size_t)n * 2 + 1);
  for (int i = 0; i < n; ++i) {
    auto [it, inserted] = colId.emplace(colour[i], (int)colId.size());
    initCls[i] = it->second;
  }
  return detail::automorphismsCore(initCls, edges, labels, max);
}

/** `count_heavy_neighbors`. */
inline std::vector<int> heavyNeighbours(const View& v) {
  std::vector<int> c(v.n, 0);
  auto hydrogen = [](const std::string& e) { return e == "H" || e == "D" || e == "T"; };
  for (const Bond& b : v.bonds) {
    if (hydrogen(v.element[b.i]) || hydrogen(v.element[b.j])) continue;
    ++c[b.i];
    ++c[b.j];
  }
  return c;
}

inline std::vector<int> residueIndex(const View& v) {
  std::vector<int> idx(v.n, 0);
  int r = 0;
  for (int i = 1; i < v.n; ++i) {
    if (v.chainId[i] != v.chainId[i - 1] || v.resId[i] != v.resId[i - 1] || v.insCode[i] != v.insCode[i - 1]) ++r;
    idx[i] = r;
  }
  return idx;
}

namespace detail {

struct UnitPartition {
  std::vector<int> heavy, res, elemId;
  std::vector<std::vector<int>> units;
  std::vector<std::vector<Bond>> unitBonds;
};

inline UnitPartition buildUnitPartition(const View& v, bool needBonds = true) {
  UnitPartition up;
  const int n = v.n;
  if (n == 0) return up;
  up.heavy = heavyNeighbours(v);
  up.res = residueIndex(v);

  // Assign compact element IDs in O(N) with fast path for common 1-char bio elements.
  up.elemId.resize(n);
  int fastId[26];
  for (int& x : fastId) x = -1;
  int nextElem = 0;
  std::unordered_map<std::string, int> elemMap;
  for (int i = 0; i < n; ++i) {
    const std::string& el = v.element[i];
    if (el.size() == 1 && el[0] >= 'A' && el[0] <= 'Z') {
      int& slot = fastId[el[0] - 'A'];
      if (slot < 0) slot = nextElem++;
      up.elemId[i] = slot;
    } else {
      auto [it, ins] = elemMap.emplace(el, nextElem);
      if (ins) ++nextElem;
      up.elemId[i] = it->second;
    }
  }

  // Exact same unit grouping and ordering as original `automorphismUnits`.
  std::vector<std::string> pnIds;
  std::unordered_map<std::string, int> pnSeen;
  std::unordered_map<std::string, uint8_t> nonPolymer;
  pnSeen.reserve(64);
  std::vector<int> atomPnIdx(n, 0);
  int lastPnIdx = -1;
  for (int i = 0; i < n; ++i) {
    if (!v.isPolymer[i]) nonPolymer[v.pnUnit[i]] = 1;
    if (i > 0 && v.pnUnit[i] == v.pnUnit[i - 1]) {
      atomPnIdx[i] = lastPnIdx;
    } else {
      auto [it, ins] = pnSeen.emplace(v.pnUnit[i], (int)pnIds.size());
      if (ins) pnIds.push_back(v.pnUnit[i]);
      lastPnIdx = it->second;
      atomPnIdx[i] = lastPnIdx;
    }
  }
  const size_t nPn = pnIds.size();
  std::vector<int> pnOrder(nPn);
  std::iota(pnOrder.begin(), pnOrder.end(), 0);
  std::sort(pnOrder.begin(), pnOrder.end(), [&](int a, int b) { return pnIds[a] < pnIds[b]; });
  std::vector<int> pnRank(nPn);
  std::vector<uint8_t> pnNonPoly(nPn, 0);
  for (size_t k = 0; k < nPn; ++k) {
    pnRank[pnOrder[k]] = (int)k;
    if (nonPolymer.find(pnIds[pnOrder[k]]) != nonPolymer.end()) pnNonPoly[pnOrder[k]] = 1;
  }

  std::vector<int64_t> unitOf(n);
  bool alreadySorted = true;
  for (int i = 0; i < n; ++i) {
    const int pi = atomPnIdx[i];
    unitOf[i] = pnNonPoly[pi] ? (int64_t)n + 1 + (int64_t)pnRank[pi] : (int64_t)up.res[i];
    if (i > 0 && unitOf[i] < unitOf[i - 1]) alreadySorted = false;
  }
  if (alreadySorted) {
    for (int i = 0; i < n; ++i) {
      if (i == 0 || unitOf[i] != unitOf[i - 1]) up.units.push_back({});
      up.units.back().push_back(i);
    }
  } else {
    std::vector<int> sorted(n);
    std::iota(sorted.begin(), sorted.end(), 0);
    std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) { return unitOf[a] < unitOf[b]; });
    for (size_t k = 0; k < sorted.size(); ++k) {
      if (k == 0 || unitOf[sorted[k]] != unitOf[sorted[k - 1]]) up.units.push_back({});
      up.units.back().push_back(sorted[k]);
    }
  }

  if (needBonds) {
    // O(N + E) intra-unit bond bucketing (eliminates O(U * E) bond scans).
    const size_t nUnits = up.units.size();
    std::vector<int> atomUnit(n, -1), atomLocal(n, -1);
    for (size_t u = 0; u < nUnits; ++u) {
      const auto& idx = up.units[u];
      for (size_t k = 0; k < idx.size(); ++k) {
        atomUnit[idx[k]] = (int)u;
        atomLocal[idx[k]] = (int)k;
      }
    }
    up.unitBonds.resize(nUnits);
    for (const Bond& b : v.bonds) {
      const int ua = atomUnit[b.i];
      if (ua >= 0 && ua == atomUnit[b.j]) {
        up.unitBonds[ua].push_back({atomLocal[b.i], atomLocal[b.j], b.type});
      }
    }
  }
  return up;
}

inline void bucketUnitBonds(const View& v, UnitPartition& up, const std::vector<uint8_t>& activeUnitMask) {
  const int n = v.n;
  const size_t nUnits = up.units.size();
  std::vector<int> atomUnit(n, -1), atomLocal(n, -1);
  for (size_t u = 0; u < nUnits; ++u) {
    if (!activeUnitMask[u]) continue;
    const auto& idx = up.units[u];
    for (size_t k = 0; k < idx.size(); ++k) {
      atomUnit[idx[k]] = (int)u;
      atomLocal[idx[k]] = (int)k;
    }
  }
  up.unitBonds.resize(nUnits);
  for (const Bond& b : v.bonds) {
    const int ua = atomUnit[b.i];
    if (ua >= 0 && ua == atomUnit[b.j]) {
      up.unitBonds[ua].push_back({atomLocal[b.i], atomLocal[b.j], b.type});
    }
  }
}

inline const std::vector<std::vector<int>>& solveUnitCached(
    const View& v, const UnitPartition& up, size_t u, int max,
    std::unordered_map<UnitSig, std::vector<std::vector<int>>, UnitSigHash>& cache) {
  const auto& indices = up.units[u];
  const auto& bonds = up.unitBonds[u];
  const int m = (int)indices.size();

  // Compute residue rank within the unit (identical to original).
  const bool single = up.res[indices.front()] == up.res[indices.back()];
  std::vector<int> ranks;
  if (!single) {
    ranks.reserve(m);
    for (const int g : indices) ranks.push_back(up.res[g]);
    std::sort(ranks.begin(), ranks.end());
    ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
  }

  UnitSig sig;
  sig.n = m;
  sig.atoms.resize((size_t)m * 4);
  uint64_t h = mix64((uint64_t)m ^ ((uint64_t)bonds.size() << 32));
  for (int k = 0; k < m; ++k) {
    const int g = indices[k];
    const int rank = v.isPolymer[g]
        ? (single ? 0 : (int)(std::lower_bound(ranks.begin(), ranks.end(), up.res[g]) - ranks.begin()))
        : -1;
    sig.atoms[k * 4 + 0] = up.elemId[g];
    sig.atoms[k * 4 + 1] = v.charge[g];
    sig.atoms[k * 4 + 2] = up.heavy[g];
    sig.atoms[k * 4 + 3] = rank;
    h = hashCombine(h, ((uint64_t)(uint32_t)up.elemId[g] << 32) | (uint32_t)v.charge[g]);
    h = hashCombine(h, ((uint64_t)(uint32_t)up.heavy[g] << 32) | (uint32_t)rank);
  }
  sig.bonds.resize(bonds.size() * 3);
  for (size_t k = 0; k < bonds.size(); ++k) {
    sig.bonds[k * 3 + 0] = bonds[k].i;
    sig.bonds[k * 3 + 1] = bonds[k].j;
    sig.bonds[k * 3 + 2] = bonds[k].type;
    h = hashCombine(h, ((uint64_t)(uint32_t)bonds[k].i << 32) | (uint32_t)bonds[k].j);
    h = hashCombine(h, (uint64_t)(uint32_t)bonds[k].type);
  }
  sig.hash = h;

  auto it = cache.find(sig);
  if (it != cache.end()) return it->second;

  // Cache miss: compute normalized bond orders and solve automorphisms once for this unit graph class.
  struct ColorKey {
    int elemId, heavy, rank;
    bool operator==(const ColorKey& o) const {
      return elemId == o.elemId && heavy == o.heavy && rank == o.rank;
    }
  };
  struct ColorKeyHash {
    size_t operator()(const ColorKey& c) const {
      uint64_t kh = mix64((uint64_t)(uint32_t)c.elemId);
      kh = hashCombine(kh, (uint64_t)(uint32_t)c.heavy);
      return (size_t)hashCombine(kh, (uint64_t)(uint32_t)c.rank);
    }
  };
  std::vector<std::string> element;
  std::vector<int> charge, nHeavy, initCls(m);
  element.reserve(m);
  charge.reserve(m);
  nHeavy.reserve(m);
  std::unordered_map<ColorKey, int, ColorKeyHash> colMap;
  colMap.reserve((size_t)m * 2 + 1);
  for (int k = 0; k < m; ++k) {
    const int g = indices[k];
    element.push_back(v.element[g]);
    charge.push_back(v.charge[g]);
    nHeavy.push_back(up.heavy[g]);
    const int rank = sig.atoms[k * 4 + 3];
    auto [cit, cins] = colMap.emplace(ColorKey{up.elemId[g], up.heavy[g], rank}, (int)colMap.size());
    initCls[k] = cit->second;
  }
  const std::vector<double> orders = normalizedBondOrders(element, charge, bonds, nHeavy);
  auto perms = automorphismsCore(initCls, bonds, orders, max);
  return cache.emplace(std::move(sig), std::move(perms)).first->second;
}

}  // namespace detail

/** `find_automorphisms_with_networkx`: per unit, rows of global atoms (row 0 the identity). */
inline std::vector<std::vector<std::vector<int>>> automorphismUnits(const View& v, int max = 1000) {
  std::vector<std::vector<std::vector<int>>> out;
  if (v.n == 0) return out;
  const detail::UnitPartition up = detail::buildUnitPartition(v);
  std::unordered_map<detail::UnitSig, std::vector<std::vector<int>>, detail::UnitSigHash> cache;
  cache.reserve(64);
  out.reserve(up.units.size());
  for (size_t u = 0; u < up.units.size(); ++u) {
    const auto& indices = up.units[u];
    const auto& localPerms = detail::solveUnitCached(v, up, u, max, cache);
    std::vector<std::vector<int>> perms;
    perms.reserve(localPerms.size());
    for (const auto& lp : localPerms) {
      std::vector<int> gp(lp.size());
      for (size_t k = 0; k < lp.size(); ++k) gp[k] = indices[lp[k]];
      perms.push_back(std::move(gp));
    }
    out.push_back(std::move(perms));
  }
  return out;
}

inline bool finiteAt(const std::vector<double>& c, int i) {
  return std::isfinite(c[i * 3]) && std::isfinite(c[i * 3 + 1]) && std::isfinite(c[i * 3 + 2]);
}

/** Fit `pred` onto `gt` over `frame` and return every pred atom moved by that fit. */
inline std::vector<double> superimposeOn(const std::vector<double>& pred, const std::vector<double>& gt,
                                         const std::vector<uint8_t>& frame) {
  const superpose::Fit f = superpose::superimposeMasked(gt, pred, frame);
  const double* R = f.R;
  std::vector<double> out(pred.size());
  for (size_t i = 0; i < pred.size() / 3; ++i) {
    const double x = pred[i * 3] - f.mobileCenter[0];
    const double y = pred[i * 3 + 1] - f.mobileCenter[1];
    const double z = pred[i * 3 + 2] - f.mobileCenter[2];
    out[i * 3] = x * R[0] + y * R[1] + z * R[2] + f.fixedCenter[0];
    out[i * 3 + 1] = x * R[3] + y * R[4] + z * R[5] + f.fixedCenter[1];
    out[i * 3 + 2] = x * R[6] + y * R[7] + z * R[8] + f.fixedCenter[2];
  }
  return out;
}

/** `atom_permutation`. */
inline std::vector<int> atomPermutation(const std::vector<double>& pred, const std::vector<double>& gt,
                                        const std::vector<uint8_t>& gtMask,
                                        const std::vector<std::vector<std::vector<int>>>& units,
                                        const std::vector<int>* atomClasses,
                                        const std::vector<uint8_t>* frameMask) {
  const int n = (int)gtMask.size();
  std::vector<int> perm(n);
  for (int i = 0; i < n; ++i) perm[i] = i;
  std::vector<uint8_t> frame(n);
  int nFrame = 0;
  for (int i = 0; i < n; ++i) {
    const bool f = frameMask ? (*frameMask)[i] : (gtMask[i] && (!atomClasses || (*atomClasses)[i] >= 0));
    frame[i] = f && gtMask[i];
    nFrame += frame[i];
  }
  const bool useFit = nFrame >= 3;
  const superpose::Fit fit = useFit ? superpose::superimposeMasked(gt, pred, frame) : superpose::Fit{};
  const double* R = fit.R;
  auto movedAt = [&](int d, double out3[3]) {
    if (!useFit) {
      out3[0] = pred[d * 3]; out3[1] = pred[d * 3 + 1]; out3[2] = pred[d * 3 + 2];
      return;
    }
    const double x = pred[d * 3] - fit.mobileCenter[0];
    const double y = pred[d * 3 + 1] - fit.mobileCenter[1];
    const double z = pred[d * 3 + 2] - fit.mobileCenter[2];
    out3[0] = x * R[0] + y * R[1] + z * R[2] + fit.fixedCenter[0];
    out3[1] = x * R[3] + y * R[4] + z * R[5] + fit.fixedCenter[1];
    out3[2] = x * R[6] + y * R[7] + z * R[8] + fit.fixedCenter[2];
  };
  std::vector<double> movedBuf;
  for (const auto& rows : units) {
    if (rows.size() <= 1 || rows[0].empty()) continue;
    const std::vector<int>& dest = rows[0];
    const int m = (int)dest.size();
    std::vector<uint8_t> active(m);
    int nActive = 0;
    for (int k = 0; k < m; ++k) {
      bool moves = false;
      for (const auto& r : rows) if (r[k] != dest[k]) { moves = true; break; }
      active[k] = gtMask[dest[k]] && moves && (!atomClasses || (*atomClasses)[dest[k]] >= 0);
      nActive += active[k];
    }
    if (nActive == 0) continue;
    movedBuf.resize((size_t)m * 3);
    for (int k = 0; k < m; ++k) if (active[k]) movedAt(dest[k], &movedBuf[(size_t)k * 3]);
    size_t best = 0;
    double bestErr = INFINITY;
    for (size_t c = 0; c < rows.size(); ++c) {
      const std::vector<int>& src = rows[c];
      bool legal = true;
      double err = 0;
      for (int k = 0; k < m; ++k) {
        if (!active[k]) continue;
        if (!gtMask[src[k]] || (atomClasses && (*atomClasses)[src[k]] != (*atomClasses)[dest[k]])) {
          legal = false;
          break;
        }
        const int s = src[k];
        const double dx = movedBuf[(size_t)k * 3] - gt[s * 3];
        const double dy = movedBuf[(size_t)k * 3 + 1] - gt[s * 3 + 1];
        const double dz = movedBuf[(size_t)k * 3 + 2] - gt[s * 3 + 2];
        err += dx * dx + dy * dy + dz * dz;
      }
      err = legal && std::isfinite(err) ? err / nActive : INFINITY;
      if (err < bestErr) { bestErr = err; best = c; }
    }
    const std::vector<int>& chosen = rows[best];
    for (int k = 0; k < m; ++k) if (active[k]) perm[dest[k]] = chosen[k];
  }
  return perm;
}

/** `permute_gt_atoms`. */
inline std::vector<double> permuteGtAtoms(const std::vector<double>& pred, const std::vector<double>& gt,
                                          const View& view, const std::vector<int>* atomClasses,
                                          const std::vector<uint8_t>* frameMask) {
  const int n = view.n;
  if (n == 0) return gt;
  if (atomClasses) {
    std::unordered_map<int, int> counts;
    int most = 0;
    for (const int c : *atomClasses) if (c >= 0) { const int k = ++counts[c]; if (k > most) most = k; }
    if (most < 2) return gt;
  }
  std::vector<uint8_t> gtMask(n);
  bool observed = false;
  for (int i = 0; i < n; ++i) observed |= (gtMask[i] = finiteAt(gt, i));
  if (!observed) return gt;

  detail::UnitPartition up = detail::buildUnitPartition(view, /*needBonds=*/false);

  // Active-class & element-multiplicity pruning BEFORE bond bucketing: a unit can only
  // have a legal non-identity permutation if at least two observed atoms in it share
  // (elemId, heavy, activeClass).
  std::vector<uint8_t> candUnit(up.units.size(), 0);
  bool anyCandUnit = false;
  for (size_t u = 0; u < up.units.size(); ++u) {
    const auto& indices = up.units[u];
    const int m = (int)indices.size();
    if (m <= 1) continue;
    bool hasCandidatePair = false;
    for (int a = 0; a < m && !hasCandidatePair; ++a) {
      const int ga = indices[a];
      if (!gtMask[ga]) continue;
      const int ca = atomClasses ? (*atomClasses)[ga] : 0;
      if (ca < 0) continue;
      for (int b = a + 1; b < m; ++b) {
        const int gb = indices[b];
        if (!gtMask[gb]) continue;
        if (atomClasses && (*atomClasses)[gb] != ca) continue;
        if (up.elemId[ga] == up.elemId[gb] && up.heavy[ga] == up.heavy[gb]) {
          hasCandidatePair = true;
          break;
        }
      }
    }
    if (hasCandidatePair) {
      candUnit[u] = 1;
      anyCandUnit = true;
    }
  }
  if (!anyCandUnit) return gt;

  detail::bucketUnitBonds(view, up, candUnit);
  std::unordered_map<detail::UnitSig, std::vector<std::vector<int>>, detail::UnitSigHash> cache;
  cache.reserve(64);
  std::vector<detail::UnitPermEntry> activeUnits;
  for (size_t u = 0; u < up.units.size(); ++u) {
    if (!candUnit[u]) continue;
    const auto& localPerms = detail::solveUnitCached(view, up, u, 1000, cache);
    if (localPerms.size() > 1) activeUnits.push_back({up.units[u], &localPerms});
  }
  if (activeUnits.empty()) return gt;

  // Evaluate only the non-trivial units directly against cached local permutations.
  std::vector<uint8_t> frame(n);
  int nFrame = 0;
  for (int i = 0; i < n; ++i) {
    const bool f = frameMask ? (*frameMask)[i] : (gtMask[i] && (!atomClasses || (*atomClasses)[i] >= 0));
    frame[i] = f && gtMask[i];
    nFrame += frame[i];
  }
  const bool useFit = nFrame >= 3;
  const superpose::Fit fit = useFit ? superpose::superimposeMasked(gt, pred, frame) : superpose::Fit{};
  const double* R = fit.R;
  auto movedAt = [&](int d, double out3[3]) {
    if (!useFit) {
      out3[0] = pred[d * 3]; out3[1] = pred[d * 3 + 1]; out3[2] = pred[d * 3 + 2];
      return;
    }
    const double x = pred[d * 3] - fit.mobileCenter[0];
    const double y = pred[d * 3 + 1] - fit.mobileCenter[1];
    const double z = pred[d * 3 + 2] - fit.mobileCenter[2];
    out3[0] = x * R[0] + y * R[1] + z * R[2] + fit.fixedCenter[0];
    out3[1] = x * R[3] + y * R[4] + z * R[5] + fit.fixedCenter[1];
    out3[2] = x * R[6] + y * R[7] + z * R[8] + fit.fixedCenter[2];
  };

  std::vector<double> out = gt;
  std::vector<double> movedBuf;
  std::vector<uint8_t> active;
  for (const auto& entry : activeUnits) {
    const auto& dest = entry.indices;
    const auto& localPerms = *entry.localPerms;
    const int m = (int)dest.size();
    active.assign(m, 0);
    int nActive = 0;
    for (int k = 0; k < m; ++k) {
      bool moves = false;
      for (const auto& lp : localPerms) if (lp[k] != k) { moves = true; break; }
      active[k] = gtMask[dest[k]] && moves && (!atomClasses || (*atomClasses)[dest[k]] >= 0);
      nActive += active[k];
    }
    if (nActive == 0) continue;
    movedBuf.resize((size_t)m * 3);
    for (int k = 0; k < m; ++k) if (active[k]) movedAt(dest[k], &movedBuf[(size_t)k * 3]);
    size_t best = 0;
    double bestErr = INFINITY;
    for (size_t c = 0; c < localPerms.size(); ++c) {
      const auto& lp = localPerms[c];
      bool legal = true;
      double err = 0;
      for (int k = 0; k < m; ++k) {
        if (!active[k]) continue;
        const int s = dest[lp[k]];
        if (!gtMask[s] || (atomClasses && (*atomClasses)[s] != (*atomClasses)[dest[k]])) {
          legal = false;
          break;
        }
        const double dx = movedBuf[(size_t)k * 3] - gt[s * 3];
        const double dy = movedBuf[(size_t)k * 3 + 1] - gt[s * 3 + 1];
        const double dz = movedBuf[(size_t)k * 3 + 2] - gt[s * 3 + 2];
        err += dx * dx + dy * dy + dz * dz;
      }
      err = legal && std::isfinite(err) ? err / nActive : INFINITY;
      if (err < bestErr) { bestErr = err; best = c; }
    }
    if (best != 0) {
      const auto& chosen = localPerms[best];
      for (int k = 0; k < m; ++k) {
        if (!active[k]) continue;
        const int d = dest[k], s = dest[chosen[k]];
        out[d * 3 + 0] = gt[s * 3 + 0];
        out[d * 3 + 1] = gt[s * 3 + 1];
        out[d * 3 + 2] = gt[s * 3 + 2];
      }
    }
  }
  return out;
}

inline void permutationsOf(const std::vector<int>& items, std::vector<std::vector<int>>& out) {
  if (items.size() <= 1) { out.push_back(items); return; }
  for (size_t k = 0; k < items.size(); ++k) {
    std::vector<int> rest(items);
    rest.erase(rest.begin() + k);
    std::vector<std::vector<int>> sub;
    permutationsOf(rest, sub);
    for (auto& p : sub) {
      p.insert(p.begin(), items[k]);
      out.push_back(p);
    }
  }
}

namespace detail {

struct SubunitGroups {
  std::vector<std::vector<std::vector<int>>> groups;  // [g][slot][atom] (only groups with >= 2 copies)
  int64_t totalCount = 1;
};

inline SubunitGroups extractSubunitGroups(const View& v, const std::vector<int>& classes, int limit) {
  const int n = v.n;
  std::vector<int> molOrder;
  std::unordered_map<int, std::vector<int>> molecules;
  for (int i = 0; i < n; ++i) {
    auto [it, ins] = molecules.emplace(v.molIid[i], std::vector<int>{});
    if (ins) molOrder.push_back(v.molIid[i]);
    it->second.push_back(i);
  }
  const std::vector<int> res = residueIndex(v);
  std::vector<std::string> groupOrder;
  std::unordered_map<std::string, std::vector<std::vector<int>>> groups;
  for (const int mol : molOrder) {
    const std::vector<int>& indices = molecules[mol];
    bool anyClass = false;
    for (const int i : indices) if (classes[i]) { anyClass = true; break; }
    if (!anyClass) continue;
    auto appendUInt = [](std::string& dst, size_t val) {
      char buf[24];
      int len = 0;
      do { buf[len++] = (char)('0' + (val % 10)); val /= 10; } while (val);
      while (len--) dst.push_back(buf[len]);
    };
    std::string key;
    key.reserve(indices.size() * 12 + 32);
    key += std::to_string(v.molEntity[indices[0]]);
    key.push_back('\x1f');
    for (size_t k = 0; k < indices.size(); ++k) {
      const int g = indices[k];
      if (k == 0 || v.chainIid[g] != v.chainIid[indices[k - 1]]) { key.push_back('c'); appendUInt(key, k); }
      if (k == 0 || res[g] != res[indices[k - 1]]) { key.push_back('r'); appendUInt(key, k); }
    }
    for (const int g : indices) {
      key.push_back('\x1e'); key += v.resName[g];
      key.push_back('\x1d'); key += v.atomName[g];
      key.push_back('\x1d'); key += v.element[g];
      key.push_back('\x1d');
      const int cg = classes[g];
      if (cg >= 0 && cg <= 9) key.push_back((char)('0' + cg));
      else key += std::to_string(cg);
    }
    auto [it, ins] = groups.emplace(key, std::vector<std::vector<int>>{});
    if (ins) groupOrder.push_back(key);
    it->second.push_back(indices);
  }
  SubunitGroups sg;
  for (const std::string& key : groupOrder) {
    auto& g = groups[key];
    for (size_t f = 2; f <= g.size(); ++f) {
      sg.totalCount *= (int64_t)f;
      if (sg.totalCount > limit) {
        throw std::runtime_error("Subunit symmetry above " + std::to_string(limit) +
                                 " permutations is not supported, as upstream's is not");
      }
    }
    if (g.size() >= 2) sg.groups.push_back(std::move(g));
  }
  return sg;
}

}  // namespace detail

/** `_subunit_candidates`. */
inline std::vector<std::vector<int>> subunitCandidates(const View& v, const std::vector<int>& classes, int limit) {
  const int n = v.n;
  std::vector<int> identity(n);
  for (int i = 0; i < n; ++i) identity[i] = i;
  const detail::SubunitGroups sg = detail::extractSubunitGroups(v, classes, limit);
  if (sg.totalCount == 1) return {identity};

  std::vector<std::vector<std::vector<int>>> assignments = {{}};
  for (const auto& g : sg.groups) {
    std::vector<int> ks(g.size());
    for (size_t k = 0; k < g.size(); ++k) ks[k] = (int)k;
    std::vector<std::vector<int>> orders;
    permutationsOf(ks, orders);
    std::vector<std::vector<std::vector<int>>> next;
    next.reserve(orders.size() * assignments.size());
    for (const auto& o : orders) {
      for (const auto& a : assignments) {
        std::vector<std::vector<int>> b = a;
        for (const int k : o) b.push_back(g[k]);
        next.push_back(std::move(b));
      }
    }
    assignments = std::move(next);
  }
  std::vector<std::vector<int>> slots;
  for (const auto& g : sg.groups) for (const auto& m : g) slots.push_back(m);
  std::vector<std::vector<int>> out;
  out.reserve(assignments.size());
  for (const auto& assignment : assignments) {
    std::vector<int> cand = identity;
    for (size_t s = 0; s < assignment.size(); ++s) {
      for (size_t k = 0; k < slots[s].size(); ++k) cand[slots[s][k]] = assignment[s][k];
    }
    out.push_back(std::move(cand));
  }
  return out;
}

/**
 * `permute_gt_subunits`: Bilinear SO(3) block-tensor contraction with exact certification.
 *
 * Precomputes O(K^2) 3x3 cross-covariance and norm sufficient statistics across subunit slot
 * pairs once in O(K * N), evaluates every permutation in O(K) without copying or transforming
 * N atoms, and runs the exact reference scorer on any near-tied or rank-deficient shortlist
 * in original candidate order to guarantee 0-ULP bit-exact output.
 */
inline std::vector<double> permuteGtSubunits(const std::vector<double>& pred, const std::vector<double>& gt,
                                             const View& v, const std::vector<uint8_t>& frame,
                                             const std::vector<uint8_t>& score, bool align = true,
                                             int maxPermutations = 720) {
  const int n = v.n;
  std::vector<int> classes(n);
  for (int i = 0; i < n; ++i) classes[i] = (align && frame[i] ? 1 : 0) + 2 * (score[i] ? 1 : 0);
  const detail::SubunitGroups sg = detail::extractSubunitGroups(v, classes, maxPermutations);
  if (sg.totalCount == 1) return gt;

  std::vector<uint8_t> valid(n), fit(n), scored(n);
  int nScored = 0, nFit = 0;
  int firstFit = -1, firstScored = -1;
  bool sameFitScored = align;
  for (int i = 0; i < n; ++i) {
    valid[i] = finiteAt(gt, i);
    const bool observed = valid[i] && finiteAt(pred, i);
    fit[i] = frame[i] && observed;
    scored[i] = score[i] && observed;
    if (fit[i]) { if (firstFit < 0) firstFit = i; ++nFit; }
    if (scored[i]) { if (firstScored < 0) firstScored = i; ++nScored; }
    if (fit[i] != scored[i]) sameFitScored = false;
  }
  if (nScored == 0 || (align && nFit == 0)) return gt;

  // Partition atoms into permutable slots vs fixed residual atoms.
  const size_t nGroups = sg.groups.size();
  std::vector<uint8_t> inSlot(n, 0);
  for (size_t g = 0; g < nGroups; ++g) {
    for (const auto& sl : sg.groups[g]) {
      for (const int idx : sl) inSlot[idx] = 1;
    }
  }
  std::vector<int> fixedAtoms;
  fixedAtoms.reserve(n);
  for (int i = 0; i < n; ++i) if (!inSlot[i]) fixedAtoms.push_back(i);

  // Per-group slot validity compatibility matrix: compat[g][a*m + b] == true iff
  // valid[slot[g][b][k]] == valid[slot[g][a][k]] for all k.
  std::vector<std::vector<uint8_t>> compat(nGroups);
  for (size_t g = 0; g < nGroups; ++g) {
    const auto& grp = sg.groups[g];
    const size_t m = grp.size();
    compat[g].assign(m * m, 1);
    for (size_t a = 0; a < m; ++a) {
      for (size_t b = 0; b < m; ++b) {
        if (a == b) continue;
        const auto& sa = grp[a];
        const auto& sb = grp[b];
        uint8_t ok = 1;
        for (size_t k = 0; k < sa.size(); ++k) {
          if (valid[sb[k]] != valid[sa[k]]) { ok = 0; break; }
        }
        compat[g][a * m + b] = ok;
      }
    }
  }

  // Generate per-group lexicographic permutations (identical to permutationsOf(0..m-1)).
  std::vector<std::vector<std::vector<int>>> groupPerms(nGroups);
  for (size_t g = 0; g < nGroups; ++g) {
    const size_t m = sg.groups[g].size();
    std::vector<int> p(m);
    std::iota(p.begin(), p.end(), 0);
    do { groupPerms[g].push_back(p); } while (std::next_permutation(p.begin(), p.end()));
  }

  // Enumerate all valid compact candidate indices in the exact order of `subunitCandidates`:
  // group 0 varies fastest (innermost), group nGroups-1 varies slowest (outermost).
  struct CompactCand {
    std::vector<int> permIdx;  // permIdx[g] indexes groupPerms[g]
  };
  std::vector<CompactCand> validCands;
  {
    std::vector<size_t> strides(nGroups, 1);
    for (size_t g = 1; g < nGroups; ++g) strides[g] = strides[g - 1] * groupPerms[g - 1].size();
    validCands.reserve((size_t)sg.totalCount);
    std::vector<int> cur(nGroups);
    for (int64_t ci = 0; ci < sg.totalCount; ++ci) {
      bool ok = true;
      for (size_t g = 0; g < nGroups; ++g) {
        const int pi = (int)(((size_t)ci / strides[g]) % groupPerms[g].size());
        cur[g] = pi;
        const size_t m = sg.groups[g].size();
        const auto& p = groupPerms[g][pi];
        for (size_t a = 0; a < m; ++a) {
          if (!compat[g][a * m + (size_t)p[a]]) { ok = false; break; }
        }
        if (!ok) break;
      }
      if (ok) validCands.push_back({cur});
    }
  }
  if (validCands.size() <= 1) return gt;

  // Constant mobile centroid (exact anchor-shifted arithmetic of superpose::superimpose)
  // and well-conditioned coordinate shifts to prevent catastrophic cancellation.
  double mobileCenter[3] = {0, 0, 0};
  double mSum[3] = {0, 0, 0};
  double gt0[3] = {0, 0, 0};
  if (align) {
    const double m0[3] = {pred[firstFit * 3], pred[firstFit * 3 + 1], pred[firstFit * 3 + 2]};
    for (int i = firstFit; i < n; ++i) {
      if (!fit[i]) continue;
      for (int k = 0; k < 3; ++k) mobileCenter[k] += pred[i * 3 + k] - m0[k];
    }
    for (int k = 0; k < 3; ++k) mobileCenter[k] = m0[k] + mobileCenter[k] / (double)nFit;
    // Mean of gt over fit atoms as shift origin gt0 (keeps all shifted values O(diameter)).
    const double gAnchor[3] = {gt[firstFit * 3], gt[firstFit * 3 + 1], gt[firstFit * 3 + 2]};
    for (int i = firstFit; i < n; ++i) {
      if (!fit[i]) continue;
      for (int k = 0; k < 3; ++k) gt0[k] += gt[i * 3 + k] - gAnchor[k];
    }
    for (int k = 0; k < 3; ++k) gt0[k] = gAnchor[k] + gt0[k] / (double)nFit;
  } else {
    const double pAnchor[3] = {pred[firstScored * 3], pred[firstScored * 3 + 1], pred[firstScored * 3 + 2]};
    for (int i = firstScored; i < n; ++i) {
      if (!scored[i]) continue;
      for (int k = 0; k < 3; ++k) mobileCenter[k] += pred[i * 3 + k] - pAnchor[k];
    }
    for (int k = 0; k < 3; ++k) mobileCenter[k] = pAnchor[k] + mobileCenter[k] / (double)nScored;
    for (int k = 0; k < 3; ++k) gt0[k] = mobileCenter[k];
  }

  // Pre-shift pred and gt once in O(N).
  std::vector<double> uCoord((size_t)n * 3, 0.0), vCoord((size_t)n * 3, 0.0);
  double Usum[3] = {0, 0, 0};
  double Usq = 0.0, UfitSq = 0.0;
  for (int i = 0; i < n; ++i) {
    if (fit[i] || scored[i]) {
      const double ux = pred[i * 3 + 0] - mobileCenter[0];
      const double uy = pred[i * 3 + 1] - mobileCenter[1];
      const double uz = pred[i * 3 + 2] - mobileCenter[2];
      uCoord[i * 3 + 0] = ux; uCoord[i * 3 + 1] = uy; uCoord[i * 3 + 2] = uz;
      if (fit[i]) {
        mSum[0] += ux; mSum[1] += uy; mSum[2] += uz;
        UfitSq += ux * ux + uy * uy + uz * uz;
      }
      if (scored[i]) {
        Usum[0] += ux; Usum[1] += uy; Usum[2] += uz;
        Usq += ux * ux + uy * uy + uz * uz;
      }
    }
    if (valid[i]) {
      vCoord[i * 3 + 0] = gt[i * 3 + 0] - gt0[0];
      vCoord[i * 3 + 1] = gt[i * 3 + 1] - gt0[1];
      vCoord[i * 3 + 2] = gt[i * 3 + 2] - gt0[2];
    }
  }

  struct BlockMoments {
    double muFit[3] = {0, 0, 0};
    double MFit[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    double Vsum[3] = {0, 0, 0};
    double Qsc = 0.0;
    double Qfit = 0.0;
    double Csc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  };

  auto accumPair = [&](BlockMoments& bm, int dstAtom, int srcAtom) {
    const double vx = vCoord[srcAtom * 3 + 0];
    const double vy = vCoord[srcAtom * 3 + 1];
    const double vz = vCoord[srcAtom * 3 + 2];
    if (align && fit[dstAtom]) {
      const double ux = uCoord[dstAtom * 3 + 0];
      const double uy = uCoord[dstAtom * 3 + 1];
      const double uz = uCoord[dstAtom * 3 + 2];
      bm.muFit[0] += vx; bm.muFit[1] += vy; bm.muFit[2] += vz;
      bm.Qfit += vx * vx + vy * vy + vz * vz;
      bm.MFit[0] += ux * vx; bm.MFit[1] += ux * vy; bm.MFit[2] += ux * vz;
      bm.MFit[3] += uy * vx; bm.MFit[4] += uy * vy; bm.MFit[5] += uy * vz;
      bm.MFit[6] += uz * vx; bm.MFit[7] += uz * vy; bm.MFit[8] += uz * vz;
    }
    if (scored[dstAtom]) {
      bm.Qsc += vx * vx + vy * vy + vz * vz;
      if (!sameFitScored) {
        const double ux = uCoord[dstAtom * 3 + 0];
        const double uy = uCoord[dstAtom * 3 + 1];
        const double uz = uCoord[dstAtom * 3 + 2];
        bm.Vsum[0] += vx; bm.Vsum[1] += vy; bm.Vsum[2] += vz;
        if (align) {
          bm.Csc[0] += ux * vx; bm.Csc[1] += ux * vy; bm.Csc[2] += ux * vz;
          bm.Csc[3] += uy * vx; bm.Csc[4] += uy * vy; bm.Csc[5] += uy * vz;
          bm.Csc[6] += uz * vx; bm.Csc[7] += uz * vy; bm.Csc[8] += uz * vz;
        } else {
          bm.Csc[0] += ux * vx;
          bm.Csc[4] += uy * vy;
          bm.Csc[8] += uz * vz;
        }
      }
    }
  };

  // Fixed residual atoms contribution (computed once).
  BlockMoments fixedBm;
  for (const int i : fixedAtoms) accumPair(fixedBm, i, i);

  // Precompute O(K^2) slot-pair block moments once in O(K * N_active).
  // Pack active coordinates per slot contiguously so the inner cross-covariance loop is branch-free.
  std::vector<std::vector<BlockMoments>> pairBm(nGroups);
  for (size_t g = 0; g < nGroups; ++g) {
    const auto& grp = sg.groups[g];
    const size_t m = grp.size();
    const size_t slLen = grp[0].size();
    pairBm[g].resize(m * m);

    if (sameFitScored) {
      // Common fast path (align == true && fit == scored): only positions where slot `a` is fit matter.
      auto isContiguous = [](const std::vector<int>& sl) -> bool {
        if (sl.empty()) return true;
        const int base = sl[0];
        if (sl.back() - base + 1 != (int)sl.size()) return false;
        for (size_t k = 1; k < sl.size(); ++k) if (sl[k] != base + (int)k) return false;
        return true;
      };
      std::vector<uint8_t> slotContig(m, 0);
      std::vector<std::vector<size_t>> activePos(m);
      std::vector<std::vector<double>> packV(m);
      for (size_t a = 0; a < m; ++a) {
        slotContig[a] = isContiguous(grp[a]) ? 1 : 0;
        activePos[a].reserve(slLen);
        for (size_t k = 0; k < slLen; ++k) if (fit[grp[a][k]]) activePos[a].push_back(k);
        if (!slotContig[a]) {
          packV[a].resize(slLen * 3);
          const auto& sb = grp[a];
          for (size_t k = 0; k < slLen; ++k) {
            const int idx = sb[k];
            packV[a][k * 3 + 0] = vCoord[idx * 3 + 0];
            packV[a][k * 3 + 1] = vCoord[idx * 3 + 1];
            packV[a][k * 3 + 2] = vCoord[idx * 3 + 2];
          }
        }
      }
      std::vector<double> packU, packVb;
      for (size_t a = 0; a < m; ++a) {
        const auto& ap = activePos[a];
        const size_t na = ap.size();
        if (na == 0) continue;
        const bool dense = (na == slLen);
        const double* uPtr = nullptr;
        if (dense && slotContig[a]) {
          uPtr = uCoord.data() + (size_t)grp[a][0] * 3;
        } else {
          packU.resize(na * 3);
          const auto& sa = grp[a];
          for (size_t p = 0; p < na; ++p) {
            const int idx = sa[ap[p]];
            packU[p * 3 + 0] = uCoord[idx * 3 + 0];
            packU[p * 3 + 1] = uCoord[idx * 3 + 1];
            packU[p * 3 + 2] = uCoord[idx * 3 + 2];
          }
          uPtr = packU.data();
        }
        for (size_t b = 0; b < m; ++b) {
          if (!compat[g][a * m + b]) continue;
          const double* vPtr = nullptr;
          if (dense && slotContig[b]) {
            vPtr = vCoord.data() + (size_t)grp[b][0] * 3;
          } else if (dense) {
            vPtr = packV[b].data();
          } else {
            packVb.resize(na * 3);
            const auto& sb = grp[b];
            for (size_t p = 0; p < na; ++p) {
              const int idx = sb[ap[p]];
              packVb[p * 3 + 0] = vCoord[idx * 3 + 0];
              packVb[p * 3 + 1] = vCoord[idx * 3 + 1];
              packVb[p * 3 + 2] = vCoord[idx * 3 + 2];
            }
            vPtr = packVb.data();
          }
          double mu0 = 0, mu1 = 0, mu2 = 0, qsc = 0;
          double m00 = 0, m01 = 0, m02 = 0, m10 = 0, m11 = 0, m12 = 0, m20 = 0, m21 = 0, m22 = 0;
          for (size_t p = 0; p < na; ++p) {
            const double ux = uPtr[p * 3 + 0], uy = uPtr[p * 3 + 1], uz = uPtr[p * 3 + 2];
            const double vx = vPtr[p * 3 + 0], vy = vPtr[p * 3 + 1], vz = vPtr[p * 3 + 2];
            mu0 += vx; mu1 += vy; mu2 += vz;
            qsc += vx * vx + vy * vy + vz * vz;
            m00 += ux * vx; m01 += ux * vy; m02 += ux * vz;
            m10 += uy * vx; m11 += uy * vy; m12 += uy * vz;
            m20 += uz * vx; m21 += uz * vy; m22 += uz * vz;
          }
          BlockMoments& bm = pairBm[g][a * m + b];
          bm.muFit[0] = mu0; bm.muFit[1] = mu1; bm.muFit[2] = mu2;
          bm.Qsc = qsc;
          bm.Qfit = qsc;
          bm.MFit[0] = m00; bm.MFit[1] = m01; bm.MFit[2] = m02;
          bm.MFit[3] = m10; bm.MFit[4] = m11; bm.MFit[5] = m12;
          bm.MFit[6] = m20; bm.MFit[7] = m21; bm.MFit[8] = m22;
        }
      }
    } else {
      for (size_t a = 0; a < m; ++a) {
        const auto& sa = grp[a];
        std::vector<size_t> activePos;
        activePos.reserve(slLen);
        for (size_t k = 0; k < slLen; ++k) if (fit[sa[k]] || scored[sa[k]]) activePos.push_back(k);
        for (size_t b = 0; b < m; ++b) {
          if (!compat[g][a * m + b]) continue;
          const auto& sb = grp[b];
          BlockMoments& bm = pairBm[g][a * m + b];
          for (const size_t k : activePos) accumPair(bm, sa[k], sb[k]);
        }
      }
    }
  }

  // Evaluate every valid compact candidate in O(K) via bilinear tensor contraction.
  const size_t nValid = validCands.size();
  std::vector<double> approxErr(nValid, INFINITY);
  std::vector<uint8_t> candUncertain(nValid, 0);
  double bestApprox = INFINITY;
  double maxVsq = 0.0, maxDNorm2 = 0.0;
  const double invNFit = align ? (1.0 / (double)nFit) : 0.0;
  const double invNScored = 1.0 / (double)nScored;

  for (size_t ci = 0; ci < nValid; ++ci) {
    double muFit[3] = {fixedBm.muFit[0], fixedBm.muFit[1], fixedBm.muFit[2]};
    double MFit[9];
    for (int k = 0; k < 9; ++k) MFit[k] = fixedBm.MFit[k];
    double Vsum[3] = {fixedBm.Vsum[0], fixedBm.Vsum[1], fixedBm.Vsum[2]};
    double Vsq = fixedBm.Qsc;
    double VfitSq = sameFitScored ? fixedBm.Qsc : fixedBm.Qfit;
    double Csc[9];
    for (int k = 0; k < 9; ++k) Csc[k] = fixedBm.Csc[k];

    for (size_t g = 0; g < nGroups; ++g) {
      const size_t m = sg.groups[g].size();
      const auto& p = groupPerms[g][validCands[ci].permIdx[g]];
      for (size_t a = 0; a < m; ++a) {
        const BlockMoments& bm = pairBm[g][a * m + (size_t)p[a]];
        Vsq += bm.Qsc;
        if (align) {
          muFit[0] += bm.muFit[0]; muFit[1] += bm.muFit[1]; muFit[2] += bm.muFit[2];
          if (!sameFitScored) VfitSq += bm.Qfit;
          for (int k = 0; k < 9; ++k) MFit[k] += bm.MFit[k];
        }
        if (!sameFitScored) {
          Vsum[0] += bm.Vsum[0]; Vsum[1] += bm.Vsum[1]; Vsum[2] += bm.Vsum[2];
          if (align) {
            for (int k = 0; k < 9; ++k) Csc[k] += bm.Csc[k];
          } else {
            Csc[0] += bm.Csc[0]; Csc[4] += bm.Csc[4]; Csc[8] += bm.Csc[8];
          }
        }
      }
    }
    if (sameFitScored) VfitSq = Vsq;
    if (Vsq > maxVsq) maxVsq = Vsq;

    double sse = INFINITY;
    bool unc = false;
    if (!align) {
      sse = Usq + Vsq - 2.0 * (Csc[0] + Csc[4] + Csc[8]);
    } else {
      const double dBar[3] = {muFit[0] * invNFit, muFit[1] * invNFit, muFit[2] * invNFit};
      const double fixedCenter[3] = {gt0[0] + dBar[0], gt0[1] + dBar[1], gt0[2] + dBar[2]};
      double h[9];
      double hMax = 0.0;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          const double hij = MFit[r * 3 + c] - mSum[r] * dBar[c];
          h[r * 3 + c] = hij;
          hMax = std::max(hMax, std::fabs(hij));
        }
      }
      const double covScale = std::sqrt(UfitSq * VfitSq);
      if (!(covScale >= 0.0) || hMax <= 1e-6 * covScale) unc = true;
      const superpose::Fit f = superpose::fitFromCovariance(h, fixedCenter, mobileCenter, &unc);
      const double* R = f.R;
      const double* C = sameFitScored ? MFit : Csc;
      const double* Vs = sameFitScored ? muFit : Vsum;
      const double ru[3] = {
          R[0] * Usum[0] + R[1] * Usum[1] + R[2] * Usum[2],
          R[3] * Usum[0] + R[4] * Usum[1] + R[5] * Usum[2],
          R[6] * Usum[0] + R[7] * Usum[1] + R[8] * Usum[2]};
      const double traceRC =
          R[0] * C[0] + R[1] * C[3] + R[2] * C[6] +
          R[3] * C[1] + R[4] * C[4] + R[5] * C[7] +
          R[6] * C[2] + R[7] * C[5] + R[8] * C[8];
      const double dNorm2 = dBar[0] * dBar[0] + dBar[1] * dBar[1] + dBar[2] * dBar[2];
      if (dNorm2 > maxDNorm2) maxDNorm2 = dNorm2;
      const double dDotDiff =
          dBar[0] * (ru[0] - Vs[0]) + dBar[1] * (ru[1] - Vs[1]) + dBar[2] * (ru[2] - Vs[2]);
      sse = Usq + Vsq + (double)nScored * dNorm2 + 2.0 * dDotDiff - 2.0 * traceRC;
    }
    const double err = sse * invNScored;
    if (!std::isfinite(err)) unc = true;
    approxErr[ci] = err;
    candUncertain[ci] = unc ? 1 : 0;
    if (!unc && err < bestApprox) bestApprox = err;
  }

  // Exact certification margin (conservative by >1e5x over fp64 roundoff).
  const double scaleTerm = (Usq + maxVsq + (double)nScored * maxDNorm2) * invNScored;
  const double margin = 1e-8 * scaleTerm + 1e-8;
  std::vector<size_t> survivors;
  for (size_t ci = 0; ci < nValid; ++ci) {
    if (candUncertain[ci] || approxErr[ci] <= bestApprox + 2.0 * margin) survivors.push_back(ci);
  }

  size_t winner = 0;
  if (survivors.size() == 1 && !candUncertain[survivors[0]]) {
    winner = survivors[0];
  } else {
    // Exact reference evaluation over the tiny tied/uncertain shortlist in original order.
    std::vector<int> candMap(n);
    std::vector<double> target((size_t)n * 3);
    double bestExact = INFINITY;
    for (const size_t ci : survivors) {
      std::iota(candMap.begin(), candMap.end(), 0);
      for (size_t g = 0; g < nGroups; ++g) {
        const auto& grp = sg.groups[g];
        const auto& p = groupPerms[g][validCands[ci].permIdx[g]];
        for (size_t a = 0; a < grp.size(); ++a) {
          const auto& sa = grp[a];
          const auto& sb = grp[p[a]];
          for (size_t k = 0; k < sa.size(); ++k) candMap[sa[k]] = sb[k];
        }
      }
      for (int i = 0; i < n; ++i) {
        const int s = candMap[i];
        target[i * 3 + 0] = gt[s * 3 + 0];
        target[i * 3 + 1] = gt[s * 3 + 1];
        target[i * 3 + 2] = gt[s * 3 + 2];
      }
      double err = 0;
      if (align) {
        const superpose::Fit f = superpose::superimposeMasked(target, pred, fit);
        const double* R = f.R;
        for (int i = 0; i < n; ++i) {
          if (!scored[i]) continue;
          const double x = pred[i * 3 + 0] - f.mobileCenter[0];
          const double y = pred[i * 3 + 1] - f.mobileCenter[1];
          const double z = pred[i * 3 + 2] - f.mobileCenter[2];
          const double d0 = (x * R[0] + y * R[1] + z * R[2] + f.fixedCenter[0]) - target[i * 3 + 0];
          const double d1 = (x * R[3] + y * R[4] + z * R[5] + f.fixedCenter[1]) - target[i * 3 + 1];
          const double d2 = (x * R[6] + y * R[7] + z * R[8] + f.fixedCenter[2]) - target[i * 3 + 2];
          err += d0 * d0 + d1 * d1 + d2 * d2;
        }
      } else {
        for (int i = 0; i < n; ++i) {
          if (!scored[i]) continue;
          const double d0 = pred[i * 3 + 0] - target[i * 3 + 0];
          const double d1 = pred[i * 3 + 1] - target[i * 3 + 1];
          const double d2 = pred[i * 3 + 2] - target[i * 3 + 2];
          err += d0 * d0 + d1 * d1 + d2 * d2;
        }
      }
      err /= nScored;
      if (err < bestExact) { bestExact = err; winner = ci; }
    }
  }

  std::vector<double> out = gt;
  if (winner != 0) {
    for (size_t g = 0; g < nGroups; ++g) {
      const auto& grp = sg.groups[g];
      const auto& p = groupPerms[g][validCands[winner].permIdx[g]];
      for (size_t a = 0; a < grp.size(); ++a) {
        if ((size_t)p[a] == a) continue;
        const auto& sa = grp[a];
        const auto& sb = grp[p[a]];
        for (size_t k = 0; k < sa.size(); ++k) {
          const int d = sa[k], s = sb[k];
          out[d * 3 + 0] = gt[s * 3 + 0];
          out[d * 3 + 1] = gt[s * 3 + 1];
          out[d * 3 + 2] = gt[s * 3 + 2];
        }
      }
    }
  }
  return out;
}

}  // namespace symmetry
}  // namespace rfd4p
