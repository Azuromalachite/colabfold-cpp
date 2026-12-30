// Standalone bit-exact (0-ULP) parity and 10-cycle paired ABBA benchmark for rfd4p/src/symmetry.h.
// Build and run from repository root:
//   Debug C++20:   g++ -O1 -std=c++20 -Wall -Wextra -Werror -D_GLIBCXX_ASSERTIONS -D_GLIBCXX_DEBUG -Irfd4p/src rfd4p/src/symmetry_perf_parity_test.cpp -o symmetry_perf_parity_test && ./symmetry_perf_parity_test
//   Release C++20: g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -Irfd4p/src rfd4p/src/symmetry_perf_parity_test.cpp -o symmetry_perf_parity_test && ./symmetry_perf_parity_test
//   Release C++17: g++ -O2 -DNDEBUG -std=c++17 -Wall -Wextra -Werror -ffp-contract=off -Irfd4p/src rfd4p/src/symmetry_perf_parity_test.cpp -o symmetry_perf_parity_test && ./symmetry_perf_parity_test
#include <symmetry.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

using rfd4p::symmetry::Bond;
using rfd4p::symmetry::View;

constexpr double kPi = 3.14159265358979323846;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint64_t f64Bits(double x) {
  uint64_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

bool rawExactDouble(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return f64Bits(a) == f64Bits(b);
}

void requireBitExactDoubleVec(const std::vector<double>& a, const std::vector<double>& b, const char* label) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
    std::exit(1);
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (!rawExactDouble(a[i], b[i])) {
      std::fprintf(stderr, "FAIL [%s] idx=%zu: opt=%.17g (0x%016llx) ref=%.17g (0x%016llx)\n",
                   label, i, a[i], (unsigned long long)f64Bits(a[i]),
                   b[i], (unsigned long long)f64Bits(b[i]));
      std::exit(1);
    }
  }
}

void requireExactU8Vec(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const char* label) {
  if (a.size() != b.size() || (!a.empty() && std::memcmp(a.data(), b.data(), a.size()) != 0)) {
    std::fprintf(stderr, "FAIL [%s]: uint8_t vector mismatch (sizes %zu vs %zu)\n", label, a.size(), b.size());
    std::exit(1);
  }
}

void requireExactIntVec(const std::vector<int>& a, const std::vector<int>& b, const char* label) {
  if (a.size() != b.size() || (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(int)) != 0)) {
    std::fprintf(stderr, "FAIL [%s]: int vector mismatch (sizes %zu vs %zu)\n", label, a.size(), b.size());
    std::exit(1);
  }
}

void requireExactPermList(const std::vector<std::vector<int>>& a,
                          const std::vector<std::vector<int>>& b, const char* label) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL [%s]: perm list size mismatch %zu vs %zu\n", label, a.size(), b.size());
    std::exit(1);
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      std::fprintf(stderr, "FAIL [%s]: perm[%zu] mismatch\n", label, i);
      std::exit(1);
    }
  }
}

void requireExactUnitList(const std::vector<std::vector<std::vector<int>>>& a,
                          const std::vector<std::vector<std::vector<int>>>& b, const char* label) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL [%s]: unit list size mismatch %zu vs %zu\n", label, a.size(), b.size());
    std::exit(1);
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      std::fprintf(stderr, "FAIL [%s]: unit[%zu] mismatch\n", label, i);
      std::exit(1);
    }
  }
}

// ============================================================================
// Verbatim baseline oracle copied from origin/faster (4014fd17) symmetry.h
// ============================================================================
namespace ref {

using namespace rfd4p::symmetry;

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

  std::vector<double> uniqLabels;
  bool anyNan = false;
  auto labelIdOf = [&](double v) -> int {
    if (std::isnan(v)) { anyNan = true; return -1; }
    if (v == 0.0) v = 0.0;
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

  if (numClasses == n) return {identity};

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

inline std::vector<uint8_t> conjugatedBonds(const std::vector<std::string>& element,
                                            std::vector<int> charge, const std::vector<Bond>& bonds) {
  const int n = (int)element.size();
  if ((int)charge.size() != n) throw std::invalid_argument("conjugatedBonds: charge size mismatch");
  std::vector<FastPeriodic> ptab(n);
  std::vector<uint8_t> isEarly(n);
  for (int i = 0; i < n; ++i) {
    ptab[i] = fastPeriodic(element[i]);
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

inline std::vector<double> normalizedBondOrders(const std::vector<std::string>& element,
                                                const std::vector<int>& charge,
                                                const std::vector<Bond>& bonds,
                                                const std::vector<int>& nHeavy) {
  const int n = (int)element.size();
  std::vector<double> raw(bonds.size()), orders(bonds.size());
  for (size_t k = 0; k < bonds.size(); ++k) raw[k] = orders[k] = bondOrder(bonds[k].type);
  const std::vector<uint8_t> conj = ref::conjugatedBonds(element, charge, bonds);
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
    for (size_t a = 0; a < adjacent.size(); ++a) {
      const int nb = adjacent[a].first;
      if (nHeavy[nb] != 1 || element[nb] == "C") continue;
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

inline std::vector<std::vector<int>> automorphisms(const std::vector<std::string>& colour,
                                                   const std::vector<Bond>& edges,
                                                   const std::vector<double>& labels, int max = 1000) {
  const int n = (int)colour.size();
  std::vector<int> initCls(n);
  std::unordered_map<std::string, int> colId;
  colId.reserve((size_t)n * 2 + 1);
  for (int i = 0; i < n; ++i) {
    auto [it, inserted] = colId.emplace(colour[i], (int)colId.size());
    (void)inserted;
    initCls[i] = it->second;
  }
  return automorphismsCore(initCls, edges, labels, max);
}

struct UnitSig {
  int n = 0;
  std::vector<int> atoms;
  std::vector<int> bonds;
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
      if (ua >= 0 && ua == atomUnit[b.j]) up.unitBonds[ua].push_back({atomLocal[b.i], atomLocal[b.j], b.type});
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
    if (ua >= 0 && ua == atomUnit[b.j]) up.unitBonds[ua].push_back({atomLocal[b.i], atomLocal[b.j], b.type});
  }
}

inline const std::vector<std::vector<int>>& solveUnitCached(
    const View& v, const UnitPartition& up, size_t u, int max,
    std::unordered_map<UnitSig, std::vector<std::vector<int>>, UnitSigHash>& cache) {
  const auto& indices = up.units[u];
  const auto& bonds = up.unitBonds[u];
  const int m = (int)indices.size();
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
  struct ColorKey {
    int elemId, heavy, rank;
    bool operator==(const ColorKey& o) const { return elemId == o.elemId && heavy == o.heavy && rank == o.rank; }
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
  element.reserve(m); charge.reserve(m); nHeavy.reserve(m);
  std::unordered_map<ColorKey, int, ColorKeyHash> colMap;
  colMap.reserve((size_t)m * 2 + 1);
  for (int k = 0; k < m; ++k) {
    const int g = indices[k];
    element.push_back(v.element[g]);
    charge.push_back(v.charge[g]);
    nHeavy.push_back(up.heavy[g]);
    const int rank = sig.atoms[k * 4 + 3];
    auto [cit, cins] = colMap.emplace(ColorKey{up.elemId[g], up.heavy[g], rank}, (int)colMap.size());
    (void)cins;
    initCls[k] = cit->second;
  }
  const std::vector<double> orders = ref::normalizedBondOrders(element, charge, bonds, nHeavy);
  auto perms = ref::automorphismsCore(initCls, bonds, orders, max);
  return cache.emplace(std::move(sig), std::move(perms)).first->second;
}

inline std::vector<std::vector<std::vector<int>>> automorphismUnits(const View& v, int max = 1000) {
  std::vector<std::vector<std::vector<int>>> out;
  if (v.n == 0) return out;
  const UnitPartition up = buildUnitPartition(v);
  std::unordered_map<UnitSig, std::vector<std::vector<int>>, UnitSigHash> cache;
  cache.reserve(64);
  out.reserve(up.units.size());
  for (size_t u = 0; u < up.units.size(); ++u) {
    const auto& indices = up.units[u];
    const auto& localPerms = solveUnitCached(v, up, u, max, cache);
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
  const rfd4p::superpose::Fit fit = useFit ? rfd4p::superpose::superimposeMasked(gt, pred, frame) : rfd4p::superpose::Fit{};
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
  UnitPartition up = buildUnitPartition(view, false);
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
    if (hasCandidatePair) { candUnit[u] = 1; anyCandUnit = true; }
  }
  if (!anyCandUnit) return gt;
  bucketUnitBonds(view, up, candUnit);
  std::unordered_map<UnitSig, std::vector<std::vector<int>>, UnitSigHash> cache;
  cache.reserve(64);
  std::vector<UnitPermEntry> activeUnits;
  for (size_t u = 0; u < up.units.size(); ++u) {
    if (!candUnit[u]) continue;
    const auto& localPerms = solveUnitCached(view, up, u, 1000, cache);
    if (localPerms.size() > 1) activeUnits.push_back({up.units[u], &localPerms});
  }
  if (activeUnits.empty()) return gt;
  std::vector<uint8_t> frame(n);
  int nFrame = 0;
  for (int i = 0; i < n; ++i) {
    const bool f = frameMask ? (*frameMask)[i] : (gtMask[i] && (!atomClasses || (*atomClasses)[i] >= 0));
    frame[i] = f && gtMask[i];
    nFrame += frame[i];
  }
  const bool useFit = nFrame >= 3;
  const rfd4p::superpose::Fit fit = useFit ? rfd4p::superpose::superimposeMasked(gt, pred, frame) : rfd4p::superpose::Fit{};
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
    rest.erase(rest.begin() + static_cast<std::ptrdiff_t>(k));
    std::vector<std::vector<int>> sub;
    permutationsOf(rest, sub);
    for (auto& p : sub) {
      p.insert(p.begin(), items[k]);
      out.push_back(p);
    }
  }
}

struct SubunitGroups {
  std::vector<std::vector<std::vector<int>>> groups;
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

inline std::vector<std::vector<int>> subunitCandidates(const View& v, const std::vector<int>& classes, int limit) {
  const int n = v.n;
  std::vector<int> identity(n);
  for (int i = 0; i < n; ++i) identity[i] = i;
  const SubunitGroups sg = extractSubunitGroups(v, classes, limit);
  if (sg.totalCount == 1) return {identity};
  std::vector<std::vector<std::vector<int>>> assignments = {{}};
  for (const auto& g : sg.groups) {
    std::vector<int> ks(g.size());
    for (size_t k = 0; k < g.size(); ++k) ks[k] = (int)k;
    std::vector<std::vector<int>> orders;
    ref::permutationsOf(ks, orders);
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

inline std::vector<double> permuteGtSubunits(const std::vector<double>& pred, const std::vector<double>& gt,
                                             const View& v, const std::vector<uint8_t>& frame,
                                             const std::vector<uint8_t>& score, bool align = true,
                                             int maxPermutations = 720) {
  const int n = v.n;
  std::vector<int> classes(n);
  for (int i = 0; i < n; ++i) classes[i] = (align && frame[i] ? 1 : 0) + 2 * (score[i] ? 1 : 0);
  const std::vector<std::vector<int>> candidates = ref::subunitCandidates(v, classes, maxPermutations);
  if (candidates.size() == 1) return gt;
  std::vector<uint8_t> valid(n), fit(n), scored(n);
  bool anyScored = false, anyFit = false;
  for (int i = 0; i < n; ++i) {
    valid[i] = finiteAt(gt, i);
    const bool observed = valid[i] && finiteAt(pred, i);
    fit[i] = frame[i] && observed;
    scored[i] = score[i] && observed;
    anyScored |= scored[i];
    anyFit |= fit[i];
  }
  if (!anyScored || (align && !anyFit)) return gt;
  const std::vector<int>* best = &candidates[0];
  double bestErr = INFINITY;
  for (const auto& cand : candidates) {
    bool same = true;
    for (int i = 0; i < n && same; ++i) same = valid[cand[i]] == valid[i];
    if (!same) continue;
    std::vector<double> target((size_t)n * 3);
    for (int i = 0; i < n; ++i) for (int c = 0; c < 3; ++c) target[i * 3 + c] = gt[cand[i] * 3 + c];
    const std::vector<double> fitted = align ? superimposeOn(pred, target, fit) : pred;
    double err = 0;
    int count = 0;
    for (int i = 0; i < n; ++i) {
      if (!scored[i]) continue;
      ++count;
      for (int c = 0; c < 3; ++c) {
        const double d = fitted[i * 3 + c] - target[i * 3 + c];
        err += d * d;
      }
    }
    err /= count;
    if (err < bestErr) { bestErr = err; best = &cand; }
  }
  std::vector<double> out(gt.size());
  for (int i = 0; i < n; ++i) for (int c = 0; c < 3; ++c) out[i * 3 + c] = gt[(*best)[i] * 3 + c];
  return out;
}

}  // namespace ref

// ============================================================================
// Synthetic chemistry & complex builders for parity and benchmarking
// ============================================================================
struct ResDef {
  const char* name;
  std::vector<std::pair<const char*, const char*>> atoms;
  std::vector<std::tuple<int, int, int>> bonds;
};

const std::vector<ResDef>& residueLibrary() {
  using namespace rfd4p::symmetry;
  static const std::vector<ResDef> defs = {
      {"ALA", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"},{"CB","C"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE},{1,4,SINGLE}}},
      {"PHE", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"},{"CB","C"},{"CG","C"},{"CD1","C"},{"CD2","C"},{"CE1","C"},{"CE2","C"},{"CZ","C"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE},{1,4,SINGLE},{4,5,SINGLE},
        {5,6,DOUBLE},{5,7,SINGLE},{6,8,SINGLE},{7,9,DOUBLE},{8,10,DOUBLE},{9,10,SINGLE}}},
      {"ASP", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"},{"CB","C"},{"CG","C"},{"OD1","O"},{"OD2","O"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE},{1,4,SINGLE},{4,5,SINGLE},{5,6,DOUBLE},{5,7,SINGLE}}},
      {"ARG", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"},{"CB","C"},{"CG","C"},{"CD","C"},{"NE","N"},{"CZ","C"},{"NH1","N"},{"NH2","N"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE},{1,4,SINGLE},{4,5,SINGLE},{5,6,SINGLE},{6,7,SINGLE},{7,8,SINGLE},{8,9,DOUBLE},{8,10,SINGLE}}},
      {"VAL", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"},{"CB","C"},{"CG1","C"},{"CG2","C"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE},{1,4,SINGLE},{4,5,SINGLE},{4,6,SINGLE}}},
      {"GLY", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE}}},
      {"TYR", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"},{"CB","C"},{"CG","C"},{"CD1","C"},{"CD2","C"},{"CE1","C"},{"CE2","C"},{"CZ","C"},{"OH","O"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE},{1,4,SINGLE},{4,5,SINGLE},
        {5,6,AROMATIC_DOUBLE},{5,7,AROMATIC_SINGLE},{6,8,AROMATIC_SINGLE},{7,9,AROMATIC_DOUBLE},
        {8,10,AROMATIC_DOUBLE},{9,10,AROMATIC_SINGLE},{10,11,SINGLE}}},
  };
  return defs;
}

struct MolGraph {
  std::vector<std::string> element;
  std::vector<int> charge;
  std::vector<Bond> bonds;
  std::vector<int> nHeavy;
};

MolGraph makeConjugatedRingSystem(int nRings) {
  using namespace rfd4p::symmetry;
  MolGraph g;
  // Build a fused polycyclic aromatic + carboxylate/phosphate-decorated chain of nRings 6-rings.
  // Each ring shares 2 atoms with the previous ring; plus terminal O/N substituents on alternating rings.
  for (int r = 0; r < nRings; ++r) {
    if (r == 0) {
      for (int k = 0; k < 6; ++k) {
        g.element.push_back(k == 2 ? "N" : "C");
        g.charge.push_back(0);
      }
      g.bonds.push_back({0, 1, DOUBLE});
      g.bonds.push_back({1, 2, SINGLE});
      g.bonds.push_back({2, 3, DOUBLE});
      g.bonds.push_back({3, 4, SINGLE});
      g.bonds.push_back({4, 5, DOUBLE});
      g.bonds.push_back({5, 0, SINGLE});
    } else {
      const int prevTop = (int)g.element.size() - 4;
      const int prevBot = (int)g.element.size() - 3;
      const int base = (int)g.element.size();
      for (int k = 0; k < 4; ++k) {
        g.element.push_back((r % 3 == 0 && k == 1) ? "N" : "C");
        g.charge.push_back(0);
      }
      g.bonds.push_back({prevTop, base + 0, SINGLE});
      g.bonds.push_back({base + 0, base + 1, DOUBLE});
      g.bonds.push_back({base + 1, base + 2, SINGLE});
      g.bonds.push_back({base + 2, base + 3, DOUBLE});
      g.bonds.push_back({base + 3, prevBot, SINGLE});
      if (r % 2 == 1) {
        // Attach a carboxylate group (-COO-) to base+1
        const int cIdx = (int)g.element.size();
        g.element.push_back("C"); g.charge.push_back(0);
        g.element.push_back("O"); g.charge.push_back(0);
        g.element.push_back("O"); g.charge.push_back(-1);
        g.bonds.push_back({base + 1, cIdx, SINGLE});
        g.bonds.push_back({cIdx, cIdx + 1, DOUBLE});
        g.bonds.push_back({cIdx, cIdx + 2, SINGLE});
      }
    }
  }
  const int n = (int)g.element.size();
  g.nHeavy.assign(n, 0);
  for (const Bond& b : g.bonds) {
    if (g.element[b.i] != "H" && g.element[b.j] != "H") {
      ++g.nHeavy[b.i];
      ++g.nHeavy[b.j];
    }
  }
  return g;
}

struct ComplexCase {
  View view;
  std::vector<double> gt, pred;
  std::vector<uint8_t> frame, score;
};

ComplexCase makeMultiGroupComplex(const std::vector<int>& groupCopies, int resPerCopy,
                                  int nSymLigands, uint64_t seed, bool interleaveMols = false,
                                  bool negativeMolIds = false, bool addNegZero = false) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  const auto& defs = residueLibrary();
  ComplexCase cc;
  View& v = cc.view;

  struct AtomEntry {
    std::string element, chainId, chainIid, insCode, resName, atomName, pnUnit;
    int charge, resId, molIid, molEntity;
    uint8_t isPolymer;
    double gx, gy, gz, px, py, pz;
    uint8_t fr, sc;
  };
  std::vector<std::vector<AtomEntry>> molAtomList;
  std::vector<std::vector<Bond>> molBondList;

  int nextMolSeq = 0;
  int nextEntity = 1;
  for (size_t gIdx = 0; gIdx < groupCopies.size(); ++gIdx) {
    const int copies = groupCopies[gIdx];
    const int ent = nextEntity++;
    std::vector<int> seq((size_t)resPerCopy);
    for (int r = 0; r < resPerCopy; ++r) {
      seq[(size_t)r] = (int)((r * 3 + (int)gIdx * 2 + (int)(seed % 7)) % (int)defs.size());
    }
    std::vector<double> proto;
    for (int r = 0; r < resPerCopy; ++r) {
      const double t = r * 0.4 + (double)gIdx * 2.1;
      const double cx = 10.0 + 4.0 * std::cos(t) + 0.2 * r;
      const double cy = 4.0 * std::sin(t);
      const double cz = 1.6 * r + (double)gIdx * 12.0;
      const auto& def = defs[(size_t)seq[(size_t)r]];
      for (size_t a = 0; a < def.atoms.size(); ++a) {
        const double ang = (double)a * 1.1;
        proto.push_back(cx + 1.3 * std::cos(ang) + 0.2 * nd(rng));
        proto.push_back(cy + 1.3 * std::sin(ang) + 0.2 * nd(rng));
        proto.push_back(cz + 0.35 * ((double)a - 2.0) + 0.2 * nd(rng));
      }
    }
    for (int c = 0; c < copies; ++c) {
      const int molId = negativeMolIds ? (c == 0 && gIdx == 0 ? INT_MIN : (c == 1 && gIdx == 0 ? INT_MAX : -(nextMolSeq * 7 + 3)))
                                       : (nextMolSeq + 1);
      ++nextMolSeq;
      const std::string ch = "C" + std::to_string(nextMolSeq);
      const double ang = 2.0 * kPi * c / std::max(1, copies);
      const double cg = std::cos(ang), sg = std::sin(ang);
      const double angP = 2.0 * kPi * ((c + 1) % std::max(1, copies)) / std::max(1, copies);
      const double cp = std::cos(angP), sp = std::sin(angP);

      std::vector<AtomEntry> atoms;
      std::vector<Bond> bonds;
      size_t pOff = 0;
      int prevC = -1;
      for (int r = 0; r < resPerCopy; ++r) {
        const auto& def = defs[(size_t)seq[(size_t)r]];
        const int base = (int)atoms.size();
        for (size_t a = 0; a < def.atoms.size(); ++a) {
          const double px = proto[pOff], py = proto[pOff + 1], pz = proto[pOff + 2];
          pOff += 3;
          double gx = cg * px - sg * py;
          double gy = sg * px + cg * py;
          double gz = pz + 0.2 * (c + 1) * std::sin(r * 0.3);
          if (addNegZero && r == 0 && a == 0) { gx = -0.0; gy = -0.0; }
          const double rx = cp * px - sp * py + 3.0 + 0.4 * nd(rng);
          const double ry = sp * px + cp * py - 2.0 + 0.4 * nd(rng);
          const double rz = pz + 1.5 + 0.4 * nd(rng);
          atoms.push_back({def.atoms[a].second, ch, ch + "_1", "", def.name, def.atoms[a].first,
                           ch + "_1", 0, r + 1, molId, ent, 1, gx, gy, gz, rx, ry, rz, 1, 1});
        }
        for (const auto& [bi, bj, bt] : def.bonds) bonds.push_back({base + bi, base + bj, bt});
        if (prevC >= 0) bonds.push_back({prevC, base, rfd4p::symmetry::SINGLE});
        prevC = base + 2;
      }
      molAtomList.push_back(std::move(atoms));
      molBondList.push_back(std::move(bonds));
    }
  }

  // Add symmetric non-polymer ligands (benzene-dicarboxylate or PO4-like symmetric ligand).
  for (int l = 0; l < nSymLigands; ++l) {
    const int molId = negativeMolIds ? (-1000 - l) : (1000 + l);
    const int ent = nextEntity;  // all ligands share one entity if nSymLigands >= 2
    const std::string ch = "L" + std::to_string(l + 1);
    std::vector<AtomEntry> atoms;
    std::vector<Bond> bonds;
    // 12-atom symmetric p-phthalic acid (benzene ring + two para -COO- groups, high symmetry!)
    const char* els[12] = {"C","C","C","C","C","C","C","O","O","C","O","O"};
    const int chgs[12]  = { 0,  0,  0,  0,  0,  0,  0,  0, -1,  0,  0, -1};
    for (int k = 0; k < 12; ++k) {
      const double a = k * 0.52 + l * 0.7;
      atoms.push_back({els[k], ch, ch + "_1", "", "TPA", std::string(els[k]) + std::to_string(k),
                       ch + "_1", chgs[k], 1, molId, ent, 0,
                       5.0 * l + 2.0 * std::cos(a), 2.0 * std::sin(a), 0.1 * k,
                       5.0 * l + 2.0 * std::cos(a + kPi) + 0.1 * nd(rng),
                       2.0 * std::sin(a + kPi) + 0.1 * nd(rng), 0.1 * k + 0.1 * nd(rng),
                       0, 1});
    }
    using namespace rfd4p::symmetry;
    bonds = {{0,1,DOUBLE},{1,2,SINGLE},{2,3,DOUBLE},{3,4,SINGLE},{4,5,DOUBLE},{5,0,SINGLE},
             {0,6,SINGLE},{6,7,DOUBLE},{6,8,SINGLE},
             {3,9,SINGLE},{9,10,DOUBLE},{9,11,SINGLE}};
    molAtomList.push_back(std::move(atoms));
    molBondList.push_back(std::move(bonds));
  }

  // Emit atoms into View either contiguously or interleaved across molecules.
  std::vector<std::vector<int>> globalIdx(molAtomList.size());
  for (size_t m = 0; m < molAtomList.size(); ++m) globalIdx[m].resize(molAtomList[m].size(), -1);
  auto emitAtom = [&](size_t m, size_t k) {
    const AtomEntry& e = molAtomList[m][k];
    const int g = v.n++;
    globalIdx[m][k] = g;
    v.element.push_back(e.element);
    v.chainId.push_back(e.chainId);
    v.chainIid.push_back(e.chainIid);
    v.insCode.push_back(e.insCode);
    v.resName.push_back(e.resName);
    v.atomName.push_back(e.atomName);
    v.pnUnit.push_back(e.pnUnit);
    v.charge.push_back(e.charge);
    v.resId.push_back(e.resId);
    v.molIid.push_back(e.molIid);
    v.molEntity.push_back(e.molEntity);
    v.isPolymer.push_back(e.isPolymer);
    cc.gt.push_back(e.gx); cc.gt.push_back(e.gy); cc.gt.push_back(e.gz);
    cc.pred.push_back(e.px); cc.pred.push_back(e.py); cc.pred.push_back(e.pz);
    cc.frame.push_back(e.fr); cc.score.push_back(e.sc);
  };

  if (!interleaveMols) {
    for (size_t m = 0; m < molAtomList.size(); ++m) {
      for (size_t k = 0; k < molAtomList[m].size(); ++k) emitAtom(m, k);
    }
  } else {
    size_t maxLen = 0;
    for (const auto& a : molAtomList) maxLen = std::max(maxLen, a.size());
    for (size_t k = 0; k < maxLen; ++k) {
      for (size_t m = 0; m < molAtomList.size(); ++m) {
        if (k < molAtomList[m].size()) emitAtom(m, k);
      }
    }
  }
  for (size_t m = 0; m < molBondList.size(); ++m) {
    for (const Bond& b : molBondList[m]) {
      v.bonds.push_back({globalIdx[m][(size_t)b.i], globalIdx[m][(size_t)b.j], b.type});
    }
  }
  return cc;
}

// ============================================================================
// Exhaustive bit-exact parity suite
// ============================================================================
int runParityTests() {
  using namespace rfd4p::symmetry;
  int checks = 0;
  std::mt19937_64 rng(20261229ULL);

  // --- 1. conjugatedBonds & normalizedBondOrders ---
  {
    // Empty & single atom
    requireExactU8Vec(conjugatedBonds({}, {}, {}), ref::conjugatedBonds({}, {}, {}), "conj:empty");
    requireBitExactDoubleVec(normalizedBondOrders({}, {}, {}, {}), ref::normalizedBondOrders({}, {}, {}, {}), "nbo:empty");
    requireExactU8Vec(conjugatedBonds({"C"}, {0}, {}), ref::conjugatedBonds({"C"}, {0}, {}), "conj:single_nobond");
    requireBitExactDoubleVec(normalizedBondOrders({"C"}, {0}, {}, {0}), ref::normalizedBondOrders({"C"}, {0}, {}, {0}), "nbo:single_nobond");
    checks += 4;

    // Exception parity
    {
      bool threwOpt = false, threwRef = false;
      try { (void)conjugatedBonds({"C", "O"}, {0}, {}); } catch (const std::invalid_argument&) { threwOpt = true; }
      try { (void)ref::conjugatedBonds({"C", "O"}, {0}, {}); } catch (const std::invalid_argument&) { threwRef = true; }
      require(threwOpt && threwRef, "conj:charge mismatch throw");

      threwOpt = threwRef = false;
      try { (void)conjugatedBonds({"C", "O"}, {0, 0}, {{0, 2, SINGLE}}); } catch (const std::out_of_range&) { threwOpt = true; }
      try { (void)ref::conjugatedBonds({"C", "O"}, {0, 0}, {{0, 2, SINGLE}}); } catch (const std::out_of_range&) { threwRef = true; }
      require(threwOpt && threwRef, "conj:bond OOB high throw");

      threwOpt = threwRef = false;
      try { (void)conjugatedBonds({"C", "O"}, {0, 0}, {{-1, 0, SINGLE}}); } catch (const std::out_of_range&) { threwOpt = true; }
      try { (void)ref::conjugatedBonds({"C", "O"}, {0, 0}, {{-1, 0, SINGLE}}); } catch (const std::out_of_range&) { threwRef = true; }
      require(threwOpt && threwRef, "conj:bond OOB low throw");
      checks += 3;
    }

    // Conjugated ring systems (1, 3, 12 rings)
    for (int nR : {1, 3, 12}) {
      const MolGraph mg = makeConjugatedRingSystem(nR);
      requireExactU8Vec(conjugatedBonds(mg.element, mg.charge, mg.bonds),
                        ref::conjugatedBonds(mg.element, mg.charge, mg.bonds), "conj:rings");
      requireBitExactDoubleVec(normalizedBondOrders(mg.element, mg.charge, mg.bonds, mg.nHeavy),
                               ref::normalizedBondOrders(mg.element, mg.charge, mg.bonds, mg.nHeavy), "nbo:rings");
      checks += 2;
    }

    // Violator charge repair (repairable + unrepairable), early atoms (LI/BE/B/NA/MG/AL/K/CA),
    // carbon +/- charges, unknown elements, triple bond exclusion, self-loops, duplicate bonds, coordination.
    {
      const std::vector<std::string> els = {"LI","BE","B","C","N","O","F","NA","MG","AL","SI","P","S","CL","K","CA","AS","SE","BR","I","FE","ZN",""};
      const int bondTypes[] = {ANY, SINGLE, DOUBLE, TRIPLE, QUADRUPLE, AROMATIC_SINGLE, AROMATIC_DOUBLE, AROMATIC_TRIPLE, COORDINATION, AROMATIC};

      // Explicit unrepairable violator (H with 2 double bonds -> explicitV=4, dv=1, fixed charge=3 -> valence 1+3=4 wait; try B with 10 bonds or C with charge +3)
      {
        std::vector<std::string> e = {"C", "C", "O", "O", "O", "O", "O"};
        std::vector<int> q = {0, 0, 0, 0, 0, 0, 0};
        std::vector<Bond> b = {{0,1,DOUBLE},{0,2,DOUBLE},{0,3,DOUBLE},{0,4,DOUBLE},{0,5,DOUBLE},{0,6,DOUBLE}};
        std::vector<int> nh = {6, 1, 1, 1, 1, 1, 1};
        requireExactU8Vec(conjugatedBonds(e, q, b), ref::conjugatedBonds(e, q, b), "conj:unrepairable");
        requireBitExactDoubleVec(normalizedBondOrders(e, q, b, nh), ref::normalizedBondOrders(e, q, b, nh), "nbo:unrepairable");
        checks += 2;
      }
      // Explicit triple-bond terminal exclusion + carbon terminal exclusion + self-loop + duplicate bond
      {
        std::vector<std::string> e = {"C", "N", "N", "C", "C", "O", "O"};
        std::vector<int> q = {0, 0, 0, 0, 0, 0, -1};
        std::vector<Bond> b = {{0,1,TRIPLE},{0,2,SINGLE},{0,3,SINGLE},{0,4,SINGLE},{0,5,DOUBLE},{0,6,SINGLE},{5,5,DOUBLE},{0,6,SINGLE}};
        std::vector<int> nh = {6, 1, 1, 1, 1, 1, 1};
        requireExactU8Vec(conjugatedBonds(e, q, b), ref::conjugatedBonds(e, q, b), "conj:edgeMix");
        requireBitExactDoubleVec(normalizedBondOrders(e, q, b, nh), ref::normalizedBondOrders(e, q, b, nh), "nbo:edgeMix");
        checks += 2;
      }
      // 200 randomized fuzz chemistry graphs
      for (int t = 0; t < 200; ++t) {
        const int n = 1 + (int)(rng() % 28);
        const int m = (int)(rng() % (size_t)(n * 2 + 1));
        std::vector<std::string> e((size_t)n);
        std::vector<int> q((size_t)n);
        for (int i = 0; i < n; ++i) {
          e[(size_t)i] = els[rng() % els.size()];
          q[(size_t)i] = (int)(rng() % 7) - 3;
        }
        std::vector<Bond> b;
        b.reserve((size_t)m);
        for (int k = 0; k < m; ++k) {
          const int u = (int)(rng() % (size_t)n);
          const int v = (t % 7 == 0 && k == 0) ? u : (int)(rng() % (size_t)n);
          b.push_back({u, v, bondTypes[rng() % 10]});
        }
        std::vector<int> nh((size_t)n, 0);
        for (const Bond& bd : b) {
          if (e[(size_t)bd.i] != "H" && e[(size_t)bd.j] != "H") { ++nh[(size_t)bd.i]; ++nh[(size_t)bd.j]; }
        }
        requireExactU8Vec(conjugatedBonds(e, q, b), ref::conjugatedBonds(e, q, b), "conj:fuzz");
        requireBitExactDoubleVec(normalizedBondOrders(e, q, b, nh),
                                 ref::normalizedBondOrders(e, q, b, nh), "nbo:fuzz");
        checks += 2;
      }
    }
  }

  // --- 2. automorphisms & automorphismsCore ---
  {
    auto checkAuto = [&](const std::vector<std::string>& col, const std::vector<Bond>& edges,
                         const std::vector<double>& labels, int max, const char* lbl) {
      requireExactPermList(automorphisms(col, edges, labels, max),
                           ref::automorphisms(col, edges, labels, max), lbl);
      ++checks;
    };
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    checkAuto({}, {}, {}, 1000, "auto:empty");
    checkAuto({"C"}, {}, {}, 1000, "auto:single");
    checkAuto({"C","C"}, {{0,1,1}}, {1.0}, 0, "auto:max0");
    checkAuto({"C","C"}, {{0,1,1}}, {1.0}, -5, "auto:maxNeg");
    checkAuto({"C","N","O","S"}, {{0,1,1},{1,2,2},{2,3,1}}, {1.0,2.0,1.0}, 1000, "auto:allUnique");
    checkAuto({"C","C","C","C"}, {{0,1,1},{2,3,1}}, {-0.0, +0.0}, 1000, "auto:negZero");
    checkAuto({"C","C","C","C"}, {{0,1,1},{2,3,1}}, {inf, inf}, 1000, "auto:inf");
    checkAuto({"C","C","C","C"}, {{0,1,1},{2,3,1}}, {inf, -inf}, 1000, "auto:posNegInf");
    checkAuto({"C","C","O","O"}, {{0,1,1},{0,2,1},{1,3,1}}, {qnan, 1.0, 1.0}, 1000, "auto:nan");
    checkAuto({"C","C","O","O"}, {{0,1,1},{0,1,2},{0,2,1},{1,3,1}}, {1.0, 2.0, 1.0, 1.0}, 1000, "auto:multigraph");
    checkAuto({"C","C","N","N"}, {{0,0,1},{1,1,1},{0,2,1},{1,3,1},{0,1,2}}, {1.0,1.0,1.0,1.0,2.0}, 1000, "auto:selfloop");

    // K_7 with various caps
    {
      std::vector<std::string> col(7, "C");
      std::vector<Bond> edges;
      for (int i = 0; i < 7; ++i) for (int j = i + 1; j < 7; ++j) edges.push_back({i, j, 1});
      std::vector<double> labels(edges.size(), 1.5);
      for (int cap : {1, 5, 25, 200, 1000}) {
        checkAuto(col, edges, labels, cap, "auto:K7_cap");
      }
    }

    // >255 unique edge labels (forces edgeId32 path on a symmetric graph!)
    {
      const int n = 260;
      std::vector<std::string> col((size_t)n, "C");
      std::vector<Bond> edges;
      std::vector<double> labels;
      // Symmetric pair of chains of 130 vertices with distinct edge labels 1..129, plus 260 extra unique labels on cross-links
      // Actually use 2 identical stars/cycles sharing 256 unique edge labels mirrored between halves:
      // 258 vertices: 0..128 and 129..257; edges (k, k+1) with label k+1, plus chord (k, (k+2)%129) with label 1000+k -> 258 unique labels!
      const int half = 130;
      col.assign((size_t)(half * 2), "C");
      for (int h = 0; h < 2; ++h) {
        const int off = h * half;
        for (int k = 0; k < half; ++k) {
          edges.push_back({off + k, off + (k + 1) % half, 1});
          labels.push_back((double)(k + 1));
          edges.push_back({off + k, off + (k + 2) % half, 2});
          labels.push_back((double)(1000 + k));
        }
      }
      checkAuto(col, edges, labels, 100, "auto:gt255_unique_labels");
    }

    // 150 randomized fuzz graphs (including sparse, dense, disconnected, multigraph, self-loop, NaN)
    for (int t = 0; t < 150; ++t) {
      const int n = 2 + (int)(rng() % 14);
      const int nCols = 1 + (int)(rng() % (size_t)std::min(n, 5));
      std::vector<std::string> col((size_t)n);
      for (int i = 0; i < n; ++i) col[(size_t)i] = "K" + std::to_string(rng() % (size_t)nCols);
      const int m = (int)(rng() % (size_t)(n * 2));
      std::vector<Bond> edges;
      std::vector<double> labels;
      const double labelPool[6] = {1.0, 1.5, 2.0, -0.0, 0.0, inf};
      for (int k = 0; k < m; ++k) {
        const int u = (int)(rng() % (size_t)n);
        const int v = (t % 9 == 0) ? (int)(rng() % (size_t)n) : ((u + 1 + (int)(rng() % (size_t)(n - 1))) % n);
        edges.push_back({u, v, 1});
        labels.push_back((t % 17 == 0 && k == 0) ? qnan : labelPool[rng() % 6]);
      }
      const int cap = (t % 5 == 0) ? 17 : 200;
      checkAuto(col, edges, labels, cap, "auto:fuzz");
    }
  }

  // --- 3. automorphismUnits, atomPermutation, permuteGtAtoms ---
  {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // Empty View
    {
      View empty;
      requireExactUnitList(automorphismUnits(empty), ref::automorphismUnits(empty), "units:empty");
      requireBitExactDoubleVec(permuteGtAtoms({}, {}, empty, nullptr, nullptr),
                               ref::permuteGtAtoms({}, {}, empty, nullptr, nullptr), "pga:empty");
      checks += 2;
    }

    // Complex with polymer + symmetric ligands + interleaved molecules + -0.0 + NaNs + large ligand (>32 atoms)
    for (int trial = 0; trial < 12; ++trial) {
      ComplexCase cc = makeMultiGroupComplex({2, 1}, 6 + (trial % 4), 2, 500 + (uint64_t)trial,
                                             /*interleave=*/(trial % 3 == 0),
                                             /*negMolIds=*/(trial % 2 == 0),
                                             /*negZero=*/true);
      // Add a 36-atom symmetric non-polymer unit to cover the m > 32 candidate-pair path!
      if (trial % 4 == 0) {
        const int base = cc.view.n;
        for (int k = 0; k < 36; ++k) {
          cc.view.element.push_back((k % 6 == 0) ? "N" : "C");
          cc.view.chainId.push_back("Z");
          cc.view.chainIid.push_back("Z_1");
          cc.view.insCode.push_back("");
          cc.view.resName.push_back("BIG");
          cc.view.atomName.push_back("A" + std::to_string(k));
          cc.view.pnUnit.push_back("Z_1");
          cc.view.charge.push_back(0);
          cc.view.resId.push_back(1);
          cc.view.molIid.push_back(9000);
          cc.view.molEntity.push_back(99);
          cc.view.isPolymer.push_back(0);
          ++cc.view.n;
          const double ang = 2.0 * kPi * k / 36.0;
          cc.gt.push_back(4.0 * std::cos(ang)); cc.gt.push_back(4.0 * std::sin(ang)); cc.gt.push_back(0.0);
          cc.pred.push_back(4.0 * std::cos(ang + 0.5)); cc.pred.push_back(4.0 * std::sin(ang + 0.5)); cc.pred.push_back(0.05);
          cc.frame.push_back(0); cc.score.push_back(1);
        }
        for (int k = 0; k < 36; ++k) {
          cc.view.bonds.push_back({base + k, base + (k + 1) % 36, (k % 2 == 0) ? DOUBLE : SINGLE});
        }
      }

      if (trial == 3 && cc.view.n > 10) {
        cc.gt[3] = qnan; cc.gt[15] = inf; cc.gt[18] = -inf;
      }
      if (trial == 5 && cc.view.n > 10) {
        // Exact tie: pred == gt
        cc.pred = cc.gt;
      }
      if (trial == 7 && cc.view.n > 10) {
        // Overflowing squared distance (1e200) -> non-finite err handling
        cc.pred[0] = 1e200; cc.pred[1] = -1e200; cc.pred[2] = 1e200;
      }

      const auto optU = automorphismUnits(cc.view);
      const auto refU = ref::automorphismUnits(cc.view);
      requireExactUnitList(optU, refU, "units:complex");

      std::vector<uint8_t> gtMask((size_t)cc.view.n);
      for (int i = 0; i < cc.view.n; ++i) gtMask[(size_t)i] = finiteAt(cc.gt, i);

      // nullptr atomClasses & frameMask
      requireExactIntVec(atomPermutation(cc.pred, cc.gt, gtMask, optU, nullptr, nullptr),
                         ref::atomPermutation(cc.pred, cc.gt, gtMask, refU, nullptr, nullptr), "atomPerm:null");
      requireBitExactDoubleVec(permuteGtAtoms(cc.pred, cc.gt, cc.view, nullptr, nullptr),
                               ref::permuteGtAtoms(cc.pred, cc.gt, cc.view, nullptr, nullptr), "pga:null");

      // Dense atomClasses (0..5 with -1s) + custom frameMask (< 3 atoms on trial 2!)
      std::vector<int> cls((size_t)cc.view.n);
      std::vector<uint8_t> fmask((size_t)cc.view.n, 0);
      for (int i = 0; i < cc.view.n; ++i) {
        cls[(size_t)i] = (i % 5 == 0) ? -1 : (i % 4);
        fmask[(size_t)i] = (trial == 2) ? (uint8_t)(i < 2 ? 1 : 0) : (uint8_t)(i % 3 == 0 ? 1 : 0);
      }
      requireExactIntVec(atomPermutation(cc.pred, cc.gt, gtMask, optU, &cls, &fmask),
                         ref::atomPermutation(cc.pred, cc.gt, gtMask, refU, &cls, &fmask), "atomPerm:dense");
      requireBitExactDoubleVec(permuteGtAtoms(cc.pred, cc.gt, cc.view, &cls, &fmask),
                               ref::permuteGtAtoms(cc.pred, cc.gt, cc.view, &cls, &fmask), "pga:dense");

      // Overflow atomClasses (>= 4096 and INT_MAX, both unique and duplicated)
      std::vector<int> clsHighUniq((size_t)cc.view.n);
      for (int i = 0; i < cc.view.n; ++i) clsHighUniq[(size_t)i] = 5000 + i;
      requireBitExactDoubleVec(permuteGtAtoms(cc.pred, cc.gt, cc.view, &clsHighUniq, nullptr),
                               ref::permuteGtAtoms(cc.pred, cc.gt, cc.view, &clsHighUniq, nullptr), "pga:highUniq");
      std::vector<int> clsHighDup((size_t)cc.view.n, INT_MAX);
      for (int i = 0; i < cc.view.n; i += 2) clsHighDup[(size_t)i] = 50000;
      requireBitExactDoubleVec(permuteGtAtoms(cc.pred, cc.gt, cc.view, &clsHighDup, &fmask),
                               ref::permuteGtAtoms(cc.pred, cc.gt, cc.view, &clsHighDup, &fmask), "pga:highDup");
      checks += 7;
    }

    // All-NaN gt
    {
      ComplexCase cc = makeMultiGroupComplex({1}, 4, 1, 901);
      std::fill(cc.gt.begin(), cc.gt.end(), qnan);
      requireBitExactDoubleVec(permuteGtAtoms(cc.pred, cc.gt, cc.view, nullptr, nullptr),
                               ref::permuteGtAtoms(cc.pred, cc.gt, cc.view, nullptr, nullptr), "pga:allNaN");
      ++checks;
    }
  }

  // --- 4. permutationsOf, extractSubunitGroups, subunitCandidates, permuteGtSubunits ---
  {
    // permutationsOf: empty, 1, 2, 3, 4, unsorted, duplicates
    const std::vector<std::vector<int>> pInputs = {{}, {7}, {3, 1}, {2, 0, 1}, {1, 1, 2}, {4, 2, 4, 1}};
    for (const auto& inp : pInputs) {
      std::vector<std::vector<int>> a, b;
      permutationsOf(inp, a);
      ref::permutationsOf(inp, b);
      requireExactPermList(a, b, "permutationsOf");
      ++checks;
    }

    // Multi-group complexes, non-contiguous negative molIids, negative/>9 classes, all-zero classes, ties, NaNs
    const std::vector<std::vector<int>> groupShapes = {
        {}, {1}, {2}, {3}, {2, 2}, {2, 3}, {3, 2}, {2, 2, 2}, {4}, {6}
    };
    for (size_t s = 0; s < groupShapes.size(); ++s) {
      for (int variant = 0; variant < 3; ++variant) {
        if (groupShapes[s].empty()) {
          View empty;
          requireExactPermList(subunitCandidates(empty, {}, 720), ref::subunitCandidates(empty, {}, 720), "subCand:empty");
          requireBitExactDoubleVec(permuteGtSubunits({}, {}, empty, {}, {}, true, 720),
                                   ref::permuteGtSubunits({}, {}, empty, {}, {}, true, 720), "subPerm:empty");
          checks += 2;
          continue;
        }
        const bool isHex = (groupShapes[s].size() == 1 && groupShapes[s][0] == 6);
        const int resPer = isHex ? 2 : 4;
        const bool interleave = (variant == 1);
        const bool negMols = (variant == 2);
        ComplexCase cc = makeMultiGroupComplex(groupShapes[s], resPer, (!isHex && variant == 0 ? 2 : 0),
                                               1000 + s * 10 + (uint64_t)variant, interleave, negMols, true);

        // Test subunitCandidates with normal, negative, >9, and all-zero classes
        std::vector<int> clsNormal((size_t)cc.view.n, 3);
        requireExactPermList(subunitCandidates(cc.view, clsNormal, 720),
                             ref::subunitCandidates(cc.view, clsNormal, 720), "subCand:normal");
        std::vector<int> clsWeird((size_t)cc.view.n);
        for (int i = 0; i < cc.view.n; ++i) clsWeird[(size_t)i] = (i % 3 == 0) ? -7 : ((i % 3 == 1) ? 42 : 0);
        requireExactPermList(subunitCandidates(cc.view, clsWeird, 720),
                             ref::subunitCandidates(cc.view, clsWeird, 720), "subCand:weirdCls");
        std::vector<int> clsZero((size_t)cc.view.n, 0);
        requireExactPermList(subunitCandidates(cc.view, clsZero, 720),
                             ref::subunitCandidates(cc.view, clsZero, 720), "subCand:zeroCls");

        // Test permuteGtSubunits (align=true and align=false)
        requireBitExactDoubleVec(permuteGtSubunits(cc.pred, cc.gt, cc.view, cc.frame, cc.score, true, 720),
                                 ref::permuteGtSubunits(cc.pred, cc.gt, cc.view, cc.frame, cc.score, true, 720),
                                 "subPerm:align");
        requireBitExactDoubleVec(permuteGtSubunits(cc.pred, cc.gt, cc.view, cc.frame, cc.score, false, 720),
                                 ref::permuteGtSubunits(cc.pred, cc.gt, cc.view, cc.frame, cc.score, false, 720),
                                 "subPerm:noAlign");
        checks += 5;
      }
    }

    // Limit exceeded exception parity (limit = 0, 1, 5, 720)
    {
      ComplexCase cc = makeMultiGroupComplex({4}, 2, 0, 2026);
      std::vector<int> cls((size_t)cc.view.n, 1);
      for (int lim : {0, 1, 5, 23}) {
        bool optThrew = false, refThrew = false;
        std::string optMsg, refMsg;
        try { (void)subunitCandidates(cc.view, cls, lim); }
        catch (const std::runtime_error& e) { optThrew = true; optMsg = e.what(); }
        try { (void)ref::subunitCandidates(cc.view, cls, lim); }
        catch (const std::runtime_error& e) { refThrew = true; refMsg = e.what(); }
        require(optThrew && refThrew && optMsg == refMsg, "subCand:limit throw parity");
        ++checks;
      }
      // Exact boundary lim == 24 must NOT throw
      requireExactPermList(subunitCandidates(cc.view, cls, 24),
                           ref::subunitCandidates(cc.view, cls, 24), "subCand:exactLimit");
      ++checks;
    }

    // Randomized subunit fuzzing (30 random multi-chain complexes with random NaNs and masks)
    for (int t = 0; t < 30; ++t) {
      const int g1 = 1 + (int)(rng() % 3);
      const int g2 = 1 + (int)(rng() % 3);
      ComplexCase cc = makeMultiGroupComplex({g1, g2}, 3, (int)(rng() % 3), 3000 + (uint64_t)t,
                                             (t % 2 == 0), (t % 3 == 0), true);
      for (int i = 0; i < cc.view.n; ++i) {
        cc.frame[(size_t)i] = (rng() % 3 != 0) ? 1 : 0;
        cc.score[(size_t)i] = (rng() % 4 != 0) ? 1 : 0;
        if (rng() % 40 == 0) cc.gt[(size_t)i * 3] = std::numeric_limits<double>::quiet_NaN();
        if (rng() % 40 == 0) cc.pred[(size_t)i * 3 + 1] = std::numeric_limits<double>::quiet_NaN();
      }
      const bool align = (t % 2 == 0);
      requireBitExactDoubleVec(permuteGtSubunits(cc.pred, cc.gt, cc.view, cc.frame, cc.score, align, 720),
                               ref::permuteGtSubunits(cc.pred, cc.gt, cc.view, cc.frame, cc.score, align, 720),
                               "subPerm:fuzz");
      ++checks;
    }
  }

  return checks;
}

#if !defined(_GLIBCXX_DEBUG)
// ============================================================================
// Paired 10-cycle ABBA benchmark (A = ref, B = opt)
// ============================================================================
uint64_t gBenchSink = 0;

template <class FnRef, class FnOpt>
void runAbbaBench(const char* name, int innerIters, FnRef&& fnRef, FnOpt&& fnOpt) {
  constexpr int CYCLES = 10;
  // Warmup
  for (int w = 0; w < 2; ++w) {
    gBenchSink ^= fnRef();
    gBenchSink ^= fnOpt();
  }
  std::atomic_signal_fence(std::memory_order_seq_cst);

  auto timeFn = [&](auto&& fn) -> double {
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t acc = 0;
    for (int i = 0; i < innerIters; ++i) acc ^= fn();
    std::atomic_signal_fence(std::memory_order_seq_cst);
    gBenchSink ^= acc;
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)innerIters;
  };

  std::vector<double> refUs, optUs;
  refUs.reserve(CYCLES);
  optUs.reserve(CYCLES);
  for (int c = 0; c < CYCLES; ++c) {
    const double a1 = timeFn(fnRef);
    const double b1 = timeFn(fnOpt);
    const double b2 = timeFn(fnOpt);
    const double a2 = timeFn(fnRef);
    refUs.push_back(0.5 * (a1 + a2));
    optUs.push_back(0.5 * (b1 + b2));
  }
  std::sort(refUs.begin(), refUs.end());
  std::sort(optUs.begin(), optUs.end());
  const double medRef = 0.5 * (refUs[CYCLES / 2 - 1] + refUs[CYCLES / 2]);
  const double medOpt = 0.5 * (optUs[CYCLES / 2 - 1] + optUs[CYCLES / 2]);
  const double speedup = medRef / std::max(medOpt, 1e-12);
  std::printf("  %-34s  ref=%9.2f us  opt=%9.2f us  speedup=%6.2fx\n",
              name, medRef, medOpt, speedup);
}

void runBenchmarks() {
  using namespace rfd4p::symmetry;
  std::printf("\n=== Paired 10-cycle ABBA Benchmark (A=4014fd17 ref, B=opt) ===\n");

  // 1. conjugatedBonds + normalizedBondOrders (tiny / medium / large)
  {
    const MolGraph tiny = makeConjugatedRingSystem(1);
    const MolGraph med = makeConjugatedRingSystem(8);
    const MolGraph large = makeConjugatedRingSystem(40);
    runAbbaBench("normBondOrders tiny (6at)", 800,
                 [&]() { auto r = ref::normalizedBondOrders(tiny.element, tiny.charge, tiny.bonds, tiny.nHeavy); return (uint64_t)r.size() ^ f64Bits(r[0]); },
                 [&]() { auto r = normalizedBondOrders(tiny.element, tiny.charge, tiny.bonds, tiny.nHeavy); return (uint64_t)r.size() ^ f64Bits(r[0]); });
    runAbbaBench("normBondOrders med (48at)", 250,
                 [&]() { auto r = ref::normalizedBondOrders(med.element, med.charge, med.bonds, med.nHeavy); return (uint64_t)r.size() ^ f64Bits(r[0]); },
                 [&]() { auto r = normalizedBondOrders(med.element, med.charge, med.bonds, med.nHeavy); return (uint64_t)r.size() ^ f64Bits(r[0]); });
    runAbbaBench("normBondOrders large (220at)", 60,
                 [&]() { auto r = ref::normalizedBondOrders(large.element, large.charge, large.bonds, large.nHeavy); return (uint64_t)r.size() ^ f64Bits(r[0]); },
                 [&]() { auto r = normalizedBondOrders(large.element, large.charge, large.bonds, large.nHeavy); return (uint64_t)r.size() ^ f64Bits(r[0]); });
  }

  // 2. automorphisms (tiny benzene / medium symmetric ligand / large asymmetric 120-atom)
  {
    std::vector<std::string> colTiny(6, "C");
    std::vector<Bond> edTiny = {{0,1,1},{1,2,1},{2,3,1},{3,4,1},{4,5,1},{5,0,1}};
    std::vector<double> lbTiny(6, 1.5);
    runAbbaBench("automorphisms tiny (benzene)", 400,
                 [&]() { auto r = ref::automorphisms(colTiny, edTiny, lbTiny, 1000); return (uint64_t)r.size(); },
                 [&]() { auto r = automorphisms(colTiny, edTiny, lbTiny, 1000); return (uint64_t)r.size(); });

    std::vector<std::string> colMed(36);
    std::vector<Bond> edMed;
    std::vector<double> lbMed;
    for (int k = 0; k < 36; ++k) {
      colMed[(size_t)k] = (k % 9 == 0) ? "N/2/0" : ((k % 3 == 0) ? "C/3/0" : "C/2/0");
      edMed.push_back({k, (k + 1) % 36, 1});
      lbMed.push_back(1.5);
      if (k % 9 == 0) { edMed.push_back({k, (k + 4) % 36, 1}); lbMed.push_back(1.0); }
    }
    runAbbaBench("automorphisms med (36at sym)", 150,
                 [&]() { auto r = ref::automorphisms(colMed, edMed, lbMed, 1000); return (uint64_t)r.size(); },
                 [&]() { auto r = automorphisms(colMed, edMed, lbMed, 1000); return (uint64_t)r.size(); });

    std::vector<std::string> colLg(120);
    std::vector<Bond> edLg;
    std::vector<double> lbLg;
    for (int k = 0; k < 120; ++k) {
      colLg[(size_t)k] = (k == 0) ? "S/1/0" : ((k % 7 == 0) ? "N/2/0" : "C/2/0");
      if (k + 1 < 120) { edLg.push_back({k, k + 1, 1}); lbLg.push_back((k % 5 == 0) ? 2.0 : 1.0); }
      if (k + 6 < 120 && k % 11 == 0) { edLg.push_back({k, k + 6, 1}); lbLg.push_back(1.5); }
    }
    runAbbaBench("automorphisms large (120at WL)", 40,
                 [&]() { auto r = ref::automorphisms(colLg, edLg, lbLg, 1000); return (uint64_t)r.size(); },
                 [&]() { auto r = automorphisms(colLg, edLg, lbLg, 1000); return (uint64_t)r.size(); });
  }

  // 3. automorphismUnits, atomPermutation & permuteGtAtoms (tiny / medium / large)
  {
    ComplexCase tiny = makeMultiGroupComplex({1}, 3, 1, 7001);
    ComplexCase med = makeMultiGroupComplex({2}, 60, 4, 7002);
    ComplexCase large = makeMultiGroupComplex({4}, 120, 6, 7003);

    runAbbaBench("automorphismUnits tiny (34at)", 200,
                 [&]() { auto r = ref::automorphismUnits(tiny.view); return (uint64_t)r.size(); },
                 [&]() { auto r = automorphismUnits(tiny.view); return (uint64_t)r.size(); });
    const auto medUnits = automorphismUnits(med.view);
    std::vector<uint8_t> medMask((size_t)med.view.n, 1);
    runAbbaBench("atomPermutation med (1050at)", 150,
                 [&]() { auto r = ref::atomPermutation(med.pred, med.gt, medMask, medUnits, nullptr, nullptr); return (uint64_t)r[0] ^ (uint64_t)r.back(); },
                 [&]() { auto r = atomPermutation(med.pred, med.gt, medMask, medUnits, nullptr, nullptr); return (uint64_t)r[0] ^ (uint64_t)r.back(); });
    runAbbaBench("permuteGtAtoms med (1050at)", 30,
                 [&]() { auto r = ref::permuteGtAtoms(med.pred, med.gt, med.view, nullptr, nullptr); return f64Bits(r[0]); },
                 [&]() { auto r = permuteGtAtoms(med.pred, med.gt, med.view, nullptr, nullptr); return f64Bits(r[0]); });
    runAbbaBench("permuteGtAtoms large (4100at)", 10,
                 [&]() { auto r = ref::permuteGtAtoms(large.pred, large.gt, large.view, nullptr, nullptr); return f64Bits(r[0]); },
                 [&]() { auto r = permuteGtAtoms(large.pred, large.gt, large.view, nullptr, nullptr); return f64Bits(r[0]); });

    std::vector<int> uniqCls((size_t)large.view.n);
    std::iota(uniqCls.begin(), uniqCls.end(), 0);
    runAbbaBench("permuteGtAtoms uniqCls (4100at)", 120,
                 [&]() { auto r = ref::permuteGtAtoms(large.pred, large.gt, large.view, &uniqCls, nullptr); return f64Bits(r[0]); },
                 [&]() { auto r = permuteGtAtoms(large.pred, large.gt, large.view, &uniqCls, nullptr); return f64Bits(r[0]); });
  }

  // 4. extractSubunitGroups & subunitCandidates (tiny / medium / large / hetero)
  {
    ComplexCase tiny = makeMultiGroupComplex({2}, 2, 0, 8001);
    ComplexCase med = makeMultiGroupComplex({4}, 15, 0, 8002);
    ComplexCase large = makeMultiGroupComplex({6}, 30, 0, 8003);
    ComplexCase hetero = makeMultiGroupComplex({1, 1}, 80, 1, 8004);
    std::vector<int> clsTiny((size_t)tiny.view.n, 3);
    std::vector<int> clsMed((size_t)med.view.n, 3);
    std::vector<int> clsLarge((size_t)large.view.n, 3);
    std::vector<int> clsHetero((size_t)hetero.view.n, 3);

    runAbbaBench("subunitCandidates tiny (2x15)", 600,
                 [&]() { auto r = ref::subunitCandidates(tiny.view, clsTiny, 720); return (uint64_t)r.size(); },
                 [&]() { auto r = subunitCandidates(tiny.view, clsTiny, 720); return (uint64_t)r.size(); });
    runAbbaBench("subunitCandidates med (4x120)", 40,
                 [&]() { auto r = ref::subunitCandidates(med.view, clsMed, 720); return (uint64_t)r.size(); },
                 [&]() { auto r = subunitCandidates(med.view, clsMed, 720); return (uint64_t)r.size(); });
    runAbbaBench("subunitCandidates large (6x250)", 4,
                 [&]() { auto r = ref::subunitCandidates(large.view, clsLarge, 720); return (uint64_t)r.size(); },
                 [&]() { auto r = subunitCandidates(large.view, clsLarge, 720); return (uint64_t)r.size(); });
    runAbbaBench("extractSubunitGroups lg (6x250)", 40,
                 [&]() { auto r = ref::extractSubunitGroups(large.view, clsLarge, 720); return (uint64_t)r.totalCount; },
                 [&]() { auto r = rfd4p::symmetry::detail::extractSubunitGroups(large.view, clsLarge, 720); return (uint64_t)r.totalCount; });
    runAbbaBench("extractSubunitGroups hetero", 60,
                 [&]() { auto r = ref::extractSubunitGroups(hetero.view, clsHetero, 720); return (uint64_t)r.totalCount; },
                 [&]() { auto r = rfd4p::symmetry::detail::extractSubunitGroups(hetero.view, clsHetero, 720); return (uint64_t)r.totalCount; });
  }
  std::printf("bench sink: 0x%016llx\n", (unsigned long long)gBenchSink);
}
#endif

}  // namespace

int main() {
  const int checks = runParityTests();
  std::printf("symmetry_perf_parity_test: parity ok (%d checks, 0-ULP bit-exact)\n", checks);
#if !defined(_GLIBCXX_DEBUG)
  runBenchmarks();
#endif
  return 0;
}
