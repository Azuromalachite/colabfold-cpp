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
#include <cstddef>
#include <cstdint>
#include <cstring>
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
  uint8_t early;
};

inline FastPeriodic fastPeriodic(const std::string& el) {
  const size_t len = el.size();
  if (len == 1) {
    switch (el[0]) {
      case 'H': return {1, 1, 1, {1, 0, 0}, 1, 0};
      case 'B': return {5, 3, 1, {3, 0, 0}, 3, 1};
      case 'C': return {6, 4, 1, {4, 0, 0}, 4, 0};
      case 'N': return {7, 3, 1, {3, 0, 0}, 5, 0};
      case 'O': return {8, 2, 1, {2, 0, 0}, 6, 0};
      case 'F': return {9, 1, 1, {1, 0, 0}, 7, 0};
      case 'P': return {15, 3, 2, {3, 5, 0}, 5, 0};
      case 'S': return {16, 2, 3, {2, 4, 6}, 6, 0};
      case 'K': return {19, 1, 2, {1, -1, 0}, 1, 1};
      case 'I': return {53, 1, 3, {1, 3, 5}, 7, 0};
      default: break;
    }
  } else if (len == 2) {
    const unsigned code = ((unsigned)(unsigned char)el[0] << 8) | (unsigned)(unsigned char)el[1];
    switch (code) {
      case ('L' << 8) | 'I': return {0, -1, 1, {-1, 0, 0}, 0, 1};
      case ('B' << 8) | 'E': return {0, -1, 1, {-1, 0, 0}, 0, 1};
      case ('N' << 8) | 'A': return {11, 1, 2, {1, -1, 0}, 1, 1};
      case ('M' << 8) | 'G': return {12, 2, 2, {2, -1, 0}, 2, 1};
      case ('A' << 8) | 'L': return {13, 3, 1, {3, 0, 0}, 3, 1};
      case ('S' << 8) | 'I': return {14, 4, 1, {4, 0, 0}, 4, 0};
      case ('C' << 8) | 'L': return {17, 1, 1, {1, 0, 0}, 7, 0};
      case ('C' << 8) | 'A': return {20, 2, 2, {2, -1, 0}, 2, 1};
      case ('A' << 8) | 'S': return {33, 3, 2, {3, 5, 0}, 5, 0};
      case ('S' << 8) | 'E': return {34, 2, 3, {2, 4, 6}, 6, 0};
      case ('B' << 8) | 'R': return {35, 1, 1, {1, 0, 0}, 7, 0};
      default: break;
    }
  }
  return {0, -1, 1, {-1, 0, 0}, 0, 0};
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

inline bool fastStrEq(const std::string& a, const std::string& b) {
  const size_t n = a.size();
  if (n != b.size()) return false;
  if (n == 0) return true;
  const char* pa = a.data();
  const char* pb = b.data();
  if (pa[0] != pb[0]) return false;
  if (n == 1) return true;
  if (n <= 4) {
    if (pa[1] != pb[1]) return false;
    if (n == 2) return true;
    if (pa[2] != pb[2]) return false;
    return n == 3 || pa[3] == pb[3];
  }
  return std::memcmp(pa, pb, n) == 0;
}

inline uint64_t hashFastStr(uint64_t h, const std::string& s) {
  const size_t len = s.size();
  const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
  uint64_t w = (uint64_t)len << 56;
  if (len <= 4) {
    if (len >= 1) w |= (uint64_t)p[0];
    if (len >= 2) w |= (uint64_t)p[1] << 8;
    if (len >= 3) w |= (uint64_t)p[2] << 16;
    if (len == 4) w |= (uint64_t)p[3] << 24;
    return (h ^ w) * 0x9e3779b97f4a7c15ULL;
  }
  h = (h ^ w) * 0x9e3779b97f4a7c15ULL;
  size_t i = 0;
  while (i + 8 <= len) {
    uint64_t v = 0;
    std::memcpy(&v, p + i, 8);
    h = (h ^ v) * 0x9e3779b97f4a7c15ULL;
    i += 8;
  }
  if (i < len) {
    uint64_t v = 0;
    for (size_t k = 0; i + k < len; ++k) v |= (uint64_t)p[i + k] << (8 * k);
    h = (h ^ v) * 0x9e3779b97f4a7c15ULL;
  }
  return h;
}

struct IntToIntMap {
  std::vector<int> keys;
  std::vector<int> vals;
  std::vector<uint8_t> used;
  size_t count = 0;

  void init(size_t capPow2) {
    keys.assign(capPow2, 0);
    vals.assign(capPow2, 0);
    used.assign(capPow2, 0);
    count = 0;
  }

  void grow() {
    const size_t newCap = keys.empty() ? 16 : keys.size() * 2;
    std::vector<int> oldK = std::move(keys);
    std::vector<int> oldV = std::move(vals);
    std::vector<uint8_t> oldU = std::move(used);
    init(newCap);
    const size_t mask = newCap - 1;
    for (size_t i = 0; i < oldU.size(); ++i) {
      if (!oldU[i]) continue;
      size_t s = (size_t)mix64((uint64_t)(uint32_t)oldK[i]) & mask;
      while (used[s]) s = (s + 1) & mask;
      used[s] = 1;
      keys[s] = oldK[i];
      vals[s] = oldV[i];
      ++count;
    }
  }

  int findOrInsert(int key, int newVal, bool& inserted) {
    if (keys.empty() || (count + 1) * 2 > keys.size()) grow();
    const size_t mask = keys.size() - 1;
    size_t s = (size_t)mix64((uint64_t)(uint32_t)key) & mask;
    while (used[s]) {
      if (keys[s] == key) { inserted = false; return vals[s]; }
      s = (s + 1) & mask;
    }
    used[s] = 1;
    keys[s] = key;
    vals[s] = newVal;
    ++count;
    inserted = true;
    return newVal;
  }
};

inline void sortU64Small(uint64_t* a, int len) {
  if (len <= 1) return;
  auto cswap = [](uint64_t& x, uint64_t& y) {
    if (y < x) { const uint64_t t = x; x = y; y = t; }
  };
  if (len == 2) { cswap(a[0], a[1]); return; }
  if (len == 3) { cswap(a[0], a[1]); cswap(a[1], a[2]); cswap(a[0], a[1]); return; }
  if (len == 4) {
    cswap(a[0], a[1]); cswap(a[2], a[3]);
    cswap(a[0], a[2]); cswap(a[1], a[3]);
    cswap(a[1], a[2]);
    return;
  }
  std::sort(a, a + len);
}

inline std::vector<std::vector<int>> automorphismsCore(
    const std::vector<int>& initCls, const std::vector<Bond>& edges,
    const std::vector<double>& labels, int max, int knownNumClasses = -1) {
  const int n = (int)initCls.size();
  if (labels.size() < edges.size())
    throw std::invalid_argument("automorphisms: labels size smaller than edges size");
  std::vector<int> identity(n);
  for (int i = 0; i < n; ++i) identity[i] = i;
  if (n <= 1 || max <= 0) return {identity};
  if (knownNumClasses == n) return {identity};

  struct ActiveClass { int start, len; };
  std::vector<int> cls(n);
  std::vector<int> idx(n);
  std::vector<int> scratchOff;
  std::vector<int> scratchCur;
  std::vector<ActiveClass> active;
  int numClasses = 0;

  if (knownNumClasses == 1) {
    cls.assign(n, 0);
    std::iota(idx.begin(), idx.end(), 0);
    active.push_back({0, n});
    numClasses = 1;
  } else if (knownNumClasses > 0) {
    cls = initCls;
    numClasses = knownNumClasses;
    scratchOff.assign((size_t)numClasses + 1, 0);
    for (int i = 0; i < n; ++i) {
      if (cls[i] < 0 || cls[i] >= numClasses)
        throw std::out_of_range("automorphisms: initial class index out of range");
      ++scratchOff[(size_t)cls[i] + 1];
    }
    for (int c = 0; c < numClasses; ++c) scratchOff[(size_t)c + 1] += scratchOff[(size_t)c];
    active.reserve((size_t)numClasses);
    for (int c = 0; c < numClasses; ++c) {
      const int len = scratchOff[(size_t)c + 1] - scratchOff[(size_t)c];
      if (len >= 2) active.push_back({scratchOff[(size_t)c], len});
    }
    scratchCur.assign(scratchOff.begin(), scratchOff.begin() + numClasses);
    for (int i = 0; i < n; ++i) idx[(size_t)scratchCur[(size_t)cls[i]]++] = i;
  } else {
    int minC = initCls[0], maxC = initCls[0];
    for (int i = 1; i < n; ++i) {
      if (initCls[i] < minC) minC = initCls[i];
      if (initCls[i] > maxC) maxC = initCls[i];
    }
    const int64_t span = (int64_t)maxC - (int64_t)minC + 1;
    if (span <= (int64_t)n * 2) {
      std::vector<int> remap((size_t)span, -1);
      for (int i = 0; i < n; ++i) {
        int& slot = remap[(size_t)((int64_t)initCls[i] - minC)];
        if (slot < 0) slot = numClasses++;
        cls[i] = slot;
      }
      if (numClasses == n) return {identity};
      scratchOff.assign((size_t)numClasses + 1, 0);
      for (int i = 0; i < n; ++i) ++scratchOff[(size_t)cls[i] + 1];
      for (int c = 0; c < numClasses; ++c) scratchOff[(size_t)c + 1] += scratchOff[(size_t)c];
      active.reserve((size_t)numClasses);
      for (int c = 0; c < numClasses; ++c) {
        const int len = scratchOff[(size_t)c + 1] - scratchOff[(size_t)c];
        if (len >= 2) active.push_back({scratchOff[(size_t)c], len});
      }
      scratchCur.assign(scratchOff.begin(), scratchOff.begin() + numClasses);
      for (int i = 0; i < n; ++i) idx[(size_t)scratchCur[(size_t)cls[i]]++] = i;
    } else {
      std::iota(idx.begin(), idx.end(), 0);
      std::sort(idx.begin(), idx.end(), [&](int a, int b) { return initCls[a] < initCls[b]; });
      int runStart = 0;
      cls[idx[0]] = 0;
      for (int i = 1; i < n; ++i) {
        if (initCls[idx[i]] != initCls[idx[i - 1]]) {
          if (i - runStart >= 2) active.push_back({runStart, i - runStart});
          ++numClasses;
          runStart = i;
        }
        cls[idx[i]] = numClasses;
      }
      if (n - runStart >= 2) active.push_back({runStart, n - runStart});
      ++numClasses;
      if (numClasses == n) return {identity};
    }
  }

  // Map distinct edge labels to dense integer IDs (0 = no edge / NONE) and build flat 2-pass CSR.
  const size_t nEdges = edges.size();
  double smallUniq[8];
  size_t nUniq = 0;
  std::vector<double> uniqOverflow;
  bool anyNan = false;
  auto labelIdOf = [&](double v) -> int {
    if (std::isnan(v)) { anyNan = true; return -1; }
    if (v == 0.0) v = 0.0;  // normalize -0.0
    const size_t smallLim = nUniq < 8 ? nUniq : 8;
    for (size_t k = 0; k < smallLim; ++k) if (smallUniq[k] == v) return (int)k + 1;
    for (size_t k = 0; k < uniqOverflow.size(); ++k) if (uniqOverflow[k] == v) return (int)(k + 8) + 1;
    if (nUniq < 8) {
      smallUniq[nUniq++] = v;
    } else {
      uniqOverflow.push_back(v);
      ++nUniq;
    }
    return (int)nUniq;
  };

  struct AdjEdge { int nbr, lid; };
  std::vector<int> edgeLid(nEdges);
  std::vector<int> adjOff((size_t)n + 1, 0);
  bool simpleGraph = true;
  for (size_t k = 0; k < nEdges; ++k) {
    const int u = edges[k].i, v = edges[k].j;
    if (u < 0 || u >= n || v < 0 || v >= n)
      throw std::out_of_range("automorphisms: edge vertex index out of range");
    edgeLid[k] = labelIdOf(labels[k]);
    if (u == v) simpleGraph = false;
    ++adjOff[(size_t)u + 1];
    ++adjOff[(size_t)v + 1];
  }
  if (anyNan) simpleGraph = false;
  for (int i = 0; i < n; ++i) adjOff[(size_t)i + 1] += adjOff[(size_t)i];

  int totalAdj = adjOff[(size_t)n];
  std::vector<AdjEdge> adj((size_t)totalAdj);
  scratchCur.assign(adjOff.begin(), adjOff.begin() + n);
  for (size_t k = 0; k < nEdges; ++k) {
    const int u = edges[k].i, v = edges[k].j, lid = edgeLid[k];
    adj[(size_t)scratchCur[(size_t)u]++] = {v, lid};
    adj[(size_t)scratchCur[(size_t)v]++] = {u, lid};
  }

  // O(N + E) duplicate-edge detection (zero heap alloc when max degree <= 8).
  if (simpleGraph) {
    std::vector<int> seenStamp;
    for (int i = 0; i < n && simpleGraph; ++i) {
      const int beg = adjOff[(size_t)i], end = adjOff[(size_t)i + 1];
      const int deg = end - beg;
      if (deg <= 1) continue;
      if (deg <= 8) {
        for (int p = beg; p < end && simpleGraph; ++p) {
          const int nb = adj[(size_t)p].nbr;
          for (int q = p + 1; q < end; ++q) {
            if (adj[(size_t)q].nbr == nb) { simpleGraph = false; break; }
          }
        }
      } else {
        if (seenStamp.empty()) seenStamp.assign(n, -1);
        for (int p = beg; p < end; ++p) {
          const int nb = adj[(size_t)p].nbr;
          if (seenStamp[nb] == i) { simpleGraph = false; break; }
          seenStamp[nb] = i;
        }
      }
    }
  }

  // Only build the N*N matrix before WL for non-simple graphs (duplicate edges overwrite label).
  std::vector<int> edgeId32;
  std::vector<int> selfLid;
  if (!simpleGraph) {
    edgeId32.assign((size_t)n * (size_t)n, 0);
    for (size_t k = 0; k < nEdges; ++k) {
      const int u = edges[k].i, v = edges[k].j, lid = edgeLid[k];
      edgeId32[(size_t)u * (size_t)n + (size_t)v] = lid;
      edgeId32[(size_t)v * (size_t)n + (size_t)u] = lid;
    }
    selfLid.resize((size_t)n);
    std::vector<int> dedupOff((size_t)n + 1, 0);
    std::vector<AdjEdge> dedupAdj;
    dedupAdj.reserve((size_t)totalAdj);
    std::vector<int> seenStamp((size_t)n, -1);
    for (int i = 0; i < n; ++i) {
      const int* rowI = edgeId32.data() + (size_t)i * (size_t)n;
      selfLid[(size_t)i] = rowI[i];
      for (int p = adjOff[(size_t)i]; p < adjOff[(size_t)i + 1]; ++p) {
        const int nb = adj[(size_t)p].nbr;
        if (nb == i || seenStamp[(size_t)nb] == i) continue;
        seenStamp[(size_t)nb] = i;
        const int lid = rowI[nb];
        if (lid != 0) dedupAdj.push_back({nb, lid});
      }
      dedupOff[(size_t)i + 1] = (int)dedupAdj.size();
    }
    adjOff.swap(dedupOff);
    adj.swap(dedupAdj);
    totalAdj = adjOff[(size_t)n];
  }

  // Partition-refinement integer Weisfeiler-Lehman (only non-singleton classes, packed uint64_t keys).
  // Partition equivalence is exact: (cls[i], selfLid[i], sorted multiset of (cls[j], edgeId[i,j])).
  if (numClasses < n && (totalAdj > 0 || !simpleGraph)) {
    std::vector<uint64_t> nbrBuf((size_t)totalAdj);
    std::vector<ActiveClass> nextActive;
    nextActive.reserve(active.size() * 2);

    auto lessNbrSig = [&](int a, int b) -> bool {
      if (!selfLid.empty() && selfLid[(size_t)a] != selfLid[(size_t)b]) {
        return selfLid[(size_t)a] < selfLid[(size_t)b];
      }
      const int oa = adjOff[(size_t)a], ob = adjOff[(size_t)b];
      const int da = adjOff[(size_t)a + 1] - oa, db = adjOff[(size_t)b + 1] - ob;
      if (da != db) return da < db;
      const uint64_t* pa = nbrBuf.data() + oa;
      const uint64_t* pb = nbrBuf.data() + ob;
      for (int k = 0; k < da; ++k) {
        if (pa[k] != pb[k]) return pa[k] < pb[k];
      }
      return false;
    };
    auto eqNbrSig = [&](int a, int b) -> bool {
      if (!selfLid.empty() && selfLid[(size_t)a] != selfLid[(size_t)b]) return false;
      const int oa = adjOff[(size_t)a], ob = adjOff[(size_t)b];
      const int da = adjOff[(size_t)a + 1] - oa, db = adjOff[(size_t)b + 1] - ob;
      if (da != db) return false;
      if (da == 0) return true;
      return std::memcmp(nbrBuf.data() + oa, nbrBuf.data() + ob, (size_t)da * sizeof(uint64_t)) == 0;
    };

    for (int round = 0; round < n; ++round) {
      for (const ActiveClass& ac : active) {
        for (int t = ac.start; t < ac.start + ac.len; ++t) {
          const int v = idx[(size_t)t];
          const int beg = adjOff[(size_t)v], end = adjOff[(size_t)v + 1];
          for (int p = beg; p < end; ++p) {
            const AdjEdge e = adj[(size_t)p];
            nbrBuf[(size_t)p] = ((uint64_t)(uint32_t)cls[e.nbr] << 32) | (uint32_t)e.lid;
          }
          sortU64Small(nbrBuf.data() + beg, end - beg);
        }
      }

      const int prevNumClasses = numClasses;
      nextActive.clear();
      for (const ActiveClass& ac : active) {
        if (ac.len == 2) {
          const int a = idx[(size_t)ac.start], b = idx[(size_t)ac.start + 1];
          if (eqNbrSig(a, b)) {
            nextActive.push_back(ac);
          } else {
            cls[b] = numClasses++;
          }
          continue;
        }
        std::sort(idx.begin() + ac.start, idx.begin() + ac.start + ac.len, lessNbrSig);
        int runStart = ac.start;
        bool firstRun = true;
        for (int t = ac.start + 1; t <= ac.start + ac.len; ++t) {
          if (t < ac.start + ac.len && eqNbrSig(idx[(size_t)runStart], idx[(size_t)t])) continue;
          const int rLen = t - runStart;
          if (!firstRun) {
            const int newId = numClasses++;
            for (int q = runStart; q < t; ++q) cls[idx[(size_t)q]] = newId;
          }
          if (rLen >= 2) nextActive.push_back({runStart, rLen});
          firstRun = false;
          runStart = t;
        }
      }
      active.swap(nextActive);
      if (numClasses == prevNumClasses || active.empty()) break;
    }
  }

  // Every vertex uniquely coloured -> only the identity automorphism exists.
  if (numClasses == n) return {identity};

  // BFS order, identical to original (reuse `idx` for queue, `seen` later reused as `used`).
  std::vector<int> order;
  order.reserve((size_t)n);
  std::vector<uint8_t> flagBuf(n, 0);
  idx.clear();
  for (int s = 0; s < n; ++s) {
    if (flagBuf[s]) continue;
    flagBuf[s] = 1;
    idx.clear();
    idx.push_back(s);
    for (size_t q = 0; q < idx.size(); ++q) {
      const int v = idx[q];
      order.push_back(v);
      for (int p = adjOff[(size_t)v]; p < adjOff[(size_t)v + 1]; ++p) {
        const int w = adj[(size_t)p].nbr;
        if (!flagBuf[w]) { flagBuf[w] = 1; idx.push_back(w); }
      }
    }
  }

  // Group vertices by WL class in strictly ascending vertex index order (flat CSR, reusing buffers).
  scratchOff.assign((size_t)numClasses + 1, 0);
  for (int i = 0; i < n; ++i) ++scratchOff[(size_t)cls[i] + 1];
  for (int c = 0; c < numClasses; ++c) scratchOff[(size_t)c + 1] += scratchOff[(size_t)c];
  std::vector<int> classMem((size_t)n);
  scratchCur.assign(scratchOff.begin(), scratchOff.begin() + numClasses);
  for (int i = 0; i < n; ++i) classMem[(size_t)scratchCur[(size_t)cls[i]]++] = i;

  // Build compact edge lookup matrix + flat prevAdj CSR for simple graphs.
  const bool useEdgeId8 = simpleGraph && nUniq < 255;
  std::vector<uint8_t> edgeId8;
  struct PrevEdge { int u, lid; };
  std::vector<int> prevOff;
  std::vector<PrevEdge> prevEdges;
  if (simpleGraph) {
    if (useEdgeId8) {
      edgeId8.assign((size_t)n * (size_t)n, 0);
      for (size_t k = 0; k < nEdges; ++k) {
        const int u = edges[k].i, v = edges[k].j;
        const uint8_t lid = (uint8_t)edgeLid[k];
        edgeId8[(size_t)u * (size_t)n + (size_t)v] = lid;
        edgeId8[(size_t)v * (size_t)n + (size_t)u] = lid;
      }
    } else {
      edgeId32.assign((size_t)n * (size_t)n, 0);
      for (size_t k = 0; k < nEdges; ++k) {
        const int u = edges[k].i, v = edges[k].j, lid = edgeLid[k];
        edgeId32[(size_t)u * (size_t)n + (size_t)v] = lid;
        edgeId32[(size_t)v * (size_t)n + (size_t)u] = lid;
      }
    }
    scratchCur.assign(n, 0);  // posInOrder
    for (int d = 0; d < n; ++d) scratchCur[(size_t)order[(size_t)d]] = d;
    prevOff.assign((size_t)n + 1, 0);
    for (int d = 0; d < n; ++d) {
      const int v = order[(size_t)d];
      int cnt = 0;
      for (int p = adjOff[(size_t)v]; p < adjOff[(size_t)v + 1]; ++p) {
        if (scratchCur[(size_t)adj[(size_t)p].nbr] < d) ++cnt;
      }
      prevOff[(size_t)d + 1] = prevOff[(size_t)d] + cnt;
    }
    prevEdges.resize((size_t)prevOff[(size_t)n]);
    for (int d = 0; d < n; ++d) {
      const int v = order[(size_t)d];
      int dst = prevOff[(size_t)d];
      for (int p = adjOff[(size_t)v]; p < adjOff[(size_t)v + 1]; ++p) {
        const AdjEdge e = adj[(size_t)p];
        if (scratchCur[(size_t)e.nbr] < d) {
          prevEdges[(size_t)dst++] = {e.nbr, e.lid};
        }
      }
    }
  }

  std::vector<std::vector<int>> out;
  out.reserve(16);
  out.push_back(identity);
  std::vector<int> map(n, -1);
  flagBuf.assign(n, 0);  // used
  scratchCur.assign(n, 0);  // placedAdjCount
  int examined = 0;
  int diffCount = 0;

  auto compatible = [&](int depth, int v, int w) -> bool {
    if (simpleGraph) {
      const int pb = prevOff[(size_t)depth], pe = prevOff[(size_t)depth + 1];
      if (scratchCur[(size_t)w] != pe - pb) return false;
      if (useEdgeId8) {
        const uint8_t* rowW = edgeId8.data() + (size_t)w * (size_t)n;
        for (int p = pb; p < pe; ++p) {
          const PrevEdge peEdge = prevEdges[(size_t)p];
          if ((int)rowW[map[peEdge.u]] != peEdge.lid) return false;
        }
      } else {
        const int* rowW = edgeId32.data() + (size_t)w * (size_t)n;
        for (int p = pb; p < pe; ++p) {
          const PrevEdge peEdge = prevEdges[(size_t)p];
          if (rowW[map[peEdge.u]] != peEdge.lid) return false;
        }
      }
      return true;
    }
    const int* rowV = edgeId32.data() + (size_t)v * (size_t)n;
    const int* rowW = edgeId32.data() + (size_t)w * (size_t)n;
    const int sv = rowV[v], sw = rowW[w];
    if (sv < 0 || sw < 0 || sv != sw) return false;
    for (int d = 0; d < depth; ++d) {
      const int u = order[(size_t)d];
      const int ev = rowV[u], ew = rowW[map[u]];
      if (ev < 0 || ew < 0 || ev != ew) return false;
    }
    return true;
  };

  auto search = [&](auto& self, int depth) -> void {
    if (examined >= max) return;
    if (depth == n) {
      ++examined;
      if (diffCount > 0) out.push_back(map);
      return;
    }
    const int v = order[(size_t)depth];
    const int cb = scratchOff[(size_t)cls[v]], ce = scratchOff[(size_t)cls[v] + 1];
    auto tryVertex = [&](int w) {
      if (flagBuf[w] || !compatible(depth, v, w)) return;
      map[v] = w;
      flagBuf[w] = 1;
      if (w != v) ++diffCount;
      if (simpleGraph) {
        for (int p = adjOff[(size_t)w]; p < adjOff[(size_t)w + 1]; ++p) ++scratchCur[(size_t)adj[(size_t)p].nbr];
      }
      self(self, depth + 1);
      if (simpleGraph) {
        for (int p = adjOff[(size_t)w]; p < adjOff[(size_t)w + 1]; ++p) --scratchCur[(size_t)adj[(size_t)p].nbr];
      }
      if (w != v) --diffCount;
      flagBuf[w] = 0;
      map[v] = -1;
    };
    tryVertex(v);
    if (examined >= max) return;
    for (int p = cb; p < ce; ++p) {
      if (examined >= max) break;
      const int w = classMem[(size_t)p];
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
  size_t unitIdx = 0;
  const std::vector<std::vector<int>>* localPerms = nullptr;
};

struct CsrBondEdge {
  int other;
  int bond;
};

inline std::vector<uint8_t> conjugatedBondsImpl(const std::vector<std::string>& element,
                                                std::vector<int> charge,
                                                const std::vector<Bond>& bonds,
                                                std::vector<int>* outOff,
                                                std::vector<CsrBondEdge>* outAdj) {
  const int n = (int)element.size();
  if ((int)charge.size() != n) throw std::invalid_argument("conjugatedBonds: charge size mismatch");
  const size_t nBonds = bonds.size();
  if (nBonds == 0) {
    if (outOff) outOff->assign((size_t)n + 1, 0);
    if (outAdj) outAdj->clear();
    return {};
  }

  std::vector<double> contrib(nBonds);
  std::vector<int> off((size_t)n + 1, 0);
  std::vector<int> degree(n, 0);
  std::vector<double> sumV(n, 0.0);
  for (size_t k = 0; k < nBonds; ++k) {
    const int u = bonds[k].i, v = bonds[k].j;
    if (u < 0 || u >= n || v < 0 || v >= n)
      throw std::out_of_range("conjugatedBonds: bond atom index out of range");
    const int t = bonds[k].type;
    const double c = t == AROMATIC ? 1.5 : t == AROMATIC_SINGLE ? 1 : t == AROMATIC_DOUBLE ? 2
                   : t == AROMATIC_TRIPLE ? 3 : t == COORDINATION ? 0 : orderByType(t, 1);
    contrib[k] = c;
    ++off[(size_t)u + 1];
    ++off[(size_t)v + 1];
    if (t != COORDINATION) { ++degree[u]; ++degree[v]; }
    sumV[u] += c;
    sumV[v] += c;
  }
  for (int i = 0; i < n; ++i) off[(size_t)i + 1] += off[(size_t)i];

  auto buildCsrAdj = [&](std::vector<CsrBondEdge>& adj) {
    adj.resize((size_t)off[(size_t)n]);
    std::vector<int> cur(off.begin(), off.begin() + n);
    for (size_t k = 0; k < nBonds; ++k) {
      const int u = bonds[k].i, v = bonds[k].j;
      adj[(size_t)cur[(size_t)u]++] = {v, (int)k};
      adj[(size_t)cur[(size_t)v]++] = {u, (int)k};
    }
  };

  std::vector<int> explicitV(n);
  std::vector<FastPeriodic> ptab(n);
  for (int i = 0; i < n; ++i) {
    explicitV[i] = (int)std::round(sumV[i] + 0.1);
    ptab[i] = fastPeriodic(element[i]);
  }

  auto implicit = [&](int i, int chgIn) -> int64_t {
    const auto& p = ptab[i];
    if (p.dv == -1 || p.valences[p.nVal - 1] == -1) return 0;
    int64_t chg = chgIn;
    if (p.early) chg = -chg;
    if (p.z == 6 && chg > 0) chg = -chg;
    for (int k = 0; k < p.nVal; ++k) {
      if ((int64_t)explicitV[i] <= (int64_t)p.valences[k] + chg)
        return (int64_t)p.valences[k] + chg - explicitV[i];
    }
    return -1;
  };

  std::vector<int64_t> hydrogens(n);
  bool anyViolator = false;
  for (int i = 0; i < n; ++i) {
    hydrogens[i] = implicit(i, charge[i]);
    if (hydrogens[i] < 0) anyViolator = true;
  }
  if (anyViolator) {
    std::vector<int> fixed = charge;
    for (int i = 0; i < n; ++i) {
      if (hydrogens[i] < 0) fixed[i] = explicitV[i] - ptab[i].dv;
    }
    for (int i = 0; i < n; ++i) {
      hydrogens[i] = implicit(i, fixed[i]);
      if (hydrogens[i] < 0) {
        if (outOff && outAdj) {
          buildCsrAdj(*outAdj);
          *outOff = std::move(off);
        }
        return std::vector<uint8_t>(nBonds, 0);
      }
    }
    charge = std::move(fixed);
  }

  std::vector<uint8_t> cand(n, 0);
  bool anyActiveCenter = false;
  for (int i = 0; i < n; ++i) {
    const auto& p = ptab[i];
    if (p.dv <= 1) continue;
    if (!(p.z <= 10 || (p.nouter != 5 && p.nouter != 6) || (p.nouter == 6 && p.z < 52))) continue;
    const int64_t deg = (int64_t)degree[i] + hydrogens[i];
    if (deg > 3) continue;
    const int64_t nlp = std::max<int64_t>((int64_t)p.nouter - p.dv - (int64_t)charge[i], 0);
    int64_t res = ((int64_t)p.dv - deg) + nlp;
    if (res > 1 && explicitV[i] - degree[i] > 1) res = 1;
    if (res > 0) {
      cand[i] = 1;
      if (deg >= 2 && off[(size_t)i + 1] - off[(size_t)i] >= 2) anyActiveCenter = true;
    }
  }

  std::vector<uint8_t> conj(nBonds);
  for (size_t k = 0; k < nBonds; ++k) conj[k] = aromaticType(bonds[k].type);

  if (anyActiveCenter || (outOff && outAdj)) {
    std::vector<CsrBondEdge> localAdj;
    std::vector<CsrBondEdge>& adj = outAdj ? *outAdj : localAdj;
    buildCsrAdj(adj);
    if (anyActiveCenter) {
      for (int i = 0; i < n; ++i) {
        if (!cand[i]) continue;
        const int64_t sbo = (int64_t)degree[i] + hydrogens[i];
        if (sbo < 2 || sbo > 3) continue;
        const int beg = off[(size_t)i], end = off[(size_t)i + 1];
        for (int p1 = beg; p1 < end; ++p1) {
          const int b1 = adj[(size_t)p1].bond;
          if (contrib[(size_t)b1] < 1.5) continue;
          for (int p2 = beg; p2 < end; ++p2) {
            const int b2 = adj[(size_t)p2].bond;
            if (b1 == b2) continue;
            const int other = adj[(size_t)p2].other;
            if (cand[other]) { conj[(size_t)b1] = 1; conj[(size_t)b2] = 1; }
          }
        }
      }
    }
    if (outOff) *outOff = std::move(off);
  }
  return conj;
}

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
  return detail::conjugatedBondsImpl(element, std::move(charge), bonds, nullptr, nullptr);
}

/** `_resonance_normalized_bond_orders`. */
inline std::vector<double> normalizedBondOrders(const std::vector<std::string>& element,
                                                const std::vector<int>& charge,
                                                const std::vector<Bond>& bonds,
                                                const std::vector<int>& nHeavy) {
  const int n = (int)element.size();
  if (nHeavy.size() < element.size())
    throw std::invalid_argument("normalizedBondOrders: nHeavy size smaller than element size");
  const size_t nBonds = bonds.size();
  std::vector<double> raw(nBonds), orders(nBonds);
  for (size_t k = 0; k < nBonds; ++k) raw[k] = orders[k] = bondOrder(bonds[k].type);
  std::vector<int> off;
  std::vector<detail::CsrBondEdge> adj;
  const std::vector<uint8_t> conj = detail::conjugatedBondsImpl(element, charge, bonds, &off, &adj);
  if (nBonds == 0) return orders;
  for (size_t k = 0; k < nBonds; ++k) {
    if (conj[k] && (raw[k] == 1 || raw[k] == 2 || aromaticType(bonds[k].type))) orders[k] = RESONANT;
  }
  for (int centre = 0; centre < n; ++centre) {
    const int beg = off[(size_t)centre], end = off[(size_t)centre + 1];
    if (end - beg < 2) continue;
    int nTerm = 0;
    for (int p = beg; p < end; ++p) {
      const int nb = adj[(size_t)p].other;
      if (nHeavy[nb] == 1 && !(element[nb].size() == 1 && element[nb][0] == 'C')) ++nTerm;
    }
    if (nTerm < 2) continue;
    // Group terminal (nHeavy == 1) non-carbon neighbours by element.
    for (int a = beg; a < end; ++a) {
      const int nb = adj[(size_t)a].other;
      if (nHeavy[nb] != 1 || (element[nb].size() == 1 && element[nb][0] == 'C')) continue;
      const std::string& el = element[nb];
      bool seenEl = false;
      for (int p = beg; p < a; ++p) {
        const int prev = adj[(size_t)p].other;
        if (nHeavy[prev] == 1 && element[prev] == el) { seenEl = true; break; }
      }
      if (seenEl) continue;
      int cnt = 0;
      bool triple = false;
      for (int q = a; q < end; ++q) {
        const int cur = adj[(size_t)q].other;
        if (nHeavy[cur] == 1 && element[cur] == el) {
          ++cnt;
          if (raw[(size_t)adj[(size_t)q].bond] == 3) triple = true;
        }
      }
      if (cnt < 2 || triple) continue;
      for (int q = a; q < end; ++q) {
        const int cur = adj[(size_t)q].other;
        if (nHeavy[cur] == 1 && element[cur] == el) {
          orders[(size_t)adj[(size_t)q].bond] = RESONANT;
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
  if (labels.size() < edges.size())
    throw std::invalid_argument("automorphisms: labels size smaller than edges size");
  if (n <= 1 || max <= 0) {
    std::vector<int> identity(n);
    for (int i = 0; i < n; ++i) identity[i] = i;
    return {identity};
  }
  bool allSame = true;
  for (int i = 1; i < n; ++i) {
    if (!detail::fastStrEq(colour[(size_t)i], colour[0])) { allSame = false; break; }
  }
  if (allSame) {
    std::vector<int> initCls(n, 0);
    return detail::automorphismsCore(initCls, edges, labels, max, 1);
  }
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](int a, int b) {
    const std::string& sa = colour[(size_t)a];
    const std::string& sb = colour[(size_t)b];
    if (sa.size() != sb.size()) return sa.size() < sb.size();
    return sa.empty() ? false : std::memcmp(sa.data(), sb.data(), sa.size()) < 0;
  });
  std::vector<int> initCls(n);
  int numClasses = 0;
  initCls[(size_t)idx[0]] = 0;
  for (int i = 1; i < n; ++i) {
    if (!detail::fastStrEq(colour[(size_t)idx[i]], colour[(size_t)idx[i - 1]])) ++numClasses;
    initCls[(size_t)idx[i]] = numClasses;
  }
  ++numClasses;
  return detail::automorphismsCore(initCls, edges, labels, max, numClasses);
}

/** `count_heavy_neighbors`. */
inline std::vector<int> heavyNeighbours(const View& v) {
  if (v.n < 0) throw std::invalid_argument("heavyNeighbours: negative atom count");
  if (v.element.size() < (size_t)v.n)
    throw std::invalid_argument("heavyNeighbours: element size smaller than atom count");
  std::vector<int> c((size_t)v.n, 0);
  auto hydrogen = [](const std::string& e) { return e == "H" || e == "D" || e == "T"; };
  for (const Bond& b : v.bonds) {
    if (b.i < 0 || b.i >= v.n || b.j < 0 || b.j >= v.n)
      throw std::out_of_range("heavyNeighbours: bond atom index out of range");
    if (hydrogen(v.element[(size_t)b.i]) || hydrogen(v.element[(size_t)b.j])) continue;
    ++c[(size_t)b.i];
    ++c[(size_t)b.j];
  }
  return c;
}

inline std::vector<int> residueIndex(const View& v) {
  if (v.n < 0) throw std::invalid_argument("residueIndex: negative atom count");
  if (v.chainId.size() < (size_t)v.n || v.resId.size() < (size_t)v.n || v.insCode.size() < (size_t)v.n)
    throw std::invalid_argument("residueIndex: residue column shorter than atom count");
  std::vector<int> idx((size_t)v.n, 0);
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
  std::vector<int> unitOff, unitAtoms;  // flat CSR of units
  std::vector<int> bondOff;
  std::vector<Bond> unitBonds;          // flat CSR of intra-unit bonds
  size_t numUnits() const { return unitOff.empty() ? 0 : unitOff.size() - 1; }
};

inline void bucketUnitBonds(const View& v, UnitPartition& up, const std::vector<uint8_t>* activeUnitMask = nullptr) {
  const int n = v.n;
  if (n < 0) throw std::invalid_argument("bucketUnitBonds: negative atom count");
  const size_t nUnits = up.numUnits();
  if (activeUnitMask && activeUnitMask->size() < nUnits)
    throw std::invalid_argument("bucketUnitBonds: activeUnitMask size mismatch");
  std::vector<int> atomUnit((size_t)n, -1), atomLocal((size_t)n, -1);
  for (size_t u = 0; u < nUnits; ++u) {
    if (activeUnitMask && !(*activeUnitMask)[u]) continue;
    const int beg = up.unitOff[u], end = up.unitOff[u + 1];
    if (beg < 0 || end < beg || (size_t)end > up.unitAtoms.size())
      throw std::out_of_range("bucketUnitBonds: unitOff range out of bounds");
    for (int k = beg; k < end; ++k) {
      const int g = up.unitAtoms[(size_t)k];
      if (g < 0 || g >= n)
        throw std::out_of_range("bucketUnitBonds: unit atom index out of range");
      atomUnit[(size_t)g] = (int)u;
      atomLocal[(size_t)g] = k - beg;
    }
  }
  up.bondOff.assign(nUnits + 1, 0);
  for (const Bond& b : v.bonds) {
    if (b.i < 0 || b.i >= n || b.j < 0 || b.j >= n)
      throw std::out_of_range("bucketUnitBonds: bond atom index out of range");
    const int ua = atomUnit[(size_t)b.i];
    if (ua >= 0 && ua == atomUnit[(size_t)b.j]) ++up.bondOff[(size_t)ua + 1];
  }
  for (size_t u = 0; u < nUnits; ++u) up.bondOff[u + 1] += up.bondOff[u];
  up.unitBonds.resize((size_t)up.bondOff[nUnits]);
  std::vector<int> cur(up.bondOff.begin(), up.bondOff.begin() + static_cast<std::ptrdiff_t>(nUnits));
  for (const Bond& b : v.bonds) {
    const int ua = atomUnit[(size_t)b.i];
    if (ua >= 0 && ua == atomUnit[(size_t)b.j]) {
      up.unitBonds[(size_t)cur[(size_t)ua]++] = {atomLocal[(size_t)b.i], atomLocal[(size_t)b.j], b.type};
    }
  }
}

inline UnitPartition buildUnitPartition(const View& v, bool needBonds = true) {
  UnitPartition up;
  const int n = v.n;
  if (n < 0) throw std::invalid_argument("buildUnitPartition: negative atom count");
  if (n == 0) return up;
  if (v.pnUnit.size() < (size_t)n || v.isPolymer.size() < (size_t)n || v.charge.size() < (size_t)n)
    throw std::invalid_argument("buildUnitPartition: view column shorter than atom count");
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
  std::vector<uint8_t> pnNonPoly;
  std::unordered_map<std::string, int> pnSeen;
  pnSeen.reserve(64);
  std::vector<int> atomPnIdx(n, 0);
  int lastPnIdx = -1;
  for (int i = 0; i < n; ++i) {
    if (i > 0 && v.pnUnit[i] == v.pnUnit[i - 1]) {
      atomPnIdx[i] = lastPnIdx;
    } else {
      auto [it, ins] = pnSeen.emplace(v.pnUnit[i], (int)pnIds.size());
      if (ins) {
        pnIds.push_back(v.pnUnit[i]);
        pnNonPoly.push_back(0);
      }
      lastPnIdx = it->second;
      atomPnIdx[i] = lastPnIdx;
    }
    if (!v.isPolymer[i]) pnNonPoly[(size_t)lastPnIdx] = 1;
  }
  const size_t nPn = pnIds.size();
  std::vector<int> pnOrder(nPn);
  std::iota(pnOrder.begin(), pnOrder.end(), 0);
  std::sort(pnOrder.begin(), pnOrder.end(), [&](int a, int b) { return pnIds[(size_t)a] < pnIds[(size_t)b]; });
  std::vector<int> pnRank(nPn);
  for (size_t k = 0; k < nPn; ++k) pnRank[(size_t)pnOrder[k]] = (int)k;

  std::vector<int64_t> unitOf(n);
  bool alreadySorted = true;
  for (int i = 0; i < n; ++i) {
    const int pi = atomPnIdx[i];
    unitOf[i] = pnNonPoly[(size_t)pi] ? (int64_t)n + 1 + (int64_t)pnRank[(size_t)pi] : (int64_t)up.res[i];
    if (i > 0 && unitOf[i] < unitOf[i - 1]) alreadySorted = false;
  }
  up.unitAtoms.resize(n);
  std::iota(up.unitAtoms.begin(), up.unitAtoms.end(), 0);
  if (!alreadySorted) {
    std::stable_sort(up.unitAtoms.begin(), up.unitAtoms.end(),
                     [&](int a, int b) { return unitOf[a] < unitOf[b]; });
  }
  up.unitOff.reserve((size_t)n / 4 + 2);
  up.unitOff.push_back(0);
  for (int k = 1; k < n; ++k) {
    if (unitOf[up.unitAtoms[(size_t)k]] != unitOf[up.unitAtoms[(size_t)k - 1]]) {
      up.unitOff.push_back(k);
    }
  }
  up.unitOff.push_back(n);

  if (needBonds) bucketUnitBonds(v, up, nullptr);
  return up;
}

inline const std::vector<std::vector<int>>& solveUnitCached(
    const View& v, const UnitPartition& up, size_t u, int max,
    std::unordered_map<UnitSig, std::vector<std::vector<int>>, UnitSigHash>& cache,
    UnitSig& sig, std::vector<int>& ranks, std::vector<int>& colIdx) {
  const int ub = up.unitOff[u], ue = up.unitOff[u + 1];
  const int m = ue - ub;
  const int* indices = up.unitAtoms.data() + ub;
  const int bb = up.bondOff[u], be = up.bondOff[u + 1];
  const int nBonds = be - bb;
  const Bond* bondsPtr = up.unitBonds.data() + bb;

  // Compute residue rank within the unit (identical to original).
  const bool single = up.res[indices[0]] == up.res[indices[m - 1]];
  ranks.clear();
  if (!single) {
    ranks.reserve((size_t)m);
    for (int k = 0; k < m; ++k) ranks.push_back(up.res[indices[k]]);
    std::sort(ranks.begin(), ranks.end());
    ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
  }

  sig.n = m;
  sig.atoms.resize((size_t)m * 4);
  uint64_t h = mix64((uint64_t)m ^ ((uint64_t)nBonds << 32));
  for (int k = 0; k < m; ++k) {
    const int g = indices[k];
    const int rank = v.isPolymer[g]
        ? (single ? 0 : (int)(std::lower_bound(ranks.begin(), ranks.end(), up.res[g]) - ranks.begin()))
        : -1;
    sig.atoms[(size_t)k * 4 + 0] = up.elemId[g];
    sig.atoms[(size_t)k * 4 + 1] = v.charge[g];
    sig.atoms[(size_t)k * 4 + 2] = up.heavy[g];
    sig.atoms[(size_t)k * 4 + 3] = rank;
    h = hashCombine(h, ((uint64_t)(uint32_t)up.elemId[g] << 32) | (uint32_t)v.charge[g]);
    h = hashCombine(h, ((uint64_t)(uint32_t)up.heavy[g] << 32) | (uint32_t)rank);
  }
  sig.bonds.resize((size_t)nBonds * 3);
  for (int k = 0; k < nBonds; ++k) {
    sig.bonds[(size_t)k * 3 + 0] = bondsPtr[k].i;
    sig.bonds[(size_t)k * 3 + 1] = bondsPtr[k].j;
    sig.bonds[(size_t)k * 3 + 2] = bondsPtr[k].type;
    h = hashCombine(h, ((uint64_t)(uint32_t)bondsPtr[k].i << 32) | (uint32_t)bondsPtr[k].j);
    h = hashCombine(h, (uint64_t)(uint32_t)bondsPtr[k].type);
  }
  sig.hash = h;

  auto it = cache.find(sig);
  if (it != cache.end()) return it->second;

  // Cache miss: assign dense initial colors by sorting (elemId, heavy, rank) — zero unordered_map.
  colIdx.resize((size_t)m);
  std::iota(colIdx.begin(), colIdx.end(), 0);
  auto lessColor = [&](int a, int b) {
    const int* pa = sig.atoms.data() + (size_t)a * 4;
    const int* pb = sig.atoms.data() + (size_t)b * 4;
    if (pa[0] != pb[0]) return pa[0] < pb[0];
    if (pa[2] != pb[2]) return pa[2] < pb[2];
    return pa[3] < pb[3];
  };
  std::sort(colIdx.begin(), colIdx.end(), lessColor);
  std::vector<int> initCls((size_t)m);
  int numClasses = 0;
  initCls[(size_t)colIdx[0]] = 0;
  for (int k = 1; k < m; ++k) {
    const int* pa = sig.atoms.data() + (size_t)colIdx[(size_t)k - 1] * 4;
    const int* pb = sig.atoms.data() + (size_t)colIdx[(size_t)k] * 4;
    if (pa[0] != pb[0] || pa[2] != pb[2] || pa[3] != pb[3]) ++numClasses;
    initCls[(size_t)colIdx[(size_t)k]] = numClasses;
  }
  ++numClasses;

  std::vector<std::vector<int>> perms;
  if (numClasses == m || m <= 1 || max <= 0) {
    std::vector<int> identity((size_t)m);
    for (int k = 0; k < m; ++k) identity[(size_t)k] = k;
    perms.push_back(std::move(identity));
  } else {
    std::vector<std::string> element;
    std::vector<int> charge, nHeavy;
    element.reserve((size_t)m);
    charge.reserve((size_t)m);
    nHeavy.reserve((size_t)m);
    for (int k = 0; k < m; ++k) {
      const int g = indices[k];
      element.push_back(v.element[g]);
      charge.push_back(v.charge[g]);
      nHeavy.push_back(up.heavy[g]);
    }
    std::vector<Bond> bonds(bondsPtr, bondsPtr + nBonds);
    const std::vector<double> orders = normalizedBondOrders(element, charge, bonds, nHeavy);
    perms = automorphismsCore(initCls, bonds, orders, max, numClasses);
  }
  return cache.emplace(sig, std::move(perms)).first->second;
}

}  // namespace detail

/** `find_automorphisms_with_networkx`: per unit, rows of global atoms (row 0 the identity). */
inline std::vector<std::vector<std::vector<int>>> automorphismUnits(const View& v, int max = 1000) {
  std::vector<std::vector<std::vector<int>>> out;
  if (v.n == 0) return out;
  const detail::UnitPartition up = detail::buildUnitPartition(v);
  const size_t nUnits = up.numUnits();
  std::unordered_map<detail::UnitSig, std::vector<std::vector<int>>, detail::UnitSigHash> cache;
  cache.reserve(64);
  detail::UnitSig scratchSig;
  std::vector<int> scratchRanks, scratchColIdx;
  out.reserve(nUnits);
  for (size_t u = 0; u < nUnits; ++u) {
    const int ub = up.unitOff[u];
    const int* indices = up.unitAtoms.data() + ub;
    const auto& localPerms = detail::solveUnitCached(v, up, u, max, cache, scratchSig, scratchRanks, scratchColIdx);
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
  if (pred.size() / 3 < (size_t)n || gt.size() / 3 < (size_t)n ||
      (atomClasses && atomClasses->size() < (size_t)n) ||
      (frameMask && frameMask->size() < (size_t)n)) {
    throw std::invalid_argument("rfd4p::symmetry::atomPermutation: coordinate or mask buffer smaller than gtMask");
  }
  for (const auto& rows : units) {
    if (rows.empty()) continue;
    const size_t rowLen = rows[0].size();
    for (const auto& r : rows) {
      if (r.size() != rowLen)
        throw std::invalid_argument("rfd4p::symmetry::atomPermutation: ragged unit permutation row");
      for (const int idx : r) {
        if (idx < 0 || idx >= n)
          throw std::out_of_range("rfd4p::symmetry::atomPermutation: unit atom index out of range");
      }
    }
  }
  std::vector<int> perm(n);
  for (int i = 0; i < n; ++i) perm[i] = i;
  bool anyMulti = false;
  for (const auto& rows : units) {
    if (rows.size() > 1 && !rows[0].empty()) { anyMulti = true; break; }
  }
  if (!anyMulti) return perm;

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
      out3[0] = pred[(size_t)d * 3]; out3[1] = pred[(size_t)d * 3 + 1]; out3[2] = pred[(size_t)d * 3 + 2];
      return;
    }
    const double x = pred[(size_t)d * 3] - fit.mobileCenter[0];
    const double y = pred[(size_t)d * 3 + 1] - fit.mobileCenter[1];
    const double z = pred[(size_t)d * 3 + 2] - fit.mobileCenter[2];
    out3[0] = x * R[0] + y * R[1] + z * R[2] + fit.fixedCenter[0];
    out3[1] = x * R[3] + y * R[4] + z * R[5] + fit.fixedCenter[1];
    out3[2] = x * R[6] + y * R[7] + z * R[8] + fit.fixedCenter[2];
  };

  std::vector<int> activePos;
  std::vector<int> activeDestCls;
  std::vector<double> movedBuf;
  for (const auto& rows : units) {
    if (rows.size() <= 1 || rows[0].empty()) continue;
    const std::vector<int>& dest = rows[0];
    const int m = (int)dest.size();
    activePos.clear();
    for (int k = 0; k < m; ++k) {
      const int dk = dest[(size_t)k];
      if (!gtMask[dk] || (atomClasses && (*atomClasses)[dk] < 0)) continue;
      bool moves = false;
      for (size_t c = 1; c < rows.size(); ++c) {
        if (rows[c][(size_t)k] != dk) { moves = true; break; }
      }
      if (moves) activePos.push_back(k);
    }
    const int nActive = (int)activePos.size();
    if (nActive == 0) continue;
    movedBuf.resize((size_t)nActive * 3);
    if (atomClasses) activeDestCls.resize((size_t)nActive);
    for (int a = 0; a < nActive; ++a) {
      const int dk = dest[(size_t)activePos[(size_t)a]];
      movedAt(dk, &movedBuf[(size_t)a * 3]);
      if (atomClasses) activeDestCls[(size_t)a] = (*atomClasses)[dk];
    }
    size_t best = 0;
    double bestErr = INFINITY;
    if (atomClasses) {
      const int* clsPtr = atomClasses->data();
      for (size_t c = 0; c < rows.size(); ++c) {
        const int* src = rows[c].data();
        bool legal = true;
        double err = 0;
        for (int a = 0; a < nActive; ++a) {
          const int s = src[activePos[(size_t)a]];
          if (!gtMask[s] || clsPtr[s] != activeDestCls[(size_t)a]) {
            legal = false;
            break;
          }
          const double dx = movedBuf[(size_t)a * 3] - gt[(size_t)s * 3];
          const double dy = movedBuf[(size_t)a * 3 + 1] - gt[(size_t)s * 3 + 1];
          const double dz = movedBuf[(size_t)a * 3 + 2] - gt[(size_t)s * 3 + 2];
          err += dx * dx + dy * dy + dz * dz;
        }
        err = legal && std::isfinite(err) ? err / nActive : INFINITY;
        if (err < bestErr) { bestErr = err; best = c; }
      }
    } else {
      for (size_t c = 0; c < rows.size(); ++c) {
        const int* src = rows[c].data();
        bool legal = true;
        double err = 0;
        for (int a = 0; a < nActive; ++a) {
          const int s = src[activePos[(size_t)a]];
          if (!gtMask[s]) {
            legal = false;
            break;
          }
          const double dx = movedBuf[(size_t)a * 3] - gt[(size_t)s * 3];
          const double dy = movedBuf[(size_t)a * 3 + 1] - gt[(size_t)s * 3 + 1];
          const double dz = movedBuf[(size_t)a * 3 + 2] - gt[(size_t)s * 3 + 2];
          err += dx * dx + dy * dy + dz * dz;
        }
        err = legal && std::isfinite(err) ? err / nActive : INFINITY;
        if (err < bestErr) { bestErr = err; best = c; }
      }
    }
    const std::vector<int>& chosen = rows[best];
    for (int a = 0; a < nActive; ++a) {
      const int k = activePos[(size_t)a];
      perm[dest[(size_t)k]] = chosen[(size_t)k];
    }
  }
  return perm;
}

/** `permute_gt_atoms`. */
inline std::vector<double> permuteGtAtoms(const std::vector<double>& pred, const std::vector<double>& gt,
                                          const View& view, const std::vector<int>* atomClasses,
                                          const std::vector<uint8_t>* frameMask) {
  if (view.n < 0) throw std::invalid_argument("rfd4p::symmetry::permuteGtAtoms: negative View atom count");
  const int n = view.n;
  if (n == 0) return gt;
  if (pred.size() / 3 < (size_t)n || gt.size() / 3 < (size_t)n ||
      (atomClasses && atomClasses->size() < (size_t)n) ||
      (frameMask && frameMask->size() < (size_t)n)) {
    throw std::invalid_argument("rfd4p::symmetry::permuteGtAtoms: coordinate or mask buffer smaller than view.n");
  }
  if (atomClasses) {
    // Check if any non-negative class appears at least twice (zero heap alloc for classes in [0, 4096)).
    uint64_t seenBits[64] = {};
    std::vector<int> overflow;
    bool hasDup = false;
    for (const int c : *atomClasses) {
      if (c < 0) continue;
      if (c < 4096) {
        const uint64_t bit = 1ULL << (c & 63);
        uint64_t& word = seenBits[c >> 6];
        if (word & bit) { hasDup = true; break; }
        word |= bit;
      } else {
        overflow.push_back(c);
      }
    }
    if (!hasDup && overflow.size() >= 2) {
      std::sort(overflow.begin(), overflow.end());
      for (size_t i = 1; i < overflow.size(); ++i) {
        if (overflow[i] == overflow[i - 1]) { hasDup = true; break; }
      }
    }
    if (!hasDup) return gt;
  }
  std::vector<uint8_t> gtMask(n);
  bool observed = false;
  for (int i = 0; i < n; ++i) observed |= (gtMask[i] = finiteAt(gt, i));
  if (!observed) return gt;

  detail::UnitPartition up = detail::buildUnitPartition(view, /*needBonds=*/false);
  const size_t nUnits = up.numUnits();

  // Active-class & element-multiplicity pruning BEFORE bond bucketing: a unit can only
  // have a legal non-identity permutation if at least two observed atoms in it share
  // (elemId, heavy, activeClass).
  std::vector<uint8_t> candUnit(nUnits, 0);
  bool anyCandUnit = false;
  struct CandKey {
    int elemId, heavy, cls;
    bool operator<(const CandKey& o) const {
      if (elemId != o.elemId) return elemId < o.elemId;
      if (heavy != o.heavy) return heavy < o.heavy;
      return cls < o.cls;
    }
    bool operator==(const CandKey& o) const {
      return elemId == o.elemId && heavy == o.heavy && cls == o.cls;
    }
  };
  std::vector<CandKey> candKeys;
  for (size_t u = 0; u < nUnits; ++u) {
    const int ub = up.unitOff[u], ue = up.unitOff[u + 1];
    const int m = ue - ub;
    if (m <= 1) continue;
    const int* indices = up.unitAtoms.data() + ub;
    bool hasCandidatePair = false;
    if (m <= 32) {
      for (int a = 0; a < m && !hasCandidatePair; ++a) {
        const int ga = indices[a];
        if (!gtMask[ga]) continue;
        const int ca = atomClasses ? (*atomClasses)[ga] : 0;
        if (ca < 0) continue;
        const int ea = up.elemId[ga], ha = up.heavy[ga];
        for (int b = a + 1; b < m; ++b) {
          const int gb = indices[b];
          if (!gtMask[gb]) continue;
          if (atomClasses && (*atomClasses)[gb] != ca) continue;
          if (up.elemId[gb] == ea && up.heavy[gb] == ha) {
            hasCandidatePair = true;
            break;
          }
        }
      }
    } else {
      candKeys.clear();
      for (int a = 0; a < m; ++a) {
        const int ga = indices[a];
        if (!gtMask[ga]) continue;
        const int ca = atomClasses ? (*atomClasses)[ga] : 0;
        if (ca < 0) continue;
        candKeys.push_back({up.elemId[ga], up.heavy[ga], ca});
      }
      if (candKeys.size() >= 2) {
        std::sort(candKeys.begin(), candKeys.end());
        for (size_t k = 1; k < candKeys.size(); ++k) {
          if (candKeys[k] == candKeys[k - 1]) { hasCandidatePair = true; break; }
        }
      }
    }
    if (hasCandidatePair) {
      candUnit[u] = 1;
      anyCandUnit = true;
    }
  }
  if (!anyCandUnit) return gt;

  detail::bucketUnitBonds(view, up, &candUnit);
  std::unordered_map<detail::UnitSig, std::vector<std::vector<int>>, detail::UnitSigHash> cache;
  cache.reserve(64);
  detail::UnitSig scratchSig;
  std::vector<int> scratchRanks, scratchColIdx;
  std::vector<detail::UnitPermEntry> activeUnits;
  for (size_t u = 0; u < nUnits; ++u) {
    if (!candUnit[u]) continue;
    const auto& localPerms = detail::solveUnitCached(view, up, u, 1000, cache, scratchSig, scratchRanks, scratchColIdx);
    if (localPerms.size() > 1) activeUnits.push_back({u, &localPerms});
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
      out3[0] = pred[(size_t)d * 3]; out3[1] = pred[(size_t)d * 3 + 1]; out3[2] = pred[(size_t)d * 3 + 2];
      return;
    }
    const double x = pred[(size_t)d * 3] - fit.mobileCenter[0];
    const double y = pred[(size_t)d * 3 + 1] - fit.mobileCenter[1];
    const double z = pred[(size_t)d * 3 + 2] - fit.mobileCenter[2];
    out3[0] = x * R[0] + y * R[1] + z * R[2] + fit.fixedCenter[0];
    out3[1] = x * R[3] + y * R[4] + z * R[5] + fit.fixedCenter[1];
    out3[2] = x * R[6] + y * R[7] + z * R[8] + fit.fixedCenter[2];
  };

  std::vector<double> out = gt;
  std::vector<int> activePos;
  std::vector<int> activeDestCls;
  std::vector<double> movedBuf;
  for (const auto& entry : activeUnits) {
    const int ub = up.unitOff[entry.unitIdx], ue = up.unitOff[entry.unitIdx + 1];
    const int* dest = up.unitAtoms.data() + ub;
    const auto& localPerms = *entry.localPerms;
    const int m = ue - ub;
    activePos.clear();
    for (int k = 0; k < m; ++k) {
      const int dk = dest[k];
      if (!gtMask[dk] || (atomClasses && (*atomClasses)[dk] < 0)) continue;
      bool moves = false;
      for (size_t c = 1; c < localPerms.size(); ++c) {
        if (localPerms[c][(size_t)k] != k) { moves = true; break; }
      }
      if (moves) activePos.push_back(k);
    }
    const int nActive = (int)activePos.size();
    if (nActive == 0) continue;
    movedBuf.resize((size_t)nActive * 3);
    if (atomClasses) activeDestCls.resize((size_t)nActive);
    for (int a = 0; a < nActive; ++a) {
      const int dk = dest[activePos[(size_t)a]];
      movedAt(dk, &movedBuf[(size_t)a * 3]);
      if (atomClasses) activeDestCls[(size_t)a] = (*atomClasses)[dk];
    }
    size_t best = 0;
    double bestErr = INFINITY;
    if (atomClasses) {
      const int* clsPtr = atomClasses->data();
      for (size_t c = 0; c < localPerms.size(); ++c) {
        const int* lp = localPerms[c].data();
        bool legal = true;
        double err = 0;
        for (int a = 0; a < nActive; ++a) {
          const int s = dest[lp[activePos[(size_t)a]]];
          if (!gtMask[s] || clsPtr[s] != activeDestCls[(size_t)a]) {
            legal = false;
            break;
          }
          const double dx = movedBuf[(size_t)a * 3] - gt[(size_t)s * 3];
          const double dy = movedBuf[(size_t)a * 3 + 1] - gt[(size_t)s * 3 + 1];
          const double dz = movedBuf[(size_t)a * 3 + 2] - gt[(size_t)s * 3 + 2];
          err += dx * dx + dy * dy + dz * dz;
        }
        err = legal && std::isfinite(err) ? err / nActive : INFINITY;
        if (err < bestErr) { bestErr = err; best = c; }
      }
    } else {
      for (size_t c = 0; c < localPerms.size(); ++c) {
        const int* lp = localPerms[c].data();
        bool legal = true;
        double err = 0;
        for (int a = 0; a < nActive; ++a) {
          const int s = dest[lp[activePos[(size_t)a]]];
          if (!gtMask[s]) {
            legal = false;
            break;
          }
          const double dx = movedBuf[(size_t)a * 3] - gt[(size_t)s * 3];
          const double dy = movedBuf[(size_t)a * 3 + 1] - gt[(size_t)s * 3 + 1];
          const double dz = movedBuf[(size_t)a * 3 + 2] - gt[(size_t)s * 3 + 2];
          err += dx * dx + dy * dy + dz * dz;
        }
        err = legal && std::isfinite(err) ? err / nActive : INFINITY;
        if (err < bestErr) { bestErr = err; best = c; }
      }
    }
    if (best != 0) {
      const int* chosen = localPerms[best].data();
      for (int a = 0; a < nActive; ++a) {
        const int k = activePos[(size_t)a];
        const int d = dest[k], s = dest[chosen[k]];
        out[(size_t)d * 3 + 0] = gt[(size_t)s * 3 + 0];
        out[(size_t)d * 3 + 1] = gt[(size_t)s * 3 + 1];
        out[(size_t)d * 3 + 2] = gt[(size_t)s * 3 + 2];
      }
    }
  }
  return out;
}

inline void permutationsOf(const std::vector<int>& items, std::vector<std::vector<int>>& out) {
  const size_t m = items.size();
  if (m <= 1) { out.push_back(items); return; }
  size_t fact = 1;
  for (size_t k = 2; k <= m && fact <= 1000000; ++k) fact *= k;
  out.reserve(out.size() + fact);
  std::vector<int> cur(m);
  std::vector<uint8_t> used(m, 0);
  auto dfs = [&](auto& self, size_t depth) -> void {
    if (depth == m) { out.push_back(cur); return; }
    for (size_t k = 0; k < m; ++k) {
      if (used[k]) continue;
      used[k] = 1;
      cur[depth] = items[k];
      self(self, depth + 1);
      used[k] = 0;
    }
  };
  dfs(dfs, 0);
}

namespace detail {

struct SubunitGroups {
  std::vector<std::vector<std::vector<int>>> groups;  // [g][slot][atom] (only groups with >= 2 copies)
  int64_t totalCount = 1;
};

inline SubunitGroups extractSubunitGroups(const View& v, const std::vector<int>& classes, int limit) {
  if (v.n < 0) throw std::invalid_argument("rfd4p::symmetry::extractSubunitGroups: negative View atom count");
  SubunitGroups sg;
  const int n = v.n;
  if (n == 0) return sg;
  if (v.molIid.size() < (size_t)n || v.molEntity.size() < (size_t)n || v.resName.size() < (size_t)n ||
      v.atomName.size() < (size_t)n || v.element.size() < (size_t)n || v.chainId.size() < (size_t)n ||
      v.chainIid.size() < (size_t)n || v.resId.size() < (size_t)n || v.insCode.size() < (size_t)n ||
      v.isPolymer.size() < (size_t)n || classes.size() < (size_t)n) {
    throw std::invalid_argument("rfd4p::symmetry::extractSubunitGroups: View or classes vector shorter than v.n");
  }

  // Pass 1: group atoms by molIid in first-appearance order (fast path for contiguous runs).
  std::vector<int> atomMol(n);
  std::vector<int> molCount;
  std::vector<int> molFirstAtom;
  std::vector<int> molLastAtom;
  std::vector<uint8_t> molAnyClass;
  std::vector<uint8_t> molContig;
  IntToIntMap molMap;
  int lastMolIdx = -1;
  for (int i = 0; i < n; ++i) {
    int mIdx = lastMolIdx;
    if (i == 0 || v.molIid[i] != v.molIid[i - 1]) {
      bool ins = false;
      mIdx = molMap.findOrInsert(v.molIid[i], (int)molCount.size(), ins);
      if (ins) {
        molCount.push_back(0);
        molFirstAtom.push_back(i);
        molLastAtom.push_back(i);
        molAnyClass.push_back(0);
        molContig.push_back(1);
      }
      lastMolIdx = mIdx;
    }
    atomMol[i] = mIdx;
    if (molCount[(size_t)mIdx] > 0 && i != molLastAtom[(size_t)mIdx] + 1) molContig[(size_t)mIdx] = 0;
    molLastAtom[(size_t)mIdx] = i;
    ++molCount[(size_t)mIdx];
    if (classes[i]) molAnyClass[(size_t)mIdx] = 1;
  }

  const size_t nMols = molCount.size();
  // Keep only active molecules that share (molEntity[first], molCount) with at least one other active molecule.
  struct MolTag {
    int entity;
    int count;
    int molIdx;
    bool operator<(const MolTag& o) const {
      if (entity != o.entity) return entity < o.entity;
      if (count != o.count) return count < o.count;
      return molIdx < o.molIdx;
    }
  };
  std::vector<MolTag> activeTags;
  activeTags.reserve(nMols);
  for (size_t m = 0; m < nMols; ++m) {
    if (molAnyClass[m]) activeTags.push_back({v.molEntity[molFirstAtom[m]], molCount[m], (int)m});
  }
  if (activeTags.size() < 2) return sg;

  std::vector<uint8_t> candMol(nMols, 0);
  bool anyCandMol = false;
  bool anyNonContig = false;
  std::sort(activeTags.begin(), activeTags.end());
  for (size_t i = 0; i < activeTags.size(); ) {
    size_t j = i + 1;
    while (j < activeTags.size() && activeTags[j].entity == activeTags[i].entity &&
           activeTags[j].count == activeTags[i].count) {
      ++j;
    }
    if (j - i >= 2) {
      for (size_t t = i; t < j; ++t) {
        const size_t m = (size_t)activeTags[t].molIdx;
        candMol[m] = 1;
        anyCandMol = true;
        if (!molContig[m]) anyNonContig = true;
      }
    }
    i = j;
  }
  if (!anyCandMol) return sg;

  // Pass 2: materialize atom index vectors only for non-contiguous candidates (contiguous molecules use [first, first+count)).
  std::vector<std::vector<int>> molAtoms;
  std::vector<size_t> molFlagOff(nMols, 0);
  size_t totalCandAtoms = 0;
  for (size_t m = 0; m < nMols; ++m) {
    if (candMol[m]) {
      molFlagOff[m] = totalCandAtoms;
      totalCandAtoms += (size_t)molCount[m];
    }
  }
  if (anyNonContig) {
    molAtoms.resize(nMols);
    for (size_t m = 0; m < nMols; ++m) {
      if (candMol[m]) molAtoms[m].reserve((size_t)molCount[m]);
    }
    for (int i = 0; i < n; ++i) {
      const size_t m = (size_t)atomMol[i];
      if (candMol[m]) molAtoms[m].push_back(i);
    }
  }

  // Only compute residueIndex(v) when at least one candidate molecule is non-contiguous.
  std::vector<int> res;
  if (anyNonContig) res = residueIndex(v);

  // Precompute 2-bit chain/residue boundary flags and fast 64-bit structural hash in one pass per molecule.
  std::vector<uint8_t> molFlags(totalCandAtoms);
  auto hashAndFlagMolecule = [&](size_t m) -> uint64_t {
    const size_t len = (size_t)molCount[m];
    uint8_t* flags = molFlags.data() + molFlagOff[m];
    uint64_t h = (((uint64_t)(uint32_t)v.molEntity[molFirstAtom[m]] << 32) ^ (uint64_t)len) * 0x9e3779b97f4a7c15ULL;
    if (!anyNonContig) {
      const int base = molFirstAtom[m];
      for (size_t k = 0; k < len; ++k) {
        const int g = base + (int)k;
        uint8_t f = 0;
        if (k == 0) {
          f = 3;
        } else {
          if (!fastStrEq(v.chainIid[g], v.chainIid[g - 1])) f |= 1;
          if (v.resId[g] != v.resId[g - 1] || !fastStrEq(v.chainId[g], v.chainId[g - 1]) ||
              !fastStrEq(v.insCode[g], v.insCode[g - 1])) {
            f |= 2;
          }
        }
        flags[k] = f;
        h = (h ^ (((uint64_t)f << 32) | (uint32_t)classes[g])) * 0x9e3779b97f4a7c15ULL;
        h = hashFastStr(h, v.resName[g]);
        h = hashFastStr(h, v.atomName[g]);
        h = hashFastStr(h, v.element[g]);
      }
    } else {
      const auto& idx = molAtoms[m];
      for (size_t k = 0; k < len; ++k) {
        const int g = idx[k];
        uint8_t f = 0;
        if (k == 0) {
          f = 3;
        } else {
          const int prev = idx[k - 1];
          if (!fastStrEq(v.chainIid[g], v.chainIid[prev])) f |= 1;
          if (res[g] != res[prev]) f |= 2;
        }
        flags[k] = f;
        h = (h ^ (((uint64_t)f << 32) | (uint32_t)classes[g])) * 0x9e3779b97f4a7c15ULL;
        h = hashFastStr(h, v.resName[g]);
        h = hashFastStr(h, v.atomName[g]);
        h = hashFastStr(h, v.element[g]);
      }
    }
    return mix64(h);
  };

  auto equalMolecules = [&](size_t mA, size_t mB) -> bool {
    const size_t len = (size_t)molCount[mA];
    if (len != (size_t)molCount[mB]) return false;
    if (v.molEntity[molFirstAtom[mA]] != v.molEntity[molFirstAtom[mB]]) return false;
    if (len > 0 && std::memcmp(molFlags.data() + molFlagOff[mA],
                               molFlags.data() + molFlagOff[mB], len) != 0) {
      return false;
    }
    if (molContig[mA] && molContig[mB]) {
      const int a0 = molFirstAtom[mA], b0 = molFirstAtom[mB];
      if (len > 0 && std::memcmp(classes.data() + a0, classes.data() + b0, len * sizeof(int)) != 0) {
        return false;
      }
      for (size_t k = 0; k < len; ++k) {
        const int ga = a0 + (int)k, gb = b0 + (int)k;
        if (!fastStrEq(v.atomName[ga], v.atomName[gb]) || !fastStrEq(v.resName[ga], v.resName[gb]) ||
            !fastStrEq(v.element[ga], v.element[gb])) {
          return false;
        }
      }
    } else {
      const auto& a = molAtoms[mA];
      const auto& b = molAtoms[mB];
      for (size_t k = 0; k < len; ++k) {
        const int ga = a[k], gb = b[k];
        if (classes[ga] != classes[gb] || !fastStrEq(v.atomName[ga], v.atomName[gb]) ||
            !fastStrEq(v.resName[ga], v.resName[gb]) || !fastStrEq(v.element[ga], v.element[gb])) {
          return false;
        }
      }
    }
    return true;
  };

  // Hash-indexed structural grouping preserving exact first-appearance group order.
  std::vector<std::vector<size_t>> groupMols;
  std::vector<uint64_t> groupHash;
  std::vector<int> groupNext;
  size_t cap = 16;
  while (cap < activeTags.size() * 2) cap *= 2;
  std::vector<int> head(cap, -1);
  const size_t mask = cap - 1;

  for (size_t m = 0; m < nMols; ++m) {
    if (!candMol[m]) continue;
    const uint64_t h = hashAndFlagMolecule(m);
    const size_t bucket = (size_t)h & mask;
    int found = -1;
    for (int g = head[bucket]; g >= 0; g = groupNext[(size_t)g]) {
      if (groupHash[(size_t)g] == h && equalMolecules(groupMols[(size_t)g][0], m)) {
        found = g;
        break;
      }
    }
    if (found >= 0) {
      groupMols[(size_t)found].push_back(m);
    } else {
      const int gIdx = (int)groupMols.size();
      groupMols.push_back({m});
      groupHash.push_back(h);
      groupNext.push_back(head[bucket]);
      head[bucket] = gIdx;
    }
  }

  for (const auto& gm : groupMols) {
    for (size_t f = 2; f <= gm.size(); ++f) {
      if (limit <= 0 || sg.totalCount > (int64_t)limit / (int64_t)f) {
        throw std::runtime_error("Subunit symmetry above " + std::to_string(limit) +
                                 " permutations is not supported, as upstream's is not");
      }
      sg.totalCount *= (int64_t)f;
    }
    if (gm.size() >= 2) {
      std::vector<std::vector<int>> grp;
      grp.reserve(gm.size());
      for (const size_t m : gm) {
        if (!anyNonContig) {
          std::vector<int> idx((size_t)molCount[m]);
          std::iota(idx.begin(), idx.end(), molFirstAtom[m]);
          grp.push_back(std::move(idx));
        } else {
          grp.push_back(std::move(molAtoms[m]));
        }
      }
      sg.groups.push_back(std::move(grp));
    }
  }
  return sg;
}

}  // namespace detail

/** `_subunit_candidates`. */
inline std::vector<std::vector<int>> subunitCandidates(const View& v, const std::vector<int>& classes, int limit) {
  if (v.n < 0) throw std::invalid_argument("rfd4p::symmetry::subunitCandidates: negative View atom count");
  const int n = v.n;
  std::vector<int> identity(n);
  for (int i = 0; i < n; ++i) identity[i] = i;
  const detail::SubunitGroups sg = detail::extractSubunitGroups(v, classes, limit);
  if (sg.totalCount == 1) return {identity};

  const size_t nGroups = sg.groups.size();
  std::vector<std::vector<int>> groupPermsFlat(nGroups);
  std::vector<size_t> pCount(nGroups, 0);
  std::vector<size_t> strides(nGroups, 1);
  for (size_t g = 0; g < nGroups; ++g) {
    const size_t m = sg.groups[g].size();
    std::vector<int> p(m);
    std::iota(p.begin(), p.end(), 0);
    size_t fact = 1;
    for (size_t f = 2; f <= m; ++f) fact *= f;
    groupPermsFlat[g].reserve(fact * m);
    do {
      groupPermsFlat[g].insert(groupPermsFlat[g].end(), p.begin(), p.end());
      ++pCount[g];
    } while (std::next_permutation(p.begin(), p.end()));
    if (g > 0) strides[g] = strides[g - 1] * pCount[g - 1];
  }

  std::vector<std::vector<int>> out;
  out.reserve((size_t)sg.totalCount);
  for (int64_t ci = 0; ci < sg.totalCount; ++ci) {
    std::vector<int> cand = identity;
    for (size_t g = 0; g < nGroups; ++g) {
      const auto& grp = sg.groups[g];
      const size_t m = grp.size();
      const size_t pi = ((size_t)ci / strides[g]) % pCount[g];
      const int* p = groupPermsFlat[g].data() + pi * m;
      for (size_t a = 0; a < m; ++a) {
        const size_t b = (size_t)p[a];
        if (b == a) continue;
        const auto& sa = grp[a];
        const auto& sb = grp[b];
        for (size_t k = 0; k < sa.size(); ++k) cand[sa[k]] = sb[k];
      }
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
  if (v.n < 0) throw std::invalid_argument("rfd4p::symmetry::permuteGtSubunits: negative View atom count");
  const int n = v.n;
  if (pred.size() / 3 < (size_t)n || gt.size() / 3 < (size_t)n ||
      frame.size() < (size_t)n || score.size() < (size_t)n) {
    throw std::invalid_argument("rfd4p::symmetry::permuteGtSubunits: coordinate or mask buffer smaller than v.n");
  }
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

  // Generate per-group lexicographic permutations flat (identical to permutationsOf(0..m-1)).
  std::vector<std::vector<int>> groupPermsFlat(nGroups);
  std::vector<size_t> groupPermCount(nGroups, 0);
  for (size_t g = 0; g < nGroups; ++g) {
    const size_t m = sg.groups[g].size();
    std::vector<int> p(m);
    std::iota(p.begin(), p.end(), 0);
    size_t fact = 1;
    for (size_t f = 2; f <= m; ++f) fact *= f;
    groupPermsFlat[g].reserve(fact * m);
    do {
      groupPermsFlat[g].insert(groupPermsFlat[g].end(), p.begin(), p.end());
      ++groupPermCount[g];
    } while (std::next_permutation(p.begin(), p.end()));
  }

  // Enumerate all valid compact candidate indices in the exact order of `subunitCandidates`:
  // group 0 varies fastest (innermost), group nGroups-1 varies slowest (outermost).
  std::vector<int> validCandPerms;
  size_t nValid = 0;
  {
    std::vector<size_t> strides(nGroups, 1);
    for (size_t g = 1; g < nGroups; ++g) strides[g] = strides[g - 1] * groupPermCount[g - 1];
    validCandPerms.reserve((size_t)sg.totalCount * nGroups);
    std::vector<int> cur(nGroups);
    for (int64_t ci = 0; ci < sg.totalCount; ++ci) {
      bool ok = true;
      for (size_t g = 0; g < nGroups; ++g) {
        const size_t pi = ((size_t)ci / strides[g]) % groupPermCount[g];
        cur[g] = (int)pi;
        const size_t m = sg.groups[g].size();
        const int* p = groupPermsFlat[g].data() + pi * m;
        for (size_t a = 0; a < m; ++a) {
          if (!compat[g][a * m + (size_t)p[a]]) { ok = false; break; }
        }
        if (!ok) break;
      }
      if (ok) {
        validCandPerms.insert(validCandPerms.end(), cur.begin(), cur.end());
        ++nValid;
      }
    }
  }
  if (nValid <= 1) return gt;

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

    const int* candPermRow = validCandPerms.data() + ci * nGroups;
    for (size_t g = 0; g < nGroups; ++g) {
      const size_t m = sg.groups[g].size();
      const int* p = groupPermsFlat[g].data() + (size_t)candPermRow[g] * m;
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
      const int* candPermRow = validCandPerms.data() + ci * nGroups;
      for (size_t g = 0; g < nGroups; ++g) {
        const auto& grp = sg.groups[g];
        const size_t m = grp.size();
        const int* p = groupPermsFlat[g].data() + (size_t)candPermRow[g] * m;
        for (size_t a = 0; a < m; ++a) {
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
    const int* winnerPermRow = validCandPerms.data() + winner * nGroups;
    for (size_t g = 0; g < nGroups; ++g) {
      const auto& grp = sg.groups[g];
      const size_t m = grp.size();
      const int* p = groupPermsFlat[g].data() + (size_t)winnerPermRow[g] * m;
      for (size_t a = 0; a < m; ++a) {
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
