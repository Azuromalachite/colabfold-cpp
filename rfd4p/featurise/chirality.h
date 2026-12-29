// A structure's stereochemistry: which atoms are chiral centres and which double bonds are
// stereogenic. Ported from `shared/rfd4p/pipeline/chirality.js`'s `ensureStereochemistryAnnotations`.
//
// Both halves of the chirality work live here: per-atom annotation (`annotate`) and
// `features` (`computeChiralityFeatures`), which turns them into the four tensors the model reads
// using the Kabsch fit and stereoisomer templates from `tables.inc`.
//
// 🔴 A STANDARD RESIDUE DOES NOT GET DETECTED, IT GETS LOOKED UP. An alanine's CA is a chiral
// centre by definition and `STD_POLYMER_CHIRAL_CENTERS` says so; running the detector over it
// would ask whether its four neighbours are topologically distinct, which for a backbone they
// are not always, and would drop centres the model expects. The detector is for everything else.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include "../../featurise/jsmath.h"
#include "cif.h"

namespace rfd4p {
namespace chirality {

using std::string;
using std::vector;

struct Edge {
  int to = 0, type = 0;
};

/**
 * `computeWlClasses`: a six-round Weisfeiler-Lehman colouring over one residue's graph, with one
 * atom optionally removed.
 *
 * 🔴 REMOVING THE CENTRE IS THE POINT. A tetrahedral atom is a stereocentre only if its
 * neighbours are topologically DISTINCT, and they are only distinct in the graph that does not
 * contain the centre joining them - with it, every neighbour is one bond from the same atom.
 */
inline std::map<int, string> wlClasses(const cif::AtomSite& a, const vector<int>& subset,
                                       const vector<vector<Edge>>& adj, int exclude) {
  std::map<int, string> labels;
  for (int u : subset) {
    if (u == exclude) continue;
    int degree = 0;
    if (u >= 0 && (size_t)u < adj.size()) {
      for (const Edge& e : adj[u]) if (e.to != exclude) ++degree;
    }
    labels[u] = std::to_string(a.atomicNumber[u]) + ":" + std::to_string(a.charge[u]) + ":" +
                std::to_string((int)a.isAromatic[u]) + ":" + std::to_string(degree);
  }
  for (int iter = 0; iter < 6; ++iter) {
    std::map<int, string> next;
    for (int u : subset) {
      if (u == exclude) continue;
      vector<string> around;
      if (u >= 0 && (size_t)u < adj.size()) {
        for (const Edge& e : adj[u]) {
          if (e.to == exclude || !labels.count(e.to)) continue;
          around.push_back(std::to_string(e.type) + ":" + labels[e.to]);
        }
      }
      std::sort(around.begin(), around.end());
      string joined;
      for (size_t k = 0; k < around.size(); ++k) joined += (k ? "," : "") + around[k];
      next[u] = labels[u] + "(" + joined + ")";
    }
    labels = std::move(next);
  }
  return labels;
}

inline std::map<int, string> wlClasses(const cif::AtomSite& a, const vector<int>& subset,
                                       const std::map<int, vector<Edge>>& adj, int exclude) {
  std::map<int, string> labels;
  for (int u : subset) {
    if (u == exclude) continue;
    int degree = 0;
    auto it = adj.find(u);
    if (it != adj.end()) {
      for (const Edge& e : it->second) if (e.to != exclude) ++degree;
    }
    labels[u] = std::to_string(a.atomicNumber[u]) + ":" + std::to_string(a.charge[u]) + ":" +
                std::to_string((int)a.isAromatic[u]) + ":" + std::to_string(degree);
  }
  for (int iter = 0; iter < 6; ++iter) {
    std::map<int, string> next;
    for (int u : subset) {
      if (u == exclude) continue;
      vector<string> around;
      auto it = adj.find(u);
      if (it != adj.end()) {
        for (const Edge& e : it->second) {
          if (e.to == exclude || !labels.count(e.to)) continue;
          around.push_back(std::to_string(e.type) + ":" + labels[e.to]);
        }
      }
      std::sort(around.begin(), around.end());
      string joined;
      for (size_t k = 0; k < around.size(); ++k) joined += (k ? "," : "") + around[k];
      next[u] = labels[u] + "(" + joined + ")";
    }
    labels = std::move(next);
  }
  return labels;
}

// Compact residue-local CSR graph and flat integer 6-round Weisfeiler-Lehman partitioner.
// Produces equivalence classes identical to 6-round `wlClasses(a, [s, e), adj, exclude)` without
// exponential string concatenation or per-round `std::map` allocations.
struct WlResidueGraph {
  int start = 0;
  int size = 0;
  vector<int> fullDeg;
  vector<int> edgeOff;
  vector<int> edgeTo;
  vector<int> edgeType;

  void build(int s, int e, const vector<vector<Edge>>& adj) {
    start = s;
    size = e - s;
    fullDeg.resize((size_t)size);
    edgeOff.resize((size_t)size + 1);
    edgeTo.clear();
    edgeType.clear();
    int totalLocal = 0;
    for (int li = 0; li < size; ++li) {
      const int u = s + li;
      const auto& nbs = adj[u];
      fullDeg[li] = (int)nbs.size();
      edgeOff[li] = totalLocal;
      for (const Edge& edge : nbs) {
        if (edge.to >= s && edge.to < e) {
          edgeTo.push_back(edge.to - s);
          edgeType.push_back(edge.type);
          ++totalLocal;
        }
      }
    }
    edgeOff[(size_t)size] = totalLocal;
  }
};

struct WlScratch {
  struct InitKey {
    int z, q, arom, deg, li;
  };
  struct SigSpan {
    int prevCls;
    uint32_t off;
    uint32_t len;
    int li;
  };
  vector<int> cls;
  vector<int> nextCls;
  vector<InitKey> initKeys;
  vector<uint64_t> nbBuf;
  vector<SigSpan> spans;
};

inline const vector<int>& wlIntClasses(const cif::AtomSite& a, const WlResidueGraph& g,
                                       int exclude, WlScratch& ws) {
  const int m = g.size;
  const int excl = (exclude >= g.start && exclude < g.start + m) ? (exclude - g.start) : -1;
  ws.cls.assign((size_t)m, -1);
  ws.nextCls.assign((size_t)m, -1);
  ws.initKeys.clear();
  ws.initKeys.reserve((size_t)m);

  for (int li = 0; li < m; ++li) {
    if (li == excl) continue;
    int deg = g.fullDeg[li];
    if (excl >= 0) {
      for (int p = g.edgeOff[li], pe = g.edgeOff[li + 1]; p < pe; ++p) {
        if (g.edgeTo[p] == excl) --deg;
      }
    }
    const int u = g.start + li;
    ws.initKeys.push_back({a.atomicNumber[u], a.charge[u], (int)a.isAromatic[u], deg, li});
  }

  const int active = (int)ws.initKeys.size();
  if (active == 0) return ws.cls;

  std::sort(ws.initKeys.begin(), ws.initKeys.end(),
            [](const WlScratch::InitKey& x, const WlScratch::InitKey& y) {
              if (x.z != y.z) return x.z < y.z;
              if (x.q != y.q) return x.q < y.q;
              if (x.arom != y.arom) return x.arom < y.arom;
              return x.deg < y.deg;
            });
  int numClasses = 0;
  for (int i = 0; i < active; ++i) {
    if (i > 0) {
      const auto& p = ws.initKeys[i - 1];
      const auto& c = ws.initKeys[i];
      if (c.z != p.z || c.q != p.q || c.arom != p.arom || c.deg != p.deg) ++numClasses;
    }
    ws.cls[ws.initKeys[i].li] = numClasses;
  }
  ++numClasses;
  if (numClasses == active) return ws.cls;

  for (int iter = 0; iter < 6; ++iter) {
    ws.nbBuf.clear();
    ws.spans.clear();
    ws.spans.reserve((size_t)active);
    for (int li = 0; li < m; ++li) {
      if (li == excl) continue;
      const uint32_t off = (uint32_t)ws.nbBuf.size();
      for (int p = g.edgeOff[li], pe = g.edgeOff[li + 1]; p < pe; ++p) {
        const int nb = g.edgeTo[p];
        if (nb == excl) continue;
        ws.nbBuf.push_back(((uint64_t)(uint32_t)g.edgeType[p] << 32) | (uint32_t)ws.cls[nb]);
      }
      const uint32_t len = (uint32_t)ws.nbBuf.size() - off;
      if (len > 1) {
        uint64_t* base = ws.nbBuf.data() + off;
        if (len <= 8) {
          for (uint32_t i = 1; i < len; ++i) {
            const uint64_t key = base[i];
            uint32_t j = i;
            while (j > 0 && base[j - 1] > key) {
              base[j] = base[j - 1];
              --j;
            }
            base[j] = key;
          }
        } else {
          std::sort(base, base + len);
        }
      }
      ws.spans.push_back({ws.cls[li], off, len, li});
    }

    const uint64_t* buf = ws.nbBuf.data();
    std::sort(ws.spans.begin(), ws.spans.end(),
              [buf](const WlScratch::SigSpan& x, const WlScratch::SigSpan& y) {
                if (x.prevCls != y.prevCls) return x.prevCls < y.prevCls;
                if (x.len != y.len) return x.len < y.len;
                for (uint32_t k = 0; k < x.len; ++k) {
                  const uint64_t vx = buf[x.off + k], vy = buf[y.off + k];
                  if (vx != vy) return vx < vy;
                }
                return false;
              });

    int nextClasses = 0;
    for (int i = 0; i < active; ++i) {
      if (i > 0) {
        const auto& p = ws.spans[i - 1];
        const auto& c = ws.spans[i];
        bool diff = (c.prevCls != p.prevCls || c.len != p.len);
        if (!diff) {
          for (uint32_t k = 0; k < c.len; ++k) {
            if (buf[c.off + k] != buf[p.off + k]) { diff = true; break; }
          }
        }
        if (diff) ++nextClasses;
      }
      ws.nextCls[ws.spans[i].li] = nextClasses;
    }
    ++nextClasses;
    ws.cls.swap(ws.nextCls);
    if (nextClasses == numClasses || nextClasses == active) break;
    numClasses = nextClasses;
  }
  return ws.cls;
}

/**
 * `resolveStereoCoords`: the conditioned coordinates where every atom of the set has them, then
 * the internal ones where they share a coordinate group, then the structure's own.
 *
 * 🔴 ALL-OR-NOTHING OVER THE SET, not per atom. A handedness read half from a conditioned frame
 * and half from the raw one is a handedness measured in no frame at all.
 */
struct Coords {
  const vector<double>* xyz = nullptr;   // [n, 3], or the structure's three separate columns
  const cif::AtomSite* atoms = nullptr;
  double at(int i, int k) const {
    if (xyz) return (*xyz)[(size_t)i * 3 + k];
    return k == 0 ? atoms->x[i] : (k == 1 ? atoms->y[i] : atoms->z[i]);
  }
};

inline Coords resolveStereoCoords(const vector<int>& indices, const cif::Annotations& ann,
                                  const cif::AtomSite& a) {
  auto finite3 = [](const vector<double>& v, int i) {
    if (i < 0) return false;
    const size_t base = (size_t)i * 3;
    return base + 2 < v.size() && std::isfinite(v[base]) && std::isfinite(v[base + 1]) &&
           std::isfinite(v[base + 2]);
  };
  auto crd = ann.floats.find("condition_coordinate_1_atom");
  if (crd != ann.floats.end() && !indices.empty() && crd->second.size() >= a.n * 3) {
    bool all = true;
    for (int i : indices) all = all && finite3(crd->second, i);
    if (all) return {&crd->second, &a};
  }
  auto intcrd = ann.floats.find("condition_InternalCoordinate_1_atom");
  auto groups = ann.ints.find("condition_CoordinateGroup_1_atom");
  if (intcrd != ann.floats.end() && groups != ann.ints.end() && !indices.empty() &&
      intcrd->second.size() >= a.n * 3 && groups->second.size() >= a.n &&
      indices[0] >= 0 && (size_t)indices[0] < groups->second.size()) {
    const int g0 = groups->second[(size_t)indices[0]];
    bool all = true;
    for (int i : indices) {
      all = all && i >= 0 && (size_t)i < groups->second.size() &&
            finite3(intcrd->second, i) && groups->second[(size_t)i] == g0;
    }
    if (all) return {&intcrd->second, &a};
  }
  return {nullptr, &a};
}

struct Stereo {
  vector<int> chiralType;
  vector<uint8_t> stereogenicBondAtoms;
};

/** `ensureStereochemistryAnnotations`. `atomize` may be empty, meaning "not a polymer". */
inline Stereo annotate(const cif::AtomSite& a, const vector<cif::Bond>& bonds,
                       const cif::Annotations& ann, const vector<uint8_t>& atomize) {
  if (a.n > (size_t)INT32_MAX) throw std::out_of_range("chirality::annotate: atom count exceeds int32");
  const int n = (int)a.n;
  if (!atomize.empty() && atomize.size() != (size_t)n)
    throw std::invalid_argument("chirality::annotate: atomize length does not match atom count");
  Stereo out;
  out.chiralType.assign(n, 0);
  out.stereogenicBondAtoms.assign(n, 0);

  // Pre-index STD_POLYMER_CHIRAL_CENTERS by residue name once: O(1) lookup, zero string concatenation.
  static const std::unordered_map<string, vector<std::pair<string, int>>> kStdChiralByRes = [] {
    std::unordered_map<string, vector<std::pair<string, int>>> m;
    for (const auto& [key, type] : tables::STD_POLYMER_CHIRAL_CENTERS) {
      const size_t colon = key.find(':');
      if (colon == string::npos) continue;
      m[key.substr(0, colon)].emplace_back(key.substr(colon + 1), type);
    }
    return m;
  }();

  vector<vector<Edge>> adj(n);
  for (const cif::Bond& b : bonds) {
    if (b.u < 0 || b.u >= n || b.v < 0 || b.v >= n)
      throw std::out_of_range("chirality::annotate: bond atom index out of range");
    if (b.u == b.v || b.type == tables::BT_COORDINATION) continue;
    adj[b.u].push_back({b.v, b.type});
    adj[b.v].push_back({b.u, b.type});
  }

  const vector<int> starts = cif::residueSegments(a);
  WlResidueGraph resGraph;
  WlScratch wlScratch;
  vector<int> bfsStamp(n, 0);
  int bfsEpoch = 0;
  vector<int> frontier, nextFrontier;
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    const int s = starts[r], e = starts[r + 1];
    const string& resName = a.resName[s];
    // A masked residue and an expandable segment's sentinel have no chemistry to read.
    bool range = resName.find('-') != string::npos;
    for (char ch : resName) range = range && (isdigit((unsigned char)ch) || ch == '-');
    if (resName == "<M>" || range) continue;

    const bool atomized = atomize.empty() ? !a.isPolymer[s] : atomize[s] != 0;
    if (!atomized) {
      const auto rit = kStdChiralByRes.find(resName);
      if (rit != kStdChiralByRes.end()) {
        const auto& entries = rit->second;
        for (int i = s; i < e; ++i) {
          const string& an = a.atomName[i];
          for (const auto& [want, type] : entries) {
            if (an == want) { out.chiralType[i] = type; break; }
          }
        }
        // The reference `continue`s whenever the residue IS in the table, found centres or not.
        continue;
      }
    }

    bool graphBuilt = false;
    auto ensureGraph = [&]() {
      if (!graphBuilt) {
        resGraph.build(s, e, adj);
        graphBuilt = true;
      }
    };

    for (int c = s; c < e; ++c) {
      if (a.isAromatic[c]) continue;
      const vector<Edge>& nbs = adj[c];
      if (nbs.size() != 3 && nbs.size() != 4) continue;
      bool allSingle = true;
      for (const Edge& edge : nbs) allSingle = allSingle && edge.type == tables::BT_SINGLE;
      const int z = a.atomicNumber[c], q = a.charge[c];
      // (a sulfoxide and a phosphine oxide are centres with a double bond)
      if (!allSingle && z != 16 && !(z == 15 && nbs.size() == 4)) continue;
      if (nbs.size() == 3) {
        // Three heavy neighbours is sp3 only for a neutral carbon (one implicit hydrogen) or a
        // trivalent sulfur or phosphorus (a lone pair).
        if (!((z == 6 && q == 0) || z == 16 || z == 15)) continue;
      } else {
        if (z != 6 && z != 7 && z != 14 && z != 15 && z != 16) continue;
      }
      // A phosphate or sulfate centre is not a stereocentre however it looks.
      if (z == 15 || z == 16) {
        int oxygens = 0;
        for (const Edge& edge : nbs) oxygens += a.atomicNumber[edge.to] == 8 ? 1 : 0;
        if (oxygens >= 2) continue;
      }
      if (a.isAromatic[c]) {
        bool metal = false;
        for (const Edge& edge : nbs) {
          string el = a.element[edge.to];
          for (char& ch : el) ch = (char)toupper((unsigned char)ch);
          metal = metal || tables::METAL_ELEMENTS.count(el) > 0;
        }
        if (metal) continue;
      }
      ensureGraph();
      const vector<int>& wl = wlIntClasses(a, resGraph, c, wlScratch);
      int nbCls[4];
      const size_t deg = nbs.size();
      for (size_t k = 0; k < deg; ++k) {
        const int to = nbs[k].to;
        nbCls[k] = (to >= s && to < e && to != c) ? wl[to - s] : -1;
      }
      bool allDistinct = true;
      for (size_t i = 0; i < deg && allDistinct; ++i) {
        for (size_t j = i + 1; j < deg; ++j) {
          if (nbCls[i] == nbCls[j]) { allDistinct = false; break; }
        }
      }
      if (!allDistinct) continue;

      vector<int> all{c};
      for (const Edge& edge : nbs) all.push_back(edge.to);
      const Coords src = resolveStereoCoords(all, ann, a);
      if (!std::isfinite(src.at(c, 0)) || !std::isfinite(src.at(c, 1)) || !std::isfinite(src.at(c, 2))) continue;
      double v[3][3];
      bool finite = true;
      for (int k = 0; k < 3; ++k) {
        for (int ax = 0; ax < 3; ++ax) {
          v[k][ax] = src.at(nbs[k].to, ax) - src.at(c, ax);
          finite = finite && std::isfinite(v[k][ax]);
        }
      }
      if (!finite) continue;
      const double cr[3] = {v[1][1] * v[2][2] - v[1][2] * v[2][1],
                            v[1][2] * v[2][0] - v[1][0] * v[2][2],
                            v[1][0] * v[2][1] - v[1][1] * v[2][0]};
      const double signedTp = v[0][0] * cr[0] + v[0][1] * cr[1] + v[0][2] * cr[2];
      const double norms = lf::jsmath::hypot(v[0][0], v[0][1], v[0][2]) *
                           lf::jsmath::hypot(v[1][0], v[1][1], v[1][2]) *
                           lf::jsmath::hypot(v[2][0], v[2][1], v[2][2]);
      // 🔴 A FLAT CENTRE IS NOT A CENTRE. Four neighbours in a plane have no handedness, and the
      // normalised triple product is what says so - without this an aromatic-adjacent carbon
      // picks up a sign from rounding.
      if (!(std::fabs(signedTp) / std::max(norms, 1e-8) >= 0.05)) continue;
      out.chiralType[c] = signedTp >= 0 ? 1 : 2;   // CW, CCW
    }

    // A double bond is stereogenic when each end has one or two neighbours and, where it has
    // two, they are topologically different - otherwise there is nothing for the sides to be.
    bool hasDoubleCand = false;
    for (int u = s; u < e; ++u) {
      if (a.isAromatic[u]) continue;
      for (const Edge& edge : adj[u]) {
        const int v = edge.to;
        if (v > u && v >= s && v < e && edge.type == tables::BT_DOUBLE && !a.isAromatic[v]) {
          hasDoubleCand = true;
          break;
        }
      }
      if (hasDoubleCand) break;
    }
    if (!hasDoubleCand) continue;
    ensureGraph();
    const vector<int>& wlFull = wlIntClasses(a, resGraph, -1, wlScratch);
    for (int u = s; u < e; ++u) {
      for (const Edge& edge : adj[u]) {
        const int v = edge.to;
        if (v <= u || v < s || v >= e || edge.type != tables::BT_DOUBLE) continue;
        if (a.isAromatic[u] || a.isAromatic[v]) continue;
        int left[2], right[2];
        int leftN = 0, rightN = 0;
        for (const Edge& e2 : adj[u]) {
          if (e2.to != v) {
            if (leftN < 2) left[leftN] = e2.to;
            ++leftN;
          }
        }
        for (const Edge& e2 : adj[v]) {
          if (e2.to != u) {
            if (rightN < 2) right[rightN] = e2.to;
            ++rightN;
          }
        }
        if (leftN == 0 || leftN > 2 || rightN == 0 || rightN > 2) continue;
        // RDKit assigns no E/Z in a ring of fewer than eight atoms: `v` within five bonds of `left`.
        if (++bfsEpoch == 0) {
          std::fill(bfsStamp.begin(), bfsStamp.end(), 0);
          bfsEpoch = 1;
        }
        frontier.clear();
        for (int k = 0; k < leftN; ++k) {
          const int x = left[k];
          if (bfsStamp[x] != bfsEpoch) {
            bfsStamp[x] = bfsEpoch;
            frontier.push_back(x);
          }
        }
        bool inSmallRing = false;
        for (int step = 0; step < 5 && !frontier.empty() && !inSmallRing; ++step) {
          nextFrontier.clear();
          for (int x : frontier) {
            for (const Edge& e2 : adj[x]) {
              const int y = e2.to;
              if (y == u) continue;
              if (y == v) { inSmallRing = true; break; }
              if (bfsStamp[y] != bfsEpoch) {
                bfsStamp[y] = bfsEpoch;
                nextFrontier.push_back(y);
              }
            }
            if (inSmallRing) break;
          }
          frontier.swap(nextFrontier);
        }
        if (inSmallRing) continue;
        auto clsOf = [&](int i) { return (i >= s && i < e) ? wlFull[i - s] : -1; };
        if (leftN == 2 && clsOf(left[0]) == clsOf(left[1])) continue;
        if (rightN == 2 && clsOf(right[0]) == clsOf(right[1])) continue;
        out.stereogenicBondAtoms[u] = 1;
        out.stereogenicBondAtoms[v] = 1;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- the Kabsch fit
//
// `alignVectors`: the proper rotation carrying `b` onto `a`, through the eigendecomposition of
// B^T B rather than a general SVD. Ported literally, including the sort below.
using Mat3 = std::array<std::array<double, 3>, 3>;
using Vec3 = std::array<double, 3>;

inline Mat3 matMul3(const Mat3& A, const Mat3& B) {
  Mat3 C{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    }
  }
  return C;
}
inline Mat3 transpose3(const Mat3& A) {
  Mat3 T{};
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) T[i][j] = A[j][i];
  return T;
}
inline double det3(const Mat3& m) {
  return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
         m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
         m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}
inline Vec3 cross3(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline Vec3 normalize3(const Vec3& v) {
  const double n = lf::jsmath::hypot(v[0], v[1], v[2]);
  return n > 1e-12 ? Vec3{v[0] / n, v[1] / n, v[2] / n} : Vec3{0, 0, 0};
}

inline void jacobiEigen3(const Mat3& A, Vec3& eigVals, Mat3& eigVecs) {
  Mat3 S = A;
  Mat3 V{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
  for (int iter = 0; iter < 50; ++iter) {
    int p = 0, q = 1;
    double maxVal = std::fabs(S[0][1]);
    if (std::fabs(S[0][2]) > maxVal) { maxVal = std::fabs(S[0][2]); p = 0; q = 2; }
    if (std::fabs(S[1][2]) > maxVal) { maxVal = std::fabs(S[1][2]); p = 1; q = 2; }
    if (maxVal < 1e-15) break;
    const double app = S[p][p], aqq = S[q][q], apq = S[p][q];
    const double tau = (aqq - app) / (2 * apq);
    const double t = tau >= 0 ? 1 / (tau + std::sqrt(1 + tau * tau))
                              : -1 / (-tau + std::sqrt(1 + tau * tau));
    const double c = 1 / std::sqrt(1 + t * t), sn = t * c;
    S[p][p] = app - t * apq;
    S[q][q] = aqq + t * apq;
    S[p][q] = S[q][p] = 0;
    for (int r = 0; r < 3; ++r) {
      if (r != p && r != q) {
        const double srp = S[r][p], srq = S[r][q];
        S[r][p] = S[p][r] = c * srp - sn * srq;
        S[r][q] = S[q][r] = sn * srp + c * srq;
      }
      const double vrp = V[r][p], vrq = V[r][q];
      V[r][p] = c * vrp - sn * vrq;
      V[r][q] = sn * vrp + c * vrq;
    }
  }
  // 🔴 THE COMPARATOR IS `S[j][j] - S[i][j]`, AND THAT SECOND INDEX IS THE REFERENCE'S. It reads
  // an OFF-diagonal where it plainly means `S[i][i]`, so the order is not a sort by eigenvalue at
  // all - after convergence the off-diagonals are ~0 and the comparator is just `S[j][j]`. Ported
  // as written, with V8's own binary insertion sort, because the eigenvector ORDER decides the
  // rotation and "fixing" it here would disagree with every number the page produces.
  int order[3] = {0, 1, 2};
  auto cmp = [&](int i, int j) { return S[j][j] - S[i][j]; };
  for (int i = 1; i < 3; ++i) {
    const int pivot = order[i];
    int left = 0, right = i;
    while (left < right) {
      const int mid = (left + right) >> 1;
      if (cmp(pivot, order[mid]) < 0) right = mid; else left = mid + 1;
    }
    for (int k = i; k > left; --k) order[k] = order[k - 1];
    order[left] = pivot;
  }
  for (int i = 0; i < 3; ++i) eigVals[i] = std::max(0.0, S[order[i]][order[i]]);
  for (int r = 0; r < 3; ++r) for (int i = 0; i < 3; ++i) eigVecs[r][i] = V[r][order[i]];
  if (det3(eigVecs) < 0) for (int r = 0; r < 3; ++r) eigVecs[r][2] = -eigVecs[r][2];
}

struct Alignment {
  Mat3 rotation{};
  double rssd = 0;
};

inline Alignment alignVectors(const vector<Vec3>& a, const vector<Vec3>& b) {
  if (a.size() != b.size()) throw std::invalid_argument("chirality::alignVectors: mismatched point counts");
  Mat3 B{};
  double normSqSum = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    for (int k = 0; k < 3; ++k) normSqSum += a[i][k] * a[i][k] + b[i][k] * b[i][k];
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) B[p][q] += a[i][p] * b[i][q];
  }
  Vec3 eigVals{};
  Mat3 V{};
  jacobiEigen3(matMul3(transpose3(B), B), eigVals, V);
  Vec3 sv{std::sqrt(std::max(0.0, eigVals[0])), std::sqrt(std::max(0.0, eigVals[1])),
          std::sqrt(std::max(0.0, eigVals[2]))};
  const Mat3 BV = matMul3(B, V);
  Vec3 u[3]{};
  u[0] = sv[0] > 1e-10 ? normalize3({BV[0][0] / sv[0], BV[1][0] / sv[0], BV[2][0] / sv[0]})
                       : Vec3{1, 0, 0};
  if (sv[1] > 1e-10) {
    Vec3 v1{BV[0][1] / sv[1], BV[1][1] / sv[1], BV[2][1] / sv[1]};
    const double d = v1[0] * u[0][0] + v1[1] * u[0][1] + v1[2] * u[0][2];
    u[1] = normalize3({v1[0] - d * u[0][0], v1[1] - d * u[0][1], v1[2] - d * u[0][2]});
  } else {
    const Vec3 cand = std::fabs(u[0][0]) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    const double d = cand[0] * u[0][0] + cand[1] * u[0][1] + cand[2] * u[0][2];
    u[1] = normalize3({cand[0] - d * u[0][0], cand[1] - d * u[0][1], cand[2] - d * u[0][2]});
  }
  u[2] = cross3(u[0], u[1]);
  const double dot2 = BV[0][2] * u[2][0] + BV[1][2] * u[2][1] + BV[2][2] * u[2][2];
  const double sign2 = (sv[2] > 1e-10 && dot2 < 0) ? -1 : 1;
  Mat3 U{};
  for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) U[r][c] = u[c][r];
  Alignment out;
  out.rotation = matMul3(U, transpose3(V));
  out.rssd = std::sqrt(std::max(0.0, normSqSum - 2 * (sv[0] + sv[1] + sign2 * sv[2])));
  return out;
}

inline vector<Vec3> applyRotation(const Mat3& R, const vector<Vec3>& pts) {
  vector<Vec3> out(pts.size());
  for (size_t i = 0; i < pts.size(); ++i) {
    for (int r = 0; r < 3; ++r) {
      out[i][r] = R[r][0] * pts[i][0] + R[r][1] * pts[i][1] + R[r][2] * pts[i][2];
    }
  }
  return out;
}

inline vector<Vec3> unitVectors(const vector<Vec3>& centered) {
  vector<Vec3> unit(centered.size());
  for (size_t i = 0; i < centered.size(); ++i) {
    const double n = std::max(lf::jsmath::hypot(centered[i][0], centered[i][1], centered[i][2]), 1e-8);
    for (int k = 0; k < 3; ++k) unit[i][k] = centered[i][k] / n;
  }
  return unit;
}

/** `idealizeCoords`: the template orientation closest to the observed one, rotated onto it. */
inline vector<Vec3> idealizeCoords(const vector<Vec3>& centered, const string& geometry) {
  if (centered.empty()) return {};
  auto it = tables::STEREOISOMER_TEMPLATES.find(geometry + ":" + std::to_string(centered.size()));
  bool finite = true;
  for (const Vec3& p : centered) {
    finite = finite && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
  }
  if (it == tables::STEREOISOMER_TEMPLATES.end() || !finite) {
    vector<Vec3> out(centered.size());
    for (size_t i = 0; i < centered.size(); ++i) {
      for (int k = 0; k < 3; ++k) out[i][k] = (float)centered[i][k];
    }
    return out;
  }
  const vector<Vec3> unit = unitVectors(centered);
  size_t best = 0;
  double bestRmsd = INFINITY;
  const double sqrtN = std::sqrt((double)centered.size());
  for (size_t i = 0; i < it->second.size(); ++i) {
    const double rmsd = alignVectors(unit, it->second[i]).rssd / sqrtN;
    if (rmsd < bestRmsd) { bestRmsd = rmsd; best = i; }
  }
  const vector<Vec3> rotated = applyRotation(alignVectors(unit, it->second[best]).rotation,
                                             it->second[best]);
  vector<Vec3> out(rotated.size());
  for (size_t i = 0; i < rotated.size(); ++i) {
    for (int k = 0; k < 3; ++k) out[i][k] = (float)rotated[i][k];
  }
  return out;
}

/** `classifyDoubleBondStereoisomer`: +1 for the substituents on one side, -1 for the other. */
inline int classifyDoubleBond(const vector<Vec3>& c, bool& ok) {
  ok = false;
  if (c.size() < 4) return 0;
  for (const Vec3& p : c) {
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) return 0;
  }
  Vec3 axis{c[1][0] - c[0][0], c[1][1] - c[0][1], c[1][2] - c[0][2]};
  const double len = lf::jsmath::hypot(axis[0], axis[1], axis[2]);
  if (len < 1e-6) return 0;
  for (int k = 0; k < 3; ++k) axis[k] /= len;
  Vec3 sub0{c[2][0] - c[0][0], c[2][1] - c[0][1], c[2][2] - c[0][2]};
  Vec3 sub1{c[3][0] - c[1][0], c[3][1] - c[1][1], c[3][2] - c[1][2]};
  const double d0 = sub0[0] * axis[0] + sub0[1] * axis[1] + sub0[2] * axis[2];
  const double d1 = sub1[0] * axis[0] + sub1[1] * axis[1] + sub1[2] * axis[2];
  Vec3 p0{}, p1{};
  for (int k = 0; k < 3; ++k) { p0[k] = sub0[k] - d0 * axis[k]; p1[k] = sub1[k] - d1 * axis[k]; }
  const double l0 = lf::jsmath::hypot(p0[0], p0[1], p0[2]);
  const double l1 = lf::jsmath::hypot(p1[0], p1[1], p1[2]);
  if (l0 < 1e-6 || l1 < 1e-6) return 0;
  const double cosine = (p0[0] * p1[0] + p0[1] * p1[1] + p0[2] * p1[2]) / (l0 * l1);
  if (std::fabs(cosine) < 0.5) return 0;
  ok = true;
  return cosine > 0 ? 1 : -1;
}

// ---------------------------------------------------------------- the four tensors
//
// `computeChiralityFeatures`. `tokenIds` and `atomize` come from the native transforms (passed by
// `featurise.cpp`); when passed empty (as in pre-transform `--dump-cif`), the frame and owner
// tensors stay at -1, matching the reference when a raw atom array has no `token_id`.
//
struct Features {
  vector<float> chirality;        // [n, 6 * 3]
  vector<int> frameAtoms;         // [n, 6, 8]
  vector<int> slotOwner;          // [n, 6]
  vector<int> tetrahedralVertices;// [n, 4]
  vector<uint8_t> isChiralCenter; // [n]
};

struct Center {
  int idx = 0;
  vector<int> bonded;
  string geometry;
};

inline Features features(const cif::AtomSite& a, const vector<cif::Bond>& bonds,
                         const cif::Annotations& ann, const Stereo& stereo,
                         const vector<int>& tokenIds, const vector<uint8_t>& atomize) {
  if (a.n > (size_t)INT32_MAX) throw std::out_of_range("chirality::features: atom count exceeds int32");
  const int n = (int)a.n;
  if (stereo.chiralType.size() != (size_t)n || stereo.stereogenicBondAtoms.size() != (size_t)n)
    throw std::invalid_argument("chirality::features: stereo annotation length does not match atom count");
  if (!atomize.empty() && atomize.size() != (size_t)n)
    throw std::invalid_argument("chirality::features: atomize length does not match atom count");
  if (!tokenIds.empty() && tokenIds.size() != (size_t)n)
    throw std::invalid_argument("chirality::features: tokenIds length does not match atom count");
  const int nBlocks = tables::MAX_OVERLAPPING_CENTERS;
  const int embedDim = nBlocks * 3;
  Features out;
  out.chirality.assign((size_t)n * embedDim, 0.f);
  out.frameAtoms.assign((size_t)n * nBlocks * 8, -1);
  out.slotOwner.assign((size_t)n * nBlocks, -1);
  out.tetrahedralVertices.assign((size_t)n * 4, -1);
  out.isChiralCenter.assign(n, 0);

  vector<vector<int>> adj(n);
  for (const cif::Bond& b : bonds) {
    if (b.u < 0 || b.u >= n || b.v < 0 || b.v >= n)
      throw std::out_of_range("chirality::features: bond atom index out of range");
    if (b.u == b.v) continue;
    adj[b.u].push_back(b.v);
    adj[b.v].push_back(b.u);
  }

  // The centres, by their annotated chiral type. Only the geometries with a template count.
  vector<Center> centers;
  for (int i = 0; i < n; ++i) {
    const int ct = stereo.chiralType[i];
    string geometry;
    if (ct == 1 || ct == 2 || ct == 3) geometry = "tetrahedral";      // CW, CCW, unspecified-hand
    else if (ct == 4) geometry = "square_planar";
    else if (ct == 5) geometry = "trigonal_bipyramidal";
    else if (ct == 6) geometry = "octahedral";
    if (geometry.empty()) continue;
    vector<int> bonded = adj[i];
    std::sort(bonded.begin(), bonded.end());
    if (!tables::STEREOISOMER_TEMPLATES.count(geometry + ":" + std::to_string(bonded.size()))) {
      continue;
    }
    centers.push_back({i, bonded, geometry});
  }

  // 🔴 `tetrahedral_vertices` IS FILLED ONLY WHERE THE CALLER HAS TOKEN IDS, and until the batch
  // was built nobody passed any - so this stayed at -1 and the gate, passing `{}` on both sides,
  // agreed with it. It is the four TOKENS around a tetrahedral centre, and it exists only where
  // the centre and all its neighbours are atomised ligand atoms: a polymer stereocentre is
  // described by the frames above instead.
  //
  // 🔴 AND A THREE-COORDINATE CENTRE USES ITSELF AS THE FOURTH VERTEX. The lone pair has no
  // atom, so the centre stands in for it - dropping to three entries would change the shape and
  // padding with -1 would name a vertex that is not there.
  if (!tokenIds.empty()) {
    for (const Center& c : centers) {
      if (c.geometry != "tetrahedral") continue;
      if (c.bonded.size() != 3 && c.bonded.size() != 4) continue;
      vector<int> support{c.idx};
      support.insert(support.end(), c.bonded.begin(), c.bonded.end());
      bool ok = true;
      for (const int idx : support) {
        const bool ligand = !a.isPolymer[idx];
        if (!ligand || atomize.empty() || !atomize[idx]) { ok = false; break; }
      }
      if (!ok) continue;
      vector<int> v = c.bonded;
      if (v.size() == 3) v.push_back(c.idx);
      for (int k = 0; k < 4; ++k) out.tetrahedralVertices[(size_t)c.idx * 4 + k] = tokenIds[v[k]];
    }
  }

  struct Frame { bool isCenter; int cidx; vector<int> bonded; vector<Vec3> rotated; };
  vector<Frame> frames;
  for (const Center& c : centers) {
    if (!atomize.empty() && !atomize[c.idx]) continue;
    vector<int> all{c.idx};
    for (int b : c.bonded) all.push_back(b);
    const Coords src = resolveStereoCoords(all, ann, a);
    vector<Vec3> centered;
    for (int b : c.bonded) {
      centered.push_back({src.at(b, 0) - src.at(c.idx, 0), src.at(b, 1) - src.at(c.idx, 1),
                          src.at(b, 2) - src.at(c.idx, 2)});
    }
    frames.push_back({true, c.idx, c.bonded, idealizeCoords(centered, c.geometry)});
  }

  // The stereogenic double bonds, each aligned onto its planar template.
  for (const cif::Bond& b : bonds) {
    if (b.type != tables::BT_DOUBLE) continue;
    const int left = b.u, right = b.v;
    if (!stereo.stereogenicBondAtoms[left] || !stereo.stereogenicBondAtoms[right]) continue;
    if (!atomize.empty() && (!atomize[left] || !atomize[right])) continue;
    vector<int> ln, rn;
    for (int x : adj[left]) if (x != right) ln.push_back(x);
    for (int x : adj[right]) if (x != left) rn.push_back(x);
    std::sort(ln.begin(), ln.end());
    std::sort(rn.begin(), rn.end());
    if (ln.empty() || ln.size() > 2 || rn.empty() || rn.size() > 2) continue;
    vector<int> indices{left, right};
    for (int x : ln) indices.push_back(x);
    for (int x : rn) indices.push_back(x);
    const Coords src = resolveStereoCoords(indices, ann, a);
    vector<Vec3> coords;
    bool finite = true;
    for (int idx : indices) {
      coords.push_back({src.at(idx, 0), src.at(idx, 1), src.at(idx, 2)});
      finite = finite && std::isfinite(coords.back()[0]) && std::isfinite(coords.back()[1]) &&
               std::isfinite(coords.back()[2]);
    }
    if (!finite) continue;
    const vector<int> refIdx{left, right, ln[0], rn[0]};
    vector<Vec3> ref;
    for (int idx : refIdx) ref.push_back({src.at(idx, 0), src.at(idx, 1), src.at(idx, 2)});
    bool ok = false;
    const int side = classifyDoubleBond(ref, ok);
    if (!ok) continue;
    auto tpl = tables::DOUBLE_BOND_TEMPLATES.find(
        std::to_string(side) + ":" + std::to_string(ln.size()) + ":" + std::to_string(rn.size()));
    if (tpl == tables::DOUBLE_BOND_TEMPLATES.end()) continue;
    Vec3 mid{(src.at(left, 0) + src.at(right, 0)) / 2, (src.at(left, 1) + src.at(right, 1)) / 2,
             (src.at(left, 2) + src.at(right, 2)) / 2};
    vector<Vec3> centered;
    for (const Vec3& c : coords) centered.push_back({c[0] - mid[0], c[1] - mid[1], c[2] - mid[2]});
    const vector<Vec3> rotated = applyRotation(alignVectors(centered, tpl->second).rotation,
                                               tpl->second);
    vector<Vec3> rounded(rotated.size());
    for (size_t i = 0; i < rotated.size(); ++i) {
      for (int k = 0; k < 3; ++k) rounded[i][k] = (float)rotated[i][k];
    }
    frames.push_back({false, left, indices, rounded});
  }

  // 🔴 EACH FRAME TAKES THE FIRST BLOCK NONE OF ITS ATOMS ALREADY OCCUPIES, which is what makes
  // six blocks enough for overlapping centres - two centres sharing an atom land in different
  // blocks, and a block is only free if EVERY atom of the frame is free in it.
  std::map<int, vector<int>> atomBlocks;
  for (const Frame& f : frames) {
    for (int block = 0; block < nBlocks; ++block) {
      const int offset = block * 3;
      bool occupied = false;
      for (int b : f.bonded) {
        const size_t base = (size_t)b * embedDim + offset;
        if (out.chirality[base] != 0 || out.chirality[base + 1] != 0 ||
            out.chirality[base + 2] != 0) {
          occupied = true;
          break;
        }
      }
      if (occupied) continue;
      if (!tokenIds.empty()) {
        vector<int> support{f.isCenter ? f.cidx : f.bonded[0], f.isCenter ? f.cidx : f.bonded[1]};
        for (int b : f.bonded) support.push_back(b);
        bool all = true;
        for (int idx : support) all = all && (atomize.empty() || atomize[idx]);
        if (all) {
          const size_t frameBase = ((size_t)f.cidx * nBlocks + block) * 8;
          for (size_t k = 0; k < support.size() && k < 8; ++k) {
            out.frameAtoms[frameBase + k] = tokenIds[support[k]];
          }
          const int64_t owner = (int64_t)tokenIds[f.cidx] * (int64_t)nBlocks + (int64_t)block;
          if (owner < (int64_t)INT32_MIN || owner > (int64_t)INT32_MAX) {
            throw std::overflow_error("chirality::features: slotOwner overflows int32");
          }
          for (int b : f.bonded) {
            out.slotOwner[(size_t)b * nBlocks + block] = (int)owner;
          }
        }
      }
      for (size_t k = 0; k < f.bonded.size(); ++k) {
        const size_t base = (size_t)f.bonded[k] * embedDim + offset;
        for (int ax = 0; ax < 3; ++ax) out.chirality[base + ax] = (float)f.rotated[k][ax];
        atomBlocks[f.bonded[k]].push_back(block);
      }
      break;
    }
  }

  // The unoccupied blocks of an atom repeat its occupied ones, cycling - so every block carries
  // a direction rather than a zero the model would read as "no chirality here".
  for (auto& [atomIdx, blocks] : atomBlocks) {
    vector<int> occupied = blocks;
    std::sort(occupied.begin(), occupied.end());
    vector<int> empty;
    for (int b = 0; b < nBlocks; ++b) {
      if (std::find(occupied.begin(), occupied.end(), b) == occupied.end()) empty.push_back(b);
    }
    for (size_t i = 0; i < empty.size(); ++i) {
      const int target = empty[i], source = occupied[i % occupied.size()];
      const size_t dst = (size_t)atomIdx * embedDim + target * 3;
      const size_t src = (size_t)atomIdx * embedDim + source * 3;
      for (int ax = 0; ax < 3; ++ax) out.chirality[dst + ax] = out.chirality[src + ax];
      if (!tokenIds.empty()) {
        out.slotOwner[(size_t)atomIdx * nBlocks + target] =
            out.slotOwner[(size_t)atomIdx * nBlocks + source];
      }
    }
  }

  for (int i = 0; i < n; ++i) {
    if (stereo.chiralType[i] != 0 && (atomize.empty() || atomize[i])) out.isChiralCenter[i] = 1;
  }
  return out;
}

}  // namespace chirality
}  // namespace rfd4p
