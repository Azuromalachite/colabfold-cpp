// Standalone 0-ULP bit-exact parity (all 4 IEEE-754 rounding modes), edge-case,
// and dispatch-tagged warm benchmark suite for rfd4p/src/metrics.h cell-list SoA SIMD
// (clashMetrics, hotspotObedience, maskRegionsWithContacts).
//
// Build from repository root:
//   g++ -std=c++17 -O3 -D_USE_MATH_DEFINES -Wall -Wextra -Irfd4p/src rfd4p/src/metrics_cell_simd_perf_parity_test.cpp -o /tmp/metrics_cell_simd_perf_parity_test
//   /tmp/metrics_cell_simd_perf_parity_test --parity
//   /tmp/metrics_cell_simd_perf_parity_test --bench --tier=auto
#include "../featurise/tables.inc"
#include "../../featurise/jsnum.h"
#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace rfd4p {
using lf::jsNumber;
inline std::string inferElement(const std::string& atomName) {
  return atomName.empty() ? "C" : atomName.substr(0, 1);
}
inline bool tokenIsUnindexed(const int* condIndex, int tk) {
  if (!condIndex) return false;
  for (int s = 0; s < 37; ++s) if (condIndex[(size_t)tk * 37 + s]) return false;
  return true;
}
inline std::string unpackString(const int* w, int words) {
  std::string out;
  for (int k = 0; k < words * 4; ++k) {
    const char c = (char)(((uint32_t)w[k / 4] >> (8 * (k % 4))) & 0xffu);
    if (!c) break;
    out += c;
  }
  return out;
}
struct Insertion { std::vector<int> target, source; };
struct AtomRecord {
  bool het = false, unindexedInsertion = false;
  std::string atomName, resName, chain, insCode, element, srcComp;
  int resId = 0, entity = 0, charge = 0;
  float b = 0, occ = 1, x = 0, y = 0, z = 0;
  int token = 0, inAt = -1, condAt = -1, resTok = 0;
  bool atomized = false, crd = false, internal = false, grafted = false;
  int group = -1, crdAt = -1, intAt = -1;
  std::string ownSrc = ".";
};
}  // namespace rfd4p

#define RFD4P_GENERATE_STUB_INCLUDED
#include "metrics.h"

namespace {

using namespace rfd4p::metrics;

inline void compilerBarrier() noexcept {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" ::: "memory");
#endif
}

inline const char* currentTierName() noexcept {
#ifdef RFD4P_METRICS_CELL_SIMD
  return cell_simd::activeTierName();
#else
  return "scalar";
#endif
}

inline void applyTierCapName(const std::string& name) {
#ifdef RFD4P_METRICS_CELL_SIMD
  if (name == "scalar") {
    cell_simd::setTierCap(cell_simd::Tier::Scalar);
  } else if (name == "avx2" || name == "AVX2") {
    cell_simd::setTierCap(cell_simd::Tier::Avx2);
  } else if (name == "auto" || name == "avx512" || name == "AVX-512F") {
    cell_simd::setTierCap(cell_simd::Tier::Avx512F);
  } else {
    std::fprintf(stderr, "Unknown --tier value: %s\n", name.c_str());
    std::exit(2);
  }
#else
  (void)name;
#endif
}

inline uint64_t doubleCanonicalBits(double v) noexcept {
  if (std::isnan(v)) return 0x7ff8000000000000ULL;
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(double));
  return u;
}

inline bool bitEqD(double a, double b) noexcept {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub;
}

inline void mixHash(uint64_t& h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
}

inline void hashValues(uint64_t& h, const Values& vals) {
  mixHash(h, (uint64_t)vals.size());
  for (const auto& kv : vals) {
    for (unsigned char c : kv.first) mixHash(h, (uint64_t)c);
    mixHash(h, 0xffULL);
    mixHash(h, doubleCanonicalBits(kv.second));
  }
}

inline void hashBoolVec(uint64_t& h, const std::vector<bool>& v) {
  mixHash(h, (uint64_t)v.size());
  for (size_t i = 0; i < v.size(); ++i) mixHash(h, v[i] ? 1ULL : 0ULL);
}

// Direct O(N^2) scalar reference oracles matching unpatched rfd4p/src/metrics.h semantics.
Values clashMetricsRef(const Array& a, double threshold = 1.5) {
  const int n = a.n;
  const char* names[] = {"intra_residue_polymer", "intra_residue_ligand", "inter_residue_polymer_polymer",
                         "inter_residue_polymer_ligand", "inter_residue_ligand_ligand"};
  if (n <= 0 || !(threshold > 0.0)) {
    const double frac = n <= 0 ? (double)NAN : 0.0;
    Values out = {{"frac_atoms_clashing_1p5A", frac}};
    for (int c = 0; c < 5; ++c) out.push_back({std::string("frac_atoms_clashing_") + names[c] + "_1p5A", frac});
    return out;
  }
  std::set<std::pair<int, int>> bondSet(a.bonds.begin(), a.bonds.end());
  std::vector<uint8_t> clashMask((size_t)n, 0);
  const float* coord = a.coord.data();
  for (int i = 0; i < n; ++i) {
    const float xi = coord[(size_t)i * 3], yi = coord[(size_t)i * 3 + 1], zi = coord[(size_t)i * 3 + 2];
    if (!std::isfinite(xi) || !std::isfinite(yi) || !std::isfinite(zi)) continue;
    for (int j = i + 1; j < n; ++j) {
      if (a.crd[i] && a.crd[j]) continue;
      const float xj = coord[(size_t)j * 3], yj = coord[(size_t)j * 3 + 1], zj = coord[(size_t)j * 3 + 2];
      if (!std::isfinite(xj) || !std::isfinite(yj) || !std::isfinite(zj)) continue;
      const float dx = xi - xj, dy = yi - yj, dz = zi - zj;
      const float s = (dx * dx + dy * dy) + dz * dz;
      const float d = (float)std::sqrt((double)s);
      if (!((double)d < threshold)) continue;
      if (bondSet.count({i, j}) > 0) continue;
      uint8_t bit = 1u << 5;
      const bool pi = a.isPolymer[i], pj = a.isPolymer[j];
      int cat;
      if (a.chainIid[i] == a.chainIid[j] && a.resId[i] == a.resId[j]) {
        cat = pi && pj ? 0 : (!pi && !pj ? 1 : -1);
      } else {
        cat = pi && pj ? 2 : (pi != pj ? 3 : 4);
      }
      if (cat >= 0) bit |= (uint8_t)(1u << cat);
      clashMask[(size_t)i] |= bit;
      clashMask[(size_t)j] |= bit;
    }
  }
  int counts[6] = {0, 0, 0, 0, 0, 0};
  for (int i = 0; i < n; ++i) {
    const uint8_t m = clashMask[(size_t)i];
    if (!m) continue;
    for (int c = 0; c < 6; ++c) counts[c] += (m >> c) & 1u;
  }
  Values out = {{"frac_atoms_clashing_1p5A", (double)counts[5] / n}};
  for (int c = 0; c < 5; ++c) out.push_back({std::string("frac_atoms_clashing_") + names[c] + "_1p5A", (double)counts[c] / n});
  return out;
}

Values hotspotObedienceRef(const Array& a, double limit = 4.5) {
  if (a.n == 0) return {{"hotspot_obedience", NAN}};
  std::vector<int> hot;
  for (int i = 0; i < a.n; ++i) if (a.hot[i]) hot.push_back(i);
  if (hot.empty()) return {{"hotspot_obedience", NAN}};
  std::set<std::string> chains;
  for (int i : hot) chains.insert(a.chainIid[i]);
  int obeyed = 0;
  for (const auto& ch : chains) {
    std::vector<int> binder;
    for (int j = 0; j < a.n; ++j) if (a.chainIid[j] != ch && !a.crd[j]) binder.push_back(j);
    for (int i : hot) {
      if (a.chainIid[i] != ch) continue;
      for (int j : binder) {
        if (dist32(a.coord, i, j) < limit) { ++obeyed; break; }
      }
    }
  }
  return {{"hotspot_obedience", (double)obeyed / hot.size()}};
}

std::vector<bool> maskRegionsWithContactsRef(const std::vector<V3>& coord, const std::vector<bool>& cand,
                                             int minContacts, double minD, double maxD) {
  const size_t n = std::min(coord.size(), cand.size());
  std::vector<V3> ok;
  for (const V3& c : coord) if (!bad3(c)) ok.push_back(c);
  if (ok.empty() || n == 0) return std::vector<bool>(cand.size(), false);
  std::vector<int> contacts(n, 0);
  const float maxHi = (float)(maxD * 1.0001 + 1e-4);
  for (size_t i = 0; i < n; ++i) {
    if (!cand[i]) continue;
    const V3 ci = coord[i];
    if (bad3(ci)) continue;
    int cnt = 0;
    for (const V3& q : ok) {
      const float dx = q[0] - ci[0];
      if (maxD > 0.0 && std::fabs(dx) > maxHi) continue;
      const float dy = q[1] - ci[1];
      if (maxD > 0.0 && std::fabs(dy) > maxHi) continue;
      const float dz = q[2] - ci[2];
      if (maxD > 0.0 && std::fabs(dz) > maxHi) continue;
      const float d = (float)std::sqrt((double)((dx * dx + dy * dy) + dz * dz));
      if (d <= maxD && d > minD) ++cnt;
    }
    contacts[i] = cnt;
  }
  std::vector<bool> out(cand.size(), false);
  std::vector<size_t> edges;
  for (size_t i = 0; i < n; ++i) if (cand[i] != (i == 0 ? false : (bool)cand[i - 1])) edges.push_back(i);
  edges.push_back(n);
  for (size_t r = 0; r + 1 < edges.size(); ++r) {
    if (!cand[edges[r]]) continue;
    int total = 0;
    for (size_t i = edges[r]; i < edges[r + 1]; ++i) total += contacts[i];
    if (total >= minContacts) for (size_t i = edges[r]; i < edges[r + 1]; ++i) out[i] = true;
  }
  return out;
}

bool valuesBitEq(const Values& a, const Values& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].first != b[i].first || !bitEqD(a[i].second, b[i].second)) return false;
  }
  return true;
}

// Realistic globular multi-chain protein + ligand complex (~0.077 atoms/A^3).
Array makeRealisticComplex(int nAtoms, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> jitter(-0.15f, 0.15f);
  Array a;
  const int atomsPerRes = 8;
  const int nRes = (nAtoms + atomsPerRes - 1) / atomsPerRes;
  const int nResA = (nRes * 6) / 10;
  const int nResB = (nRes * 35) / 100;
  const int nResL = std::max(0, nRes - nResA - nResB);
  const int gridN = std::max(3, (int)std::ceil(std::cbrt((double)std::max(1, nRes))));
  const float step = 4.7f;
  const char* anames[8] = {"N", "CA", "C", "O", "CB", "CG", "CD", "CE"};
  const char* elems[8] = {"N", "C", "C", "O", "C", "C", "C", "C"};
  const float rel[8][3] = {
      {0.0f, 0.0f, 0.0f}, {1.45f, 0.0f, 0.0f}, {2.1f, 1.3f, 0.0f}, {2.1f, 2.5f, 0.0f},
      {1.45f, -1.1f, 1.0f}, {2.4f, -1.1f, 2.1f}, {0.3f, -1.1f, 2.1f}, {0.3f, 0.3f, 2.3f}
  };
  auto addChain = [&](const std::string& ch, int rBeg, int rCount, bool isTarget, bool isPoly) {
    for (int rr = 0; rr < rCount && a.n < nAtoms; ++rr) {
      const int g = rBeg + rr;
      const int gx = g % gridN;
      const int gy = (g / gridN) % gridN;
      const int gz = g / (gridN * gridN);
      const float bx = gx * step;
      const float by = gy * step;
      const float bz = gz * step;
      const bool isHot = isTarget && (rr % 3 == 0);
      for (int k = 0; k < atomsPerRes && a.n < nAtoms; ++k) {
        const int idx = a.n++;
        float dx = jitter(rng), dy = jitter(rng), dz = jitter(rng);
        if (k == 7 && (rr % 12 == 0)) { dx = -0.3f; dy = -0.3f; dz = -1.8f; }
        a.coord.push_back(bx + rel[k][0] + dx);
        a.coord.push_back(by + rel[k][1] + dy);
        a.coord.push_back(bz + rel[k][2] + dz);
        a.resName.push_back(isPoly ? "LYS" : "LIG");
        a.atomName.push_back(anames[k]);
        a.element.push_back(elems[k]);
        a.chainId.push_back(ch);
        a.insCode.push_back("");
        a.chainIid.push_back(ch + "_1");
        a.compType.push_back(isPoly ? "L-PEPTIDE LINKING" : "NON-POLYMER");
        a.cSeq.push_back(isTarget ? "LYS" : MASKED);
        a.resId.push_back(rr + 1);
        a.tokenId.push_back(g);
        a.cSec.push_back(SSE_NONE);
        a.isPolymer.push_back(isPoly ? 1 : 0);
        a.isProtein.push_back(isPoly ? 1 : 0);
        a.atomize.push_back(isPoly ? 0 : 1);
        a.crd.push_back(isTarget ? 1 : 0);
        a.internal.push_back(0);
        a.hot.push_back(isHot ? 1 : 0);
        a.uii.push_back(0);
        a.hasInput.push_back(1);
        if (k > 0) {
          a.bonds.push_back({idx - 1, idx});
          a.bonds.push_back({idx, idx - 1});
        }
      }
    }
  };
  addChain("A", 0, nResA, false, true);
  addChain("B", nResA, nResB, true, true);
  addChain("L", nResA + nResB, nResL, false, false);
  return a;
}

Array makeSimpleAtoms(const std::vector<std::array<float, 3>>& pts,
                      const std::vector<uint8_t>& crd = {},
                      const std::vector<uint8_t>& hot = {},
                      const std::vector<std::string>& chains = {},
                      const std::vector<uint8_t>& isPoly = {},
                      const std::vector<int>& resIds = {}) {
  Array a;
  a.n = (int)pts.size();
  for (int i = 0; i < a.n; ++i) {
    a.coord.push_back(pts[(size_t)i][0]);
    a.coord.push_back(pts[(size_t)i][1]);
    a.coord.push_back(pts[(size_t)i][2]);
    a.crd.push_back(i < (int)crd.size() ? crd[(size_t)i] : 0);
    a.hot.push_back(i < (int)hot.size() ? hot[(size_t)i] : 0);
    a.chainIid.push_back(i < (int)chains.size() ? chains[(size_t)i] : "A_1");
    a.isPolymer.push_back(i < (int)isPoly.size() ? isPoly[(size_t)i] : 1);
    a.resId.push_back(i < (int)resIds.size() ? resIds[(size_t)i] : (i + 1));
    a.atomName.push_back("CA");
    a.resName.push_back("ALA");
    a.element.push_back("C");
  }
  return a;
}

__attribute__((noinline))
size_t runParityUnderRoundingMode(int rmode, const char* rname, uint64_t& digestOut) {
  std::fesetround(rmode);
  compilerBarrier();

  size_t diffs = 0;
  uint64_t h = 14695981039346656037ULL;

  auto checkClash = [&](const Array& a, double thr, const char* label) {
    const Values got = clashMetrics(a, thr);
    const Values ref = clashMetricsRef(a, thr);
    hashValues(h, got);
    if (!valuesBitEq(got, ref)) {
      ++diffs;
      std::fprintf(stderr, "DIFF clashMetrics [%s/%s/%s]\n", currentTierName(), rname, label);
    }
  };

  auto checkHot = [&](const Array& a, double lim, const char* label) {
    const Values got = hotspotObedience(a, lim);
    const Values ref = hotspotObedienceRef(a, lim);
    hashValues(h, got);
    if (!valuesBitEq(got, ref)) {
      ++diffs;
      std::fprintf(stderr, "DIFF hotspotObedience [%s/%s/%s]\n", currentTierName(), rname, label);
    }
  };

  auto checkMask = [&](const std::vector<V3>& pts, const std::vector<bool>& cand,
                       int minC, double minD, double maxD, const char* label) {
    const auto got = maskRegionsWithContacts(pts, cand, minC, minD, maxD);
    const auto ref = maskRegionsWithContactsRef(pts, cand, minC, minD, maxD);
    hashBoolVec(h, got);
    if (got != ref) {
      ++diffs;
      std::fprintf(stderr, "DIFF maskRegionsWithContacts [%s/%s/%s]\n", currentTierName(), rname, label);
    }
  };

  // 1. Empty, tiny, and SIMD-tail cell sizes (0..65) including 7,8,9,15,16,17,31,32,33,47,48,49,63,64,65
  const int tailSizes[] = {0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65};
  for (int sz : tailSizes) {
    std::mt19937 rng(9001u + (uint32_t)sz * 37u);
    std::uniform_real_distribution<float> u(-2.2f, 2.2f);
    std::vector<std::array<float, 3>> pts((size_t)sz);
    std::vector<uint8_t> crd((size_t)sz), hot((size_t)sz), poly((size_t)sz);
    std::vector<std::string> ch((size_t)sz);
    std::vector<int> rid((size_t)sz);
    std::vector<V3> v3((size_t)sz);
    std::vector<bool> cand((size_t)sz, true);
    for (int i = 0; i < sz; ++i) {
      pts[(size_t)i] = {u(rng), u(rng), u(rng)};
      v3[(size_t)i] = pts[(size_t)i];
      crd[(size_t)i] = (uint8_t)(i % 3 == 0);
      hot[(size_t)i] = (uint8_t)(i % 4 == 0);
      poly[(size_t)i] = (uint8_t)(i % 5 != 0);
      ch[(size_t)i] = (i % 2 == 0) ? "A_1" : "B_1";
      rid[(size_t)i] = 1 + (i / 3);
      cand[(size_t)i] = (i % 7 != 0);
    }
    Array a = makeSimpleAtoms(pts, crd, hot, ch, poly, rid);
    if (sz >= 4) {
      a.bonds.push_back({0, 1});
      a.bonds.push_back({3, 2});  // reversed-only directed bond
    }
    checkClash(a, 1.5, "tail");
    checkHot(a, 2.0, "tail");
    checkMask(v3, cand, 2, 1.0, 2.2, "tail");
  }

  // 2. Exact IEEE-754 threshold boundaries (+-1 ULP around 1.5, 4.2, 4.5, 5.2, plus 3D diagonal boundaries)
  {
    const float t = 1.5f;
    const float tLo = std::nextafter(t, 0.0f);
    const float tHi = std::nextafter(t, 10.0f);
    const float lim = 4.5f;
    const float lLo = std::nextafter(lim, 0.0f);
    const float lHi = std::nextafter(lim, 10.0f);
    std::vector<std::array<float, 3>> pts = {
        {0.0f, 0.0f, 0.0f},
        {tLo, 0.0f, 0.0f},
        {t, 0.0f, 0.0f},
        {tHi, 0.0f, 0.0f},
        // 3D diagonal right near 1.5 (sqrt(0.8660254^2 * 3))
        {0.8660253f, 0.8660254f, 0.8660254f},
        {0.8660254f, 0.8660254f, 0.8660255f},
        // Offset coordinates testing asymmetric subtraction under FE_UPWARD/FE_DOWNWARD
        {100.12345f, -50.67891f, 25.33333f},
        {100.12345f + tLo, -50.67891f, 25.33333f},
        {100.12345f + t, -50.67891f, 25.33333f},
        {100.12345f + tHi, -50.67891f, 25.33333f},
        // Hotspot boundary points near 4.5
        {lLo, 0.0f, 0.0f},
        {lim, 0.0f, 0.0f},
        {lHi, 0.0f, 0.0f},
    };
    // Pad to >= 40 atoms so SpatialGrid3D activates (>= 32)!
    for (int k = 0; k < 36; ++k) {
      pts.push_back({(float)(k % 6) * 0.75f, (float)(k / 6) * 0.75f, 0.0f});
    }
    std::vector<uint8_t> crd(pts.size(), 0), hot(pts.size(), 0);
    std::vector<std::string> ch(pts.size(), "A_1");
    hot[0] = 1; hot[6] = 1;
    crd[0] = 1; crd[6] = 1;
    ch[0] = "B_1"; ch[6] = "B_1";
    Array a = makeSimpleAtoms(pts, crd, hot, ch);
    checkClash(a, 1.5, "boundary_1p5");
    checkHot(a, 4.5, "boundary_4p5");

    // maskRegionsWithContacts exact boundary around minD=4.2 and maxD=5.2
    std::vector<V3> mp;
    std::vector<bool> mc;
    mp.push_back({0.0f, 0.0f, 0.0f}); mc.push_back(true);
    const float bvals[] = {
        std::nextafter(4.2f, 0.0f), 4.2f, std::nextafter(4.2f, 10.0f),
        4.7f,
        std::nextafter(5.2f, 0.0f), 5.2f, std::nextafter(5.2f, 10.0f)
    };
    for (float bv : bvals) {
      mp.push_back({bv, 0.0f, 0.0f}); mc.push_back(true);
      mp.push_back({0.0f, bv, 0.0f}); mc.push_back(true);
      mp.push_back({0.0f, 0.0f, bv}); mc.push_back(true);
    }
    for (int k = 0; k < 24; ++k) {
      mp.push_back({10.0f + k * 0.5f, 0.0f, 0.0f}); mc.push_back(true);
    }
    checkMask(mp, mc, 1, 4.2, 5.2, "boundary_4p2_5p2");
    checkMask(mp, mc, 1, 4.9999, 5.0001, "narrow_band");
    checkMask(mp, mc, 1, 0.0, 5.2, "minD_zero");
    checkMask(mp, mc, 1, -1.0, 5.2, "minD_neg");
    checkMask(mp, mc, 1, 5.2, 5.2, "minD_eq_maxD");
    checkMask(mp, mc, 1, 6.0, 5.2, "minD_gt_maxD");
    checkMask(mp, mc, 1, NAN, 5.2, "minD_nan");
    checkMask(mp, mc, 1, 4.2, NAN, "maxD_nan");
    checkMask(mp, mc, 1, 4.2, 0.0, "maxD_zero");
    checkMask(mp, mc, 1, 4.2, -1.0, "maxD_neg");
  }

  // 3. NaN, Inf, huge coords (anyOutOfGrid), sparse hash fallback (fitsPacked & !fitsPacked), extreme thresholds
  {
    const float nanf = std::numeric_limits<float>::quiet_NaN();
    const float inff = std::numeric_limits<float>::infinity();
    // NaN/Inf mixed with real clashes
    Array aNan = makeSimpleAtoms({
        {nanf, 0.0f, 0.0f}, {0.0f, inff, 0.0f}, {0.0f, 0.0f, -inff},
        {0.0f, 0.0f, 0.0f}, {0.5f, 0.0f, 0.0f}, {10.0f, 0.0f, 0.0f}
    });
    checkClash(aNan, 1.5, "nan_inf");
    checkClash(aNan, 0.0, "thr_zero");
    checkClash(aNan, -1.0, "thr_neg");
    checkClash(aNan, NAN, "thr_nan");
    checkClash(aNan, 1e-20, "thr_tiny");
    checkClash(aNan, 1e20, "thr_huge");
    checkClash(aNan, INFINITY, "thr_inf");

    // Sparse fitsPacked hash fallback (2 clusters far apart => dense bbox > maxDense, |cell| <= PACK_LIM)
    std::vector<std::array<float, 3>> sparsePts;
    std::vector<uint8_t> spCrd, spHot;
    std::vector<std::string> spCh;
    for (int k = 0; k < 40; ++k) {
      const float base = (k < 20) ? 0.0f : 50000.0f;
      sparsePts.push_back({base + (float)(k % 5) * 0.6f, base + (float)((k / 5) % 4) * 0.6f, base});
      spCrd.push_back(k % 4 == 0 ? 1 : 0);
      spHot.push_back(k % 4 == 0 ? 1 : 0);
      spCh.push_back(k % 4 == 0 ? "B_1" : "A_1");
    }
    Array aSparse = makeSimpleAtoms(sparsePts, spCrd, spHot, spCh);
    checkClash(aSparse, 1.5, "sparse_hash_packed");
    checkHot(aSparse, 4.5, "sparse_hash_hot");
    std::vector<V3> spV3(sparsePts.begin(), sparsePts.end());
    std::vector<bool> spCand(sparsePts.size(), true);
    checkMask(spV3, spCand, 2, 0.5, 2.5, "sparse_hash_mask");

    // Unpacked (!fitsPacked) hash fallback (|cell| > PACK_LIM = 2^20, still <= CELL_LIM)
    Array aBig = makeSimpleAtoms({
        {5.0e6f, 0.0f, 0.0f}, {5.0e6f + 0.5f, 0.0f, 0.0f}, {-5.0e6f, 0.0f, 0.0f}
    });
    checkClash(aBig, 1.5, "unpacked_hash");

    // anyOutOfGrid (|coord / threshold| > CELL_LIM)
    Array aOut = makeSimpleAtoms({
        {1e20f, 1e20f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.5f, 0.0f, 0.0f},
        {0.0f, -13835058055282163712.0f, 0.0f}
    });
    checkClash(aOut, 1.5, "out_of_grid");

    // hotspotObedience extreme limits & non-finite query
    Array aHotEdge = makeSimpleAtoms(
        {{0.0f, 0.0f, 0.0f}, {nanf, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {10.0f, 0.0f, 0.0f}},
        {1, 1, 0, 0}, {1, 1, 0, 0}, {"B_1", "B_1", "A_1", "A_1"});
    checkHot(aHotEdge, 4.5, "hot_nan_query");
    checkHot(aHotEdge, 0.0, "hot_lim_zero");
    checkHot(aHotEdge, -1.0, "hot_lim_neg");
    checkHot(aHotEdge, NAN, "hot_lim_nan");
    checkHot(aHotEdge, 1e20, "hot_lim_huge");
  }

  // 4. Realistic protein/ligand complexes (N=400 and N=1000)
  for (int N : {400, 1000}) {
    Array a = makeRealisticComplex(N, 42u + (uint32_t)N);
    checkClash(a, 1.5, N == 400 ? "complex_400" : "complex_1000");
    checkHot(a, 4.5, N == 400 ? "complex_400" : "complex_1000");
    std::vector<V3> ca;
    std::vector<bool> cand;
    for (int i = 0; i < a.n; ++i) {
      if (a.atomName[(size_t)i] == "CA") {
        ca.push_back({a.coord[(size_t)i * 3], a.coord[(size_t)i * 3 + 1], a.coord[(size_t)i * 3 + 2]});
        cand.push_back((ca.size() % 5) != 0);
      }
    }
    checkMask(ca, cand, 5, 4.2, 5.2, N == 400 ? "complex_400_ca" : "complex_1000_ca");
  }

  compilerBarrier();
  std::fesetround(FE_TONEAREST);
  compilerBarrier();
  digestOut = h;
  return diffs;
}

template <class Fn>
double measureMedianMs(int warmup, int iters, int reps, Fn&& fn) {
  for (int w = 0; w < warmup; ++w) fn();
  std::vector<double> ts;
  ts.reserve((size_t)reps);
  for (int r = 0; r < reps; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = std::chrono::steady_clock::now();
    ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)iters);
  }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

int runBench(const std::string& tierArg, int reps) {
  applyTierCapName(tierArg);
  const char* tier = currentTierName();
  volatile double sink = 0.0;
  for (int N : {1000, 3000, 8000}) {
    Array a = makeRealisticComplex(N, 77u + (uint32_t)N);
    std::vector<V3> ca, allPts;
    std::vector<bool> candCa, candAll;
    allPts.reserve((size_t)a.n);
    candAll.assign((size_t)a.n, true);
    for (int i = 0; i < a.n; ++i) {
      const V3 p = {a.coord[(size_t)i * 3], a.coord[(size_t)i * 3 + 1], a.coord[(size_t)i * 3 + 2]};
      allPts.push_back(p);
      if (a.atomName[(size_t)i] == "CA") {
        ca.push_back(p);
        candCa.push_back((ca.size() % 5) != 0);
      }
    }

    uint64_t digClash = 14695981039346656037ULL;
    uint64_t digHot = 14695981039346656037ULL;
    uint64_t digMaskCa = 14695981039346656037ULL;
    uint64_t digMaskAll = 14695981039346656037ULL;
    hashValues(digClash, clashMetrics(a, 1.5));
    hashValues(digHot, hotspotObedience(a, 4.5));
    hashBoolVec(digMaskCa, maskRegionsWithContacts(ca, candCa, 5, 4.2, 5.2));
    hashBoolVec(digMaskAll, maskRegionsWithContacts(allPts, candAll, 5, 4.2, 5.2));

    const int itClash = (N <= 1000) ? 80 : (N <= 3000 ? 30 : 12);
    const int itHot = (N <= 1000) ? 120 : (N <= 3000 ? 40 : 20);
    const int itMaskCa = (N <= 1000) ? 200 : (N <= 3000 ? 80 : 30);
    const int itMaskAll = (N <= 1000) ? 20 : (N <= 3000 ? 8 : 3);

    const double msClash = measureMedianMs(2, itClash, reps, [&] {
      auto v = clashMetrics(a, 1.5);
      sink += v[0].second;
    });
    const double msHot = measureMedianMs(2, itHot, reps, [&] {
      auto v = hotspotObedience(a, 4.5);
      sink += v[0].second;
    });
    const double msMaskCa = measureMedianMs(2, itMaskCa, reps, [&] {
      auto v = maskRegionsWithContacts(ca, candCa, 5, 4.2, 5.2);
      sink += (double)v.size();
    });
    const double msMaskAll = measureMedianMs(1, itMaskAll, reps, [&] {
      auto v = maskRegionsWithContacts(allPts, candAll, 5, 4.2, 5.2);
      sink += (double)v.size();
    });

    std::printf("BENCH tier=%s N=%d op=clashMetrics ms=%.5f digest=0x%016llx\n",
                tier, N, msClash, (unsigned long long)digClash);
    std::printf("BENCH tier=%s N=%d op=hotspotObedience ms=%.5f digest=0x%016llx\n",
                tier, N, msHot, (unsigned long long)digHot);
    std::printf("BENCH tier=%s N=%d op=maskRegionsWithContacts_CA ms=%.5f digest=0x%016llx\n",
                tier, N, msMaskCa, (unsigned long long)digMaskCa);
    std::printf("BENCH tier=%s N=%d op=maskRegionsWithContacts_all ms=%.5f digest=0x%016llx\n",
                tier, N, msMaskAll, (unsigned long long)digMaskAll);
  }
  (void)sink;
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  bool doParity = false;
  std::string tierArg = "auto";
  std::string refDigestHex;
  int reps = 5;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--bench") {
      doBench = true;
    } else if (arg == "--parity") {
      doParity = true;
    } else if (arg.rfind("--tier=", 0) == 0) {
      tierArg = arg.substr(7);
    } else if (arg.rfind("--reps=", 0) == 0) {
      reps = std::max(1, std::atoi(arg.substr(7).c_str()));
    } else if (arg == "--ref-digest" && i + 1 < argc) {
      refDigestHex = argv[++i];
    } else if (arg.rfind("--ref-digest=", 0) == 0) {
      refDigestHex = arg.substr(13);
    }
  }
  if (!doBench && !doParity) doParity = true;

  if (doParity) {
    struct RMode { int mode; const char* name; };
    const RMode modes[4] = {
        {FE_TONEAREST, "FE_TONEAREST"},
        {FE_UPWARD, "FE_UPWARD"},
        {FE_DOWNWARD, "FE_DOWNWARD"},
        {FE_TOWARDZERO, "FE_TOWARDZERO"},
    };
#ifdef RFD4P_METRICS_CELL_SIMD
    const std::vector<std::string> tiers = (tierArg == "auto")
        ? std::vector<std::string>{"auto", "avx2", "scalar"}
        : std::vector<std::string>{tierArg};
#else
    const std::vector<std::string> tiers = {"scalar"};
#endif
    size_t totalDiffs = 0;
    uint64_t combinedDigest = 14695981039346656037ULL;
    uint64_t baselineModeDigest[4] = {0, 0, 0, 0};

    for (size_t ti = 0; ti < tiers.size(); ++ti) {
      applyTierCapName(tiers[ti]);
      const char* active = currentTierName();
      for (int mi = 0; mi < 4; ++mi) {
        uint64_t d = 0;
        const size_t diffs = runParityUnderRoundingMode(modes[mi].mode, modes[mi].name, d);
        totalDiffs += diffs;
        if (ti == 0) {
          baselineModeDigest[mi] = d;
          mixHash(combinedDigest, d);
        } else if (d != baselineModeDigest[mi]) {
          ++totalDiffs;
          std::fprintf(stderr, "DIFF cross-tier digest mismatch tier=%s mode=%s got=0x%016llx want=0x%016llx\n",
                       active, modes[mi].name, (unsigned long long)d, (unsigned long long)baselineModeDigest[mi]);
        }
        std::printf("PARITY tier=%s mode=%s DIFFS=%zu digest=0x%016llx\n",
                    active, modes[mi].name, diffs, (unsigned long long)d);
      }
    }

    // Verify tier-cap strictly respects hardware capability and never escalates above CPUID.
#ifdef RFD4P_METRICS_CELL_SIMD
    cell_simd::setTierCap(cell_simd::Tier::Avx512F);
    const cell_simd::Tier hw = cell_simd::detectedHardwareTier();
    if (cell_simd::activeTier() != hw) {
      ++totalDiffs;
      std::fprintf(stderr, "DIFF activeTier != detectedHardwareTier when uncapped\n");
    }
    cell_simd::setTierCap(cell_simd::Tier::Scalar);
    if (cell_simd::activeTier() != cell_simd::Tier::Scalar) {
      ++totalDiffs;
      std::fprintf(stderr, "DIFF activeTier failed to cap to scalar\n");
    }
    cell_simd::setTierCap(cell_simd::Tier::Avx512F);
#endif

    char hexBuf[32];
    std::snprintf(hexBuf, sizeof(hexBuf), "0x%016llx", (unsigned long long)combinedDigest);
    std::printf("PARITY_SUMMARY tier=%s DIFFS=%zu DIGEST=%s\n", currentTierName(), totalDiffs, hexBuf);
    if (!refDigestHex.empty() && refDigestHex != hexBuf) {
      std::fprintf(stderr, "FAIL: DIGEST mismatch got=%s expected=%s\n", hexBuf, refDigestHex.c_str());
      return 1;
    }
    if (totalDiffs != 0) return 1;
  }

  if (doBench) {
    return runBench(tierArg, reps);
  }
  return 0;
}
