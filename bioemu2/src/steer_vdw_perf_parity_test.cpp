// Standalone 0-ULP bit-exact parity and warm ABBA benchmark test for bioemu2/src/steer.h
// SIMD vectorization (SpatialWorkspace::buildAndQueryChannels, VerletChannel/evalVdwPairList,
// and rigidAlignInto).
//
// Build and run (from repository root):
//   g++ -O3 -std=c++20 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -pthread bioemu2/src/steer_vdw_perf_parity_test.cpp -o /tmp/steer_vdw_perf_parity_test
//   /tmp/steer_vdw_perf_parity_test
//   /tmp/steer_vdw_perf_parity_test --ref-digest <hex>
//   /tmp/steer_vdw_perf_parity_test --bench 2048
//   /tmp/steer_vdw_perf_parity_test --bench 6000
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "steer.h"

namespace {

constexpr uint64_t FNV_OFFSET = 14695981039346656037ULL;
constexpr uint64_t FNV_PRIME = 1099511628211ULL;

inline void mixBytes(uint64_t& h, const void* p, size_t n) {
  const auto* b = reinterpret_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= FNV_PRIME;
  }
}

template <typename T>
inline void mixPod(uint64_t& h, const T& v) {
  mixBytes(h, &v, sizeof(T));
}

inline void mixDoubleExact(uint64_t& h, double v) {
  uint64_t bits = 0;
  if (std::isnan(v)) bits = 0x7ff8000000000000ULL;
  else std::memcpy(&bits, &v, sizeof(bits));
  mixPod(h, bits);
}

inline void mixVecDouble(uint64_t& h, const std::vector<double>& v) {
  mixPod(h, v.size());
  for (double x : v) mixDoubleExact(h, x);
}

inline void mixRawPairs(uint64_t& h, const std::vector<be2steer::detail::RawPair>& v) {
  mixPod(h, v.size());
  for (const auto& p : v) {
    mixPod(h, p.a);
    mixPod(h, p.b);
  }
}

// Pure integer PRNG (splitmix64) -> exact dyadic doubles so dataset generation is
// 100% invariant across compiler flags, stdlib versions, and libm implementations.
struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t nextU64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  // Exact dyadic double in [0, 1)
  double nextUnit() {
    return (double)(nextU64() >> 11) * (1.0 / 9007199254740992.0);
  }
  double nextRange(double lo, double hi) {
    return lo + (hi - lo) * nextUnit();
  }
};

struct System {
  be2steer::Tables t;
  std::vector<double> coords;
  std::vector<double> target;
  std::vector<double> weights;
  std::vector<int> unionAtoms;
  std::vector<int> interAtoms;
  std::vector<int> polyAtoms;
};

System makeSystem(int nAtoms, int nChains, uint64_t seed, double spacingScale = 1.0, bool hugeBbox = false) {
  System s;
  s.t.nPad = nAtoms;
  s.t.pad.assign(nAtoms, 1);
  s.t.chain.assign(nAtoms, 0);
  s.t.radius.assign(nAtoms, 1.7);
  s.t.interMask.assign(nAtoms, 0);
  s.t.polyMask.assign(nAtoms, 0);
  s.t.chainSizes.assign(std::max(1, nChains), 0);
  s.t.interEx.resize(nAtoms);
  s.t.polyEx.resize(nAtoms);
  s.coords.resize((size_t)nAtoms * 3, 0.0);
  s.target.resize((size_t)nAtoms * 3, 0.0);
  s.weights.assign(nAtoms, 1.0);

  SplitMix64 rng(seed);
  const int nc = std::max(1, nChains);
  int gridN = 2;
  while (gridN * gridN * gridN < nAtoms) ++gridN;
  const double step = 2.4 * spacingScale;

  for (int a = 0; a < nAtoms; ++a) {
    const int ch = (a * nc) / std::max(1, nAtoms);
    s.t.chain[a] = ch;
    s.t.chainSizes[ch] += 1;
    s.t.radius[a] = rng.nextRange(1.45, 1.95);

    const bool isInter = (a % 11) != 0;
    const bool isPoly = (ch < std::max(1, nc - 1)) || ((a % 5) != 0);
    s.t.interMask[a] = isInter ? 1 : 0;
    s.t.polyMask[a] = isPoly ? 1 : 0;
    if (isInter) s.interAtoms.push_back(a);
    if (isPoly) s.polyAtoms.push_back(a);
    if (isInter || isPoly) s.unionAtoms.push_back(a);

    const int gx = a % gridN;
    const int gy = (a / gridN) % gridN;
    const int gz = a / (gridN * gridN);
    const double x = (double)gx * step + rng.nextRange(-0.45, 0.45);
    const double y = (double)gy * step + rng.nextRange(-0.45, 0.45);
    const double z = (double)gz * step + rng.nextRange(-0.45, 0.45);
    s.coords[a * 3 + 0] = x;
    s.coords[a * 3 + 1] = y;
    s.coords[a * 3 + 2] = z;

    s.target[a * 3 + 0] = 0.8 * x - 0.6 * y + 2.5 + rng.nextRange(-0.35, 0.35);
    s.target[a * 3 + 1] = 0.6 * x + 0.8 * y - 1.2 + rng.nextRange(-0.35, 0.35);
    s.target[a * 3 + 2] = z + 0.7 + rng.nextRange(-0.35, 0.35);
    if ((a % 19) == 0) s.weights[a] = 0.0;

    for (int d = 1; d <= 2 && a + d < nAtoms; ++d) {
      if (s.t.chain[a + d] == ch) s.t.polyEx[a].push_back(a + d);
    }
  }

  // Force Tier-2 open-addressed hash grid by putting one distant atom at > 2000 A
  if (hugeBbox && nAtoms >= 4) {
    s.coords[(nAtoms - 1) * 3 + 0] = 12000.0;
    s.coords[(nAtoms - 1) * 3 + 1] = -9500.0;
    s.coords[(nAtoms - 1) * 3 + 2] = 7300.0;
  }

  // Inject exact signed-zero and boundary cases on small/medium systems
  if (nAtoms >= 12 && !hugeBbox) {
    s.coords[0] = -0.0;
    s.coords[1] = 0.0;
    s.coords[2] = -0.0;
    const double sScale = 1.0 - 0.225;
    const double minD = (s.t.radius[2] + s.t.radius[3]) * sScale;
    s.coords[6] = 10.0; s.coords[7] = 10.0; s.coords[8] = 10.0;
    s.coords[9] = 10.0 + minD; s.coords[10] = 10.0; s.coords[11] = 10.0;
  }
  return s;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("fp-contract=off")))
#else
__attribute__((noinline))
#endif
void runScalarRigidAlignRef(const std::vector<double>& x, const std::vector<double>& target,
                            const std::vector<double>& weights, std::vector<double>& out) {
#if defined(__clang__)
#  pragma clang fp contract(off)
#endif
  const int atoms = (int)weights.size();
  double total = 0, centre[3] = {0, 0, 0}, centreTarget[3] = {0, 0, 0};
  for (int atom = 0; atom < atoms; ++atom) {
    const double w = weights[atom];
    total += w;
    for (int axis = 0; axis < 3; ++axis) {
      centre[axis] += w * x[atom * 3 + axis];
      centreTarget[axis] += w * target[atom * 3 + axis];
    }
  }
  const double by = 1 / std::max(total, 1e-8);
  for (int axis = 0; axis < 3; ++axis) { centre[axis] *= by; centreTarget[axis] *= by; }
  double h[9] = {0};
  const double cx = centre[0], cy = centre[1], cz = centre[2];
  const double ctx = centreTarget[0], cty = centreTarget[1], ctz = centreTarget[2];
  for (int atom = 0; atom < atoms; ++atom) {
    const double w = weights[atom];
    if (w == 0) continue;
    const int a3 = atom * 3;
    const double dx = x[a3] - cx, dy = x[a3 + 1] - cy, dz = x[a3 + 2] - cz;
    const double wtx = w * (target[a3] - ctx);
    const double wty = w * (target[a3 + 1] - cty);
    const double wtz = w * (target[a3 + 2] - ctz);
    h[0] += wtx * dx; h[1] += wtx * dy; h[2] += wtx * dz;
    h[3] += wty * dx; h[4] += wty * dy; h[5] += wty * dz;
    h[6] += wtz * dx; h[7] += wtz * dy; h[8] += wtz * dz;
  }
  double hth[9];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    double sum = 0;
    for (int k = 0; k < 3; ++k) sum += h[k * 3 + i] * h[k * 3 + j];
    hth[i * 3 + j] = sum;
  }
  double values[3], vectors[9];
  be2steer::symmetricEigen(hth, values, vectors);
  int order[3] = {0, 1, 2};
  std::stable_sort(order, order + 3, [&](int a, int b) { return values[b] - values[a] < 0; });
  double vv[9] = {0}, uu[9] = {0}, sigmas[3];
  for (int column = 0; column < 3; ++column) {
    const int from = order[column];
    for (int row = 0; row < 3; ++row) vv[row * 3 + column] = vectors[row * 3 + from];
    sigmas[column] = std::sqrt(std::max(values[from], 0.0));
  }
  const double floor = 1e-12 * std::fabs(values[order[0]] != 0 ? values[order[0]] : 1);
  int good[3], nGood = 0;
  for (int column = 0; column < 3; ++column) {
    if (values[order[column]] <= floor) { sigmas[column] = 0; continue; }
    for (int row = 0; row < 3; ++row) {
      double sum = 0;
      for (int k = 0; k < 3; ++k) sum += h[row * 3 + k] * vv[k * 3 + column];
      uu[row * 3 + column] = sum / sigmas[column];
    }
    const double length = lf::jsmath::hypot({uu[column], uu[3 + column], uu[6 + column]});
    if (std::fabs(length - 1) > 1e-6) { uu[column] = uu[3 + column] = uu[6 + column] = 0; sigmas[column] = 0; }
    else good[nGood++] = column;
  }
  for (int column = 0; column < 3; ++column) {
    bool isGood = false;
    for (int g = 0; g < nGood; ++g) if (good[g] == column) isGood = true;
    if (isGood) continue;
    double best[3] = {0, 0, 0}, bestLength = -1;
    const double seeds[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (auto& seed : seeds) {
      double w[3] = {seed[0], seed[1], seed[2]};
      for (int g = 0; g < nGood; ++g) {
        const int k = good[g];
        const double d = w[0] * uu[k] + w[1] * uu[3 + k] + w[2] * uu[6 + k];
        w[0] -= d * uu[k]; w[1] -= d * uu[3 + k]; w[2] -= d * uu[6 + k];
      }
      const double length = lf::jsmath::hypot({w[0], w[1], w[2]});
      if (length > bestLength) { bestLength = length; std::memcpy(best, w, sizeof w); }
    }
    for (int row = 0; row < 3; ++row) uu[row * 3 + column] = best[row] / bestLength;
    good[nGood++] = column;
  }
  double uvt[9];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    double sum = 0;
    for (int k = 0; k < 3; ++k) sum += uu[i * 3 + k] * vv[j * 3 + k];
    uvt[i * 3 + j] = sum;
  }
  const double determinant = uvt[0] * (uvt[4] * uvt[8] - uvt[5] * uvt[7]) - uvt[1] * (uvt[3] * uvt[8] - uvt[5] * uvt[6])
                             + uvt[2] * (uvt[3] * uvt[7] - uvt[4] * uvt[6]);
  const double sign = determinant < 0 ? -1 : 1;
  double r[9];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    double sum = 0;
    for (int k = 0; k < 3; ++k) sum += uu[i * 3 + k] * (k == 2 ? sign : 1) * vv[j * 3 + k];
    r[i * 3 + j] = sum;
  }
  out.resize(x.size());
  if (x.size() > (size_t)atoms * 3) std::fill(out.begin() + (size_t)atoms * 3, out.end(), 0.0);
  for (int atom = 0; atom < atoms; ++atom) {
    const double dx = x[atom * 3] - centre[0], dy = x[atom * 3 + 1] - centre[1], dz = x[atom * 3 + 2] - centre[2];
    out[atom * 3] = be2steer::fr((((0.0 + dx * r[0]) + dy * r[1]) + dz * r[2]) + centreTarget[0]);
    out[atom * 3 + 1] = be2steer::fr((((0.0 + dx * r[3]) + dy * r[4]) + dz * r[5]) + centreTarget[1]);
    out[atom * 3 + 2] = be2steer::fr((((0.0 + dx * r[6]) + dy * r[7]) + dz * r[8]) + centreTarget[2]);
  }
}

bool vecBitEqual(const std::vector<double>& a, const std::vector<double>& b, size_t* badIdx = nullptr) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    if (std::memcmp(&a[i], &b[i], sizeof(double)) != 0) {
      if (badIdx) *badIdx = i;
      return false;
    }
  }
  return true;
}

struct TestSuite {
  std::vector<System> smallSystems;
  System nanSystem;
  System largeSystem;
};

TestSuite buildTestSuite() {
  TestSuite ts;
  const int sizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 63, 64, 65, 257};
  for (int idx = 0; idx < (int)(sizeof(sizes) / sizeof(sizes[0])); ++idx) {
    const int n = sizes[idx];
    const bool huge = (idx % 3 == 2) && (n >= 8);
    ts.smallSystems.push_back(makeSystem(n, (idx % 4) + 1, 1000ULL + (uint64_t)idx * 97ULL, 0.72, huge));
  }
  ts.nanSystem = makeSystem(32, 2, 7777ULL, 0.65, false);
  ts.largeSystem = makeSystem(2048, 4, 202605ULL, 0.75, false);
  return ts;
}

// Execute one full parity pass under the currently active IEEE rounding mode.
// Marked noinline so GCC never hoists FP computations across std::fesetround().
__attribute__((noinline))
uint64_t runParitySuiteOneRoundMode(const TestSuite& ts, int& diffs) {
  uint64_t h = FNV_OFFSET;
  be2steer::detail::SpatialWorkspace ws;

  const double sScale = 1.0 - 0.225;
  const double skin = 1.15;
  const double maxR = 1.95;
  const double cut = (maxR + maxR) * sScale + skin + 1e-6;

  // 1. Various atom counts including tail sizes (0..17, 63..65, 257) + Tier-1 dense & Tier-2 hash
  for (const System& sys : ts.smallSystems) {
    const int n = sys.t.nPad;
    if (n >= 2) {
      const double avg = ws.buildAndQueryChannels(
          sys.coords.data(), sys.unionAtoms, sys.t.chain, sys.t.radius,
          sys.t.interMask, sys.t.polyMask,
          true, sScale, skin, true, sScale, skin, cut);
      mixDoubleExact(h, avg);
      mixRawPairs(h, ws.rawInter);
      mixRawPairs(h, ws.rawIntra);

      ws.canonicalizeAndFilter(sys.t.nPad, ws.rawInter, sys.t.interEx, sys.t.radius, sScale, ws.vInter.pairs);
      ws.canonicalizeAndFilter(sys.t.nPad, ws.rawIntra, sys.t.polyEx, sys.t.radius, sScale, ws.vIntra.pairs);

      std::vector<double> gInter(sys.coords.size(), 0.0), gIntra(sys.coords.size(), 0.0);
      const double eInter = be2steer::detail::SpatialWorkspace::evalVdwPairList(
          sys.coords.data(), ws.vInter.pairs, gInter.data(), 1.25);
      const double eIntra = be2steer::detail::SpatialWorkspace::evalVdwPairList(
          sys.coords.data(), ws.vIntra.pairs, gIntra.data(), 0.85);
      mixDoubleExact(h, eInter);
      mixDoubleExact(h, eIntra);
      mixVecDouble(h, gInter);
      mixVecDouble(h, gIntra);

      const double eInterNoG = be2steer::detail::SpatialWorkspace::evalVdwPairList(
          sys.coords.data(), ws.vInter.pairs, nullptr, 0.0);
      const double eIntraNoG = be2steer::detail::SpatialWorkspace::evalVdwPairList(
          sys.coords.data(), ws.vIntra.pairs, nullptr, 0.0);
      mixDoubleExact(h, eInterNoG);
      mixDoubleExact(h, eIntraNoG);
      if (std::memcmp(&eInter, &eInterNoG, 8) != 0 || std::memcmp(&eIntra, &eIntraNoG, 8) != 0) ++diffs;

      std::vector<double> gDirectInter(sys.coords.size(), 0.0), gDirectIntra(sys.coords.size(), 0.0);
      const double eDirInter = ws.canonicalizeAndEval(
          sys.t.nPad, ws.rawInter, sys.t.interEx, sys.t.radius, sScale, sys.coords.data(), gDirectInter.data(), 1.25);
      const double eDirIntra = ws.canonicalizeAndEval(
          sys.t.nPad, ws.rawIntra, sys.t.polyEx, sys.t.radius, sScale, sys.coords.data(), gDirectIntra.data(), 0.85);
      if (std::memcmp(&eInter, &eDirInter, 8) != 0 || !vecBitEqual(gInter, gDirectInter)) ++diffs;
      if (std::memcmp(&eIntra, &eDirIntra, 8) != 0 || !vecBitEqual(gIntra, gDirectIntra)) ++diffs;

      // Single-channel Intra-only and Inter-only buildAndQueryChannels
      ws.buildAndQueryChannels(
          sys.coords.data(), sys.polyAtoms, sys.t.chain, sys.t.radius,
          sys.t.interMask, sys.t.polyMask,
          false, sScale, 0.0, true, sScale, 0.0, (maxR + maxR) * sScale + 1e-6);
      mixRawPairs(h, ws.rawIntra);

      ws.buildAndQueryChannels(
          sys.coords.data(), sys.interAtoms, sys.t.chain, sys.t.radius,
          sys.t.interMask, sys.t.polyMask,
          true, sScale, 0.0, false, sScale, 0.0, (maxR + maxR) * sScale + 1e-6);
      mixRawPairs(h, ws.rawInter);

      // Non-uniform scale dual-channel fallback
      ws.buildAndQueryChannels(
          sys.coords.data(), sys.unionAtoms, sys.t.chain, sys.t.radius,
          sys.t.interMask, sys.t.polyMask,
          true, 0.80, 0.5, true, 0.72, 0.9, (maxR + maxR) * 0.80 + 0.9 + 1e-6);
      mixRawPairs(h, ws.rawInter);
      mixRawPairs(h, ws.rawIntra);
    }

    // rigidAlignInto (including tail padding > atoms*3 AND in-place aliasing x == out)
    if (n >= 1) {
      std::vector<double> xPad = sys.coords;
      xPad.push_back(42.0);
      xPad.push_back(-7.0);
      std::vector<double> outSimd, outRef;
      be2steer::rigidAlignInto(xPad, sys.target, sys.weights, outSimd);
      runScalarRigidAlignRef(xPad, sys.target, sys.weights, outRef);
      if (!vecBitEqual(outSimd, outRef)) ++diffs;
      mixVecDouble(h, outSimd);

      std::vector<double> xInPlace = xPad;
      be2steer::rigidAlignInto(xInPlace, sys.target, sys.weights, xInPlace);
      if (!vecBitEqual(xInPlace, outRef)) ++diffs;
      mixVecDouble(h, xInPlace);
    }
  }

  // 2. NaN propagation inside evalVdwPairList
  {
    const System& sys = ts.nanSystem;
    ws.buildAndQueryChannels(
        sys.coords.data(), sys.unionAtoms, sys.t.chain, sys.t.radius,
        sys.t.interMask, sys.t.polyMask,
        true, sScale, 1.5, true, sScale, 1.5, 6.0);
    ws.canonicalizeAndFilter(sys.t.nPad, ws.rawIntra, sys.t.polyEx, sys.t.radius, sScale, ws.vIntra.pairs);
    if (!ws.vIntra.pairs.empty()) {
      std::vector<double> cNan = sys.coords;
      cNan[0] = std::numeric_limits<double>::quiet_NaN();
      std::vector<double> gNan(cNan.size(), 0.0);
      const double eNan = be2steer::detail::SpatialWorkspace::evalVdwPairList(
          cNan.data(), ws.vIntra.pairs, gNan.data(), 1.0);
      const int isNan = std::isnan(eNan) ? 1 : 0;
      mixPod(h, isNan);
      std::vector<double> gNanRef(cNan.size(), 0.0);
      const double eNanRef = ws.canonicalizeAndEval(
          sys.t.nPad, ws.rawIntra, sys.t.polyEx, sys.t.radius, sScale, cNan.data(), gNanRef.data(), 1.0);
      if (std::isnan(eNan) != std::isnan(eNanRef)) ++diffs;
    }
  }

  // 3. Large realistic system (N=2048, 4 chains): dual VDW + Verlet eval + rigidAlignInto
  {
    const System& sys = ts.largeSystem;
    ws.buildAndQueryChannels(
        sys.coords.data(), sys.unionAtoms, sys.t.chain, sys.t.radius,
        sys.t.interMask, sys.t.polyMask,
        true, sScale, skin, true, sScale, skin, cut);
    mixRawPairs(h, ws.rawInter);
    mixRawPairs(h, ws.rawIntra);

    ws.canonicalizeAndFilter(sys.t.nPad, ws.rawInter, sys.t.interEx, sys.t.radius, sScale, ws.vInter.pairs);
    ws.canonicalizeAndFilter(sys.t.nPad, ws.rawIntra, sys.t.polyEx, sys.t.radius, sScale, ws.vIntra.pairs);

    std::vector<double> g1(sys.coords.size(), 0.0), g2(sys.coords.size(), 0.0);
    const double e1 = be2steer::detail::SpatialWorkspace::evalVdwPairList(
        sys.coords.data(), ws.vInter.pairs, g1.data(), 1.0);
    const double e2 = be2steer::detail::SpatialWorkspace::evalVdwPairList(
        sys.coords.data(), ws.vIntra.pairs, g2.data(), 1.0);
    mixDoubleExact(h, e1);
    mixDoubleExact(h, e2);
    mixVecDouble(h, g1);
    mixVecDouble(h, g2);

    std::vector<double> aligned, alignedRef;
    be2steer::rigidAlignInto(sys.coords, sys.target, sys.weights, aligned);
    runScalarRigidAlignRef(sys.coords, sys.target, sys.weights, alignedRef);
    if (!vecBitEqual(aligned, alignedRef)) ++diffs;
    mixVecDouble(h, aligned);
  }

  return h;
}

void runBenchmark(int nAtoms) {
  System sys = makeSystem(nAtoms, 4, 9001ULL + (uint64_t)nAtoms, 0.78, false);
  be2steer::detail::SpatialWorkspace ws;
  const double sScale = 0.775;
  const double skin = 1.15;
  const double cut = 2.0 * 1.95 * sScale + skin + 1e-6;

  ws.buildAndQueryChannels(
      sys.coords.data(), sys.unionAtoms, sys.t.chain, sys.t.radius,
      sys.t.interMask, sys.t.polyMask,
      true, sScale, skin, true, sScale, skin, cut);
  ws.canonicalizeAndFilter(sys.t.nPad, ws.rawInter, sys.t.interEx, sys.t.radius, sScale, ws.vInter.pairs);
  ws.canonicalizeAndFilter(sys.t.nPad, ws.rawIntra, sys.t.polyEx, sys.t.radius, sScale, ws.vIntra.pairs);

  std::vector<double> grad(sys.coords.size(), 0.0);
  std::vector<double> aligned(sys.coords.size(), 0.0);

  const int itersQuery = (nAtoms <= 2500) ? 40 : 16;
  const int itersEval = (nAtoms <= 2500) ? 120 : 48;
  const int itersAlign = (nAtoms <= 2500) ? 400 : 160;
  const int itersStep = (nAtoms <= 2500) ? 30 : 12;

  double sink = 0.0;
  for (int w = 0; w < 5; ++w) {
    sink += ws.buildAndQueryChannels(
        sys.coords.data(), sys.unionAtoms, sys.t.chain, sys.t.radius,
        sys.t.interMask, sys.t.polyMask,
        true, sScale, skin, true, sScale, skin, cut);
    sink += be2steer::detail::SpatialWorkspace::evalVdwPairList(
        sys.coords.data(), ws.vInter.pairs, grad.data(), 1.0);
    sink += be2steer::detail::SpatialWorkspace::evalVdwPairList(
        sys.coords.data(), ws.vIntra.pairs, grad.data(), 1.0);
    be2steer::rigidAlignInto(sys.coords, sys.target, sys.weights, aligned);
    sink += aligned[0];
  }

  auto nowMs = [](auto t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < itersQuery; ++i) {
    sink += ws.buildAndQueryChannels(
        sys.coords.data(), sys.unionAtoms, sys.t.chain, sys.t.radius,
        sys.t.interMask, sys.t.polyMask,
        true, sScale, skin, true, sScale, skin, cut);
  }
  const double msQuery = nowMs(t0) / (double)itersQuery;

  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < itersEval; ++i) {
    std::fill(grad.begin(), grad.end(), 0.0);
    sink += be2steer::detail::SpatialWorkspace::evalVdwPairList(
        sys.coords.data(), ws.vInter.pairs, grad.data(), 1.0);
    sink += be2steer::detail::SpatialWorkspace::evalVdwPairList(
        sys.coords.data(), ws.vIntra.pairs, grad.data(), 1.0);
  }
  const double msEval = nowMs(t0) / (double)itersEval;

  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < itersAlign; ++i) {
    be2steer::rigidAlignInto(sys.coords, sys.target, sys.weights, aligned);
    sink += aligned[i % aligned.size()];
  }
  const double msAlign = nowMs(t0) / (double)itersAlign;

  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < itersStep; ++i) {
    ws.buildAndQueryChannels(
        sys.coords.data(), sys.unionAtoms, sys.t.chain, sys.t.radius,
        sys.t.interMask, sys.t.polyMask,
        true, sScale, skin, true, sScale, skin, cut);
    ws.canonicalizeAndFilter(sys.t.nPad, ws.rawInter, sys.t.interEx, sys.t.radius, sScale, ws.vInter.pairs);
    ws.canonicalizeAndFilter(sys.t.nPad, ws.rawIntra, sys.t.polyEx, sys.t.radius, sScale, ws.vIntra.pairs);
    for (int sub = 0; sub < 4; ++sub) {
      std::fill(grad.begin(), grad.end(), 0.0);
      sink += be2steer::detail::SpatialWorkspace::evalVdwPairList(
          sys.coords.data(), ws.vInter.pairs, grad.data(), 1.0);
      sink += be2steer::detail::SpatialWorkspace::evalVdwPairList(
          sys.coords.data(), ws.vIntra.pairs, grad.data(), 1.0);
    }
    be2steer::rigidAlignInto(sys.coords, sys.target, sys.weights, aligned);
    sink += aligned[0];
  }
  const double msStep = nowMs(t0) / (double)itersStep;

  std::printf("BENCH N=%d interPairs=%zu intraPairs=%zu query_ms=%.4f eval_ms=%.4f align_ms=%.4f step_ms=%.4f sink=%.6g\n",
              nAtoms, ws.vInter.pairs.size(), ws.vIntra.pairs.size(), msQuery, msEval, msAlign, msStep, sink);
}

}  // namespace

int main(int argc, char** argv) {
  bool dumpDigest = false;
  bool hasRef = false;
  uint64_t refDigest = 0;
  int benchN = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--dump-digest") {
      dumpDigest = true;
    } else if (arg == "--ref-digest" && i + 1 < argc) {
      hasRef = true;
      refDigest = std::strtoull(argv[++i], nullptr, 16);
    } else if (arg == "--bench" && i + 1 < argc) {
      benchN = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  if (benchN > 0) {
    runBenchmark(benchN);
    return 0;
  }

  const TestSuite ts = buildTestSuite();
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* modeNames[4] = {"FE_TONEAREST", "FE_UPWARD", "FE_DOWNWARD", "FE_TOWARDZERO"};
  int totalDiffs = 0;
  uint64_t combined = FNV_OFFSET;

  for (int m = 0; m < 4; ++m) {
    if (std::fesetround(modes[m]) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", modeNames[m]);
      return 1;
    }
    int modeDiffs = 0;
    const uint64_t mh = runParitySuiteOneRoundMode(ts, modeDiffs);
    std::fesetround(FE_TONEAREST);
    totalDiffs += modeDiffs;
    mixPod(combined, mh);
    if (dumpDigest) {
      std::printf("MODE %s DIGEST=0x%016llx DIFFS=%d\n", modeNames[m], (unsigned long long)mh, modeDiffs);
    }
  }

  std::printf("SUMMARY COMBINED_DIGEST=0x%016llx DIFFS=%d\n", (unsigned long long)combined, totalDiffs);
  if (totalDiffs != 0) {
    std::fprintf(stderr, "FAIL: internal scalar-oracle DIFFS=%d\n", totalDiffs);
    return 1;
  }
  if (hasRef && combined != refDigest) {
    std::fprintf(stderr, "FAIL: digest mismatch got=0x%016llx expected=0x%016llx\n",
                 (unsigned long long)combined, (unsigned long long)refDigest);
    return 1;
  }
  return 0;
}
