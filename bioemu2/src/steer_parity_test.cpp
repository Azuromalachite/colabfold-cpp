// Standalone bit-exact parity and edge-case regression test for bioemu2/src/steer.h
// (nearPairs, energy, energies, rigidAlign, steeredSample, fkcSample, and #148/#167 safety guards).
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread bioemu2/src/steer_parity_test.cpp -o /tmp/steer_dbg && /tmp/steer_dbg
//   g++ -O3 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -pthread bioemu2/src/steer_parity_test.cpp -o /tmp/steer_opt && /tmp/steer_opt
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "steer.h"

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static bool bitEqual(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}

static void requireVecBitEqual(const std::vector<double>& a, const std::vector<double>& b, const char* label) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL size mismatch at %s: %zu vs %zu\n", label, a.size(), b.size());
    std::exit(1);
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (!bitEqual(a[i], b[i])) {
      uint64_t ua = 0, ub = 0;
      std::memcpy(&ua, &a[i], 8);
      std::memcpy(&ub, &b[i], 8);
      std::fprintf(stderr, "FAIL bit mismatch at %s[%zu]: %.17g (0x%016llx) vs %.17g (0x%016llx)\n",
                   label, i, a[i], (unsigned long long)ua, b[i], (unsigned long long)ub);
      std::exit(1);
    }
  }
}

static void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = (const uint8_t*)p;
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
}
template <typename T>
static void mixVal(uint64_t& h, const T& v) { fnvMix(h, &v, sizeof(T)); }
static void mixDouble(uint64_t& h, double v) {
  uint64_t bits = 0;
  if (std::isnan(v)) bits = 0x7ff8000000000000ULL;
  else std::memcpy(&bits, &v, 8);
  mixVal(h, bits);
}
static void mixVec(uint64_t& h, const std::vector<double>& v) {
  mixVal(h, v.size());
  for (double x : v) mixDouble(h, x);
}
static void mixParticles(uint64_t& h, const be2steer::Particles& P) {
  mixVal(h, P.size());
  for (const auto& v : P) mixVec(h, v);
}

static be2steer::Tables makeTopology(int nRes, int nLigAtoms, int nChains, std::vector<double>& refCoords) {
  const int atomsPerRes = 8;
  const int nPoly = nRes * atomsPerRes;
  const int nReal = nPoly + nLigAtoms;
  const int nPad = ((nReal + 31) / 32) * 32;
  be2steer::Tables t;
  t.nPad = nPad;
  t.pad.assign(nPad, 0);
  t.chain.assign(nPad, 0);
  t.radius.assign(nPad, 1.7);
  t.interMask.assign(nPad, 0);
  t.polyMask.assign(nPad, 0);
  refCoords.assign((size_t)nPad * 3, 0.0);

  const int polyChains = std::max(1, nChains);
  t.chainSizes.assign(polyChains + (nLigAtoms > 0 ? 1 : 0), 0);
  for (int r = 0; r < nRes; ++r) {
    const int ch = (r * polyChains) / nRes;
    t.chainSizes[ch] += atomsPerRes;
    const int lr = r - (ch * nRes) / polyChains;
    const double theta = lr * 0.45;
    const double rad = 8.0 + 18.0 * std::cbrt((double)(lr + 1) / std::max(1, nRes / polyChains));
    const double cx = rad * std::cos(theta) + (ch - 0.5 * (polyChains - 1)) * 20.0;
    const double cy = rad * std::sin(theta);
    const double cz = ((lr % 25) - 12.0) * 1.6;
    for (int k = 0; k < atomsPerRes; ++k) {
      const int a = r * atomsPerRes + k;
      t.pad[a] = 1;
      t.chain[a] = ch;
      t.radius[a] = (k == 0 || k == 3) ? 1.55 : (k == 7 ? 1.80 : 1.70);
      t.interMask[a] = 1;
      t.polyMask[a] = 1;
      refCoords[a * 3 + 0] = cx + (k % 3) * 1.45;
      refCoords[a * 3 + 1] = cy + ((k / 3) % 3) * 1.35;
      refCoords[a * 3 + 2] = cz + ((k & 1) ? 0.6 : -0.6);
    }
    const int base = r * atomsPerRes;
    for (int k = 0; k + 1 < atomsPerRes; ++k) {
      t.bondI.push_back(base + k); t.bondJ.push_back(base + k + 1);
      t.bondRef.push_back(1.48); t.bondRef.push_back(1.48); t.bondRef.push_back(0.02);
      t.polyKeys.insert((long long)(base + k) * nPad + (base + k + 1));
    }
    for (int k = 0; k + 2 < atomsPerRes; ++k) {
      t.angleI.push_back(base + k); t.angleJ.push_back(base + k + 2); t.angleC.push_back(base + k + 1);
      t.angleRef.push_back(112.0); t.angleRef.push_back(112.0); t.angleRef.push_back(2.0);
      t.polyKeys.insert((long long)(base + k) * nPad + (base + k + 2));
    }
    if (r + 1 < nRes && (((r + 1) * polyChains) / nRes == ch)) {
      const int nBase = (r + 1) * atomsPerRes;
      t.bondI.push_back(base + 2); t.bondJ.push_back(nBase);
      t.bondRef.push_back(1.33); t.bondRef.push_back(1.33); t.bondRef.push_back(0.02);
      t.polyKeys.insert((long long)(base + 2) * nPad + nBase);
      for (int p = 0; p < 3; ++p) {
        t.clashI.push_back(base + p); t.clashJ.push_back(nBase + p + 1);
        t.polyKeys.insert((long long)(base + p) * nPad + (nBase + p + 1));
      }
    }
  }
  if (polyChains >= 2) {
    for (int a = 0; a < polyChains; ++a)
      for (int b = a + 1; b < polyChains; ++b) { t.symA.push_back(a); t.symB.push_back(b); }
    t.interKeys.insert((long long)5 * nPad + (nPoly / 2 + 5));
  }
  if (nLigAtoms > 0) {
    const int ligCh = polyChains;
    t.chainSizes[ligCh] = nLigAtoms;
    for (int k = 0; k < nLigAtoms; ++k) {
      const int a = nPoly + k;
      t.pad[a] = 1; t.chain[a] = ligCh; t.radius[a] = 1.70; t.interMask[a] = 1; t.polyMask[a] = 0;
      refCoords[a * 3 + 0] = (k % 6) * 1.4; refCoords[a * 3 + 1] = (k / 6) * 1.4; refCoords[a * 3 + 2] = 0.0;
    }
    for (int i = 0; i < nLigAtoms; ++i)
      for (int j = i + 1; j < nLigAtoms; ++j) {
        t.rbI.push_back(nPoly + i); t.rbJ.push_back(nPoly + j);
        const bool b = (j == i + 1), ang = (j == i + 2);
        t.rbBond.push_back(b ? 1 : 0); t.rbAngle.push_back(ang ? 1 : 0);
        t.rbLower.push_back(b ? 1.35 : (ang ? 2.2 : 2.8));
        t.rbUpper.push_back(b ? 1.55 : (ang ? 2.7 : 15.0));
      }
    for (int i = 0; i + 4 < nLigAtoms; i += 2) {
      t.chiral.push_back({nPoly + i, nPoly + i + 1, nPoly + i + 2, nPoly + i + 3});
      t.chiralOri.push_back((i & 2) ? 1 : 0);
    }
    for (int i = 0; i + 4 < nLigAtoms; i += 5) {
      t.stereo.push_back({nPoly + i, nPoly + i + 1, nPoly + i + 2, nPoly + i + 3});
      t.stereoOri.push_back((i & 1) ? 1 : 0);
    }
    for (int i = 0; i + 6 < nLigAtoms; i += 6) {
      t.planar.push_back({nPoly + i, nPoly + i + 1, nPoly + i + 2, nPoly + i + 3, nPoly + i + 4, nPoly + i + 5});
    }
  }
  return t;
}

static std::vector<be2steer::Spec> makeCustomSpecs() {
  using P = be2steer::Param;
  auto spec = [](std::string kind, std::map<std::string, P> p, double tol = std::numeric_limits<double>::quiet_NaN()) {
    be2steer::Spec s; s.kind = kind; s.params = p; s.sigmaTolerance = tol; return s;
  };
  return {
      spec("InterChainVDWOverlapPotential", {{"guidance_interval", P::constant(3)}, {"guidance_weight", P::constant(0.1)},
                                             {"resampling_weight", P::constant(0.05)}, {"buffer", P::constant(0.2)}}),
      spec("InterChainVDWOverlapPotential", {{"guidance_interval", P::constant(5)}, {"guidance_weight", P::constant(0.05)},
                                             {"resampling_weight", P::constant(0.02)}, {"buffer", P::constant(0.3)}}),
      spec("IntraChainVDWOverlapPotential", {{"guidance_interval", P::constant(3)}, {"guidance_weight", P::constant(0.1)},
                                             {"resampling_weight", P::constant(0.05)}, {"buffer", P::constant(0.225)}}),
      spec("BondLengthPotential", {{"guidance_interval", P::constant(1)}, {"guidance_weight", P::constant(0.05)},
                                   {"resampling_weight", P::constant(0.1)}}, 5.0),
      spec("BondLengthPotential", {{"guidance_interval", P::constant(4)}, {"guidance_weight", P::constant(0.02)},
                                   {"resampling_weight", P::constant(0.1)}}, 10.0),
      spec("BondAnglePotential", {{"guidance_interval", P::constant(3)}, {"guidance_weight", P::constant(0.05)},
                                  {"resampling_weight", P::constant(0.1)}}, 8.0),
      spec("PolymerLocalClashPotential", {{"guidance_interval", P::constant(2)}, {"guidance_weight", P::constant(0.1)},
                                          {"resampling_weight", P::constant(0.1)}, {"minimum_distance", P::constant(2.2)}}),
      spec("PoseBustersPotential", {{"guidance_interval", P::constant(1)}, {"guidance_weight", P::constant(0.08)},
                                    {"resampling_weight", P::constant(0.1)}, {"bond_buffer", P::constant(0.15)},
                                    {"angle_buffer", P::constant(0.15)}, {"clash_buffer", P::constant(0.10)}}),
      spec("ChiralAtomPotential", {{"guidance_interval", P::constant(2)}, {"guidance_weight", P::constant(0.15)},
                                   {"resampling_weight", P::constant(1.0)}, {"buffer", P::constant(0.52360)}}),
  };
}

static void testNearPairsAndEnergies() {
  std::vector<double> ref;
  auto t = makeTopology(40, 16, 2, ref);
  auto specs = be2steer::defaultSpecs();
  be2steer::hostTables(t, specs);

  // 1. nearPairs vs exact O(N^2) reference across compact, collapsed, expanded, astronomical.
  std::mt19937_64 rng(7);
  std::normal_distribution<double> Nd(0.0, 1.0);
  std::vector<std::vector<double>> cases;
  cases.push_back(ref);
  { auto v = ref; for (auto& x : v) x *= 0.25; cases.push_back(v); }
  { auto v = ref; for (auto& x : v) x += 40.0 * Nd(rng); cases.push_back(v); }
  { auto v = ref; v[0] = 1e18; v[3] = 1e18 + 1.0; cases.push_back(v); }

  const double reach = 2.79, reach2 = reach * reach;
  for (const auto& c : cases) {
    std::vector<std::pair<int, int>> brute, fast;
    for (int a = 0; a < t.nPad; ++a) {
      if (!t.interMask[a]) continue;
      for (int b = a + 1; b < t.nPad; ++b) {
        if (!t.interMask[b]) continue;
        const double d0 = c[a * 3] - c[b * 3], d1 = c[a * 3 + 1] - c[b * 3 + 1], d2 = c[a * 3 + 2] - c[b * 3 + 2];
        if (d0 * d0 + d1 * d1 + d2 * d2 < reach2) brute.push_back({a, b});
      }
    }
    be2steer::nearPairs(c.data(), t.interMask, t.nPad, reach, fast);
    check(brute == fast, "nearPairs must match brute-force O(N^2) pair list identically");
  }

  // 2. energies() fused path vs per-spec energy() bit-exactness across regimes & mixed weights.
  std::vector<std::vector<double>> frames = cases;
  {
    auto v = ref;
    v[0] = -0.0; v[1] = 0.0; v[2] = -0.0;
    v[3] = 0.0; v[4] = 0.0; v[5] = 0.0;
    frames.push_back(v);
  }
  const std::vector<double> ones(specs.size(), 1.0);
  const std::vector<double> wMix = {0.5, 0.0, -0.1, 0.2, 0.0, 0.1, 0.125, -0.05, 0.05, 0.05};
  for (const auto& c : frames) {
    for (double tNorm : {0.05, 0.35, 0.50, 0.90}) {
      const auto prm = be2steer::stepParameters(tNorm, specs);
      for (bool gradOnly : {false, true}) {
        const auto& w = gradOnly ? wMix : ones;
        std::vector<double> gFused(c.size(), 0.0), gSingle(c.size(), 0.0);
        const auto eFused = be2steer::energies(c.data(), t, prm, specs, gFused.data(), &w, gradOnly);
        std::vector<double> eSingle(specs.size(), 0.0);
        for (size_t i = 0; i < specs.size(); ++i) {
          if (gradOnly && w[i] == 0.0) continue;
          std::map<std::string, double> at;
          for (const auto& k : be2steer::paramNames()) at[k] = prm.buffers.at(k)[i];
          eSingle[i] = be2steer::energy(specs[i].kind, (int)i, c.data(), t, at, w[i] != 0.0 ? gSingle.data() : nullptr, w[i]);
        }
        requireVecBitEqual(eSingle, eFused, "energies_vs_energy");
        requireVecBitEqual(gSingle, gFused, "energies_grad_vs_energy");
      }
    }
  }

  // 3. Monomer Inter-VDW skip still throws on non-finite coordinate.
  {
    std::vector<double> mref;
    auto tm = makeTopology(20, 0, 1, mref);
    be2steer::hostTables(tm, specs);
    const auto prm = be2steer::stepParameters(0.3, specs);
    mref[17 * 3 + 1] = std::numeric_limits<double>::quiet_NaN();
    bool threw = false;
    try { (void)be2steer::energies(mref.data(), tm, prm, specs); }
    catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("non-finite VDW coordinate at atom 17") != std::string::npos;
    }
    check(threw, "monomer energies() must still throw on non-finite VDW coordinate");
  }
}

static void testSafetyGuards() {
  // centreAndRotate with all-zero mask must not divide 0/0 -> NaN.
  {
    const std::vector<double> x = {1.0, 2.0, 3.0,  4.0, 5.0, 6.0};
    const std::vector<double> mask = {0.0, 0.0};
    const std::array<double, 9> rot = {1, 0, 0,  0, 1, 0,  0, 0, 1};
    const std::array<double, 3> trans = {10.0, -5.0, 2.0};
    const auto out = be2steer::centreAndRotate(x, mask, rot, trans);
    check(out.size() == 6, "centreAndRotate zero mask size");
    for (double v : out) check(std::isfinite(v), "centreAndRotate zero mask finite");
    check(out[0] == 11.0 && out[1] == -3.0 && out[2] == 5.0, "centreAndRotate zero mask values");
  }

  // steeredSample prepParticle with all-zero mask must not produce NaN.
  {
    be2steer::Tables t;
    t.nPad = 2;
    t.pad = {1, 1};
    t.chain = {0, 0};
    t.chainSizes = {2};
    t.radius = {1.7, 1.7};
    t.interMask = {0, 0};
    t.polyMask = {0, 0};
    const std::vector<be2steer::Spec> specs;
    const std::vector<double> mask = {0.0, 0.0};
    be2steer::SteerSettings o;
    o.steps = 2;
    o.gdSteps = 0;
    o.resamplingInterval = 0;
    be2steer::Draws draws;
    draws.x0 = [] { return be2steer::Particles{{1.0, 2.0, 3.0,  4.0, 5.0, 6.0}}; };
    draws.step = [](int, std::vector<std::array<double, 9>>& rot,
                    std::vector<std::array<double, 3>>& trans, be2steer::Particles& eps) {
      rot = {{1, 0, 0,  0, 1, 0,  0, 0, 1}};
      trans = {{0.0, 0.0, 0.0}};
      eps = {{0.0, 0.0, 0.0,  0.0, 0.0, 0.0}};
    };
    draws.uniform = [](int, int g) { return std::vector<double>(g, 0.5); };
    bool called = false, sawAllFinite = true;
    auto denoise = [&](const be2steer::Particles& noisy, double, const be2steer::Particles*) {
      called = true;
      for (const auto& p : noisy) for (double v : p) if (!std::isfinite(v)) sawAllFinite = false;
      return noisy;
    };
    const auto out = be2steer::steeredSample(denoise, t, mask, 1, draws, o, specs);
    check(called && sawAllFinite, "steeredSample prepParticle zero mask passes finite coords to denoiser");
    check(out.size() == 1 && out[0].size() == 6, "steeredSample zero mask shape");
    for (double v : out.at(0)) check(std::isfinite(v), "steeredSample zero mask returns finite coords");
  }

  // 1. P <= 0 throws std::invalid_argument in both steeredSample and fkcSample (#148/#167).
  std::vector<double> ref;
  auto t = makeTopology(8, 0, 1, ref);
  auto specs = be2steer::defaultSpecs();
  be2steer::hostTables(t, specs);
  std::vector<double> mask(t.pad.begin(), t.pad.end());
  be2steer::Draws dummyDraws;
  {
    bool threw = false;
    be2steer::SteerSettings o; o.steps = 4;
    try { (void)be2steer::steeredSample([](const auto& x, double, const auto*) { return x; }, t, mask, 0, dummyDraws, o, specs); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "steeredSample(P=0) must throw std::invalid_argument");
  }
  {
    bool threw = false;
    be2steer::FkcSettings o; o.steps = 4;
    try { (void)be2steer::fkcSample([](const auto&, double, const auto*, double) { return be2steer::DenoisedGrad{}; }, t, mask, 0, dummyDraws, o, specs); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "fkcSample(P=0) must throw std::invalid_argument");
  }

  // 2. groupedSoftmax & systematicResample partial groups & invalid args (#148/#167).
  {
    const std::vector<double> logw = {0.0, 1.0, 2.0, 0.5, 1.5};
    const auto w = be2steer::groupedSoftmax(logw, 3);
    check(w.size() == 5 && std::fabs((w[0] + w[1] + w[2]) - 1.0) < 1e-12 && std::fabs((w[3] + w[4]) - 1.0) < 1e-12,
          "groupedSoftmax partial group normalization");
    const auto idx = be2steer::systematicResample(w, 3, {0.25, 0.75});
    check(idx.size() == 5 && idx[0] >= 0 && idx[0] < 3 && idx[3] >= 3 && idx[3] < 5 && idx[4] >= 3 && idx[4] < 5,
          "systematicResample partial group bounds");
    bool threw = false;
    try { (void)be2steer::systematicResample(w, 3, {0.5}); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "systematicResample wrong uniform count must throw");
  }

  // 3. Overflow-safe EXPONENTIAL, frChecked, and guidanceInterval bounds (#167).
  {
    auto p = be2steer::Param::exponential(1.0, 5.0, 1000.0);
    const double mid = p.at(0.5);
    check(std::isfinite(mid) && mid >= 1.0 && mid <= 5.0, "EXPONENTIAL large alpha must stay finite");
  }
  {
    bool threw = false;
    try { (void)be2steer::frChecked(1e300, "test"); }
    catch (const std::runtime_error&) { threw = true; }
    check(threw, "frChecked overflow must throw");
  }
  {
    be2steer::Spec bad;
    bad.kind = "SymmetricChainCOMPotential";
    bad.params["guidance_weight"] = be2steer::Param::constant(1.0);
    bad.params["guidance_interval"] = be2steer::Param::constant(0.0);
    const auto prm = be2steer::stepParameters(0.5, {bad});
    bool threw = false;
    try { (void)be2steer::guidanceInterval(0.5, {bad}, &prm, 1); }
    catch (const std::runtime_error&) { threw = true; }
    check(threw, "guidanceInterval == 0 must throw");
  }
}

struct GoldenRow {
  const char* label;
  uint64_t expected;
};

static const std::map<std::string, uint64_t> GOLDEN = {
    {"edm_fk_default", 0xe182e762c26d8e2eULL},
    {"edm_gd_default", 0xa8b26b12e968c847ULL},
    {"edm_fk_partial_group", 0x5b0c9e0012728ca0ULL},
    {"edm_fk_collapsed_heavy_vdw", 0xd171b09be7d1534fULL},
    {"edm_fk_custom_dup_specs", 0xc2879703f46bff10ULL},
    {"edm_fk_gd0", 0x49a5e361c3cf2c01ULL},
    {"edm_fk_single_particle", 0xa8537e6779839a1aULL},
    {"neg_zero_finite", 0x8b64307de9b6f34dULL},
    {"fkc_full_group", 0xa1c0bd9d07775bcdULL},
    {"fkc_partial_group", 0xa39fe556f5c0a2e4ULL},
};

static void verifyOrDump(const char* label, uint64_t h, bool dump) {
  if (dump) {
    std::printf("    {\"%s\", 0x%016llxULL},\n", label, (unsigned long long)h);
    return;
  }
  auto it = GOLDEN.find(label);
  if (it == GOLDEN.end() || it->second != h) {
    std::fprintf(stderr, "FAIL golden bit-exact hash mismatch for %s: got=0x%016llx expected=0x%016llx\n",
                 label, (unsigned long long)h, it == GOLDEN.end() ? 0ULL : (unsigned long long)it->second);
    std::exit(1);
  }
}

static void testSamplers(bool dump) {
  std::vector<double> ref;
  auto t = makeTopology(36, 16, 2, ref);
  std::vector<double> mask(t.pad.begin(), t.pad.end());
  const int n = t.nPad;

  auto runSteered = [&](const char* label, int P, int steps, int gdSteps, int resampInt, int groupSize,
                        double shrinkBase, bool customSpecs, bool withCompanion) {
    auto specs = customSpecs ? makeCustomSpecs() : be2steer::defaultSpecs();
    be2steer::hostTables(t, specs);

    std::mt19937_64 rng(12345 + P * 17 + steps);
    std::normal_distribution<double> Nd(0.0, 1.0);
    std::uniform_real_distribution<double> Ud(0.0, 1.0);
    be2steer::Particles x0Init(P, std::vector<double>((size_t)n * 3));
    for (auto& v : x0Init) for (auto& a : v) a = Nd(rng);
    be2steer::Particles compInit(P, std::vector<double>((size_t)n * 3));
    for (auto& v : compInit) for (auto& a : v) a = Nd(rng);

    const int grp = groupSize > 0 ? groupSize : P;
    const int groups = 1 + (P - 1) / grp;
    std::vector<std::vector<std::array<double, 9>>> rots(steps);
    std::vector<std::vector<std::array<double, 3>>> transs(steps);
    std::vector<be2steer::Particles> epss(steps);
    std::vector<std::vector<double>> unifs(steps + 2);
    for (int k = 0; k < steps; ++k) {
      rots[k].resize(P); transs[k].resize(P);
      epss[k].assign(P, std::vector<double>((size_t)n * 3));
      for (int p = 0; p < P; ++p) {
        const double ang = Ud(rng) * 6.28318530718;
        const double cs = std::cos(ang), sn = std::sin(ang);
        rots[k][p] = {cs, -sn, 0, sn, cs, 0, 0, 0, 1};
        transs[k][p] = {Nd(rng), Nd(rng), Nd(rng)};
        for (auto& a : epss[k][p]) a = Nd(rng);
      }
      unifs[k].resize(groups);
      for (auto& u : unifs[k]) u = Ud(rng);
    }

    be2steer::Draws draws;
    draws.x0 = [&] { return x0Init; };
    draws.step = [&](int k, auto& r, auto& tr, auto& e) { r = rots[k]; tr = transs[k]; e = epss[k]; };
    draws.uniform = [&](int k, int ng) {
      check(ng == groups, "steeredSample uniform() must request 1 + (P - 1) / group uniforms");
      return unifs[k];
    };

    auto denoiseFn = [&](const be2steer::Particles& x, double sigma, const be2steer::Particles*) {
      const double c = 256.0 / (sigma * sigma + 256.0);
      const double sc = shrinkBase + (1.0 - shrinkBase) * c;
      be2steer::Particles out(x.size(), std::vector<double>((size_t)n * 3));
      for (size_t p = 0; p < x.size(); ++p)
        for (int i = 0; i < n * 3; ++i)
          out[p][i] = c * x[p][i] + (1.0 - c) * (sc * ref[i]);
      return out;
    };

    be2steer::SteerSettings o;
    o.steps = steps; o.gdSteps = gdSteps; o.resamplingInterval = resampInt; o.groupSize = groupSize; o.stepScale = 1.5;

    be2steer::Particles comp = compInit;
    std::vector<be2steer::TraceRow> tr;
    int prog = 0;
    auto out = be2steer::steeredSample(denoiseFn, t, mask, P, draws, o, specs,
                                       withCompanion ? &comp : nullptr, &tr,
                                       [&](int a, int b) { prog += a + b; });

    // Check partial-group trace weights on non-resampling steps!
    if (P % grp != 0) {
      for (const auto& row : tr) {
        if (!row.resample) {
          for (int p = 0; p < P - (P % grp); ++p) check(row.w[p] == 1.0 / grp, "full group non-resample weight");
          for (int p = P - (P % grp); p < P; ++p) check(row.w[p] == 1.0 / (P % grp), "partial group non-resample weight");
        }
      }
    }

    uint64_t h = 14695981039346656037ULL;
    mixVal(h, prog);
    mixParticles(h, out);
    if (withCompanion) mixParticles(h, comp);
    mixVal(h, tr.size());
    for (const auto& row : tr) {
      mixVal(h, row.k);
      const uint8_t rs = row.resample ? 1 : 0;
      mixVal(h, rs);
      mixVec(h, row.w);
      mixVal(h, row.idx.size());
      for (int id : row.idx) mixVal(h, id);
      mixVec(h, row.energy);
    }
    verifyOrDump(label, h, dump);
  };

  runSteered("edm_fk_default", 6, 16, 12, 3, 3, 1.0, false, true);
  runSteered("edm_gd_default", 5, 16, 12, 0, 0, 1.0, false, false);
  runSteered("edm_fk_partial_group", 5, 16, 12, 3, 3, 1.0, false, true);
  runSteered("edm_fk_collapsed_heavy_vdw", 4, 14, 12, 3, 0, 0.35, false, false);
  runSteered("edm_fk_custom_dup_specs", 4, 14, 12, 2, 2, 0.7, true, true);
  runSteered("edm_fk_gd0", 4, 12, 0, 3, 0, 1.0, false, false);
  runSteered("edm_fk_single_particle", 1, 14, 12, 3, 1, 0.5, false, false);

  // Pathological -0.0 denoiser output + worker-pool exception propagation parity
  {
    auto specs = be2steer::defaultSpecs();
    be2steer::hostTables(t, specs);
    const int P = 3, steps = 6;
    be2steer::Particles x0Init(P, ref);
    std::vector<std::array<double, 9>> idR(P, {1, 0, 0, 0, 1, 0, 0, 0, 1});
    std::vector<std::array<double, 3>> zT(P, {0, 0, 0});
    be2steer::Particles zE(P, std::vector<double>((size_t)n * 3, 0.0));
    be2steer::Draws draws{
        [&] { return x0Init; },
        [&](int, auto& r, auto& tr, auto& e) { r = idR; tr = zT; e = zE; },
        [&](int, int) { return std::vector<double>{0.5}; },
    };
    auto negZeroFiniteDen = [&](const be2steer::Particles& x, double, const be2steer::Particles*) {
      be2steer::Particles out(x.size(), ref);
      for (size_t p = 0; p < out.size(); ++p) {
        auto& v = out[p];
        for (int a = 288; a < n; ++a) {
          v[a * 3 + 1] += 0.3 * ((a & 3) - 1.5);
          v[a * 3 + 2] += 0.5 * (((a * 7) & 3) - 1.5);
        }
        v[0] = -0.0; v[1] = -0.0; v[2] = 0.0;
        for (int a = 0; a < 288; a += 17) v[a * 3 + 2] = -0.0;
      }
      return out;
    };
    be2steer::SteerSettings o; o.steps = steps; o.gdSteps = 10; o.resamplingInterval = 3;
    auto out = be2steer::steeredSample(negZeroFiniteDen, t, mask, P, draws, o, specs);
    uint64_t h = 14695981039346656037ULL;
    mixParticles(h, out);
    verifyOrDump("neg_zero_finite", h, dump);

    auto negZeroNaNDen = [&](const be2steer::Particles& x, double, const be2steer::Particles*) {
      be2steer::Particles out = x;
      for (auto& v : out) for (size_t i = 0; i < v.size(); ++i) v[i] = (i & 1) ? -0.0 : 0.0;
      return out;
    };
    bool threw = false;
    try { (void)be2steer::steeredSample(negZeroNaNDen, t, mask, P, draws, o, specs); }
    catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("non-finite VDW coordinate") != std::string::npos;
    }
    check(threw, "steeredSample must propagate non-finite VDW worker exception");
  }

  // fkcSample full-group and partial-group bit-exactness
  auto runFkc = [&](const char* label, int P, int steps, int grp) {
    auto specs = be2steer::defaultSpecs();
    be2steer::hostTables(t, specs);
    const int groups = 1 + (P - 1) / grp;
    std::mt19937_64 rng(777 + P * 31);
    std::normal_distribution<double> Nd(0.0, 1.0);
    std::uniform_real_distribution<double> Ud(0.0, 1.0);
    be2steer::Particles x0Init(P, std::vector<double>((size_t)n * 3));
    for (auto& v : x0Init) for (auto& a : v) a = Nd(rng);
    be2steer::Particles comp = x0Init;
    std::vector<std::vector<std::array<double, 9>>> rots(steps);
    std::vector<std::vector<std::array<double, 3>>> transs(steps);
    std::vector<be2steer::Particles> epss(steps);
    std::vector<std::vector<double>> unifs(steps);
    for (int k = 0; k < steps; ++k) {
      rots[k].assign(P, {1, 0, 0, 0, 1, 0, 0, 0, 1});
      transs[k].assign(P, {0, 0, 0});
      epss[k].assign(P, std::vector<double>((size_t)n * 3));
      for (int p = 0; p < P; ++p) for (auto& a : epss[k][p]) a = Nd(rng);
      unifs[k].resize(groups);
      for (auto& u : unifs[k]) u = Ud(rng);
    }
    be2steer::Draws draws;
    draws.x0 = [&] { return x0Init; };
    draws.step = [&](int k, auto& r, auto& tr, auto& e) { r = rots[k]; tr = transs[k]; e = epss[k]; };
    draws.uniform = [&](int k, int ng) {
      check(ng == groups, "fkcSample uniform() must request 1 + (P - 1) / group uniforms");
      return unifs[k];
    };
    const double SD = 16.0;
    be2steer::DenoiseGrad dgFn = [&](const be2steer::Particles& x, double sigma, const be2steer::Particles*, double tHat) {
      be2steer::DenoisedGrad r;
      const double c = (SD * SD) / (sigma * sigma + SD * SD);
      const double dc = (-2 * sigma * SD * SD) / std::pow(sigma * sigma + SD * SD, 2);
      const auto prm = be2steer::stepParameters(tHat, specs);
      const std::vector<double> ones(specs.size(), 1.0);
      for (size_t p = 0; p < x.size(); ++p) {
        std::vector<double> den(x[p].size()), gD(x[p].size(), 0.0), gx(x[p].size());
        for (size_t i = 0; i < den.size(); ++i) den[i] = c * x[p][i] + (1 - c) * ref[i];
        auto e = be2steer::energies(den.data(), t, prm, specs, gD.data(), &ones);
        double sm = 0; for (double v : e) sm = sm + v;
        r.u += sm;
        double sg = 0;
        for (size_t i = 0; i < gD.size(); ++i) { gx[i] = gD[i] * c; sg += gD[i] * dc * (x[p][i] - ref[i]); }
        r.den.push_back(std::move(den)); r.gx.push_back(std::move(gx)); r.gs.push_back(sg);
      }
      return r;
    };
    be2steer::FkcSettings f; f.steps = steps; f.groupSize = grp;
    be2steer::FkcTrace tr;
    int bad = -2;
    auto out = be2steer::fkcSample(dgFn, t, mask, P, draws, f, specs, &comp, &tr, &bad);
    uint64_t h = 14695981039346656037ULL;
    mixVal(h, bad);
    mixParticles(h, out);
    mixParticles(h, comp);
    mixVal(h, tr.logw.size());
    for (const auto& lw : tr.logw) mixVec(h, lw);
    verifyOrDump(label, h, dump);
  };

  runFkc("fkc_full_group", 4, 12, 2);
  runFkc("fkc_partial_group", 5, 12, 3);
}

int main(int argc, char** argv) {
  const bool dump = (argc > 1 && std::string(argv[1]) == "--dump");
  testNearPairsAndEnergies();
  testSafetyGuards();
  testSamplers(dump);
  if (!dump) std::printf("steer_parity_test: ALL PARITY, PARTIAL-GROUP, AND SAFETY CHECKS PASSED (100%% BIT-EXACT)\n");
  return 0;
}
