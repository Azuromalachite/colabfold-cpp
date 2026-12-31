// BioEmu2's steering, natively: shared/bioemu2/potentials.js (the potentials' energies with their hand-written
// gradients, their parameter schedules, potentialSpecs and hostTables) and sampler.js's steeredSample (the edm_gd and
// edm_fk presets: gradient guidance on the denoised estimate, Feynman-Kac weights, systematic resampling), transcribed
// line for line and held to them (tools/check-native-bioemu2-steering.mjs: the energies and gradients to the last bit
// or 1e-12, the sampler on a toy denoiser to the JavaScript and to af3-any-model's own recorded run). Host code, no
// CUDA: the denoiser is the caller's (bioemu2.cu's on the device, the probe's toy), and so is every random draw.
//
// The tables are shared/bioemu2/steering-tables.js's, written into the input by the featuriser (`--steering`:
// export_input.mjs, cpp/featurise's bioemu2-featurise) and read here; hostTables is applied for the potentials in use.
// ...and fkcSample (edm_fkc: weight_update 'guidance', reheat 'sigma', ess 0.9), generic over a denoiser that also
// returns the vector-Jacobian product of the potentials through it (src/vjp.cuh on the device).
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "../../featurise/jsmath.h"
#include "../../featurise/simd_detect.h"
#if !LF_SIMD_X86_AVX2_CAPABLE || defined(__CUDACC__)
#  undef BE2STEER_X86_AVX2
#  define BE2STEER_X86_AVX2 0
#elif !defined(BE2STEER_X86_AVX2)
#  define BE2STEER_X86_AVX2 1
#endif
#if BE2STEER_X86_AVX2
#  include <immintrin.h>
#endif
#if !LF_SIMD_X86_AVX512_CAPABLE || !BE2STEER_X86_AVX2
#  undef BE2STEER_X86_AVX512F
#  define BE2STEER_X86_AVX512F 0
#elif !defined(BE2STEER_X86_AVX512F)
#  define BE2STEER_X86_AVX512F 1
#endif
#if defined(__GNUC__) && !defined(__clang__)
#  define BE2STEER_NO_FMA_ATTR __attribute__((optimize("fp-contract=off")))
#  if defined(__AVX2__)
#    define BE2STEER_AVX2_FN inline __attribute__((optimize("fp-contract=off")))
#  else
#    define BE2STEER_AVX2_FN inline __attribute__((target("avx2"), optimize("fp-contract=off"), noinline))
#  endif
#  if defined(__AVX512F__)
#    define BE2STEER_AVX512F_FN inline __attribute__((optimize("fp-contract=off")))
#  else
#    define BE2STEER_AVX512F_FN inline __attribute__((target("avx512f"), optimize("fp-contract=off"), noinline))
#  endif
#  define BE2STEER_FP_CONTRACT_OFF_BLOCK
#elif defined(__clang__)
#  define BE2STEER_NO_FMA_ATTR
#  if defined(__AVX2__)
#    define BE2STEER_AVX2_FN inline
#  else
#    define BE2STEER_AVX2_FN inline __attribute__((target("avx2"), noinline))
#  endif
#  if defined(__AVX512F__)
#    define BE2STEER_AVX512F_FN inline
#  else
#    define BE2STEER_AVX512F_FN inline __attribute__((target("avx512f"), noinline))
#  endif
#  define BE2STEER_FP_CONTRACT_OFF_BLOCK _Pragma("clang fp contract(off)")
#else
#  define BE2STEER_NO_FMA_ATTR
#  define BE2STEER_AVX2_FN inline
#  define BE2STEER_AVX512F_FN inline
#  define BE2STEER_FP_CONTRACT_OFF_BLOCK
#endif

namespace be2steer {

constexpr double SIGMA_DATA = 16.0, SIGMA_MIN = 0.0004, SIGMA_MAX = 160.0, RHO = 7;
constexpr double INF = std::numeric_limits<double>::infinity();
inline double fr(double v) { return (double)(float)v; }        // Math.fround
inline double frChecked(double v, const std::string& what) {
  constexpr double FLT_LIM = (double)std::numeric_limits<float>::max();
  if (!std::isfinite(v) || std::fabs(v) > FLT_LIM)
    throw std::runtime_error(what + " must resolve to a finite float32");
  const double r = (double)(float)v;
  if (!std::isfinite(r)) throw std::runtime_error(what + " must resolve to a finite float32");
  return r;
}
namespace detail {
// Avoid allocating `kind + "." + field` on the finite happy path.
inline double frCheckedPair(double v, const std::string& kind, const char* field) {
  constexpr double FLT_LIM = (double)std::numeric_limits<float>::max();
  if (!std::isfinite(v) || std::fabs(v) > FLT_LIM)
    throw std::runtime_error(kind + "." + field + " must resolve to a finite float32");
  const double r = (double)(float)v;
  if (!std::isfinite(r)) throw std::runtime_error(kind + "." + field + " must resolve to a finite float32");
  return r;
}
}  // namespace detail

// ---- schedules and specs ------------------------------------------------------------------------------------------
// a parameter: a constant, or one of BioEmu2's three schedules of normalised time t
struct Param {
  enum Kind { CONST, EXPONENTIAL, PIECEWISE, LINEAR } kind = CONST;
  double value = 0, start = 0, end = 0, alpha = 0, startT = 0, endT = 0, startVal = 0, endVal = 0;
  std::vector<double> thresholds, values;
  static Param constant(double v) { Param p; p.value = v; return p; }
  static Param exponential(double s, double e, double a) { Param p; p.kind = EXPONENTIAL; p.start = s; p.end = e; p.alpha = a; return p; }
  static Param piecewise(std::vector<double> t, std::vector<double> v) { Param p; p.kind = PIECEWISE; p.thresholds = t; p.values = v; return p; }
  double at(double t) const {
    switch (kind) {
      case CONST: return value;
      // (Math.exp is V8's fdlibm and std::exp glibc's: they can differ in the last place, which the fround after
      // every resolve - stepParameters - all but always removes)
      case EXPONENTIAL: {
        if (t <= 0.0) return start;
        if (t >= 1.0) return end;
        if (std::fabs(alpha) < 1e-8) {
          const double w = t * (1.0 + 0.5 * alpha * (t - 1.0));
          return start + (end - start) * w;
        }
        const double denom = std::expm1(alpha);
        if (std::isfinite(denom)) {
          // Match base's exact multiply-before-divide order whenever finite in double
          // (all negative alpha and positive alpha <= ~709.78).
          const double r = start + (end - start) * std::expm1(alpha * t) / denom;
          if (std::isfinite(r)) return r;
        }
        // Only when expm1(alpha) overflows double (where the direct form produces NaN), compute
        // the shifted ratio in long double so alpha * t - alpha avoids double (t - 1.0) cancellation.
        const long double al = (long double)alpha, tl = (long double)t;
        const long double w = (std::exp(al * tl - al) - std::exp(-al)) / (-std::expm1(-al));
        return (double)((long double)start + (long double)(end - start) * w);
      }
      case PIECEWISE: { size_t i = 0; while (i < thresholds.size() && t > thresholds[i]) ++i; return values.at(i); }
      case LINEAR:
        return t > startT || t < endT ? 0.0
               : startT == endT ? startVal
                                : startVal - ((startVal - endVal) * (startT - t)) / (startT - endT);
    }
    return 0;
  }
};
struct Spec {
  std::string kind;
  std::map<std::string, Param> params;
  double sigmaTolerance = std::numeric_limits<double>::quiet_NaN();
  bool has(const std::string& k) const { return params.count(k) > 0; }
};

inline const std::vector<std::string>& types() {
  static const std::vector<std::string> t = {
      "SymmetricChainCOMPotential", "InterChainVDWOverlapPotential", "PoseBustersPotential", "ChiralAtomPotential",
      "StereoBondPotential", "PlanarBondPotential", "IntraChainVDWOverlapPotential", "PolymerLocalClashPotential",
      "BondLengthPotential", "BondAnglePotential"};
  return t;
}
inline const std::vector<std::string>& paramNames() {
  static const std::vector<std::string> p = {"buffer", "bond_buffer", "angle_buffer", "clash_buffer", "minimum_distance"};
  return p;
}

// get_default_potentials (potentials.js DEFAULT_SPECS)
inline std::vector<Spec> defaultSpecs() {
  using P = Param;
  auto spec = [](std::string kind, std::map<std::string, Param> p, double tol = std::numeric_limits<double>::quiet_NaN()) {
    Spec s; s.kind = kind; s.params = p; s.sigmaTolerance = tol; return s;
  };
  const P step125 = P::piecewise({0.4}, {0.125, 0.0}), step01 = P::piecewise({0.6}, {0.01, 0.0});
  return {
      spec("SymmetricChainCOMPotential", {{"guidance_interval", P::constant(4)}, {"guidance_weight", P::constant(0.5)},
                                          {"resampling_weight", P::constant(0.5)}, {"buffer", P::exponential(1.0, 5.0, -2.0)}}),
      spec("InterChainVDWOverlapPotential", {{"guidance_interval", P::constant(5)}, {"guidance_weight", step125},
                                             {"resampling_weight", step01}, {"buffer", P::constant(0.225)}}),
      spec("PoseBustersPotential", {{"guidance_interval", P::constant(1)}, {"guidance_weight", P::constant(0.10)},
                                    {"resampling_weight", P::constant(0.1)}, {"bond_buffer", P::constant(0.20)},
                                    {"angle_buffer", P::constant(0.20)}, {"clash_buffer", P::constant(0.15)}}),
      spec("ChiralAtomPotential", {{"guidance_interval", P::constant(1)}, {"guidance_weight", P::constant(0.20)},
                                   {"resampling_weight", P::constant(1.0)}, {"buffer", P::constant(0.52360)}}),
      spec("StereoBondPotential", {{"guidance_interval", P::constant(1)}, {"guidance_weight", P::constant(0.10)},
                                   {"resampling_weight", P::constant(1.0)}, {"buffer", P::constant(0.52360)}}),
      spec("PlanarBondPotential", {{"guidance_interval", P::constant(1)}, {"guidance_weight", P::constant(0.10)},
                                   {"resampling_weight", P::constant(1.0)}, {"buffer", P::constant(0.26180)}}),
      spec("IntraChainVDWOverlapPotential", {{"guidance_interval", P::constant(5)}, {"guidance_weight", step125},
                                             {"resampling_weight", step01}, {"buffer", P::constant(0.225)}}),
      spec("PolymerLocalClashPotential", {{"guidance_interval", P::constant(1)}, {"guidance_weight", step125},
                                          {"resampling_weight", P::constant(0.1)}, {"minimum_distance", P::constant(2.0)}}),
      spec("BondLengthPotential", {{"guidance_interval", P::constant(1)}, {"guidance_weight", P::constant(0.05)},
                                   {"resampling_weight", P::constant(0.1)}}, 10.0),
      spec("BondAnglePotential", {{"guidance_interval", P::constant(1)}, {"guidance_weight", P::constant(0.05)},
                                  {"resampling_weight", P::constant(0.1)}}, 10.0),
  };
}

// stepParameters: each spec's resolved values at t, rounded to float32 (absent ones NaN)
struct StepParams {
  std::vector<double> guidance, resampling;
  std::map<std::string, std::vector<double>> buffers;
};
inline StepParams stepParameters(double t, const std::vector<Spec>& specs) {
  StepParams out;
  const size_t S = specs.size();
  out.guidance.reserve(S);
  out.resampling.reserve(S);
  for (const auto& s : specs) {
    const auto ig = s.params.find("guidance_weight");
    const auto ir = s.params.find("resampling_weight");
    out.guidance.push_back(detail::frCheckedPair(ig != s.params.end() ? ig->second.at(t) : 0.0, s.kind, "guidance_weight"));
    out.resampling.push_back(detail::frCheckedPair(ir != s.params.end() ? ir->second.at(t) : 1.0, s.kind, "resampling_weight"));
  }
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  for (const auto& k : paramNames()) {
    auto& vec = out.buffers[k];
    vec.reserve(S);
    for (const auto& s : specs) {
      const auto it = s.params.find(k);
      vec.push_back(it != s.params.end() ? detail::frCheckedPair(it->second.at(t), s.kind, k.c_str()) : qnan);
    }
  }
  return out;
}
inline std::vector<int> guidanceInterval(double t, const std::vector<Spec>& specs,
                                         const StepParams* prm = nullptr, int step = 0) {
  std::vector<int> out(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    if (prm && prm->guidance[i] == 0) continue;
    const auto& s = specs[i];
    const auto it = s.params.find("guidance_interval");
    const double value = it != s.params.end() ? it->second.at(t) : 1.0;
    const double interval = std::isfinite(value) ? std::trunc(value) : 0.0;
    if (!std::isfinite(value) || interval < 1.0 || interval > (double)INT_MAX)
      throw std::runtime_error(s.kind + ": invalid guidance_interval " + std::to_string(value) +
                               (prm ? " at step " + std::to_string(step) : "") + " (t=" + std::to_string(t) + ")");
    out[i] = (int)interval;
  }
  return out;
}

// ---- the tables -----------------------------------------------------------------------------------------------------
struct Tables {
  int nPad = 0;
  std::vector<int> pad, chain, chainSizes;
  std::vector<double> radius;                                  // (float32 values)
  std::vector<int> symA, symB;                                 // symmetric_chain_index (all), then the filtered pairs
  std::vector<int> pairA, pairB;
  std::vector<int> interMask, polyMask;
  std::unordered_set<long long> interKeys, polyKeys;
  std::vector<std::vector<int>> interEx, polyEx;               // the same keys as each atom's sorted partners (exclusions())
  std::vector<int> clashI, clashJ, bondI, bondJ, angleI, angleJ, angleC;
  std::vector<int> rbI, rbJ, rbBond, rbAngle;
  std::vector<double> rbUpper, rbLower;                        // (float32 values)
  std::vector<std::array<int, 4>> chiral, stereo, planarImp;
  std::vector<int> chiralOri, stereoOri;
  std::vector<std::array<int, 6>> planar;
  std::vector<double> bondRef, angleRef;                       // (lo, hi, sigma) triplets, doubles
  std::map<int, std::vector<double>> bondLower, bondUpper, angleLower, angleUpper;   // per spec index (float32 values)
};

// compute_geometry_bounds (steering-tables.js geometryBounds): in float32 as the vendor's torch arithmetic
inline std::pair<double, double> geometryBounds(const double* ref, double tolerance, bool angle) {
  if (!(tolerance >= 0.0) || !std::isfinite(tolerance) ||
      tolerance > (double)std::numeric_limits<float>::max())
    throw std::runtime_error("sigma_tolerance must be a finite nonnegative float32");
  double lo = ref[0], hi = ref[1], sigma = ref[2];
  if (angle) { lo = (lo * M_PI) / 180; hi = (hi * M_PI) / 180; sigma = (sigma * M_PI) / 180; }
  const double tolF = frChecked(tolerance, "sigma_tolerance");
  const double loF = frChecked(lo, "geometry lo");
  const double hiF = frChecked(hi, "geometry hi");
  const double sigmaF = frChecked(sigma, "geometry sigma");
  const double width = frChecked(sigmaF * tolF, "sigma_tolerance * sigma");
  const double lower = frChecked(loF - width, "geometry lower bound");
  const double upper = frChecked(hiF + width, "geometry upper bound");
  return {std::max(0.0, lower), std::min(angle ? M_PI : INF, upper)};
}

// the bonded-pair keys a * nPad + b as each a's sorted b's, so the overlap loop walks them beside its sorted pairs
inline void exclusionsOf(const std::unordered_set<long long>& keys, int nPad, std::vector<std::vector<int>>& out) {
  if (nPad <= 0) {
    if (!keys.empty()) throw std::runtime_error("steer: exclusion key with non-positive nPad");
    out.clear();
    return;
  }
  out.assign(nPad, {});
  for (long long k : keys) {
    if (k < 0) throw std::runtime_error("steer: negative exclusion key");
    const long long a = k / nPad, b = k % nPad;
    if (a >= nPad || b >= nPad) throw std::runtime_error("steer: exclusion key out of bounds");
    out[(size_t)a].push_back((int)b);
  }
  for (auto& v : out) std::sort(v.begin(), v.end());
}
inline void exclusions(Tables& t) {
  exclusionsOf(t.interKeys, t.nPad, t.interEx);
  exclusionsOf(t.polyKeys, t.nPad, t.polyEx);
}

// hostTables: the planar impropers, the chain-pair filter, each Bond/Angle spec's bounds at its own sigma_tolerance
inline void hostTables(Tables& t, const std::vector<Spec>& specs) {
  exclusions(t);
  static const int improper[4][2] = {{1, 4}, {2, 5}, {3, 0}, {0, 3}};
  t.planarImp.clear();
  t.planarImp.reserve(t.planar.size() * 2);
  for (size_t k = 0; k < t.planar.size(); ++k)
    for (int m = 0; m < 2; ++m)
      t.planarImp.push_back({t.planar[k][improper[0][m]], t.planar[k][improper[1][m]], t.planar[k][improper[2][m]],
                             t.planar[k][improper[3][m]]});
  if (t.symA.size() != t.symB.size())
    throw std::runtime_error("steer: symA and symB length mismatch");
  if (t.bondRef.size() % 3 != 0)
    throw std::runtime_error("steer: bondRef length must be a multiple of 3");
  if (t.angleRef.size() % 3 != 0)
    throw std::runtime_error("steer: angleRef length must be a multiple of 3");
  t.pairA.clear(); t.pairB.clear();
  t.pairA.reserve(t.symA.size()); t.pairB.reserve(t.symA.size());
  const int nChains = (int)t.chainSizes.size();
  for (size_t k = 0; k < t.symA.size(); ++k) {
    if (t.symA[k] < 0 || t.symA[k] >= nChains || t.symB[k] < 0 || t.symB[k] >= nChains)
      throw std::runtime_error("steer: symmetric chain index out of bounds");
    if (t.chainSizes[t.symA[k]] > 1 && t.chainSizes[t.symB[k]] > 1) { t.pairA.push_back(t.symA[k]); t.pairB.push_back(t.symB[k]); }
  }
  for (size_t i = 0; i < specs.size(); ++i) {
    if (specs[i].kind == "BondLengthPotential") {
      auto& lo = t.bondLower[(int)i]; auto& hi = t.bondUpper[(int)i]; lo.clear(); hi.clear();
      lo.reserve(t.bondRef.size() / 3); hi.reserve(t.bondRef.size() / 3);
      for (size_t k = 0; k * 3 < t.bondRef.size(); ++k) {
        auto b = geometryBounds(&t.bondRef[k * 3], specs[i].sigmaTolerance, false);
        lo.push_back(fr(b.first)); hi.push_back(fr(b.second));
      }
    } else if (specs[i].kind == "BondAnglePotential") {
      auto& lo = t.angleLower[(int)i]; auto& hi = t.angleUpper[(int)i]; lo.clear(); hi.clear();
      lo.reserve(t.angleRef.size() / 3); hi.reserve(t.angleRef.size() / 3);
      for (size_t k = 0; k * 3 < t.angleRef.size(); ++k) {
        auto b = geometryBounds(&t.angleRef[k * 3], specs[i].sigmaTolerance, true);
        lo.push_back(fr(b.first)); hi.push_back(fr(b.second));
      }
    }
  }
}

// ---- geometry with gradients (potentials.js, the same operations in the same order) ---------------------------------
using V = std::array<double, 3>;
inline V sub(const double* c, int i, int j) { return {c[i * 3] - c[j * 3], c[i * 3 + 1] - c[j * 3 + 1], c[i * 3 + 2] - c[j * 3 + 2]}; }
inline double dot(const V& a, const V& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V cross(const V& a, const V& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline V scale(const V& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline void addTo(double* g, int i, const V& v, double s = 1) {
  if (!g) return;
  g[i * 3] += v[0] * s; g[i * 3 + 1] += v[1] * s; g[i * 3 + 2] += v[2] * s;
}
inline std::pair<double, double> flatBottom(double v, double lo, double hi) {
  return {std::max(lo - v, 0.0) + std::max(v - hi, 0.0), v < lo ? -1.0 : v > hi ? 1.0 : 0.0};
}
inline double jsSign(double v) { return v > 0 ? 1.0 : v < 0 ? -1.0 : v; }

inline double distance(const double* c, int i, int j, double* grad, double g) {
  V r = sub(c, i, j);
  double s = dot(r, r);
  double d = s > 0 ? std::sqrt(s) : 0;
  if (grad && g != 0 && d > 0) { addTo(grad, i, r, g / d); addTo(grad, j, r, -g / d); }
  return d;
}

template <class G>
inline double dihedral(const double* c, int i, int j, int k, int l, double* grad, G gFn) {
  V rij = sub(c, i, j), rkj = sub(c, k, j), rkl = sub(c, k, l);
  V n1 = cross(rij, rkj), n2 = cross(rkj, rkl), m = cross(n1, n2);
  const double L = std::sqrt(dot(rkj, rkj));
  const double rkjDotM = dot(rkj, m);
  const double sin = rkjDotM / L, cos = dot(n1, n2);
  const double theta = lf::jsmath::atan2(sin, cos);
  const double g = gFn(theta);
  if (grad && g != 0) {
    const double denom = sin * sin + cos * cos;
    const double gs = (g * cos) / denom, gc = (-g * sin) / denom;
    V gn1 = scale(n2, gc), gn2 = scale(n1, gc);
    V grkj = {m[0] * gs / L, m[1] * gs / L, m[2] * gs / L};
    const double proj = (gs * rkjDotM) / (L * L * L);
    grkj = {grkj[0] - proj * rkj[0], grkj[1] - proj * rkj[1], grkj[2] - proj * rkj[2]};
    V gm = scale(rkj, gs / L);
    V a = cross(n2, gm), b = cross(gm, n1);
    gn1 = {gn1[0] + a[0], gn1[1] + a[1], gn1[2] + a[2]};
    gn2 = {gn2[0] + b[0], gn2[1] + b[1], gn2[2] + b[2]};
    V grij = cross(rkj, gn1);
    V t1 = cross(gn1, rij), t2 = cross(rkl, gn2);
    grkj = {grkj[0] + t1[0] + t2[0], grkj[1] + t1[1] + t2[1], grkj[2] + t1[2] + t2[2]};
    V grkl = cross(gn2, rkj);
    addTo(grad, i, grij); addTo(grad, j, grij, -1);
    addTo(grad, k, grkj); addTo(grad, j, grkj, -1);
    addTo(grad, k, grkl); addTo(grad, l, grkl, -1);
  }
  return theta;
}

template <class G>
inline double angle(const double* c, int i, int j, int centre, double* grad, G gFn, double eps = 1e-6) {
  V a = sub(c, i, centre), b = sub(c, j, centre);
  double la = std::sqrt(dot(a, a)), lb = std::sqrt(dot(b, b));
  double na = std::max(la, eps), nb = std::max(lb, eps);
  V ua = scale(a, 1 / na), ub = scale(b, 1 / nb);
  double raw = dot(ua, ub);
  double clipped = std::min(std::max(raw, -1 + eps), 1 - eps);
  double theta = lf::jsmath::acos(clipped);
  double g = gFn(theta);
  if (grad && g != 0 && raw > -1 + eps && raw < 1 - eps) {
    double gd = -g / std::sqrt(1 - clipped * clipped);
    auto back = [&](const V& u, const V& other, double len, double n) {
      V gu = scale(other, gd);
      if (len > eps) { double p = dot(u, gu); return scale(V{gu[0] - u[0] * p, gu[1] - u[1] * p, gu[2] - u[2] * p}, 1 / n); }
      return scale(gu, 1 / n);
    };
    V ga = back(ua, ub, la, na), gb = back(ub, ua, lb, nb);
    addTo(grad, i, ga); addTo(grad, centre, ga, -1);
    addTo(grad, j, gb); addTo(grad, centre, gb, -1);
  }
  return theta;
}

inline double overlapPair(const double* c, int i, int j, double minimum, double* grad, double g) {
  V r = sub(c, i, j);
  double d = std::sqrt(dot(r, r) + 1e-12);
  double e = minimum - d;
  if (e <= 0) return 0;
  if (grad && g != 0) { addTo(grad, i, r, -g / d); addTo(grad, j, r, g / d); }
  return e;
}

// ---- fast bit-exact internals: spatial hash, Verlet lists, flat-bottom certificates, active sets, worker pool -------
namespace detail {

enum SpecKind : uint8_t {
  SK_UNKNOWN = 0,
  SK_SYM_COM,
  SK_INTER_VDW,
  SK_POSEBUSTERS,
  SK_CHIRAL,
  SK_STEREO,
  SK_PLANAR,
  SK_INTRA_VDW,
  SK_LOCAL_CLASH,
  SK_BOND_LEN,
  SK_BOND_ANG
};

inline SpecKind parseKind(const std::string& kind) {
  if (kind == "SymmetricChainCOMPotential") return SK_SYM_COM;
  if (kind == "InterChainVDWOverlapPotential") return SK_INTER_VDW;
  if (kind == "PoseBustersPotential") return SK_POSEBUSTERS;
  if (kind == "ChiralAtomPotential") return SK_CHIRAL;
  if (kind == "StereoBondPotential") return SK_STEREO;
  if (kind == "PlanarBondPotential") return SK_PLANAR;
  if (kind == "IntraChainVDWOverlapPotential") return SK_INTRA_VDW;
  if (kind == "PolymerLocalClashPotential") return SK_LOCAL_CLASH;
  if (kind == "BondLengthPotential") return SK_BOND_LEN;
  if (kind == "BondAnglePotential") return SK_BOND_ANG;
  return SK_UNKNOWN;
}

struct FlatParams {
  double buffer = std::numeric_limits<double>::quiet_NaN();
  double bondBuffer = std::numeric_limits<double>::quiet_NaN();
  double angleBuffer = std::numeric_limits<double>::quiet_NaN();
  double clashBuffer = std::numeric_limits<double>::quiet_NaN();
  double minDistance = std::numeric_limits<double>::quiet_NaN();
};

inline void extractAllFlatParams(const StepParams& p, size_t nSpecs, std::vector<FlatParams>& out) {
  out.resize(nSpecs);
  auto findVec = [&](const char* k) -> const std::vector<double>* {
    auto it = p.buffers.find(k);
    return it != p.buffers.end() ? &it->second : nullptr;
  };
  const auto* vBuf = findVec("buffer");
  const auto* vBB = findVec("bond_buffer");
  const auto* vAB = findVec("angle_buffer");
  const auto* vCB = findVec("clash_buffer");
  const auto* vMD = findVec("minimum_distance");
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  for (size_t i = 0; i < nSpecs; ++i) {
    out[i].buffer = (vBuf && i < vBuf->size()) ? (*vBuf)[i] : qnan;
    out[i].bondBuffer = (vBB && i < vBB->size()) ? (*vBB)[i] : qnan;
    out[i].angleBuffer = (vAB && i < vAB->size()) ? (*vAB)[i] : qnan;
    out[i].clashBuffer = (vCB && i < vCB->size()) ? (*vCB)[i] : qnan;
    out[i].minDistance = (vMD && i < vMD->size()) ? (*vMD)[i] : qnan;
  }
}

inline int ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(x);
#else
  int n = 0;
  while ((x & 1ull) == 0) { x >>= 1; ++n; }
  return n;
#endif
}

// IEEE-safe conservative squared distance bounds: if s in [lo2Safe, hi2Safe], sqrt(s) is guaranteed in [lo, hi].
inline void safeDist2Bounds(double lo, double hi, double& lo2Safe, double& hi2Safe) {
  if (!std::isfinite(lo) || std::isnan(hi) || lo > hi) {
    lo2Safe = 1.0;
    hi2Safe = -1.0;
    return;
  }
  if (lo <= 0.0) lo2Safe = 0.0;
  else if (lo < 1e150) lo2Safe = lo * lo * (1.0 + 1e-11) + 1e-30;
  else { lo2Safe = 1.0; hi2Safe = -1.0; return; }
  if (!std::isfinite(hi) || hi >= 1e150) hi2Safe = 1e300;
  else if (hi <= 0.0) hi2Safe = -1.0;
  else hi2Safe = hi * hi * (1.0 - 1e-11);
}

// IEEE-safe conservative cosine bounds for BondAnglePotential:
// when sa, sb in (1e-10, 1e140) and ab / sqrt(sa*sb) is strictly within [cosHiSafe, cosLoSafe],
// angle(c, i, j, centre) is guaranteed to satisfy lo <= theta <= hi with 0 energy & 0 gradient.
struct AngleFastBound {
  double cosHi = 2.0, cosHi2 = 0.0;   // lower bound on cos(theta) = ab / sqrt(sa * sb)
  double cosLo = -2.0, cosLo2 = 0.0;  // upper bound on cos(theta)
  bool enabled = false;
};

inline AngleFastBound makeAngleFastBound(double lo, double hi) {
  AngleFastBound b;
  if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) return b;
  const double cHi = hi >= 3.1402 ? -2.0 : (std::cos(hi) + 1e-4);
  const double cLo = lo <= 0.0014 ? 2.0 : (std::cos(lo) - 1e-4);
  if (cHi >= cLo) return b;
  b.cosHi = cHi; b.cosHi2 = cHi * cHi;
  b.cosLo = cLo; b.cosLo2 = cLo * cLo;
  b.enabled = true;
  return b;
}

inline bool angleSafeZero(double sa, double sb, double ab, const AngleFastBound& b) {
  if (!b.enabled) return false;
  if (!(sa > 1e-10 && sb > 1e-10 && sa < 1e140 && sb < 1e140 && std::isfinite(ab))) return false;
  const double prod = sa * sb;
  const double ab2 = ab * ab;
  // Check ab / sqrt(prod) >= b.cosHi
  if (b.cosHi > -1.0) {
    if (b.cosHi >= 1.0) return false;
    if (b.cosHi <= 0.0) {
      if (ab < 0.0 && ab2 > b.cosHi2 * prod) return false;
    } else {
      if (!(ab > 0.0 && ab2 >= b.cosHi2 * prod)) return false;
    }
  }
  // Check ab / sqrt(prod) <= b.cosLo
  if (b.cosLo < 1.0) {
    if (b.cosLo <= -1.0) return false;
    if (b.cosLo >= 0.0) {
      if (ab > 0.0 && ab2 > b.cosLo2 * prod) return false;
    } else {
      if (!(ab < 0.0 && ab2 >= b.cosLo2 * prod)) return false;
    }
  }
  return true;
}

inline double safeMin2(double minimum) {
  if (!(minimum < 1e150)) return std::numeric_limits<double>::quiet_NaN();
  if (minimum <= 0.0) return 0.0;
  return minimum * minimum * (1.0 + 1e-11) + 1e-30;
}

// Inline single-pass BondLength / PoseBusters distance evaluation (avoids calling distance() twice on violation)
inline double evalDistFlatBottom(const double* c, int i, int j, double lo, double hi, double lo2Safe, double hi2Safe,
                                 double* grad, double weight, bool& violated) {
  const double rx = c[i * 3] - c[j * 3];
  const double ry = c[i * 3 + 1] - c[j * 3 + 1];
  const double rz = c[i * 3 + 2] - c[j * 3 + 2];
  const double s = rx * rx + ry * ry + rz * rz;
  if (s >= lo2Safe && s <= hi2Safe) { violated = false; return 0.0; }
  const double d = s > 0.0 ? std::sqrt(s) : 0.0;
  const auto [e, de] = flatBottom(d, lo, hi);
  violated = (de != 0.0) || !(e == 0.0);
  if (grad && de != 0.0 && weight != 0.0 && d > 0.0) {
    const double g = de * weight;
    const double f = g / d, fn = -g / d;
    grad[i * 3] += rx * f; grad[i * 3 + 1] += ry * f; grad[i * 3 + 2] += rz * f;
    grad[j * 3] += rx * fn; grad[j * 3 + 1] += ry * fn; grad[j * 3 + 2] += rz * fn;
  }
  return e;
}

inline double evalOverlapFast(const double* c, int i, int j, double minimum, double min2Safe,
                              double* grad, double weight, bool& violated) {
  const double rx = c[i * 3] - c[j * 3];
  const double ry = c[i * 3 + 1] - c[j * 3 + 1];
  const double rz = c[i * 3 + 2] - c[j * 3 + 2];
  const double d2 = rx * rx + ry * ry + rz * rz;
  if (d2 >= min2Safe) { violated = false; return 0.0; }
  const double d = std::sqrt(d2 + 1e-12);
  const double e = minimum - d;
  if (e <= 0.0) { violated = false; return 0.0; }
  violated = true;
  if (grad && weight != 0.0) {
    const double fNeg = -weight / d, fPos = weight / d;
    grad[i * 3] += rx * fNeg; grad[i * 3 + 1] += ry * fNeg; grad[i * 3 + 2] += rz * fNeg;
    grad[j * 3] += rx * fPos; grad[j * 3 + 1] += ry * fPos; grad[j * 3 + 2] += rz * fPos;
  }
  return e;
}

inline double evalAngleFast(const double* c, int i, int j, int centre, double lo, double hi, const AngleFastBound& fb,
                            double* grad, double weight, bool& violated) {
  const double ax = c[i * 3] - c[centre * 3], ay = c[i * 3 + 1] - c[centre * 3 + 1], az = c[i * 3 + 2] - c[centre * 3 + 2];
  const double bx = c[j * 3] - c[centre * 3], by = c[j * 3 + 1] - c[centre * 3 + 1], bz = c[j * 3 + 2] - c[centre * 3 + 2];
  const double sa = ax * ax + ay * ay + az * az;
  const double sb = bx * bx + by * by + bz * bz;
  const double ab = ax * bx + ay * by + az * bz;
  if (angleSafeZero(sa, sb, ab, fb)) { violated = false; return 0.0; }
  constexpr double eps = 1e-6;
  const double la = std::sqrt(sa), lb = std::sqrt(sb);
  const double na = std::max(la, eps), nb = std::max(lb, eps);
  const double invNa = 1.0 / na, invNb = 1.0 / nb;
  const double ua0 = ax * invNa, ua1 = ay * invNa, ua2 = az * invNa;
  const double ub0 = bx * invNb, ub1 = by * invNb, ub2 = bz * invNb;
  const double raw = ua0 * ub0 + ua1 * ub1 + ua2 * ub2;
  const double clipped = std::min(std::max(raw, -1.0 + eps), 1.0 - eps);
  const double theta = lf::jsmath::acos(clipped);
  const auto [val, de] = flatBottom(theta, lo, hi);
  violated = (de != 0.0) || !(val == 0.0);
  const double g = de * weight;
  if (grad && g != 0.0 && raw > -1.0 + eps && raw < 1.0 - eps) {
    const double gd = -g / std::sqrt(1.0 - clipped * clipped);
    double ga0, ga1, ga2, gb0, gb1, gb2;
    {
      const double gu0 = ub0 * gd, gu1 = ub1 * gd, gu2 = ub2 * gd;
      if (la > eps) {
        const double p = ua0 * gu0 + ua1 * gu1 + ua2 * gu2;
        ga0 = (gu0 - ua0 * p) * invNa; ga1 = (gu1 - ua1 * p) * invNa; ga2 = (gu2 - ua2 * p) * invNa;
      } else {
        ga0 = gu0 * invNa; ga1 = gu1 * invNa; ga2 = gu2 * invNa;
      }
    }
    {
      const double gu0 = ua0 * gd, gu1 = ua1 * gd, gu2 = ua2 * gd;
      if (lb > eps) {
        const double p = ub0 * gu0 + ub1 * gu1 + ub2 * gu2;
        gb0 = (gu0 - ub0 * p) * invNb; gb1 = (gu1 - ub1 * p) * invNb; gb2 = (gu2 - ub2 * p) * invNb;
      } else {
        gb0 = gu0 * invNb; gb1 = gu1 * invNb; gb2 = gu2 * invNb;
      }
    }
    grad[i * 3] += ga0; grad[i * 3 + 1] += ga1; grad[i * 3 + 2] += ga2;
    grad[centre * 3] += ga0 * -1.0; grad[centre * 3 + 1] += ga1 * -1.0; grad[centre * 3 + 2] += ga2 * -1.0;
    grad[j * 3] += gb0; grad[j * 3 + 1] += gb1; grad[j * 3 + 2] += gb2;
    grad[centre * 3] += gb0 * -1.0; grad[centre * 3 + 1] += gb1 * -1.0; grad[centre * 3 + 2] += gb2 * -1.0;
  }
  return val;
}

// ---- Unconditional O(N) Cell-Packed Half-Shell Spatial Hash & Verlet List -------------------------------------------
inline int simdLevel() noexcept {
#if BE2STEER_X86_AVX512F && defined(__AVX512F__)
  return 2;
#elif BE2STEER_X86_AVX2
  static const int level =
#if BE2STEER_X86_AVX512F
      lf::detail::hasAvx512F() ? 2 :
#endif
#if defined(__AVX2__)
      1;
#else
      (lf::detail::hasAvx2() ? 1 : 0);
#endif
  return level;
#else
  return 0;
#endif
}

struct VdwPair {
  int a3, b3;
  double minD, minD2;
};

struct VdwPairList {
  // Level zero uses the original contiguous list, including in CUDA builds.
  // Leave the other representation empty. Keep the layout uniform across TUs.
  std::vector<VdwPair> scalar;
  std::vector<int> a3, b3, rowA3, rowStart;
  std::vector<double> minD, minD2;
  void clear() {
    scalar.clear();
    a3.clear(); b3.clear(); rowA3.clear(); rowStart.clear(); minD.clear(); minD2.clear();
  }
  size_t size() const noexcept { return scalar.size() + b3.size(); }
  bool empty() const noexcept { return scalar.empty() && b3.empty(); }
};

struct RawPair {
  int a, b;
};

struct CellKey {
  int64_t x, y, z;
  bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

inline uint64_t hashCellKey(int64_t x, int64_t y, int64_t z) {
  uint64_t h = (uint64_t)x * 73856093ull ^ (uint64_t)y * 19349663ull ^ (uint64_t)z * 83492791ull;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdull;
  h ^= h >> 33;
  return h;
}

#if BE2STEER_X86_AVX2
// Non-FMA 4-wide AVX2 half-shell uniform-scale distance screen for buildAndQueryChannels.
// Preserves exact IEEE-754 non-FMA ((dx*dx) + (dy*dy)) + (dz*dz) < (rsi + RS[j])^2 and ascending-lane hit order.
BE2STEER_AVX2_FN void queryHalfShellUniformAvx2(
    bool useDense, int numCells, int sx, int sy,
    const int* denseGrid, const int* cellGridIdx,
    const uint64_t* htKey, const int* htCid, size_t htSize, const CellKey* cellKeys,
    const int* cellStart, const int* cellChain,
    const double* X, const double* Y, const double* Z, const double* RS,
    const int* CH, const int* AT, const uint8_t* FL,
    bool wantInter, bool wantIntra,
    std::vector<RawPair>& rawInter, std::vector<RawPair>& rawIntra) {
  BE2STEER_FP_CONTRACT_OFF_BLOCK
  static constexpr int HALF_OFF[13][3] = {
      {0, 0, 1}, {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
      {1, -1, -1}, {1, -1, 0}, {1, -1, 1}, {1, 0, -1}, {1, 0, 0}, {1, 0, 1}, {1, 1, -1}, {1, 1, 0}, {1, 1, 1}
  };
  const bool both = wantInter && wantIntra;
  int off13[13] = {};
  if (useDense) {
    for (int d = 0; d < 13; ++d) off13[d] = HALF_OFF[d][0] * sx + HALF_OFF[d][1] * sy + HALF_OFF[d][2];
  }
  const uint64_t htMask = useDense ? 0ull : (uint64_t)(htSize - 1);

  for (int cid = 0; cid < numCells; ++cid) {
    // 1) Self cell scan
    {
      const int b0 = cellStart[cid], e0 = cellStart[cid + 1];
      if (e0 - b0 >= 2 && (wantIntra || cellChain[cid] < 0)) {
        const bool sameCell = (cellChain[cid] >= 0);
        for (int i = b0; i < e0; ++i) {
          const uint8_t fi = both ? FL[i] : 0u;
          if (both && sameCell && (fi & 2u) == 0) continue;
          const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
          const int chi = CH[i], ai = AT[i];
          const __m256d vxi = _mm256_set1_pd(xi), vyi = _mm256_set1_pd(yi);
          const __m256d vzi = _mm256_set1_pd(zi), vrsi = _mm256_set1_pd(rsi);
          int j = i + 1;
          for (; j + 4 <= e0; j += 4) {
            const __m256d dx = _mm256_sub_pd(vxi, _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(vyi, _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(vzi, _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(vrsi, _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ));
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (sameCell) {
                if (!both || (FL[jj] & 2u)) rawIntra.push_back({ai, AT[jj]});
              } else if (chi == CH[jj]) {
                if (wantIntra && (!both || (fi & FL[jj] & 2u))) rawIntra.push_back({ai, AT[jj]});
              } else {
                if (wantInter && (!both || (fi & FL[jj] & 1u))) rawInter.push_back({ai, AT[jj]});
              }
            }
          }
          const int rem = e0 - j;
          if (rem >= 2) {
            const __m256d dx = _mm256_sub_pd(vxi, _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(vyi, _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(vzi, _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(vrsi, _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ))
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (sameCell) {
                if (!both || (FL[jj] & 2u)) rawIntra.push_back({ai, AT[jj]});
              } else if (chi == CH[jj]) {
                if (wantIntra && (!both || (fi & FL[jj] & 2u))) rawIntra.push_back({ai, AT[jj]});
              } else {
                if (wantInter && (!both || (fi & FL[jj] & 1u))) rawInter.push_back({ai, AT[jj]});
              }
            }
          } else if (rem == 1) {
            const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
            const double cut = rsi + RS[j];
            if ((dx * dx + dy * dy) + dz * dz < cut * cut) {
              if (sameCell) {
                if (!both || (FL[j] & 2u)) rawIntra.push_back({ai, AT[j]});
              } else if (chi == CH[j]) {
                if (wantIntra && (!both || (fi & FL[j] & 2u))) rawIntra.push_back({ai, AT[j]});
              } else {
                if (wantInter && (!both || (fi & FL[j] & 1u))) rawInter.push_back({ai, AT[j]});
              }
            }
          }
        }
      }
    }

    // 2) Half-shell neighbor cell scans
    const int b1 = cellStart[cid], e1 = cellStart[cid + 1];
    const int ch1 = cellChain[cid];
    for (int d = 0; d < 13; ++d) {
      int nb = -1;
      if (useDense) {
        nb = denseGrid[cellGridIdx[cid] + off13[d]];
      } else {
        const CellKey& k = cellKeys[cid];
        const int64_t nx = k.x + HALF_OFF[d][0], ny = k.y + HALF_OFF[d][1], nz = k.z + HALF_OFF[d][2];
        if (nx < 0 || ny < 0 || nz < 0) continue;
        const uint64_t want = (((uint64_t)nx << 42) | ((uint64_t)ny << 21) | (uint64_t)nz) + 1ull;
        uint64_t slot = hashCellKey(nx, ny, nz) & htMask;
        for (;;) {
          const uint64_t cur = htKey[slot];
          if (cur == 0ull) break;
          if (cur == want) { nb = htCid[slot]; break; }
          slot = (slot + 1) & htMask;
        }
      }
      if (nb < 0) continue;

      const int ch2 = cellChain[nb];
      const bool allSame = (ch1 >= 0 && ch1 == ch2);
      const bool allDiff = (ch1 >= 0 && ch2 >= 0 && ch1 != ch2);
      if (!wantIntra && allSame) continue;
      if (!wantInter && allDiff) continue;
      const int b2 = cellStart[nb], e2 = cellStart[nb + 1];

      if (allSame) {
        for (int i = b1; i < e1; ++i) {
          if (both && (FL[i] & 2u) == 0) continue;
          const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
          const int ai = AT[i];
          const __m256d vxi = _mm256_set1_pd(xi), vyi = _mm256_set1_pd(yi);
          const __m256d vzi = _mm256_set1_pd(zi), vrsi = _mm256_set1_pd(rsi);
          int j = b2;
          for (; j + 4 <= e2; j += 4) {
            const __m256d dx = _mm256_sub_pd(vxi, _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(vyi, _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(vzi, _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(vrsi, _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ));
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (!both || (FL[jj] & 2u)) {
                const int aj = AT[jj];
                rawIntra.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          }
          const int rem = e2 - j;
          if (rem >= 2) {
            const __m256d dx = _mm256_sub_pd(vxi, _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(vyi, _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(vzi, _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(vrsi, _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ))
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (!both || (FL[jj] & 2u)) {
                const int aj = AT[jj];
                rawIntra.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          } else if (rem == 1) {
            const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
            const double cut = rsi + RS[j];
            if ((dx * dx + dy * dy) + dz * dz < cut * cut && (!both || (FL[j] & 2u))) {
              const int aj = AT[j];
              rawIntra.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
            }
          }
        }
      } else if (allDiff) {
        for (int i = b1; i < e1; ++i) {
          if (both && (FL[i] & 1u) == 0) continue;
          const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
          const int ai = AT[i];
          const __m256d vxi = _mm256_set1_pd(xi), vyi = _mm256_set1_pd(yi);
          const __m256d vzi = _mm256_set1_pd(zi), vrsi = _mm256_set1_pd(rsi);
          int j = b2;
          for (; j + 4 <= e2; j += 4) {
            const __m256d dx = _mm256_sub_pd(vxi, _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(vyi, _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(vzi, _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(vrsi, _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ));
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (!both || (FL[jj] & 1u)) {
                const int aj = AT[jj];
                rawInter.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          }
          const int rem = e2 - j;
          if (rem >= 2) {
            const __m256d dx = _mm256_sub_pd(vxi, _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(vyi, _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(vzi, _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(vrsi, _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ))
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (!both || (FL[jj] & 1u)) {
                const int aj = AT[jj];
                rawInter.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          } else if (rem == 1) {
            const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
            const double cut = rsi + RS[j];
            if ((dx * dx + dy * dy) + dz * dz < cut * cut && (!both || (FL[j] & 1u))) {
              const int aj = AT[j];
              rawInter.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
            }
          }
        }
      } else {
        for (int i = b1; i < e1; ++i) {
          const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
          const int chi = CH[i], ai = AT[i];
          const uint8_t fi = both ? FL[i] : 0u;
          const __m256d vxi = _mm256_set1_pd(xi), vyi = _mm256_set1_pd(yi);
          const __m256d vzi = _mm256_set1_pd(zi), vrsi = _mm256_set1_pd(rsi);
          int j = b2;
          for (; j + 4 <= e2; j += 4) {
            const __m256d dx = _mm256_sub_pd(vxi, _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(vyi, _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(vzi, _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(vrsi, _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ));
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              const int aj = AT[jj];
              const RawPair rp = ai < aj ? RawPair{ai, aj} : RawPair{aj, ai};
              if (chi == CH[jj]) {
                if (wantIntra && (!both || (fi & FL[jj] & 2u))) rawIntra.push_back(rp);
              } else {
                if (wantInter && (!both || (fi & FL[jj] & 1u))) rawInter.push_back(rp);
              }
            }
          }
          const int rem = e2 - j;
          if (rem >= 2) {
            const __m256d dx = _mm256_sub_pd(vxi, _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(vyi, _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(vzi, _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(vrsi, _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ))
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              const int aj = AT[jj];
              const RawPair rp = ai < aj ? RawPair{ai, aj} : RawPair{aj, ai};
              if (chi == CH[jj]) {
                if (wantIntra && (!both || (fi & FL[jj] & 2u))) rawIntra.push_back(rp);
              } else {
                if (wantInter && (!both || (fi & FL[jj] & 1u))) rawInter.push_back(rp);
              }
            }
          } else if (rem == 1) {
            const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
            const double cut = rsi + RS[j];
            if ((dx * dx + dy * dy) + dz * dz < cut * cut) {
              const int aj = AT[j];
              const RawPair rp = ai < aj ? RawPair{ai, aj} : RawPair{aj, ai};
              if (chi == CH[j]) {
                if (wantIntra && (!both || (fi & FL[j] & 2u))) rawIntra.push_back(rp);
              } else {
                if (wantInter && (!both || (fi & FL[j] & 1u))) rawInter.push_back(rp);
              }
            }
          }
        }
      }
    }
  }
}

// Non-FMA 4-wide AVX2 Verlet VDW pair-list evaluation (SIMD sqrt/div on hits, ascending-lane scalar accumulation).
BE2STEER_AVX2_FN double evalVdwPairListAvx2(const double* c, const VdwPairList& pairs, double* grad, double weight) {
  BE2STEER_FP_CONTRACT_OFF_BLOCK
  double total = 0.0;
  const bool doGrad = (grad != nullptr && weight != 0.0);
  const size_t nPairs = pairs.b3.size();
  const int* b3 = pairs.b3.data();
  const double* mD = pairs.minD.data();
  const double* mD2 = pairs.minD2.data();
  const __m256d vEps = _mm256_set1_pd(1e-12);
  const __m256d vZero = _mm256_setzero_pd();
  if (!pairs.rowA3.empty() && nPairs >= pairs.rowA3.size() * 6) {
    const size_t nRows = pairs.rowA3.size();
    const int* rA3 = pairs.rowA3.data();
    const int* rSt = pairs.rowStart.data();
    for (size_t r = 0; r < nRows; ++r) {
      const int ia = rA3[r];
      const int beg = rSt[r], end = rSt[r + 1];
      const double ax = c[ia], ay = c[ia + 1], az = c[ia + 2];
      const __m128d axy = _mm_loadu_pd(c + ia);
      const __m256d vaz = _mm256_set1_pd(az);
      double gax = 0.0, gay = 0.0, gaz = 0.0;
      bool touchedA = false;
      int k = beg;
      for (; k + 4 <= end; k += 4) {
        const int b0 = b3[k], b1 = b3[k + 1], b2 = b3[k + 2], b3i = b3[k + 3];
        const __m128d r0 = _mm_sub_pd(axy, _mm_loadu_pd(c + b0));
        const __m128d r1 = _mm_sub_pd(axy, _mm_loadu_pd(c + b1));
        const __m128d r2 = _mm_sub_pd(axy, _mm_loadu_pd(c + b2));
        const __m128d r3 = _mm_sub_pd(axy, _mm_loadu_pd(c + b3i));
        const __m256d p02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r0), r2, 1);
        const __m256d p13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r1), r3, 1);
        const __m256d rx = _mm256_unpacklo_pd(p02, p13);
        const __m256d ry = _mm256_unpackhi_pd(p02, p13);
        const __m256d rz = _mm256_sub_pd(vaz, _mm256_set_pd(c[b3i + 2], c[b2 + 2], c[b1 + 2], c[b0 + 2]));
        const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rx, rx), _mm256_mul_pd(ry, ry)),
                                         _mm256_mul_pd(rz, rz));
        unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_loadu_pd(mD2 + k), _CMP_NGE_UQ));
        if (__builtin_expect(mask != 0, 0)) {
          const __m256d vd = _mm256_sqrt_pd(_mm256_add_pd(d2, vEps));
          const __m256d ve = _mm256_sub_pd(_mm256_loadu_pd(mD + k), vd);
          unsigned hit = mask & (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(ve, vZero, _CMP_NLE_UQ));
          if (hit) {
            alignas(32) double eb[4];
            _mm256_store_pd(eb, ve);
            if (doGrad) {
              if (!touchedA) { gax = grad[ia]; gay = grad[ia + 1]; gaz = grad[ia + 2]; touchedA = true; }
              alignas(32) double rxb[4], ryb[4], rzb[4], db[4];
              _mm256_store_pd(rxb, rx); _mm256_store_pd(ryb, ry); _mm256_store_pd(rzb, rz);
              _mm256_store_pd(db, vd);
              while (hit) {
                const int lane = __builtin_ctz(hit);
                hit &= hit - 1;
                total += eb[lane];
                const int ib = b3[k + lane];
                const double d = db[lane];
                const double fNeg = -weight / d, fPos = weight / d;
                gax += rxb[lane] * fNeg; gay += ryb[lane] * fNeg; gaz += rzb[lane] * fNeg;
                grad[ib] += rxb[lane] * fPos; grad[ib + 1] += ryb[lane] * fPos; grad[ib + 2] += rzb[lane] * fPos;
              }
            } else {
              while (hit) {
                const int lane = __builtin_ctz(hit);
                hit &= hit - 1;
                total += eb[lane];
              }
            }
          }
        }
      }
      for (; k < end; ++k) {
        const int ib = b3[k];
        const double rx = ax - c[ib], ry = ay - c[ib + 1], rz = az - c[ib + 2];
        const double d2 = (rx * rx + ry * ry) + rz * rz;
        if (d2 >= mD2[k]) continue;
        const double d = std::sqrt(d2 + 1e-12);
        const double e = mD[k] - d;
        if (e <= 0.0) continue;
        total += e;
        if (doGrad) {
          if (!touchedA) { gax = grad[ia]; gay = grad[ia + 1]; gaz = grad[ia + 2]; touchedA = true; }
          const double fNeg = -weight / d, fPos = weight / d;
          gax += rx * fNeg; gay += ry * fNeg; gaz += rz * fNeg;
          grad[ib] += rx * fPos; grad[ib + 1] += ry * fPos; grad[ib + 2] += rz * fPos;
        }
      }
      if (touchedA) { grad[ia] = gax; grad[ia + 1] = gay; grad[ia + 2] = gaz; }
    }
    return total;
  }

  const int* a3 = pairs.a3.data();
  size_t k = 0;
  for (; k + 4 <= nPairs; k += 4) {
    const int a0 = a3[k], b0 = b3[k], a1 = a3[k + 1], b1 = b3[k + 1];
    const int a2 = a3[k + 2], b2 = b3[k + 2], a3i = a3[k + 3], b3i = b3[k + 3];
    const __m128d r0 = _mm_sub_pd(_mm_loadu_pd(c + a0), _mm_loadu_pd(c + b0));
    const __m128d r1 = _mm_sub_pd(_mm_loadu_pd(c + a1), _mm_loadu_pd(c + b1));
    const __m128d r2 = _mm_sub_pd(_mm_loadu_pd(c + a2), _mm_loadu_pd(c + b2));
    const __m128d r3 = _mm_sub_pd(_mm_loadu_pd(c + a3i), _mm_loadu_pd(c + b3i));
    const __m256d p02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r0), r2, 1);
    const __m256d p13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r1), r3, 1);
    const __m256d rx = _mm256_unpacklo_pd(p02, p13);
    const __m256d ry = _mm256_unpackhi_pd(p02, p13);
    const __m256d rz = _mm256_set_pd(c[a3i + 2] - c[b3i + 2], c[a2 + 2] - c[b2 + 2],
                                     c[a1 + 2] - c[b1 + 2], c[a0 + 2] - c[b0 + 2]);
    const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rx, rx), _mm256_mul_pd(ry, ry)),
                                     _mm256_mul_pd(rz, rz));
    unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_loadu_pd(mD2 + k), _CMP_NGE_UQ));
    if (__builtin_expect(mask != 0, 0)) {
      const __m256d vd = _mm256_sqrt_pd(_mm256_add_pd(d2, vEps));
      const __m256d ve = _mm256_sub_pd(_mm256_loadu_pd(mD + k), vd);
      unsigned hit = mask & (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(ve, vZero, _CMP_NLE_UQ));
      if (hit) {
        alignas(32) double eb[4];
        _mm256_store_pd(eb, ve);
        if (doGrad) {
          alignas(32) double rxb[4], ryb[4], rzb[4], db[4];
          _mm256_store_pd(rxb, rx); _mm256_store_pd(ryb, ry); _mm256_store_pd(rzb, rz);
          _mm256_store_pd(db, vd);
          while (hit) {
            const int lane = __builtin_ctz(hit);
            hit &= hit - 1;
            total += eb[lane];
            const size_t idx = k + (size_t)lane;
            const int ia = a3[idx], ib = b3[idx];
            const double d = db[lane];
            const double fNeg = -weight / d, fPos = weight / d;
            grad[ia] += rxb[lane] * fNeg; grad[ia + 1] += ryb[lane] * fNeg; grad[ia + 2] += rzb[lane] * fNeg;
            grad[ib] += rxb[lane] * fPos; grad[ib + 1] += ryb[lane] * fPos; grad[ib + 2] += rzb[lane] * fPos;
          }
        } else {
          while (hit) {
            const int lane = __builtin_ctz(hit);
            hit &= hit - 1;
            total += eb[lane];
          }
        }
      }
    }
  }
  for (; k < nPairs; ++k) {
    const int ia = a3[k], ib = b3[k];
    const double rx = c[ia] - c[ib], ry = c[ia + 1] - c[ib + 1], rz = c[ia + 2] - c[ib + 2];
    const double d2 = (rx * rx + ry * ry) + rz * rz;
    if (d2 >= mD2[k]) continue;
    const double d = std::sqrt(d2 + 1e-12);
    const double e = mD[k] - d;
    if (e <= 0.0) continue;
    total += e;
    if (doGrad) {
      const double fNeg = -weight / d, fPos = weight / d;
      grad[ia] += rx * fNeg; grad[ia + 1] += ry * fNeg; grad[ia + 2] += rz * fNeg;
      grad[ib] += rx * fPos; grad[ib + 1] += ry * fPos; grad[ib + 2] += rz * fPos;
    }
  }
  return total;
}

// Non-FMA 4-wide AVX2 rigidAlignInto coordinate transform + fr() loop.
BE2STEER_AVX2_FN void rigidAlignTransformAvx2(const double* x, double* out, int atoms,
                                              const double centre[3], const double r[9],
                                              const double centreTarget[3]) noexcept {
  BE2STEER_FP_CONTRACT_OFF_BLOCK
  const __m256d vZero = _mm256_setzero_pd();
  const __m256d vcx = _mm256_set1_pd(centre[0]), vcy = _mm256_set1_pd(centre[1]), vcz = _mm256_set1_pd(centre[2]);
  const __m256d vctx = _mm256_set1_pd(centreTarget[0]), vcty = _mm256_set1_pd(centreTarget[1]),
                vctz = _mm256_set1_pd(centreTarget[2]);
  const __m256d vr0 = _mm256_set1_pd(r[0]), vr1 = _mm256_set1_pd(r[1]), vr2 = _mm256_set1_pd(r[2]);
  const __m256d vr3 = _mm256_set1_pd(r[3]), vr4 = _mm256_set1_pd(r[4]), vr5 = _mm256_set1_pd(r[5]);
  const __m256d vr6 = _mm256_set1_pd(r[6]), vr7 = _mm256_set1_pd(r[7]), vr8 = _mm256_set1_pd(r[8]);
  int atom = 0;
  for (; atom + 4 <= atoms; atom += 4) {
    const double* xp = x + (size_t)atom * 3;
    const __m256d v0 = _mm256_loadu_pd(xp + 0);
    const __m256d v1 = _mm256_loadu_pd(xp + 4);
    const __m256d v2 = _mm256_loadu_pd(xp + 8);
    const __m256d p0 = _mm256_permute2f128_pd(v0, v1, 0x30);
    const __m256d p1 = _mm256_permute2f128_pd(v0, v2, 0x21);
    const __m256d p2 = _mm256_permute2f128_pd(v1, v2, 0x30);
    const __m256d dx = _mm256_sub_pd(_mm256_shuffle_pd(p0, p1, 0xA), vcx);
    const __m256d dy = _mm256_sub_pd(_mm256_shuffle_pd(p0, p2, 0x5), vcy);
    const __m256d dz = _mm256_sub_pd(_mm256_shuffle_pd(p1, p2, 0xA), vcz);

    const __m256d tx = _mm256_add_pd(
        _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vZero, _mm256_mul_pd(dx, vr0)), _mm256_mul_pd(dy, vr1)),
                      _mm256_mul_pd(dz, vr2)),
        vctx);
    const __m256d ty = _mm256_add_pd(
        _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vZero, _mm256_mul_pd(dx, vr3)), _mm256_mul_pd(dy, vr4)),
                      _mm256_mul_pd(dz, vr5)),
        vcty);
    const __m256d tz = _mm256_add_pd(
        _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vZero, _mm256_mul_pd(dx, vr6)), _mm256_mul_pd(dy, vr7)),
                      _mm256_mul_pd(dz, vr8)),
        vctz);
    const __m256d ox = _mm256_cvtps_pd(_mm256_cvtpd_ps(tx));
    const __m256d oy = _mm256_cvtps_pd(_mm256_cvtpd_ps(ty));
    const __m256d oz = _mm256_cvtps_pd(_mm256_cvtpd_ps(tz));

    const __m256d q0 = _mm256_shuffle_pd(ox, oy, 0x0);
    const __m256d q1 = _mm256_shuffle_pd(oz, ox, 0xA);
    const __m256d q2 = _mm256_shuffle_pd(oy, oz, 0xF);
    double* op = out + (size_t)atom * 3;
    _mm256_storeu_pd(op + 0, _mm256_permute2f128_pd(q0, q1, 0x20));
    _mm256_storeu_pd(op + 4, _mm256_permute2f128_pd(q2, q0, 0x30));
    _mm256_storeu_pd(op + 8, _mm256_permute2f128_pd(q1, q2, 0x31));
  }
  for (; atom < atoms; ++atom) {
    const double dx = x[atom * 3] - centre[0], dy = x[atom * 3 + 1] - centre[1], dz = x[atom * 3 + 2] - centre[2];
    out[atom * 3] = fr((((0.0 + dx * r[0]) + dy * r[1]) + dz * r[2]) + centreTarget[0]);
    out[atom * 3 + 1] = fr((((0.0 + dx * r[3]) + dy * r[4]) + dz * r[5]) + centreTarget[1]);
    out[atom * 3 + 2] = fr((((0.0 + dx * r[6]) + dy * r[7]) + dz * r[8]) + centreTarget[2]);
  }
}
#endif

#if BE2STEER_X86_AVX512F
// Non-FMA 8-wide AVX-512F half-shell uniform-scale distance screen for buildAndQueryChannels.
BE2STEER_AVX512F_FN void queryHalfShellUniformAvx512F(
    bool useDense, int numCells, int sx, int sy,
    const int* denseGrid, const int* cellGridIdx,
    const uint64_t* htKey, const int* htCid, size_t htSize, const CellKey* cellKeys,
    const int* cellStart, const int* cellChain,
    const double* X, const double* Y, const double* Z, const double* RS,
    const int* CH, const int* AT, const uint8_t* FL,
    bool wantInter, bool wantIntra,
    std::vector<RawPair>& rawInter, std::vector<RawPair>& rawIntra) {
  BE2STEER_FP_CONTRACT_OFF_BLOCK
  static constexpr int HALF_OFF[13][3] = {
      {0, 0, 1}, {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
      {1, -1, -1}, {1, -1, 0}, {1, -1, 1}, {1, 0, -1}, {1, 0, 0}, {1, 0, 1}, {1, 1, -1}, {1, 1, 0}, {1, 1, 1}
  };
  const bool both = wantInter && wantIntra;
  int off13[13] = {};
  if (useDense) {
    for (int d = 0; d < 13; ++d) off13[d] = HALF_OFF[d][0] * sx + HALF_OFF[d][1] * sy + HALF_OFF[d][2];
  }
  const uint64_t htMask = useDense ? 0ull : (uint64_t)(htSize - 1);

  for (int cid = 0; cid < numCells; ++cid) {
    // 1) Self cell scan
    {
      const int b0 = cellStart[cid], e0 = cellStart[cid + 1];
      if (e0 - b0 >= 2 && (wantIntra || cellChain[cid] < 0)) {
        const bool sameCell = (cellChain[cid] >= 0);
        for (int i = b0; i < e0; ++i) {
          const uint8_t fi = both ? FL[i] : 0u;
          if (both && sameCell && (fi & 2u) == 0) continue;
          const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
          const int chi = CH[i], ai = AT[i];
          const __m512d vxi = _mm512_set1_pd(xi), vyi = _mm512_set1_pd(yi);
          const __m512d vzi = _mm512_set1_pd(zi), vrsi = _mm512_set1_pd(rsi);
          int j = i + 1;
          for (; j + 8 <= e0; j += 8) {
            const __m512d dx = _mm512_sub_pd(vxi, _mm512_loadu_pd(X + j));
            const __m512d dy = _mm512_sub_pd(vyi, _mm512_loadu_pd(Y + j));
            const __m512d dz = _mm512_sub_pd(vzi, _mm512_loadu_pd(Z + j));
            const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                             _mm512_mul_pd(dz, dz));
            const __m512d cut = _mm512_add_pd(vrsi, _mm512_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, _mm512_mul_pd(cut, cut), _CMP_LT_OQ);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (sameCell) {
                if (!both || (FL[jj] & 2u)) rawIntra.push_back({ai, AT[jj]});
              } else if (chi == CH[jj]) {
                if (wantIntra && (!both || (fi & FL[jj] & 2u))) rawIntra.push_back({ai, AT[jj]});
              } else {
                if (wantInter && (!both || (fi & FL[jj] & 1u))) rawInter.push_back({ai, AT[jj]});
              }
            }
          }
          const int rem = e0 - j;
          if (rem >= 5) {
            const __m512d dx = _mm512_sub_pd(vxi, _mm512_loadu_pd(X + j));
            const __m512d dy = _mm512_sub_pd(vyi, _mm512_loadu_pd(Y + j));
            const __m512d dz = _mm512_sub_pd(vzi, _mm512_loadu_pd(Z + j));
            const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                             _mm512_mul_pd(dz, dz));
            const __m512d cut = _mm512_add_pd(vrsi, _mm512_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, _mm512_mul_pd(cut, cut), _CMP_LT_OQ)
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (sameCell) {
                if (!both || (FL[jj] & 2u)) rawIntra.push_back({ai, AT[jj]});
              } else if (chi == CH[jj]) {
                if (wantIntra && (!both || (fi & FL[jj] & 2u))) rawIntra.push_back({ai, AT[jj]});
              } else {
                if (wantInter && (!both || (fi & FL[jj] & 1u))) rawInter.push_back({ai, AT[jj]});
              }
            }
          } else if (rem >= 2) {
            const __m256d dx = _mm256_sub_pd(_mm512_castpd512_pd256(vxi), _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(_mm512_castpd512_pd256(vyi), _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(_mm512_castpd512_pd256(vzi), _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(_mm512_castpd512_pd256(vrsi), _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ))
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (sameCell) {
                if (!both || (FL[jj] & 2u)) rawIntra.push_back({ai, AT[jj]});
              } else if (chi == CH[jj]) {
                if (wantIntra && (!both || (fi & FL[jj] & 2u))) rawIntra.push_back({ai, AT[jj]});
              } else {
                if (wantInter && (!both || (fi & FL[jj] & 1u))) rawInter.push_back({ai, AT[jj]});
              }
            }
          } else if (rem == 1) {
            const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
            const double cut = rsi + RS[j];
            if ((dx * dx + dy * dy) + dz * dz < cut * cut) {
              if (sameCell) {
                if (!both || (FL[j] & 2u)) rawIntra.push_back({ai, AT[j]});
              } else if (chi == CH[j]) {
                if (wantIntra && (!both || (fi & FL[j] & 2u))) rawIntra.push_back({ai, AT[j]});
              } else {
                if (wantInter && (!both || (fi & FL[j] & 1u))) rawInter.push_back({ai, AT[j]});
              }
            }
          }
        }
      }
    }

    // 2) Half-shell neighbor cell scans
    const int b1 = cellStart[cid], e1 = cellStart[cid + 1];
    const int ch1 = cellChain[cid];
    for (int d = 0; d < 13; ++d) {
      int nb = -1;
      if (useDense) {
        nb = denseGrid[cellGridIdx[cid] + off13[d]];
      } else {
        const CellKey& k = cellKeys[cid];
        const int64_t nx = k.x + HALF_OFF[d][0], ny = k.y + HALF_OFF[d][1], nz = k.z + HALF_OFF[d][2];
        if (nx < 0 || ny < 0 || nz < 0) continue;
        const uint64_t want = (((uint64_t)nx << 42) | ((uint64_t)ny << 21) | (uint64_t)nz) + 1ull;
        uint64_t slot = hashCellKey(nx, ny, nz) & htMask;
        for (;;) {
          const uint64_t cur = htKey[slot];
          if (cur == 0ull) break;
          if (cur == want) { nb = htCid[slot]; break; }
          slot = (slot + 1) & htMask;
        }
      }
      if (nb < 0) continue;

      const int ch2 = cellChain[nb];
      const bool allSame = (ch1 >= 0 && ch1 == ch2);
      const bool allDiff = (ch1 >= 0 && ch2 >= 0 && ch1 != ch2);
      if (!wantIntra && allSame) continue;
      if (!wantInter && allDiff) continue;
      const int b2 = cellStart[nb], e2 = cellStart[nb + 1];

      if (allSame) {
        for (int i = b1; i < e1; ++i) {
          if (both && (FL[i] & 2u) == 0) continue;
          const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
          const int ai = AT[i];
          const __m512d vxi = _mm512_set1_pd(xi), vyi = _mm512_set1_pd(yi);
          const __m512d vzi = _mm512_set1_pd(zi), vrsi = _mm512_set1_pd(rsi);
          int j = b2;
          for (; j + 8 <= e2; j += 8) {
            const __m512d dx = _mm512_sub_pd(vxi, _mm512_loadu_pd(X + j));
            const __m512d dy = _mm512_sub_pd(vyi, _mm512_loadu_pd(Y + j));
            const __m512d dz = _mm512_sub_pd(vzi, _mm512_loadu_pd(Z + j));
            const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                             _mm512_mul_pd(dz, dz));
            const __m512d cut = _mm512_add_pd(vrsi, _mm512_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, _mm512_mul_pd(cut, cut), _CMP_LT_OQ);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (!both || (FL[jj] & 2u)) {
                const int aj = AT[jj];
                rawIntra.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          }
          const int rem = e2 - j;
          if (rem >= 5) {
            const __m512d dx = _mm512_sub_pd(vxi, _mm512_loadu_pd(X + j));
            const __m512d dy = _mm512_sub_pd(vyi, _mm512_loadu_pd(Y + j));
            const __m512d dz = _mm512_sub_pd(vzi, _mm512_loadu_pd(Z + j));
            const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                             _mm512_mul_pd(dz, dz));
            const __m512d cut = _mm512_add_pd(vrsi, _mm512_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, _mm512_mul_pd(cut, cut), _CMP_LT_OQ)
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (!both || (FL[jj] & 2u)) {
                const int aj = AT[jj];
                rawIntra.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          } else if (rem >= 2) {
            const __m256d dx = _mm256_sub_pd(_mm512_castpd512_pd256(vxi), _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(_mm512_castpd512_pd256(vyi), _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(_mm512_castpd512_pd256(vzi), _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(_mm512_castpd512_pd256(vrsi), _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ))
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (!both || (FL[jj] & 2u)) {
                const int aj = AT[jj];
                rawIntra.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          } else if (rem == 1) {
            const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
            const double cut = rsi + RS[j];
            if ((dx * dx + dy * dy) + dz * dz < cut * cut && (!both || (FL[j] & 2u))) {
              const int aj = AT[j];
              rawIntra.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
            }
          }
        }
      } else if (allDiff) {
        for (int i = b1; i < e1; ++i) {
          if (both && (FL[i] & 1u) == 0) continue;
          const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
          const int ai = AT[i];
          const __m512d vxi = _mm512_set1_pd(xi), vyi = _mm512_set1_pd(yi);
          const __m512d vzi = _mm512_set1_pd(zi), vrsi = _mm512_set1_pd(rsi);
          int j = b2;
          for (; j + 8 <= e2; j += 8) {
            const __m512d dx = _mm512_sub_pd(vxi, _mm512_loadu_pd(X + j));
            const __m512d dy = _mm512_sub_pd(vyi, _mm512_loadu_pd(Y + j));
            const __m512d dz = _mm512_sub_pd(vzi, _mm512_loadu_pd(Z + j));
            const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                             _mm512_mul_pd(dz, dz));
            const __m512d cut = _mm512_add_pd(vrsi, _mm512_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, _mm512_mul_pd(cut, cut), _CMP_LT_OQ);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (!both || (FL[jj] & 1u)) {
                const int aj = AT[jj];
                rawInter.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          }
          const int rem = e2 - j;
          if (rem >= 5) {
            const __m512d dx = _mm512_sub_pd(vxi, _mm512_loadu_pd(X + j));
            const __m512d dy = _mm512_sub_pd(vyi, _mm512_loadu_pd(Y + j));
            const __m512d dz = _mm512_sub_pd(vzi, _mm512_loadu_pd(Z + j));
            const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                             _mm512_mul_pd(dz, dz));
            const __m512d cut = _mm512_add_pd(vrsi, _mm512_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, _mm512_mul_pd(cut, cut), _CMP_LT_OQ)
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (!both || (FL[jj] & 1u)) {
                const int aj = AT[jj];
                rawInter.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          } else if (rem >= 2) {
            const __m256d dx = _mm256_sub_pd(_mm512_castpd512_pd256(vxi), _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(_mm512_castpd512_pd256(vyi), _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(_mm512_castpd512_pd256(vzi), _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(_mm512_castpd512_pd256(vrsi), _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ))
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              if (!both || (FL[jj] & 1u)) {
                const int aj = AT[jj];
                rawInter.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          } else if (rem == 1) {
            const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
            const double cut = rsi + RS[j];
            if ((dx * dx + dy * dy) + dz * dz < cut * cut && (!both || (FL[j] & 1u))) {
              const int aj = AT[j];
              rawInter.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
            }
          }
        }
      } else {
        for (int i = b1; i < e1; ++i) {
          const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
          const int chi = CH[i], ai = AT[i];
          const uint8_t fi = both ? FL[i] : 0u;
          const __m512d vxi = _mm512_set1_pd(xi), vyi = _mm512_set1_pd(yi);
          const __m512d vzi = _mm512_set1_pd(zi), vrsi = _mm512_set1_pd(rsi);
          int j = b2;
          for (; j + 8 <= e2; j += 8) {
            const __m512d dx = _mm512_sub_pd(vxi, _mm512_loadu_pd(X + j));
            const __m512d dy = _mm512_sub_pd(vyi, _mm512_loadu_pd(Y + j));
            const __m512d dz = _mm512_sub_pd(vzi, _mm512_loadu_pd(Z + j));
            const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                             _mm512_mul_pd(dz, dz));
            const __m512d cut = _mm512_add_pd(vrsi, _mm512_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, _mm512_mul_pd(cut, cut), _CMP_LT_OQ);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              const int aj = AT[jj];
              const RawPair rp = ai < aj ? RawPair{ai, aj} : RawPair{aj, ai};
              if (chi == CH[jj]) {
                if (wantIntra && (!both || (fi & FL[jj] & 2u))) rawIntra.push_back(rp);
              } else {
                if (wantInter && (!both || (fi & FL[jj] & 1u))) rawInter.push_back(rp);
              }
            }
          }
          const int rem = e2 - j;
          if (rem >= 5) {
            const __m512d dx = _mm512_sub_pd(vxi, _mm512_loadu_pd(X + j));
            const __m512d dy = _mm512_sub_pd(vyi, _mm512_loadu_pd(Y + j));
            const __m512d dz = _mm512_sub_pd(vzi, _mm512_loadu_pd(Z + j));
            const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                             _mm512_mul_pd(dz, dz));
            const __m512d cut = _mm512_add_pd(vrsi, _mm512_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, _mm512_mul_pd(cut, cut), _CMP_LT_OQ)
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              const int aj = AT[jj];
              const RawPair rp = ai < aj ? RawPair{ai, aj} : RawPair{aj, ai};
              if (chi == CH[jj]) {
                if (wantIntra && (!both || (fi & FL[jj] & 2u))) rawIntra.push_back(rp);
              } else {
                if (wantInter && (!both || (fi & FL[jj] & 1u))) rawInter.push_back(rp);
              }
            }
          } else if (rem >= 2) {
            const __m256d dx = _mm256_sub_pd(_mm512_castpd512_pd256(vxi), _mm256_loadu_pd(X + j));
            const __m256d dy = _mm256_sub_pd(_mm512_castpd512_pd256(vyi), _mm256_loadu_pd(Y + j));
            const __m256d dz = _mm256_sub_pd(_mm512_castpd512_pd256(vzi), _mm256_loadu_pd(Z + j));
            const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                             _mm256_mul_pd(dz, dz));
            const __m256d cut = _mm256_add_pd(_mm512_castpd512_pd256(vrsi), _mm256_loadu_pd(RS + j));
            unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_mul_pd(cut, cut), _CMP_LT_OQ))
                            & ((1u << rem) - 1u);
            while (mask) {
              const int jj = j + __builtin_ctz(mask);
              mask &= mask - 1;
              const int aj = AT[jj];
              const RawPair rp = ai < aj ? RawPair{ai, aj} : RawPair{aj, ai};
              if (chi == CH[jj]) {
                if (wantIntra && (!both || (fi & FL[jj] & 2u))) rawIntra.push_back(rp);
              } else {
                if (wantInter && (!both || (fi & FL[jj] & 1u))) rawInter.push_back(rp);
              }
            }
          } else if (rem == 1) {
            const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
            const double cut = rsi + RS[j];
            if ((dx * dx + dy * dy) + dz * dz < cut * cut) {
              const int aj = AT[j];
              const RawPair rp = ai < aj ? RawPair{ai, aj} : RawPair{aj, ai};
              if (chi == CH[j]) {
                if (wantIntra && (!both || (fi & FL[j] & 2u))) rawIntra.push_back(rp);
              } else {
                if (wantInter && (!both || (fi & FL[j] & 1u))) rawInter.push_back(rp);
              }
            }
          }
        }
      }
    }
  }
}

// Non-FMA 8-wide AVX-512F Verlet VDW pair-list evaluation (SIMD sqrt/div on hits, ascending-lane scalar accumulation).
BE2STEER_AVX512F_FN double evalVdwPairListAvx512F(const double* c, const VdwPairList& pairs, double* grad,
                                                  double weight) {
  BE2STEER_FP_CONTRACT_OFF_BLOCK
  double total = 0.0;
  const bool doGrad = (grad != nullptr && weight != 0.0);
  const size_t nPairs = pairs.b3.size();
  const int* b3 = pairs.b3.data();
  const double* mD = pairs.minD.data();
  const double* mD2 = pairs.minD2.data();
  const __m512d vEps = _mm512_set1_pd(1e-12);
  const __m512d vZero = _mm512_setzero_pd();
  const __m256d vEps4 = _mm256_set1_pd(1e-12);
  const __m256d vZero4 = _mm256_setzero_pd();
  if (!pairs.rowA3.empty() && nPairs >= pairs.rowA3.size() * 6) {
    const size_t nRows = pairs.rowA3.size();
    const int* rA3 = pairs.rowA3.data();
    const int* rSt = pairs.rowStart.data();
    for (size_t r = 0; r < nRows; ++r) {
      const int ia = rA3[r];
      const int beg = rSt[r], end = rSt[r + 1];
      const double ax = c[ia], ay = c[ia + 1], az = c[ia + 2];
      const __m128d axy = _mm_loadu_pd(c + ia);
      const __m512d vaz = _mm512_set1_pd(az);
      double gax = 0.0, gay = 0.0, gaz = 0.0;
      bool touchedA = false;
      int k = beg;
      for (; k + 8 <= end; k += 8) {
        const int b0 = b3[k], b1 = b3[k + 1], b2 = b3[k + 2], b3i = b3[k + 3];
        const __m128d r0 = _mm_sub_pd(axy, _mm_loadu_pd(c + b0));
        const __m128d r1 = _mm_sub_pd(axy, _mm_loadu_pd(c + b1));
        const __m128d r2 = _mm_sub_pd(axy, _mm_loadu_pd(c + b2));
        const __m128d r3 = _mm_sub_pd(axy, _mm_loadu_pd(c + b3i));
        const __m256d p02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r0), r2, 1);
        const __m256d p13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r1), r3, 1);
        const __m256d bz0 = _mm256_set_pd(c[b3i + 2], c[b2 + 2], c[b1 + 2], c[b0 + 2]);

        const int b4 = b3[k + 4], b5 = b3[k + 5], b6 = b3[k + 6], b7 = b3[k + 7];
        const __m128d r4 = _mm_sub_pd(axy, _mm_loadu_pd(c + b4));
        const __m128d r5 = _mm_sub_pd(axy, _mm_loadu_pd(c + b5));
        const __m128d r6 = _mm_sub_pd(axy, _mm_loadu_pd(c + b6));
        const __m128d r7 = _mm_sub_pd(axy, _mm_loadu_pd(c + b7));
        const __m256d p46 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r4), r6, 1);
        const __m256d p57 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r5), r7, 1);
        const __m256d bz1 = _mm256_set_pd(c[b7 + 2], c[b6 + 2], c[b5 + 2], c[b4 + 2]);

        const __m512d rx = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_unpacklo_pd(p02, p13)),
                                              _mm256_unpacklo_pd(p46, p57), 1);
        const __m512d ry = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_unpackhi_pd(p02, p13)),
                                              _mm256_unpackhi_pd(p46, p57), 1);
        const __m512d rz = _mm512_sub_pd(vaz, _mm512_insertf64x4(_mm512_castpd256_pd512(bz0), bz1, 1));
        const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(rx, rx), _mm512_mul_pd(ry, ry)),
                                         _mm512_mul_pd(rz, rz));
        unsigned mask = (unsigned)_mm512_cmp_pd_mask(d2, _mm512_loadu_pd(mD2 + k), _CMP_NGE_UQ);
        if (__builtin_expect(mask != 0, 0)) {
          const __m512d vd = _mm512_sqrt_pd(_mm512_add_pd(d2, vEps));
          const __m512d ve = _mm512_sub_pd(_mm512_loadu_pd(mD + k), vd);
          unsigned hit = mask & (unsigned)_mm512_cmp_pd_mask(ve, vZero, _CMP_NLE_UQ);
          if (hit) {
            alignas(64) double eb[8];
            _mm512_store_pd(eb, ve);
            if (doGrad) {
              if (!touchedA) { gax = grad[ia]; gay = grad[ia + 1]; gaz = grad[ia + 2]; touchedA = true; }
              alignas(64) double rxb[8], ryb[8], rzb[8], db[8];
              _mm512_store_pd(rxb, rx); _mm512_store_pd(ryb, ry); _mm512_store_pd(rzb, rz);
              _mm512_store_pd(db, vd);
              while (hit) {
                const int lane = __builtin_ctz(hit);
                hit &= hit - 1;
                total += eb[lane];
                const int ib = b3[k + lane];
                const double d = db[lane];
                const double fNeg = -weight / d, fPos = weight / d;
                gax += rxb[lane] * fNeg; gay += ryb[lane] * fNeg; gaz += rzb[lane] * fNeg;
                grad[ib] += rxb[lane] * fPos; grad[ib + 1] += ryb[lane] * fPos; grad[ib + 2] += rzb[lane] * fPos;
              }
            } else {
              while (hit) {
                const int lane = __builtin_ctz(hit);
                hit &= hit - 1;
                total += eb[lane];
              }
            }
          }
        }
      }
      if (k + 4 <= end) {
        const int b0 = b3[k], b1 = b3[k + 1], b2 = b3[k + 2], b3i = b3[k + 3];
        const __m128d r0 = _mm_sub_pd(axy, _mm_loadu_pd(c + b0));
        const __m128d r1 = _mm_sub_pd(axy, _mm_loadu_pd(c + b1));
        const __m128d r2 = _mm_sub_pd(axy, _mm_loadu_pd(c + b2));
        const __m128d r3 = _mm_sub_pd(axy, _mm_loadu_pd(c + b3i));
        const __m256d p02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r0), r2, 1);
        const __m256d p13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r1), r3, 1);
        const __m256d rx = _mm256_unpacklo_pd(p02, p13);
        const __m256d ry = _mm256_unpackhi_pd(p02, p13);
        const __m256d rz = _mm256_sub_pd(_mm512_castpd512_pd256(vaz),
                                         _mm256_set_pd(c[b3i + 2], c[b2 + 2], c[b1 + 2], c[b0 + 2]));
        const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rx, rx), _mm256_mul_pd(ry, ry)),
                                         _mm256_mul_pd(rz, rz));
        unsigned mask = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, _mm256_loadu_pd(mD2 + k), _CMP_NGE_UQ));
        if (__builtin_expect(mask != 0, 0)) {
          const __m256d vd = _mm256_sqrt_pd(_mm256_add_pd(d2, vEps4));
          const __m256d ve = _mm256_sub_pd(_mm256_loadu_pd(mD + k), vd);
          unsigned hit = mask & (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(ve, vZero4, _CMP_NLE_UQ));
          if (hit) {
            alignas(32) double eb[4];
            _mm256_store_pd(eb, ve);
            if (doGrad) {
              if (!touchedA) { gax = grad[ia]; gay = grad[ia + 1]; gaz = grad[ia + 2]; touchedA = true; }
              alignas(32) double rxb[4], ryb[4], rzb[4], db[4];
              _mm256_store_pd(rxb, rx); _mm256_store_pd(ryb, ry); _mm256_store_pd(rzb, rz);
              _mm256_store_pd(db, vd);
              while (hit) {
                const int lane = __builtin_ctz(hit);
                hit &= hit - 1;
                total += eb[lane];
                const int ib = b3[k + lane];
                const double d = db[lane];
                const double fNeg = -weight / d, fPos = weight / d;
                gax += rxb[lane] * fNeg; gay += ryb[lane] * fNeg; gaz += rzb[lane] * fNeg;
                grad[ib] += rxb[lane] * fPos; grad[ib + 1] += ryb[lane] * fPos; grad[ib + 2] += rzb[lane] * fPos;
              }
            } else {
              while (hit) {
                const int lane = __builtin_ctz(hit);
                hit &= hit - 1;
                total += eb[lane];
              }
            }
          }
        }
        k += 4;
      }
      for (; k < end; ++k) {
        const int ib = b3[k];
        const double rx = ax - c[ib], ry = ay - c[ib + 1], rz = az - c[ib + 2];
        const double d2 = (rx * rx + ry * ry) + rz * rz;
        if (d2 >= mD2[k]) continue;
        const double d = std::sqrt(d2 + 1e-12);
        const double e = mD[k] - d;
        if (e <= 0.0) continue;
        total += e;
        if (doGrad) {
          if (!touchedA) { gax = grad[ia]; gay = grad[ia + 1]; gaz = grad[ia + 2]; touchedA = true; }
          const double fNeg = -weight / d, fPos = weight / d;
          gax += rx * fNeg; gay += ry * fNeg; gaz += rz * fNeg;
          grad[ib] += rx * fPos; grad[ib + 1] += ry * fPos; grad[ib + 2] += rz * fPos;
        }
      }
      if (touchedA) { grad[ia] = gax; grad[ia + 1] = gay; grad[ia + 2] = gaz; }
    }
    return total;
  }

  return evalVdwPairListAvx2(c, pairs, grad, weight);
}

// Non-FMA 8-wide AVX-512F rigidAlignInto coordinate transform + fr() loop.
BE2STEER_AVX512F_FN void rigidAlignTransformAvx512F(const double* x, double* out, int atoms,
                                                    const double centre[3], const double r[9],
                                                    const double centreTarget[3]) noexcept {
  BE2STEER_FP_CONTRACT_OFF_BLOCK
  const __m512d vZero = _mm512_setzero_pd();
  const __m512d vcx = _mm512_set1_pd(centre[0]), vcy = _mm512_set1_pd(centre[1]), vcz = _mm512_set1_pd(centre[2]);
  const __m512d vctx = _mm512_set1_pd(centreTarget[0]), vcty = _mm512_set1_pd(centreTarget[1]),
                vctz = _mm512_set1_pd(centreTarget[2]);
  const __m512d vr0 = _mm512_set1_pd(r[0]), vr1 = _mm512_set1_pd(r[1]), vr2 = _mm512_set1_pd(r[2]);
  const __m512d vr3 = _mm512_set1_pd(r[3]), vr4 = _mm512_set1_pd(r[4]), vr5 = _mm512_set1_pd(r[5]);
  const __m512d vr6 = _mm512_set1_pd(r[6]), vr7 = _mm512_set1_pd(r[7]), vr8 = _mm512_set1_pd(r[8]);

  const __m512i ix01 = _mm512_set_epi64(0, 0, 15, 12, 9, 6, 3, 0);
  const __m512i ix2  = _mm512_set_epi64(13, 10, 5, 4, 3, 2, 1, 0);
  const __m512i iy01 = _mm512_set_epi64(0, 0, 0, 13, 10, 7, 4, 1);
  const __m512i iy2  = _mm512_set_epi64(14, 11, 8, 4, 3, 2, 1, 0);
  const __m512i iz01 = _mm512_set_epi64(0, 0, 0, 14, 11, 8, 5, 2);
  const __m512i iz2  = _mm512_set_epi64(15, 12, 9, 4, 3, 2, 1, 0);

  const __m512i io0xy = _mm512_set_epi64(10, 2, 0, 9, 1, 0, 8, 0);
  const __m512i io0z  = _mm512_set_epi64(7, 6, 9, 4, 3, 8, 1, 0);
  const __m512i io1xy = _mm512_set_epi64(5, 0, 12, 4, 0, 11, 3, 0);
  const __m512i io1z  = _mm512_set_epi64(7, 12, 5, 4, 11, 2, 1, 10);
  const __m512i io2xy = _mm512_set_epi64(0, 15, 7, 0, 14, 6, 0, 13);
  const __m512i io2z  = _mm512_set_epi64(15, 6, 5, 14, 3, 2, 13, 0);

  int atom = 0;
  for (; atom + 8 <= atoms; atom += 8) {
    const double* xp = x + (size_t)atom * 3;
    const __m512d v0 = _mm512_loadu_pd(xp + 0);
    const __m512d v1 = _mm512_loadu_pd(xp + 8);
    const __m512d v2 = _mm512_loadu_pd(xp + 16);

    const __m512d dx = _mm512_sub_pd(_mm512_permutex2var_pd(_mm512_permutex2var_pd(v0, ix01, v1), ix2, v2), vcx);
    const __m512d dy = _mm512_sub_pd(_mm512_permutex2var_pd(_mm512_permutex2var_pd(v0, iy01, v1), iy2, v2), vcy);
    const __m512d dz = _mm512_sub_pd(_mm512_permutex2var_pd(_mm512_permutex2var_pd(v0, iz01, v1), iz2, v2), vcz);

    const __m512d tx = _mm512_add_pd(
        _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vZero, _mm512_mul_pd(dx, vr0)), _mm512_mul_pd(dy, vr1)),
                      _mm512_mul_pd(dz, vr2)),
        vctx);
    const __m512d ty = _mm512_add_pd(
        _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vZero, _mm512_mul_pd(dx, vr3)), _mm512_mul_pd(dy, vr4)),
                      _mm512_mul_pd(dz, vr5)),
        vcty);
    const __m512d tz = _mm512_add_pd(
        _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vZero, _mm512_mul_pd(dx, vr6)), _mm512_mul_pd(dy, vr7)),
                      _mm512_mul_pd(dz, vr8)),
        vctz);
    const __m512d ox = _mm512_cvtps_pd(_mm512_cvtpd_ps(tx));
    const __m512d oy = _mm512_cvtps_pd(_mm512_cvtpd_ps(ty));
    const __m512d oz = _mm512_cvtps_pd(_mm512_cvtpd_ps(tz));

    double* op = out + (size_t)atom * 3;
    _mm512_storeu_pd(op + 0, _mm512_permutex2var_pd(_mm512_permutex2var_pd(ox, io0xy, oy), io0z, oz));
    _mm512_storeu_pd(op + 8, _mm512_permutex2var_pd(_mm512_permutex2var_pd(ox, io1xy, oy), io1z, oz));
    _mm512_storeu_pd(op + 16, _mm512_permutex2var_pd(_mm512_permutex2var_pd(ox, io2xy, oy), io2z, oz));
  }
  for (; atom < atoms; ++atom) {
    const double dx = x[atom * 3] - centre[0], dy = x[atom * 3 + 1] - centre[1], dz = x[atom * 3 + 2] - centre[2];
    out[atom * 3] = fr((((0.0 + dx * r[0]) + dy * r[1]) + dz * r[2]) + centreTarget[0]);
    out[atom * 3 + 1] = fr((((0.0 + dx * r[3]) + dy * r[4]) + dz * r[5]) + centreTarget[1]);
    out[atom * 3 + 2] = fr((((0.0 + dx * r[6]) + dy * r[7]) + dz * r[8]) + centreTarget[2]);
  }
}
#endif

// Reusable per-thread spatial hash + Verlet workspace (zero per-call heap churn)
struct SpatialWorkspace {
  // Tier-1: Halo dense 3D grid (O(1) L1-cache lookup with zero hashing when bbox <= 8*M+4096 cells)
  std::vector<int> denseGrid, denseUsed, cellGridIdx;
  // Tier-2: Inline-key 64-bit open-addressed spatial hash (<=25% load factor, O(M) for arbitrary huge bboxes)
  std::vector<uint64_t> htKey;  // packed (cx, cy, cz) + 1; 0 = empty
  std::vector<int> htCid, htUsed;
  std::vector<CellKey> cellKeys;

  std::vector<int> cellCount, cellStart, cellFill, cellChain, atomCell;

  // Cell-packed SoA arrays for cache-friendly, indirect-free inner cell-pair loops
  std::vector<double> px, py, pz, prad, pradS;
  std::vector<int> pchain, patom;
  std::vector<uint8_t> pflags;  // bit 0: interEligible, bit 1: polyEligible

  // Raw unordered half-shell candidates + counting sort buffers for canonical (a, b) ordering
  std::vector<RawPair> rawInter, rawIntra, smallSort;
  std::vector<int> deg, head, sortedB;

  // Scratch for SymmetricChainCOM and standalone energy()/energies()/nearPairs()
  std::vector<double> com, count, gcom;
  std::vector<int> tmpAtoms;
  std::vector<FlatParams> tmpFps;
  std::vector<SpecKind> tmpKinds;
  std::vector<double> tmpEn, tmpEc;

  // Verlet cache (used during steeredSample across gs=0,5,10,15 and FK->GD(gs=0), and fkcSample tN->tC)
  struct VerletChannel {
    bool valid = false;
    double builtS = std::numeric_limits<double>::quiet_NaN();
    double skin = 0.0;
    VdwPairList pairs;
  };
  std::vector<double> verletRef;   // snapshot coords (3 * nPad) at build time
  std::vector<int> verletAtoms;    // union eligible atoms covered by verletRef
  VerletChannel vInter, vIntra;

  struct GridInfo {
    bool useDense = false;
    int numCells = 0;
    int sx = 0, sy = 0;
  };

  void invalidateVerlet() {
    vInter.valid = false;
    vIntra.valid = false;
  }

  // Sort raw unordered pairs (a < b) into canonical ascending (a, b) order inside `head`/`sortedB`.
  void bucketSortRaw(int nPad, const std::vector<RawPair>& raw) {
    deg.assign(nPad, 0);
    for (const RawPair& p : raw) ++deg[p.a];
    head.resize(nPad + 1);
    int total = 0;
    for (int a = 0; a < nPad; ++a) { head[a] = total; total += deg[a]; }
    head[nPad] = total;
    sortedB.resize(total);
    for (int a = 0; a < nPad; ++a) deg[a] = head[a];
    for (const RawPair& p : raw) sortedB[deg[p.a]++] = p.b;
  }

  // Walk raw unordered pairs (a < b) in canonical ascending (a, b) order with optional sorted exclusion lists removed.
  template <class Fn>
  void forEachCanonicalPair(int nPad, const std::vector<RawPair>& raw, const std::vector<std::vector<int>>* ex, Fn&& fn) {
    if (raw.empty()) return;
    // Sparse fast-path: skip O(nPad) bucket-sort zeroing/scan when pair count is small relative to nPad.
    if (raw.size() <= 128 || raw.size() * 4 < (size_t)nPad) {
      smallSort = raw;
      std::sort(smallSort.begin(), smallSort.end(), [](const RawPair& x, const RawPair& y) {
        return x.a != y.a ? x.a < y.a : x.b < y.b;
      });
      size_t q = 0;
      const size_t R = smallSort.size();
      while (q < R) {
        const int a = smallSort[q].a;
        if (!ex || a >= (int)ex->size() || (*ex)[a].empty()) {
          while (q < R && smallSort[q].a == a) { fn(a, smallSort[q].b); ++q; }
        } else {
          const auto& mine = (*ex)[a];
          const size_t exN = mine.size();
          size_t at = 0;
          while (q < R && smallSort[q].a == a) {
            const int b = smallSort[q++].b;
            while (at < exN && mine[at] < b) ++at;
            if (at < exN && mine[at] == b) continue;
            fn(a, b);
          }
        }
      }
      return;
    }
    bucketSortRaw(nPad, raw);
    for (int a = 0; a < nPad; ++a) {
      const int lo = head[a], hi = head[a + 1];
      if (lo == hi) continue;
      if (hi - lo > 1) {
        if (hi - lo <= 16) {
          for (int i = lo + 1; i < hi; ++i) {
            const int key = sortedB[i];
            int j = i - 1;
            while (j >= lo && sortedB[j] > key) { sortedB[j + 1] = sortedB[j]; --j; }
            sortedB[j + 1] = key;
          }
        } else {
          std::sort(sortedB.begin() + lo, sortedB.begin() + hi);
        }
      }
      if (!ex || a >= (int)ex->size() || (*ex)[a].empty()) {
        for (int q = lo; q < hi; ++q) fn(a, sortedB[q]);
      } else {
        const auto& mine = (*ex)[a];
        const size_t exN = mine.size();
        size_t at = 0;
        for (int q = lo; q < hi; ++q) {
          const int b = sortedB[q];
          while (at < exN && mine[at] < b) ++at;
          if (at < exN && mine[at] == b) continue;
          fn(a, b);
        }
      }
    }
  }

  void canonicalizeAndFilter(int nPad, const std::vector<RawPair>& raw, const std::vector<std::vector<int>>& ex,
                             const std::vector<double>& radius, double s, std::vector<VdwPair>& out) {
    out.clear();
    if (raw.empty()) return;
    out.reserve(raw.size());
    forEachCanonicalPair(nPad, raw, &ex, [&](int a, int b) {
      const double minD = (radius[a] + radius[b]) * s;
      out.push_back({a * 3, b * 3, minD, safeMin2(minD)});
    });
  }

  void canonicalizeAndFilter(int nPad, const std::vector<RawPair>& raw, const std::vector<std::vector<int>>& ex,
                             const std::vector<double>& radius, double s, VdwPairList& out) {
    out.clear();
    if (raw.empty()) return;
    // SIMD row offsets are int. A larger list can still use the scalar loop.
    if (simdLevel() == 0 || raw.size() > (size_t)std::numeric_limits<int>::max()) {
      canonicalizeAndFilter(nPad, raw, ex, radius, s, out.scalar);
      return;
    }
    const size_t cap = raw.size();
    out.a3.resize(cap);
    out.b3.resize(cap);
    out.minD.resize(cap);
    out.minD2.resize(cap);
    const size_t rowCap = std::min<size_t>((size_t)std::max(0, nPad), cap) + 1;
    out.rowA3.reserve(rowCap);
    out.rowStart.reserve(rowCap);
    int* pa3 = out.a3.data();
    int* pb3 = out.b3.data();
    double* pmD = out.minD.data();
    double* pmD2 = out.minD2.data();
    size_t cnt = 0;
    int prevA3 = -1;
    forEachCanonicalPair(nPad, raw, &ex, [&](int a, int b) {
      const int a3 = a * 3;
      const double minD = (radius[a] + radius[b]) * s;
      if (a3 != prevA3) {
        out.rowA3.push_back(a3);
        out.rowStart.push_back((int)cnt);
        prevA3 = a3;
      }
      pa3[cnt] = a3;
      pb3[cnt] = b * 3;
      pmD[cnt] = minD;
      pmD2[cnt] = safeMin2(minD);
      ++cnt;
    });
    out.a3.resize(cnt);
    out.b3.resize(cnt);
    out.minD.resize(cnt);
    out.minD2.resize(cnt);
    if (!out.rowA3.empty()) out.rowStart.push_back((int)cnt);
  }

  // Direct canonicalize + exclusion filter + overlapPair evaluation (zero VdwPair buffer traffic for non-Verlet calls!)
  BE2STEER_NO_FMA_ATTR
  double canonicalizeAndEval(int nPad, const std::vector<RawPair>& raw, const std::vector<std::vector<int>>& ex,
                             const std::vector<double>& radius, double s, const double* c, double* grad, double weight) {
    BE2STEER_FP_CONTRACT_OFF_BLOCK
    if (raw.empty()) return 0.0;
    double total = 0.0;
    const bool doGrad = (grad != nullptr && weight != 0.0);
    forEachCanonicalPair(nPad, raw, &ex, [&](int a, int b) {
      const int a3 = a * 3, b3 = b * 3;
      const double rx = c[a3] - c[b3], ry = c[a3 + 1] - c[b3 + 1], rz = c[a3 + 2] - c[b3 + 2];
      const double d2 = rx * rx + ry * ry + rz * rz;
      const double minD = (radius[a] + radius[b]) * s;
      if (d2 >= safeMin2(minD)) return;
      const double d = std::sqrt(d2 + 1e-12);
      const double e = minD - d;
      if (e <= 0.0) return;
      total += e;
      if (doGrad) {
        const double fNeg = -weight / d, fPos = weight / d;
        grad[a3] += rx * fNeg; grad[a3 + 1] += ry * fNeg; grad[a3 + 2] += rz * fNeg;
        grad[b3] += rx * fPos; grad[b3 + 1] += ry * fPos; grad[b3 + 2] += rz * fPos;
      }
    });
    return total;
  }

  // Build Tier-1 halo dense 3D grid or Tier-2 inline-key 64-bit open-addressed spatial hash.
  // Returns false if bounding box exceeds 21-bit cell coordinates (> 5.8M Angstroms), requiring O(M^2) fallback.
  bool buildGrid(const double* c, const std::vector<int>& atoms, const std::vector<int>* chain,
                 double cellCut, GridInfo& g) {
    const size_t M = atoms.size();
    double lo[3] = {INF, INF, INF}, hi[3] = {-INF, -INF, -INF};
    for (size_t i = 0; i < M; ++i) {
      const int a3 = atoms[i] * 3;
      const double x = c[a3], y = c[a3 + 1], z = c[a3 + 2];
      if (x < lo[0]) lo[0] = x;
      if (x > hi[0]) hi[0] = x;
      if (y < lo[1]) lo[1] = y;
      if (y > hi[1]) hi[1] = y;
      if (z < lo[2]) lo[2] = z;
      if (z > hi[2]) hi[2] = z;
    }

    const double cell = cellCut * (1.0 + 1e-9) + 1e-9;
    const double invCell = 1.0 / cell;
    int64_t dim[3] = {1, 1, 1};
    if (!std::isfinite(invCell) || !(invCell > 0.0)) return false;
    for (int d = 0; d < 3; ++d) {
      const double span = hi[d] - lo[d];
      if (!std::isfinite(span) || span * invCell >= (double)((1ll << 21) - 2)) return false;
      dim[d] = (int64_t)std::floor(span * invCell) + 1;
      if (dim[d] < 1) dim[d] = 1;
    }

    const int64_t gx = dim[0] + 2, gy = dim[1] + 2, gz = dim[2] + 2;
    const int64_t denseLimit = std::max<int64_t>(131072, 16 * (int64_t)M + 4096);
    g.useDense = (gx <= 512 && gy <= 512 && gz <= 512 && gx * gy * gz <= denseLimit);
    cellCount.clear();
    if (chain) cellChain.clear();
    atomCell.resize(M);

    if (g.useDense) {
      const size_t gTotal = (size_t)(gx * gy * gz);
      if (denseGrid.size() < gTotal) { denseGrid.assign(gTotal, -1); denseUsed.clear(); }
      else { for (int idx : denseUsed) denseGrid[idx] = -1; denseUsed.clear(); }
      cellGridIdx.clear();
      g.sy = (int)gz;
      g.sx = (int)(gy * gz);
      const int maxX = (int)dim[0] - 1, maxY = (int)dim[1] - 1, maxZ = (int)dim[2] - 1;
      for (size_t i = 0; i < M; ++i) {
        const int a = atoms[i], a3 = a * 3;
        // (c - lo) * invCell >= 0 guaranteed by lo = min(c), so truncation == floor with zero libm call;
        // clamp both ends to [0, dim - 1] so rounding edge cases never index out of bounds.
        int cx = std::clamp((int)((c[a3] - lo[0]) * invCell), 0, maxX);
        int cy = std::clamp((int)((c[a3 + 1] - lo[1]) * invCell), 0, maxY);
        int cz = std::clamp((int)((c[a3 + 2] - lo[2]) * invCell), 0, maxZ);
        const int gIdx = (cx + 1) * g.sx + (cy + 1) * g.sy + (cz + 1);
        int cid = denseGrid[gIdx];
        if (cid < 0) {
          cid = (int)cellCount.size();
          denseGrid[gIdx] = cid;
          denseUsed.push_back(gIdx);
          cellGridIdx.push_back(gIdx);
          cellCount.push_back(1);
          if (chain) cellChain.push_back((*chain)[a]);
        } else {
          ++cellCount[cid];
          if (chain && cellChain[cid] != (*chain)[a]) cellChain[cid] = -1;
        }
        atomCell[i] = cid;
      }
    } else {
      size_t htSize = 64;
      while (htSize < M * 4 + 16) htSize <<= 1;
      const uint64_t htMask = (uint64_t)(htSize - 1);
      if (htKey.size() != htSize) { htKey.assign(htSize, 0ull); htCid.resize(htSize); htUsed.clear(); }
      else { for (int slot : htUsed) htKey[slot] = 0ull; htUsed.clear(); }
      cellKeys.clear();
      const int64_t maxX = dim[0] - 1, maxY = dim[1] - 1, maxZ = dim[2] - 1;
      for (size_t i = 0; i < M; ++i) {
        const int a = atoms[i], a3 = a * 3;
        const int64_t cx = std::clamp<int64_t>((int64_t)((c[a3] - lo[0]) * invCell), 0, maxX);
        const int64_t cy = std::clamp<int64_t>((int64_t)((c[a3 + 1] - lo[1]) * invCell), 0, maxY);
        const int64_t cz = std::clamp<int64_t>((int64_t)((c[a3 + 2] - lo[2]) * invCell), 0, maxZ);
        const uint64_t key = (((uint64_t)cx << 42) | ((uint64_t)cy << 21) | (uint64_t)cz) + 1ull;
        uint64_t slot = hashCellKey(cx, cy, cz) & htMask;
        int cid = -1;
        for (;;) {
          const uint64_t cur = htKey[slot];
          if (cur == 0ull) {
            cid = (int)cellCount.size();
            htKey[slot] = key;
            htCid[slot] = cid;
            htUsed.push_back((int)slot);
            cellKeys.push_back({cx, cy, cz});
            cellCount.push_back(1);
            if (chain) cellChain.push_back((*chain)[a]);
            break;
          }
          if (cur == key) {
            cid = htCid[slot];
            ++cellCount[cid];
            if (chain && cellChain[cid] != (*chain)[a]) cellChain[cid] = -1;
            break;
          }
          slot = (slot + 1) & htMask;
        }
        atomCell[i] = cid;
      }
    }

    g.numCells = (int)cellCount.size();
    cellStart.resize(g.numCells + 1);
    cellFill.resize(g.numCells);
    int off = 0;
    for (int cid = 0; cid < g.numCells; ++cid) {
      cellStart[cid] = off;
      cellFill[cid] = off;
      off += cellCount[cid];
    }
    cellStart[g.numCells] = off;
    return true;
  }

  // Visit every occupied cell (`onSelf(cid)`) and every occupied positive half-shell neighbor (`onCross(cid, nb)`).
  template <class SelfFn, class CrossFn>
  void forHalfShell(const GridInfo& g, SelfFn&& onSelf, CrossFn&& onCross) const {
    static constexpr int HALF_OFF[13][3] = {
        {0, 0, 1}, {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
        {1, -1, -1}, {1, -1, 0}, {1, -1, 1}, {1, 0, -1}, {1, 0, 0}, {1, 0, 1}, {1, 1, -1}, {1, 1, 0}, {1, 1, 1}
    };
    if (g.useDense) {
      int off13[13];
      for (int d = 0; d < 13; ++d) off13[d] = HALF_OFF[d][0] * g.sx + HALF_OFF[d][1] * g.sy + HALF_OFF[d][2];
      const int* grid = denseGrid.data();
      for (int cid = 0; cid < g.numCells; ++cid) {
        onSelf(cid);
        const int gIdx = cellGridIdx[cid];
        for (int d = 0; d < 13; ++d) {
          const int nb = grid[gIdx + off13[d]];
          if (nb >= 0) onCross(cid, nb);
        }
      }
    } else {
      const uint64_t htMask = (uint64_t)(htKey.size() - 1);
      const uint64_t* keys = htKey.data();
      const int* cids = htCid.data();
      for (int cid = 0; cid < g.numCells; ++cid) {
        onSelf(cid);
        const CellKey& k = cellKeys[cid];
        for (int d = 0; d < 13; ++d) {
          const int64_t nx = k.x + HALF_OFF[d][0], ny = k.y + HALF_OFF[d][1], nz = k.z + HALF_OFF[d][2];
          if (nx < 0 || ny < 0 || nz < 0) continue;
          const uint64_t want = (((uint64_t)nx << 42) | ((uint64_t)ny << 21) | (uint64_t)nz) + 1ull;
          uint64_t slot = hashCellKey(nx, ny, nz) & htMask;
          for (;;) {
            const uint64_t cur = keys[slot];
            if (cur == 0ull) break;
            if (cur == want) { onCross(cid, cids[slot]); break; }
            slot = (slot + 1) & htMask;
          }
        }
      }
    }
  }

  // Build spatial index and extract dual-channel (Inter + Intra) VDW candidate pairs in one half-shell pass.
  // Returns average atoms per occupied cell (for adaptive Verlet skin).
  BE2STEER_NO_FMA_ATTR
  double buildAndQueryChannels(const double* c, const std::vector<int>& atoms,
                               const std::vector<int>& chain, const std::vector<double>& radius,
                               const std::vector<int>& interMask, const std::vector<int>& polyMask,
                               bool wantInter, double sInter, double skinInter,
                               bool wantIntra, double sIntra, double skinIntra,
                               double cellCut) {
    rawInter.clear();
    rawIntra.clear();
    const size_t M = atoms.size();
    if (M < 2) return 0.0;
    const double skinInterGuard = skinInter + 1e-6;
    const double skinIntraGuard = skinIntra + 1e-6;

    GridInfo g;
    if (!buildGrid(c, atoms, &chain, cellCut, g)) {
      // Astronomical-coordinate fallback (box > 5.8M Angstroms): exact O(M^2)
      for (size_t i = 0; i < M; ++i) {
        const int a = atoms[i], a3 = a * 3, chA = chain[a];
        const double ax = c[a3], ay = c[a3 + 1], az = c[a3 + 2], ra = radius[a];
        const bool iA = wantInter && interMask[a] != 0, pA = wantIntra && polyMask[a] != 0;
        for (size_t j = i + 1; j < M; ++j) {
          const int b = atoms[j], b3 = b * 3;
          if (chA == chain[b]) {
            if (!pA || !polyMask[b]) continue;
            const double cut = (ra + radius[b]) * sIntra + skinIntraGuard;
            const double dx = ax - c[b3], dy = ay - c[b3 + 1], dz = az - c[b3 + 2];
            if (dx * dx + dy * dy + dz * dz < cut * cut) rawIntra.push_back({a, b});
          } else {
            if (!iA || !interMask[b]) continue;
            const double cut = (ra + radius[b]) * sInter + skinInterGuard;
            const double dx = ax - c[b3], dy = ay - c[b3 + 1], dz = az - c[b3 + 2];
            if (dx * dx + dy * dy + dz * dz < cut * cut) rawInter.push_back({a, b});
          }
        }
      }
      return 0.0;
    }

    // Pack SoA arrays in cell-contiguous order + pre-scaled radii for single-branch distance test!
    const bool both = wantInter && wantIntra;
    const bool uniformScale = !both || (sInter == sIntra && skinInter == skinIntra);
    const double sUni = wantIntra ? sIntra : sInter;
    const double halfSkinUni = 0.5 * (wantIntra ? skinIntraGuard : skinInterGuard);

    const int queryLevel = uniformScale ? simdLevel() : 0;
    const size_t padded = M + (queryLevel ? 8 : 0);
    px.resize(padded); py.resize(padded); pz.resize(padded);
    pchain.resize(M); patom.resize(M);
    if (uniformScale) pradS.resize(padded); else prad.resize(M);
    if (queryLevel) {
      std::fill(px.data() + M, px.data() + padded, 0.0);
      std::fill(py.data() + M, py.data() + padded, 0.0);
      std::fill(pz.data() + M, pz.data() + padded, 0.0);
      std::fill(pradS.data() + M, pradS.data() + padded, 0.0);
    }
    if (both) pflags.resize(M);

    for (size_t i = 0; i < M; ++i) {
      const int dst = cellFill[atomCell[i]]++;
      const int a = atoms[i], a3 = a * 3;
      px[dst] = c[a3]; py[dst] = c[a3 + 1]; pz[dst] = c[a3 + 2];
      pchain[dst] = chain[a];
      patom[dst] = a;
      if (uniformScale) pradS[dst] = radius[a] * sUni + halfSkinUni;
      else prad[dst] = radius[a];
      if (both) pflags[dst] = (uint8_t)((interMask[a] ? 1u : 0u) | (polyMask[a] ? 2u : 0u));
    }

    const double* X = px.data(), *Y = py.data(), *Z = pz.data();
    const double* RS = uniformScale ? pradS.data() : nullptr;
    const double* R = uniformScale ? nullptr : prad.data();
    const int* CH = pchain.data(), *AT = patom.data();
    const uint8_t* FL = both ? pflags.data() : nullptr;

#if BE2STEER_X86_AVX2
    if (queryLevel) {
      const int lvl = queryLevel;
#if BE2STEER_X86_AVX512F
      if (lvl >= 2) {
        queryHalfShellUniformAvx512F(
            g.useDense, g.numCells, g.sx, g.sy,
            denseGrid.data(), cellGridIdx.data(),
            htKey.data(), htCid.data(), htKey.size(), cellKeys.data(),
            cellStart.data(), cellChain.data(),
            X, Y, Z, RS, CH, AT, FL,
            wantInter, wantIntra, rawInter, rawIntra);
        return g.numCells > 0 ? (double)M / (double)g.numCells : 0.0;
      }
#endif
      if (lvl >= 1) {
        queryHalfShellUniformAvx2(
            g.useDense, g.numCells, g.sx, g.sy,
            denseGrid.data(), cellGridIdx.data(),
            htKey.data(), htCid.data(), htKey.size(), cellKeys.data(),
            cellStart.data(), cellChain.data(),
            X, Y, Z, RS, CH, AT, FL,
            wantInter, wantIntra, rawInter, rawIntra);
        return g.numCells > 0 ? (double)M / (double)g.numCells : 0.0;
      }
    }
#endif

    auto scanGeneric = [&](int b1, int e1, int b2, int e2, bool self) {
      for (int i = b1; i < e1; ++i) {
        const double xi = X[i], yi = Y[i], zi = Z[i];
        const int chi = CH[i], ai = AT[i];
        const uint8_t fi = both ? FL[i] : 0u;
        const int jStart = self ? (i + 1) : b2;
        for (int j = jStart; j < e2; ++j) {
          const bool same = (chi == CH[j]);
          if (same ? !wantIntra : !wantInter) continue;
          if (both && ((fi & FL[j] & (same ? 2u : 1u)) == 0)) continue;
          const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
          const double cut = uniformScale ? (RS[i] + RS[j])
                                          : ((R[i] + R[j]) * (same ? sIntra : sInter) + (same ? skinIntraGuard : skinInterGuard));
          if (dx * dx + dy * dy + dz * dz < cut * cut) {
            const int aj = AT[j];
            const RawPair rp = (self || ai < aj) ? RawPair{ai, aj} : RawPair{aj, ai};
            (same ? rawIntra : rawInter).push_back(rp);
          }
        }
      }
    };

    auto scanSelf = [&](int c0) {
      const int b0 = cellStart[c0], e0 = cellStart[c0 + 1];
      if (e0 - b0 < 2) return;
      if (!wantIntra && cellChain[c0] >= 0) return;
      if (both && uniformScale) {
        for (int i = b0; i < e0; ++i) {
          const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
          const int chi = CH[i], ai = AT[i];
          const uint8_t fi = FL[i];
          for (int j = i + 1; j < e0; ++j) {
            const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
            const double cut = rsi + RS[j];
            if (dx * dx + dy * dy + dz * dz < cut * cut) {
              if (chi == CH[j]) { if (fi & FL[j] & 2u) rawIntra.push_back({ai, AT[j]}); }
              else { if (fi & FL[j] & 1u) rawInter.push_back({ai, AT[j]}); }
            }
          }
        }
      } else {
        scanGeneric(b0, e0, b0, e0, true);
      }
    };

    auto scanCross = [&](int c1, int c2) {
      const int ch1 = cellChain[c1], ch2 = cellChain[c2];
      if (!wantIntra && ch1 >= 0 && ch1 == ch2) return;
      if (!wantInter && ch1 >= 0 && ch2 >= 0 && ch1 != ch2) return;
      const int b1 = cellStart[c1], e1 = cellStart[c1 + 1];
      const int b2 = cellStart[c2], e2 = cellStart[c2 + 1];
      if (both && uniformScale) {
        if (ch1 >= 0 && ch1 == ch2) {
          for (int i = b1; i < e1; ++i) {
            if ((FL[i] & 2u) == 0) continue;
            const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
            const int ai = AT[i];
            for (int j = b2; j < e2; ++j) {
              const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
              const double cut = rsi + RS[j];
              if (dx * dx + dy * dy + dz * dz < cut * cut && (FL[j] & 2u)) {
                const int aj = AT[j];
                rawIntra.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          }
        } else if (ch1 >= 0 && ch2 >= 0 && ch1 != ch2) {
          for (int i = b1; i < e1; ++i) {
            if ((FL[i] & 1u) == 0) continue;
            const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
            const int ai = AT[i];
            for (int j = b2; j < e2; ++j) {
              const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
              const double cut = rsi + RS[j];
              if (dx * dx + dy * dy + dz * dz < cut * cut && (FL[j] & 1u)) {
                const int aj = AT[j];
                rawInter.push_back(ai < aj ? RawPair{ai, aj} : RawPair{aj, ai});
              }
            }
          }
        } else {
          for (int i = b1; i < e1; ++i) {
            const double xi = X[i], yi = Y[i], zi = Z[i], rsi = RS[i];
            const int chi = CH[i], ai = AT[i];
            const uint8_t fi = FL[i];
            for (int j = b2; j < e2; ++j) {
              const double dx = xi - X[j], dy = yi - Y[j], dz = zi - Z[j];
              const double cut = rsi + RS[j];
              if (dx * dx + dy * dy + dz * dz < cut * cut) {
                const int aj = AT[j];
                const RawPair rp = ai < aj ? RawPair{ai, aj} : RawPair{aj, ai};
                if (chi == CH[j]) { if (fi & FL[j] & 2u) rawIntra.push_back(rp); }
                else { if (fi & FL[j] & 1u) rawInter.push_back(rp); }
              }
            }
          }
        }
      } else {
        scanGeneric(b1, e1, b2, e2, false);
      }
    };

    forHalfShell(g, scanSelf, scanCross);
    return g.numCells > 0 ? (double)M / (double)g.numCells : 0.0;
  }

  BE2STEER_NO_FMA_ATTR
  static double evalVdwPairList(const double* c, const VdwPairList& pairs, double* grad, double weight) {
    if (pairs.b3.empty()) return evalVdwPairList(c, pairs.scalar, grad, weight);
#if BE2STEER_X86_AVX2
    const int lvl = simdLevel();
#if BE2STEER_X86_AVX512F
    if (lvl >= 2) return evalVdwPairListAvx512F(c, pairs, grad, weight);
#endif
    if (lvl >= 1) return evalVdwPairListAvx2(c, pairs, grad, weight);
#endif
    double total = 0.0;
    const bool doGrad = (grad != nullptr && weight != 0.0);
    const size_t nPairs = pairs.b3.size();
    const int* a3 = pairs.a3.data();
    const int* b3 = pairs.b3.data();
    const double* mD = pairs.minD.data();
    const double* mD2 = pairs.minD2.data();
    for (size_t k = 0; k < nPairs; ++k) {
      const int ia = a3[k], ib = b3[k];
      const double rx = c[ia] - c[ib];
      const double ry = c[ia + 1] - c[ib + 1];
      const double rz = c[ia + 2] - c[ib + 2];
      const double d2 = rx * rx + ry * ry + rz * rz;
      if (d2 >= mD2[k]) continue;
      const double d = std::sqrt(d2 + 1e-12);
      const double e = mD[k] - d;
      if (e <= 0.0) continue;
      total += e;
      if (doGrad) {
        const double fNeg = -weight / d, fPos = weight / d;
        grad[ia] += rx * fNeg; grad[ia + 1] += ry * fNeg; grad[ia + 2] += rz * fNeg;
        grad[ib] += rx * fPos; grad[ib + 1] += ry * fPos; grad[ib + 2] += rz * fPos;
      }
    }
    return total;
  }

  static double evalVdwPairList(const double* c, const std::vector<VdwPair>& pairs, double* grad, double weight) {
    double total = 0.0;
    const bool doGrad = (grad != nullptr && weight != 0.0);
    for (const VdwPair& vp : pairs) {
      const double rx = c[vp.a3] - c[vp.b3];
      const double ry = c[vp.a3 + 1] - c[vp.b3 + 1];
      const double rz = c[vp.a3 + 2] - c[vp.b3 + 2];
      const double d2 = rx * rx + ry * ry + rz * rz;
      if (d2 >= vp.minD2) continue;
      const double d = std::sqrt(d2 + 1e-12);
      const double e = vp.minD - d;
      if (e <= 0.0) continue;
      total += e;
      if (doGrad) {
        const double fNeg = -weight / d, fPos = weight / d;
        grad[vp.a3] += rx * fNeg; grad[vp.a3 + 1] += ry * fNeg; grad[vp.a3 + 2] += rz * fNeg;
        grad[vp.b3] += rx * fPos; grad[vp.b3 + 1] += ry * fPos; grad[vp.b3 + 2] += rz * fPos;
      }
    }
    return total;
  }
};

inline SpatialWorkspace& threadWorkspace() {
  static thread_local SpatialWorkspace ws;
  return ws;
}

inline void checkFiniteAtoms(const double* c, const std::vector<int>& atoms) {
  for (int a : atoms) {
    const int a3 = a * 3;
    if (!std::isfinite(c[a3]) || !std::isfinite(c[a3 + 1]) || !std::isfinite(c[a3 + 2]))
      throw std::runtime_error("non-finite VDW coordinate at atom " + std::to_string(a));
  }
}

// ---- CSR Atom-to-Term Incidence & Compiled Sampling Plan ------------------------------------------------------------
struct CsrIncidence {
  std::vector<int> start, terms;
  template <class ForAtom>
  void build(int nPad, int nTerms, ForAtom&& forAtomOfTerm) {
    std::vector<int> deg(nPad, 0);
    auto countFn = [&](int a) { if (a >= 0 && a < nPad) ++deg[a]; };
    for (int k = 0; k < nTerms; ++k) forAtomOfTerm(k, countFn);
    start.resize(nPad + 1);
    int total = 0;
    for (int a = 0; a < nPad; ++a) { start[a] = total; total += deg[a]; }
    start[nPad] = total;
    terms.resize(total);
    std::vector<int> fill(start.begin(), start.begin() + nPad);
    for (int k = 0; k < nTerms; ++k) {
      auto putFn = [&](int a) { if (a >= 0 && a < nPad) terms[fill[a]++] = k; };
      forAtomOfTerm(k, putFn);
    }
  }
};

struct Bitset64 {
  std::vector<uint64_t> words;
  int nBits = 0;
  void initAll(int n) {
    nBits = n;
    const size_t nw = (size_t)(n + 63) / 64;
    words.assign(nw, ~0ull);
    if (nw > 0 && (n & 63) != 0) words[nw - 1] = (1ull << (n & 63)) - 1ull;
  }
  void clearAll(int n) {
    nBits = n;
    words.assign((size_t)(n + 63) / 64, 0ull);
  }
  inline void set(int k) { words[(size_t)k >> 6] |= (1ull << (k & 63)); }
  inline void clear(int k) { words[(size_t)k >> 6] &= ~(1ull << (k & 63)); }
  template <class Fn>
  inline void forEachSet(Fn&& fn) const {
    const size_t nw = words.size();
    for (size_t w = 0; w < nw; ++w) {
      uint64_t mask = words[w];
      const int base = (int)(w << 6);
      while (mask) {
        const int b = ctz64(mask);
        mask &= mask - 1;
        fn(base + b);
      }
    }
  }
};

// Pre-compiled static topology plan built once per steeredSample / fkcSample call
struct CompiledPlan {
  int nPad = 0;
  std::vector<SpecKind> kinds;
  std::vector<int> interAtoms, polyAtoms, unionVdwAtoms;
  double maxRInter = 0.0, maxRPoly = 0.0;
  bool interMultiChain = false;

  // Precomputed safe bounds per spec index (for BondLength and BondAngle)
  struct BondBounds {
    const std::vector<double>* lo = nullptr;
    const std::vector<double>* hi = nullptr;
    std::vector<double> lo2Safe, hi2Safe;
  };
  struct AngleBounds {
    const std::vector<double>* lo = nullptr;
    const std::vector<double>* hi = nullptr;
    std::vector<AngleFastBound> fast;
  };
  std::vector<BondBounds> bondBounds;
  std::vector<AngleBounds> angleBounds;

  // Atom-to-term CSR incidence graphs for O(moved_atoms) dirty propagation
  CsrIncidence incRb, incChiral, incStereo, incPlanar, incClash, incBond, incAngle;

  void build(const Tables& t, const std::vector<Spec>& specs, bool buildIncidence) {
    if (t.nPad < 0) throw std::runtime_error("steer: negative nPad");
    nPad = t.nPad;
    kinds.resize(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) kinds[i] = parseKind(specs[i].kind);

    interAtoms.clear(); polyAtoms.clear(); unionVdwAtoms.clear();
    maxRInter = 0.0; maxRPoly = 0.0;
    int firstInterChain = -1;
    interMultiChain = false;
    for (int a = 0; a < nPad; ++a) {
      const bool inInter = a < (int)t.interMask.size() && t.interMask[a] != 0;
      const bool inPoly = a < (int)t.polyMask.size() && t.polyMask[a] != 0;
      if (inInter) {
        interAtoms.push_back(a);
        maxRInter = std::max(maxRInter, t.radius[a]);
        if (firstInterChain < 0) firstInterChain = t.chain[a];
        else if (t.chain[a] != firstInterChain) interMultiChain = true;
      }
      if (inPoly) {
        polyAtoms.push_back(a);
        maxRPoly = std::max(maxRPoly, t.radius[a]);
      }
      if (inInter || inPoly) unionVdwAtoms.push_back(a);
    }

    bondBounds.resize(specs.size());
    angleBounds.resize(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
      if (kinds[i] == SK_SYM_COM) {
        if (!t.pairA.empty()) {
          if (t.pairB.size() < t.pairA.size())
            throw std::runtime_error("steer: pairB shorter than pairA");
          if (t.pad.size() < (size_t)nPad || t.chain.size() < (size_t)nPad)
            throw std::runtime_error("steer: pad/chain shorter than nPad");
          const int nChain = (int)t.chainSizes.size();
          for (int a = 0; a < nPad; ++a) {
            if (!t.pad[a]) continue;
            if (t.chain[a] < 0 || t.chain[a] >= nChain)
              throw std::runtime_error("steer: atom chain index out of bounds");
          }
          for (size_t k = 0; k < t.pairA.size(); ++k) {
            if (t.pairA[k] < 0 || t.pairA[k] >= nChain || t.pairB[k] < 0 || t.pairB[k] >= nChain)
              throw std::runtime_error("steer: symmetric chain index out of bounds");
          }
        }
      } else if (kinds[i] == SK_POSEBUSTERS) {
        const size_t K = t.rbI.size();
        if (K > 0 && (t.rbJ.size() < K || t.rbBond.size() < K || t.rbAngle.size() < K ||
                      t.rbLower.size() < K || t.rbUpper.size() < K))
          throw std::runtime_error("steer: PoseBusters parallel tables shorter than rbI");
      } else if (kinds[i] == SK_CHIRAL) {
        if (t.chiralOri.size() < t.chiral.size())
          throw std::runtime_error("steer: chiralOri shorter than chiral");
      } else if (kinds[i] == SK_STEREO) {
        if (t.stereoOri.size() < t.stereo.size())
          throw std::runtime_error("steer: stereoOri shorter than stereo");
      } else if (kinds[i] == SK_LOCAL_CLASH) {
        if (t.clashJ.size() < t.clashI.size())
          throw std::runtime_error("steer: clashJ shorter than clashI");
      } else if (kinds[i] == SK_BOND_LEN) {
        if (t.bondJ.size() < t.bondI.size())
          throw std::runtime_error("steer: bondJ shorter than bondI");
        auto itLo = t.bondLower.find((int)i);
        auto itHi = t.bondUpper.find((int)i);
        if (itLo != t.bondLower.end() && itHi != t.bondUpper.end()) {
          const size_t K = t.bondI.size();
          if (itLo->second.size() < K || itHi->second.size() < K)
            throw std::runtime_error("steer: bond bounds shorter than bondI");
          auto& bb = bondBounds[i];
          bb.lo = &itLo->second; bb.hi = &itHi->second;
          bb.lo2Safe.resize(K); bb.hi2Safe.resize(K);
          for (size_t k = 0; k < K; ++k) safeDist2Bounds((*bb.lo)[k], (*bb.hi)[k], bb.lo2Safe[k], bb.hi2Safe[k]);
        }
      } else if (kinds[i] == SK_BOND_ANG) {
        if (t.angleJ.size() < t.angleI.size() || t.angleC.size() < t.angleI.size())
          throw std::runtime_error("steer: angleJ/angleC shorter than angleI");
        auto itLo = t.angleLower.find((int)i);
        auto itHi = t.angleUpper.find((int)i);
        if (itLo != t.angleLower.end() && itHi != t.angleUpper.end()) {
          const size_t K = t.angleI.size();
          if (itLo->second.size() < K || itHi->second.size() < K)
            throw std::runtime_error("steer: angle bounds shorter than angleI");
          auto& ab = angleBounds[i];
          ab.lo = &itLo->second; ab.hi = &itHi->second;
          ab.fast.resize(K);
          for (size_t k = 0; k < K; ++k) ab.fast[k] = makeAngleFastBound((*ab.lo)[k], (*ab.hi)[k]);
        }
      }
    }

    if (buildIncidence) {
      if (!t.rbI.empty()) {
        if (t.rbJ.size() < t.rbI.size())
          throw std::runtime_error("steer: rbJ shorter than rbI");
        incRb.build(nPad, (int)t.rbI.size(), [&](int k, const auto& add) { add(t.rbI[k]); add(t.rbJ[k]); });
      }
      if (!t.chiral.empty())
        incChiral.build(nPad, (int)t.chiral.size(), [&](int k, const auto& add) {
          for (int q = 0; q < 4; ++q) add(t.chiral[k][q]);
        });
      if (!t.stereo.empty())
        incStereo.build(nPad, (int)t.stereo.size(), [&](int k, const auto& add) {
          for (int q = 0; q < 4; ++q) add(t.stereo[k][q]);
        });
      if (!t.planarImp.empty())
        incPlanar.build(nPad, (int)t.planarImp.size(), [&](int k, const auto& add) {
          for (int q = 0; q < 4; ++q) add(t.planarImp[k][q]);
        });
      if (!t.clashI.empty()) {
        if (t.clashJ.size() < t.clashI.size())
          throw std::runtime_error("steer: clashJ shorter than clashI");
        incClash.build(nPad, (int)t.clashI.size(), [&](int k, const auto& add) { add(t.clashI[k]); add(t.clashJ[k]); });
      }
      if (!t.bondI.empty()) {
        if (t.bondJ.size() < t.bondI.size())
          throw std::runtime_error("steer: bondJ shorter than bondI");
        incBond.build(nPad, (int)t.bondI.size(), [&](int k, const auto& add) { add(t.bondI[k]); add(t.bondJ[k]); });
      }
      if (!t.angleI.empty()) {
        if (t.angleJ.size() < t.angleI.size() || t.angleC.size() < t.angleI.size())
          throw std::runtime_error("steer: angleJ/angleC shorter than angleI");
        incAngle.build(nPad, (int)t.angleI.size(), [&](int k, const auto& add) {
          add(t.angleI[k]); add(t.angleJ[k]); add(t.angleC[k]);
        });
      }
    }
  }
};

// ---- Persistent Worker Pool (eliminates 4,000+ OS thread spawns per run) --------------------------------------------
struct SteerPool {
  std::mutex mu;
  std::condition_variable cvStart, cvDone;
  std::vector<std::thread> workers;
  bool stop = false;
  uint64_t generation = 0;
  int activeWorkers = 0;
  int totalItems = 0;
  std::atomic<int> nextItem{0};
  std::atomic<int> remainingWorkers{0};
  const std::function<void(int)>* task = nullptr;
  // Report invalid coordinates on the calling thread, also for multi-particle runs.
  std::vector<std::exception_ptr> errors;
  std::mutex dispatchMu;

  explicit SteerPool(int nWorkers) {
    workers.reserve(nWorkers);
    for (int k = 0; k < nWorkers; ++k) {
      workers.emplace_back([this, k] { workerLoop(k + 1); });
    }
  }

  ~SteerPool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
      ++generation;
    }
    cvStart.notify_all();
    for (auto& t : workers) if (t.joinable()) t.join();
  }

  static bool& threadInPool() {
    static thread_local bool flag = false;
    return flag;
  }
  struct InPoolGuard {
    bool& f;
    bool prev;
    explicit InPoolGuard(bool& ref) : f(ref), prev(ref) { f = true; }
    ~InPoolGuard() { f = prev; }
  };

  void workerLoop(int wid) {
    uint64_t myGen = 0;
    for (;;) {
      int runWorkers = 0;
      const std::function<void(int)>* myTask = nullptr;
      int myTotal = 0;
      {
        std::unique_lock<std::mutex> lk(mu);
        cvStart.wait(lk, [&] { return generation != myGen; });
        if (stop) return;
        myGen = generation;
        runWorkers = activeWorkers;
        myTask = task;
        myTotal = totalItems;
      }
      if (wid < runWorkers) {
        try {
          InPoolGuard guard(threadInPool());
          for (int p; (p = nextItem.fetch_add(1, std::memory_order_relaxed)) < myTotal;) (*myTask)(p);
        } catch (...) {
          errors[wid] = std::current_exception();
        }
        std::lock_guard<std::mutex> lk(mu);
        if (remainingWorkers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          cvDone.notify_one();
        }
      }
    }
  }

  void run(int P, const std::function<void(int)>& fn) {
    bool& inPool = threadInPool();
    if (P <= 1 || workers.empty() || inPool) {
      for (int p = 0; p < P; ++p) fn(p);
      return;
    }
    std::lock_guard<std::mutex> dlk(dispatchMu);
    InPoolGuard guard(inPool);
    const int threads = std::min<int>(P, (int)workers.size() + 1);
    {
      std::lock_guard<std::mutex> lk(mu);
      errors.assign(threads, nullptr);
      task = &fn;
      totalItems = P;
      nextItem.store(0, std::memory_order_relaxed);
      remainingWorkers.store(threads - 1, std::memory_order_relaxed);
      activeWorkers = threads;
      ++generation;
    }
    cvStart.notify_all();
    // Calling thread participates as worker 0
    try {
      for (int p; (p = nextItem.fetch_add(1, std::memory_order_relaxed)) < P;) fn(p);
    } catch (...) {
      errors[0] = std::current_exception();
    }
    // Wait under mu so all active workers have finished writing errors[] & releasing mu before next run()
    {
      std::unique_lock<std::mutex> lk(mu);
      cvDone.wait(lk, [&] { return remainingWorkers.load(std::memory_order_acquire) == 0; });
    }
    for (auto& e : errors) if (e) std::rethrow_exception(e);
  }
};

inline SteerPool& globalPool() {
  static SteerPool pool(std::max(0, (int)std::thread::hardware_concurrency() - 1));
  return pool;
}

// Single-shot VDW evaluation for energy() / energies()
inline double evalSingleVdw(bool same, const double* c, const Tables& t, double buffer,
                            double* grad, double weight, SpatialWorkspace& ws) {
  const double s = 1.0 - buffer;
  if (std::isfinite(s) && s <= 0.0) return 0.0;  // nonnegative radii: the minimum cannot exceed any distance
  const auto& eligible = same ? t.polyMask : t.interMask;
  const auto& ex = same ? t.polyEx : t.interEx;
  const int nPad = t.nPad;
  auto& atoms = ws.tmpAtoms;
  atoms.clear();
  double maxR = 0.0;
  int firstChain = -1;
  bool multiChain = false;
  for (int a = 0; a < nPad; ++a) {
    if (eligible[a]) {
      atoms.push_back(a);
      maxR = std::max(maxR, t.radius[a]);
      if (!same) {
        if (firstChain < 0) firstChain = t.chain[a];
        else if (t.chain[a] != firstChain) multiChain = true;
      }
    }
  }
  const double reach = (maxR + maxR) * s + 1e-6;
  if (atoms.empty() || !(reach > 0.0) || !std::isfinite(reach)) return 0.0;
  checkFiniteAtoms(c, atoms);
  if (!same && !multiChain) return 0.0;

  ws.buildAndQueryChannels(c, atoms, t.chain, t.radius, t.interMask, t.polyMask,
                           !same, s, 0.0, same, s, 0.0, reach);
  return ws.canonicalizeAndEval(nPad, same ? ws.rawIntra : ws.rawInter, ex, t.radius, s, c, grad, weight);
}

inline double evalSpecScalar(SpecKind sk, const std::string& kindStr, int i, const double* c, const Tables& t,
                             const FlatParams& fp, double* grad, double weight, SpatialWorkspace& ws,
                             const CompiledPlan* plan = nullptr) {
  const int nPad = t.nPad;
  double total = 0.0;
  switch (sk) {
    case SK_SYM_COM: {
      if (nPad < 0) throw std::runtime_error("steer: negative nPad");
      if (t.pairA.empty()) return 0.0;
      if (t.pairB.size() < t.pairA.size())
        throw std::runtime_error("steer: pairB shorter than pairA");
      if (t.pad.size() < (size_t)nPad || t.chain.size() < (size_t)nPad)
        throw std::runtime_error("steer: pad/chain shorter than nPad");
      const int nChain = (int)t.chainSizes.size();
      ws.com.assign(nChain * 3, 0.0);
      ws.count.assign(nChain, 0.0);
      const bool doGrad = (grad != nullptr && weight != 0.0);
      if (doGrad) ws.gcom.assign(nChain * 3, 0.0);
      for (int a = 0; a < nPad; ++a) {
        if (!t.pad[a]) continue;
        const int ch = t.chain[a];
        if (ch < 0 || ch >= nChain)
          throw std::runtime_error("steer: atom chain index out of bounds");
        ws.count[ch] += 1.0;
        ws.com[ch * 3] += c[a * 3]; ws.com[ch * 3 + 1] += c[a * 3 + 1]; ws.com[ch * 3 + 2] += c[a * 3 + 2];
      }
      for (int k = 0; k < nChain; ++k) {
        const double inv = std::max(ws.count[k], 1.0);
        ws.com[k * 3] /= inv; ws.com[k * 3 + 1] /= inv; ws.com[k * 3 + 2] /= inv;
      }
      const double buffer = fp.buffer;
      for (size_t k = 0; k < t.pairA.size(); ++k) {
        const int pa = t.pairA[k], pb = t.pairB[k];
        if (pa < 0 || pa >= nChain || pb < 0 || pb >= nChain)
          throw std::runtime_error("steer: symmetric chain index out of bounds");
        const double rx = ws.com[pa * 3] - ws.com[pb * 3];
        const double ry = ws.com[pa * 3 + 1] - ws.com[pb * 3 + 1];
        const double rz = ws.com[pa * 3 + 2] - ws.com[pb * 3 + 2];
        const double s2 = rx * rx + ry * ry + rz * rz;
        const double d = s2 > 0.0 ? std::sqrt(s2) : 0.0;
        if (buffer - d > 0.0) {
          total += buffer - d;
          if (grad && d > 0.0 && weight != 0.0) {
            const double fNeg = -weight / d, fPos = weight / d;
            ws.gcom[pa * 3] += rx * fNeg; ws.gcom[pa * 3 + 1] += ry * fNeg; ws.gcom[pa * 3 + 2] += rz * fNeg;
            ws.gcom[pb * 3] += rx * fPos; ws.gcom[pb * 3 + 1] += ry * fPos; ws.gcom[pb * 3 + 2] += rz * fPos;
          }
        }
      }
      if (grad && weight != 0.0) {
        for (int a = 0; a < nPad; ++a) {
          if (!t.pad[a]) continue;
          const int k = t.chain[a];
          const double inv = std::max(ws.count[k], 1.0);
          grad[a * 3] += ws.gcom[k * 3] / inv;
          grad[a * 3 + 1] += ws.gcom[k * 3 + 1] / inv;
          grad[a * 3 + 2] += ws.gcom[k * 3 + 2] / inv;
        }
      }
      return total;
    }
    case SK_INTER_VDW:
    case SK_INTRA_VDW:
      return evalSingleVdw(sk == SK_INTRA_VDW, c, t, fp.buffer, grad, weight, ws);
    case SK_POSEBUSTERS: {
      const size_t K = t.rbI.size();
      if (K == 0) return 0.0;
      if (t.rbJ.size() < K || t.rbBond.size() < K || t.rbAngle.size() < K ||
          t.rbLower.size() < K || t.rbUpper.size() < K)
        throw std::runtime_error("steer: PoseBusters parallel tables shorter than rbI");
      const double bb = fr(fp.bondBuffer), ab = fr(fp.angleBuffer), cb = fr(fp.clashBuffer);
      const double mb = std::min(bb, ab);
      const double loFB = fr(1 - bb), hiFB = fr(1 + bb);
      const double loFA = fr(1 - ab), hiFA = fr(1 + ab);
      const double loFM = fr(1 - mb), hiFM = fr(1 + mb);
      const double loFC = fr(1 - cb);
      bool dummy = false;
      for (size_t k = 0; k < K; ++k) {
        const bool bond = t.rbBond[k] != 0, ang = t.rbAngle[k] != 0;
        const double lo0 = fr(t.rbLower[k]), hi0 = fr(t.rbUpper[k]);
        const double loF = bond && !ang ? loFB : !bond && ang ? loFA : bond && ang ? loFM : loFC;
        const double hiF = bond && !ang ? hiFB : !bond && ang ? hiFA : hiFM;
        const double lo = fr(lo0 * loF);
        const double hi = bond || ang ? fr(hi0 * hiF) : INF;
        double lo2, hi2;
        safeDist2Bounds(lo, hi, lo2, hi2);
        total += evalDistFlatBottom(c, t.rbI[k], t.rbJ[k], lo, hi, lo2, hi2, grad, weight, dummy);
      }
      return total;
    }
    case SK_CHIRAL:
    case SK_STEREO:
    case SK_PLANAR: {
      const auto& idx = sk == SK_CHIRAL ? t.chiral : sk == SK_STEREO ? t.stereo : t.planarImp;
      if (idx.empty()) return 0.0;
      if (sk == SK_CHIRAL && t.chiralOri.size() < idx.size())
        throw std::runtime_error("steer: chiralOri shorter than chiral");
      if (sk == SK_STEREO && t.stereoOri.size() < idx.size())
        throw std::runtime_error("steer: stereoOri shorter than stereo");
      const double b = fr(fp.buffer);
      const double negB = -b;
      const double piMinusB = (sk == SK_STEREO) ? fr(fr(M_PI) - b) : 0.0;
      const bool absolute = (sk != SK_CHIRAL);
      for (size_t k = 0; k < idx.size(); ++k) {
        double lo, hi;
        if (sk == SK_CHIRAL) {
          const bool o = t.chiralOri[k] != 0;
          lo = o ? b : -INF; hi = o ? INF : negB;
        } else if (sk == SK_STEREO) {
          const bool o = t.stereoOri[k] != 0;
          lo = o ? piMinusB : -INF; hi = o ? INF : b;
        } else {
          lo = -INF; hi = b;
        }
        double here = 0.0;
        dihedral(c, idx[k][0], idx[k][1], idx[k][2], idx[k][3], grad, [&](double theta) {
          const double v = absolute ? std::fabs(theta) : theta;
          auto [e, de] = flatBottom(v, lo, hi);
          here = e;
          return de * weight * (absolute ? jsSign(theta) : 1.0);
        });
        total += here;
      }
      return total;
    }
    case SK_LOCAL_CLASH: {
      if (t.clashI.empty()) return 0.0;
      if (t.clashJ.size() < t.clashI.size())
        throw std::runtime_error("steer: clashJ shorter than clashI");
      const double minimum = fp.minDistance;
      const double min2 = safeMin2(minimum);
      bool dummy = false;
      for (size_t k = 0; k < t.clashI.size(); ++k)
        total += evalOverlapFast(c, t.clashI[k], t.clashJ[k], minimum, min2, grad, weight, dummy);
      return total;
    }
    case SK_BOND_LEN: {
      if (t.bondJ.size() < t.bondI.size())
        throw std::runtime_error("steer: bondJ shorter than bondI");
      bool dummy = false;
      if (plan && i >= 0 && (size_t)i < plan->bondBounds.size() && plan->bondBounds[i].lo) {
        const auto& bb = plan->bondBounds[i];
        const auto& lo = *bb.lo;
        const auto& hi = *bb.hi;
        if (lo.size() < t.bondI.size() || hi.size() < t.bondI.size() ||
            bb.lo2Safe.size() < t.bondI.size() || bb.hi2Safe.size() < t.bondI.size())
          throw std::runtime_error("steer: bond bounds shorter than bondI");
        for (size_t k = 0; k < t.bondI.size(); ++k)
          total += evalDistFlatBottom(c, t.bondI[k], t.bondJ[k], lo[k], hi[k], bb.lo2Safe[k], bb.hi2Safe[k], grad, weight, dummy);
      } else {
        const auto& lo = t.bondLower.at(i);
        const auto& hi = t.bondUpper.at(i);
        if (lo.size() < t.bondI.size() || hi.size() < t.bondI.size())
          throw std::runtime_error("steer: bond bounds shorter than bondI");
        for (size_t k = 0; k < t.bondI.size(); ++k) {
          double lo2, hi2;
          safeDist2Bounds(lo[k], hi[k], lo2, hi2);
          total += evalDistFlatBottom(c, t.bondI[k], t.bondJ[k], lo[k], hi[k], lo2, hi2, grad, weight, dummy);
        }
      }
      return total;
    }
    case SK_BOND_ANG: {
      if (t.angleJ.size() < t.angleI.size() || t.angleC.size() < t.angleI.size())
        throw std::runtime_error("steer: angleJ/angleC shorter than angleI");
      bool dummy = false;
      if (plan && i >= 0 && (size_t)i < plan->angleBounds.size() && plan->angleBounds[i].lo) {
        const auto& ab = plan->angleBounds[i];
        const auto& lo = *ab.lo;
        const auto& hi = *ab.hi;
        if (lo.size() < t.angleI.size() || hi.size() < t.angleI.size() || ab.fast.size() < t.angleI.size())
          throw std::runtime_error("steer: angle bounds shorter than angleI");
        for (size_t k = 0; k < t.angleI.size(); ++k)
          total += evalAngleFast(c, t.angleI[k], t.angleJ[k], t.angleC[k], lo[k], hi[k], ab.fast[k], grad, weight, dummy);
      } else {
        const auto& lo = t.angleLower.at(i);
        const auto& hi = t.angleUpper.at(i);
        if (lo.size() < t.angleI.size() || hi.size() < t.angleI.size())
          throw std::runtime_error("steer: angle bounds shorter than angleI");
        for (size_t k = 0; k < t.angleI.size(); ++k) {
          double e = 0.0;
          angle(c, t.angleI[k], t.angleJ[k], t.angleC[k], grad, [&](double theta) {
            auto [v, de] = flatBottom(theta, lo[k], hi[k]);
            e = v;
            return de * weight;
          });
          total += e;
        }
      }
      return total;
    }
    default:
      throw std::runtime_error(kindStr);
  }
}

}  // namespace detail

// the VDW overlap's candidate pairs: every (a, b > a) the JavaScript's double loop would score, in its order, but only
// those within `reach` of each other (a cell list / spatial hash) - the pairs further apart score exactly 0 and add
// nothing, so the sum is the JavaScript's to the bit
inline void nearPairs(const double* c, const std::vector<int>& eligible, int nPad, double reach,
                      std::vector<std::pair<int, int>>& out) {
  out.clear();
  auto& ws = detail::threadWorkspace();
  auto& atoms = ws.tmpAtoms;
  atoms.clear();
  for (int a = 0; a < nPad; ++a) if (eligible[a]) atoms.push_back(a);
  if (atoms.empty() || !(reach > 0) || !std::isfinite(reach)) return;
  detail::checkFiniteAtoms(c, atoms);
  const double reach2 = reach * reach;
  detail::SpatialWorkspace::GridInfo g;
  if (!ws.buildGrid(c, atoms, nullptr, reach, g)) {
    for (size_t i = 0; i < atoms.size(); ++i)
      for (size_t j = i + 1; j < atoms.size(); ++j) {
        const int a = atoms[i], b = atoms[j];
        const double d0 = c[a * 3] - c[b * 3], d1 = c[a * 3 + 1] - c[b * 3 + 1], d2 = c[a * 3 + 2] - c[b * 3 + 2];
        if (d0 * d0 + d1 * d1 + d2 * d2 < reach2) out.push_back({a, b});
      }
    return;
  }
  const size_t M = atoms.size();
  ws.px.resize(M); ws.py.resize(M); ws.pz.resize(M); ws.patom.resize(M);
  for (size_t i = 0; i < M; ++i) {
    const int dst = ws.cellFill[ws.atomCell[i]]++;
    const int a = atoms[i], a3 = a * 3;
    ws.px[dst] = c[a3]; ws.py[dst] = c[a3 + 1]; ws.pz[dst] = c[a3 + 2]; ws.patom[dst] = a;
  }
  ws.rawInter.clear();
  const double* X = ws.px.data(), *Y = ws.py.data(), *Z = ws.pz.data();
  const int* AT = ws.patom.data();
  ws.forHalfShell(
      g,
      [&](int c0) {
        const int b0 = ws.cellStart[c0], e0 = ws.cellStart[c0 + 1];
        for (int i = b0; i < e0; ++i)
          for (int j = i + 1; j < e0; ++j) {
            const double dx = X[i] - X[j], dy = Y[i] - Y[j], dz = Z[i] - Z[j];
            if (dx * dx + dy * dy + dz * dz < reach2) ws.rawInter.push_back({AT[i], AT[j]});
          }
      },
      [&](int c1, int c2) {
        const int b1 = ws.cellStart[c1], e1 = ws.cellStart[c1 + 1];
        const int b2 = ws.cellStart[c2], e2 = ws.cellStart[c2 + 1];
        for (int i = b1; i < e1; ++i)
          for (int j = b2; j < e2; ++j) {
            const double dx = X[i] - X[j], dy = Y[i] - Y[j], dz = Z[i] - Z[j];
            if (dx * dx + dy * dy + dz * dz < reach2) {
              const int ai = AT[i], aj = AT[j];
              ws.rawInter.push_back(ai < aj ? detail::RawPair{ai, aj} : detail::RawPair{aj, ai});
            }
          }
      });
  out.reserve(ws.rawInter.size());
  ws.forEachCanonicalPair(nPad, ws.rawInter, nullptr, [&](int a, int b) { out.push_back({a, b}); });
}

// one spec's energy of one particle at its resolved parameters, its gradient times `weight` added into grad if given
inline double energy(const std::string& kind, int i, const double* c, const Tables& t, const std::map<std::string, double>& p,
                     double* grad = nullptr, double weight = 1) {
  detail::FlatParams fp;
  auto get = [&](const char* k) -> double {
    auto it = p.find(k);
    return it != p.end() ? it->second : std::numeric_limits<double>::quiet_NaN();
  };
  fp.buffer = get("buffer");
  fp.bondBuffer = get("bond_buffer");
  fp.angleBuffer = get("angle_buffer");
  fp.clashBuffer = get("clash_buffer");
  fp.minDistance = get("minimum_distance");
  return detail::evalSpecScalar(detail::parseKind(kind), kind, i, c, t, fp, grad, weight, detail::threadWorkspace());
}

// every spec's energy of one particle; `weights` (per spec) scale the gradient added into grad
// (`gradientOnly`: a spec whose weight is 0 is skipped outright - its energy is computed by the JavaScript and read by
// nothing, and it adds no gradient - so the guidance loop's result is the JavaScript's to the bit, at a fraction of it)
inline std::vector<double> energies(const double* c, const Tables& t, const StepParams& p, const std::vector<Spec>& specs,
                                    double* grad = nullptr, const std::vector<double>* weights = nullptr,
                                    bool gradientOnly = false) {
  auto& ws = detail::threadWorkspace();
  detail::extractAllFlatParams(p, specs.size(), ws.tmpFps);
  const auto& fps = ws.tmpFps;
  const size_t S = specs.size();

  // Check if both Inter and Intra VDW are active (fuse into one spatial hash pass!)
  int interIdx = -1, intraIdx = -1, nInter = 0, nIntra = 0;
  ws.tmpKinds.resize(S);
  for (size_t i = 0; i < S; ++i) {
    ws.tmpKinds[i] = detail::parseKind(specs[i].kind);
    const double w = weights ? (*weights)[i] : 1.0;
    if (gradientOnly && w == 0.0) continue;
    if (ws.tmpKinds[i] == detail::SK_INTER_VDW) { interIdx = (int)i; ++nInter; }
    else if (ws.tmpKinds[i] == detail::SK_INTRA_VDW) { intraIdx = (int)i; ++nIntra; }
  }

  std::vector<double> out(S, 0.0);
  bool fusedReady = false, fusedHasI = false, fusedHasP = false;
  double fusedSInter = 0.0, fusedSIntra = 0.0;
  if (nInter == 1 && nIntra == 1) {
    const double sInter = 1.0 - fps[interIdx].buffer;
    const double sIntra = 1.0 - fps[intraIdx].buffer;
    if (!(std::isfinite(sInter) && sInter <= 0.0) && !(std::isfinite(sIntra) && sIntra <= 0.0)) {
      auto& atoms = ws.tmpAtoms;
      atoms.clear();
      double maxRI = 0.0, maxRP = 0.0;
      int firstCh = -1; bool multiCh = false, anyI = false, anyP = false;
      for (int a = 0; a < t.nPad; ++a) {
        const bool inI = t.interMask[a] != 0, inP = t.polyMask[a] != 0;
        if (inI) {
          anyI = true; maxRI = std::max(maxRI, t.radius[a]);
          if (firstCh < 0) firstCh = t.chain[a];
          else if (t.chain[a] != firstCh) multiCh = true;
        }
        if (inP) { anyP = true; maxRP = std::max(maxRP, t.radius[a]); }
        if (inI || inP) atoms.push_back(a);
      }
      const double rI = (maxRI + maxRI) * sInter + 1e-6, rP = (maxRP + maxRP) * sIntra + 1e-6;
      const bool actI = anyI && (rI > 0.0) && std::isfinite(rI);
      const bool actP = anyP && (rP > 0.0) && std::isfinite(rP);
      if (actI || actP) {
        auto checkOne = [&](const std::vector<int>& mask) {
          for (int a = 0; a < t.nPad; ++a)
            if (mask[a] && (!std::isfinite(c[a * 3]) || !std::isfinite(c[a * 3 + 1]) || !std::isfinite(c[a * 3 + 2])))
              throw std::runtime_error("non-finite VDW coordinate at atom " + std::to_string(a));
        };
        if (interIdx < intraIdx) { if (actI) checkOne(t.interMask); if (actP) checkOne(t.polyMask); }
        else { if (actP) checkOne(t.polyMask); if (actI) checkOne(t.interMask); }
        const bool wantI = actI && multiCh, wantP = actP;
        if (wantI || wantP) {
          if (!(wantI && wantP)) {
            const auto& keepMask = wantI ? t.interMask : t.polyMask;
            size_t wr = 0;
            for (int a : atoms) if (keepMask[a]) atoms[wr++] = a;
            atoms.resize(wr);
          }
          ws.buildAndQueryChannels(c, atoms, t.chain, t.radius, t.interMask, t.polyMask,
                                   wantI, sInter, 0.0, wantP, sIntra, 0.0, std::max(wantI ? rI : 0.0, wantP ? rP : 0.0));
          fusedHasI = wantI; fusedHasP = wantP; fusedSInter = sInter; fusedSIntra = sIntra;
        }
      }
      fusedReady = true;
    }
  }

  for (size_t i = 0; i < S; ++i) {
    const double w = weights ? (*weights)[i] : 1.0;
    if (gradientOnly && w == 0.0) { out[i] = 0.0; continue; }
    if (fusedReady && (int)i == interIdx) {
      if (fusedHasI) out[i] = ws.canonicalizeAndEval(t.nPad, ws.rawInter, t.interEx, t.radius, fusedSInter, c, grad && w != 0.0 ? grad : nullptr, w);
      continue;
    }
    if (fusedReady && (int)i == intraIdx) {
      if (fusedHasP) out[i] = ws.canonicalizeAndEval(t.nPad, ws.rawIntra, t.polyEx, t.radius, fusedSIntra, c, grad && w != 0.0 ? grad : nullptr, w);
      continue;
    }
    out[i] = detail::evalSpecScalar(ws.tmpKinds[i], specs[i].kind, (int)i, c, t, fps[i], grad && w != 0.0 ? grad : nullptr, w, ws);
  }
  return out;
}

// ---- the weighted rigid alignment (cpu/af3/diffusion/rigid-align.js weightedRigidAlign), its float32 result ---------
inline void symmetricEigen(const double* m, double values[3], double v[9]) {
  double a[9];
  std::memcpy(a, m, sizeof a);
  const double I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::memcpy(v, I, sizeof I);
  static const int PQ[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  for (int sweep = 0; sweep < 24; ++sweep) {
    double off = 0;
    for (auto& pq : PQ) off += a[pq[0] * 3 + pq[1]] * a[pq[0] * 3 + pq[1]];
    if (off < 1e-30) break;
    for (auto& pq : PQ) {
      const int p = pq[0], q = pq[1];
      const double apq = a[p * 3 + q];
      if (std::fabs(apq) < 1e-300) continue;
      const double theta = (a[q * 3 + q] - a[p * 3 + p]) / (2 * apq);
      const double t = jsSign(theta != 0 && !std::isnan(theta) ? theta : 1) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
      const double c = 1 / std::sqrt(t * t + 1), s = t * c;
      for (int k = 0; k < 3; ++k) { double akp = a[k * 3 + p], akq = a[k * 3 + q]; a[k * 3 + p] = c * akp - s * akq; a[k * 3 + q] = s * akp + c * akq; }
      for (int k = 0; k < 3; ++k) { double apk = a[p * 3 + k], aqk = a[q * 3 + k]; a[p * 3 + k] = c * apk - s * aqk; a[q * 3 + k] = s * apk + c * aqk; }
      for (int k = 0; k < 3; ++k) { double vkp = v[k * 3 + p], vkq = v[k * 3 + q]; v[k * 3 + p] = c * vkp - s * vkq; v[k * 3 + q] = s * vkp + c * vkq; }
    }
  }
  values[0] = a[0]; values[1] = a[4]; values[2] = a[8];
}

BE2STEER_NO_FMA_ATTR
inline void rigidAlignInto(const std::vector<double>& x, const std::vector<double>& target, const std::vector<double>& weights,
                           std::vector<double>& out) {
  BE2STEER_FP_CONTRACT_OFF_BLOCK
  const int atoms = (int)weights.size();
  double total = 0, centre[3] = {0, 0, 0}, centreTarget[3] = {0, 0, 0};
  for (int atom = 0; atom < atoms; ++atom) {
    const double w = weights[atom];
    total += w;
    for (int axis = 0; axis < 3; ++axis) { centre[axis] += w * x[atom * 3 + axis]; centreTarget[axis] += w * target[atom * 3 + axis]; }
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
  symmetricEigen(hth, values, vectors);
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
  if (x.size() > (size_t)atoms * 3)
    std::fill(out.begin() + (size_t)atoms * 3, out.end(), 0.0);  // (a Float32Array: its untouched tail is 0)
#if BE2STEER_X86_AVX2
  if (atoms >= 4) {
    const int lvl = detail::simdLevel();
#if BE2STEER_X86_AVX512F
    if (lvl >= 2 && atoms >= 8) {
      detail::rigidAlignTransformAvx512F(x.data(), out.data(), atoms, centre, r, centreTarget);
      return;
    }
#endif
    if (lvl >= 1) {
      detail::rigidAlignTransformAvx2(x.data(), out.data(), atoms, centre, r, centreTarget);
      return;
    }
  }
#endif
  for (int atom = 0; atom < atoms; ++atom) {
    const double dx = x[atom * 3] - centre[0], dy = x[atom * 3 + 1] - centre[1], dz = x[atom * 3 + 2] - centre[2];
    out[atom * 3] = fr((((0.0 + dx * r[0]) + dy * r[1]) + dz * r[2]) + centreTarget[0]);
    out[atom * 3 + 1] = fr((((0.0 + dx * r[3]) + dy * r[4]) + dz * r[5]) + centreTarget[1]);
    out[atom * 3 + 2] = fr((((0.0 + dx * r[6]) + dy * r[7]) + dz * r[8]) + centreTarget[2]);
  }
}

inline std::vector<double> rigidAlign(const std::vector<double>& x, const std::vector<double>& target, const std::vector<double>& weights) {
  std::vector<double> out;
  rigidAlignInto(x, target, weights, out);
  return out;
}

// ---- the steered sampler (sampler.js steeredSample) -----------------------------------------------------------------
using Particles = std::vector<std::vector<double>>;
struct Draws {
  std::function<Particles()> x0;
  // step k: each particle's rotation (row-major 3x3, applied as x R), translation and N(0, 1) noise
  std::function<void(int, std::vector<std::array<double, 9>>&, std::vector<std::array<double, 3>>&, Particles&)> step;
  std::function<std::vector<double>(int, int)> uniform;     // (resampling event, groups) -> one uniform a group
};
struct SteerSettings {
  int steps = 200, gdSteps = 20;
  double stepScale = 1.0, noiseScale = 1.0, gamma0 = 0.8, gammaMin = 1.0, fkLambda = 4.0;
  int resamplingInterval = 3;          // edm_fk; 0 = none (edm_gd)
  int groupSize = 0;                   // 0: every particle one group
};
struct TraceRow { int k; bool resample; std::vector<double> w; std::vector<int> idx; std::vector<double> energy; };

// edm_sample_schedule: num_steps Karras levels (x sigma_data), then 0, in float32 as the vendor's
inline std::vector<double> schedule(int numSteps) {
  if (numSteps < 2) throw std::runtime_error("BioEmu2 samples with at least 2 steps");
  const double inv = 1.0 / RHO;
  const double hi = fr(std::pow(fr(SIGMA_MAX), inv)), lo = fr(std::pow(fr(SIGMA_MIN), inv));
  std::vector<double> out(numSteps + 1, 0.0);
  for (int k = 0; k < numSteps; ++k) {
    const double s = fr(std::pow(fr(hi + fr(fr((double)k / fr(numSteps - 1)) * fr(lo - hi))), RHO));
    out[k] = fr(s * fr(SIGMA_DATA));
  }
  return out;
}

inline void centreAndRotateInto(const std::vector<double>& x, const std::vector<double>& mask,
                                const std::array<double, 9>& rot, const std::array<double, 3>& trans,
                                std::vector<double>& out) {
  const size_t n = mask.size();
  double w = 0, c0 = 0, c1 = 0, c2 = 0;
  const double* xp = x.data();
  for (size_t a = 0; a < n; ++a) if (mask[a] != 0) {
    w += 1;
    c0 += xp[a * 3]; c1 += xp[a * 3 + 1]; c2 += xp[a * 3 + 2];
  }
  if (w > 0.0) { c0 /= w; c1 /= w; c2 /= w; }
  out.resize(x.size());
  if (x.size() > n * 3) std::fill(out.begin() + n * 3, out.end(), 0.0);
  double* op = out.data();
  const double r0 = rot[0], r1 = rot[1], r2 = rot[2];
  const double r3 = rot[3], r4 = rot[4], r5 = rot[5];
  const double r6 = rot[6], r7 = rot[7], r8 = rot[8];
  const double t0 = trans[0], t1 = trans[1], t2 = trans[2];
  for (size_t a = 0; a < n; ++a) {
    const double v0 = xp[a * 3] - c0, v1 = xp[a * 3 + 1] - c1, v2 = xp[a * 3 + 2] - c2;
    op[a * 3] = v0 * r0 + v1 * r3 + v2 * r6 + t0;
    op[a * 3 + 1] = v0 * r1 + v1 * r4 + v2 * r7 + t1;
    op[a * 3 + 2] = v0 * r2 + v1 * r5 + v2 * r8 + t2;
  }
}
inline std::vector<double> centreAndRotate(const std::vector<double>& x, const std::vector<double>& mask,
                                           const std::array<double, 9>& rot, const std::array<double, 3>& trans) {
  std::vector<double> out;
  centreAndRotateInto(x, mask, rot, trans, out);
  return out;
}
inline std::vector<double> rotateOnly(const std::vector<double>& x, const std::array<double, 9>& rot) {
  std::vector<double> out(x.size());
  for (size_t a = 0; a < x.size() / 3; ++a)
    for (int s = 0; s < 3; ++s) out[a * 3 + s] = x[a * 3] * rot[s] + x[a * 3 + 1] * rot[3 + s] + x[a * 3 + 2] * rot[6 + s];
  return out;
}
inline std::vector<double> groupedSoftmax(const std::vector<double>& logw, int group) {
  if (group <= 0) throw std::invalid_argument("resampling group must be positive");
  std::vector<double> out(logw.size());
  for (size_t g = 0; g < logw.size(); g += group) {
    const size_t end = std::min(g + group, logw.size());
    double max = -INF;
    for (size_t i = g; i < end; ++i) max = std::max(max, logw[i]);
    double sum = 0;
    for (size_t i = g; i < end; ++i) { out[i] = std::exp(logw[i] - max); sum += out[i]; }
    for (size_t i = g; i < end; ++i) out[i] /= sum;
  }
  return out;
}
inline std::vector<int> systematicResample(const std::vector<double>& w, int group, const std::vector<double>& u) {
  std::vector<int> out(w.size());
  if (group <= 0 || u.size() != w.size() / group + (w.size() % group != 0))
    throw std::invalid_argument("resampling needs one uniform per group");
  std::vector<double> cum;
  cum.reserve((size_t)std::min<size_t>((size_t)group, w.size()));
  for (size_t g = 0; g < u.size(); ++g) {
    const int n = (int)std::min<size_t>(group, w.size() - g * group);
    cum.clear();
    double s = 0;
    for (int i = 0; i < n; ++i) { s += w[g * group + i]; cum.push_back(s); }
    for (int i = 0; i < n; ++i) {
      const double pos = (i + u[g]) / n;
      int idx = 0;
      while (idx < n && cum[idx] < pos) ++idx;              // searchsorted, side='left'
      out[g * group + i] = std::min(idx, n - 1) + (int)g * group;
    }
  }
  return out;
}

using Denoise = std::function<Particles(const Particles&, double, const Particles*)>;
// where a steered run's host time went (ms): the FK energies, the guidance descent, the realignment
struct SteerTimes { double energies = 0, guidance = 0, align = 0; };
inline SteerTimes STEER_TIMES;
inline double since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// fn(p) for every particle, on a persistent worker pool (up to hardware_concurrency threads)
inline void forParticles(int P, const std::function<void(int)>& fn) {
  detail::globalPool().run(P, fn);
}

namespace detail {

// Per-particle trajectory workspace owned across the entire gdSteps=0..gdSteps-1 loop
struct ParticleGdState {
  SpatialWorkspace ws;
  std::vector<double> at, grad, upd, grad0;  // grad0: cached gs=0 gradient when fused with FK resampling
  double curVdwSkin = 0.0;                   // adaptive Verlet skin (drops when collapsed)
  double lastAvgPerCell = 0.0;               // density estimate from previous VDW build
  bool hasGrad0 = false;
  std::vector<Bitset64> activeBits;          // per spec index (for local potentials)
  std::vector<uint8_t> specForceFull;        // per spec index: if >25% atoms moved, bypass CSR walk & run linear scan!
  std::vector<int> specDirtySince;           // per spec index: last gs whose movedAtoms were folded into activeBits
  std::vector<std::vector<int>> moveLog;     // moveLog[gs] = atoms that moved at substep gs
  std::vector<double> coef;                  // per-spec guidance weights reused across steps
  std::vector<int> seen;                     // last substep that evaluated each firing set

  struct RbStepBounds {
    std::vector<double> lo, hi, lo2Safe, hi2Safe;
  };

  void initForSpecs(int nAtoms, size_t nSpecs, int gdSteps) {
    at.resize((size_t)nAtoms * 3);
    grad.resize((size_t)nAtoms * 3);
    upd.resize((size_t)nAtoms * 3);
    grad0.resize((size_t)nAtoms * 3);
    activeBits.resize(nSpecs);
    specForceFull.assign(nSpecs, 1);
    specDirtySince.assign(nSpecs, -1);
    moveLog.resize(std::max(1, gdSteps));
    coef.assign(nSpecs, 0.0);
    seen.assign((size_t)std::max(0, gdSteps), -1);
  }
};

template <class Fn>
inline void forActiveTerms(int K, bool full, Bitset64& bits, Fn&& evalTerm) {
  if (full) {
    bits.clearAll(K);
    for (int k = 0; k < K; ++k) if (evalTerm(k)) bits.set(k);
  } else {
    bits.forEachSet([&](int k) {
      if (evalTerm(k)) bits.set(k);
      else bits.clear(k);
    });
  }
}

// Evaluate one local potential over either ALL terms (full=true, populating activeBits) or ONLY set bits in activeBits
// (in exact ascending index order -> 100% bit-identical to full scan!).
inline double evalLocalSpecActive(SpecKind sk, int si, const double* c, const Tables& t, const CompiledPlan& plan,
                                  const FlatParams& fp, const ParticleGdState::RbStepBounds& rbB,
                                  double* grad, double weight, bool full, Bitset64& bits) {
  double total = 0.0;
  switch (sk) {
    case SK_BOND_LEN: {
      const int K = (int)t.bondI.size();
      if (K == 0) return 0.0;
      if (t.bondJ.size() < (size_t)K)
        throw std::runtime_error("steer: bondJ shorter than bondI");
      const auto& bb = plan.bondBounds[si];
      const auto& lo = bb.lo ? *bb.lo : t.bondLower.at(si);
      const auto& hi = bb.hi ? *bb.hi : t.bondUpper.at(si);
      if (lo.size() < (size_t)K || hi.size() < (size_t)K ||
          bb.lo2Safe.size() < (size_t)K || bb.hi2Safe.size() < (size_t)K)
        throw std::runtime_error("steer: bond bounds shorter than bondI");
      const auto* bI = t.bondI.data(), *bJ = t.bondJ.data();
      const auto* lo2 = bb.lo2Safe.data(), *hi2 = bb.hi2Safe.data();
      forActiveTerms(K, full, bits, [&](int k) {
        bool v = false;
        total += evalDistFlatBottom(c, bI[k], bJ[k], lo[k], hi[k], lo2[k], hi2[k], grad, weight, v);
        return v;
      });
      return total;
    }
    case SK_BOND_ANG: {
      const int K = (int)t.angleI.size();
      if (K == 0) return 0.0;
      if (t.angleJ.size() < (size_t)K || t.angleC.size() < (size_t)K)
        throw std::runtime_error("steer: angleJ/angleC shorter than angleI");
      const auto& ab = plan.angleBounds[si];
      const auto& lo = ab.lo ? *ab.lo : t.angleLower.at(si);
      const auto& hi = ab.hi ? *ab.hi : t.angleUpper.at(si);
      if (lo.size() < (size_t)K || hi.size() < (size_t)K || ab.fast.size() < (size_t)K)
        throw std::runtime_error("steer: angle bounds shorter than angleI");
      const auto* aI = t.angleI.data(), *aJ = t.angleJ.data(), *aC = t.angleC.data();
      const auto* fb = ab.fast.data();
      forActiveTerms(K, full, bits, [&](int k) {
        bool v = false;
        total += evalAngleFast(c, aI[k], aJ[k], aC[k], lo[k], hi[k], fb[k], grad, weight, v);
        return v;
      });
      return total;
    }
    case SK_LOCAL_CLASH: {
      const int K = (int)t.clashI.size();
      if (K == 0) return 0.0;
      if (t.clashJ.size() < (size_t)K)
        throw std::runtime_error("steer: clashJ shorter than clashI");
      const double minimum = fp.minDistance, min2 = safeMin2(minimum);
      const auto* cI = t.clashI.data(), *cJ = t.clashJ.data();
      forActiveTerms(K, full, bits, [&](int k) {
        bool v = false;
        total += evalOverlapFast(c, cI[k], cJ[k], minimum, min2, grad, weight, v);
        return v;
      });
      return total;
    }
    case SK_POSEBUSTERS: {
      const int K = (int)t.rbI.size();
      if (K == 0) return 0.0;
      if (t.rbJ.size() < (size_t)K || rbB.lo.size() < (size_t)K || rbB.hi.size() < (size_t)K ||
          rbB.lo2Safe.size() < (size_t)K || rbB.hi2Safe.size() < (size_t)K)
        throw std::runtime_error("steer: PoseBusters bounds shorter than rbI");
      const auto* rI = t.rbI.data(), *rJ = t.rbJ.data();
      forActiveTerms(K, full, bits, [&](int k) {
        bool v = false;
        total += evalDistFlatBottom(c, rI[k], rJ[k], rbB.lo[k], rbB.hi[k], rbB.lo2Safe[k], rbB.hi2Safe[k], grad, weight, v);
        return v;
      });
      return total;
    }
    case SK_CHIRAL:
    case SK_STEREO:
    case SK_PLANAR: {
      const auto& idx = sk == SK_CHIRAL ? t.chiral : sk == SK_STEREO ? t.stereo : t.planarImp;
      const int K = (int)idx.size();
      if (K == 0) return 0.0;
      if (sk == SK_CHIRAL && t.chiralOri.size() < (size_t)K)
        throw std::runtime_error("steer: chiralOri shorter than chiral");
      if (sk == SK_STEREO && t.stereoOri.size() < (size_t)K)
        throw std::runtime_error("steer: stereoOri shorter than stereo");
      const double b = fr(fp.buffer);
      const double negB = -b;
      const double piMinusB = (sk == SK_STEREO) ? fr(fr(M_PI) - b) : 0.0;
      const bool absolute = (sk != SK_CHIRAL);
      forActiveTerms(K, full, bits, [&](int k) {
        double lo, hi;
        if (sk == SK_CHIRAL) { const bool o = t.chiralOri[k] != 0; lo = o ? b : -INF; hi = o ? INF : negB; }
        else if (sk == SK_STEREO) { const bool o = t.stereoOri[k] != 0; lo = o ? piMinusB : -INF; hi = o ? INF : b; }
        else { lo = -INF; hi = b; }
        double here = 0.0;
        bool v = false;
        dihedral(c, idx[k][0], idx[k][1], idx[k][2], idx[k][3], grad, [&](double theta) {
          const double val = absolute ? std::fabs(theta) : theta;
          auto [e, de] = flatBottom(val, lo, hi);
          here = e;
          v = (de != 0.0) || !(e == 0.0);
          return de * weight * (absolute ? jsSign(theta) : 1.0);
        });
        total += here;
        return v;
      });
      return total;
    }
    default:
      return 0.0;
  }
}

inline const CsrIncidence* incidenceOf(SpecKind sk, const CompiledPlan& plan) {
  switch (sk) {
    case SK_BOND_LEN: return &plan.incBond;
    case SK_BOND_ANG: return &plan.incAngle;
    case SK_LOCAL_CLASH: return &plan.incClash;
    case SK_POSEBUSTERS: return &plan.incRb;
    case SK_CHIRAL: return &plan.incChiral;
    case SK_STEREO: return &plan.incStereo;
    case SK_PLANAR: return &plan.incPlanar;
    default: return nullptr;
  }
}

inline bool isLocalActiveKind(SpecKind sk) {
  return sk == SK_BOND_LEN || sk == SK_BOND_ANG || sk == SK_LOCAL_CLASH ||
         sk == SK_POSEBUSTERS || sk == SK_CHIRAL || sk == SK_STEREO || sk == SK_PLANAR;
}

inline void prepareRbStepBounds(const Tables& t, const CompiledPlan& plan, const std::vector<FlatParams>& fps,
                                std::vector<ParticleGdState::RbStepBounds>& out) {
  const size_t S = plan.kinds.size();
  out.resize(S);
  const size_t K = t.rbI.size();
  if (K == 0) return;
  for (size_t i = 0; i < S; ++i) {
    if (plan.kinds[i] != SK_POSEBUSTERS) continue;
    if (t.rbJ.size() < K || t.rbBond.size() < K || t.rbAngle.size() < K ||
        t.rbLower.size() < K || t.rbUpper.size() < K)
      throw std::runtime_error("steer: PoseBusters parallel tables shorter than rbI");
    auto& b = out[i];
    b.lo.resize(K); b.hi.resize(K); b.lo2Safe.resize(K); b.hi2Safe.resize(K);
    const double bb = fr(fps[i].bondBuffer), ab = fr(fps[i].angleBuffer), cb = fr(fps[i].clashBuffer);
    const double mb = std::min(bb, ab);
    for (size_t k = 0; k < K; ++k) {
      const bool bond = t.rbBond[k] != 0, ang = t.rbAngle[k] != 0;
      const double lo0 = fr(t.rbLower[k]), hi0 = fr(t.rbUpper[k]);
      const double buffer = bond && !ang ? bb : !bond && ang ? ab : bond && ang ? mb : cb;
      const double lo = fr(lo0 * fr(1 - buffer));
      const double hi = bond || ang ? fr(hi0 * fr(1 + buffer)) : INF;
      b.lo[k] = lo; b.hi[k] = hi;
      safeDist2Bounds(lo, hi, b.lo2Safe[k], b.hi2Safe[k]);
    }
  }
}

// Unified compiled-plan step evaluator for BOTH steeredSample (with ParticleGdState active sets + adaptive Verlet)
// and fkcSample (with SpatialWorkspace Verlet cache sharing across tN/tC at 0 displacement).
inline void evalCompiledStep(const double* c, const Tables& t, const CompiledPlan& plan,
                             const std::vector<FlatParams>& fps, const std::vector<Spec>& specs,
                             const std::vector<ParticleGdState::RbStepBounds>* rbStep,
                             bool wantEnergy, std::vector<double>* energyOut,
                             double* grad, const std::vector<double>* gradWeights,
                             bool fullLocal, ParticleGdState* st, SpatialWorkspace& ws,
                             bool cacheVerlet, double vdwSkin) {
  const size_t S = specs.size();
  if (energyOut) energyOut->assign(S, 0.0);

  int interIdx = -1, intraIdx = -1, nInter = 0, nIntra = 0;
  for (size_t i = 0; i < S; ++i) {
    const double gw = gradWeights ? (*gradWeights)[i] : 0.0;
    if (!wantEnergy && gw == 0.0) continue;
    if (plan.kinds[i] == SK_INTER_VDW) { interIdx = (int)i; ++nInter; }
    else if (plan.kinds[i] == SK_INTRA_VDW) { intraIdx = (int)i; ++nIntra; }
  }

  bool vdwReadyInter = false, vdwReadyIntra = false;
  bool vdwHasInter = false, vdwHasIntra = false;
  bool vdwDirectEval = false;
  double vdwSInter = 0.0, vdwSIntra = 0.0;
  if (nInter <= 1 && nIntra <= 1 && (nInter + nIntra) > 0) {
    auto vdwAct = [&](int idx, double maxR, const std::vector<int>& atoms, double& sOut, double& reachOut) -> bool {
      if (idx < 0) return false;
      sOut = 1.0 - fps[idx].buffer;
      if (std::isfinite(sOut) && sOut <= 0.0) return false;
      reachOut = (maxR + maxR) * sOut + 1e-6;
      return !atoms.empty() && (reachOut > 0.0) && std::isfinite(reachOut);
    };
    double sInter = 0.0, rInter = 0.0, sIntra = 0.0, rIntra = 0.0;
    const bool actInter = vdwAct(interIdx, plan.maxRInter, plan.interAtoms, sInter, rInter);
    const bool actIntra = vdwAct(intraIdx, plan.maxRPoly, plan.polyAtoms, sIntra, rIntra);
    auto checkOrderFinite = [&]() {
      if (interIdx >= 0 && intraIdx >= 0 && interIdx < intraIdx) {
        if (actInter) checkFiniteAtoms(c, plan.interAtoms);
        if (actIntra) checkFiniteAtoms(c, plan.polyAtoms);
      } else {
        if (actIntra) checkFiniteAtoms(c, plan.polyAtoms);
        if (actInter) checkFiniteAtoms(c, plan.interAtoms);
      }
    };
    const bool needInter = actInter && plan.interMultiChain;
    const bool needIntra = actIntra;
    if (!needInter && !needIntra) {
      checkOrderFinite();
      vdwReadyInter = (interIdx >= 0);
      vdwReadyIntra = (intraIdx >= 0);
    } else {
      bool hit = cacheVerlet &&
                 (!needInter || (ws.vInter.valid && ws.vInter.builtS == sInter)) &&
                 (!needIntra || (ws.vIntra.valid && ws.vIntra.builtS == sIntra));
      if (hit) {
        const double minSkin = std::min(needInter ? ws.vInter.skin : INF, needIntra ? ws.vIntra.skin : INF);
        bool allFin = true;
        double max1 = 0.0, max2 = 0.0;
        const double* ref = ws.verletRef.data();
        const auto& checkAtoms = (needInter && needIntra) ? plan.unionVdwAtoms : needInter ? plan.interAtoms : plan.polyAtoms;
        for (int a : checkAtoms) {
          const int a3 = a * 3;
          const double x = c[a3], y = c[a3 + 1], z = c[a3 + 2];
          if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) { allFin = false; break; }
          const double dx = x - ref[a3], dy = y - ref[a3 + 1], dz = z - ref[a3 + 2];
          const double d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > max2) {
            if (d2 > max1) { max2 = max1; max1 = d2; }
            else max2 = d2;
          }
        }
        if (!allFin) {
          checkOrderFinite();
          hit = false;
        } else if (max1 > 0.0 && std::sqrt(max1) + std::sqrt(max2) > minSkin - 1e-7) {
          // Zero displacement (max1 == 0.0) is an exact hit even when skin == 0.0 (e.g. fkcSample tN -> tC)!
          hit = false;
          if (st) st->curVdwSkin = (st->lastAvgPerCell <= 6.0 && vdwSkin > 0.0) ? std::min(vdwSkin, 0.90) : 0.0;
        }
      }
      if (!hit) {
        checkOrderFinite();
        const double skinUse = cacheVerlet ? (st ? std::min(vdwSkin, st->curVdwSkin) : vdwSkin) : 0.0;
        const double cut = std::max(needInter ? rInter + skinUse : 0.0, needIntra ? rIntra + skinUse : 0.0);
        const auto& atoms = (needInter && needIntra) ? plan.unionVdwAtoms : needInter ? plan.interAtoms : plan.polyAtoms;
        const double avgPerCell = ws.buildAndQueryChannels(
            c, atoms, t.chain, t.radius, t.interMask, t.polyMask,
            needInter, sInter, skinUse, needIntra, sIntra, skinUse, cut);
        if (st) {
          st->lastAvgPerCell = avgPerCell;
          if (avgPerCell > 10.0) st->curVdwSkin = 0.0;
          else if (avgPerCell > 5.0 && st->curVdwSkin > 0.65) st->curVdwSkin = 0.65;
        }
        const bool storeVerlet = cacheVerlet && (st ? (skinUse > 0.0) : true);
        if (storeVerlet) {
          if (needInter) {
            ws.canonicalizeAndFilter(plan.nPad, ws.rawInter, t.interEx, t.radius, sInter, ws.vInter.pairs);
            ws.vInter.builtS = sInter; ws.vInter.skin = skinUse; ws.vInter.valid = true;
          } else ws.vInter.valid = false;
          if (needIntra) {
            ws.canonicalizeAndFilter(plan.nPad, ws.rawIntra, t.polyEx, t.radius, sIntra, ws.vIntra.pairs);
            ws.vIntra.builtS = sIntra; ws.vIntra.skin = skinUse; ws.vIntra.valid = true;
          } else ws.vIntra.valid = false;
          ws.verletRef.assign(c, c + (size_t)plan.nPad * 3);
          ws.verletAtoms = atoms;
        } else {
          ws.vInter.valid = false;
          ws.vIntra.valid = false;
          vdwDirectEval = true;
          vdwSInter = sInter;
          vdwSIntra = sIntra;
        }
      }
      vdwReadyInter = (interIdx >= 0);
      vdwReadyIntra = (intraIdx >= 0);
      vdwHasInter = needInter;
      vdwHasIntra = needIntra;
    }
  }

  // Evaluate ALL specs in exact canonical spec order `0..S-1` for 100% bit-exact grad accumulation!
  for (size_t i = 0; i < S; ++i) {
    const double gw = gradWeights ? (*gradWeights)[i] : 0.0;
    if (!wantEnergy && gw == 0.0) continue;
    double* gPtr = (grad && gw != 0.0) ? grad : nullptr;
    if ((int)i == interIdx && vdwReadyInter) {
      if (vdwHasInter) {
        const double e = vdwDirectEval
            ? ws.canonicalizeAndEval(plan.nPad, ws.rawInter, t.interEx, t.radius, vdwSInter, c, gPtr, gw)
            : SpatialWorkspace::evalVdwPairList(c, ws.vInter.pairs, gPtr, gw);
        if (energyOut) (*energyOut)[i] = e;
      }
      continue;
    }
    if ((int)i == intraIdx && vdwReadyIntra) {
      if (vdwHasIntra) {
        const double e = vdwDirectEval
            ? ws.canonicalizeAndEval(plan.nPad, ws.rawIntra, t.polyEx, t.radius, vdwSIntra, c, gPtr, gw)
            : SpatialWorkspace::evalVdwPairList(c, ws.vIntra.pairs, gPtr, gw);
        if (energyOut) (*energyOut)[i] = e;
      }
      continue;
    }
    const SpecKind sk = plan.kinds[i];
    double e = 0.0;
    if (st && rbStep && isLocalActiveKind(sk)) {
      const bool doFull = fullLocal || (st->specForceFull[i] != 0);
      e = evalLocalSpecActive(sk, (int)i, c, t, plan, fps[i], (*rbStep)[i], gPtr, gw, doFull, st->activeBits[i]);
      st->specForceFull[i] = 0;
    } else {
      e = evalSpecScalar(sk, specs[i].kind, (int)i, c, t, fps[i], gPtr, gw, ws, &plan);
    }
    if (energyOut) (*energyOut)[i] = e;
  }
}

}  // namespace detail

// edm_steered_sampler: presets edm_gd (resamplingInterval 0) and edm_fk (3). The particles after the last step.
inline Particles steeredSample(const Denoise& denoise, const Tables& tables, const std::vector<double>& mask, int P,
                               const Draws& draws, const SteerSettings& o, const std::vector<Spec>& specs,
                               Particles* companion = nullptr, std::vector<TraceRow>* trace = nullptr,
                               const std::function<void(int, int)>& progress = nullptr) {
  const int group = o.groupSize > 0 ? o.groupSize : P;
  if (P <= 0) throw std::invalid_argument("resampling needs at least one particle");
  const int groups = 1 + (P - 1) / group;
  const std::vector<double> sig = schedule(o.steps);
  std::vector<double> gam(sig.size());
  for (size_t k = 0; k < sig.size(); ++k) gam[k] = sig[k] > o.gammaMin ? fr(o.gamma0) : 0;
  const int last = o.steps - 1;
  const size_t n = mask.size();
  const size_t n3 = n * 3;
  const int nGdAtoms = std::min<int>(tables.nPad, (int)n);

  detail::CompiledPlan plan;
  plan.build(tables, specs, o.gdSteps > 1);

  Particles x = draws.x0();
  for (auto& v : x) for (auto& a : v) a = fr(sig[0] * a);
  Particles sgu(P, std::vector<double>(n3, 0.0));
  Particles noise(P, std::vector<double>(n3, 0.0)), noisy(P, std::vector<double>(n3, 0.0));
  Particles scratchX(P, std::vector<double>(n3, 0.0)), scratchSgu(P, std::vector<double>(n3, 0.0));
  std::vector<double> ePrev(P, 0.0);
  bool hasPrev = false;
  Particles comp = companion ? *companion : Particles();
  const bool withComp = companion != nullptr;
  int uniformIndex = -1;
  std::vector<std::array<double, 9>> rot;
  std::vector<std::array<double, 3>> trans;
  Particles eps;

  // Per-particle persistent GD + Verlet state (zero per-step allocations!)
  std::vector<detail::ParticleGdState> pStates(P);
  const int nBuf = (int)std::max<size_t>((size_t)tables.nPad, n);
  for (int p = 0; p < P; ++p) pStates[p].initForSpecs(nBuf, specs.size(), o.gdSteps);
  std::vector<detail::FlatParams> fps;
  std::vector<detail::ParticleGdState::RbStepBounds> rbStep;
  std::vector<std::vector<double>> each(P);
  std::vector<double> un(P);
  std::vector<int> idx(P);
  std::vector<double> nextE(P);
  std::vector<int> activeSpecs;
  activeSpecs.reserve(specs.size());
  std::vector<int> firing((size_t)std::max(0, o.gdSteps), -1);
  Particles pickScratch(P);

  // Adaptive Verlet skin for VDW across gs=0,5,10,15 (1.15 A on normal/sparse proteins covers typical GD drift!)
  constexpr double VERLET_SKIN = 1.15;
  const bool parallelCheap = ((size_t)P * n >= 32768);

  for (int k = 0; k < o.steps; ++k) {
    const double sTm = sig[k], sT = sig[k + 1], g = gam[k + 1];
    const double tHat = fr(sTm * (1 + g));
    const double noiseVar = o.noiseScale * o.noiseScale * std::max(tHat * tHat - sTm * sTm, 0.0);
    const double noiseStd = fr(std::sqrt(noiseVar));
    const bool resample = o.resamplingInterval > 0 && (k % o.resamplingInterval == 0 || k == last);
    if (resample) uniformIndex += 1;
    const double tNorm = 1.0 - (double)(k + 1) / o.steps;
    const StepParams prm = stepParameters(tNorm, specs);
    detail::extractAllFlatParams(prm, specs.size(), fps);
    detail::prepareRbStepBounds(tables, plan, fps, rbStep);
    draws.step(k, rot, trans, eps);

    // Parallel (when large) or inline centreAndRotate + rotateOnly + noise/noisy (zero per-step allocations!)
    auto prepParticle = [&](int p) {
      double wSum = 0.0, ctr[3] = {0.0, 0.0, 0.0};
      const double* xp = x[p].data();
      for (size_t a = 0; a < n; ++a) if (mask[a] != 0.0) {
        wSum += 1.0;
        ctr[0] += xp[a * 3]; ctr[1] += xp[a * 3 + 1]; ctr[2] += xp[a * 3 + 2];
      }
      if (wSum > 0.0) { ctr[0] /= wSum; ctr[1] /= wSum; ctr[2] /= wSum; }
      const auto& rp = rot[p];
      const auto& tp = trans[p];
      scratchX[p].resize(x[p].size());
      if (x[p].size() > n3) std::fill(scratchX[p].begin() + n3, scratchX[p].end(), 0.0);
      double* ox = scratchX[p].data();
      for (size_t a = 0; a < n; ++a) {
        const double v0 = xp[a * 3] - ctr[0], v1 = xp[a * 3 + 1] - ctr[1], v2 = xp[a * 3 + 2] - ctr[2];
        ox[a * 3] = v0 * rp[0] + v1 * rp[3] + v2 * rp[6] + tp[0];
        ox[a * 3 + 1] = v0 * rp[1] + v1 * rp[4] + v2 * rp[7] + tp[1];
        ox[a * 3 + 2] = v0 * rp[2] + v1 * rp[5] + v2 * rp[8] + tp[2];
      }
      if (withComp) comp[p] = centreAndRotate(comp[p], mask, rp, tp);
      scratchSgu[p].resize(sgu[p].size());
      const double* sp = sgu[p].data();
      double* os = scratchSgu[p].data();
      const size_t nS = sgu[p].size() / 3;
      for (size_t a = 0; a < nS; ++a) {
        const double v0 = sp[a * 3], v1 = sp[a * 3 + 1], v2 = sp[a * 3 + 2];
        os[a * 3] = v0 * rp[0] + v1 * rp[3] + v2 * rp[6];
        os[a * 3 + 1] = v0 * rp[1] + v1 * rp[4] + v2 * rp[7];
        os[a * 3 + 2] = v0 * rp[2] + v1 * rp[5] + v2 * rp[8];
      }
      const size_t sz = eps[p].size();
      noise[p].resize(sz);
      noisy[p].resize(x[p].size());
      const double* ep = eps[p].data();
      double* np = noise[p].data();
      double* nyp = noisy[p].data();
      for (size_t i = 0; i < sz; ++i) np[i] = noiseStd * ep[i];
      for (size_t i = 0; i < x[p].size(); ++i) nyp[i] = ox[i] + np[i];
    };
    if (parallelCheap) forParticles(P, prepParticle);
    else for (int p = 0; p < P; ++p) prepParticle(p);
    x.swap(scratchX);
    sgu.swap(scratchSgu);

    Particles x0 = denoise(noisy, tHat, withComp ? &comp : nullptr);
    std::vector<double> w(P, 1.0 / group);
    if (!resample && P % group) std::fill(w.end() - P % group, w.end(), 1.0 / (P % group));
    std::vector<double> energy = ePrev;

    // Reset per-step Verlet caches (coordinates jumped via denoiser); adapt initial skin from prior step's density!
    for (int p = 0; p < P; ++p) {
      pStates[p].ws.invalidateVerlet();
      const double avg = pStates[p].lastAvgPerCell;
      pStates[p].curVdwSkin = avg > 10.0 ? 0.0 : (avg > 5.0 ? 0.65 : VERLET_SKIN);
      pStates[p].hasGrad0 = false;
    }

    const bool doGd = (k < last && o.gdSteps > 0);
    // Can fuse FK resampling + gs=0 gradient into ONE pass whenever both run on identical x0[p]!
    // Note: at gs=0, 0 % interval[i] == 0 for every valid interval >= 1, so gs=0 weights are exactly prm.guidance!
    bool anyGuidance = false, anyVdwGuidance = false;
    if (doGd) {
      for (size_t i = 0; i < specs.size(); ++i) {
        if (prm.guidance[i] != 0.0) {
          anyGuidance = true;
          if (plan.kinds[i] == detail::SK_INTER_VDW || plan.kinds[i] == detail::SK_INTRA_VDW) anyVdwGuidance = true;
        }
      }
    }
    const bool fuseFkGd0 = resample && doGd && anyGuidance;

    auto phase = std::chrono::steady_clock::now();
    if (resample) {
      energy.assign(P, 0.0);
      forParticles(P, [&](int p) {
        auto& st = pStates[p];
        if (fuseFkGd0) {
          // Verify no -0.0 in x0[p] so raw x0[p] and (x0[p] + 0.0) are 100% bit-identical (even for degenerate atan2!)
          const double* xp = x0[p].data();
          bool hasNegZero = false;
          for (size_t i = 0; i < n3; ++i) {
            if (xp[i] == 0.0 && std::signbit(xp[i])) hasNegZero = true;
            st.at[i] = xp[i] + 0.0;
          }
          if (!hasNegZero) {
            std::fill(st.grad0.begin(), st.grad0.end(), 0.0);
            detail::evalCompiledStep(st.at.data(), tables, plan, fps, specs, &rbStep,
                                     /*wantEnergy=*/true, &each[p],
                                     st.grad0.data(), &prm.guidance,
                                     /*fullLocal=*/true, &st, st.ws,
                                     /*cacheVerlet=*/anyVdwGuidance, (anyVdwGuidance && o.gdSteps > 5) ? VERLET_SKIN : 0.0);
            st.hasGrad0 = true;
          } else {
            detail::evalCompiledStep(xp, tables, plan, fps, specs, &rbStep,
                                     /*wantEnergy=*/true, &each[p],
                                     nullptr, nullptr, /*fullLocal=*/true, &st, st.ws,
                                     /*cacheVerlet=*/false, 0.0);
          }
        } else {
          detail::evalCompiledStep(x0[p].data(), tables, plan, fps, specs, &rbStep,
                                   /*wantEnergy=*/true, &each[p],
                                   nullptr, nullptr, /*fullLocal=*/true, &st, st.ws,
                                   /*cacheVerlet=*/false, 0.0);
        }
      });
      for (int p = 0; p < P; ++p) {
        const auto& e = each[p];
        double sum = 0;
        for (size_t i = 0; i < e.size(); ++i) sum = sum + prm.resampling[i] * e[i];
        energy[p] = sum;
        const double logG = hasPrev ? ePrev[p] - energy[p] : -energy[p];
        double ll = 0;
        if (o.gdSteps > 0 && noiseVar > 0) {
          for (size_t i = 0; i < noise[p].size(); ++i) {
            const double a = noise[p][i], b = noise[p][i] + sgu[p][i];
            ll += a * a - b * b;
          }
          ll /= 2 * std::max(noiseVar, 1e-30);
        }
        const double value = ll + o.fkLambda * logG;
        un[p] = std::isfinite(value) ? value : -1e4;
      }
      w = groupedSoftmax(un, group);
    }
    STEER_TIMES.energies += since(phase);
    phase = std::chrono::steady_clock::now();
    if (doGd) {
      const std::vector<int> interval = guidanceInterval(tNorm, specs, &prm, k + 1);
      const double factor = (-o.stepScale * (sT - tHat)) / std::max(tHat, 1e-12);
      const size_t S = specs.size();

      // Precompute active spec list once outside particle loop
      activeSpecs.clear();
      for (size_t i = 0; i < S; ++i) if (prm.guidance[i] != 0.0) activeSpecs.push_back((int)i);
      // firing[gs]: the first substep that fires the same specs as gs (-1: none does)
      std::fill(firing.begin(), firing.end(), -1);
      for (int gs = 0; gs < o.gdSteps; ++gs) {
        const auto fires = [&](int si, int g) { return g % interval[si] == 0; };
        bool any = false;
        for (int si : activeSpecs) any = any || fires(si, gs);
        for (int g = 0; any && g <= gs && firing[gs] < 0; ++g)
          if (std::all_of(activeSpecs.begin(), activeSpecs.end(), [&](int si) { return fires(si, g) == fires(si, gs); })) firing[gs] = g;
      }

      if (activeSpecs.empty()) {
        for (int p = 0; p < P; ++p) std::fill(sgu[p].begin(), sgu[p].end(), 0.0);
      } else {
        // (the particles are independent here: a thread each, every one's arithmetic unchanged)
        forParticles(P, [&](int p) {
          auto& st = pStates[p];
          const double* x0p = x0[p].data();
          double* at = st.at.data();
          double* upd = st.upd.data();
          double* grad = st.grad.data();
          std::fill(upd, upd + n3, 0.0);
          if (!st.hasGrad0) {
            for (size_t i = 0; i < n3; ++i) at[i] = x0p[i] + 0.0;
          }
          std::fill(st.specDirtySince.begin(), st.specDirtySince.end(), -1);
          auto& coef = st.coef;
          std::fill(coef.begin(), coef.end(), 0.0);
          auto& seen = st.seen;
          std::fill(seen.begin(), seen.end(), -1);        // (the last substep that evaluated each set of specs)
          int lastChange = -1;                             // (the last substep that changed upd)
          bool anyUpdNonZero = false;

          for (int gs = 0; gs < o.gdSteps; ++gs) {
            bool any = false;
            for (int si : activeSpecs) {
              const bool fire = (interval[si] > 0 && gs % interval[si] == 0);
              coef[si] = fire ? prm.guidance[si] : 0.0;
              any = any || fire;
            }
            if (!any) continue;

            const double* useGrad = nullptr;
            if (gs == 0 && st.hasGrad0) {
              useGrad = st.grad0.data();
              for (int si : activeSpecs) {
                st.specDirtySince[si] = 0;
              }
            } else {
              std::fill(grad, grad + n3, 0.0);
              if (gs == 0) {
                detail::evalCompiledStep(at, tables, plan, fps, specs, &rbStep,
                                         /*wantEnergy=*/false, nullptr,
                                         grad, &coef, /*fullLocal=*/true, &st, st.ws,
                                         /*cacheVerlet=*/true, o.gdSteps > 5 ? VERLET_SKIN : 0.0);
                for (int si : activeSpecs) {
                  st.specDirtySince[si] = 0;
                }
              } else {
                // Fold dirty atoms that moved since each firing local spec's last evaluation into its active bitset!
                // If total dirty atoms exceeds 25% of nPad, skip CSR walk & run a clean sequential full scan instead.
                const size_t denseCut = (size_t)tables.nPad / 4;
                for (int si : activeSpecs) {
                  if (coef[si] == 0.0) continue;
                  const detail::SpecKind sk = plan.kinds[si];
                  if (detail::isLocalActiveKind(sk)) {
                    const int fromGs = st.specDirtySince[si];
                    size_t dirtyCount = 0;
                    for (int gPrev = std::max(0, fromGs); gPrev < gs; ++gPrev) dirtyCount += st.moveLog[gPrev].size();
                    if (dirtyCount > denseCut) {
                      st.specForceFull[si] = 1;
                    } else if (dirtyCount > 0) {
                      const detail::CsrIncidence* inc = detail::incidenceOf(sk, plan);
                      if (inc && !inc->start.empty()) {
                        auto& bits = st.activeBits[si];
                        for (int gPrev = std::max(0, fromGs); gPrev < gs; ++gPrev) {
                          for (int a : st.moveLog[gPrev]) {
                            if (a >= tables.nPad) continue;
                            const int b0 = inc->start[a], e0 = inc->start[a + 1];
                            for (int q = b0; q < e0; ++q) bits.set(inc->terms[q]);
                          }
                        }
                      }
                    }
                    st.specDirtySince[si] = gs;
                  }
                }
                // Check if any remaining VDW step needs Verlet skin (last VDW firing needs 0 skin!)
                const double skinNow = (gs + 5 < o.gdSteps) ? VERLET_SKIN : 0.0;
                detail::evalCompiledStep(at, tables, plan, fps, specs, &rbStep,
                                         /*wantEnergy=*/false, nullptr,
                                         grad, &coef, /*fullLocal=*/false, &st, st.ws,
                                         /*cacheVerlet=*/true, skinNow);
              }
              useGrad = grad;
            }

            // Apply upd -= useGrad, update at = x0 + upd, and record exact bitwise-moved atoms!
            auto& moved = st.moveLog[gs];
            moved.clear();
            seen[firing[gs]] = gs;
            for (int a = 0; a < nGdAtoms; ++a) {
              const int a3 = a * 3;
              const double g0 = useGrad[a3], g1 = useGrad[a3 + 1], g2 = useGrad[a3 + 2];
              if (g0 == 0.0 && g1 == 0.0 && g2 == 0.0) continue;
              const double old0 = at[a3], old1 = at[a3 + 1], old2 = at[a3 + 2];
              lastChange = gs;                     // (a pull too small to move an atom still adds up)
              upd[a3] -= g0; upd[a3 + 1] -= g1; upd[a3 + 2] -= g2;
              const double new0 = x0p[a3] + upd[a3];
              const double new1 = x0p[a3 + 1] + upd[a3 + 1];
              const double new2 = x0p[a3 + 2] + upd[a3 + 2];
              at[a3] = new0; at[a3 + 1] = new1; at[a3 + 2] = new2;
              anyUpdNonZero = true;
              if (std::memcmp(&old0, &new0, 8) != 0 ||
                  std::memcmp(&old1, &new1, 8) != 0 ||
                  std::memcmp(&old2, &new2, 8) != 0) {
                moved.push_back(a);
              }
            }
            // Every set of specs still to fire was evaluated here, since upd last changed, and pulled nothing: no later substep
            // can change upd or `at` by a bit. (A set's sum of 0 may be a balance of its specs, so a spec's turn in another set
            // does not count.)
            if (lastChange < gs) {
              bool done = true;
              for (int g = gs + 1; g < o.gdSteps && done; ++g) done = firing[g] < 0 || seen[firing[g]] > lastChange;
              if (done) break;
            }
          }

          double* x0Out = x0[p].data();
          double* sguOut = sgu[p].data();
          if (anyUpdNonZero) {
            for (size_t i = 0; i < n3; ++i) {
              x0Out[i] = x0Out[i] + upd[i];
              sguOut[i] = upd[i] * factor;
            }
          } else {
            for (size_t i = 0; i < n3; ++i) {
              x0Out[i] = x0Out[i] + 0.0;
              sguOut[i] = 0.0 * factor;
            }
          }
        });
      }
    }
    STEER_TIMES.guidance += since(phase);
    phase = std::chrono::steady_clock::now();
    bool isIdentity = true;
    if (resample) {
      idx = systematicResample(w, group, draws.uniform(uniformIndex, groups));
      for (int p = 0; p < P; ++p) if (idx[p] != p) { isIdentity = false; break; }
    } else {
      for (int p = 0; p < P; ++p) idx[p] = p;
    }
    if (trace) trace->push_back({k, resample, w, idx, energy});
    if (!isIdentity) {
      auto pick = [&](Particles& v) {
        for (int p = 0; p < P; ++p) pickScratch[p] = v[idx[p]];
        v.swap(pickScratch);
      };
      pick(x); pick(noisy); pick(x0); pick(sgu);
      for (int p = 0; p < P; ++p) nextE[p] = energy[idx[p]];
      energy.swap(nextE);
      if (withComp) pick(comp);
    }
    hasPrev = hasPrev || resample;
    ePrev.swap(energy);
    const double step = (o.stepScale * (sT - tHat)) / std::max(tHat, 1e-12);
    // Parallel (when large) or inline weighted rigid alignment across all particles
    auto alignParticle = [&](int p) {
      std::vector<double>& aligned = scratchX[p];
      rigidAlignInto(noisy[p], x0[p], mask, aligned);
      const size_t sz = aligned.size();
      double* xp = x[p].data();
      const double* ap = aligned.data();
      const double* x0p = x0[p].data();
      for (size_t i = 0; i < sz; ++i) xp[i] = ap[i] + step * (ap[i] - x0p[i]);
    };
    if (parallelCheap) forParticles(P, alignParticle);
    else for (int p = 0; p < P; ++p) alignParticle(p);
    STEER_TIMES.align += since(phase);
    if (progress) progress(k + 1, o.steps);
  }
  if (companion) *companion = comp;
  return x;
}

// ---- edm_fkc (sampler.js fkcSample) -----------------------------------------------------------------------------------
inline double karrasSigma(double t) {
  const double lo = std::pow(SIGMA_MIN, 1 / RHO), hi = std::pow(SIGMA_MAX, 1 / RHO);
  return SIGMA_DATA * std::pow(lo + t * (hi - lo), RHO);
}
inline double tFromSigma(double sigma) {
  const double s = std::max(sigma / SIGMA_DATA, SIGMA_MIN);
  const double lo = std::pow(SIGMA_MIN, 1 / RHO), hi = std::pow(SIGMA_MAX, 1 / RHO);
  return std::min(std::max((std::pow(s, 1 / RHO) - lo) / (hi - lo), 0.0), 1.0);
}
inline double betaOf(double sigma, double power) {
  const double t = tFromSigma(sigma), sAbs = karrasSigma(t);
  return ((1 + 0.1 * std::pow(SIGMA_DATA * SIGMA_MIN, 2)) * std::pow(1 - t, power)) / (1 + 0.1 * sAbs * sAbs);
}
// D(x_p, sigma) for every particle, and the gradient of sum_p U_hat(D(x_p, sigma)) w.r.t. each x_p and to sigma (one
// number a particle), U_hat the potentials at the step's `tHat` parameters, every spec weighted 1
struct DenoisedGrad { Particles den, gx; std::vector<double> gs; double u = 0; };
using DenoiseGrad = std::function<DenoisedGrad(const Particles&, double, const Particles*, double)>;
struct FkcSettings { int steps = 200, groupSize = 0; double essThreshold = 0.9, betaPower = 4.0; };
struct FkcTrace { std::vector<Particles> x; std::vector<std::vector<double>> logw; };

inline Particles fkcSample(const DenoiseGrad& denoiseWithGrad, const Tables& tables, const std::vector<double>& mask, int P,
                           const Draws& draws, const FkcSettings& o, const std::vector<Spec>& specs,
                           Particles* companion = nullptr, FkcTrace* trace = nullptr, int* nonFiniteStep = nullptr,
                           const std::function<void(int, int)>& progress = nullptr) {
  const int group = o.groupSize > 0 ? o.groupSize : P;
  if (P <= 0) throw std::invalid_argument("resampling needs at least one particle");
  const int groups = 1 + (P - 1) / group;
  const std::vector<double> sig = schedule(o.steps);
  const int nt = (int)sig.size() - 1;
  detail::CompiledPlan plan;
  plan.build(tables, specs, false);

  Particles x = draws.x0();
  for (auto& v : x) for (auto& a : v) a = fr(sig[0] * a);
  std::vector<double> logw(P, 0.0);
  Particles comp = companion ? *companion : Particles();
  const bool withComp = companion != nullptr;
  int bad = -1;
  std::vector<std::array<double, 9>> rot;
  std::vector<std::array<double, 3>> trans;
  Particles eps;
  std::vector<detail::FlatParams> fpN, fpC;
  std::vector<detail::SpatialWorkspace> pWs(P);
  Particles reheated(P), next(P), scratchX(P), scratchComp(withComp ? P : 0);
  std::vector<double> eN(P), eC(P);
  std::vector<int> idx(P);

  for (int k = 0; k < nt; ++k) {
    const double sC = sig[k], sN = sig[k + 1], sHat = k > 0 ? sig[k - 1] : sC;
    const double variance = fr(sHat * sHat - sC * sC);
    const double tC = std::max(1 - (double)k / nt, 0.0), tN = std::max(1 - (double)(k + 1) / nt, 0.0);
    const double tHat = tFromSigma(sHat);
    draws.step(k, rot, trans, eps);
    if (trace) trace->x.push_back(x);
    const double sv = std::sqrt(variance);
    forParticles(P, [&](int p) {
      centreAndRotateInto(x[p], mask, rot[p], trans[p], scratchX[p]);
      x[p].swap(scratchX[p]);
      if (withComp) {
        centreAndRotateInto(comp[p], mask, rot[p], trans[p], scratchComp[p]);
        comp[p].swap(scratchComp[p]);
      }
      reheated[p].resize(x[p].size());
      const double* xp = x[p].data();
      const double* ep = eps[p].data();
      double* rp = reheated[p].data();
      const size_t sz = x[p].size();
      for (size_t i = 0; i < sz; ++i) rp[i] = xp[i] + sv * ep[i];
    });
    DenoisedGrad dg = denoiseWithGrad(reheated, sHat, withComp ? &comp : nullptr, tHat);
    const StepParams prmN = stepParameters(tN, specs), prmC = stepParameters(tC, specs);
    detail::extractAllFlatParams(prmN, specs.size(), fpN);
    detail::extractAllFlatParams(prmC, specs.size(), fpC);
    // Evaluate BOTH tN and tC on identical dg.den[p] in one parallel dispatch (sharing the Verlet list at disp=0!)
    forParticles(P, [&](int p) {
      auto& ws = pWs[p];
      ws.invalidateVerlet();
      detail::evalCompiledStep(dg.den[p].data(), tables, plan, fpN, specs, nullptr,
                               true, &ws.tmpEn, nullptr, nullptr, true, nullptr, ws, true, 0.0);
      double sn = 0.0; for (double v : ws.tmpEn) sn = sn + v;
      eN[p] = sn;
      detail::evalCompiledStep(dg.den[p].data(), tables, plan, fpC, specs, nullptr,
                               true, &ws.tmpEc, nullptr, nullptr, true, nullptr, ws, true, 0.0);
      double sc = 0.0; for (double v : ws.tmpEc) sc = sc + v;
      eC[p] = sc;
    });
    bool finite = std::isfinite(dg.u);
    for (int p = 0; p < P; ++p) finite = finite && std::isfinite(eN[p]) && std::isfinite(eC[p]);
    const double bHat = fr(betaOf(sHat, o.betaPower)), bN = fr(betaOf(sN, o.betaPower)), bC = fr(betaOf(sC, o.betaPower));
    for (int p = 0; p < P; ++p) {
      const auto& r = reheated[p];
      double align = 0;
      next[p].resize(r.size());
      const double sHat2 = sHat * sHat;
      const double stepSHat = sHat * (sHat - sN);
      const double halfVarB = 0.5 * variance * bHat;
      const double diffS = sC * sC - sN * sN;
      const double* rp = r.data();
      const double* dp = dg.den[p].data();
      const double* gxp = dg.gx[p].data();
      double* np = next[p].data();
      const size_t sz = r.size();
      for (size_t i = 0; i < sz; ++i) {
        const double score = (dp[i] - rp[i]) / sHat2;
        align += -bHat * gxp[i] * score * diffS / 2;
        np[i] = rp[i] + stepSHat * score - halfVarB * gxp[i];
      }
      logw[p] = logw[p] - bN * eN[p] + bC * eC[p] + align + bHat * dg.gs[p] * (sC - sN);
    }
    for (double v : logw) finite = finite && std::isfinite(v);
    if (bad < 0 && !finite) bad = k;
    if (trace) trace->logw.push_back(logw);
    const std::vector<double> w = groupedSoftmax(logw, group);
    bool resample = k == nt - 1;
    for (int g = 0; g < groups; ++g) {
      const int g0 = g * group, n = std::min(group, P - g0);
      double sq = 0;
      for (int i = g0; i < g0 + n; ++i) sq += w[i] * w[i];
      if (1 / (n * sq) < o.essThreshold) resample = true;
    }
    bool isIdentity = true;
    if (resample) {
      idx = systematicResample(w, group, draws.uniform(k, groups));
      for (int p = 0; p < P; ++p) if (idx[p] != p) { isIdentity = false; break; }
    }
    if (isIdentity) {
      x.swap(next);
    } else {
      for (int p = 0; p < P; ++p) x[p] = next[idx[p]];
      if (withComp) {
        for (int p = 0; p < P; ++p) scratchComp[p] = comp[idx[p]];
        comp.swap(scratchComp);
      }
    }
    if (resample) std::fill(logw.begin(), logw.end(), 0.0);
    if (progress) progress(k + 1, nt);
  }
  if (nonFiniteStep) *nonFiniteStep = bad;
  if (companion) *companion = comp;
  return x;
}

}  // namespace be2steer

#undef BE2STEER_X86_AVX2
#undef BE2STEER_X86_AVX512F
#undef BE2STEER_NO_FMA_ATTR
#undef BE2STEER_AVX2_FN
#undef BE2STEER_AVX512F_FN
#undef BE2STEER_FP_CONTRACT_OFF_BLOCK
