// The sampler's HOST half: the random source, the time and noise schedules, and a partial run's
// start times and schedule. (The recycle depths are the featuriser's - featurise.cpp.) Pure C++ over <cmath> and jsmath, with no CUDA in it, because two things need it - the
// port's own sampler (src/sampler.cuh) and the native featuriser (featurise/featurise.cpp), which
// is compiled by g++ with the featuriser's own flags and never sees nvcc.
//
// 🔴 ONE COPY, BECAUSE A SCHEDULE IS A CONVENTION. Two implementations of `get_schedule_tsr_safe`
// is two places for a tail multiplier to drift, and this port has already paid once for a recycle
// schedule that two sides derived differently.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>
#include "../../featurise/jsmath.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace rfd4p {

// ---------------------------------------------------------------- the random source
//
// 🔴 THE WHOLE STREAM IS NOW BIT-EXACT AGAINST V8, INTEGERS AND GAUSSIANS ALIKE. `seededRng` is
// xorshift128+ on uint64, which C++ reproduces trivially; Box-Muller then puts that through
// `Math.log`, `Math.cos` and `Math.sin`, and `cpp/featurise/jsmath.h` carries V8's fdlibm for all
// three - 0 of 200,000 arguments apart. glibc is NOT a substitute: its own log and exp differ from
// V8 on 2.6% and 7.2% of the same arguments, and one ulp in one draw is nothing in a sample and
// everything in a sixty-step trajectory.
//
// A case that carries `g/noise` still REPLAYS the exporter's draws rather than redrawing them.
// That is not because the stream is doubted: a replay is what lets a trajectory be compared when
// the two sides disagree about how many draws a step takes, which is a wiring question and the one
// this gate exists to answer.
namespace detail {

// Fused V8/fdlibm sin+cos sharing one range reduction (remPio2) for bit-exact 0-ULP parity
// with separate lf::jsmath::sin(x) and lf::jsmath::cos(x) calls.
inline void jsSinCos(double x, double& sOut, double& cOut) {
  const int32_t ix = lf::jsmath::hi(x) & 0x7FFFFFFF;
  if (ix <= 0x3FE921FB) {
    sOut = lf::jsmath::kernelSin(x, 0.0, 0);
    cOut = lf::jsmath::kernelCos(x, 0.0);
    return;
  }
  if (ix >= 0x7FF00000) {
    const double nanv = x - x;
    sOut = nanv;
    cOut = nanv;
    return;
  }
  double y[2];
  const int n = lf::jsmath::remPio2(x, y);
  const double ks = lf::jsmath::kernelSin(y[0], y[1], 1);
  const double kc = lf::jsmath::kernelCos(y[0], y[1]);
  switch (n & 3) {
    case 0:
      sOut = ks;
      cOut = kc;
      break;
    case 1:
      sOut = kc;
      cOut = -ks;
      break;
    case 2:
      sOut = -ks;
      cOut = -kc;
      break;
    default:
      sOut = -kc;
      cOut = ks;
      break;
  }
}

}  // namespace detail

struct Rng {
  uint64_t s0, s1;
  explicit Rng(uint64_t seed = 0) {
    s0 = seed * 0x9e3779b97f4a7c15ull + 1ull;
    s1 = s0 ^ 0xbf58476d1ce4e5b9ull;
  }
  double next() {
    uint64_t a = s0;
    const uint64_t b = s1;
    s0 = b;
    a ^= a << 23;
    s1 = a ^ b ^ (a >> 17) ^ (b >> 26);
    // JS takes the low 53 bits of (s1 + b) and divides by 2^53.
    return (double)((s1 + b) & ((1ull << 53) - 1)) * (1.0 / 9007199254740992.0);
  }
  /**
   * `randperm(k)`: Fisher-Yates over the SAMPLER's stream, as `flow.js` has it.
   *
   * 🔴 IT CONSUMES k-1 RAW UNIFORMS, NOT NORMALS. Every other draw here goes through
   * Box-Muller, which takes two uniforms per PAIR of outputs; this one takes `next()` directly,
   * once per swap. Modelling it as `randn` advances the stream by a different amount and moves
   * every later draw of the run - measured, 49 of 75 permutation entries wrong.
   *
   * 🔴 AND AT k <= 1 IT DRAWS NOTHING, which is why a single coordinate group is the identity
   * and costs no stream - the reason every shipped example works without this existing at all.
   */
  std::vector<int> randperm(int k) {
    if (k <= 0) return {};
    std::vector<int> p((size_t)k);
    int* pp = p.data();
    for (int i = 0; i < k; ++i) pp[i] = i;
    if (k <= 1) return p;
    uint64_t a0 = s0, a1 = s1;
    for (int i = k - 1; i > 0; --i) {
      uint64_t a = a0;
      const uint64_t b = a1;
      a0 = b;
      a ^= a << 23;
      a1 = a ^ b ^ (a >> 17) ^ (b >> 26);
      const double u = (double)((a1 + b) & ((1ull << 53) - 1)) * (1.0 / 9007199254740992.0);
      const int j = (int)(u * (i + 1));
      std::swap(pp[i], pp[j]);
    }
    s0 = a0;
    s1 = a1;
    return p;
  }
  void randn(float* out, size_t count) {
    if (count == 0) return;
    uint64_t a0 = s0, a1 = s1;
    auto nextLocal = [&]() -> double {
      uint64_t a = a0;
      const uint64_t b = a1;
      a0 = b;
      a ^= a << 23;
      a1 = a ^ b ^ (a >> 17) ^ (b >> 26);
      return (double)((a1 + b) & ((1ull << 53) - 1)) * (1.0 / 9007199254740992.0);
    };
    const size_t pairs = count & ~(size_t)1;
    for (size_t i = 0; i < pairs; i += 2) {
      const double u = std::max(nextLocal(), 1e-300);
      const double w = nextLocal();
      const double r = std::sqrt(-2.0 * lf::jsmath::log(u));
      double sv = 0.0, cv = 0.0;
      detail::jsSinCos(2.0 * M_PI * w, sv, cv);
      out[i] = (float)(r * cv);
      out[i + 1] = (float)(r * sv);
    }
    if (pairs < count) {
      const double u = std::max(nextLocal(), 1e-300);
      const double w = nextLocal();
      const double r = std::sqrt(-2.0 * lf::jsmath::log(u));
      out[pairs] = (float)(r * lf::jsmath::cos(2.0 * M_PI * w));
    }
    s0 = a0;
    s1 = a1;
  }
};

// `DEFAULT_SAMPLING.centering.scale`, and it is a DOUBLE: the per-molecule offset is this times a
// float draw, rounded once at the store. Written `0.2f` it rounds twice and lands one ulp out.
inline constexpr double CENTERING_SCALE = 0.2;

// ---------------------------------------------------------------- the time schedule
inline constexpr int MAX_SCHEDULE_STEPS = 10000000;

inline std::vector<double> linspace(double a, double b, int k) {
  if (k < 0) {
    fprintf(stderr, "linspace count must be >= 0, got %d\n", k);
    exit(1);
  }
  std::vector<double> out((size_t)k);
  if (k == 0) return out;
  if (k == 1) {
    out[0] = a;
    return out;
  }
  const double span = b - a;
  const double denom = (double)(k - 1);
  double* dst = out.data();
  for (int i = 0; i < k; ++i) dst[i] = a + (span * (double)i) / denom;
  return out;
}

namespace detail {

inline std::vector<double> buildLogSchedule(int nsteps, double p, double eps, bool subtractEps) {
  const double a = -p;
  const double span = eps - a;
  const double denom = (double)nsteps;
  std::vector<double> t((size_t)nsteps + 1);
  double* dst = t.data();
  double mn = 0.0, rawMx = 0.0;
  bool allFinite = true;
  for (int i = 0; i <= nsteps; ++i) {
    const double e = a + (span * (double)(nsteps - i)) / denom;
    const double v = 1.0 - std::pow(10.0, e);
    dst[i] = v;
    if (i == 0) {
      mn = v;
      rawMx = v;
    } else {
      mn = std::min(mn, v);
      rawMx = std::max(rawMx, v);
    }
    if (!std::isfinite(v)) allFinite = false;
  }
  const double offset = subtractEps ? (mn - eps) : mn;
  if (allFinite && std::isfinite(offset)) {
    const double mx = rawMx - offset;
    if (!(mx > 0.0) || !std::isfinite(mx)) {
      fprintf(stderr, "log schedule degenerate with p=%g\n", p);
      exit(1);
    }
    for (int i = 0; i <= nsteps; ++i) dst[i] = (dst[i] - offset) / mx;
  } else {
    for (int i = 0; i <= nsteps; ++i) dst[i] -= offset;
    double mx = dst[0];
    for (int i = 0; i <= nsteps; ++i) mx = std::max(mx, dst[i]);
    if (!(mx > 0.0) || !std::isfinite(mx)) {
      fprintf(stderr, "log schedule degenerate with p=%g\n", p);
      exit(1);
    }
    for (int i = 0; i <= nsteps; ++i) dst[i] /= mx;
  }
  return t;
}

}  // namespace detail

// `get_schedule_tsr_safe` without the tail multiplier: nsteps + 1 points.
inline std::vector<double> baseSchedule(const std::string& mode, int nsteps, double p,
                                        double eps = 1e-3) {
  if (nsteps < 1 || nsteps > MAX_SCHEDULE_STEPS) {
    fprintf(stderr, "schedule nsteps must be in [1, %d], got %d\n", MAX_SCHEDULE_STEPS, nsteps);
    exit(1);
  }
  if (mode == "uniform") return linspace(eps, 1.0, nsteps + 1);
  if (mode == "power") {
    if (!std::isfinite(p) || !(p > 0.0)) {
      fprintf(stderr, "schedule power p must be finite and > 0 for mode power, got %g\n", p);
      exit(1);
    }
    const double a = std::pow(eps, 1.0 / p);
    const double span = 1.0 - a;
    const double denom = (double)nsteps;
    std::vector<double> t((size_t)nsteps + 1);
    double* dst = t.data();
    for (int i = 0; i <= nsteps; ++i) {
      dst[i] = std::pow(a + (span * (double)i) / denom, p);
    }
    return t;
  }
  if (mode == "log") {
    if (!std::isfinite(p) || !(p > 0.0)) {
      fprintf(stderr, "schedule power p must be finite and > 0 for mode log, got %g\n", p);
      exit(1);
    }
    return detail::buildLogSchedule(nsteps, p, eps, true);
  }
  fprintf(stderr, "schedule mode %s not supported\n", mode.c_str());
  exit(1);
}

// A modality's sampler, as upstream's config writes it (`model.bb_ca` / `model.local_latents`):
// `schedule`, `gt` and `simulation_step_params`. The defaults are the released ones
// (`configs/generation/inference_base.yaml`); a job may change any of them (featurise.cpp).
struct SchedCfg {
  std::string mode = "log";
  double p = 2.0;
  int tailSteps = 10, tailMult = 2;
};
struct GtCfg {
  std::string mode = "1/t";
  double p = 1.0;
  bool clamp = false;
  double clampVal = 0.0;
};
struct StepCfg {
  std::string mode = "vf_tsr";   // vf (the flow's ODE), sc (the SDE), vf_tsr (the released one)
  double scScaleNoise = 1.0, tLimOde = 0.95, tLimOdeBelow = 0.02, tsrK = 16.0, tsrSigma = 3.0;
  bool center = false;           // `center_every_step`
};
struct ModalityCfg {
  SchedCfg schedule;
  GtCfg gt;
  StepCfg step;
};
// [0] bb_ca, [1] local_latents.
struct SamplerCfg {
  ModalityCfg m[2];
};
inline SamplerCfg defaultSampler() {
  SamplerCfg c;
  c.m[0].schedule = {"log", 2.0, 10, 2};
  c.m[0].gt = {"1/t", 1.0, false, 0.0};
  c.m[0].step.tsrK = 16.0;
  c.m[0].step.tsrSigma = 3.0;
  c.m[1].schedule = {"power", 2.0, 10, 2};
  c.m[1].gt = {"tan", 1.0, false, 0.0};
  c.m[1].step.tsrK = 4.0;
  c.m[1].step.tsrSigma = 12.0;
  return c;
}
inline const char* modalityName(int which) { return which == 0 ? "bb_ca" : "local_latents"; }

inline bool fitsFloat32(double x) {
  return std::isfinite(x) && std::fabs(x) <= (double)std::numeric_limits<float>::max();
}

inline void validateTsrParams(const StepCfg& step) {
  if (!fitsFloat32(step.tsrK) || !(step.tsrK > 0.0)) {
    fprintf(stderr, "tsr_k must be finite and > 0, got %g\n", step.tsrK);
    exit(1);
  }
  if (!std::isfinite(step.tsrSigma) || !(step.tsrSigma >= 0.0) ||
      !std::isfinite(step.tsrSigma * step.tsrSigma)) {
    fprintf(stderr, "tsr_sigma must be finite and >= 0 with finite square, got %g\n", step.tsrSigma);
    exit(1);
  }
}

inline void validateGtClamp(const GtCfg& gtc) {
  if (gtc.clamp && (!std::isfinite(gtc.clampVal) || !(gtc.clampVal >= 0.0))) {
    fprintf(stderr, "gt.clamp_val must be finite and >= 0, got %g\n", gtc.clampVal);
    exit(1);
  }
}

/** Upstream's own checks on a sampler config, refused in its words (flow.js `resolveSampling`). */
inline void validateSampler(const SamplerCfg& c) {
  for (const ModalityCfg& m : c.m) {
    if (m.step.mode != "vf" && m.step.mode != "sc" && m.step.mode != "vf_tsr") {
      fprintf(stderr, "Invalid sampling mode %s, should be `vf`, `sc`, or `vf_tsr`\n", m.step.mode.c_str());
      exit(1);
    }
    if (!std::isfinite(m.step.scScaleNoise) || !(m.step.scScaleNoise >= 0)) {
      fprintf(stderr, "Scale noise for sampling should be >= 0, got %g\n", m.step.scScaleNoise);
      exit(1);
    }
    validateTsrParams(m.step);
    if (m.schedule.mode != "uniform" && m.schedule.mode != "power" && m.schedule.mode != "log") {
      fprintf(stderr, "Schedule mode not recognized %s\n", m.schedule.mode.c_str());
      exit(1);
    }
    if (m.schedule.tailSteps < 0) {
      fprintf(stderr, "tail_steps must be >= 0\n");
      exit(1);
    }
    if (!std::isfinite(m.schedule.p) || !std::isfinite(m.gt.p)) {
      fprintf(stderr, "Schedule/gt power p must be finite\n");
      exit(1);
    }
    if ((m.schedule.mode == "power" || m.schedule.mode == "log") && !(m.schedule.p > 0.0)) {
      fprintf(stderr, "Schedule power p must be > 0 for mode %s, got %g\n", m.schedule.mode.c_str(), m.schedule.p);
      exit(1);
    }
    if (m.schedule.tailSteps && m.schedule.tailMult < 2) {
      fprintf(stderr, "tail_step_multiplier must be an integer >= 2\n");
      exit(1);
    }
    if (m.gt.mode != "1/t" && m.gt.mode != "1-t/t" && m.gt.mode != "tan" && m.gt.mode != "ode") {
      fprintf(stderr, "gt not implemented %s\n", m.gt.mode.c_str());
      exit(1);
    }
    validateGtClamp(m.gt);
  }
}

inline double tsrRatio(double t, double k, double sigma) {
  if (t >= 1) return sigma == 0 ? 1.0 : k;      // the limit; inf / inf below
  const double snr = (t * t) / ((1 - t) * (1 - t));
  return (snr * sigma * sigma + 1) / ((snr * sigma * sigma) / k + 1);
}

namespace detail {

inline double validatedTsrR2(size_t i, double t, double k, double sigma, double sigma2) {
  double r = 0.0;
  if (t < 1.0) {
    const double oneMinusT = 1.0 - t;
    const double snr = (t * t) / (oneMinusT * oneMinusT);
    const double s2 = snr * sigma2;
    const double denom = s2 / k + 1.0;
    if (!std::isfinite(snr) || !std::isfinite(s2) || !std::isfinite(denom) || !(denom > 0.0)) {
      fprintf(stderr, "vf_tsr schedule overflows at step %zu (t=%g, tsr_k=%g, tsr_sigma=%g)\n",
              i, t, k, sigma);
      exit(1);
    }
    const double s2Exact = snr * sigma * sigma;
    r = (s2Exact + 1) / (s2Exact / k + 1);
  } else if (t >= 1.0) {
    r = sigma == 0 ? 1.0 : k;
  } else {
    r = tsrRatio(t, k, sigma);
  }
  const double r2 = r * r;
  if (!fitsFloat32(r) || !(r > 0.0) || !std::isfinite(r2) || !(r2 > 0.0)) {
    fprintf(stderr, "vf_tsr ratio out of range at step %zu (t=%g, tsr_k=%g, tsr_sigma=%g, r=%g)\n",
            i, t, k, sigma, r);
    exit(1);
  }
  return r2;
}

}  // namespace detail

inline void validateTsrScheduleFrom(const std::vector<double>& ts, const StepCfg& step, size_t startIdx) {
  if (step.mode != "vf_tsr") return;
  const double k = step.tsrK, sigma = step.tsrSigma, sigma2 = sigma * sigma;
  const size_t n = ts.size() > 0 ? ts.size() - 1 : 0;
  const double* tp = ts.data();
  for (size_t i = startIdx; i < n; ++i) {
    (void)detail::validatedTsrR2(i, tp[i], k, sigma, sigma2);
  }
}

inline void validateTsrSchedule(const std::vector<double>& ts, const StepCfg& step) {
  validateTsrParams(step);
  validateTsrScheduleFrom(ts, step, 0);
}

/** Whether a step of this modality draws noise - upstream's branches, per mode. */
inline bool isStochastic(double t, const StepCfg& step) {
  if (step.mode == "vf") return false;
  if (step.mode == "sc") return !(t > step.tLimOde);
  return t != 0.0 && !(t > step.tLimOde || t < step.tLimOdeBelow);
}

// `get_schedule` (no tail): the `vf` and `sc` modes' schedule, which starts AT 0.
inline std::vector<double> baseScheduleFull(const std::string& mode, int nsteps, double p) {
  if (nsteps < 1 || nsteps > MAX_SCHEDULE_STEPS) {
    fprintf(stderr, "schedule nsteps must be in [1, %d], got %d\n", MAX_SCHEDULE_STEPS, nsteps);
    exit(1);
  }
  if (mode == "uniform") return linspace(0.0, 1.0, nsteps + 1);
  if (mode == "power") {
    if (!std::isfinite(p) || !(p > 0.0)) {
      fprintf(stderr, "schedule power p must be finite and > 0 for mode power, got %g\n", p);
      exit(1);
    }
    const double denom = (double)nsteps;
    std::vector<double> t((size_t)nsteps + 1);
    double* dst = t.data();
    for (int i = 0; i <= nsteps; ++i) {
      dst[i] = std::pow((double)i / denom, p);
    }
    return t;
  }
  if (mode == "log") {
    if (!std::isfinite(p) || !(p > 0.0)) {
      fprintf(stderr, "schedule power p must be finite and > 0 for mode log, got %g\n", p);
      exit(1);
    }
    return detail::buildLogSchedule(nsteps, p, 0.0, false);
  }
  fprintf(stderr, "Schedule mode not recognized %s\n", mode.c_str());
  exit(1);
}

namespace detail {

// O(1) point evaluator for monotonic withTail / baseSchedule / baseScheduleFull grids.
// Never exits: returns false on any invalid, out-of-range, or degenerate config so callers fall
// back to the verbatim refusal/full-grid path with 100% identical error messages and precedence.
struct ScheduleGrid {
  enum Mode { kUniform, kPower, kLog };
  Mode mode = kUniform;
  int64_t nsteps = 0;
  int64_t fine = 0;
  int64_t headCount = 0;
  int64_t tailStart = 0;
  int64_t m = 1;
  double p = 1.0;
  double a = 0.0;
  double span = 0.0;
  double denom = 1.0;
  double offset = 0.0;
  double mx = 1.0;

  inline int64_t fineIndex(int64_t k) const {
    return k < headCount ? k * m : tailStart + (k - headCount);
  }

  inline double evalFine(int64_t idx) const {
    if (mode == kUniform) {
      return a + (span * (double)idx) / denom;
    }
    if (mode == kPower) {
      return std::pow(a + (span * (double)idx) / denom, p);
    }
    const double e = a + (span * (double)(fine - idx)) / denom;
    return ((1.0 - std::pow(10.0, e)) - offset) / mx;
  }

  inline double eval(int64_t k) const { return evalFine(fineIndex(k)); }
};

inline bool tryInitScheduleGrid(bool tsrSafe, const SchedCfg& c, int nsteps, ScheduleGrid& g) {
  const int64_t m = c.tailMult;
  int64_t fine = nsteps;
  int64_t headCount = 0;
  int64_t tailStart = 0;
  int64_t stepM = 1;
  if (c.tailSteps > 0 && m >= 2) {
    const int64_t ts = (int64_t)nsteps >= (int64_t)c.tailSteps * m
                           ? (int64_t)c.tailSteps
                           : (int64_t)nsteps / (2 * m);
    if (ts > 0) {
      const int64_t baseSteps = (int64_t)nsteps - (m - 1) * ts;
      fine = baseSteps * m;
      tailStart = (baseSteps - ts) * m;
      if (baseSteps <= 0 || fine <= 0 || fine > MAX_SCHEDULE_STEPS || tailStart < 0 || tailStart > fine) {
        return false;
      }
      headCount = baseSteps - ts;
      stepM = m;
    } else {
      if (nsteps < 1 || nsteps > MAX_SCHEDULE_STEPS) return false;
    }
  } else {
    if (nsteps < 1 || nsteps > MAX_SCHEDULE_STEPS) return false;
  }
  g.nsteps = nsteps;
  g.fine = fine;
  g.headCount = headCount;
  g.tailStart = tailStart;
  g.m = stepM;
  g.denom = (double)fine;
  if (c.mode == "uniform") {
    g.mode = ScheduleGrid::kUniform;
    g.a = tsrSafe ? 1e-3 : 0.0;
    g.span = 1.0 - g.a;
    return true;
  }
  if (c.mode == "power") {
    if (!std::isfinite(c.p) || !(c.p > 0.0)) return false;
    g.mode = ScheduleGrid::kPower;
    g.p = c.p;
    g.a = tsrSafe ? std::pow(1e-3, 1.0 / c.p) : 0.0;
    g.span = 1.0 - g.a;
    return std::isfinite(g.a) && std::isfinite(g.span);
  }
  if (c.mode == "log") {
    if (!std::isfinite(c.p) || !(c.p > 0.0)) return false;
    const double eps = tsrSafe ? 1e-3 : 0.0;
    g.mode = ScheduleGrid::kLog;
    g.p = c.p;
    g.a = -c.p;
    g.span = eps - g.a;
    if (!std::isfinite(g.span) || !std::isfinite(g.span * g.denom) || (!tsrSafe && c.p < 1e-6)) {
      return false;
    }
    const double e0 = g.a + (g.span * g.denom) / g.denom;
    const double eLast = g.a + (g.span * 0.0) / g.denom;
    const double t0 = 1.0 - std::pow(10.0, e0);
    const double tLast = 1.0 - std::pow(10.0, eLast);
    const double off = tsrSafe ? (t0 - eps) : t0;
    const double mx = tLast - off;
    if (!std::isfinite(t0) || !std::isfinite(tLast) || !std::isfinite(off) || !std::isfinite(mx) || !(mx > 0.0)) {
      return false;
    }
    g.offset = off;
    g.mx = mx;
    return true;
  }
  return false;
}

inline std::vector<double> evalScheduleRange(const ScheduleGrid& g, int64_t kStart, int64_t kEnd) {
  std::vector<double> out((size_t)(kEnd - kStart + 1));
  double* dst = out.data();
  const int64_t headEnd = std::min(kEnd + 1, g.headCount);
  const int64_t tailBegin = std::max(kStart, g.headCount);
  if (g.mode == ScheduleGrid::kUniform) {
    for (int64_t k = kStart; k < headEnd; ++k) {
      dst[(size_t)(k - kStart)] = g.a + (g.span * (double)(k * g.m)) / g.denom;
    }
    for (int64_t k = tailBegin, idx = g.tailStart + (tailBegin - g.headCount); k <= kEnd; ++k, ++idx) {
      dst[(size_t)(k - kStart)] = g.a + (g.span * (double)idx) / g.denom;
    }
  } else if (g.mode == ScheduleGrid::kPower) {
    for (int64_t k = kStart; k < headEnd; ++k) {
      dst[(size_t)(k - kStart)] = std::pow(g.a + (g.span * (double)(k * g.m)) / g.denom, g.p);
    }
    for (int64_t k = tailBegin, idx = g.tailStart + (tailBegin - g.headCount); k <= kEnd; ++k, ++idx) {
      dst[(size_t)(k - kStart)] = std::pow(g.a + (g.span * (double)idx) / g.denom, g.p);
    }
  } else {
    for (int64_t k = kStart; k < headEnd; ++k) {
      const double e = g.a + (g.span * (double)(g.fine - k * g.m)) / g.denom;
      dst[(size_t)(k - kStart)] = ((1.0 - std::pow(10.0, e)) - g.offset) / g.mx;
    }
    for (int64_t k = tailBegin, idx = g.tailStart + (tailBegin - g.headCount); k <= kEnd; ++k, ++idx) {
      const double e = g.a + (g.span * (double)(g.fine - idx)) / g.denom;
      dst[(size_t)(k - kStart)] = ((1.0 - std::pow(10.0, e)) - g.offset) / g.mx;
    }
  }
  return out;
}

// Returns true iff noiseSchedule(ts, c.gt, c.step) is mathematically guaranteed to succeed without
// exiting on the monotonic grid g, using only O(1) endpoint checks.
inline bool canSkipNoiseValidation(const ScheduleGrid& g, const ModalityCfg& c) {
  if (!fitsFloat32(c.step.tsrK) || !(c.step.tsrK > 0.0)) return false;
  if (!std::isfinite(c.step.tsrSigma) || !(c.step.tsrSigma >= 0.0) ||
      !std::isfinite(c.step.tsrSigma * c.step.tsrSigma)) {
    return false;
  }
  if (c.gt.clamp && (!std::isfinite(c.gt.clampVal) || !(c.gt.clampVal >= 0.0))) return false;
  const bool isOde = (c.gt.mode == "ode");
  if (!isOde && c.gt.mode != "1/t" && c.gt.mode != "1-t/t" && c.gt.mode != "tan") return false;
  if (!isOde && !std::isfinite(c.gt.p)) return false;
  if (c.step.mode != "vf_tsr") return true;
  if (!isOde && c.gt.p != 1.0) return false;
  const double tFirst = g.eval(0);
  const double tLastStep = g.eval(g.nsteps - 1);
  if (!std::isfinite(tFirst) || !std::isfinite(tLastStep) ||
      tFirst < 0.0 || tFirst > tLastStep || !(tLastStep < 1.0)) {
    return false;
  }
  const double k = c.step.tsrK, sigma = c.step.tsrSigma, sigma2 = sigma * sigma;
  const double oneMinusT = 1.0 - tLastStep;
  const double snrMax = (tLastStep * tLastStep) / (oneMinusT * oneMinusT);
  const double s2Max = snrMax * sigma2;
  const double denomMax = s2Max / k + 1.0;
  if (!std::isfinite(snrMax) || !std::isfinite(s2Max) || !std::isfinite(denomMax) ||
      !(denomMax > 0.0) || s2Max > 1.0e307 || denomMax > 1.0e307) {
    return false;
  }
  const double r0 = tsrRatio(tFirst, k, sigma);
  const double r1 = tsrRatio(tLastStep, k, sigma);
  if (!fitsFloat32(r0) || !(r0 > 0.0) || !std::isfinite(r0 * r0) || !(r0 * r0 > 0.0)) return false;
  if (!fitsFloat32(r1) || !(r1 > 0.0) || !std::isfinite(r1 * r1) || !(r1 * r1 > 0.0)) return false;
  if (std::max(r0, r1) > 3.0e38) return false;
  if (std::min(r0, r1) < (isOde ? 1e-150 : 1e-15)) return false;
  return true;
}

inline int findFirstAtOrAbove(const ScheduleGrid& g, double thresh) {
  int lo = 0, hi = (int)g.nsteps + 1;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if ((float)g.eval(mid) >= thresh) hi = mid;
    else lo = mid + 1;
  }
  return lo <= (int)g.nsteps ? lo : (int)g.nsteps;
}

}  // namespace detail

// `_schedule_with_tail_multiplier` over either base schedule.
inline std::vector<double> withTail(bool tsrSafe, const SchedCfg& c, int nsteps) {
  detail::ScheduleGrid g;
  if (detail::tryInitScheduleGrid(tsrSafe, c, nsteps, g)) {
    return detail::evalScheduleRange(g, 0, g.nsteps);
  }
  auto base = [&](int k) { return tsrSafe ? baseSchedule(c.mode, k, c.p) : baseScheduleFull(c.mode, k, c.p); };
  const int64_t m = c.tailMult;
  if (c.tailSteps <= 0 || m < 2) return base(nsteps);
  const int64_t ts = (int64_t)nsteps >= (int64_t)c.tailSteps * m
                         ? (int64_t)c.tailSteps
                         : (int64_t)nsteps / (2 * m);
  if (ts <= 0) return base(nsteps);
  const int64_t baseSteps = (int64_t)nsteps - (m - 1) * ts;
  const int64_t fine = baseSteps * m;
  const int64_t tailStart = (baseSteps - ts) * m;
  if (baseSteps <= 0 || fine <= 0 || fine > 10000000 || tailStart < 0 || tailStart > fine) {
    fprintf(stderr, "schedule tail_steps/tail_step_multiplier out of range\n");
    exit(1);
  }
  const std::vector<double> full = base((int)fine);
  std::vector<double> out;
  out.reserve((size_t)nsteps + 1);
  for (int64_t i = 0; i < tailStart; i += m) out.push_back(full[(size_t)i]);
  for (int64_t i = tailStart; i <= fine; ++i) out.push_back(full[(size_t)i]);
  return out;
}

// `get_schedule_tsr_safe` with `_schedule_with_tail_multiplier`.
inline std::vector<double> scheduleTsrSafe(const std::string& mode, double p, int tailSteps,
                                           int tailMultiplier, int nsteps) {
  return withTail(true, SchedCfg{mode, p, tailSteps, tailMultiplier}, nsteps);
}

// `get_gt` (eps 1e-2) with `transform_gt`'s power and the clamp, divided by the tsr ratio squared
// for `vf_tsr` (flow.js `noiseSchedule`).
inline std::vector<double> noiseSchedule(const std::vector<double>& ts, const GtCfg& gtc,
                                         const StepCfg& step) {
  if (ts.size() < 2) {
    fprintf(stderr, "noiseSchedule requires at least 2 time points, got %zu\n", ts.size());
    exit(1);
  }
  enum GtMode { kOde, kInvT, kOneMinusTInvT, kTan, kUnknown };
  GtMode gtMode = kUnknown;
  if (gtc.mode == "ode") gtMode = kOde;
  else if (gtc.mode == "1/t") gtMode = kInvT;
  else if (gtc.mode == "1-t/t") gtMode = kOneMinusTInvT;
  else if (gtc.mode == "tan") gtMode = kTan;

  const size_t n = ts.size() - 1;
  const bool clampInvalid = gtc.clamp && (!std::isfinite(gtc.clampVal) || !(gtc.clampVal >= 0.0));
  if (gtMode == kOde || gtMode == kUnknown || clampInvalid) {
    validateTsrSchedule(ts, step);
    validateGtClamp(gtc);
    if (gtMode == kOde) return std::vector<double>(n, 0.0);
    fprintf(stderr, "gt not implemented %s\n", gtc.mode.c_str());
    exit(1);
  }

  validateTsrParams(step);
  if (!std::isfinite(gtc.p)) {
    fprintf(stderr, "noiseSchedule gt power p must be finite, got %g\n", gtc.p);
    exit(1);
  }
  const bool isTsr = (step.mode == "vf_tsr");
  const double* tp = ts.data();
  if (!isTsr) {
    for (size_t i = 0; i < n; ++i) {
      if (!std::isfinite(tp[i])) {
        fprintf(stderr, "noiseSchedule time point must be finite at step %zu (t=%g)\n", i, tp[i]);
        exit(1);
      }
    }
  }
  std::vector<double> g(n);
  double* gp = g.data();

  auto evalRawGt = [&](double tsVal) -> double {
    const double t = std::min(std::max(tsVal, 0.0), 1.0 - 1e-5);
    if (gtMode == kInvT) return 1.0 / (t + 1e-2);
    if (gtMode == kOneMinusTInvT) return (1 - t) / (t + 1e-2);
    double sv = 0.0, cv = 0.0;
    detail::jsSinCos(((1 - t) * M_PI) / 2, sv, cv);
    return ((M_PI / 2) * sv) / (cv + 1e-2);
  };

  if (gtc.p == 1.0) {
    const bool doClamp = gtc.clamp;
    const double clampVal = gtc.clampVal;
    const double k = step.tsrK, sigma = step.tsrSigma, sigma2 = sigma * sigma;
    auto runLoop = [&](auto&& rawFn) {
      if (!isTsr) {
        for (size_t i = 0; i < n; ++i) {
          double v = std::max(rawFn(tp[i]), 0.0);
          if (doClamp) v = std::min(v, clampVal);
          gp[i] = v;
        }
      } else {
        for (size_t i = 0; i < n; ++i) {
          const double rawT = tp[i];
          const double r2 = detail::validatedTsrR2(i, rawT, k, sigma, sigma2);
          double v = std::max(rawFn(rawT), 0.0);
          if (doClamp) v = std::min(v, clampVal);
          v = v / r2;
          if (!fitsFloat32(v)) {
            validateTsrScheduleFrom(ts, step, i + 1);
            fprintf(stderr,
                    "vf_tsr noise schedule gt overflows float32 at step %zu (t=%g, tsr_k=%g, tsr_sigma=%g, gt=%g)\n",
                    i, rawT, k, sigma, v);
            exit(1);
          }
          gp[i] = v;
        }
      }
    };
    if (gtMode == kInvT) {
      runLoop([](double tsVal) {
        const double t = std::min(std::max(tsVal, 0.0), 1.0 - 1e-5);
        return 1.0 / (t + 1e-2);
      });
    } else if (gtMode == kOneMinusTInvT) {
      runLoop([](double tsVal) {
        const double t = std::min(std::max(tsVal, 0.0), 1.0 - 1e-5);
        return (1 - t) / (t + 1e-2);
      });
    } else {
      runLoop([](double tsVal) {
        const double t = std::min(std::max(tsVal, 0.0), 1.0 - 1e-5);
        double sv = 0.0, cv = 0.0;
        detail::jsSinCos(((1 - t) * M_PI) / 2, sv, cv);
        return ((M_PI / 2) * sv) / (cv + 1e-2);
      });
    }
    return g;
  }

  // General gtc.p != 1.0 path: store log(g[i]) in-place inside g to eliminate the logs vector,
  // and cache validated r^2 when vf_tsr is active so tsrRatio is computed only once per step.
  std::vector<double> r2Buf;
  double* r2p = nullptr;
  if (isTsr) {
    r2Buf.resize(n);
    r2p = r2Buf.data();
    const double k = step.tsrK, sigma = step.tsrSigma, sigma2 = sigma * sigma;
    for (size_t i = 0; i < n; ++i) {
      r2p[i] = detail::validatedTsrR2(i, tp[i], k, sigma, sigma2);
    }
  }
  double mean = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double lg = lf::jsmath::log(evalRawGt(tp[i]));
    gp[i] = lg;
    mean += lg;
  }
  mean /= (double)n;
  const bool doClamp = gtc.clamp;
  const double clampVal = gtc.clampVal;
  const double gpPow = gtc.p;
  for (size_t i = 0; i < n; ++i) {
    const double sig = 1.0 / (1.0 + lf::jsmath::exp(-(gp[i] - mean)));
    const double q = std::min(std::max(std::pow(sig, gpPow), 1e-6), 1 - 1e-6);
    double v = std::max(lf::jsmath::exp(lf::jsmath::log(q / (1 - q)) + mean), 0.0);
    if (doClamp) v = std::min(v, clampVal);
    if (isTsr) {
      v = v / r2p[i];
      if (!fitsFloat32(v)) {
        fprintf(stderr, "vf_tsr noise schedule gt overflows float32 at step %zu (t=%g, tsr_k=%g, tsr_sigma=%g, gt=%g)\n",
                i, tp[i], step.tsrK, step.tsrSigma, v);
        exit(1);
      }
    }
    gp[i] = v;
  }
  return g;
}

// One modality's schedule.
struct Schedule {
  std::vector<double> ts, gt;
  StepCfg step;
};

/** `sample_schedule` for one modality: the tsr-safe schedule for `vf_tsr`, the plain one else. */
inline Schedule buildSchedule(const ModalityCfg& c, int nsteps) {
  Schedule s;
  s.step = c.step;
  s.ts = withTail(c.step.mode == "vf_tsr", c.schedule, nsteps);
  s.gt = noiseSchedule(s.ts, c.gt, s.step);
  return s;
}
inline Schedule bbCaSchedule(int nsteps) { return buildSchedule(defaultSampler().m[0], nsteps); }
inline Schedule latentSchedule(int nsteps) { return buildSchedule(defaultSampler().m[1], nsteps); }

// ---------------------------------------------------------------- partial runs
//
// Partial diffusion and inverse folding start the flow part-way along it (partial.cuh says what
// each is). Ported from `shared/rfd4p/partial.js`, upstream's `search/vanilla.py`.

// Python's round-half-to-even, which decides the step count on an exact half (0.5 of 5 steps).
inline int pyRound(double x) {
  const double fl = std::floor(x);
  const double diff = x - fl;
  if (std::fabs(diff - 0.5) < 1e-12) return (int)(std::fmod(fl, 2.0) == 0 ? fl : fl + 1);
  return (int)std::floor(x + 0.5);
}

inline int partialStepCount(double frac, int nsteps) { return pyRound(frac * nsteps); }

struct PartialT {
  bool set = false;
  double bbCa = 0.0, localLatents = 0.0;
};

// What a job asks for, unresolved: the five fields `resolve_partial_t` reads. A field the job
// does not name stays NaN (or false), which is "absent" - never zero, since 0 is a real start time.
struct PartialRequest {
  bool inverseFolding = false;
  std::string inverseFoldingMethod = "resampled_forward_marginal";
  double fraction = NAN, tBackbone = NAN, tLatent = NAN;
  bool couple = false;
};

/**
 * `resolve_partial_t`, every form: inverse folding (both times 0), a fraction of the trajectory,
 * both start times given, or one given and the other COUPLED through the default schedules - and
 * the same mutual exclusions upstream raises on, refused with its words.
 *
 * 🔴 THIS TOOK TWO OF THE FIVE UNTIL NOW, and the native featuriser took none: a job naming a
 * partial run was featurised as an ordinary one and generated from noise with exit status 0.
 */
inline PartialT resolvePartialT(const PartialRequest& r, int nsteps, const SamplerCfg& cfg = defaultSampler()) {
  PartialT out;
  const bool hasFrac = !std::isnan(r.fraction), hasBb = !std::isnan(r.tBackbone),
             hasLl = !std::isnan(r.tLatent);
  auto refuse = [](const char* msg) { fprintf(stderr, "%s\n", msg); exit(1); };
  auto validate = [&](PartialT p) {
    if (!std::isfinite(p.bbCa) || !std::isfinite(p.localLatents) ||
        p.bbCa < 0.0 || p.localLatents < 0.0 || p.bbCa >= 1.0 || p.localLatents >= 1.0) {
      refuse("partial-diffusion start time must be in [0, 1) (t = 1 is the clean state, and the score "
             "conversion divides by 1 - t)");
    }
    return p;
  };
  if (r.inverseFolding) {
    if (r.inverseFoldingMethod != "resampled_forward_marginal") {
      fprintf(stderr, "inverse_folding_method must be one of resampled_forward_marginal, got %s\n",
              r.inverseFoldingMethod.c_str());
      exit(1);
    }
    if (hasBb || hasLl || r.couple || hasFrac) {
      refuse("inverse_folding is mutually exclusive with partial_t_backbone, partial_t_latent, "
             "couple_partial_t, and partial_trajectory_fraction_steps.");
    }
    out.set = true;
    return out;                      // bb_ca = local_latents = 0
  }
  if (hasFrac) {
    if (hasBb || hasLl || r.couple) {
      refuse("partial_trajectory_fraction_steps is mutually exclusive with partial_t_backbone, "
             "partial_t_latent, and couple_partial_t.");
    }
    if (!(r.fraction > 0.0 && r.fraction <= 1.0)) {
      fprintf(stderr, "partial_trajectory_fraction_steps must be in (0, 1], got %g\n", r.fraction);
      exit(1);
    }
    const int remaining = partialStepCount(r.fraction, nsteps);
    if (remaining < 1) {
      fprintf(stderr, "partial_trajectory_fraction_steps=%g with nsteps=%d rounds to zero "
                      "denoising steps.\n", r.fraction, nsteps);
      exit(1);
    }
    const int k = nsteps - remaining;
    out.set = true;
    auto evalAtK = [&](const ModalityCfg& mc) -> double {
      detail::ScheduleGrid g;
      if (k >= 0 && k <= nsteps &&
          detail::tryInitScheduleGrid(mc.step.mode == "vf_tsr", mc.schedule, nsteps, g) &&
          detail::canSkipNoiseValidation(g, mc)) {
        return g.eval(k);
      }
      return buildSchedule(mc, nsteps).ts[(size_t)k];
    };
    out.bbCa = (float)evalAtK(cfg.m[0]);
    out.localLatents = (float)evalAtK(cfg.m[1]);
    return validate(out);
  }
  const int nSet = (hasBb ? 1 : 0) + (hasLl ? 1 : 0);
  if (nSet == 0) return out;
  if (nSet == 2) {
    if (r.couple) {
      refuse("couple_partial_t=true requires exactly one of partial_t_backbone or "
             "partial_t_latent; got both.");
    }
    out.set = true;
    out.bbCa = r.tBackbone;
    out.localLatents = r.tLatent;
    return validate(out);
  }
  if (!r.couple) {
    fprintf(stderr, "Only %s is set. Either provide both partial_t_backbone and partial_t_latent, "
                    "or set couple_partial_t=true.\n",
            hasBb ? "partial_t_backbone" : "partial_t_latent");
    exit(1);
  }
  // Coupled: the other modality's time is the one at the same STEP of a dense reference schedule.
  const double refVal = hasBb ? r.tBackbone : r.tLatent;
  if (!std::isfinite(refVal) || refVal < 0.0 || refVal >= 1.0) {
    refuse("partial-diffusion start time must be in [0, 1) (t = 1 is the clean state, and the score "
           "conversion divides by 1 - t)");
  }
  const int refN = 10000;
  detail::ScheduleGrid gBb, gLl;
  if (detail::tryInitScheduleGrid(cfg.m[0].step.mode == "vf_tsr", cfg.m[0].schedule, refN, gBb) &&
      detail::canSkipNoiseValidation(gBb, cfg.m[0]) &&
      detail::tryInitScheduleGrid(cfg.m[1].step.mode == "vf_tsr", cfg.m[1].schedule, refN, gLl) &&
      detail::canSkipNoiseValidation(gLl, cfg.m[1])) {
    const int k = detail::findFirstAtOrAbove(hasBb ? gBb : gLl, refVal - 1e-6);
    out.set = true;
    out.bbCa = (float)gBb.eval(k);
    out.localLatents = (float)gLl.eval(k);
    return validate(out);
  }
  const Schedule bb = buildSchedule(cfg.m[0], refN), ll = buildSchedule(cfg.m[1], refN);
  const std::vector<double>& refTs = hasBb ? bb.ts : ll.ts;
  int k = refN;
  for (int i = 0; i <= refN; ++i) {
    if ((float)refTs[i] >= refVal - 1e-6) { k = i; break; }
  }
  out.set = true;
  out.bbCa = (float)bb.ts[k];
  out.localLatents = (float)ll.ts[k];
  return validate(out);
}

/**
 * `build_partial_schedule`. With `fullNsteps` the tail of the FULL schedule is taken and checked to
 * start at the corruption time; without it the schedule is expanded until its tail does.
 *
 * 🔴 THE SCHEDULE IS NOT THE ORDINARY ONE WITH ITS HEAD CUT OFF. Expanding until a tail of
 * `nsteps + 1` points starts at the corruption time is a different step count and therefore
 * different points; slicing the ordinary schedule gives the right endpoints and the wrong spacing
 * everywhere between.
 */
inline Schedule partialSchedule(int which, double partialT, int nsteps, int fullNsteps,
                                const SamplerCfg& cfg = defaultSampler()) {
  if (which != 0 && which != 1) {
    fprintf(stderr, "partial schedule modality index must be 0 or 1, got %d\n", which);
    exit(1);
  }
  if (!std::isfinite(partialT) || partialT < 0.0 || partialT >= 1.0) {
    fprintf(stderr, "%s: partial corruption time must be in [0, 1), got %g\n", modalityName(which), partialT);
    exit(1);
  }
  if (nsteps < 1) {
    fprintf(stderr, "partial step count must be >= 1, got %d\n", nsteps);
    exit(1);
  }
  if (fullNsteps < 0) {
    fprintf(stderr, "partial fullNsteps must be >= 0, got %d\n", fullNsteps);
    exit(1);
  }
  struct { const ModalityCfg& c; const char* name; Schedule build(int k) const { return buildSchedule(c, k); } } m{
      cfg.m[which], modalityName(which)};
  const bool tsrSafe = (m.c.step.mode == "vf_tsr");
  auto buildTail = [&](int totalSteps, bool checkStart) -> Schedule {
    detail::ScheduleGrid g;
    if (m.c.gt.p == 1.0 &&
        detail::tryInitScheduleGrid(tsrSafe, m.c.schedule, totalSteps, g) &&
        detail::canSkipNoiseValidation(g, m.c)) {
      Schedule out;
      out.step = m.c.step;
      out.ts = detail::evalScheduleRange(g, (int64_t)totalSteps - nsteps, totalSteps);
      if (checkStart && !(std::fabs((float)out.ts[0] - (float)partialT) <= 1e-6)) {
        fprintf(stderr, "%s: partial corruption time must match the full schedule's tail\n", m.name);
        exit(1);
      }
      out.gt = noiseSchedule(out.ts, m.c.gt, out.step);
      return out;
    }
    const Schedule full = m.build(totalSteps);
    Schedule out;
    out.step = full.step;
    out.ts.assign(full.ts.end() - (nsteps + 1), full.ts.end());
    out.gt.assign(full.gt.end() - nsteps, full.gt.end());
    if (checkStart && !(std::fabs((float)out.ts[0] - (float)partialT) <= 1e-6)) {
      fprintf(stderr, "%s: partial corruption time must match the full schedule's tail\n", m.name);
      exit(1);
    }
    return out;
  };
  if (fullNsteps > 0) {
    if (nsteps > fullNsteps) {
      fprintf(stderr, "partial step count must be in [1, %d], got %d\n", fullNsteps, nsteps);
      exit(1);
    }
    return buildTail(fullNsteps, true);
  }
  // 🔴 THE DENSE SEARCH IS WHAT SETS THE EXPANDED STEP COUNT, and it is not `nsteps / fraction`:
  // the schedules are non-linear, so how many of a dense schedule's points lie above the
  // corruption time is the only thing that says how long a schedule has `nsteps` of them there.
  const int64_t dense64 = std::max<int64_t>((int64_t)nsteps * 100, 1000);
  if (dense64 > MAX_SCHEDULE_STEPS) {
    fprintf(stderr, "%s: partial schedule dense grid exceeds %d steps\n", m.name, MAX_SCHEDULE_STEPS);
    exit(1);
  }
  const int dense = (int)dense64;
  int iStart = dense;
  detail::ScheduleGrid gDense;
  if (detail::tryInitScheduleGrid(tsrSafe, m.c.schedule, dense, gDense) &&
      detail::canSkipNoiseValidation(gDense, m.c)) {
    iStart = detail::findFirstAtOrAbove(gDense, partialT - 1e-6);
  } else {
    const Schedule d = m.build(dense);
    for (int i = 0; i <= dense; ++i) {
      if ((float)d.ts[i] >= partialT - 1e-6) { iStart = i; break; }
    }
  }
  const int above = std::max(dense - iStart, 1);
  const double expandedD = (double)nsteps * (double)dense / (double)above;
  if (!std::isfinite(expandedD) || expandedD < (double)nsteps || expandedD > (double)MAX_SCHEDULE_STEPS) {
    fprintf(stderr, "%s: expanded partial schedule (%g steps) out of bounds\n", m.name, expandedD);
    exit(1);
  }
  const int expanded = pyRound(expandedD);
  return buildTail(expanded, false);
}

}  // namespace rfd4p
