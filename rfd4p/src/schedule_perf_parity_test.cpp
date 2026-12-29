// Bit-exact (0-ULP, raw memcmp) parity, refusal-precedence, and 10-cycle ABBA benchmark suite
// for rfd4p/src/schedule.h.
//
// Build & run (fast parity default < 2s; pass --bench for 10-cycle paired ABBA timings):
//   g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off
//       -Irfd4p/src rfd4p/src/schedule_perf_parity_test.cpp -o schedule_perf_parity_test
//       && ./schedule_perf_parity_test --bench
#include "schedule.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

// ---------------------------------------------------------------- Verbatim oracle from 4014fd17
namespace ref {

using rfd4p::GtCfg;
using rfd4p::MAX_SCHEDULE_STEPS;
using rfd4p::ModalityCfg;
using rfd4p::PartialRequest;
using rfd4p::PartialT;
using rfd4p::SamplerCfg;
using rfd4p::SchedCfg;
using rfd4p::Schedule;
using rfd4p::StepCfg;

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
    return (double)((s1 + b) & ((1ull << 53) - 1)) / 9007199254740992.0;
  }
  std::vector<int> randperm(int k) {
    std::vector<int> p(k > 0 ? (size_t)k : (size_t)0);
    for (int i = 0; i < k; ++i) p[(size_t)i] = i;
    for (int i = k - 1; i > 0; --i) {
      const int j = (int)std::floor(next() * (i + 1));
      std::swap(p[(size_t)i], p[(size_t)j]);
    }
    return p;
  }
  void randn(float* out, size_t count) {
    for (size_t i = 0; i < count; i += 2) {
      const double u = std::max(next(), 1e-300);
      const double w = next();
      const double r = std::sqrt(-2.0 * lf::jsmath::log(u));
      out[i] = (float)(r * lf::jsmath::cos(2.0 * M_PI * w));
      if (i + 1 < count) out[i + 1] = (float)(r * lf::jsmath::sin(2.0 * M_PI * w));
    }
  }
};

inline std::vector<double> linspace(double a, double b, int k) {
  if (k < 0) {
    fprintf(stderr, "linspace count must be >= 0, got %d\n", k);
    exit(1);
  }
  std::vector<double> out((size_t)k);
  for (int i = 0; i < k; ++i) out[(size_t)i] = k == 1 ? a : a + (b - a) * i / (k - 1);
  return out;
}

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
    std::vector<double> t = linspace(std::pow(eps, 1.0 / p), 1.0, nsteps + 1);
    for (double& v : t) v = std::pow(v, p);
    return t;
  }
  if (mode == "log") {
    if (!std::isfinite(p) || !(p > 0.0)) {
      fprintf(stderr, "schedule power p must be finite and > 0 for mode log, got %g\n", p);
      exit(1);
    }
    const std::vector<double> e = linspace(-p, eps, nsteps + 1);
    std::vector<double> t((size_t)nsteps + 1);
    for (int i = 0; i <= nsteps; ++i) t[(size_t)i] = 1.0 - std::pow(10.0, e[(size_t)(nsteps - i)]);
    double mn = t[0], mx;
    for (double v : t) mn = std::min(mn, v);
    for (int i = 0; i <= nsteps; ++i) t[(size_t)i] -= mn - eps;
    mx = t[0];
    for (double v : t) mx = std::max(mx, v);
    if (!(mx > 0.0) || !std::isfinite(mx)) {
      fprintf(stderr, "log schedule degenerate with p=%g\n", p);
      exit(1);
    }
    for (int i = 0; i <= nsteps; ++i) t[(size_t)i] /= mx;
    return t;
  }
  fprintf(stderr, "schedule mode %s not supported\n", mode.c_str());
  exit(1);
}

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

inline double tsrRatio(double t, double k, double sigma) {
  if (t >= 1) return sigma == 0 ? 1.0 : k;
  const double snr = (t * t) / ((1 - t) * (1 - t));
  return (snr * sigma * sigma + 1) / ((snr * sigma * sigma) / k + 1);
}

inline void validateTsrSchedule(const std::vector<double>& ts, const StepCfg& step) {
  ref::validateTsrParams(step);
  if (step.mode != "vf_tsr") return;
  const double k = step.tsrK, sigma = step.tsrSigma, sigma2 = sigma * sigma;
  for (size_t i = 0; i + 1 < ts.size(); ++i) {
    const double t = ts[i];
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
    }
    const double r = tsrRatio(t, k, sigma);
    const double r2 = r * r;
    if (!fitsFloat32(r) || !(r > 0.0) || !std::isfinite(r2) || !(r2 > 0.0)) {
      fprintf(stderr, "vf_tsr ratio out of range at step %zu (t=%g, tsr_k=%g, tsr_sigma=%g, r=%g)\n",
              i, t, k, sigma, r);
      exit(1);
    }
  }
}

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
    std::vector<double> t = linspace(0.0, 1.0, nsteps + 1);
    for (double& v : t) v = std::pow(v, p);
    return t;
  }
  if (mode == "log") {
    if (!std::isfinite(p) || !(p > 0.0)) {
      fprintf(stderr, "schedule power p must be finite and > 0 for mode log, got %g\n", p);
      exit(1);
    }
    const std::vector<double> e = linspace(-p, 0.0, nsteps + 1);
    std::vector<double> t((size_t)nsteps + 1);
    for (int i = 0; i <= nsteps; ++i) t[(size_t)i] = 1.0 - std::pow(10.0, e[(size_t)(nsteps - i)]);
    double mn = t[0], mx;
    for (double v : t) mn = std::min(mn, v);
    for (int i = 0; i <= nsteps; ++i) t[(size_t)i] -= mn;
    mx = t[0];
    for (double v : t) mx = std::max(mx, v);
    if (!(mx > 0.0) || !std::isfinite(mx)) {
      fprintf(stderr, "log schedule degenerate with p=%g\n", p);
      exit(1);
    }
    for (int i = 0; i <= nsteps; ++i) t[(size_t)i] /= mx;
    return t;
  }
  fprintf(stderr, "Schedule mode not recognized %s\n", mode.c_str());
  exit(1);
}

inline std::vector<double> withTail(bool tsrSafe, const SchedCfg& c, int nsteps) {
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
  for (int64_t i = 0; i < tailStart; i += m) out.push_back(full[(size_t)i]);
  for (int64_t i = tailStart; i <= fine; ++i) out.push_back(full[(size_t)i]);
  return out;
}

inline std::vector<double> noiseSchedule(const std::vector<double>& ts, const GtCfg& gtc,
                                         const StepCfg& step) {
  if (ts.size() < 2) {
    fprintf(stderr, "noiseSchedule requires at least 2 time points, got %zu\n", ts.size());
    exit(1);
  }
  ref::validateTsrSchedule(ts, step);
  ref::validateGtClamp(gtc);
  std::vector<double> g(ts.size() - 1, 0.0);
  if (gtc.mode == "ode") return g;
  for (size_t i = 0; i < g.size(); ++i) {
    const double t = std::min(std::max(ts[i], 0.0), 1.0 - 1e-5);
    if (gtc.mode == "1/t") g[i] = 1.0 / (t + 1e-2);
    else if (gtc.mode == "1-t/t") g[i] = (1 - t) / (t + 1e-2);
    else if (gtc.mode == "tan")
      g[i] = ((M_PI / 2) * lf::jsmath::sin(((1 - t) * M_PI) / 2)) /
             (lf::jsmath::cos(((1 - t) * M_PI) / 2) + 1e-2);
    else { fprintf(stderr, "gt not implemented %s\n", gtc.mode.c_str()); exit(1); }
  }
  if (gtc.p != 1.0) {
    std::vector<double> logs(g.size());
    double mean = 0;
    for (size_t i = 0; i < g.size(); ++i) { logs[i] = lf::jsmath::log(g[i]); mean += logs[i]; }
    mean /= (double)g.size();
    for (size_t i = 0; i < g.size(); ++i) {
      const double sig = 1.0 / (1.0 + lf::jsmath::exp(-(logs[i] - mean)));
      const double q = std::min(std::max(std::pow(sig, gtc.p), 1e-6), 1 - 1e-6);
      g[i] = lf::jsmath::exp(lf::jsmath::log(q / (1 - q)) + mean);
    }
  }
  for (size_t i = 0; i < g.size(); ++i) {
    double v = std::max(g[i], 0.0);
    if (gtc.clamp) v = std::min(v, gtc.clampVal);
    if (step.mode == "vf_tsr") {
      const double r = tsrRatio(ts[i], step.tsrK, step.tsrSigma);
      v = v / (r * r);
      if (!fitsFloat32(v)) {
        fprintf(stderr, "vf_tsr noise schedule gt overflows float32 at step %zu (t=%g, tsr_k=%g, tsr_sigma=%g, gt=%g)\n",
                i, ts[i], step.tsrK, step.tsrSigma, v);
        exit(1);
      }
    }
    g[i] = v;
  }
  return g;
}

inline Schedule buildSchedule(const ModalityCfg& c, int nsteps) {
  Schedule s;
  s.step = c.step;
  s.ts = ref::withTail(c.step.mode == "vf_tsr", c.schedule, nsteps);
  s.gt = ref::noiseSchedule(s.ts, c.gt, s.step);
  return s;
}

inline int pyRound(double x) {
  const double fl = std::floor(x);
  const double diff = x - fl;
  if (std::fabs(diff - 0.5) < 1e-12) return (int)(std::fmod(fl, 2.0) == 0 ? fl : fl + 1);
  return (int)std::floor(x + 0.5);
}

inline int partialStepCount(double frac, int nsteps) { return pyRound(frac * nsteps); }

inline PartialT resolvePartialT(const PartialRequest& r, int nsteps,
                                const SamplerCfg& cfg = rfd4p::defaultSampler()) {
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
    return out;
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
    out.bbCa = (float)ref::buildSchedule(cfg.m[0], nsteps).ts[(size_t)k];
    out.localLatents = (float)ref::buildSchedule(cfg.m[1], nsteps).ts[(size_t)k];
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
  const double refVal = hasBb ? r.tBackbone : r.tLatent;
  if (!std::isfinite(refVal) || refVal < 0.0 || refVal >= 1.0) {
    refuse("partial-diffusion start time must be in [0, 1) (t = 1 is the clean state, and the score "
           "conversion divides by 1 - t)");
  }
  const int refN = 10000;
  const Schedule bb = ref::buildSchedule(cfg.m[0], refN), ll = ref::buildSchedule(cfg.m[1], refN);
  const std::vector<double>& refTs = hasBb ? bb.ts : ll.ts;
  int k = refN;
  for (int i = 0; i <= refN; ++i) {
    if ((float)refTs[(size_t)i] >= refVal - 1e-6) { k = i; break; }
  }
  out.set = true;
  out.bbCa = (float)bb.ts[(size_t)k];
  out.localLatents = (float)ll.ts[(size_t)k];
  return validate(out);
}

inline Schedule partialSchedule(int which, double partialT, int nsteps, int fullNsteps,
                                const SamplerCfg& cfg = rfd4p::defaultSampler()) {
  if (which != 0 && which != 1) {
    fprintf(stderr, "partial schedule modality index must be 0 or 1, got %d\n", which);
    exit(1);
  }
  if (!std::isfinite(partialT) || partialT < 0.0 || partialT >= 1.0) {
    fprintf(stderr, "%s: partial corruption time must be in [0, 1), got %g\n",
            rfd4p::modalityName(which), partialT);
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
  struct {
    const ModalityCfg& c;
    const char* name;
    Schedule build(int k) const { return ref::buildSchedule(c, k); }
  } m{cfg.m[which], rfd4p::modalityName(which)};
  if (fullNsteps > 0) {
    if (nsteps > fullNsteps) {
      fprintf(stderr, "partial step count must be in [1, %d], got %d\n", fullNsteps, nsteps);
      exit(1);
    }
    const Schedule full = m.build(fullNsteps);
    Schedule out;
    out.step = full.step;
    out.ts.assign(full.ts.end() - (nsteps + 1), full.ts.end());
    out.gt.assign(full.gt.end() - nsteps, full.gt.end());
    if (!(std::fabs((float)out.ts[0] - (float)partialT) <= 1e-6)) {
      fprintf(stderr, "%s: partial corruption time must match the full schedule's tail\n", m.name);
      exit(1);
    }
    return out;
  }
  const int64_t dense64 = std::max<int64_t>((int64_t)nsteps * 100, 1000);
  if (dense64 > MAX_SCHEDULE_STEPS) {
    fprintf(stderr, "%s: partial schedule dense grid exceeds %d steps\n", m.name, MAX_SCHEDULE_STEPS);
    exit(1);
  }
  const int dense = (int)dense64;
  const Schedule d = m.build(dense);
  int iStart = dense;
  for (int i = 0; i <= dense; ++i) {
    if ((float)d.ts[(size_t)i] >= partialT - 1e-6) { iStart = i; break; }
  }
  const int above = std::max(dense - iStart, 1);
  const double expandedD = (double)nsteps * (double)dense / (double)above;
  if (!std::isfinite(expandedD) || expandedD < (double)nsteps || expandedD > (double)MAX_SCHEDULE_STEPS) {
    fprintf(stderr, "%s: expanded partial schedule (%g steps) out of bounds\n", m.name, expandedD);
    exit(1);
  }
  const int expanded = pyRound(expandedD);
  const Schedule full = m.build(expanded);
  Schedule out;
  out.step = full.step;
  out.ts.assign(full.ts.end() - (nsteps + 1), full.ts.end());
  out.gt.assign(full.gt.end() - nsteps, full.gt.end());
  return out;
}

}  // namespace ref

// ---------------------------------------------------------------- Parity & Refusal Helpers
namespace {

uint64_t gDiffs = 0;
uint64_t gChecks = 0;

bool bitsEqDouble(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}

void checkDoubleVec(const char* label, const std::vector<double>& refV, const std::vector<double>& optV) {
  ++gChecks;
  if (refV.size() != optV.size()) {
    std::fprintf(stderr, "DIFF [%s]: size ref=%zu opt=%zu\n", label, refV.size(), optV.size());
    ++gDiffs;
    return;
  }
  for (size_t i = 0; i < refV.size(); ++i) {
    if (!bitsEqDouble(refV[i], optV[i])) {
      uint64_t ur = 0, uo = 0;
      std::memcpy(&ur, &refV[i], 8);
      std::memcpy(&uo, &optV[i], 8);
      std::fprintf(stderr, "DIFF [%s] idx=%zu: ref=%.17g (0x%016llx) opt=%.17g (0x%016llx)\n",
                   label, i, refV[i], (unsigned long long)ur, optV[i], (unsigned long long)uo);
      ++gDiffs;
      return;
    }
  }
}

void checkFloatBuf(const char* label, const std::vector<float>& refV, const std::vector<float>& optV) {
  ++gChecks;
  if (refV.size() != optV.size()) {
    std::fprintf(stderr, "DIFF [%s]: size ref=%zu opt=%zu\n", label, refV.size(), optV.size());
    ++gDiffs;
    return;
  }
  if (!refV.empty() && std::memcmp(refV.data(), optV.data(), refV.size() * sizeof(float)) != 0) {
    for (size_t i = 0; i < refV.size(); ++i) {
      if (std::memcmp(&refV[i], &optV[i], sizeof(float)) != 0) {
        uint32_t ur = 0, uo = 0;
        std::memcpy(&ur, &refV[i], 4);
        std::memcpy(&uo, &optV[i], 4);
        std::fprintf(stderr, "DIFF [%s] idx=%zu: ref=%.9g (0x%08x) opt=%.9g (0x%08x)\n",
                     label, i, (double)refV[i], ur, (double)optV[i], uo);
        ++gDiffs;
        return;
      }
    }
  }
}

void checkSchedule(const char* label, const rfd4p::Schedule& a, const rfd4p::Schedule& b) {
  std::string lTs = std::string(label) + ".ts";
  std::string lGt = std::string(label) + ".gt";
  checkDoubleVec(lTs.c_str(), a.ts, b.ts);
  checkDoubleVec(lGt.c_str(), a.gt, b.gt);
}

void checkPartialT(const char* label, const rfd4p::PartialT& a, const rfd4p::PartialT& b) {
  ++gChecks;
  if (a.set != b.set || !bitsEqDouble(a.bbCa, b.bbCa) || !bitsEqDouble(a.localLatents, b.localLatents)) {
    std::fprintf(stderr, "DIFF [%s]: ref=(%d,%.17g,%.17g) opt=(%d,%.17g,%.17g)\n",
                 label, (int)a.set, a.bbCa, a.localLatents, (int)b.set, b.bbCa, b.localLatents);
    ++gDiffs;
  }
}

struct RefusalCase {
  std::string id;
  std::function<void()> runRef;
  std::function<void()> runOpt;
};

std::vector<RefusalCase> buildRefusalCases() {
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kInf = std::numeric_limits<double>::infinity();
  std::vector<RefusalCase> cases;

  cases.push_back({"linspace_neg",
                   [] { (void)ref::linspace(0.0, 1.0, -5); },
                   [] { (void)rfd4p::linspace(0.0, 1.0, -5); }});
  cases.push_back({"base_nsteps0",
                   [] { (void)ref::baseSchedule("uniform", 0, 2.0); },
                   [] { (void)rfd4p::baseSchedule("uniform", 0, 2.0); }});
  cases.push_back({"base_nsteps_big",
                   [] { (void)ref::baseSchedule("log", rfd4p::MAX_SCHEDULE_STEPS + 1, 2.0); },
                   [] { (void)rfd4p::baseSchedule("log", rfd4p::MAX_SCHEDULE_STEPS + 1, 2.0); }});
  cases.push_back({"base_bad_mode",
                   [] { (void)ref::baseSchedule("bogus", 10, 2.0); },
                   [] { (void)rfd4p::baseSchedule("bogus", 10, 2.0); }});
  cases.push_back({"basefull_bad_mode",
                   [] { (void)ref::baseScheduleFull("bogus", 10, 2.0); },
                   [] { (void)rfd4p::baseScheduleFull("bogus", 10, 2.0); }});
  cases.push_back({"base_power_p0",
                   [] { (void)ref::baseSchedule("power", 10, 0.0); },
                   [] { (void)rfd4p::baseSchedule("power", 10, 0.0); }});
  cases.push_back({"base_log_pnan",
                   [kNaN] { (void)ref::baseSchedule("log", 10, kNaN); },
                   [kNaN] { (void)rfd4p::baseSchedule("log", 10, kNaN); }});
  cases.push_back({"base_log_degen_1e308",
                   [] { (void)ref::baseSchedule("log", 10, 1e308); },
                   [] { (void)rfd4p::baseSchedule("log", 10, 1e308); }});
  cases.push_back({"basefull_log_degen_1e308",
                   [] { (void)ref::baseScheduleFull("log", 10, 1e308); },
                   [] { (void)rfd4p::baseScheduleFull("log", 10, 1e308); }});
  cases.push_back({"base_log_degen_neg_eps",
                   [] { (void)ref::baseSchedule("log", 15, 2.0, -5.0); },
                   [] { (void)rfd4p::baseSchedule("log", 15, 2.0, -5.0); }});
  cases.push_back({"withtail_fine_oob",
                   [] { (void)ref::withTail(true, rfd4p::SchedCfg{"log", 2.0, 10, 2}, 6000000); },
                   [] { (void)rfd4p::withTail(true, rfd4p::SchedCfg{"log", 2.0, 10, 2}, 6000000); }});
  cases.push_back({"noise_short_ts",
                   [] {
                     auto c = rfd4p::defaultSampler().m[0];
                     (void)ref::noiseSchedule({0.5}, c.gt, c.step);
                   },
                   [] {
                     auto c = rfd4p::defaultSampler().m[0];
                     (void)rfd4p::noiseSchedule({0.5}, c.gt, c.step);
                   }});
  cases.push_back({"noise_tsr_sigma_ovf",
                   [] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.step.tsrSigma = 1e153;
                     (void)ref::buildSchedule(m, 60);
                   },
                   [] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.step.tsrSigma = 1e153;
                     (void)rfd4p::buildSchedule(m, 60);
                   }});
  cases.push_back({"noise_gt_f32_ovf",
                   [] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.step.tsrK = 1e-25;
                     (void)ref::buildSchedule(m, 20);
                   },
                   [] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.step.tsrK = 1e-25;
                     (void)rfd4p::buildSchedule(m, 20);
                   }});
  // Refusal precedence: step 0 triggers gt f32 overflow, but step 2 triggers validateTsrSchedule NaN ratio!
  // Original validates all TSR steps BEFORE computing gt, so step 2 TSR error MUST win.
  cases.push_back({"noise_prec_tsr_over_gt_ovf",
                   [kNaN] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.step.tsrK = 1e-25;
                     std::vector<double> ts = {0.5, 0.6, kNaN, 1.0};
                     (void)ref::noiseSchedule(ts, m.gt, m.step);
                   },
                   [kNaN] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.step.tsrK = 1e-25;
                     std::vector<double> ts = {0.5, 0.6, kNaN, 1.0};
                     (void)rfd4p::noiseSchedule(ts, m.gt, m.step);
                   }});
  // Refusal precedence: bad clampVal + validateTsrSchedule failure -> TSR must fire first.
  cases.push_back({"noise_prec_tsr_over_clamp",
                   [kNaN] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.gt.clamp = true;
                     m.gt.clampVal = -1.0;
                     std::vector<double> ts = {0.1, kNaN, 1.0};
                     (void)ref::noiseSchedule(ts, m.gt, m.step);
                   },
                   [kNaN] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.gt.clamp = true;
                     m.gt.clampVal = -1.0;
                     std::vector<double> ts = {0.1, kNaN, 1.0};
                     (void)rfd4p::noiseSchedule(ts, m.gt, m.step);
                   }});
  // Refusal precedence: bad gt.mode + validateTsrSchedule failure -> TSR must fire first.
  cases.push_back({"noise_prec_tsr_over_gtmode",
                   [kNaN] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.gt.mode = "badgt";
                     std::vector<double> ts = {0.1, kNaN, 1.0};
                     (void)ref::noiseSchedule(ts, m.gt, m.step);
                   },
                   [kNaN] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.gt.mode = "badgt";
                     std::vector<double> ts = {0.1, kNaN, 1.0};
                     (void)rfd4p::noiseSchedule(ts, m.gt, m.step);
                   }});
  cases.push_back({"noise_prec_tsr_nan_p_ne_1",
                   [kNaN] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.gt.p = 1.5;
                     std::vector<double> ts = {0.2, kNaN, 0.9};
                     (void)ref::noiseSchedule(ts, m.gt, m.step);
                   },
                   [kNaN] {
                     auto m = rfd4p::defaultSampler().m[0];
                     m.gt.p = 1.5;
                     std::vector<double> ts = {0.2, kNaN, 0.9};
                     (void)rfd4p::noiseSchedule(ts, m.gt, m.step);
                   }});
  cases.push_back({"resolve_couple_bad_gt_m0_before_m1",
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].gt.mode = "bad0";
                     cfg.m[1].gt.mode = "bad1";
                     rfd4p::PartialRequest r;
                     r.couple = true;
                     r.tBackbone = 0.5;
                     (void)ref::resolvePartialT(r, 60, cfg);
                   },
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].gt.mode = "bad0";
                     cfg.m[1].gt.mode = "bad1";
                     rfd4p::PartialRequest r;
                     r.couple = true;
                     r.tBackbone = 0.5;
                     (void)rfd4p::resolvePartialT(r, 60, cfg);
                   }});
  cases.push_back({"resolve_couple_hits_t1",
                   [] {
                     rfd4p::PartialRequest rb;
                     rb.couple = true;
                     rb.tBackbone = 0.999999;
                     (void)ref::resolvePartialT(rb, 60);
                   },
                   [] {
                     rfd4p::PartialRequest rb;
                     rb.couple = true;
                     rb.tBackbone = 0.999999;
                     (void)rfd4p::resolvePartialT(rb, 60);
                   }});
  cases.push_back({"resolve_frac_bad_tsr",
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[1].step.tsrSigma = 1e153;
                     rfd4p::PartialRequest r;
                     r.fraction = 0.5;
                     (void)ref::resolvePartialT(r, 60, cfg);
                   },
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[1].step.tsrSigma = 1e153;
                     rfd4p::PartialRequest r;
                     r.fraction = 0.5;
                     (void)rfd4p::resolvePartialT(r, 60, cfg);
                   }});
  cases.push_back({"partial_tail_mismatch",
                   [] { (void)ref::partialSchedule(0, 0.1, 10, 60); },
                   [] { (void)rfd4p::partialSchedule(0, 0.1, 10, 60); }});
  cases.push_back({"partial_expanded_ovf",
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].schedule = {"uniform", 1.0, 0, 2};
                     cfg.m[0].step.mode = "vf";
                     (void)ref::partialSchedule(0, 0.999999, 5000, 0, cfg);
                   },
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].schedule = {"uniform", 1.0, 0, 2};
                     cfg.m[0].step.mode = "vf";
                     (void)rfd4p::partialSchedule(0, 0.999999, 5000, 0, cfg);
                   }});
  cases.push_back({"partial_bad_gt_dense",
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].gt.mode = "badgt";
                     (void)ref::partialSchedule(0, 0.5, 10, 0, cfg);
                   },
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].gt.mode = "badgt";
                     (void)rfd4p::partialSchedule(0, 0.5, 10, 0, cfg);
                   }});
  cases.push_back({"partial_bad_t_inf",
                   [kInf] { (void)ref::partialSchedule(1, kInf, 10, 0); },
                   [kInf] { (void)rfd4p::partialSchedule(1, kInf, 10, 0); }});
  // Adversarial IEEE-754 1-ULP endpoint counterexamples for canSkipNoiseValidation:
  // 1) tsrK = FLT_MAX, tsrSigma = 1e35 can overshoot FLT_MAX by 1 ULP at interior steps even when endpoints pass.
  cases.push_back({"resolve_couple_tsrk_fltmax_overshoot",
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].step.tsrK = (double)std::numeric_limits<float>::max();
                     cfg.m[0].step.tsrSigma = 1e35;
                     rfd4p::PartialRequest r;
                     r.couple = true;
                     r.tBackbone = 0.5;
                     (void)ref::resolvePartialT(r, 60, cfg);
                   },
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].step.tsrK = (double)std::numeric_limits<float>::max();
                     cfg.m[0].step.tsrSigma = 1e35;
                     rfd4p::PartialRequest r;
                     r.couple = true;
                     r.tBackbone = 0.5;
                     (void)rfd4p::resolvePartialT(r, 60, cfg);
                   }});
  cases.push_back({"partial_tsrk_fltmax_overshoot",
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].step.tsrK = (double)std::numeric_limits<float>::max();
                     cfg.m[0].step.tsrSigma = 1e35;
                     (void)ref::partialSchedule(0, 0.5, 60, 0, cfg);
                   },
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].step.tsrK = (double)std::numeric_limits<float>::max();
                     cfg.m[0].step.tsrSigma = 1e35;
                     (void)rfd4p::partialSchedule(0, 0.5, 60, 0, cfg);
                   }});
  // 2) gt.mode = "ode", tiny tsrK near sqrt(DBL_TRUE_MIN) can underflow r*r == 0.0 at interior steps.
  cases.push_back({"resolve_couple_ode_r2_underflow",
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].gt.mode = "ode";
                     cfg.m[0].step.tsrK = 1.571727784702628e-162;
                     cfg.m[0].step.tsrSigma = 1e20;
                     rfd4p::PartialRequest r;
                     r.couple = true;
                     r.tBackbone = 0.5;
                     (void)ref::resolvePartialT(r, 60, cfg);
                   },
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].gt.mode = "ode";
                     cfg.m[0].step.tsrK = 1.571727784702628e-162;
                     cfg.m[0].step.tsrSigma = 1e20;
                     rfd4p::PartialRequest r;
                     r.couple = true;
                     r.tBackbone = 0.5;
                     (void)rfd4p::resolvePartialT(r, 60, cfg);
                   }});
  cases.push_back({"partial_ode_r2_underflow",
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].gt.mode = "ode";
                     cfg.m[0].step.tsrK = 1.571727784702628e-162;
                     cfg.m[0].step.tsrSigma = 1e20;
                     (void)ref::partialSchedule(0, 0.5, 60, 0, cfg);
                   },
                   [] {
                     auto cfg = rfd4p::defaultSampler();
                     cfg.m[0].gt.mode = "ode";
                     cfg.m[0].step.tsrK = 1.571727784702628e-162;
                     cfg.m[0].step.tsrSigma = 1e20;
                     (void)rfd4p::partialSchedule(0, 0.5, 60, 0, cfg);
                   }});
  return cases;
}

struct ChildRes {
  int rc = -1;
  std::string err;
};

ChildRes runSubprocess(const char* argv0, const std::vector<RefusalCase>& cases,
                       const std::string& id, bool optSide) {
  ChildRes res;
  const char* sideStr = optSide ? "opt" : "ref";
#ifdef _WIN32
  (void)cases;
  namespace fs = std::filesystem;
  static std::atomic<int> seq{0};
  const fs::path logPath = fs::temp_directory_path() /
                           ("lf_rfd4p_sched_parity_" + std::to_string(_getpid()) + "_" +
                            std::to_string(++seq) + ".log");
  std::error_code ec;
  fs::remove(logPath, ec);
  const std::string logStr = logPath.string();
  const char* args[6] = {argv0, "--refusal-child", id.c_str(), sideStr, logStr.c_str(), nullptr};
  res.rc = _spawnv(_P_WAIT, argv0, args);
  std::ifstream in(logPath, std::ios::binary);
  if (in) {
    std::ostringstream ss;
    ss << in.rdbuf();
    res.err = ss.str();
  }
  fs::remove(logPath, ec);
#else
  (void)argv0;
  (void)sideStr;
  const RefusalCase* tc = nullptr;
  for (const auto& c : cases) {
    if (c.id == id) { tc = &c; break; }
  }
  if (!tc) return res;
  std::fflush(stdout);
  std::fflush(stderr);
  int fds[2];
  if (pipe(fds) != 0) return res;
  const pid_t pid = fork();
  if (pid < 0) {
    close(fds[0]);
    close(fds[1]);
    return res;
  }
  if (pid == 0) {
    close(fds[0]);
    dup2(fds[1], STDERR_FILENO);
    close(fds[1]);
    if (optSide) tc->runOpt();
    else tc->runRef();
    _exit(0);
  }
  close(fds[1]);
  char buf[256];
  ssize_t n = 0;
  while ((n = read(fds[0], buf, sizeof(buf))) > 0) res.err.append(buf, (size_t)n);
  close(fds[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) == pid && WIFEXITED(status)) {
    res.rc = WEXITSTATUS(status);
  }
#endif
  return res;
}

void runParitySuite(const char* argv0, const std::vector<RefusalCase>& refusalCases) {
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kInf = std::numeric_limits<double>::infinity();

  // 1. Rng: next, randperm, randn across seeds and odd/even/zero sizes.
  for (uint64_t seed : {0ull, 1ull, 42ull, 123456789ull, 0xdeadbeefcafebabeull, ~0ull}) {
    ref::Rng rr(seed);
    rfd4p::Rng ro(seed);
    for (int i = 0; i < 128; ++i) {
      ++gChecks;
      const double a = rr.next();
      const double b = ro.next();
      if (!bitsEqDouble(a, b)) {
        std::fprintf(stderr, "DIFF [Rng::next] seed=%llu i=%d\n", (unsigned long long)seed, i);
        ++gDiffs;
        break;
      }
    }
    for (int k : {-3, 0, 1, 2, 3, 5, 16, 65, 513}) {
      ++gChecks;
      const auto pr = rr.randperm(k);
      const auto po = ro.randperm(k);
      if (pr != po || rr.s0 != ro.s0 || rr.s1 != ro.s1) {
        std::fprintf(stderr, "DIFF [Rng::randperm] seed=%llu k=%d\n", (unsigned long long)seed, k);
        ++gDiffs;
      }
    }
    for (size_t cnt : {(size_t)0, (size_t)1, (size_t)2, (size_t)3, (size_t)7, (size_t)16,
                       (size_t)17, (size_t)1023, (size_t)1024, (size_t)4097}) {
      std::vector<float> br(cnt), bo(cnt);
      rr.randn(cnt ? br.data() : nullptr, cnt);
      ro.randn(cnt ? bo.data() : nullptr, cnt);
      checkFloatBuf("Rng::randn", br, bo);
      ++gChecks;
      if (rr.s0 != ro.s0 || rr.s1 != ro.s1) {
        std::fprintf(stderr, "DIFF [Rng::randn state] seed=%llu cnt=%zu\n", (unsigned long long)seed, cnt);
        ++gDiffs;
      }
    }
  }

  // 2. linspace edge cases (0, 1, 2, -0.0, reversed, NaN, Inf).
  for (int k : {0, 1, 2, 3, 17, 100}) {
    checkDoubleVec("linspace_std", ref::linspace(0.0, 1.0, k), rfd4p::linspace(0.0, 1.0, k));
    checkDoubleVec("linspace_rev", ref::linspace(2.5, -3.5, k), rfd4p::linspace(2.5, -3.5, k));
    checkDoubleVec("linspace_neg0", ref::linspace(-0.0, 0.0, k), rfd4p::linspace(-0.0, 0.0, k));
    checkDoubleVec("linspace_nan", ref::linspace(kNaN, 1.0, k), rfd4p::linspace(kNaN, 1.0, k));
    checkDoubleVec("linspace_inf", ref::linspace(-kInf, kInf, k), rfd4p::linspace(-kInf, kInf, k));
  }

  // 3. baseSchedule and baseScheduleFull across modes, nsteps, extreme p, and custom eps.
  const std::vector<std::string> schedModes = {"uniform", "power", "log"};
  const std::vector<double> ps = {1e-9, 1e-7, 1e-6, 1e-3, 0.1, 0.5, 1.0, 2.0, 3.7, 10.0, 50.0, 300.0, 1e18};
  for (const std::string& mode : schedModes) {
    for (int nsteps : {1, 2, 3, 10, 60, 200}) {
      for (double p : ps) {
        if (mode == "log" && p >= 1e18) continue;
        checkDoubleVec("baseSchedule", ref::baseSchedule(mode, nsteps, p), rfd4p::baseSchedule(mode, nsteps, p));
        checkDoubleVec("baseScheduleFull", ref::baseScheduleFull(mode, nsteps, p),
                       rfd4p::baseScheduleFull(mode, nsteps, p));
      }
    }
  }
  // Custom eps including -0.0, 0.0, small positive, and negative eps where log stays non-degenerate.
  for (double eps : {-0.5, -0.0, 0.0, 1e-5, 1e-3, 0.25}) {
    checkDoubleVec("baseSchedule_eps_uniform", ref::baseSchedule("uniform", 15, 2.0, eps),
                   rfd4p::baseSchedule("uniform", 15, 2.0, eps));
    if (eps >= -0.0) {
      checkDoubleVec("baseSchedule_eps_log", ref::baseSchedule("log", 15, 2.0, eps),
                     rfd4p::baseSchedule("log", 15, 2.0, eps));
      checkDoubleVec("baseSchedule_eps_power", ref::baseSchedule("power", 15, 2.0, eps),
                     rfd4p::baseSchedule("power", 15, 2.0, eps));
    }
  }

  // 4. withTail across tsrSafe, modes, tailSteps, tailMult, nsteps, p.
  for (bool tsrSafe : {false, true}) {
    for (const std::string& mode : schedModes) {
      for (double p : {1e-8, 1e-6, 0.25, 1.0, 2.0, 5.0, 50.0}) {
        for (int tailSteps : {-2, 0, 1, 2, 10, 25, 1000000000}) {
          for (int tailMult : {0, 1, 2, 3, 4, 8}) {
            for (int nsteps : {1, 2, 4, 10, 19, 20, 21, 60, 200}) {
              const rfd4p::SchedCfg sc{mode, p, tailSteps, tailMult};
              checkDoubleVec("withTail", ref::withTail(tsrSafe, sc, nsteps),
                             rfd4p::withTail(tsrSafe, sc, nsteps));
            }
          }
        }
      }
    }
  }

  // 5. noiseSchedule across all gt.mode, step.mode, gt.p, clamp, tsrK, tsrSigma, and adversarial ts.
  const std::vector<std::string> gtModes = {"ode", "1/t", "1-t/t", "tan"};
  const std::vector<std::string> stepModes = {"vf", "sc", "vf_tsr"};
  const std::vector<double> stdTs = rfd4p::withTail(true, rfd4p::SchedCfg{"log", 2.0, 10, 2}, 60);
  const std::vector<double> fullTs = rfd4p::withTail(false, rfd4p::SchedCfg{"power", 2.0, 10, 2}, 60);
  const std::vector<double> edgeTsNonTsr = {-5.0, -0.0, 0.0, 1e-9, 0.5, 1.0 - 1e-5, 1.0, 2.5, kInf, -kInf, kNaN, 1.0};
  const std::vector<double> edgeTsTsr = {-5.0, -0.0, 0.0, 1e-9, 0.5, 0.999, 1.0, 2.5, kInf, 1.0};

  for (const std::string& gm : gtModes) {
    for (const std::string& sm : stepModes) {
      for (double gp : {1.0, 0.5, 2.0, -0.5, 0.0}) {
        for (bool clamp : {false, true}) {
          for (double cval : {0.0, 1.5, 100.0}) {
            if (!clamp && cval != 0.0) continue;
            for (double sigma : {0.0, 3.0, 12.0}) {
              for (double tk : {0.25, 1.0, 4.0, 16.0}) {
                if (sm != "vf_tsr" && (sigma != 3.0 || tk != 4.0)) continue;
                rfd4p::GtCfg gtc{gm, gp, clamp, cval};
                rfd4p::StepCfg st;
                st.mode = sm;
                st.tsrK = tk;
                st.tsrSigma = sigma;
                const auto& ts = (sm == "vf_tsr") ? stdTs : fullTs;
                checkDoubleVec("noiseSchedule_std", ref::noiseSchedule(ts, gtc, st),
                               rfd4p::noiseSchedule(ts, gtc, st));
                if (sm != "vf_tsr") {
                  checkDoubleVec("noiseSchedule_edge_nontsr", ref::noiseSchedule(edgeTsNonTsr, gtc, st),
                                 rfd4p::noiseSchedule(edgeTsNonTsr, gtc, st));
                } else if (gp == 1.0) {
                  checkDoubleVec("noiseSchedule_edge_tsr", ref::noiseSchedule(edgeTsTsr, gtc, st),
                                 rfd4p::noiseSchedule(edgeTsTsr, gtc, st));
                }
              }
            }
          }
        }
      }
    }
  }

  // 6. buildSchedule default & custom.
  {
    const auto def = rfd4p::defaultSampler();
    for (int nsteps : {1, 2, 10, 60, 200}) {
      checkSchedule("build_bb", ref::buildSchedule(def.m[0], nsteps), rfd4p::buildSchedule(def.m[0], nsteps));
      checkSchedule("build_ll", ref::buildSchedule(def.m[1], nsteps), rfd4p::buildSchedule(def.m[1], nsteps));
    }
  }

  // 7. resolvePartialT (inverseFolding, fraction, explicit, coupled across default and custom cfgs).
  {
    const auto def = rfd4p::defaultSampler();
    auto custom = def;
    custom.m[0].schedule = {"uniform", 1.0, 5, 4};
    custom.m[0].step.mode = "sc";
    custom.m[0].gt = {"1-t/t", 1.5, true, 5.0};
    custom.m[1].schedule = {"log", 3.5, 10, 3};
    custom.m[1].step.mode = "vf_tsr";
    custom.m[1].step.tsrK = 0.5;
    custom.m[1].gt = {"tan", 1.0, false, 0.0};

    for (const auto& cfg : {def, custom}) {
      {
        rfd4p::PartialRequest r;
        r.inverseFolding = true;
        checkPartialT("resolve_if", ref::resolvePartialT(r, 60, cfg), rfd4p::resolvePartialT(r, 60, cfg));
      }
      for (double frac : {0.1, 0.25, 0.5, 0.75, 1.0}) {
        for (int nsteps : {5, 20, 60, 200}) {
          if (rfd4p::partialStepCount(frac, nsteps) < 1) continue;
          rfd4p::PartialRequest r;
          r.fraction = frac;
          checkPartialT("resolve_frac", ref::resolvePartialT(r, nsteps, cfg),
                        rfd4p::resolvePartialT(r, nsteps, cfg));
        }
      }
      for (double tv : {0.0, 1e-7, 1e-3, 0.01, 0.1, 0.5, 0.85, 0.99, 0.995}) {
        rfd4p::PartialRequest rb;
        rb.couple = true;
        rb.tBackbone = tv;
        checkPartialT("resolve_couple_bb", ref::resolvePartialT(rb, 60, cfg),
                      rfd4p::resolvePartialT(rb, 60, cfg));
        rfd4p::PartialRequest rl;
        rl.couple = true;
        rl.tLatent = tv;
        checkPartialT("resolve_couple_ll", ref::resolvePartialT(rl, 60, cfg),
                      rfd4p::resolvePartialT(rl, 60, cfg));
      }
    }
  }

  // 8. partialSchedule (expanded fullNsteps=0 AND exact fullNsteps>0, default & custom cfgs).
  {
    const auto def = rfd4p::defaultSampler();
    auto cfgSc = def;
    cfgSc.m[0].step.mode = "sc";
    cfgSc.m[0].schedule = {"log", 2.5, 8, 3};
    cfgSc.m[1].step.mode = "vf";
    cfgSc.m[1].gt.p = 1.5;

    for (const auto& cfg : {def, cfgSc}) {
      for (int which : {0, 1}) {
        for (int nsteps : {1, 2, 10, 60}) {
          for (double pt : {0.0, 0.001, 0.25, 0.5, 0.85, 0.95}) {
            checkSchedule("partial_expanded", ref::partialSchedule(which, pt, nsteps, 0, cfg),
                          rfd4p::partialSchedule(which, pt, nsteps, 0, cfg));
          }
        }
        // fullNsteps > 0 using exact tail start times from the full schedule.
        const auto full = ref::buildSchedule(cfg.m[which], 60);
        for (int nsteps : {1, 10, 30, 60}) {
          const double exactPt = full.ts[(size_t)(60 - nsteps)];
          checkSchedule("partial_full", ref::partialSchedule(which, exactPt, nsteps, 60, cfg),
                        rfd4p::partialSchedule(which, exactPt, nsteps, 60, cfg));
        }
      }
    }
  }

  // 9. Refusal & error-precedence parity via child subprocesses.
  for (const auto& rc : refusalCases) {
    ++gChecks;
    const ChildRes rRef = runSubprocess(argv0, refusalCases, rc.id, false);
    const ChildRes rOpt = runSubprocess(argv0, refusalCases, rc.id, true);
    if (rRef.rc != 1 || rOpt.rc != 1 || rRef.err != rOpt.err) {
      std::fprintf(stderr, "DIFF [refusal:%s] ref=(rc=%d, err='%s') opt=(rc=%d, err='%s')\n",
                   rc.id.c_str(), rRef.rc, rRef.err.c_str(), rOpt.rc, rOpt.err.c_str());
      ++gDiffs;
    }
  }
}

// ---------------------------------------------------------------- 10-Cycle Paired ABBA Benchmark
static volatile double gBenchSink = 0.0;

template <typename FnA, typename FnB>
void runAbba(const char* name, int iters, FnA&& fnA, FnB&& fnB) {
  constexpr int kCycles = 10;
  std::vector<double> ratios;
  ratios.reserve(kCycles);
  double sumA = 0.0, sumB = 0.0;

  // Warmup
  double sink = 0.0;
  for (int i = 0; i < std::max(1, iters / 10); ++i) {
    sink += fnA();
    sink += fnB();
  }

  auto measure = [&](auto&& fn) -> double {
    const auto t0 = std::chrono::steady_clock::now();
    double local = 0.0;
    for (int i = 0; i < iters; ++i) local += fn();
    const auto t1 = std::chrono::steady_clock::now();
    sink += local;
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)iters;
  };

  for (int c = 0; c < kCycles; ++c) {
    const double a1 = measure(fnA);
    const double b1 = measure(fnB);
    const double b2 = measure(fnB);
    const double a2 = measure(fnA);
    const double avgA = 0.5 * (a1 + a2);
    const double avgB = 0.5 * (b1 + b2);
    sumA += avgA;
    sumB += avgB;
    ratios.push_back(avgA / avgB);
  }
  gBenchSink = gBenchSink + sink;
  std::sort(ratios.begin(), ratios.end());
  const double medRatio = 0.5 * (ratios[kCycles / 2 - 1] + ratios[kCycles / 2]);
  const double minRatio = ratios.front();
  const double maxRatio = ratios.back();
  std::printf("%-36s  ref=%9.3f us  opt=%9.3f us  med=%.2fx (min=%.2fx max=%.2fx)\n",
              name, sumA / kCycles, sumB / kCycles, medRatio, minRatio, maxRatio);
}

void runBenchmarks() {
  const auto def = rfd4p::defaultSampler();

  std::printf("\n=== 10-Cycle Paired ABBA Benchmarks (A1, B1, B2, A2) ===\n");

  // withTail (tiny / medium / large, m=2 and m=4)
  for (int n : {20, 60, 200, 2000}) {
    const int iters = n <= 60 ? 20000 : (n <= 200 ? 6000 : 800);
    const rfd4p::SchedCfg logM2{"log", 2.0, 10, 2};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "withTail(log,m=2,n=%d)", n);
    runAbba(buf, iters,
            [&] { auto v = ref::withTail(true, logM2, n); return v.back(); },
            [&] { auto v = rfd4p::withTail(true, logM2, n); return v.back(); });
  }
  {
    const rfd4p::SchedCfg logM4{"log", 2.0, 10, 4};
    runAbba("withTail(log,m=4,n=200)", 4000,
            [&] { auto v = ref::withTail(true, logM4, 200); return v.back(); },
            [&] { auto v = rfd4p::withTail(true, logM4, 200); return v.back(); });
    const rfd4p::SchedCfg powM2{"power", 2.0, 10, 2};
    runAbba("withTail(power,m=2,n=200)", 6000,
            [&] { auto v = ref::withTail(true, powM2, 200); return v.back(); },
            [&] { auto v = rfd4p::withTail(true, powM2, 200); return v.back(); });
    const rfd4p::SchedCfg powM4{"power", 2.0, 10, 4};
    runAbba("withTail(power,m=4,n=200)", 4000,
            [&] { auto v = ref::withTail(true, powM4, 200); return v.back(); },
            [&] { auto v = rfd4p::withTail(true, powM4, 200); return v.back(); });
    const rfd4p::SchedCfg uniM4{"uniform", 1.0, 10, 4};
    runAbba("withTail(uniform,m=4,n=200)", 25000,
            [&] { auto v = ref::withTail(true, uniM4, 200); return v.back(); },
            [&] { auto v = rfd4p::withTail(true, uniM4, 200); return v.back(); });
  }

  // baseSchedule
  runAbba("baseSchedule(log,n=60)", 20000,
          [&] { auto v = ref::baseSchedule("log", 60, 2.0); return v.back(); },
          [&] { auto v = rfd4p::baseSchedule("log", 60, 2.0); return v.back(); });
  runAbba("baseSchedule(log,n=1000)", 1500,
          [&] { auto v = ref::baseSchedule("log", 1000, 2.0); return v.back(); },
          [&] { auto v = rfd4p::baseSchedule("log", 1000, 2.0); return v.back(); });

  // noiseSchedule
  {
    const auto ts60 = rfd4p::withTail(true, def.m[0].schedule, 60);
    const auto ts1000 = rfd4p::withTail(true, def.m[1].schedule, 1000);
    runAbba("noiseSchedule(1/t,vf_tsr,n=60)", 40000,
            [&] { auto v = ref::noiseSchedule(ts60, def.m[0].gt, def.m[0].step); return v[0]; },
            [&] { auto v = rfd4p::noiseSchedule(ts60, def.m[0].gt, def.m[0].step); return v[0]; });
    runAbba("noiseSchedule(tan,vf_tsr,n=60)", 15000,
            [&] { auto v = ref::noiseSchedule(ts60, def.m[1].gt, def.m[1].step); return v[0]; },
            [&] { auto v = rfd4p::noiseSchedule(ts60, def.m[1].gt, def.m[1].step); return v[0]; });
    runAbba("noiseSchedule(tan,vf_tsr,n=1000)", 1500,
            [&] { auto v = ref::noiseSchedule(ts1000, def.m[1].gt, def.m[1].step); return v[0]; },
            [&] { auto v = rfd4p::noiseSchedule(ts1000, def.m[1].gt, def.m[1].step); return v[0]; });
    auto gtP = def.m[1].gt;
    gtP.p = 1.5;
    runAbba("noiseSchedule(tan,p=1.5,n=60)", 4000,
            [&] { auto v = ref::noiseSchedule(ts60, gtP, def.m[1].step); return v[0]; },
            [&] { auto v = rfd4p::noiseSchedule(ts60, gtP, def.m[1].step); return v[0]; });
  }

  // buildSchedule (both default modalities combined)
  for (int n : {20, 60, 200}) {
    const int iters = n <= 20 ? 15000 : (n <= 60 ? 6000 : 2000);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "buildSchedule(bb+ll,n=%d)", n);
    runAbba(buf, iters,
            [&] {
              auto a = ref::buildSchedule(def.m[0], n);
              auto b = ref::buildSchedule(def.m[1], n);
              return a.gt[0] + b.gt[0];
            },
            [&] {
              auto a = rfd4p::buildSchedule(def.m[0], n);
              auto b = rfd4p::buildSchedule(def.m[1], n);
              return a.gt[0] + b.gt[0];
            });
  }

  // Rng::randn (tiny / medium / large)
  for (size_t cnt : {(size_t)64, (size_t)4096, (size_t)65536}) {
    std::vector<float> out(cnt);
    const int iters = cnt <= 64 ? 10000 : (cnt <= 4096 ? 400 : 30);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "Rng::randn(count=%zu)", cnt);
    runAbba(buf, iters,
            [&] {
              ref::Rng r(42);
              r.randn(out.data(), cnt);
              return (double)out[cnt - 1];
            },
            [&] {
              rfd4p::Rng r(42);
              r.randn(out.data(), cnt);
              return (double)out[cnt - 1];
            });
  }

  // Rng::randperm
  runAbba("Rng::randperm(k=256)", 20000,
          [&] {
            ref::Rng r(7);
            auto p = r.randperm(256);
            return (double)p[0];
          },
          [&] {
            rfd4p::Rng r(7);
            auto p = r.randperm(256);
            return (double)p[0];
          });

  // resolvePartialT (fraction & coupled)
  {
    rfd4p::PartialRequest rFrac;
    rFrac.fraction = 0.5;
    runAbba("resolvePartialT(frac=0.5,n=60)", 4000,
            [&] { auto p = ref::resolvePartialT(rFrac, 60, def); return p.bbCa + p.localLatents; },
            [&] { auto p = rfd4p::resolvePartialT(rFrac, 60, def); return p.bbCa + p.localLatents; });

    rfd4p::PartialRequest rCoup;
    rCoup.couple = true;
    rCoup.tBackbone = 0.5;
    runAbba("resolvePartialT(couple,bb=0.5)", 60,
            [&] { auto p = ref::resolvePartialT(rCoup, 60, def); return p.bbCa + p.localLatents; },
            [&] { auto p = rfd4p::resolvePartialT(rCoup, 60, def); return p.bbCa + p.localLatents; });
  }

  // partialSchedule (expanded & fullNsteps)
  {
    runAbba("partialSchedule(bb,t=0.5,n=60)", 80,
            [&] { auto s = ref::partialSchedule(0, 0.5, 60, 0, def); return s.gt[0]; },
            [&] { auto s = rfd4p::partialSchedule(0, 0.5, 60, 0, def); return s.gt[0]; });
    runAbba("partialSchedule(ll,t=0.5,n=60)", 80,
            [&] { auto s = ref::partialSchedule(1, 0.5, 60, 0, def); return s.gt[0]; },
            [&] { auto s = rfd4p::partialSchedule(1, 0.5, 60, 0, def); return s.gt[0]; });
    const auto full200 = rfd4p::buildSchedule(def.m[1], 200);
    const double tStart = full200.ts[140];
    runAbba("partialSchedule(ll,n=60,full=200)", 1500,
            [&] { auto s = ref::partialSchedule(1, tStart, 60, 200, def); return s.gt[0]; },
            [&] { auto s = rfd4p::partialSchedule(1, tStart, 60, 200, def); return s.gt[0]; });
  }
}

}  // namespace

int main(int argc, char** argv) {
  const auto refusalCases = buildRefusalCases();
#ifdef _WIN32
  if (argc >= 5 && std::string(argv[1]) == "--refusal-child") {
    const std::string id = argv[2];
    const bool optSide = (std::string(argv[3]) == "opt");
    const char* logPath = argv[4];
    if (std::freopen(logPath, "w", stderr) == nullptr) return 99;
    for (const auto& c : refusalCases) {
      if (c.id == id) {
        if (optSide) c.runOpt();
        else c.runRef();
        return 0;
      }
    }
    std::fprintf(stderr, "unknown refusal case: %s\n", id.c_str());
    return 98;
  }
#endif

  bool doBench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench") doBench = true;
  }

  runParitySuite(argv[0], refusalCases);
  std::printf("schedule_perf_parity_test: CHECKS=%llu DIFFS=%llu\n",
              (unsigned long long)gChecks, (unsigned long long)gDiffs);
  if (gDiffs != 0) return 1;

  if (doBench) runBenchmarks();
  return 0;
}
