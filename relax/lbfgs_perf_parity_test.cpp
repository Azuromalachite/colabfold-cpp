// Standalone bit-exact (0-ULP) parity + benchmark suite for relax/lbfgs/lbfgs.cpp (W103).
// Covers More-Thuente, Backtracking (Armijo/Wolfe/Strong Wolfe), OWL-QN (partial range),
// m=1/6/12, 4K-aliased n=4096/8192/16384, past/delta stopping, progress cancel,
// non-finite revert, callback exception cleanup, and invalid-parameter checks.
#include "lbfgs/lbfgs.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

void fnvByte(uint64_t& h, uint8_t b) { h ^= b; h *= kFnvPrime; }
void fnvInt(uint64_t& h, int64_t v) {
  const uint64_t u = static_cast<uint64_t>(v);
  for (int i = 0; i < 8; ++i) fnvByte(h, static_cast<uint8_t>((u >> (i * 8)) & 0xff));
}
void fnvDoubleBits(uint64_t& h, double d) {
  uint64_t u = 0;
  std::memcpy(&u, &d, 8);
  fnvInt(h, static_cast<int64_t>(u));
}

// The digest below is only useful next to a second build's digest. On its own it accepts any
// result, so every case is also held to what its objective says the answer is.
int gChecks = 0;
void check(bool ok, const char* what) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
  }
}

void hashResult(uint64_t& h, int ret, double fx, const lbfgsfloatval_t* x, int n) {
  fnvInt(h, ret);
  fnvDoubleBits(h, fx);
  for (int i = 0; i < n; ++i) fnvDoubleBits(h, x[i]);
}

lbfgsfloatval_t evalRosenbrock(void*, const lbfgsfloatval_t* x, lbfgsfloatval_t* g, int n, lbfgsfloatval_t) {
  lbfgsfloatval_t fx = 0.0;
  for (int i = 0; i < n; i += 2) {
    const lbfgsfloatval_t t1 = 1.0 - x[i];
    const lbfgsfloatval_t t2 = 10.0 * (x[i + 1] - x[i] * x[i]);
    g[i + 1] = 20.0 * t2;
    g[i] = -2.0 * (x[i] * g[i + 1] + t1);
    fx += t1 * t1 + t2 * t2;
  }
  return fx;
}

lbfgsfloatval_t evalQuad(void*, const lbfgsfloatval_t* x, lbfgsfloatval_t* g, int n, lbfgsfloatval_t) {
  lbfgsfloatval_t fx = 0.0;
  for (int i = 0; i < n; ++i) {
    const double w = 1.0 + static_cast<double>(i & 15) * 0.25;
    const double target = static_cast<double>((i % 7) - 3) * 0.5;
    const double d = x[i] - target;
    fx += 0.5 * w * d * d;
    g[i] = w * d;
  }
  return fx;
}

lbfgsfloatval_t evalCoupled(void*, const lbfgsfloatval_t* x, lbfgsfloatval_t* g, int n, lbfgsfloatval_t) {
  lbfgsfloatval_t fx = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = x[i] - 0.5;
    const double s = std::sin(x[i]);
    const double c = std::cos(x[i]);
    fx += d * d + 0.1 * (1.0 - c);
    g[i] = 2.0 * d + 0.1 * s;
  }
  for (int i = 0; i + 1 < n; ++i) {
    const double diff = x[i + 1] - x[i];
    fx += 0.05 * diff * diff;
    const double gd = 0.1 * diff;
    g[i] -= gd;
    g[i + 1] += gd;
  }
  return fx;
}

// evalQuad is separable, so its minimiser is known coordinate by coordinate.
double quadWeight(int i) { return 1.0 + static_cast<double>(i & 15) * 0.25; }
double quadTarget(int i) { return static_cast<double>((i % 7) - 3) * 0.5; }
// With c * |x_i| added on [start, end) the minimiser is the soft threshold of the target.
double quadOwlTarget(int i, double c, int start, int end) {
  const double t = quadTarget(i);
  if (i < start || i >= end) return t;
  const double shrink = std::fabs(t) - c / quadWeight(i);
  return shrink <= 0.0 ? 0.0 : (t < 0.0 ? -shrink : shrink);
}

struct Run {
  int ret = 0;
  double fx = 0.0;
  std::vector<double> x0, x;
};

double maxAbsDiff(const std::vector<double>& x, double (*want)(int)) {
  double worst = 0.0;
  for (size_t i = 0; i < x.size(); ++i) {
    const double d = std::fabs(x[i] - want(static_cast<int>(i)));
    if (!(d <= worst)) worst = d;  // a NaN is the worst
  }
  return worst;
}
double rosenTarget(int) { return 1.0; }

// fx as the objective itself gives it at the returned x, plus the L1 term lbfgs adds for OWL-QN.
double objectiveAt(lbfgs_evaluate_t ev, const std::vector<double>& x, double owlC = 0.0,
                   int owStart = 0, int owEnd = -1) {
  const int n = static_cast<int>(x.size());
  std::vector<double> g(x.size());
  double fx = ev(nullptr, x.data(), g.data(), n, 0.0);
  if (owlC > 0.0) {
    double l1 = 0.0;
    for (int i = owStart; i < (owEnd < 0 ? n : owEnd); ++i) l1 += std::fabs(x[static_cast<size_t>(i)]);
    fx += owlC * l1;
  }
  return fx;
}
bool closeRel(double a, double b, double tol) {
  const double scale = std::fabs(b) < 1.0 ? 1.0 : std::fabs(b);
  return std::fabs(a - b) <= tol * scale;
}
// |g| / max(1, |x|) at x, the quantity lbfgs's own convergence test reads.
double gradientRatio(lbfgs_evaluate_t ev, const std::vector<double>& x) {
  const int n = static_cast<int>(x.size());
  std::vector<double> g(x.size());
  (void)ev(nullptr, x.data(), g.data(), n, 0.0);
  double gg = 0.0, xx = 0.0;
  for (int i = 0; i < n; ++i) { gg += g[static_cast<size_t>(i)] * g[static_cast<size_t>(i)]; xx += x[static_cast<size_t>(i)] * x[static_cast<size_t>(i)]; }
  const double xn = std::sqrt(xx) < 1.0 ? 1.0 : std::sqrt(xx);
  return std::sqrt(gg) / xn;
}

struct ThrowCtx { int calls = 0; };
lbfgsfloatval_t evalThrow(void* inst, const lbfgsfloatval_t* x, lbfgsfloatval_t* g, int n, lbfgsfloatval_t) {
  auto* ctx = static_cast<ThrowCtx*>(inst);
  if (++ctx->calls == 3) throw std::runtime_error("boom");
  return evalQuad(nullptr, x, g, n, 0.0);
}

struct NanCtx { int calls = 0; };
lbfgsfloatval_t evalNan(void* inst, const lbfgsfloatval_t* x, lbfgsfloatval_t* g, int n, lbfgsfloatval_t) {
  auto* ctx = static_cast<NanCtx*>(inst);
  if (++ctx->calls == 2) return std::numeric_limits<double>::quiet_NaN();
  return evalQuad(nullptr, x, g, n, 0.0);
}

// Non-finite from the second call on, so no line-search trial can succeed.
lbfgsfloatval_t evalNanAfterFirst(void* inst, const lbfgsfloatval_t* x, lbfgsfloatval_t* g, int n, lbfgsfloatval_t) {
  auto* ctx = static_cast<NanCtx*>(inst);
  if (++ctx->calls >= 2) return std::numeric_limits<double>::quiet_NaN();
  return evalQuad(nullptr, x, g, n, 0.0);
}

int progressCancel(void*, const lbfgsfloatval_t*, const lbfgsfloatval_t*, lbfgsfloatval_t,
                   lbfgsfloatval_t, lbfgsfloatval_t, lbfgsfloatval_t, int, int k, int) {
  return (k >= 5) ? 1 : 0;
}

Run runCase(uint64_t& h, int n, int m, int linesearch, lbfgs_evaluate_t ev, double initVal,
             int maxIter = 80, int past = 0, double delta = 0.0, double owlC = 0.0,
             int owStart = 0, int owEnd = -1, lbfgs_progress_t prog = nullptr) {
  lbfgsfloatval_t* x = lbfgs_malloc(n);
  for (int i = 0; i < n; ++i) x[i] = (i % 2 == 0) ? initVal : -initVal * 0.5;
  if (owlC > 0.0) {
    for (int i = 0; i < n; i += 4) x[i] = 0.0;  // exercise zero-coord orthant branch
  }
  lbfgs_parameter_t p;
  lbfgs_parameter_init(&p);
  p.m = m;
  p.linesearch = linesearch;
  p.max_iterations = maxIter;
  p.past = past;
  p.delta = delta;
  p.orthantwise_c = owlC;
  p.orthantwise_start = owStart;
  p.orthantwise_end = owEnd;
  Run run;
  run.x0.assign(x, x + n);
  lbfgsfloatval_t fx = 0.0;
  const int ret = lbfgs(n, x, &fx, ev, prog, nullptr, &p);
  hashResult(h, ret, fx, x, n);
  run.ret = ret;
  run.fx = fx;
  run.x.assign(x, x + n);
  lbfgs_free(x);
  // Whatever the status, the reported fx is the objective at the returned x, and it went down.
  const double start = objectiveAt(ev, run.x0, owlC, owStart, owEnd);
  check(closeRel(fx, objectiveAt(ev, run.x, owlC, owStart, owEnd), 1e-9), "fx is the objective at the returned x");
  check(fx < start, "the objective decreased");
  return run;
}

template <class Fn>
double timeMs(Fn&& fn, int iters) {
  fn();  // warmup
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t sink = 0;
  for (int i = 0; i < iters; ++i) sink += fn();
  const auto t1 = std::chrono::steady_clock::now();
  if (sink == 0xdeadbeefULL) std::cerr << sink;
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
  uint64_t h = kFnvOffset;

  // 1. More-Thuente across sizes (incl. 4K-aliased n=4096) and m=1, 6, 12.
  {
    Run r = runCase(h, 2, 6, LBFGS_LINESEARCH_MORETHUENTE, evalRosenbrock, -1.2, 200);
    check(r.ret == LBFGS_SUCCESS, "Rosenbrock n=2 converges");
    check(maxAbsDiff(r.x, rosenTarget) < 1e-3 && r.fx < 1e-8, "Rosenbrock n=2 ends at (1, 1)");
    r = runCase(h, 100, 6, LBFGS_LINESEARCH_MORETHUENTE, evalRosenbrock, -1.2, 100);
    check(r.ret == LBFGS_SUCCESS, "Rosenbrock n=100 converges");
    check(maxAbsDiff(r.x, rosenTarget) < 1e-3 && r.fx < 1e-8, "Rosenbrock n=100 ends at all ones");
    r = runCase(h, 1024, 1, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 3.0, 40);
    check(r.ret == LBFGS_SUCCESS, "quadratic n=1024 m=1 converges");
    check(maxAbsDiff(r.x, quadTarget) < 1e-3 && r.fx < 1e-5, "quadratic n=1024 m=1 ends at its targets");
    r = runCase(h, 4096, 6, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 2.5, 40);
    check(r.ret == LBFGS_SUCCESS, "quadratic n=4096 converges");
    check(maxAbsDiff(r.x, quadTarget) < 1e-3 && r.fx < 1e-5, "quadratic n=4096 ends at its targets");
    r = runCase(h, 512, 12, LBFGS_LINESEARCH_MORETHUENTE, evalCoupled, 1.5, 40);
    check(r.ret == LBFGS_SUCCESS, "coupled n=512 m=12 converges");
    check(gradientRatio(evalCoupled, r.x) <= 1e-4, "coupled n=512 ends where its gradient vanishes");
    r = runCase(h, 256, 6, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 2.0, 200, 5, 1e-6);
    check(r.ret == LBFGS_SUCCESS || r.ret == LBFGS_STOP, "quadratic n=256 past=5 converges or stops");
    check(maxAbsDiff(r.x, quadTarget) < 1e-3 && r.fx < 1e-5, "quadratic n=256 past=5 ends at its targets");
  }

  // 2. Backtracking variants.
  {
    Run r = runCase(h, 128, 6, LBFGS_LINESEARCH_BACKTRACKING_ARMIJO, evalQuad, 2.0, 50);
    check(r.ret == LBFGS_SUCCESS, "Armijo quadratic converges");
    check(maxAbsDiff(r.x, quadTarget) < 1e-3 && r.fx < 1e-5, "Armijo quadratic ends at its targets");
    r = runCase(h, 128, 6, LBFGS_LINESEARCH_BACKTRACKING_WOLFE, evalRosenbrock, -1.2, 60);
    check(r.ret == LBFGS_SUCCESS, "Wolfe Rosenbrock converges");
    check(maxAbsDiff(r.x, rosenTarget) < 1e-3 && r.fx < 1e-8, "Wolfe Rosenbrock ends at all ones");
    r = runCase(h, 128, 6, LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE, evalRosenbrock, -1.2, 60);
    check(r.ret == LBFGS_SUCCESS, "strong Wolfe Rosenbrock converges");
    check(maxAbsDiff(r.x, rosenTarget) < 1e-3 && r.fx < 1e-8, "strong Wolfe Rosenbrock ends at all ones");
  }

  // 3. OWL-QN (full and partial range).
  {
    Run r = runCase(h, 256, 6, LBFGS_LINESEARCH_BACKTRACKING, evalQuad, 1.5, 40, 0, 0.0, 0.5, 0, -1);
    check(r.ret == LBFGS_SUCCESS, "OWL-QN full range converges");
    double worst = 0.0;
    int zeros = 0;
    for (int i = 0; i < 256; ++i) {
      const double want = quadOwlTarget(i, 0.5, 0, 256);
      worst = std::max(worst, std::fabs(r.x[static_cast<size_t>(i)] - want));
      if (want == 0.0 && quadTarget(i) != 0.0) {
        ++zeros;
        check(r.x[static_cast<size_t>(i)] == 0.0, "OWL-QN full range holds a shrunk coordinate at exactly zero");
      }
    }
    check(worst < 1e-3, "OWL-QN full range ends at the soft-thresholded targets");
    check(zeros > 0, "OWL-QN full range has a target the penalty shrinks to zero");
    r = runCase(h, 256, 6, LBFGS_LINESEARCH_BACKTRACKING, evalQuad, 1.5, 40, 0, 0.0, 0.75, 32, 192);
    check(r.ret == LBFGS_SUCCESS, "OWL-QN partial range converges");
    worst = 0.0;
    double outside = 0.0;
    for (int i = 0; i < 256; ++i) {
      worst = std::max(worst, std::fabs(r.x[static_cast<size_t>(i)] - quadOwlTarget(i, 0.75, 32, 192)));
      if (i < 32 || i >= 192) outside = std::max(outside, std::fabs(r.x[static_cast<size_t>(i)] - quadTarget(i)));
    }
    check(worst < 1e-3, "OWL-QN partial range ends at the soft-thresholded targets");
    check(outside < 1e-3, "OWL-QN partial range leaves coordinates outside [32, 192) unpenalised");
  }

  // 4. Progress cancel, already minimized, non-finite revert, callback exception cleanup.
  {
    const Run r = runCase(h, 64, 6, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 2.0, 80, 0, 0.0, 0.0, 0, -1, progressCancel);
    check(r.ret == 1, "a non-zero progress return is lbfgs's status");
    check(maxAbsDiff(r.x, quadTarget) > 1e-3, "the cancelled run stopped short of the minimum");
  }
  {
    const int n = 32;
    lbfgsfloatval_t* x = lbfgs_malloc(n);
    for (int i = 0; i < n; ++i) x[i] = static_cast<double>((i % 7) - 3) * 0.5;
    lbfgsfloatval_t fx = 0.0;
    const int ret = lbfgs(n, x, &fx, evalQuad, nullptr, nullptr, nullptr);
    hashResult(h, ret, fx, x, n);
    check(ret == LBFGS_ALREADY_MINIMIZED, "a start at the minimum is LBFGS_ALREADY_MINIMIZED");
    check(fx == 0.0, "a start at the minimum reports fx == 0");
    for (int i = 0; i < n; ++i) check(x[i] == quadTarget(i), "a start at the minimum is not moved");
    lbfgs_free(x);
  }
  {
    const int n = 32;
    lbfgsfloatval_t* x = lbfgs_malloc(n);
    for (int i = 0; i < n; ++i) x[i] = 2.0;
    lbfgs_parameter_t p; lbfgs_parameter_init(&p);
    p.linesearch = LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE;
    p.max_linesearch = 4;
    NanCtx ctx;
    lbfgsfloatval_t fx = 0.0;
    const int ret = lbfgs(n, x, &fx, evalNan, nullptr, &ctx, &p);
    hashResult(h, ret, fx, x, n);
    // One NaN trial is stepped back from; the run goes on to the minimum.
    check(ctx.calls > 2, "the NaN evaluation was reached and passed");
    check(ret == LBFGS_SUCCESS && std::isfinite(fx), "one NaN trial does not end the run");
    for (int i = 0; i < n; ++i) check(std::fabs(x[i] - quadTarget(i)) < 1e-3, "one NaN trial still ends at the targets");
    lbfgs_free(x);
  }
  // Every trial NaN: the line search fails and x is the previous point again. Not hashed.
  {
    const int n = 32;
    lbfgsfloatval_t* x = lbfgs_malloc(n);
    for (int i = 0; i < n; ++i) x[i] = 2.0;
    lbfgs_parameter_t p; lbfgs_parameter_init(&p);
    p.linesearch = LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE;
    p.max_linesearch = 4;
    NanCtx ctx;
    lbfgsfloatval_t fx = 0.0;
    const int ret = lbfgs(n, x, &fx, evalNanAfterFirst, nullptr, &ctx, &p);
    check(ret < 0, "a line search with no finite trial is an error status");
    check(ctx.calls >= 2, "the non-finite trials were evaluated");
    for (int i = 0; i < n; ++i) check(x[i] == 2.0, "a failed line search reverts x to the previous point");
    lbfgs_free(x);
  }
  // past/delta: an objective with a non-zero minimum, so the relative change falls under delta
  // while the gradient test (epsilon = 0) can never end the run. Not hashed.
  {
    const int n = 512;
    lbfgsfloatval_t* x = lbfgs_malloc(n);
    for (int i = 0; i < n; ++i) x[i] = (i % 2 == 0) ? 1.5 : -0.75;
    lbfgs_parameter_t p; lbfgs_parameter_init(&p);
    p.epsilon = 0.0;
    p.past = 3;
    p.delta = 1e-4;
    p.max_iterations = 200;
    lbfgsfloatval_t fx = 0.0;
    const int ret = lbfgs(n, x, &fx, evalCoupled, nullptr, nullptr, &p);
    check(ret == LBFGS_STOP, "past/delta ends the run with LBFGS_STOP");
    check(gradientRatio(evalCoupled, std::vector<double>(x, x + n)) < 1e-1, "past/delta stopped near the minimum");
    lbfgs_free(x);
  }
  {
    const int n = 64;
    lbfgsfloatval_t* x = lbfgs_malloc(n);
    for (int i = 0; i < n; ++i) x[i] = 2.0;
    ThrowCtx ctx;
    lbfgsfloatval_t fx = 0.0;
    bool threw = false;
    try {
      (void)lbfgs(n, x, &fx, evalThrow, nullptr, &ctx, nullptr);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    fnvInt(h, threw ? 1 : 0);
    check(threw, "an exception from the evaluator reaches the caller");
    check(ctx.calls == 3, "the evaluator threw on its third call");
    lbfgs_free(x);
  }
  // Invalid parameter codes.
  {
    lbfgsfloatval_t dummy = 0.0, fx = 0.0;
    lbfgs_parameter_t p; lbfgs_parameter_init(&p);
    int ret = lbfgs(0, &dummy, &fx, evalQuad, nullptr, nullptr, &p);
    fnvInt(h, ret);
    check(ret == LBFGSERR_INVALID_N, "n = 0 is LBFGSERR_INVALID_N");
    p.epsilon = -1.0;
    ret = lbfgs(1, &dummy, &fx, evalQuad, nullptr, nullptr, &p);
    fnvInt(h, ret);
    check(ret == LBFGSERR_INVALID_EPSILON, "a negative epsilon is LBFGSERR_INVALID_EPSILON");
    lbfgs_parameter_init(&p); p.orthantwise_c = 1.0; p.linesearch = LBFGS_LINESEARCH_MORETHUENTE;
    ret = lbfgs(1, &dummy, &fx, evalQuad, nullptr, nullptr, &p);
    fnvInt(h, ret);
    check(ret == LBFGSERR_INVALID_LINESEARCH, "OWL-QN with More-Thuente is LBFGSERR_INVALID_LINESEARCH");
    check(dummy == 0.0, "a refused call leaves x alone");
  }

  if (!bench) {
    std::printf("lbfgs_perf_parity_test: OK (%d checks) h=%016llx\n", gChecks,
                static_cast<unsigned long long>(h));
    return 0;
  }

  auto benchRun = [](int n, int m, int ls, lbfgs_evaluate_t ev, int maxIter, double owlC, int iters) -> double {
    lbfgsfloatval_t* x = lbfgs_malloc(n);
    lbfgs_parameter_t p;
    lbfgs_parameter_init(&p);
    p.m = m;
    p.linesearch = ls;
    p.max_iterations = maxIter;
    p.epsilon = 1e-12;
    p.orthantwise_c = owlC;
    const double ms = timeMs([&]() -> uint64_t {
      for (int i = 0; i < n; ++i) x[i] = (i % 2 == 0) ? -1.2 : 1.0;
      lbfgsfloatval_t fx = 0.0;
      const int ret = lbfgs(n, x, &fx, ev, nullptr, nullptr, &p);
      uint64_t bits = 0;
      std::memcpy(&bits, &fx, 8);
      return bits ^ static_cast<uint64_t>(ret);
    }, iters);
    lbfgs_free(x);
    return ms;
  };

  auto show = [](const char* label, double ms) { std::printf("%-30s %8.3f ms\n", label, ms); };
  show("mt_quad_4096_m6_12x",   benchRun(4096, 6, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 80, 0.0, 12));
  show("mt_quad_16384_m8_4x",   benchRun(16384, 8, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 60, 0.0, 4));
  show("sw_rosen_8192_m6_6x",   benchRun(8192, 6, LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE, evalRosenbrock, 60, 0.0, 6));
  show("owlqn_quad_8192_m6_4x", benchRun(8192, 6, LBFGS_LINESEARCH_BACKTRACKING, evalQuad, 60, 0.5, 4));
  show("mt_small_n96_m6_400x",  benchRun(96, 6, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 60, 0.0, 400));
  show("mt_m1_4096_12x",        benchRun(4096, 1, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 80, 0.0, 12));
  return 0;
}
