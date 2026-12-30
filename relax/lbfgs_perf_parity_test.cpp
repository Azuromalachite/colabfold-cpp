// Standalone bit-exact (0-ULP) parity + benchmark suite for relax/lbfgs/lbfgs.cpp (W103).
// Covers More-Thuente, Backtracking (Armijo/Wolfe/Strong Wolfe), OWL-QN (partial range),
// m=1/6/12, 4K-aliased n=4096/8192/16384, past/delta stopping, progress cancel,
// non-finite revert, callback exception cleanup, and invalid-parameter checks.
#include "lbfgs/lbfgs.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

int progressCancel(void*, const lbfgsfloatval_t*, const lbfgsfloatval_t*, lbfgsfloatval_t,
                   lbfgsfloatval_t, lbfgsfloatval_t, lbfgsfloatval_t, int, int k, int) {
  return (k >= 5) ? 1 : 0;
}

void runCase(uint64_t& h, int n, int m, int linesearch, lbfgs_evaluate_t ev, double initVal,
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
  lbfgsfloatval_t fx = 0.0;
  const int ret = lbfgs(n, x, &fx, ev, prog, nullptr, &p);
  hashResult(h, ret, fx, x, n);
  lbfgs_free(x);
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
  runCase(h, 2, 6, LBFGS_LINESEARCH_MORETHUENTE, evalRosenbrock, -1.2, 200);
  runCase(h, 100, 6, LBFGS_LINESEARCH_MORETHUENTE, evalRosenbrock, -1.2, 100);
  runCase(h, 1024, 1, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 3.0, 40);
  runCase(h, 4096, 6, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 2.5, 40);
  runCase(h, 512, 12, LBFGS_LINESEARCH_MORETHUENTE, evalCoupled, 1.5, 40);
  runCase(h, 256, 6, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 2.0, 200, 5, 1e-6);

  // 2. Backtracking variants.
  runCase(h, 128, 6, LBFGS_LINESEARCH_BACKTRACKING_ARMIJO, evalQuad, 2.0, 50);
  runCase(h, 128, 6, LBFGS_LINESEARCH_BACKTRACKING_WOLFE, evalRosenbrock, -1.2, 60);
  runCase(h, 128, 6, LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE, evalRosenbrock, -1.2, 60);

  // 3. OWL-QN (full and partial range).
  runCase(h, 256, 6, LBFGS_LINESEARCH_BACKTRACKING, evalQuad, 1.5, 40, 0, 0.0, 0.5, 0, -1);
  runCase(h, 256, 6, LBFGS_LINESEARCH_BACKTRACKING, evalQuad, 1.5, 40, 0, 0.0, 0.75, 32, 192);

  // 4. Progress cancel, already minimized, non-finite revert, callback exception cleanup.
  runCase(h, 64, 6, LBFGS_LINESEARCH_MORETHUENTE, evalQuad, 2.0, 80, 0, 0.0, 0.0, 0, -1, progressCancel);
  {
    const int n = 32;
    lbfgsfloatval_t* x = lbfgs_malloc(n);
    for (int i = 0; i < n; ++i) x[i] = static_cast<double>((i % 7) - 3) * 0.5;
    lbfgsfloatval_t fx = 0.0;
    const int ret = lbfgs(n, x, &fx, evalQuad, nullptr, nullptr, nullptr);
    hashResult(h, ret, fx, x, n);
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
    lbfgs_free(x);
  }
  // Invalid parameter codes.
  {
    lbfgsfloatval_t dummy = 0.0, fx = 0.0;
    lbfgs_parameter_t p; lbfgs_parameter_init(&p);
    fnvInt(h, lbfgs(0, &dummy, &fx, evalQuad, nullptr, nullptr, &p));
    p.epsilon = -1.0;
    fnvInt(h, lbfgs(1, &dummy, &fx, evalQuad, nullptr, nullptr, &p));
    lbfgs_parameter_init(&p); p.orthantwise_c = 1.0; p.linesearch = LBFGS_LINESEARCH_MORETHUENTE;
    fnvInt(h, lbfgs(1, &dummy, &fx, evalQuad, nullptr, nullptr, &p));
  }

  if (!bench) {
    std::printf("lbfgs_perf_parity_test: OK h=%016llx\n",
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
