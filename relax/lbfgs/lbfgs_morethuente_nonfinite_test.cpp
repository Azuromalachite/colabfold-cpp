// Standalone regression test for More-Thuente and OWL-QN non-finite (+Inf / NaN) line-search guards.
// Build:
//   g++ -std=c++17 -O2 -Wall -Wextra -Irelax/lbfgs relax/lbfgs/lbfgs.cpp relax/lbfgs/lbfgs_morethuente_nonfinite_test.cpp -lm -o /tmp/lbfgs_mt_test && /tmp/lbfgs_mt_test
#include "lbfgs.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>

namespace {

struct BarrierCtx {
  bool sawNaN = false;
  double maxStepSeen = 0.0;
  bool useInf = true;
};

// Smooth 1D quadratic (x - 0.3)^2 for x < 0.75; barrier (+Inf or NaN) for x >= 0.75.
// Starting at x0 = 0.0 with g0 = -0.6, initial trial step stp = 1.0 lands at x = 1.0 (in barrier).
lbfgsfloatval_t evalBarrier(void* inst, const lbfgsfloatval_t* x, lbfgsfloatval_t* g, int n, lbfgsfloatval_t step) {
  auto* ctx = static_cast<BarrierCtx*>(inst);
  if (step > ctx->maxStepSeen) ctx->maxStepSeen = step;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(x[i])) ctx->sawNaN = true;
  }
  if (!std::isfinite(x[0])) {
    g[0] = std::numeric_limits<double>::quiet_NaN();
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (x[0] >= 0.75) {
    const double bad = ctx->useInf ? std::numeric_limits<double>::infinity()
                                   : std::numeric_limits<double>::quiet_NaN();
    g[0] = bad;
    return bad;
  }
  const double d = x[0] - 0.3;
  g[0] = 2.0 * d;
  return d * d;
}

lbfgsfloatval_t evalAlwaysNaN(void*, const lbfgsfloatval_t*, lbfgsfloatval_t* g, int n, lbfgsfloatval_t step) {
  if (step == 0.0) {
    for (int i = 0; i < n; ++i) g[i] = -1.0;
    return 1.0;
  }
  for (int i = 0; i < n; ++i) g[i] = std::numeric_limits<double>::quiet_NaN();
  return std::numeric_limits<double>::quiet_NaN();
}

// Smooth objective 0.5*(x+2)^2 with finite f everywhere, but g(0) = NaN.
// Under OWL-QN (c=1, x0=1), the first projected trial hits x=0 with lower finite f but NaN g.
lbfgsfloatval_t evalOwlqnNaNAtZero(void*, const lbfgsfloatval_t* x, lbfgsfloatval_t* g, int n, lbfgsfloatval_t) {
  double f = 0.0;
  for (int i = 0; i < n; ++i) {
    const double u = x[i] + 2.0;
    f += 0.5 * u * u;
    g[i] = (x[i] == 0.0) ? std::numeric_limits<double>::quiet_NaN() : u;
  }
  return f;
}

}  // namespace

int main() {
  // 1. Default More-Thuente with +Inf barrier: must NEVER inject x = NaN and must converge to x = 0.3.
  {
    BarrierCtx ctx;
    ctx.useInf = true;
    lbfgs_parameter_t p;
    lbfgs_parameter_init(&p);
    assert(p.linesearch == LBFGS_LINESEARCH_MORETHUENTE);
    double x[1] = {0.0};
    double fx = 0.0;
    const int rc = lbfgs(1, x, &fx, evalBarrier, nullptr, &ctx, &p);
    assert(!ctx.sawNaN);
    assert(rc == LBFGS_SUCCESS || rc == LBFGS_ALREADY_MINIMIZED);
    assert(std::fabs(x[0] - 0.3) < 1e-4);
  }

  // 2. Default More-Thuente with NaN barrier: must shrink step (< 1.0, never expand to 5.0) and converge.
  {
    BarrierCtx ctx;
    ctx.useInf = false;
    lbfgs_parameter_t p;
    lbfgs_parameter_init(&p);
    double x[1] = {0.0};
    double fx = 0.0;
    const int rc = lbfgs(1, x, &fx, evalBarrier, nullptr, &ctx, &p);
    assert(!ctx.sawNaN);
    assert(ctx.maxStepSeen <= 1.0 + 1e-12);
    assert(rc == LBFGS_SUCCESS || rc == LBFGS_ALREADY_MINIMIZED);
    assert(std::fabs(x[0] - 0.3) < 1e-4);
  }

  // 3. Default More-Thuente with always-NaN trials: must return LBFGSERR_UNKNOWNERROR and keep finite x.
  {
    lbfgs_parameter_t p;
    lbfgs_parameter_init(&p);
    double x[1] = {0.25};
    double fx = 0.0;
    const int rc = lbfgs(1, x, &fx, evalAlwaysNaN, nullptr, nullptr, &p);
    assert(rc == LBFGSERR_UNKNOWNERROR);
    assert(std::isfinite(x[0]) && std::fabs(x[0] - 0.25) < 1e-12);
  }

  // 4. OWL-QN backtracking with always-NaN trials: must return LBFGSERR_UNKNOWNERROR and keep finite x.
  {
    lbfgs_parameter_t p;
    lbfgs_parameter_init(&p);
    p.orthantwise_c = 0.1;
    p.linesearch = LBFGS_LINESEARCH_BACKTRACKING;
    double x[1] = {0.25};
    double fx = 0.0;
    const int rc = lbfgs(1, x, &fx, evalAlwaysNaN, nullptr, nullptr, &p);
    assert(rc == LBFGSERR_UNKNOWNERROR);
    assert(std::isfinite(x[0]) && std::fabs(x[0] - 0.25) < 1e-12);
  }

  // 5. OWL-QN finite lower objective with NaN raw gradient at projected zero (x0=1, c=1):
  //    must reject the x=0 trial (never falsely converge with pg=0 at NaN gradient).
  {
    lbfgs_parameter_t p;
    lbfgs_parameter_init(&p);
    p.orthantwise_c = 1.0;
    p.linesearch = LBFGS_LINESEARCH_BACKTRACKING;
    double x[1] = {1.0};
    double fx = 0.0;
    const int rc = lbfgs(1, x, &fx, evalOwlqnNaNAtZero, nullptr, nullptr, &p);
    assert(rc != LBFGS_SUCCESS && rc != LBFGS_ALREADY_MINIMIZED);
    assert(std::isfinite(x[0]) && x[0] > 0.0);
  }

  // 6. OWL-QN starting directly at x0=0 with NaN gradient: initial pseudo-gradient must
  //    preserve NaN so lbfgs returns LBFGSERR_UNKNOWNERROR rather than LBFGS_ALREADY_MINIMIZED.
  {
    lbfgs_parameter_t p;
    lbfgs_parameter_init(&p);
    p.orthantwise_c = 1.0;
    p.linesearch = LBFGS_LINESEARCH_BACKTRACKING;
    double x[1] = {0.0};
    double fx = 0.0;
    const int rc = lbfgs(1, x, &fx, evalOwlqnNaNAtZero, nullptr, nullptr, &p);
    assert(rc == LBFGSERR_UNKNOWNERROR);
  }

  std::printf("PASS lbfgs_morethuente_nonfinite_test\n");
  return 0;
}
