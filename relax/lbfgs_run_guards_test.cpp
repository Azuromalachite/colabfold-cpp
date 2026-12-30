// Regression test for parameter and numerical edge-case guards in relax/lbfgs_run.h:
//   1. dginit == 0.0 returns LBFGSERR_INCREASEGRADIENT instead of spinning forever when maxIterations == 0.
//   2. maxIterations < 0 fails upfront with LBFGSERR_INVALIDPARAMETERS before mutating state.
//   3. Negative xnorm or gnorm (at start or after updateTrial) returns LBFGSERR_UNKNOWNERROR.
//   4. Positive subnormal gnorm with epsilon == 0.0 where 1.0 / gnorm overflows to +Inf returns
//      LBFGSERR_UNKNOWNERROR instead of calling steepest(Inf).
#include "lbfgs_run.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <unistd.h>
#include <vector>

using namespace omm_relax;

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

struct MockOps {
  double fx = 1.0, xn = 1.0, gn = 1.0;
  double trialFx = 0.0, slope = 0.0;
  double nextX = 1.0, nextG = 0.0, dginit = -1.0, nextFx = 0.0, nextDg = 0.0;
  int startCalls = 0, steepestCalls = 0, trialCalls = 0, updateCalls = 0;
  bool idleCalled = false, reverted = false;
  double lastSteepest = 0.0;
  int maxUpdatesBeforeAbort = 64;
  bool hitLoopGuard = false;

  double start(double& x, double& g) {
    ++startCalls;
    x = xn;
    g = gn;
    return fx;
  }
  void idle() { idleCalled = true; }
  void steepest(double s) {
    ++steepestCalls;
    lastSteepest = s;
  }
  double trial(double, double& dg) {
    ++trialCalls;
    dg = slope;
    return trialFx;
  }
  double updateTrial(int, int, double& x, double& g, double& initial, double& dg) {
    ++updateCalls;
    if (updateCalls > maxUpdatesBeforeAbort) {
      hitLoopGuard = true;
      x = 1.0;
      g = NAN;
      initial = NAN;
      dg = NAN;
      return NAN;
    }
    x = nextX;
    g = nextG;
    initial = dginit;
    dg = nextDg;
    return nextFx;
  }
  void revert() { reverted = true; }
};

}  // namespace

int main() {
  alarm(5);

  // 1. maxIterations < 0 must fail upfront without calling start(), steepest(), trial(), or incrementing evaluations.
  {
    MockOps o;
    int evals = 7;
    const int rc = lbfgsRun(o, 1e-5, -1, evals);
    check(rc == LBFGSERR_INVALIDPARAMETERS, "maxIterations < 0 returns LBFGSERR_INVALIDPARAMETERS");
    check(o.idleCalled && !o.reverted, "maxIterations < 0 calls idle() without revert()");
    check(o.startCalls == 0 && o.steepestCalls == 0 && o.trialCalls == 0 && o.updateCalls == 0,
          "maxIterations < 0 does not mutate state");
    check(evals == 7, "maxIterations < 0 leaves evaluations unchanged");
  }

  // 2. Negative xnorm or gnorm at start() must return LBFGSERR_UNKNOWNERROR.
  {
    MockOps o;
    o.xn = -1.0;
    o.gn = 1.0;
    int evals = 0;
    const int rc = lbfgsRun(o, 1e-5, 10, evals);
    check(rc == LBFGSERR_UNKNOWNERROR && o.idleCalled && o.steepestCalls == 0,
          "negative xnorm at start() returns LBFGSERR_UNKNOWNERROR");
  }
  {
    MockOps o;
    o.xn = 1.0;
    o.gn = -1.0;
    int evals = 0;
    const int rc = lbfgsRun(o, 1e-5, 10, evals);
    check(rc == LBFGSERR_UNKNOWNERROR && o.idleCalled && o.steepestCalls == 0,
          "negative gnorm at start() returns LBFGSERR_UNKNOWNERROR");
  }

  // 3. Negative xnorm or gnorm after updateTrial() must revert and return LBFGSERR_UNKNOWNERROR.
  {
    MockOps o;
    o.nextX = -2.0;
    o.nextG = 0.0;
    int evals = 0;
    const int rc = lbfgsRun(o, 1e-5, 10, evals);
    check(rc == LBFGSERR_UNKNOWNERROR && o.reverted,
          "negative xnorm after updateTrial() reverts and returns LBFGSERR_UNKNOWNERROR");
  }
  {
    MockOps o;
    o.nextX = 1.0;
    o.nextG = -0.5;
    int evals = 0;
    const int rc = lbfgsRun(o, 1e-5, 10, evals);
    check(rc == LBFGSERR_UNKNOWNERROR && o.reverted,
          "negative gnorm after updateTrial() reverts and returns LBFGSERR_UNKNOWNERROR");
  }

  // 4. Positive subnormal gnorm with epsilon == 0.0 overflows 1.0 / gnorm to +Inf -> must fail before steepest().
  {
    MockOps o;
    o.xn = 1.0;
    o.gn = std::numeric_limits<double>::denorm_min();
    int evals = 0;
    const int rc = lbfgsRun(o, 0.0, 10, evals);
    check(rc == LBFGSERR_UNKNOWNERROR && o.idleCalled && o.steepestCalls == 0,
          "subnormal gnorm overflowing 1.0/gnorm fails cleanly before steepest()");
  }

  // 5. dginit == 0.0 with maxIterations == 0 must return LBFGSERR_INCREASEGRADIENT instead of looping forever.
  {
    MockOps o;
    o.nextX = 1.0;
    o.nextG = 1.0;
    o.dginit = 0.0;
    o.nextFx = 0.0;
    o.nextDg = 0.0;
    int evals = 0;
    const int rc = lbfgsRun(o, 1e-5, 0, evals);
    check(!o.hitLoopGuard, "dginit == 0.0 must not enter unbounded iteration loop");
    check(rc == LBFGSERR_INCREASEGRADIENT && o.reverted && o.updateCalls == 1,
          "dginit == 0.0 returns LBFGSERR_INCREASEGRADIENT and reverts");
  }

  // 6. Positive controls: valid runs remain unaffected.
  {
    MockOps o;
    o.gn = 0.0;
    int evals = 0;
    check(lbfgsRun(o, 1e-5, 0, evals) == LBFGS_ALREADY_MINIMIZED && o.idleCalled,
          "positive control: already minimized");
  }
  {
    MockOps o;
    int evals = 0;
    check(lbfgsRun(o, 0.0, 0, evals) == LBFGS_SUCCESS && o.reverted && o.steepestCalls == 1 && o.lastSteepest == 1.0,
          "positive control: epsilon == 0.0 with normal gnorm converges");
  }
  {
    MockOps o;
    o.nextG = 1.0;
    int evals = 0;
    check(lbfgsRun(o, 1e-5, 1, evals) == LBFGSERR_MAXIMUMITERATION && o.reverted,
          "positive control: maxIterations == 1");
  }

  if (gFailed) {
    std::fprintf(stderr, "lbfgs_run_guards_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("lbfgs_run_guards_test: ok\n");
  return 0;
}
