// Regression test for rfd4p/src/schedule.h bounds, SIGBUS/UB, coupled partial_t, and partialSchedule validation.
// c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -I. \
//   rfd4p/featurise/schedule_bounds_and_partial_t_test.cpp -o /tmp/sch_bounds && /tmp/sch_bounds
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include "rfd4p/src/schedule.h"

static int runInChild(const std::function<void()>& fn) {
  std::fflush(stdout);
  std::fflush(stderr);
  pid_t pid = fork();
  if (pid == 0) {
    fn();
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  if (WIFSIGNALED(status)) return -WTERMSIG(status);
  return WIFEXITED(status) ? WEXITSTATUS(status) : -999;
}

static void expectExit1(const char* label, const std::function<void()>& fn) {
  const int rc = runInChild(fn);
  if (rc != 1) {
    std::fprintf(stderr, "FAIL [%s]: expected clean exit(1), got %d\n", label, rc);
    std::exit(1);
  }
}

int main() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. linspace / baseSchedule / baseScheduleFull / noiseSchedule bounds & signed-overflow UB guards.
  expectExit1("linspace(-5)", [] { (void)rfd4p::linspace(0.0, 1.0, -5); });
  expectExit1("baseSchedule(log,-1)", [] { (void)rfd4p::baseSchedule("log", -1, 2.0); });
  expectExit1("baseScheduleFull(log,-1)", [] { (void)rfd4p::baseScheduleFull("log", -1, 2.0); });
  expectExit1("baseSchedule(uniform,0)", [] { (void)rfd4p::baseSchedule("uniform", 0, 2.0); });
  expectExit1("baseSchedule(uniform,-2)", [] { (void)rfd4p::baseSchedule("uniform", -2, 2.0); });
  expectExit1("baseSchedule(uniform,INT_MAX)", [] { (void)rfd4p::baseSchedule("uniform", INT_MAX, 2.0); });
  expectExit1("baseScheduleFull(uniform,INT_MAX)", [] { (void)rfd4p::baseScheduleFull("uniform", INT_MAX, 2.0); });
  expectExit1("baseSchedule(power,p=0)", [] { (void)rfd4p::baseSchedule("power", 10, 0.0); });
  expectExit1("baseScheduleFull(power,p=-1)", [] { (void)rfd4p::baseScheduleFull("power", 10, -1.0); });
  expectExit1("baseSchedule(log,p=NaN)", [&] { (void)rfd4p::baseSchedule("log", 10, nan); });
  expectExit1("noiseSchedule(empty)", [] {
    auto cfg = rfd4p::defaultSampler();
    (void)rfd4p::noiseSchedule({}, cfg.m[0].gt, cfg.m[0].step);
  });
  expectExit1("noiseSchedule(len=1)", [] {
    auto cfg = rfd4p::defaultSampler();
    (void)rfd4p::noiseSchedule({0.5}, cfg.m[0].gt, cfg.m[0].step);
  });

  // 2. resolvePartialT(couple=true) must refuse negative, -Inf, >=1, and NaN reference times.
  for (double bad : {-5.0, -0.01, -inf, 1.0, 1.5, inf}) {
    expectExit1("resolvePartialT(couple,badBb)", [bad] {
      rfd4p::PartialRequest r;
      r.couple = true;
      r.tBackbone = (float)bad;
      (void)rfd4p::resolvePartialT(r, 100);
    });
    expectExit1("resolvePartialT(couple,badLl)", [bad] {
      rfd4p::PartialRequest r;
      r.couple = true;
      r.tLatent = (float)bad;
      (void)rfd4p::resolvePartialT(r, 100);
    });
  }

  // 3. partialSchedule must refuse OOB which, invalid partialT (NaN/neg/>=1), and fullNsteps < 0.
  expectExit1("partialSchedule(which=-1)", [] { (void)rfd4p::partialSchedule(-1, 0.5, 5, 0); });
  expectExit1("partialSchedule(which=2)", [] { (void)rfd4p::partialSchedule(2, 0.5, 5, 0); });
  expectExit1("partialSchedule(fullNsteps=-1)", [] { (void)rfd4p::partialSchedule(0, 0.5, 5, -1); });
  for (double bad : {nan, -5.0, -inf, 1.0, 1.5, inf}) {
    expectExit1("partialSchedule(badT,expanded)", [bad] { (void)rfd4p::partialSchedule(0, bad, 5, 0); });
    expectExit1("partialSchedule(badT,full)", [bad] { (void)rfd4p::partialSchedule(0, bad, 5, 10); });
  }

  // 4. Valid coupled resolvePartialT and valid partialSchedule still work cleanly.
  {
    rfd4p::PartialRequest r;
    r.couple = true;
    r.tBackbone = 0.5f;
    const auto p = rfd4p::resolvePartialT(r, 100);
    assert(p.set && p.bbCa >= 0.49f && p.bbCa < 1.0f && p.localLatents >= 0.0f && p.localLatents < 1.0f);

    const auto s = rfd4p::partialSchedule(0, 0.5, 10, 0);
    assert(s.ts.size() == 11 && s.gt.size() == 10);
    assert(std::fabs(s.ts.back() - 1.0) < 1e-12);
  }

  std::printf("PASS schedule_bounds_and_partial_t_test\n");
  return 0;
}
