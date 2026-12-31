#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "src/schedule.h"

namespace {

template <class Fn>
void expectExitsNonZero(const char* name, Fn&& fn) {
  std::fflush(stdout);
  std::fflush(stderr);
  pid_t pid = fork();
  if (pid < 0) {
    std::fprintf(stderr, "FAIL: fork failed for %s\n", name);
    std::exit(1);
  }
  if (pid == 0) {
    fn();
    _exit(0);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) {
    std::fprintf(stderr, "FAIL: waitpid failed for %s\n", name);
    std::exit(1);
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) == 0) {
    std::fprintf(stderr, "FAIL: %s did not exit non-zero (status=%d)\n", name, status);
    std::exit(1);
  }
}

}  // namespace

int main() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double pinf = std::numeric_limits<double>::infinity();

  rfd4p::StepCfg sde;
  sde.mode = "sde";

  rfd4p::GtCfg gt1;
  gt1.mode = "1/t";
  gt1.p = 1.0;
  gt1.clamp = true;
  gt1.clampVal = 5.0;

  // 1. NaN time point in non-vf_tsr mode with p == 1.0 must fail rather than bypass clamp
  expectExitsNonZero("non-vf_tsr NaN ts with p==1.0", [&] {
    auto g = rfd4p::noiseSchedule({0.1, qnan, 0.5, 1.0}, gt1, sde);
    (void)g;
  });

  // 2. NaN time point in non-vf_tsr mode with p != 1.0 must fail rather than poison all steps
  expectExitsNonZero("non-vf_tsr NaN ts with p!=1.0", [&] {
    rfd4p::GtCfg gt2 = gt1;
    gt2.p = 2.0;
    auto g = rfd4p::noiseSchedule({0.1, qnan, 0.5, 1.0}, gt2, sde);
    (void)g;
  });

  // 3. Non-finite gt.p in non-vf_tsr mode must fail
  expectExitsNonZero("non-vf_tsr NaN gt.p", [&] {
    rfd4p::GtCfg gtNan = gt1;
    gtNan.p = qnan;
    auto g = rfd4p::noiseSchedule({0.1, 0.5, 1.0}, gtNan, sde);
    (void)g;
  });
  expectExitsNonZero("non-vf_tsr +Inf gt.p", [&] {
    rfd4p::GtCfg gtInf = gt1;
    gtInf.p = pinf;
    auto g = rfd4p::noiseSchedule({0.1, 0.5, 1.0}, gtInf, sde);
    (void)g;
  });

  // 4. canSkipNoiseValidation must reject non-finite gt.p
  {
    rfd4p::ModalityCfg cfg;
    cfg.step = sde;
    cfg.gt = gt1;
    cfg.gt.p = qnan;
    rfd4p::detail::ScheduleGrid grid;
    if (rfd4p::detail::tryInitScheduleGrid(false, cfg.schedule, 10, grid)) {
      if (rfd4p::detail::canSkipNoiseValidation(grid, cfg)) {
        std::fprintf(stderr, "FAIL: canSkipNoiseValidation accepted NaN gt.p\n");
        return 1;
      }
    }
  }

  // 5. Valid finite clamped schedule still succeeds and honors clampVal
  {
    auto g = rfd4p::noiseSchedule({0.0, 0.25, 0.5, 1.0}, gt1, sde);
    if (g.size() != 3) {
      std::fprintf(stderr, "FAIL: expected 3 schedule steps\n");
      return 1;
    }
    for (double v : g) {
      if (!std::isfinite(v) || v < 0.0 || v > gt1.clampVal) {
        std::fprintf(stderr, "FAIL: invalid clamped value %g\n", v);
        return 1;
      }
    }
  }

  std::puts("PASS test_schedule_nan_clamp");
  return 0;
}
