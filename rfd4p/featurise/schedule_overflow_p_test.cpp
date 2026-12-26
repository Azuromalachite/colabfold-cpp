// Regression test: partialSchedule overflow / nsteps < 1 guards and validateSampler schedule.p <= 0 guard.
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <sys/wait.h>
#include <unistd.h>
#include "rfd4p/src/schedule.h"

static int runInChild(const std::function<void()>& fn) {
  fflush(stdout);
  fflush(stderr);
  pid_t pid = fork();
  if (pid == 0) {
    fn();
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  if (WIFSIGNALED(status)) return -WTERMSIG(status);
  return WIFEXITED(status) ? WEXITSTATUS(status) : -999;
}

int main() {
  // 1. partialSchedule with nsteps=5000, partialT=0.999999 overflows INT_MAX in pyRound(2.5e9) without bounds check.
  {
    int rc = runInChild([] {
      rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
      cfg.m[0].schedule = {"uniform", 1.0, 0, 2};
      cfg.m[0].step.mode = "vf";
      (void)rfd4p::partialSchedule(0, 0.999999, 5000, 0, cfg);
    });
    if (rc != 1) {
      std::fprintf(stderr, "FAIL case1 (expanded overflow): expected clean exit(1), got %d\n", rc);
      return 1;
    }
  }

  // 2. partialSchedule with nsteps <= 0 and fullNsteps == 0 must exit(1) cleanly instead of crashing.
  {
    int rc = runInChild([] {
      rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
      (void)rfd4p::partialSchedule(0, 0.5, 0, 0, cfg);
    });
    if (rc != 1) {
      std::fprintf(stderr, "FAIL case2 (nsteps=0): expected clean exit(1), got %d\n", rc);
      return 1;
    }
  }

  // 3. validateSampler must reject schedule.p <= 0 for log and power modes (prevents all-NaN / +Inf schedules).
  for (const auto& [mode, p] : std::vector<std::pair<const char*, double>>{{"log", 0.0}, {"power", -1.0}, {"power", 0.0}}) {
    int rc = runInChild([&] {
      rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
      cfg.m[0].schedule = {mode, p, 0, 2};
      cfg.m[0].step.mode = "vf";
      rfd4p::validateSampler(cfg);
    });
    if (rc != 1) {
      std::fprintf(stderr, "FAIL case3 (%s p=%g): expected clean exit(1), got %d\n", mode, p, rc);
      return 1;
    }
  }

  // 4. Valid partialSchedule still succeeds.
  {
    rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
    auto s = rfd4p::partialSchedule(0, 0.5, 10, 0, cfg);
    if (s.ts.size() != 11 || s.gt.size() != 10) {
      std::fprintf(stderr, "FAIL case4: valid partialSchedule size mismatch\n");
      return 1;
    }
  }

  std::printf("PASS schedule_overflow_p_test\n");
  return 0;
}
