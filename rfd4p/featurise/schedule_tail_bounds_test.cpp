// Offline ASan/UBSan regression for negative tailSteps OOB read and int overflow in rfd4p::withTail.
// c++ -std=c++17 -O2 -fsanitize=address,undefined rfd4p/featurise/schedule_tail_bounds_test.cpp -o /tmp/schedule_tail_bounds_test && /tmp/schedule_tail_bounds_test
#include "../src/schedule.h"
#include <cassert>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>

int main() {
  // 1. Negative tailSteps must not read out of bounds in withTail.
  const auto neg = rfd4p::withTail(false, rfd4p::SchedCfg{"log", 2.0, -2, 2}, 10);
  const auto plain = rfd4p::baseScheduleFull("log", 10, 2.0);
  assert(neg == plain);

  // 2. Large tailSteps * tailMult must not trigger signed 32-bit integer overflow UB.
  const auto big = rfd4p::withTail(false, rfd4p::SchedCfg{"uniform", 1.0, 1000000000, 4}, 10);
  assert(big.size() == 11);

  // 3. tailMult < 2 must not infinite-loop in withTail.
  const auto badMult = rfd4p::withTail(false, rfd4p::SchedCfg{"uniform", 1.0, 2, 0}, 10);
  assert(badMult.size() == 11);

  // 4. Positive tailSteps preserves exact output length.
  const auto ok = rfd4p::withTail(false, rfd4p::SchedCfg{"log", 2.0, 2, 2}, 10);
  assert(ok.size() == 11);

  // 5. validateSampler must reject negative tailSteps.
  pid_t pid = fork();
  if (pid == 0) {
    rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
    cfg.m[0].schedule.tailSteps = -2;
    rfd4p::validateSampler(cfg);
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) != 0);

  std::cout << "rfd4p schedule negative tailSteps and overflow tests passed\n";
  return 0;
}
