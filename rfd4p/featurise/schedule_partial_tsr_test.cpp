// Offline ASan/UBSan regression for tsrRatio(1.0) NaN and resolvePartialT bounds/coupled snapping.
// c++ -std=c++17 -O1 -g -fsanitize=address,undefined rfd4p/featurise/schedule_partial_tsr_test.cpp -o /tmp/schedule_partial_tsr_test && /tmp/schedule_partial_tsr_test
#include "../src/schedule.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>

static bool refusesPartial(const rfd4p::PartialRequest& req) {
  pid_t pid = fork();
  if (pid == 0) {
    rfd4p::resolvePartialT(req, 100);
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  return WIFEXITED(status) && WEXITSTATUS(status) != 0;
}

int main() {
  // 1. tsrRatio(1.0, k, sigma) must return the analytical limit k instead of NaN.
  assert(std::fabs(rfd4p::tsrRatio(1.0, 16.0, 3.0) - 16.0) < 1e-12);
  assert(std::fabs(rfd4p::tsrRatio(1.0, 4.0, 12.0) - 4.0) < 1e-12);
  assert(std::fabs(rfd4p::tsrRatio(1.0 - 1e-200, 16.0, 3.0) - 16.0) < 1e-12);
  assert(std::fabs(rfd4p::tsrRatio(1.0, 16.0, 0.0) - 1.0) < 1e-12);

  // 2. Negative partial_t must be rejected (both uncoupled and coupled).
  {
    rfd4p::PartialRequest r;
    r.tBackbone = -0.1f;
    r.tLatent = 0.5f;
    assert(refusesPartial(r));
  }
  {
    rfd4p::PartialRequest r;
    r.tBackbone = -0.5f;
    r.couple = true;
    assert(refusesPartial(r));
  }
  {
    rfd4p::PartialRequest r;
    r.tBackbone = 1.0f;
    r.couple = true;
    assert(refusesPartial(r));
  }

  // 3. Valid coupled partial_t very close to 1 (e.g. 0.999999) must stay < 1.0 instead of snapping to 1.0 and aborting.
  {
    rfd4p::PartialRequest r;
    r.tBackbone = 0.999999f;
    r.couple = true;
    const auto p = rfd4p::resolvePartialT(r, 100);
    assert(p.set);
    assert(p.bbCa >= 0.0f && p.bbCa < 1.0f);
    assert(p.localLatents >= 0.0f && p.localLatents < 1.0f);
  }

  std::cout << "rfd4p schedule tsrRatio(1.0) and resolvePartialT tests passed\n";
  return 0;
}
