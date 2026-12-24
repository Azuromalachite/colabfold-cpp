// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Irfd4p/featurise -Irfd4p/src rfd4p/featurise/rfd4p_safety_test.cpp -o /tmp/rfd4p_safety_test && /tmp/rfd4p_safety_test
#include "yaml.h"
#include "contig.h"
#include "schedule.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

static void expectForkExit(void (*fn)(), const char* what) {
  pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    fn();
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  if (!WIFEXITED(status) || WEXITSTATUS(status) == 0) {
    std::fprintf(stderr, "expected non-zero clean exit for %s (status=%d)\n", what, status);
    assert(false);
  }
}

int main() {
  // 1. Deeply nested YAML flow containers must throw instead of overflowing the C++ stack.
  {
    std::string deep(300, '[');
    deep += "1";
    deep.append(300, ']');
    bool threw = false;
    try { (void)rfd4p::yaml::parseSpec(deep); } catch (const std::exception&) { threw = true; }
    assert(threw);
  }
  // Unbalanced YAML flow container must throw.
  {
    bool threw = false;
    try { (void)rfd4p::yaml::parseSpec("[1, 2"); } catch (const std::exception&) { threw = true; }
    assert(threw);
  }
  // Huge numeric mapping key must not invoke (long long)double float-cast-overflow UB.
  {
    auto v = rfd4p::yaml::parseSpec("{1e20: 42}");
    assert(v.isObject() && !v.o.empty());
  }

  // 2. Oversized expandable contig segment (> 100000) must be rejected cleanly.
  expectForkExit([]() { (void)rfd4p::contig::parseToken("0-999999999"); }, "huge contig segment");

  // 3. Non-finite schedule power p / scScaleNoise must be rejected cleanly.
  expectForkExit([]() {
    rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
    cfg.m[0].schedule.p = std::numeric_limits<double>::quiet_NaN();
    rfd4p::validateSampler(cfg);
  }, "NaN schedule power p");

  std::printf("rfd4p_safety_test: ok\n");
  return 0;
}
