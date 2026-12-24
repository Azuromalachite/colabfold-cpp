// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/af2_bounds_test.cpp -o /tmp/af2_bounds_test && /tmp/af2_bounds_test
#include "af2_export.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

static void expectThrows(void (*fn)(), const char* what) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "expected throw for %s\n", what);
    assert(false);
  }
}

int main() {
  const std::string a3m = ">q\nACDEFG\n>h1\nACDEFG\n";

  // 1. Large finite double seed (1e20) must not invoke (int64_t)seed float-cast-overflow UB.
  {
    lf::Af2Options o;
    o.recycles = 0;
    o.maxMsa = 4;
    o.maxExtra = 4;
    o.seed = 1e20;
    auto f = lf::makeA3mFeatures(a3m, o);
    assert(f.length == 6 && f.passes.size() == 1);
  }

  // 2. Non-finite seed, out-of-range recycles / msa-mask / max-msa must throw cleanly.
  expectThrows([]() {
    lf::Af2Options o;
    o.seed = std::numeric_limits<double>::quiet_NaN();
    (void)lf::makeA3mFeatures(">q\nACDE\n", o);
  }, "NaN seed");
  expectThrows([]() {
    lf::Af2Options o;
    o.recycles = -1;
    (void)lf::makeA3mFeatures(">q\nACDE\n", o);
  }, "negative recycles");
  expectThrows([]() {
    lf::Af2Options o;
    o.maskFraction = 1.5;
    (void)lf::makeA3mFeatures(">q\nACDE\n", o);
  }, "msa-mask > 1");
  expectThrows([]() {
    lf::Args a({"--max-msa=1e20"});
    (void)lf::af2MsaLimit(a, false);
  }, "af2MsaLimit 1e20");

  std::printf("af2_bounds_test: ok\n");
  return 0;
}
