// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/jsmath_ub_test.cpp -o /tmp/jsmath_ub_test && /tmp/jsmath_ub_test
#include "jsmath.h"
#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
  // Negative exponents exercise k < 0 in fdlibm exp(), which previously did signed (k << 20) UB.
  for (double x : {-1.0, -10.0, -50.0, -700.0, -710.0, -740.0, 0.0, 1.0, 10.0}) {
    volatile double vx = x;
    double got = lf::jsmath::exp(vx);
    double ref = std::exp((double)vx);
    assert(std::isfinite(got));
    if (ref > 0.0) assert(std::fabs(got - ref) <= 1e-12 * ref + 1e-320);
  }
  std::printf("jsmath_ub_test: ok\n");
  return 0;
}
