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
  // Negative x in (-1, -0.0] previously did signed (hx - 0x3FF00000) underflow UB in fdlibm atan2().
  const double ys[] = {-INFINITY, -1e20, -1.0, -0.5, -1e-308, -0.0, 0.0, 1e-308, 0.5, 1.0, 1e20, INFINITY};
  const double xs[] = {-INFINITY, -1e20, -2.0, -1.0, -0.999999, -0.5, -1e-308, -0.0, 0.0, 1e-308, 0.5, 1.0, 2.0, INFINITY};
  for (double y : ys) {
    for (double x : xs) {
      volatile double vy = y, vx = x;
      double got = lf::jsmath::atan2(vy, vx);
      double ref = std::atan2((double)vy, (double)vx);
      assert(std::isfinite(got) == std::isfinite(ref));
      assert(std::signbit(got) == std::signbit(ref));
      if (std::isfinite(ref)) assert(std::fabs(got - ref) <= 1e-14);
    }
  }
  {
    volatile double vn = NAN, vx = -0.5;
    assert(std::isnan(lf::jsmath::atan2(vn, vx)));
    assert(std::isnan(lf::jsmath::atan2(vx, vn)));
  }
  std::printf("jsmath_ub_test: ok\n");
  return 0;
}
