// g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/msa_seed_ub_test.cpp -o /tmp/msa_seed_ub_test && /tmp/msa_seed_ub_test
#include "msa.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>

int main() {
  // Normal integer seeds retain exact 32-bit JS ToUint32 modulo behavior.
  assert(lf::Uniform(42.0).state == 42u);
  assert(lf::Uniform(-1.0).state == 0xFFFFFFFFu);
  assert(lf::Uniform(4294967297.0).state == 1u);

  // Runtime values outside int64_t range or non-finite must NOT invoke float-cast-overflow UB.
  volatile double huge = 1e20;
  volatile double negHuge = -1e20;
  volatile double nanVal = std::numeric_limits<double>::quiet_NaN();
  volatile double infVal = std::numeric_limits<double>::infinity();
  volatile double ninfVal = -std::numeric_limits<double>::infinity();

  assert(lf::Uniform(huge).state == lf::Uniform(huge).state);
  assert(lf::Uniform(negHuge).state == lf::Uniform(negHuge).state);
  assert(lf::Uniform(nanVal).state == 0u);
  assert(lf::Uniform(infVal).state == 0u);
  assert(lf::Uniform(ninfVal).state == 0u);

  lf::Uniform u(huge);
  double r = u();
  assert(r > 0.0 && r < 1.0);
  std::printf("msa_seed_ub_test: ok\n");
  return 0;
}
