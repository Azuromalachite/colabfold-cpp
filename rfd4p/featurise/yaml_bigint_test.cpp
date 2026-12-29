// Regression test for YAML integers outside signed 64-bit range.
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//       -I. -Ifeaturise -Irfd4p/featurise rfd4p/featurise/yaml_bigint_test.cpp -o /tmp/yaml_bigint_test && /tmp/yaml_bigint_test
#include "rfd4p/featurise/yaml.h"
#include <cassert>
#include <cmath>
#include <iostream>

int main() {
  auto parseA = [](const char* spec) -> double {
    const lf::Json j = rfd4p::yaml::parseSpec(spec);
    const lf::Json* a = j.get("a");
    assert(a && a->isNumber());
    return a->n;
  };
  assert(parseA("a: 0") == 0.0);
  assert(parseA("a: 42") == 42.0);
  assert(parseA("a: -42") == -42.0);
  assert(parseA("a: 9223372036854775807") == 9223372036854775807.0);
  assert(parseA("a: -9223372036854775808") == -9223372036854775808.0);
  // Outside int64_t: previously clamped silently to +/-LLONG_MAX (~9.223372e18).
  assert(std::fabs(parseA("a: 10000000000000000000") - 1e19) / 1e19 < 1e-15);
  assert(std::fabs(parseA("a: -10000000000000000000") + 1e19) / 1e19 < 1e-15);
  assert(std::fabs(parseA("a: 1000000000000000000000000000000") - 1e30) / 1e30 < 1e-15);
  std::cout << "yaml_bigint_test: ok\n";
  return 0;
}
