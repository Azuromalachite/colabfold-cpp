// c++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined featurise/chai_cyclic_overflow_test.cpp -o /tmp/chai_cyclic_overflow_test && /tmp/chai_cyclic_overflow_test
#include "chai_cyclic.h"
#include <cassert>
#include <climits>
#include <iostream>

int main() {
  // Signed 32-bit overflow boundaries in chaiSequenceSeparationClass (+ 33 and ri - rj).
  assert(lf::chaiSequenceSeparationClass(INT_MAX - 10, 0, true, 0, 0) == 65);
  assert(lf::chaiSequenceSeparationClass(INT_MIN + 10, 0, true, 0, 0) == 0);
  assert(lf::chaiSequenceSeparationClass(INT_MIN + 10, 20, true, 0, 0) == 0);
  assert(lf::chaiSequenceSeparationClass(INT_MAX, INT_MIN, true, 0, 0) == 65);
  assert(lf::chaiSequenceSeparationClass(INT_MIN, INT_MAX, true, 0, 0) == 0);
  assert(lf::chaiSequenceSeparationClass(INT_MAX, INT_MIN, false, 0, 0) == 66);

  // Cyclic wrapping near INT_MAX / INT_MIN where period * turns overflows int32.
  assert(lf::chaiCyclicOffset(INT_MAX, 10) == -3);
  assert(lf::chaiCyclicOffset(INT_MIN, 10) == 2);
  assert(lf::chaiCyclicOffset(INT_MAX, 2) == -1);
  assert(lf::chaiCyclicOffset(INT_MIN, 2) == 0);
  assert(lf::chaiCyclicOffset(INT_MAX, INT_MAX) == 0);
  assert(lf::chaiCyclicOffset(INT_MIN, INT_MAX) == -1);
  assert(lf::chaiCyclicOffset(INT_MAX, 0) == INT_MAX);
  assert(lf::chaiCyclicOffset(INT_MIN, 0) == INT_MIN);
  assert(lf::chaiCyclicOffset(INT_MIN, -5) == INT_MIN);

  // Cyclic wrapping across full int32 span (ri - rj > INT_MAX).
  assert(lf::chaiSequenceSeparationClass(INT_MAX, INT_MIN, true, 10, 0) == 28);
  assert(lf::chaiSequenceSeparationClass(INT_MIN, INT_MAX, true, 0, 10) == 38);

  // Normal cyclic and non-cyclic parity checks.
  assert(lf::chaiCyclicOffset(-3, 4) == 1);
  assert(lf::chaiCyclicOffset(2, 4) == 2);
  assert(lf::chaiCyclicOffset(-2, 4) == -2);
  assert(lf::chaiCyclicOffset(6, 4) == -2);
  assert(lf::chaiCyclicOffset(10, 4) == 2);
  assert(lf::chaiSequenceSeparationClass(0, 0, true) == 33);
  assert(lf::chaiSequenceSeparationClass(32, 0, true) == 65);
  assert(lf::chaiSequenceSeparationClass(-33, 0, true) == 0);
  assert(lf::chaiSequenceSeparationClass(100, 0, true) == 65);
  assert(lf::chaiSequenceSeparationClass(-100, 0, true) == 0);
  assert(lf::chaiSequenceSeparationClass(0, 3, true, 4, 4) == 34);
  assert(lf::chaiSequenceSeparationClass(0, 3, false, 4, 4) == 66);

  std::cout << "Chai cyclic overflow and parity tests passed\n";
  return 0;
}
