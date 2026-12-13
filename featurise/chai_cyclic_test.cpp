// c++ -std=c++17 -O2 -ffp-contract=off featurise/chai_cyclic_test.cpp -o /tmp/chai_cyclic_test && /tmp/chai_cyclic_test
#include "chai_cyclic.h"
#include <cassert>
#include <cmath>
#include <iostream>

int main() {
  // chai-lab relative_sep.py: float32 division, torch.round (ties to even),
  // searchsorted(-32..32, separation + 1e-4), and class 66 between chains.
  for (int period = 1; period <= 513; ++period) {
    for (int delta = -3 * period; delta <= 3 * period; ++delta) {
      int expected = delta - period * (int)std::nearbyint((float)delta / (float)period);
      assert(lf::chaiCyclicOffset(delta, period) == expected);
      int bin = expected + 33;
      bin = bin < 0 ? 0 : bin > 65 ? 65 : bin;
      assert(lf::chaiSequenceSeparationClass(delta, 0, true, period, period) == bin);
      assert(lf::chaiSequenceSeparationClass(delta, 0, true, 0, period) == bin);
      assert(lf::chaiSequenceSeparationClass(delta, 0, false, period, period) == 66);
      int linear = delta + 33;
      linear = linear < 0 ? 0 : linear > 65 ? 65 : linear;
      assert(lf::chaiSequenceSeparationClass(delta, 0, true) == linear);
    }
  }
  assert(lf::chaiCyclicOffset(-3, 4) == 1);   // first versus last residue
  assert(lf::chaiCyclicOffset(2, 4) == 2);    // even ring, antipodal pairs keep their sign
  assert(lf::chaiCyclicOffset(-2, 4) == -2);
  assert(lf::chaiCyclicOffset(6, 4) == -2);   // 1.5 rounds to 2
  assert(lf::chaiCyclicOffset(10, 4) == 2);   // 2.5 rounds to 2
  std::cout << "Chai cyclic offsets match chai-lab's rounding and separation bins\n";
}
