// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/intellifold_template_test.cpp -ldl -o /tmp/intellifold_template_test
#include "templates.h"
#include <cassert>
#include <iostream>

int main() {
  using namespace lf;
  // N, CA and C of tokens 41 and 42 of the public crambin coordinate target.
  // Reference from IntelliFold v2.0.4 TemplateFeatures.compute_template_unit_vector.
  const float atoms[2][9] = {
    {17.728f,12.124f,17.884f, 17.334f,10.956f,18.691f, 15.875f,10.688f,18.871f},
    {15.036f,11.747f,18.715f, 13.564f,11.573f,18.836f, 12.936f,11.227f,17.470f}
  };
  TemplateSlot slot;
  slot.aatype = {7, 3};
  slot.atomMask.resize(2 * NUM_DENSE);
  slot.atomPositions.resize(2 * NUM_DENSE * 3);
  for (int i = 0; i < 2; ++i) {
    std::copy_n(atoms[i], 9, slot.atomPositions.begin() + i * NUM_DENSE * 3);
    std::fill_n(slot.atomMask.begin() + i * NUM_DENSE, 3, 1.f);
  }
  const std::vector<float> mask(4, 1.f);
  const auto actual = templateGeometry(slot, mask, 2, false, true);
  const float expected[3] = {.93849295f, .32144618f, -.12610601f};
  for (int k = 0; k < 3; ++k) {
    assert(std::abs(actual.unitVector[3 + k] - expected[k]) < 2e-7f);
    assert(actual.unitVector[k] == 0.f);
  }
  const auto af3 = templateGeometry(slot, mask, 2, false);
  assert(std::abs(af3.unitVector[4] - .32144690f) < 1e-7f);
  assert(actual.backboneMask2d == mask);
  slot.atomMask[0] = 0.f;
  const auto missing = templateGeometry(slot, mask, 2, false, true);
  for (float component : missing.unitVector) assert(component == 0.f);
  std::cout << "IntelliFold2 template frame passed\n";
}
