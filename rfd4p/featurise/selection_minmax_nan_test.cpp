// Offline regression for NaN propagation in rfd4p::selection min/max reductions.
// c++ -std=c++17 -O2 rfd4p/featurise/selection_minmax_nan_test.cpp -o /tmp/selection_minmax_nan_test && /tmp/selection_minmax_nan_test
#include "selection.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  using rfd4p::selection::query::Q;
  using rfd4p::selection::query::toNumber;
  const auto* minR = rfd4p::selection::query::reduction("min");
  const auto* maxR = rfd4p::selection::query::reduction("max");
  assert(minR && maxR);

  // All-NaN segments must return NaN (never +INFINITY / -INFINITY).
  const std::vector<Q> allNan = {Q::num(NAN), Q::num(NAN)};
  assert(std::isnan(toNumber((*minR)(allNan))));
  assert(std::isnan(toNumber((*maxR)(allNan))));

  // Mixed finite + NaN segments must propagate NaN (matching NumPy np.min/np.max and JS Math.min/Math.max).
  const std::vector<Q> mixed = {Q::num(1.5), Q::num(NAN), Q::num(-2.0)};
  assert(std::isnan(toNumber((*minR)(mixed))));
  assert(std::isnan(toNumber((*maxR)(mixed))));

  // Finite inputs retain exact values.
  const std::vector<Q> finite = {Q::num(1.5), Q::num(-2.0), Q::num(4.25)};
  assert(toNumber((*minR)(finite)) == -2.0);
  assert(toNumber((*maxR)(finite)) == 4.25);

  std::cout << "rfd4p::selection min/max NaN propagation tests passed\n";
  return 0;
}
