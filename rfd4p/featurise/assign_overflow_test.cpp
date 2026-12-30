// Offline regression for rfd4p::assign::minimize termination when infPenalty would overflow to +INFINITY.
// c++ -std=c++17 -O2 rfd4p/featurise/assign_overflow_test.cpp -o /tmp/assign_overflow_test && /tmp/assign_overflow_test
#include "../src/assign.h"
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
  // 1. Extreme finite cost (1e303) beside non-finite entries must terminate and pick the finite cell (0, 1).
  {
    const std::vector<double> cost = {INFINITY, 1e303, INFINITY, INFINITY};
    const auto a = rfd4p::assign::minimize(cost, 2, 2);
    assert((a.row == std::vector<int>{0, 1}));
    assert((a.col == std::vector<int>{1, 0}));
  }

  // 2. Extreme finite costs with clear optimal matching preserve exact optimality under rescaling.
  {
    const std::vector<double> cost = {1e303, 5e302, 2e302, 1e303};
    const auto a = rfd4p::assign::minimize(cost, 2, 2);
    assert((a.row == std::vector<int>{0, 1}));
    assert((a.col == std::vector<int>{1, 0}));
  }

  // 3. Ordinary cost matrix remains unchanged.
  {
    const std::vector<double> cost = {4.0, 1.0, 2.0, 3.0};
    const auto a = rfd4p::assign::minimize(cost, 2, 2);
    assert((a.row == std::vector<int>{0, 1}));
    assert((a.col == std::vector<int>{1, 0}));
  }

  // 4. Short buffer and INT_MAX dimension guards in minimize (never read OOB or overflow nRows + 1).
  {
    auto expectInvalid = [](auto&& fn) {
      try { fn(); } catch (const std::invalid_argument&) { return; }
      std::cerr << "FAIL: expected std::invalid_argument\n";
      std::exit(1);
    };
    expectInvalid([] { (void)rfd4p::assign::minimize({1.0, 2.0}, 2, 2); });
    expectInvalid([] { (void)rfd4p::assign::minimize({1.0}, INT_MAX, 1); });
    // Oversized buffer: trailing 1e308 past nRows*nCols must be ignored (fails before fix due to scale underflow / shift).
    const auto aMin = rfd4p::assign::minimize({2e-100, 1e-100, 1e-100, 2e-100, 1e308}, 2, 2);
    if (aMin.col != std::vector<int>{1, 0}) { std::cerr << "FAIL minimize oversized buffer\n"; return 1; }
    const auto aMax = rfd4p::assign::maximize({0.0, 1.0, 1.0, 0.0, 1e308}, 2, 2);
    if (aMax.col != std::vector<int>{1, 0}) { std::cerr << "FAIL maximize oversized buffer\n"; return 1; }
  }

  // 5. maximize() finite-difference overflow (maxVal - score[i] > DBL_MAX) must not pick NaN or suboptimal cells.
  {
    auto expectInvalid = [](auto&& fn) {
      try { fn(); } catch (const std::invalid_argument&) { return; }
      std::cerr << "FAIL: expected std::invalid_argument\n";
      std::exit(1);
    };
    expectInvalid([] { (void)rfd4p::assign::maximize({1.0, 2.0}, 2, 2); });

    // Previously maxVal - (-1e308) overflowed to +Inf, causing maximize to pick NaN at (1, 1)!
    const auto a1 = rfd4p::assign::maximize({1e308, 0.0, -1e308, NAN}, 2, 2);
    if (a1.col != std::vector<int>{1, 0}) { std::cerr << "FAIL maximize picked NaN\n"; return 1; }

    // Previously both -1e308 and -1.5e308 overflowed to +Inf, losing 0.5e308 of objective!
    const auto a2 = rfd4p::assign::maximize({1e308, 1e308, -1e308, -1.5e308}, 2, 2);
    if (a2.col != std::vector<int>{1, 0}) { std::cerr << "FAIL maximize suboptimal on wide finite scores\n"; return 1; }
  }

  std::cout << "rfd4p::assign::minimize infPenalty overflow tests passed\n";
  return 0;
}
