// Offline regression for rfd4p::assign::minimize termination when infPenalty would overflow to +INFINITY.
// c++ -std=c++17 -O2 rfd4p/featurise/assign_overflow_test.cpp -o /tmp/assign_overflow_test && /tmp/assign_overflow_test
#include "../src/assign.h"
#include <cassert>
#include <cmath>
#include <iostream>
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
    // Oversized buffer: trailing huge entry past nRows*nCols must be ignored.
    const auto a = rfd4p::assign::minimize({4.0, 1.0, 2.0, 3.0, 1e308}, 2, 2);
    if (a.col != std::vector<int>{1, 0}) { std::cerr << "FAIL oversized buffer\n"; return 1; }
  }

  std::cout << "rfd4p::assign::minimize infPenalty overflow tests passed\n";
  return 0;
}
