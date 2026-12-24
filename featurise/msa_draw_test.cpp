// Offline regression for lf::msaDrawRows native cutoff and early mode validation.
// c++ -std=c++17 -O2 featurise/msa_draw_test.cpp -o /tmp/msa_draw_test && /tmp/msa_draw_test
#include "msa_draw.h"
#include <cassert>
#include <iostream>
#include <string>

int main() {
  // 1. native mode must honor the count cutoff when rows > count.
  for (uint64_t seed = 0; seed < 32; ++seed) {
    for (int pass = 0; pass < 8; ++pass) {
      const auto got = lf::msaDrawRows("native", seed, pass, 4096, 64);
      const auto want = lf::msaNativeRows(seed, pass, 4096, 64);
      assert(got == want);
      assert(!got.empty() && (int)got.size() <= 64);
    }
  }

  // 2. Invalid modes must be rejected even when rows <= count.
  for (const std::string bad : {"", "typo", "random", "SLOT"}) {
    bool threw = false;
    try {
      (void)lf::msaDrawRows(bad, 1, 0, 1, 1024);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("--msa-draw=" + bad) != std::string::npos;
    }
    assert(threw);
  }

  // 3. Valid modes retain exact behavior when rows <= count and rows > count.
  assert((lf::msaDrawRows("prefix", 7, 0, 5, 3) == std::vector<int>{0, 1, 2}));
  assert((lf::msaDrawRows("pass", 7, 0, 3, 5) == std::vector<int>{0, 1, 2}));
  assert((lf::msaDrawRows("once", 7, 3, 100, 16) == lf::msaDraw(7, 0, 100, 16)));
  assert((lf::msaDrawRows("slot", 7, 3, 100, 16) == lf::msaDraw(7, 3, 100, 16)));

  std::cout << "msaDrawRows native cutoff and mode validation tests passed\n";
  return 0;
}
