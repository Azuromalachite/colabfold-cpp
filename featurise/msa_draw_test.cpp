// Offline regression for lf::msaDrawRows native cutoff and early mode validation.
// c++ -std=c++17 -O2 featurise/msa_draw_test.cpp -o /tmp/msa_draw_test && /tmp/msa_draw_test
#include "msa_draw.h"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

int main() {
  // 1. native mode must honor the count cutoff when rows > count.
  // msaDrawRows("native", ...) is a one-line dispatcher onto msaNativeRows (msa_draw.h), so
  // `got == want` compares a call to itself and cannot see a change to the row selection: with the
  // native mixing constant altered, both sides move together and every assertion here still held.
  // Keep the dispatch check, and pin the rows the selection actually returns.
  uint64_t native = 14695981039346656037ULL;
  auto mix = [&native](int v) { native ^= (uint64_t)(uint32_t)v; native *= 1099511628211ULL; };
  for (uint64_t seed = 0; seed < 32; ++seed) {
    for (int pass = 0; pass < 8; ++pass) {
      const auto got = lf::msaDrawRows("native", seed, pass, 4096, 64);
      const auto want = lf::msaNativeRows(seed, pass, 4096, 64);
      assert(got == want);                       // the dispatcher still forwards to msaNativeRows
      assert(!got.empty() && (int)got.size() <= 64);
      for (size_t i = 0; i < got.size(); ++i) {
        assert(got[i] >= 0 && got[i] < 4096);    // in range
        if (i) assert(got[i] > got[i - 1]);      // ascending and duplicate-free
        mix(got[i]);
      }
      mix(-1);
    }
  }
  // Golden over all 32 seeds x 8 passes, recorded on origin/faster@2515dcf.
  assert(native == 0xafa5ef79ac0c459fULL);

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
  // These two were also dispatcher-vs-dispatchee (msa_draw.h returns msaDraw(seed, mode == "once" ?
  // 0 : pass, ...)), so they only pinned that "once" ignores the pass. Keep that, and pin the rows.
  assert((lf::msaDrawRows("once", 7, 3, 100, 16) == lf::msaDraw(7, 0, 100, 16)));
  assert((lf::msaDrawRows("slot", 7, 3, 100, 16) == lf::msaDraw(7, 3, 100, 16)));
  assert((lf::msaDrawRows("once", 7, 3, 100, 16)
          == std::vector<int>{2, 6, 11, 27, 32, 39, 41, 50, 53, 54, 57, 72, 80, 84, 87, 97}));
  assert((lf::msaDrawRows("slot", 7, 3, 100, 16)
          == std::vector<int>{5, 13, 16, 20, 23, 25, 33, 39, 41, 44, 52, 65, 66, 93, 97, 99}));

  std::cout << "msaDrawRows native cutoff and mode validation tests passed\n";
  return 0;
}
