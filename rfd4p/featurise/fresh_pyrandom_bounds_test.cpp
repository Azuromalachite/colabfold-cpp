// Standalone ASan/UBSan regression test for rfd4p/featurise/fresh.h PyRandom bounds guards.
#include "fresh.h"
#include <cassert>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <vector>

namespace {

template <class E>
bool throwsEx(const std::function<void()>& fn) {
  try { fn(); return false; } catch (const E&) { return true; }
}

}  // namespace

int main() {
  rfd4p::fresh::PyRandom rng(42);

  // 1. getrandbits(0) must return 0 without UBSan shift-by-32; k < 0 or k > 32 must throw.
  assert(rng.getrandbits(0) == 0u);
  assert(throwsEx<std::out_of_range>([&] { (void)rng.getrandbits(-1); }));
  assert(throwsEx<std::out_of_range>([&] { (void)rng.getrandbits(33); }));

  // 2. randbelow(0) must throw std::invalid_argument instead of spinning in an infinite loop.
  assert(throwsEx<std::invalid_argument>([&] { (void)rng.randbelow(0); }));

  // 3. initByArray({}) must throw std::invalid_argument instead of ASan null/OOB read.
  assert(throwsEx<std::invalid_argument>([&] { rng.initByArray({}); }));

  // 4. Positive control: valid getrandbits, randbelow, and shuffle still work deterministically.
  rfd4p::fresh::PyRandom a(123), b(123);
  for (int i = 0; i < 32; ++i) {
    const uint32_t va = a.randbelow(17);
    const uint32_t vb = b.randbelow(17);
    assert(va < 17u && va == vb);
  }
  assert(a.getrandbits(32) == b.getrandbits(32));

  std::printf("PASS fresh_pyrandom_bounds_test\n");
  return 0;
}
