#include "constraints.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
  using namespace lf;
  constexpr int C = 4;
  std::vector<float> fourierW(C, 0.25f), fourierB(C, 0.1f);
  std::vector<float> encoderW((4 + C) * C, 0.05f), encoderB(C, 0.0f);
  std::vector<float> unspec(C, 1.0f), unsel(C, 2.0f);

  // Valid classes 0..4 succeed cleanly.
  {
    std::vector<float> cls = {0.f, 1.f, 2.f, 3.f, 4.f};
    std::vector<float> thr = {0.f, 0.f, 8.f, 8.f, 6.f};
    ContactTable t = boltz2ContactTable(cls, thr, fourierW.data(), fourierB.data(),
                                        encoderW.data(), encoderB.data(),
                                        unspec.data(), unsel.data(), C);
    assert(t.entries == 5);
    assert(t.table.size() == (size_t)5 * C);
  }

  // Out-of-range contact classes (>= 5) must throw rather than corrupt x[3] or write past x[4 + C].
  for (float bad : {5.f, 6.f, 100.f}) {
    bool threw = false;
    try {
      std::vector<float> cls = {bad};
      std::vector<float> thr = {8.f};
      (void)boltz2ContactTable(cls, thr, fourierW.data(), fourierB.data(),
                               encoderW.data(), encoderB.data(),
                               unspec.data(), unsel.data(), C);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  std::cout << "constraints_class_guard_test: ok\n";
  return 0;
}
