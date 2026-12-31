// Standalone collecting-assertion regression test for classifyDoubleBondPtr() overflow/NaN handling
// in rfd4p/featurise/chirality.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/featurise rfd4p/featurise/chirality_doublebond_overflow_test.cpp -o /tmp/chirality_doublebond_overflow_test
#include "chirality.h"

#include <cstdio>
#include <vector>

int main() {
  using rfd4p::chirality::Vec3;
  using rfd4p::chirality::classifyDoubleBond;

  int fails = 0;
  auto check = [&](bool cond, const char* msg) {
    if (!cond) {
      std::fprintf(stderr, "FAIL: %s\n", msg);
      ++fails;
    }
  };

  // 1. Standard unit-scale CIS (+1) and TRANS (-1).
  {
    bool ok = false;
    const int cis = classifyDoubleBond({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}, ok);
    check(ok && cis == 1, "unit-scale CIS must return ok=true, +1");
    ok = false;
    const int trans = classifyDoubleBond({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, -1, 0}}, ok);
    check(ok && trans == -1, "unit-scale TRANS must return ok=true, -1");
  }

  // 2. Huge finite substituent vectors (|p| = 1e160): (p0 . p1) and (l0 * l1) overflow to inf/inf=NaN
  //    in unnormalized form, which previously bypassed `fabs(cosine) < 0.5` and flipped CIS (+1) -> TRANS (-1)!
  {
    bool ok = false;
    const int cis = classifyDoubleBond({{0, 0, 0}, {1, 0, 0}, {0, 1e160, 0}, {1, 1e160, 0}}, ok);
    check(ok && cis == 1, "1e160-scale CIS must return ok=true, +1 (not flipped to -1)");
    ok = false;
    const int trans = classifyDoubleBond({{0, 0, 0}, {1, 0, 0}, {0, 1e160, 0}, {1, -1e160, 0}}, ok);
    check(ok && trans == -1, "1e160-scale TRANS must return ok=true, -1");
  }

  // 3. Orthogonal 1e160 substituents must be rejected (ok=false, 0), not accepted as TRANS (-1).
  {
    bool ok = false;
    const int ortho = classifyDoubleBond({{0, 0, 0}, {1, 0, 0}, {0, 1e160, 0}, {1, 0, 1e160}}, ok);
    check(!ok && ortho == 0, "1e160-scale orthogonal substituents must return ok=false, 0");
  }

  // 4. Overflowed axis difference (c1 - c0 = +inf -> axis = NaN) must be rejected (ok=false, 0).
  {
    bool ok = false;
    const int ovAxis = classifyDoubleBond({{-1e308, 0, 0}, {1e308, 0, 0}, {0, 1, 0}, {0, 1, 0}}, ok);
    check(!ok && ovAxis == 0, "overflowed axis difference must return ok=false, 0");
  }

  // 5. Overflowed substituent difference (sub0 = +inf -> l0 = +inf) must be rejected (ok=false, 0).
  {
    bool ok = false;
    const int ovSub = classifyDoubleBond({{0, -1e308, 0}, {1, -1e308, 0}, {0, 1e308, 0}, {1, 1e308, 0}}, ok);
    check(!ok && ovSub == 0, "overflowed substituent difference must return ok=false, 0");
  }

  if (fails != 0) {
    std::fprintf(stderr, "chirality_doublebond_overflow_test: %d failure(s)\n", fails);
    return 1;
  }
  std::printf("chirality_doublebond_overflow_test: PASS\n");
  return 0;
}
