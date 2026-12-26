// Regression test: parseCrosslink() must reject overflowing/zero residue numbers and long inputs without throwing or stack overflow.
#include <climits>
#include <cstdio>
#include <string>
#include "featurise/crosslinks.h"

int main() {
  // 1. Overflowing residue number must return nullopt, not throw std::out_of_range from std::stoi.
  if (lf::parseCrosslink("DSSO: A99999999999999999 - B1").has_value()) {
    std::fprintf(stderr, "FAIL case1: overflowing residue accepted\n");
    return 1;
  }

  // 2. Residue 0 must be rejected (1-based residue indices).
  if (lf::parseCrosslink("DSSO: A0 - B1").has_value() || lf::parseCrosslink("DSSO: A1 - B0").has_value()) {
    std::fprintf(stderr, "FAIL case2: residue 0 accepted\n");
    return 1;
  }

  // 3. Long input must finish in O(n) time and O(1) stack without std::regex recursion.
  if (lf::parseCrosslink("DSSO: A" + std::string(50000, '9') + " - B1").has_value()) {
    std::fprintf(stderr, "FAIL case3: 50k-digit residue accepted\n");
    return 1;
  }
  if (lf::parseCrosslink(std::string(50000, ' ') + "DSSO: A2 - B30")->from.residue != 2) {
    std::fprintf(stderr, "FAIL case3b: valid padded row rejected\n");
    return 1;
  }

  // 4. Valid rows parse identically (including whitespace and lowercase chain uppercasing).
  {
    auto r = lf::parseCrosslink("  sulfo-SDA : ab 12 - c 34  ");
    if (!r || r->name != "sulfo-SDA" || r->from.chain != "AB" || r->from.residue != 12 ||
        r->to.chain != "C" || r->to.residue != 34) {
      std::fprintf(stderr, "FAIL case4: valid row mismatch\n");
      return 1;
    }
  }

  // 5. Reject extra colons / trailing garbage / missing name.
  if (lf::parseCrosslink(": A1 - B2").has_value() ||
      lf::parseCrosslink("DSSO: A1 - B2 extra").has_value() ||
      lf::parseCrosslink("DSSO: A1 : B2").has_value()) {
    std::fprintf(stderr, "FAIL case5: malformed row accepted\n");
    return 1;
  }

  std::printf("PASS crosslinks_parse_safety_test\n");
  return 0;
}
