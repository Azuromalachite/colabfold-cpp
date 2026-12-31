#include <climits>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "inchi_restore.h"

namespace {

template <class Fn>
void expectThrows(const char* name, Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s did not throw\n", name);
  std::exit(1);
}

}  // namespace

int main() {
  using namespace lf::chem::inchi;

  // 1. Hydrogen count int32 overflow in parseFormula
  expectThrows("parseFormula H overflow", [] {
    (void)parse_detail::parseFormula("H2147483647H1");
  });

  // 2. Unbounded atom multiplier in parseFormula
  expectThrows("parseFormula huge atom count", [] {
    (void)parse_detail::parseFormula("C100000");
  });

  // 3. Unbounded / negative component multipliers in expandComponents and parseInchi
  expectThrows("expandComponents negative count", [] {
    (void)parse_detail::expandComponents(std::nullopt, -1);
  });
  expectThrows("expandComponents huge multiplier", [] {
    (void)parse_detail::expandComponents(std::string("100000*a"), 1);
  });
  expectThrows("parseInchi huge component multiplier", [] {
    (void)parseInchi("InChI=1S/100000C");
  });

  // 4. Signed int32 overflow in buildRestoreNetwork on mobile-H group / extreme charge
  expectThrows("buildRestoreNetwork mobile-H overflow", [] {
    std::vector<RestoreAtom> at(1);
    at[0].z = 8;
    at[0].symbol = "O";
    at[0].valence = 0;
    at[0].numH = 0;
    at[0].charge = 0;
    at[0].endpoint = 0;
    MobileGroup g;
    g.hydrogens = INT32_MAX;
    g.minus = 1;
    (void)buildRestoreNetwork(at, {g}, 0, true);
  });
  expectThrows("buildRestoreNetwork tgroupCharge INT32_MIN overflow", [] {
    std::vector<RestoreAtom> at(1);
    at[0].z = 8;
    at[0].symbol = "O";
    at[0].valence = 0;
    at[0].numH = 0;
    at[0].charge = 0;
    at[0].endpoint = 0;
    MobileGroup g;
    g.hydrogens = 0;
    g.minus = INT32_MIN;
    (void)buildRestoreNetwork(at, {g}, 0, true);
  });
  expectThrows("restoreInchi INT32_MIN charge overflow", [] {
    (void)restoreInchi("InChI=1S/CH3O/c1-2/h1H3/q-2147483648");
  });

  // 5. Valid ethanol InChI parse sanity check
  {
    Parsed p = parseInchi("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3");
    if (p.components.size() != 1 || p.components[0].atoms.size() != 3 || p.components[0].hydrogens != 6) {
      std::fprintf(stderr, "FAIL: valid ethanol parseInchi mismatch\n");
      return 1;
    }
  }

  std::puts("PASS inchi_restore_safety_test");
  return 0;
}
