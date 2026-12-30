/* Regression test for bond-endpoint bounds in lf::polymerResidue() (featurise/ccd.h):
 * Out-of-range b.from / b.to (< 0 or >= comp.atoms.size()) previously read
 * uninitialized stack memory in stackRen[256] or crashed with SIGSEGV.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -I. -Ifeaturise \
 *     featurise/ccd_polymer_residue_bounds_test.cpp -o /tmp/ccd_prb && /tmp/ccd_prb
 */
#include "ccd.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class F>
void expectOutOfRange(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::out_of_range&) {
    return;
  }
  require(false, msg);
}

lf::Component makeTwoAtomComp() {
  lf::Component c;
  c.code = "TST";
  lf::CompAtom a0; a0.name = "N"; a0.element = 7;
  lf::CompAtom a1; a1.name = "CA"; a1.element = 6;
  c.atoms = {a0, a1};
  return c;
}

}  // namespace

int main() {
  // 1. Negative endpoint, uninitialized stackRen slot (50 < 256), and huge negative (SIGSEGV).
  for (lf::CompBond bad : {lf::CompBond{-1, 0, 1, 0}, lf::CompBond{0, 50, 1, 0},
                           lf::CompBond{2, 0, 1, 0}, lf::CompBond{-10000000, 0, 1, 0},
                           lf::CompBond{0, 10000000, 1, 0}}) {
    lf::Component c = makeTwoAtomComp();
    c.bonds.push_back(bad);
    expectOutOfRange([&] { (void)lf::polymerResidue(c, false, ""); },
                     "polymerResidue must throw std::out_of_range on OOB bond endpoint");
  }

  // 2. Also test >256-atom heapRen path with OOB endpoint.
  {
    lf::Component big;
    big.code = "BIG";
    big.atoms.resize(260);
    for (size_t i = 0; i < big.atoms.size(); ++i) {
      big.atoms[i].name = "C" + std::to_string(i);
      big.atoms[i].element = 6;
    }
    big.bonds.push_back({0, 260, 1, 0});
    expectOutOfRange([&] { (void)lf::polymerResidue(big, false, ""); },
                     "polymerResidue heapRen path must throw std::out_of_range");
  }

  // 3. Control: valid bond is renumbered cleanly.
  {
    lf::Component ok = makeTwoAtomComp();
    ok.bonds.push_back({0, 1, 1, 0});
    const auto out = lf::polymerResidue(ok, false, "");
    require(out.atoms.size() == 2 && out.bonds.size() == 1 &&
            out.bonds[0].from == 0 && out.bonds[0].to == 1,
            "valid polymerResidue bond preserved");
  }

  std::printf("PASS ccd_polymer_residue_bounds_test\n");
  return 0;
}
