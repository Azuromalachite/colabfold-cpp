// Standalone ASan/UBSan regression test for featurise/rf3_link_chemistry.h:
// 1) linkchem::validate must cap H-completion probe at deg + h <= 12 (unresolved link valence, not outside table)
// 2) Graph::Graph, residueNeighbours, and inferLinkOrder must bounds-check LinkResidue & LinkBond indices.
#include "rf3_link_chemistry.h"
#include <cassert>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool throwsContaining(const std::function<void()>& fn, const std::string& needle) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
}

}  // namespace

int main() {
  // 1. Valid in-table deg == 9 (S with 4 double bonds + 1 single link):
  //    must throw "unresolved link valence", NOT "outside the RDKit valence table" from probing deg + 4 = 13.
  {
    lf::LinkResidue r0{
        "LIG", {"S1", "C1", "C2", "C3", "C4"}, {"S", "C", "C", "C", "C"},
        {0, 0, 0, 0, 0}, {false, false, false, false, false},
        {{0, 1, 2, false}, {0, 2, 2, false}, {0, 3, 2, false}, {0, 4, 2, false}}, true, {}};
    lf::LinkResidue r1{
        "LIG2", {"C1", "H1", "H2", "H3"}, {"C", "H", "H", "H"},
        {0, 0, 0, 0}, {false, false, false, false},
        {{0, 1, 1, false}, {0, 2, 1, false}, {0, 3, 1, false}}, true, {}};
    assert(throwsContaining([&] { (void)lf::linkProductCharges({r0, r1}, {{0, 0, 1, 0, 1}}); },
                            "unresolved link valence"));
  }

  // 2. Mismatched LinkResidue vectors and out-of-range bond/link indices must throw instead of OOB.
  {
    lf::LinkResidue badCols{"BAD", {"C1", "C2"}, {"C"}, {0, 0}, {false, false}, {}, true, {}};
    assert(throwsContaining([&] { (void)lf::linkProductCharges({badCols}, {}); }, "mismatched"));
    assert(throwsContaining([&] { (void)lf::inferLinkOrder(badCols, "C1", badCols, "C2"); }, "mismatched"));

    lf::LinkResidue badBond{"BADB", {"C1"}, {"C"}, {0}, {false}, {{0, 5, 1, false}}, true, {}};
    assert(throwsContaining([&] { (void)lf::linkProductCharges({badBond}, {}); }, "out of range"));
    assert(throwsContaining([&] { (void)lf::inferLinkOrder(badBond, "C1", badBond, "C1"); }, "out of range"));

    lf::LinkResidue ok{"OK", {"C1"}, {"C"}, {0}, {false}, {}, true, {}};
    assert(throwsContaining([&] { (void)lf::linkProductCharges({ok}, {{0, 0, 2, 0, 1}}); }, "out of range"));
    assert(throwsContaining([&] { (void)lf::linkProductCharges({ok}, {{0, 9, 0, 0, 1}}); }, "out of range"));
  }

  std::printf("PASS rf3_link_chemistry_bounds_test\n");
  return 0;
}
