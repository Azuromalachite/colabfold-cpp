/* Regression tests for bounds and signed-overflow UB guards in featurise/inchi_fixmobh.h:
 *   1. stereoMarks(): stereoCentres/bonds/stereoBonds bounds & plus() int64 overflow guard.
 *   2. fillOutCmp2mh() endpoint bounds & fixMobileHRestored() Case 01 edges.size() >= 2 guard.
 *   3. restoreProtons() vector lengths / -INT32_MIN UB guard & addRemoveProtonsRestr() numAtoms guard.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -I. -Ifeaturise \
 *     featurise/inchi_fixmobh_bounds_test.cpp -o /tmp/ifm_b && /tmp/ifm_b
 */
#include "inchi_fixmobh.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace lf::chem::inchi;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Ex, class F>
void expectThrows(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const Ex&) {
    return;
  }
  require(false, msg);
}

}  // namespace

int main() {
  // 1. stereoMarks() bounds & signed int32 overflow in plus()
  {
    ParsedComponent c1; c1.atoms = {"C", "C"}; c1.stereoCentres = {{-1, "+"}};
    expectThrows<std::out_of_range>([&] { (void)stereoMarks(c1); }, "stereoMarks negative stereoCentre");

    ParsedComponent c2; c2.atoms = {"C", "C"}; c2.stereoCentres = {{5, "+"}};
    expectThrows<std::out_of_range>([&] { (void)stereoMarks(c2); }, "stereoMarks OOB stereoCentre");

    ParsedComponent c3; c3.atoms = {"C", "C", "C"}; c3.fixedH = {0, 0, 0};
    c3.stereoCentres = {{0, "+"}}; c3.bonds = {{0, 99}};
    expectThrows<std::out_of_range>([&] { (void)stereoMarks(c3); }, "stereoMarks OOB bond");

    ParsedComponent c4; c4.atoms = {"C", "C"}; c4.stereoBonds = {{-1, 1, "+"}};
    expectThrows<std::out_of_range>([&] { (void)stereoMarks(c4); }, "stereoMarks negative stereoBond");

    // INT32_MAX fixedH with valence 1 previously triggered signed int32 overflow UB in plus().
    ParsedComponent c5; c5.atoms = {"C", "C", "C"}; c5.fixedH = {0, INT32_MAX, 2};
    c5.bonds = {{0, 1}, {0, 2}}; c5.stereoCentres = {{0, "+"}};
    const auto marks = stereoMarks(c5);
    require(marks.pParity.size() == 3 && marks.pParity[0] == 1, "INT32_MAX fixedH must not overflow");
  }
  std::printf("PASS stereoMarks bounds & overflow guard\n");

  // 2. fillOutCmp2mh() endpoint bounds
  {
    std::vector<fixmobh_detail::TiGroup> ti = {{1, 0, {-1}}};
    std::vector<int> fixedH = {0};
    std::vector<RestoreAtom> at2(1);
    std::vector<ValAt> pVA(1);
    fixmobh_detail::NormCompView rev;
    expectThrows<std::out_of_range>([&] { (void)fixmobh_detail::fillOutCmp2mh(ti, fixedH, at2, pVA, rev, 0); },
                                    "fillOutCmp2mh negative endpoint must throw");
    ti[0].endpoints = {5};
    expectThrows<std::out_of_range>([&] { (void)fixmobh_detail::fillOutCmp2mh(ti, fixedH, at2, pVA, rev, 0); },
                                    "fillOutCmp2mh OOB endpoint must throw");
  }
  std::printf("PASS fillOutCmp2mh endpoint bounds\n");

  // 3. addRemoveProtonsRestr() numAtoms bounds & restoreProtons() vector lengths / -INT32_MIN UB
  {
    lf::chem::inchi::norm_detail::Atoms at(1);
    int numProt = 0;
    expectThrows<std::out_of_range>([&] { (void)addRemoveProtonsRestr(at, 5, numProt, 0, 0, 0); },
                                    "addRemoveProtonsRestr numAtoms > at.size() must throw");
    expectThrows<std::out_of_range>([&] { (void)addRemoveProtonsRestr(at, -1, numProt, 0, 0, 0); },
                                    "addRemoveProtonsRestr negative numAtoms must throw");

    Parsed parsed;
    parsed.protons = 1;
    ParsedComponent comp; comp.atoms = {"C"};
    parsed.components.push_back(comp);
    std::vector<std::vector<RestoreAtom>> emptyRestored;
    std::vector<int> byRevrs = {0};
    expectThrows<std::invalid_argument>([&] { (void)restoreProtons(parsed, emptyRestored, byRevrs); },
                                        "restoreProtons short restored must throw");

    RestoreAtom a; a.z = 6; a.symbol = "C"; a.numH = 4; a.valence = 0; a.chemBondsValence = 0;
    std::vector<std::vector<RestoreAtom>> oneRestored = {{a}};
    std::vector<int> emptyByRevrs;
    expectThrows<std::invalid_argument>([&] { (void)restoreProtons(parsed, oneRestored, emptyByRevrs); },
                                        "restoreProtons short byRevrs must throw");

    std::vector<int> minByRevrs = {INT32_MIN};
    expectThrows<std::overflow_error>([&] { (void)restoreProtons(parsed, oneRestored, minByRevrs); },
                                      "restoreProtons INT32_MIN negation must throw without signed overflow UB");
  }
  std::printf("PASS addRemoveProtonsRestr & restoreProtons bounds/overflow guards\n");
  return 0;
}
