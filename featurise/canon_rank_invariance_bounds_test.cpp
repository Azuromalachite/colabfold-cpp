/* Regression tests for canonical invariance, bounds, and SmallVec::reserve fixes
 * in featurise/canon_rank.h:
 *   1. ensureBonds(nbrIdx) in numSwaps() restores canonical invariance across
 *      equivalent SMILES orderings with singleton chiral ring neighbors.
 *   2. Bounds guards in rdkitViewOfGraph() (presetTags) and conformerStereoCentres() (orders).
 *   3. SmallVec::reserve() preserves existing inline elements when promoting to heap.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -I. -Ifeaturise \
 *     featurise/canon_rank_invariance_bounds_test.cpp -o /tmp/cr_ib && /tmp/cr_ib
 */
#include "chem.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  // 1. Canonical invariance with singleton chiral ring neighbors ([N@+], [13C@], deg=4 [C@] addHs=false).
  {
    const auto ra = lf::chem::canonicalRankAtoms("C[N@+]1(F)C[C@H](O)C1");
    const auto rb = lf::chem::canonicalRankAtoms("F[N@@+]1(C)C[C@H](O)C1");
    // Ring CH2 atoms sit at heavy indices 3 and 6 in both SMILES; canonical names must match identically.
    require(ra.heavyAtomNames[3] == rb.heavyAtomNames[3] && ra.heavyAtomNames[6] == rb.heavyAtomNames[6],
            "[N@+] equivalent stereoisomers must produce identical canonical ring CH2 names");

    const auto rc = lf::chem::canonicalRankAtoms("F[13C@]1(Cl)C[C@H](O)C1");
    const auto rd = lf::chem::canonicalRankAtoms("Cl[13C@@]1(F)C[C@H](O)C1");
    require(rc.heavyAtomNames[3] == rd.heavyAtomNames[3] && rc.heavyAtomNames[6] == rd.heavyAtomNames[6],
            "[13C@] equivalent stereoisomers must produce identical canonical ring CH2 names");

    const auto ga = lf::chem::parseSmiles("F[C@]1(Cl)C[C@H](O)C1", true);
    const auto gb = lf::chem::parseSmiles("Cl[C@@]1(F)C[C@H](O)C1", true);
    const auto va = lf::chem::canon::rdkitViewOfGraph(ga, nullptr, /*addHs=*/false);
    const auto vb = lf::chem::canon::rdkitViewOfGraph(gb, nullptr, /*addHs=*/false);
    const auto rka = lf::chem::canon::rankMolAtoms(va);
    const auto rkb = lf::chem::canon::rankMolAtoms(vb);
    require(rka[3] == rkb[3] && rka[6] == rkb[6],
            "deg=4 [C@] with addHs=false must be canonically invariant across substituent order");
  }
  std::printf("PASS canon_rank numSwaps ensureBonds canonical invariance\n");

  // 2. Bounds safety in rdkitViewOfGraph (presetTags > n) & conformerStereoCentres (orders < handed)
  {
    const auto g = lf::chem::parseSmiles("CC", true);
    const std::vector<int> tags = {0, 0, 1, 2};
    const auto v = lf::chem::canon::rdkitViewOfGraph(g, &tags);
    require(v.heavyCount == 2, "rdkitViewOfGraph must not write OOB when presetTags.size() > g.atoms.size()");

    const std::vector<int> handed = {0, 1};
    const std::vector<std::vector<int>> orders = {{1}};
    const auto centres = lf::chem::canon::conformerStereoCentres(g, handed, orders, false);
    require(centres.size() == 2, "conformerStereoCentres must not read OOB when orders.size() < handed.size()");
  }
  std::printf("PASS rdkitViewOfGraph & conformerStereoCentres bounds\n");

  // 3. SmallVec::reserve(c > N) preserves existing inline elements
  {
    lf::chem::canon::SmallVec<int, 4> sv;
    sv.push_back(42);
    sv.push_back(99);
    sv.reserve(8);
    require(sv.size() == 2 && sv[0] == 42 && sv[1] == 99,
            "SmallVec::reserve must preserve existing inline elements when promoting to heap");
    sv.push_back(7);
    require(sv.size() == 3 && sv[2] == 7, "SmallVec::push_back after reserve");
  }
  std::printf("PASS SmallVec::reserve inline migration\n");
  return 0;
}
