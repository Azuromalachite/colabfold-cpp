/* Regression tests for flankingBondAtoms() bounds & partial-ids safety in
 * rfd4p/featurise/contig.h (complementary to #601):
 *   1. Partial `ids` returned by applyContig() on empty in.ids with a trailing
 *      preserved run must not trigger heap OOB in flankingBondAtoms().
 *   2. Out-of-range sentinelIdx (< 0 or >= a.n()) must throw std::out_of_range.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -I. -Ifeaturise -Irfd4p/featurise \
 *     rfd4p/featurise/contig_flanking_bounds_test.cpp -o /tmp/ctg_fl && /tmp/ctg_fl
 */
#include "contig.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace rfd4p;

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

atoms::AtomArray makeTwoChainProtein() {
  atoms::AtomArray a;
  auto addRes = [&](const std::string& cid, int eid, int rid) {
    for (const char* nm : {"N", "CA", "C", "O"}) {
      a.site.chainId.push_back(cid);
      a.site.resName.push_back("ALA");
      a.site.atomName.push_back(nm);
      a.site.element.push_back(std::string(1, nm[0]));
      a.site.x.push_back((double)rid);
      a.site.y.push_back(0.0);
      a.site.z.push_back(0.0);
      a.site.hetero.push_back(0);
      a.site.resId.push_back(rid);
      a.site.authSeqId.push_back(rid);
      a.site.insCode.push_back("");
      a.site.occupancy.push_back(1.0);
      a.site.bFactor.push_back(0.0);
      a.site.charge.push_back(0);
      a.site.atomicNumber.push_back(6);
      a.site.isAromatic.push_back(0);
      a.site.isLeavingAtom.push_back(0);
      a.site.chemCompType.push_back("L-PEPTIDE LINKING");
      a.site.chainType.push_back(tables::CT_POLYPEPTIDE_L);
      a.site.isPolymer.push_back(1);
      a.site.labelEntityId.push_back(eid);
      a.site.atomId.push_back((int)a.site.chainId.size());
      a.site.labelAltId.push_back(".");
    }
  };
  addRes("A", 1, 1);
  addRes("A", 1, 2);
  addRes("B", 2, 1);
  addRes("B", 2, 2);
  a.site.n = a.site.chainId.size();
  return a;
}

}  // namespace

int main() {
  const atoms::AtomArray in = makeTwoChainProtein();  // in.ids is empty
  auto res = contig::applyContig(in, "A1-2, 10-10, /0, B1-2");
  require(res.atomArray.n() == 17, "expected 17 atoms");
  require(res.atomArray.ids.chainIid.size() < res.atomArray.n(), "partial ids reproduced");

  const auto fl = contig::flankingBondAtoms(res.atomArray, 12);
  (void)fl;
  expectThrows<std::out_of_range>([&] { (void)contig::flankingBondAtoms(res.atomArray, -1); },
                                  "flankingBondAtoms negative sentinelIdx");
  expectThrows<std::out_of_range>([&] { (void)contig::flankingBondAtoms(res.atomArray, 17); },
                                  "flankingBondAtoms sentinelIdx >= n");

  std::printf("PASS contig_flanking_bounds_test\n");
  return 0;
}
