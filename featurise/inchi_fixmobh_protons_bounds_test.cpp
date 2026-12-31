// Standalone ASan/UBSan regression test for protons & fillOutCmp2mh bounds/overflow guards in featurise/inchi_fixmobh.h:
//   1. fillOutCmp2mh(): rev.atoms shorter than at2 throws std::out_of_range instead of heap OOB.
//   2. protons_detail::inpAtomOf(): valence < 0, > MAXVAL, > neighbor.size(), > bondType.size() throws std::out_of_range.
//   3. protons_detail::hasChargedNeighbor() & addRemoveProtonsRestr(): invalid valence, OOB neighbor index, and
//      totals[ATTOT_TOT_CHARGE] - nNumProtAddedByRestr signed int32 overflow.
//   4. restoreProtonsWithCache(): numProt -= r.removedProtons signed int32 overflow.
//   5. Valid clean controls pass without false positives.
//
// Compile & run:
//   g++ -std=c++20 -O0 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/inchi_fixmobh_protons_bounds_test.cpp -o /tmp/ifm_prot && /tmp/ifm_prot
#include "inchi_fixmobh.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace lf::chem::inchi;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Ex, class Fn>
void expectThrowsContaining(Fn&& fn, const char* needle, const char* label) {
  try {
    fn();
  } catch (const Ex& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return;
    std::fprintf(stderr, "FAIL (%s): unexpected message: %s\n", label, e.what());
    std::exit(1);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (%s): wrong exception type: %s\n", label, e.what());
    std::exit(1);
  }
  std::fprintf(stderr, "FAIL (%s): expected exception containing '%s'\n", label, needle);
  std::exit(1);
}

}  // namespace

int main() {
  // 1. fillOutCmp2mh() with rev.atoms shorter than at2.
  {
    std::vector<fixmobh_detail::TiGroup> ti;
    std::vector<int> fixedH = {0, 0};
    std::vector<RestoreAtom> at2(2);
    std::vector<ValAt> pVA(2);
    fixmobh_detail::NormCompView rev;
    rev.atoms.resize(1);
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)fixmobh_detail::fillOutCmp2mh(ti, fixedH, at2, pVA, rev, 0); },
        "rev.atoms shorter", "fillOutCmp2mh short rev.atoms");

    rev.atoms.resize(2);
    const auto cmp = fixmobh_detail::fillOutCmp2mh(ti, fixedH, at2, pVA, rev, 0);
    require(cmp.bHasDifference == 0, "valid equal-length rev.atoms must compare cleanly");
  }

  // 2. protons_detail::inpAtomOf() valence bounds (prevents stack overflow on x.neighbor/bond_type).
  {
    RestoreAtom negVal;
    negVal.valence = -1;
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)protons_detail::inpAtomOf(negVal, 0, 0); },
        "RestoreAtom valence out of range", "inpAtomOf negative valence");

    RestoreAtom hugeVal;
    hugeVal.valence = norm_detail::MAXVAL + 5;
    hugeVal.neighbor.assign((size_t)hugeVal.valence, 0);
    hugeVal.bondType.assign((size_t)hugeVal.valence, 1);
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)protons_detail::inpAtomOf(hugeVal, 0, 0); },
        "RestoreAtom valence out of range", "inpAtomOf valence > MAXVAL");

    RestoreAtom shortNb;
    shortNb.valence = 2;
    shortNb.neighbor = {1};
    shortNb.bondType = {1, 1};
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)protons_detail::inpAtomOf(shortNb, 0, 0); },
        "RestoreAtom valence out of range", "inpAtomOf valence > neighbor.size()");

    RestoreAtom shortBt;
    shortBt.valence = 2;
    shortBt.neighbor = {1, 2};
    shortBt.bondType = {1};
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)protons_detail::inpAtomOf(shortBt, 0, 0); },
        "RestoreAtom valence out of range", "inpAtomOf valence > bondType.size()");
  }

  // 3. hasChargedNeighbor() & addRemoveProtonsRestr(): valence/neighbor bounds & int32 subtraction overflow.
  {
    norm_detail::Atoms at(2);
    at[0].valence = norm_detail::MAXVAL + 1;
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)protons_detail::hasChargedNeighbor(at, 0); },
        "atom valence out of range", "hasChargedNeighbor valence > MAXVAL");

    at[0].valence = 1;
    at[0].neighbor[0] = 99;
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)protons_detail::hasChargedNeighbor(at, 0); },
        "neighbor atom index out of range", "hasChargedNeighbor OOB neighbor");

    int numProt = -1;
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)addRemoveProtonsRestr(at, 2, numProt, 0, 0, 0); },
        "neighbor atom index out of range", "addRemoveProtonsRestr OOB neighbor");

    at[0].valence = -1;
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)addRemoveProtonsRestr(at, 2, numProt, 0, 0, 0); },
        "atom valence out of range", "addRemoveProtonsRestr negative valence");

    // Signed int32 overflow in totals[ATTOT_TOT_CHARGE] - nNumProtAddedByRestr:
    // totals[ATTOT_TOT_CHARGE] == 1 and nNumProtAddedByRestr == INT32_MIN previously overflowed int32.
    norm_detail::Atoms chg(1);
    chg[0].el_number = 7;  // N
    chg[0].valence = 0;
    chg[0].num_H = 4;
    chg[0].charge = 1;
    int protNeg = -1;
    (void)addRemoveProtonsRestr(chg, 1, protNeg, INT32_MIN, 0, 0);

    chg[0].charge = -1;
    chg[0].num_H = 0;
    int protPos = 1;
    (void)addRemoveProtonsRestr(chg, 1, protPos, INT32_MAX, 0, 0);
  }

  // 4. restoreProtonsWithCache() signed int32 overflow on numProt -= r.removedProtons.
  {
    Parsed parsed;
    parsed.protons = INT32_MIN;
    ParsedComponent comp;
    comp.atoms = {"C"};
    parsed.components.push_back(comp);

    RestoreAtom a;
    a.z = 6;
    a.symbol = "C";
    a.numH = 4;
    a.valence = 0;
    a.chemBondsValence = 0;
    std::vector<std::vector<RestoreAtom>> restored = {{a}};
    std::vector<int> byRevrs = {0};

    std::vector<fixmobh_detail::ReInchifyCacheEntry> cache;
    cache.push_back({{a}, norm_detail::ReInchified{1, 0, 0}});

    expectThrowsContaining<std::overflow_error>(
        [&] { (void)restoreProtonsWithCache(parsed, restored, byRevrs, &cache); },
        "proton count overflows int32", "restoreProtonsWithCache INT32_MIN - 1 overflow");
  }

  std::printf("PASS inchi_fixmobh_protons_bounds_test\n");
  return 0;
}
