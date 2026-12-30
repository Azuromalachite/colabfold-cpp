// Standalone ASan/UBSan regression test for rfd4p/featurise/atoms.h:
// 1) computeTokenBondFeatures with non-trailing borrower tokens & invalid insertionSourceIdx
// 2) slice() & concat() annotation width/size mismatches.
// Build:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/featurise rfd4p/featurise/atoms_bond_concat_bounds_test.cpp -o /tmp/atoms_bond_concat_bounds_test && /tmp/atoms_bond_concat_bounds_test
#include "atoms.h"
#include <cassert>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using rfd4p::atoms::AtomArray;

AtomArray makeSimpleArray(int nRes, int baseResId = 1) {
  AtomArray a;
  a.site.n = (size_t)nRes;
  a.site.x.assign(nRes, 0.0);
  a.site.y.assign(nRes, 0.0);
  a.site.z.assign(nRes, 0.0);
  a.site.bFactor.assign(nRes, 1.0);
  a.site.occupancy.assign(nRes, 1.0);
  a.site.charge.assign(nRes, 0);
  a.site.resId.resize(nRes);
  a.site.authSeqId.resize(nRes);
  a.site.atomName.assign(nRes, "CA");
  a.site.resName.assign(nRes, "ALA");
  a.site.element.assign(nRes, "C");
  a.site.chainId.assign(nRes, "A");
  a.site.insCode.assign(nRes, "");
  a.site.chainType.assign(nRes, 0);
  a.site.isPolymer.assign(nRes, 1);
  a.site.hetero.assign(nRes, 0);
  a.site.labelEntityId.assign(nRes, 1);
  a.isProtein.assign(nRes, 1);
  a.isDna.assign(nRes, 0);
  a.isRna.assign(nRes, 0);
  a.isNucleicAcid.assign(nRes, 0);
  a.ids.chainIid.assign(nRes, "A_1");
  a.ids.moleculeIid.assign(nRes, 0);
  a.atomize.assign(nRes, 0);
  a.insertionSourceIdx.assign(nRes, -1);
  for (int i = 0; i < nRes; ++i) {
    a.site.resId[i] = baseResId + i;
    a.site.authSeqId[i] = baseResId + i;
  }
  return a;
}

bool throwsRuntime(const std::function<void()>& fn) {
  try { fn(); return false; } catch (const std::runtime_error&) { return true; }
}

}  // namespace

int main() {
  // 1. Borrower at token 0 pointing to direct token 1, with bond between direct tokens 1 and 2.
  //    Previously heap-OOB-wrote dMaskPtr[t1 * nDirect + t2] because t2=2 >= nDirect=2.
  for (bool fillGaps : {false, true}) {
    AtomArray a = makeSimpleArray(3);
    a.insertionSourceIdx = {1, -1, -1};
    a.site.atomName = {"CA", "SG", "SG"};
    a.site.resName = {"ALA", "CYS", "CYS"};
    a.bonds.push_back({1, 2, 1});
    const auto f = rfd4p::atoms::computeTokenBondFeatures(a, 64, fillGaps);
    assert(f.n == 3);
    assert(f.bondMask[1 * 3 + 2] == 1 && f.bondMask[2 * 3 + 1] == 1);
    assert(f.bondOrder[1 * 3 + 2] == 1 && f.bondOrder[2 * 3 + 1] == 1);
    assert(f.pathLength[1 * 3 + 2] == 1 && f.pathLength[2 * 3 + 1] == 1);
    assert(f.bondMask[0 * 3 + 1] == 0 && f.bondMask[0 * 3 + 2] == 0);
  }

  // 1b. Interleaved borrowers with fillResIdGaps=true AND out-of-range bond endpoints:
  //     must use the same validated molecular graph in direct-edge, connectivity, and path passes.
  for (bool fillGaps : {false, true}) {
    AtomArray a = makeSimpleArray(5);
    // Tokens: 0 (direct, res 1), 1 (borrower -> 0, res 2), 2 (direct, res 3),
    //         3 (borrower -> 2, res 4), 4 (direct, res 5).
    a.insertionSourceIdx = {-1, 0, -1, 2, -1};
    a.site.atomName = {"SG", "CA", "SG", "CA", "SG"};
    a.site.resName = {"CYS", "ALA", "CYS", "ALA", "CYS"};
    a.bonds.push_back({0, 2, 1});
    a.bonds.push_back({2, 4, 1});
    a.bonds.push_back({-1, 2, 1});   // out-of-range negative endpoint
    a.bonds.push_back({0, 99, 1});   // out-of-range upper endpoint
    const auto f = rfd4p::atoms::computeTokenBondFeatures(a, 64, fillGaps);
    assert(f.n == 5);
    assert(f.bondMask[0 * 5 + 2] == 1 && f.bondMask[2 * 5 + 4] == 1);
    assert(f.pathLength[0 * 5 + 2] == 1 && f.pathLength[2 * 5 + 4] == 1);
    assert(f.pathLength[0 * 5 + 4] == 2 && f.pathLength[4 * 5 + 0] == 2);
    // Borrowers inherit from their direct source tokens without corrupting direct rows.
    assert(f.bondMask[1 * 5 + 2] == 0 && f.bondMask[3 * 5 + 4] == 0);
  }

  // 2. Invalid insertionSourceIdx (out of range, negative < -1, or borrower->borrower) must throw.
  {
    AtomArray a = makeSimpleArray(3);
    a.insertionSourceIdx = {99, -1, -1};
    assert(throwsRuntime([&] { (void)rfd4p::atoms::computeTokenBondFeatures(a, 64, false); }));
    a.insertionSourceIdx = {-2, -1, -1};
    assert(throwsRuntime([&] { (void)rfd4p::atoms::computeTokenBondFeatures(a, 64, false); }));
    a.insertionSourceIdx = {1, 2, -1};  // token 0 borrows from borrower token 1
    assert(throwsRuntime([&] { (void)rfd4p::atoms::computeTokenBondFeatures(a, 64, false); }));
  }

  // 3. concat() with mixed 1-wide vs 3-wide float annotation must throw rather than OOB-read.
  {
    AtomArray p0 = makeSimpleArray(4, 1);
    AtomArray p1 = makeSimpleArray(4, 5);
    p0.ann.floats["custom_f"].assign(4, 1.0);
    p1.ann.floats["custom_f"].assign(12, 2.0);
    assert(throwsRuntime([&] { (void)rfd4p::atoms::concat({p0, p1}); }));
  }

  // 4. slice() on malformed short annotation must not insert empty map entry that crashes concat().
  {
    AtomArray p0 = makeSimpleArray(4, 1);
    p0.ann.strings["bad_str"] = {"only_one"};  // wrong length != 4
    const AtomArray s0 = rfd4p::atoms::slice(p0, 0, 2);
    assert(s0.ann.strings.find("bad_str") == s0.ann.strings.end());
    const AtomArray s1 = rfd4p::atoms::slice(p0, std::vector<int>{0, 1});
    assert(s1.ann.strings.find("bad_str") == s1.ann.strings.end());
    AtomArray p1 = makeSimpleArray(2, 5);
    p1.ann.strings["bad_str"] = {"a", "b"};
    const AtomArray merged = rfd4p::atoms::concat({s0, p1});
    assert(merged.n() == 4);
    assert(merged.ann.strings.at("bad_str").size() == 4);
  }

  std::printf("PASS atoms_bond_concat_bounds_test\n");
  return 0;
}
