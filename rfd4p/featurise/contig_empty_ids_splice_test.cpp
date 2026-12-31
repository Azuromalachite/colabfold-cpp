// Standalone regression test for applyContig() ids invariant when in.ids is empty and a
// preserved-only run follows the last expandable segment (rfd4p/featurise/contig.h).
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/featurise rfd4p/featurise/contig_empty_ids_splice_test.cpp -o /tmp/contig_empty_ids_splice_test
#include "contig.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

rfd4p::atoms::AtomArray makeTwoChainAtomArray(bool withIds) {
  rfd4p::atoms::AtomArray arr;
  auto pushAtom = [&](const char* chain, int resId, const char* resName, const char* atomName,
                      const char* elem, int z, int entity, double x) {
    arr.site.chainId.push_back(chain);
    arr.site.resId.push_back(resId);
    arr.site.authSeqId.push_back(resId);
    arr.site.atomId.push_back((int)arr.site.n + 1);
    arr.site.insCode.push_back("");
    arr.site.labelAltId.push_back(".");
    arr.site.resName.push_back(resName);
    arr.site.atomName.push_back(atomName);
    arr.site.element.push_back(elem);
    arr.site.atomicNumber.push_back(z);
    arr.site.charge.push_back(0);
    arr.site.hetero.push_back(0);
    arr.site.x.push_back(x);
    arr.site.y.push_back(0.0);
    arr.site.z.push_back(0.0);
    arr.site.bFactor.push_back(0.0);
    arr.site.occupancy.push_back(1.0);
    arr.site.isPolymer.push_back(1);
    arr.site.isAromatic.push_back(0);
    arr.site.isLeavingAtom.push_back(0);
    arr.site.chemCompType.push_back("L-PEPTIDE LINKING");
    arr.site.chainType.push_back(rfd4p::tables::CT_POLYPEPTIDE_L);
    arr.site.labelEntityId.push_back(entity);
    ++arr.site.n;
  };
  pushAtom("A", 1, "ALA", "CA", "C", 6, 1, 0.0);
  pushAtom("B", 1, "GLY", "CA", "C", 6, 2, 5.0);
  if (withIds) arr.ids = rfd4p::cif::computeIds(arr.site, arr.bonds);
  return arr;
}

}  // namespace

int main() {
  int fails = 0;
  auto check = [&](bool cond, const char* msg) {
    if (!cond) {
      std::fprintf(stderr, "FAIL: %s\n", msg);
      ++fails;
    }
  };

  // 1. Input with empty `in.ids` + expandable segment followed by preserved-only chain B run:
  //    atomsAfterLastExp = 2 < totalN = 3. Previously spliceIds left all 8 `ids.*` vectors at
  //    length 2 != 3, breaking AtomArray invariants and crashing subsequent insertExpandableSegment().
  {
    const auto in = makeTwoChainAtomArray(/*withIds=*/false);
    const auto applied = rfd4p::contig::applyContig(in, "A1-1,2-2,/0,B1-1");
    const size_t n = applied.atomArray.n();
    check(n == 3, "assembled array must have 3 atoms (A1, sentinel, B1)");
    check(applied.atomArray.ids.pnUnitId.size() == n, "ids.pnUnitId size must equal n()");
    check(applied.atomArray.ids.chainIid.size() == n, "ids.chainIid size must equal n()");
    check(applied.atomArray.ids.pnUnitIid.size() == n, "ids.pnUnitIid size must equal n()");
    check(applied.atomArray.ids.moleculeId.size() == n, "ids.moleculeId size must equal n()");
    check(applied.atomArray.ids.chainEntity.size() == n, "ids.chainEntity size must equal n()");
    check(applied.atomArray.ids.pnUnitEntity.size() == n, "ids.pnUnitEntity size must equal n()");
    check(applied.atomArray.ids.moleculeEntity.size() == n, "ids.moleculeEntity size must equal n()");
    check(applied.atomArray.ids.moleculeIid.size() == n, "ids.moleculeIid size must equal n()");

    // Downstream insertExpandableSegment() must succeed without throwing "ids.chainIid size mismatch".
    try {
      const auto ext = rfd4p::contig::insertExpandableSegment(
          &applied.atomArray, 1, 1, rfd4p::contig::InsertWhere{2, false, false, "", -1});
      check(ext.n() == 4, "follow-up insertExpandableSegment must yield 4 atoms");
      check(ext.ids.chainIid.size() == 4, "follow-up ids.chainIid must have size 4");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: follow-up insertExpandableSegment threw: %s\n", e.what());
      ++fails;
    }
  }

  // 2. Input with populated `in.ids` still preserves full length and trailing chain B ids.
  {
    const auto in = makeTwoChainAtomArray(/*withIds=*/true);
    const auto applied = rfd4p::contig::applyContig(in, "A1-1,2-2,/0,B1-1");
    const size_t n = applied.atomArray.n();
    check(n == 3, "populated-ids assembled array must have 3 atoms");
    check(applied.atomArray.ids.chainIid.size() == n, "populated-ids chainIid size must equal n()");
    check(applied.atomArray.ids.chainIid[2] == "B_1", "trailing preserved chain B must keep B_1 chainIid");
  }

  if (fails != 0) {
    std::fprintf(stderr, "contig_empty_ids_splice_test: %d failure(s)\n", fails);
    return 1;
  }
  std::printf("contig_empty_ids_splice_test: PASS\n");
  return 0;
}
