#include "../src/oracle.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

void expectThrow(const char* msg, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::cerr << "FAIL (expected throw): " << msg << "\n";
  ++gFails;
}

using rfd4p::metrics::Array;

int addAtom(Array& a, const std::string& chain, int resId, const std::string& resName,
            const std::string& atomName, const std::string& elem, bool isPolymer, bool isProtein,
            float x, float y, float z, int coordGroup = -1) {
  const int idx = a.n++;
  a.coord.push_back(x);
  a.coord.push_back(y);
  a.coord.push_back(z);
  a.resName.push_back(resName);
  a.atomName.push_back(atomName);
  a.element.push_back(elem);
  a.chainId.push_back(chain);
  a.insCode.push_back("");
  a.chainIid.push_back(chain + "_1");
  a.compType.push_back(isPolymer ? "L-PEPTIDE LINKING" : "NON-POLYMER");
  a.cSeq.push_back(resName);
  a.resId.push_back(resId);
  a.tokenId.push_back(idx);
  a.cSec.push_back(0);
  a.isPolymer.push_back(isPolymer ? 1 : 0);
  a.isProtein.push_back(isProtein ? 1 : 0);
  a.atomize.push_back(0);
  a.crd.push_back(0);
  a.internal.push_back(0);
  a.hot.push_back(0);
  a.uii.push_back(0);
  a.hasInput.push_back(0);
  a.seqProb.push_back({});
  a.charge.push_back(0);
  a.coordGroup.push_back(coordGroup);
  a.molIid.push_back(0);
  a.molEntity.push_back(0);
  a.condAt.push_back(-1);
  a.crdsrc.push_back(0);
  a.grafted.push_back(0);
  a.pnUnit.push_back(chain);
  a.crdValue.push_back({NAN, NAN, NAN});
  a.intCrd.push_back({NAN, NAN, NAN});
  return idx;
}

Array makeValidDesign() {
  Array d;
  addAtom(d, "A", 1, "ALA", "N", "N", true, true, 0.0f, 0.0f, 0.0f, 0);
  addAtom(d, "A", 1, "ALA", "CA", "C", true, true, 1.45f, 0.0f, 0.0f, 0);
  addAtom(d, "A", 1, "ALA", "C", "C", true, true, 2.0f, 1.4f, 0.0f, 0);
  addAtom(d, "B", 1, "LIG", "C1", "C", false, false, 5.0f, 0.0f, 0.0f, -1);
  d.bonds = {{0, 1}, {1, 2}};
  d.bondType = {1, 1};
  return d;
}

void testSubsetBounds() {
  const Array valid = makeValidDesign();
  {
    Array a = valid;
    a.n = -1;
    expectThrow("subset rejects negative a.n", [&] { (void)rfd4p::oracle::subset(a, {}); });
  }
  {
    Array a = valid;
    a.coord.pop_back();
    expectThrow("subset rejects short coord", [&] { (void)rfd4p::oracle::subset(a, {0, 1}); });
  }
  {
    Array a = valid;
    expectThrow("subset rejects negative keep index", [&] { (void)rfd4p::oracle::subset(a, {-1}); });
    expectThrow("subset rejects keep index >= n", [&] { (void)rfd4p::oracle::subset(a, {4}); });
  }
  {
    Array a = valid;
    a.bondType.pop_back();
    expectThrow("subset rejects short bondType", [&] { (void)rfd4p::oracle::subset(a, {0, 1, 2}); });
  }
  const Array sub = rfd4p::oracle::subset(valid, {0, 1});
  check(sub.n == 2 && sub.bonds.size() == 1 && sub.bondType.size() == 1,
        "valid subset preserves atoms and bonds");
}

void testUserCcdBlockBounds() {
  const Array valid = makeValidDesign();
  expectThrow("userCcdBlock rejects empty atoms", [&] {
    (void)rfd4p::oracle::userCcdBlock(valid, {});
  });
  expectThrow("userCcdBlock rejects negative atom index", [&] {
    (void)rfd4p::oracle::userCcdBlock(valid, {-1});
  });
  expectThrow("userCcdBlock rejects atom index >= n", [&] {
    (void)rfd4p::oracle::userCcdBlock(valid, {4});
  });
  {
    Array a = valid;
    a.bondType.clear();
    expectThrow("userCcdBlock rejects short bondType", [&] {
      (void)rfd4p::oracle::userCcdBlock(a, {0, 1});
    });
  }
  const std::string cif = rfd4p::oracle::userCcdBlock(valid, {3});
  check(cif.find("data_LIG") == 0, "valid userCcdBlock emits component block");
}

void testAlignToInputFrameBounds() {
  const Array valid = makeValidDesign();
  const std::vector<double> cwiFull(valid.coord.begin(), valid.coord.end());
  std::vector<double> coord(valid.coord.begin(), valid.coord.end());

  // Positive control: empty cwi MUST remain valid
  rfd4p::oracle::alignToInputFrame(valid, {}, coord);
  check(coord.size() == (size_t)valid.n * 3, "alignToInputFrame allows empty cwi");

  // Short coord
  {
    std::vector<double> shortCoord(3, 0.0);
    expectThrow("alignToInputFrame rejects short coord", [&] {
      rfd4p::oracle::alignToInputFrame(valid, cwiFull, shortCoord);
    });
  }
  // Non-empty short cwi
  {
    std::vector<double> shortCwi(3, 0.0);
    expectThrow("alignToInputFrame rejects short non-empty cwi", [&] {
      rfd4p::oracle::alignToInputFrame(valid, shortCwi, coord);
    });
  }
  // Short coordGroup
  {
    Array bad = valid;
    bad.coordGroup.pop_back();
    expectThrow("alignToInputFrame rejects short coordGroup", [&] {
      rfd4p::oracle::alignToInputFrame(bad, cwiFull, coord);
    });
  }
  // Positive control with full cwi
  rfd4p::oracle::alignToInputFrame(valid, cwiFull, coord);
  check(std::isfinite(coord[0]), "alignToInputFrame succeeds on valid anchors");
}

void testLigandPrepareAndRefoldingMetricsBounds() {
  const Array valid = makeValidDesign();
  const std::vector<double> fullCoord(valid.coord.begin(), valid.coord.end());

  // ligandCentroidDistance bounds
  {
    expectThrow("ligandCentroidDistance rejects short gt", [&] {
      (void)rfd4p::oracle::ligandCentroidDistance(valid, {0.0, 0.0, 0.0}, fullCoord);
    });
    expectThrow("ligandCentroidDistance rejects short pred", [&] {
      (void)rfd4p::oracle::ligandCentroidDistance(valid, fullCoord, {0.0, 0.0, 0.0});
    });
    Array badBond = valid;
    badBond.bonds.push_back({0, 99});
    badBond.bondType.push_back(1);
    expectThrow("ligandCentroidDistance rejects OOB bond endpoint", [&] {
      (void)rfd4p::oracle::ligandCentroidDistance(badBond, fullCoord, fullCoord);
    });
    const auto vals = rfd4p::oracle::ligandCentroidDistance(valid, fullCoord, fullCoord);
    check(vals.size() == 1 && std::fabs(vals[0].second) < 1e-12,
          "valid ligandCentroidDistance returns 0 on identical coords");
  }

  // prepare & prepareAf2 bounds
  {
    rfd4p::oracle::Spec af3Spec = rfd4p::oracle::af3Specs()[0];
    Array badBond = valid;
    badBond.bonds.push_back({-1, 0});
    badBond.bondType.push_back(1);
    expectThrow("prepare rejects OOB bond endpoint", [&] {
      (void)rfd4p::oracle::prepare(badBond, af3Spec, "t", 0, {});
    });

    // Protein-only array for prepareAf2
    Array prot = rfd4p::oracle::subset(valid, {0, 1, 2});
    rfd4p::oracle::Spec af2Spec = rfd4p::oracle::af2Specs()[0];
    // Empty cwi MUST remain valid
    const auto pOk = rfd4p::oracle::prepareAf2(prot, af2Spec, "t", {});
    check(!pOk.job.empty(), "prepareAf2 allows empty cwi");
    // Short non-empty cwi must throw
    expectThrow("prepareAf2 rejects short non-empty cwi", [&] {
      (void)rfd4p::oracle::prepareAf2(prot, af2Spec, "t", {0.0, 0.0, 0.0});
    });
    Array protBadBond = prot;
    protBadBond.bonds.push_back({0, 10});
    protBadBond.bondType.push_back(1);
    expectThrow("prepareAf2 rejects OOB bond endpoint", [&] {
      (void)rfd4p::oracle::prepareAf2(protBadBond, af2Spec, "t", {});
    });
  }

  // refoldingMetrics rejects r.coord larger than refold.coord
  {
    rfd4p::oracle::Refold r;
    r.spec = &rfd4p::oracle::af3Specs()[0];
    r.design = valid;
    r.coord.assign((size_t)valid.n * 3 + 3, 0.0);
    expectThrow("refoldingMetrics rejects oversized r.coord", [&] {
      (void)rfd4p::oracle::refoldingMetrics(r, {}, {});
    });
    r.coord.assign(valid.coord.begin(), valid.coord.end());
    r.cwi = {0.0, 0.0, 0.0};
    expectThrow("refoldingMetrics rejects short non-empty cwi", [&] {
      (void)rfd4p::oracle::refoldingMetrics(r, {}, {});
    });
    r.cwi.clear();
    const auto m = rfd4p::oracle::refoldingMetrics(r, {}, {});
    check(m.empty(), "refoldingMetrics succeeds cleanly with valid coord and empty cwi");
  }
}

}  // namespace

int main() {
  testSubsetBounds();
  testUserCcdBlockBounds();
  testAlignToInputFrameBounds();
  testLigandPrepareAndRefoldingMetricsBounds();

  if (gFails != 0) {
    std::cerr << "oracle_subset_align_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "oracle_subset_align_bounds_test PASSED\n";
  return 0;
}
