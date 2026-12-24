// Offline regression for non-finite Y/Z coordinates in rfd4p::chirality::annotate().
// c++ -std=c++17 -O2 rfd4p/featurise/chirality_nonfinite_yz_test.cpp -o /tmp/chirality_nonfinite_yz_test && /tmp/chirality_nonfinite_yz_test
#include "chirality.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

static rfd4p::cif::AtomSite makeChiralLigand(double cy, double cz, double ny, double nz) {
  rfd4p::cif::AtomSite a;
  a.n = 4;
  auto push = [&](const char* name, const char* elem, int z, double x, double y, double zv) {
    a.atomName.push_back(name);
    a.element.push_back(elem);
    a.atomicNumber.push_back(z);
    a.resName.push_back("LIG");
    a.chainId.push_back("L");
    a.insCode.push_back("");
    a.resId.push_back(1);
    a.authSeqId.push_back(1);
    a.charge.push_back(0);
    a.isPolymer.push_back(0);
    a.isAromatic.push_back(0);
    a.chainType.push_back(rfd4p::tables::CT_NON_POLYMER);
    a.x.push_back(x); a.y.push_back(y); a.z.push_back(zv);
  };
  // Carbon C1 bonded to 3 distinct heavy elements (O, N, F) -> valid sp3 center when finite.
  push("C1", "C", 6, 0.0, cy, cz);
  push("O1", "O", 8, 1.0, ny, nz);
  push("N1", "N", 7, 0.0, 1.0, 0.0);
  push("F1", "F", 9, 0.0, 0.0, 1.0);
  return a;
}

int main() {
  const std::vector<rfd4p::cif::Bond> bonds = {
      {0, 1, rfd4p::tables::BT_SINGLE},
      {0, 2, rfd4p::tables::BT_SINGLE},
      {0, 3, rfd4p::tables::BT_SINGLE},
  };
  const rfd4p::cif::Annotations ann;

  // 1. Finite non-planar center gets a nonzero chiralType.
  {
    const auto a = makeChiralLigand(0.0, 0.0, 0.0, 0.0);
    const auto s = rfd4p::chirality::annotate(a, bonds, ann, {});
    assert(s.chiralType[0] == 1 || s.chiralType[0] == 2);
  }

  // 2. Non-finite Y or Z on the center atom must produce chiralType == 0 (never falsely 2).
  for (double bad : {NAN, INFINITY, -INFINITY}) {
    const auto ay = makeChiralLigand(bad, 0.0, 0.0, 0.0);
    assert(rfd4p::chirality::annotate(ay, bonds, ann, {}).chiralType[0] == 0);
    const auto az = makeChiralLigand(0.0, bad, 0.0, 0.0);
    assert(rfd4p::chirality::annotate(az, bonds, ann, {}).chiralType[0] == 0);
  }

  // 3. Non-finite Y or Z on a neighbor atom must also produce chiralType == 0.
  for (double bad : {NAN, INFINITY, -INFINITY}) {
    const auto ny = makeChiralLigand(0.0, 0.0, bad, 0.0);
    assert(rfd4p::chirality::annotate(ny, bonds, ann, {}).chiralType[0] == 0);
    const auto nz = makeChiralLigand(0.0, 0.0, 0.0, bad);
    assert(rfd4p::chirality::annotate(nz, bonds, ann, {}).chiralType[0] == 0);
  }

  std::cout << "rfd4p::chirality non-finite Y/Z tests passed\n";
  return 0;
}
