// Standalone ASan/UBSan regression test for featurise/rf3_link_chemistry.h:
//   1. resolveOvervalent handles N/O with charge == INT_MIN without signed 32-bit overflow UB.
//   2. Graph::Graph, residueNeighbours, and inferLinkOrder reject self-loop intra-residue bonds,
//      self-loop LinkBonds, non-positive bond orders, and overflowing bond-order sums.
//   3. Positive controls verify standard covalent link chemistry and link order inference.
#include "rf3_link_chemistry.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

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
  // 1. Overflowing bond-order accumulation guarded (no signed int UB in degrees/removeLeaving/restoreBondOrders).
  {
    lf::LinkResidue big{
        "BIG", {"C1", "C2", "C3"}, {"C", "C", "C"},
        {0, 0, 0}, {false, false, false},
        {{0, 1, INT_MAX, false}, {0, 2, 1, false}}, true, {}};
    lf::LinkResidue partner{
        "P1", {"C4"}, {"C"}, {0}, {false}, {}, true, {}};
    require(throwsContaining([&] { (void)lf::linkProductCharges({big, partner}, {{0, 0, 1, 0, 1}}); },
                             "overflow"),
            "linkProductCharges rejects overflowing bond-order sum cleanly");

    // Two inter-residue links with order INT_MAX on one atom (removeLeaving / restoreBondOrders).
    lf::LinkResidue a0{"A0", {"C1"}, {"C"}, {0}, {false}, {}, true, {}};
    lf::LinkResidue a1{"A1", {"C2"}, {"C"}, {0}, {false}, {}, true, {}};
    lf::LinkResidue a2{"A2", {"C3"}, {"C"}, {0}, {false}, {}, true, {}};
    require(throwsContaining([&] {
              (void)lf::linkProductCharges({a0, a1, a2}, {{0, 0, 1, 0, INT_MAX}, {0, 0, 2, 0, INT_MAX}});
            }, "overflow"),
            "two INT_MAX LinkBonds on one atom throw overflow instead of UB");
  }

  // 2. Self-loop intra-residue bond rejected by Graph::Graph, linkProductCharges, and inferLinkOrder.
  {
    lf::LinkResidue selfIntra{
        "SLF", {"C1", "C2"}, {"C", "C"},
        {0, 0}, {false, false},
        {{0, 0, 1, false}}, true, {}};
    require(throwsContaining([&] { (void)lf::linkProductCharges({selfIntra}, {}); }, "self-loop"),
            "linkProductCharges rejects intra-residue self-loop");
    require(throwsContaining([&] { (void)lf::inferLinkOrder(selfIntra, "C1", selfIntra, "C2"); }, "self-loop"),
            "inferLinkOrder rejects intra-residue self-loop");
  }

  // 3. Self-loop LinkBond (ia == ib) rejected.
  {
    lf::LinkResidue r0{
        "OK", {"C1", "H1"}, {"C", "H"},
        {0, 0}, {false, false},
        {{0, 1, 1, false}}, true, {}};
    require(throwsContaining([&] { (void)lf::linkProductCharges({r0}, {{0, 0, 0, 0, 1}}); }, "self-loop"),
            "linkProductCharges rejects self-loop LinkBond");
  }

  // 4. Non-positive bond orders rejected.
  {
    lf::LinkResidue zeroOrd{
        "ZRD", {"C1", "C2"}, {"C", "C"},
        {0, 0}, {false, false},
        {{0, 1, 0, false}}, true, {}};
    require(throwsContaining([&] { (void)lf::linkProductCharges({zeroOrd}, {}); }, "non-positive"),
            "linkProductCharges rejects zero intra-residue bond order");
    require(throwsContaining([&] { (void)lf::inferLinkOrder(zeroOrd, "C1", zeroOrd, "C2"); }, "non-positive"),
            "inferLinkOrder rejects zero intra-residue bond order");

    lf::LinkResidue ok{
        "OK", {"C1"}, {"C"}, {0}, {false}, {}, true, {}};
    require(throwsContaining([&] { (void)lf::linkProductCharges({ok, ok}, {{0, 0, 1, 0, -1}}); }, "non-positive"),
            "linkProductCharges rejects negative LinkBond order");
  }

  // 5. Extreme charge handling: overvalent(INT_MIN) stays UB-free, resolveOvervalent throws
  //    table-range error cleanly, and valid negative charge (-1) on overvalent N displaces H.
  {
    lf::LinkResidue r0{
        "NMIN", {"N1", "H1", "C1"}, {"N", "H", "C"},
        {INT_MIN, 0, 0}, {false, false, false},
        {{0, 1, 1, false}, {0, 2, 1, false}}, true, {}};
    lf::LinkResidue r1{
        "PART", {"C2", "H2"}, {"C", "H"},
        {0, 0}, {false, false},
        {{0, 1, 1, false}}, true, {}};
    std::vector<lf::LinkResidue> rs = {r0, r1};
    std::vector<lf::LinkBond> links = {{0, 0, 1, 0, 1}};
    lf::linkchem::Graph g(rs, links);
    const std::vector<int> deg = g.degrees();
    require(g.overvalent(0, deg), "N with INT_MIN charge is overvalent without signed overflow");
    require(throwsContaining([&] { (void)lf::linkchem::resolveOvervalent(g); },
                             "outside the RDKit valence table"),
            "resolveOvervalent rejects INT_MIN charge cleanly");

    // Valid negative charge (-1) on overvalent N (degree 3 > 3 + (-1) = 2): displaces H1 cleanly.
    lf::LinkResidue rNeg{
        "NNEG", {"N1", "H1", "C1"}, {"N", "H", "C"},
        {-1, 0, 0}, {false, false, false},
        {{0, 1, 1, false}, {0, 2, 1, false}}, true, {}};
    std::vector<lf::LinkResidue> rsNeg = {rNeg, r1};
    lf::linkchem::Graph gNeg(rsNeg, links);
    const std::vector<int> imp = lf::linkchem::resolveOvervalent(gNeg);
    require(!imp.empty() && !gNeg.alive[1],
            "resolveOvervalent displaces H1 on overvalent N with negative formal charge");
  }

  // 6. Positive control: normal covalent link between two CH4-like moieties (displacing leaving H) succeeds.
  {
    lf::LinkResidue r0{
        "MET1", {"C1", "H1", "H2", "H3", "H4"}, {"C", "H", "H", "H", "H"},
        {0, 0, 0, 0, 0}, {false, false, false, false, true},
        {{0, 1, 1, false}, {0, 2, 1, false}, {0, 3, 1, false}, {0, 4, 1, false}}, true, {}};
    lf::LinkResidue r1{
        "MET2", {"C1", "H1", "H2", "H3", "H4"}, {"C", "H", "H", "H", "H"},
        {0, 0, 0, 0, 0}, {false, false, false, false, true},
        {{0, 1, 1, false}, {0, 2, 1, false}, {0, 3, 1, false}, {0, 4, 1, false}}, true, {}};
    const int ord = lf::inferLinkOrder(r0, "C1", r1, "C1");
    require(ord == 1, "inferLinkOrder returns 1 for single covalent link");
    const auto charges = lf::linkProductCharges({r0, r1}, {{0, 0, 1, 0, 1}});
    require(charges.empty(), "neutral C-C covalent link produces no formal charge changes");
  }

  std::printf("PASS rf3_link_chemistry_overflow_test\n");
  return 0;
}
