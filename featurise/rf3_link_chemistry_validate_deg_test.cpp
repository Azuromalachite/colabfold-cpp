// Regression test for linkchem::validate() in featurise/rf3_link_chemistry.h:
// For an impacted atom with bond-order sum deg in [9, 12], the implicit-H
// probe loop (h = 1..4) must stop at deg + h <= 12 instead of calling
// rdkitValidValenceView(el, q, 13..16) and throwing "outside the RDKit valence
// table" instead of the expected "unresolved link valence" error.
//
// Compile & run:
//   c++ -std=c++17 -O1 -Wall -Wextra -ffp-contract=off \
//     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
//     -fsanitize=undefined -fno-sanitize-recover=all -Ifeaturise \
//     featurise/rf3_link_chemistry_validate_deg_test.cpp -o /tmp/rf3_val_deg && /tmp/rf3_val_deg
#include "rf3_link_chemistry.h"

#include <cstdio>
#include <cstdlib>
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

void checkHypervalentDeg(int deg) {
  // Build two single-residue graphs where residue 0 atom 0 ("X", element "Xe" or "C")
  // has total bond-order sum `deg` in [9, 12] via intra-residue bonds + one inter-residue link.
  // Pick element "C" (charge 0): valid valences are {4}, so deg in 9..12 is invalid
  // and cannot be completed by adding 1..4 implicit hydrogens.
  lf::LinkResidue r0;
  r0.code = "R0";
  r0.names.push_back("C0");
  r0.elements.push_back("C");
  r0.charges.push_back(0);
  r0.leaving.push_back(false);
  // Add (deg - 1) single bonds to inert non-leaving F neighbors inside r0,
  // plus 1 inter-residue single bond to r1/F0 so total degree == deg.
  for (int k = 1; k < deg; ++k) {
    r0.names.push_back("F" + std::to_string(k));
    r0.elements.push_back("F");
    r0.charges.push_back(0);
    r0.leaving.push_back(false);
    r0.bonds.push_back({0, k, 1, false});
  }

  lf::LinkResidue r1;
  r1.code = "R1";
  r1.names = {"F0"};
  r1.elements = {"F"};
  r1.charges = {0};
  r1.leaving = {false};

  std::vector<lf::LinkResidue> residues = {r0, r1};
  std::vector<lf::LinkBond> links = {{0, 0, 1, 0, 1}};

  bool caught = false;
  try {
    (void)lf::linkProductCharges(residues, links);
  } catch (const std::runtime_error& e) {
    caught = true;
    const std::string what = e.what();
    require(what.find("unresolved link valence") != std::string::npos,
            ("expected 'unresolved link valence' for deg=" + std::to_string(deg) +
             ", got: " + what).c_str());
    require(what.find("outside the RDKit valence table") == std::string::npos,
            ("unexpected valence-table overflow error for deg=" + std::to_string(deg) +
             ": " + what).c_str());
  }
  require(caught, "expected linkProductCharges to throw for hypervalent C");
}

}  // namespace

int main() {
  for (int deg = 9; deg <= 12; ++deg) checkHypervalentDeg(deg);

  // Also verify deg = 13 STILL throws "outside the RDKit valence table" (direct probe).
  {
    bool caught = false;
    try {
      (void)lf::rdkitValidValence("C", 0, 13);
    } catch (const std::runtime_error& e) {
      caught = true;
      require(std::string(e.what()).find("outside the RDKit valence table") != std::string::npos,
              "deg=13 direct call should still report outside the RDKit valence table");
    }
    require(caught, "deg=13 must throw");
  }

  std::printf("PASS rf3_link_chemistry_validate_deg_test (deg=9..12 + deg=13 control)\n");
  return 0;
}
