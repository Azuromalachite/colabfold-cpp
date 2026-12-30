// Standalone regression test for neighbor, bond, and fixedH bounds in featurise/inchi_canon.h.
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/inchi_canon_bounds_test.cpp -o /tmp/inchi_canon_bounds_test && /tmp/inchi_canon_bounds_test
#include "inchi_canon.h"

#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

}  // namespace

int main(int argc, char** argv) {
  using namespace lf::chem::inchi;
  const std::string mode = argc > 1 ? argv[1] : "all";
  int failed = 0;
  auto check = [&](bool ok, const char* msg) {
    if (!ok) {
      std::cerr << "FAIL: " << msg << "\n";
      ++failed;
    }
  };

  auto runCanonNeighbors = [&] {
    // Negative neighbor index (wraps to 65535 in U16 neighList -> OOB read in nRank).
    {
      Comp comp;
      comp.atoms.resize(2);
      comp.atoms[0].z = 6;
      comp.atoms[0].neighbors = {-1};
      comp.atoms[1].z = 6;
      comp.atoms[1].neighbors = {0};
      check(throwsRuntime([&] { (void)canonicalNumbering(comp); }),
            "canonicalNumbering rejects negative neighbor index");
    }
    // Out-of-range neighbor index >= numAtoms.
    {
      Comp comp;
      comp.atoms.resize(2);
      comp.atoms[0].z = 6;
      comp.atoms[0].neighbors = {99};
      comp.atoms[1].z = 6;
      comp.atoms[1].neighbors = {0};
      check(throwsRuntime([&] { (void)canonicalNumbering(comp); }),
            "canonicalNumbering rejects neighbor index >= numAtoms");
    }
    // Self-loop neighbor j == i.
    {
      Comp comp;
      comp.atoms.resize(2);
      comp.atoms[0].z = 6;
      comp.atoms[0].neighbors = {0};
      comp.atoms[1].z = 6;
      comp.atoms[1].neighbors = {0};
      check(throwsRuntime([&] { (void)canonicalNumbering(comp); }),
            "canonicalNumbering rejects self-loop neighbor");
    }
  };

  auto runSortKeyBonds = [&] {
    OrderComponent valid;
    valid.atoms = {"C", "C"};
    valid.bonds = {{0, 1}};
    valid.fixedH = {3, 3};

    // Bond endpoint >= n -> OOB write in inchiSortKey nb[bd.first].
    {
      OrderComponent bad = valid;
      bad.bonds = {{0, 50}};
      check(throwsRuntime([&] { (void)orderComponents({bad, valid}); }),
            "orderComponents rejects bond endpoint >= n");
    }
    // Negative bond endpoint -> OOB write in inchiSortKey.
    {
      OrderComponent bad = valid;
      bad.bonds = {{-1, 0}};
      check(throwsRuntime([&] { (void)orderComponents({bad, valid}); }),
            "orderComponents rejects negative bond endpoint");
    }
    // Self-loop bond -> rejected.
    {
      OrderComponent bad = valid;
      bad.bonds = {{1, 1}};
      check(throwsRuntime([&] { (void)orderComponents({bad, valid}); }),
            "orderComponents rejects self-loop bond");
    }
  };

  auto runSortKeyFixedH = [&] {
    // Two components with matching formula/connectivity so compINChI2 reaches numHPerAtom[i];
    // short fixedH on one component triggers OOB read in compINChI2 without the fixedH length guard.
    OrderComponent c1;
    c1.atoms = {"C", "C"};
    c1.bonds = {{0, 1}};
    c1.fixedH = {3};  // shorter than atoms.size() == 2

    OrderComponent c2;
    c2.atoms = {"C", "C"};
    c2.bonds = {{0, 1}};
    c2.fixedH = {3, 0};

    check(throwsRuntime([&] { (void)orderComponents({c1, c2}); }),
          "orderComponents rejects fixedH shorter than atoms");
  };

  auto runValidSmoke = [&] {
    // Valid ethane canonicalNumbering.
    Comp ethane;
    ethane.atoms.resize(2);
    ethane.atoms[0].z = 6;
    ethane.atoms[0].numH = 3;
    ethane.atoms[0].neighbors = {1};
    ethane.atoms[1].z = 6;
    ethane.atoms[1].numH = 3;
    ethane.atoms[1].neighbors = {0};
    Numbering num = canonicalNumbering(ethane);
    check(num.rank.size() == 2, "valid ethane canonicalNumbering returns 2 ranks");

    // Valid orderComponents including H2 (atoms empty, fixedH non-empty).
    OrderComponent ch4;
    ch4.atoms = {"C"};
    ch4.fixedH = {4};
    OrderComponent h2;
    h2.atoms = {};
    h2.fixedH = {2};
    auto ord = orderComponents({h2, ch4});
    check(ord.size() == 2 && ord[0] == 1 && ord[1] == 0,
          "valid orderComponents orders CH4 before H2");
  };

  if (mode == "canon_neighbors") runCanonNeighbors();
  else if (mode == "sortkey_bonds") runSortKeyBonds();
  else if (mode == "sortkey_fixedh") runSortKeyFixedH();
  else if (mode == "valid_smoke") runValidSmoke();
  else {
    runCanonNeighbors();
    runSortKeyBonds();
    runSortKeyFixedH();
    runValidSmoke();
  }

  if (failed) return 1;
  std::cout << "inchi_canon_bounds_test: PASS (" << mode << ")\n";
  return 0;
}
