// Offline regression for bounds validation in inchi_restore.h:
//   - buildRestoreNetwork: negative/out-of-range tautomeric endpoint and g.ordNum,
//     out-of-range/asymmetric/self-loop neighbor indices, valence mismatch
//   - atomsFromComponent: short fixedH, out-of-range/self-loop bonds,
//     out-of-range mobile-group endpoints and stereo-bond indices
//
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all featurise/inchi_restore_bounds_test.cpp -o /tmp/inchi_restore_bounds_test && /tmp/inchi_restore_bounds_test
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "inchi_restore.h"

static bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

static std::vector<lf::chem::inchi::RestoreAtom> makeEthaneAtoms() {
  using namespace lf::chem::inchi;
  std::vector<RestoreAtom> at(2);
  for (int i = 0; i < 2; ++i) {
    at[i].z = 6;
    at[i].symbol = "C";
    at[i].numH = 3;
    at[i].neighbor = {1 - i};
    at[i].bondType = {restore_detail::BOND_SINGLE};
    at[i].valence = 1;
    at[i].chemBondsValence = 1;
  }
  return at;
}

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

  auto runNegEndpoint = [&] {
    auto at = makeEthaneAtoms();
    at[0].endpoint = -1;
    check(throwsRuntime([&] { (void)buildRestoreNetwork(at, {}, 0); }),
          "buildRestoreNetwork rejects negative at[i].endpoint");
  };

  auto runOobNeighbor = [&] {
    {
      auto at = makeEthaneAtoms();
      at[0].neighbor = {-1};
      check(throwsRuntime([&] { (void)buildRestoreNetwork(at, {}, 0); }),
            "buildRestoreNetwork rejects negative neighbor index");
    }
    {
      auto at = makeEthaneAtoms();
      at[0].neighbor = {99};
      check(throwsRuntime([&] { (void)buildRestoreNetwork(at, {}, 0); }),
            "buildRestoreNetwork rejects neighbor index >= n");
    }
  };

  auto runAsymNeighbor = [&] {
    auto at = makeEthaneAtoms();
    at[1].neighbor.clear();
    at[1].bondType.clear();
    at[1].valence = 0;
    at[1].chemBondsValence = 0;
    check(throwsRuntime([&] { (void)buildRestoreNetwork(at, {}, 0); }),
          "buildRestoreNetwork rejects asymmetric neighbor list (k < 0)");
  };

  auto runSelfLoopNeighbor = [&] {
    auto at = makeEthaneAtoms();
    at[0].neighbor = {0};
    at[1].neighbor.clear();
    at[1].bondType.clear();
    at[1].valence = 0;
    at[1].chemBondsValence = 0;
    check(throwsRuntime([&] { (void)buildRestoreNetwork(at, {}, 0); }),
          "buildRestoreNetwork rejects self-loop neighbor without reciprocal edge");
  };

  auto runValenceMismatch = [&] {
    auto at = makeEthaneAtoms();
    at[0].valence = 3;
    check(throwsRuntime([&] { (void)buildRestoreNetwork(at, {}, 0); }),
          "buildRestoreNetwork rejects valence exceeding neighbor/bondType size");
  };

  auto runCompBounds = [&] {
    {
      ParsedComponent comp;
      comp.atoms = {"C", "C"};
      comp.fixedH = {3};
      check(throwsRuntime([&] { (void)atomsFromComponent(comp); }),
            "atomsFromComponent rejects fixedH shorter than atoms");
    }
    {
      ParsedComponent comp;
      comp.atoms = {"C", "C"};
      comp.fixedH = {3, 3};
      comp.bonds = {{-1, 0}};
      check(throwsRuntime([&] { (void)atomsFromComponent(comp); }),
            "atomsFromComponent rejects negative bond endpoint");
    }
    {
      ParsedComponent comp;
      comp.atoms = {"C", "C"};
      comp.fixedH = {3, 3};
      comp.bonds = {{0, 5}};
      check(throwsRuntime([&] { (void)atomsFromComponent(comp); }),
            "atomsFromComponent rejects bond endpoint >= n");
    }
    {
      ParsedComponent comp;
      comp.atoms = {"C", "C"};
      comp.fixedH = {3, 3};
      comp.bonds = {{0, 0}};
      check(throwsRuntime([&] { (void)atomsFromComponent(comp); }),
            "atomsFromComponent rejects self-loop bond");
    }
    {
      ParsedComponent comp;
      comp.atoms = {"C", "O", "O"};
      comp.fixedH = {1, 0, 0};
      comp.bonds = {{0, 1}, {0, 2}};
      comp.groups = {{1, 0, {-1, 1}}};
      check(throwsRuntime([&] { (void)atomsFromComponent(comp); }),
            "atomsFromComponent rejects negative group endpoint");
    }
    {
      ParsedComponent comp;
      comp.atoms = {"C", "O", "O"};
      comp.fixedH = {1, 0, 0};
      comp.bonds = {{0, 1}, {0, 2}};
      comp.groups = {{1, 0, {1, 5}}};
      check(throwsRuntime([&] { (void)atomsFromComponent(comp); }),
            "atomsFromComponent rejects group endpoint >= n");
    }
    {
      ParsedComponent comp;
      comp.atoms = {"C", "C"};
      comp.fixedH = {2, 2};
      comp.bonds = {{0, 1}};
      comp.stereoBonds = {{-1, 1, "+"}};
      check(throwsRuntime([&] { (void)atomsFromComponent(comp); }),
            "atomsFromComponent rejects out-of-range stereo bond endpoint");
    }
  };

  auto runValidSmoke = [&] {
    Parsed p = parseInchi("InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)");
    check(p.components.size() == 1, "parsed acetic acid component");
    auto at = atomsFromComponent(p.components[0]);
    check(at.size() == 4, "acetic acid has 4 heavy atoms");
    auto built = buildRestoreNetwork(at, p.components[0].groups, p.components[0].charge);
    check(built.numTGroups == 1, "acetic acid has 1 tautomeric group");

    // H2 has 0 heavy atoms and fixedH.size() == 1 > 0: must still succeed.
    Parsed h2 = parseInchi("InChI=1S/H2/h1H");
    check(h2.components.size() == 1, "parsed H2 component");
    auto atH2 = atomsFromComponent(h2.components[0]);
    check(atH2.empty(), "H2 component has 0 heavy atoms");
  };

  if (mode == "neg_endpoint") runNegEndpoint();
  else if (mode == "oob_neighbor") runOobNeighbor();
  else if (mode == "asym_neighbor") runAsymNeighbor();
  else if (mode == "self_loop") runSelfLoopNeighbor();
  else if (mode == "valence_mismatch") runValenceMismatch();
  else if (mode == "comp_bounds") runCompBounds();
  else if (mode == "valid_smoke") runValidSmoke();
  else {
    runNegEndpoint();
    runOobNeighbor();
    runAsymNeighbor();
    runSelfLoopNeighbor();
    runValenceMismatch();
    runCompBounds();
    runValidSmoke();
  }

  if (failed) return 1;
  std::cout << "inchi_restore_bounds_test: PASS (" << mode << ")\n";
  return 0;
}
