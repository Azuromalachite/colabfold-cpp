// Offline regression for bounds validation in inchi_restore.h:
//   - buildRestoreNetwork: negative/out-of-range tautomeric endpoint and g.ordNum,
//     out-of-range/asymmetric/self-loop neighbor indices, valence mismatch
//   - atomsFromComponent: short fixedH, out-of-range/self-loop bonds,
//     out-of-range mobile-group endpoints, stereo-bond and stereo-centre indices
//   - restoreParsed: n <= 1 bypass of stereo bounds and empty fixedH on n == 1
//   - stereoOfParsed / tagsFor / setDirections / fragmentLabels: out-of-range stereo and bond indices
//
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all featurise/inchi_restore_bounds_test.cpp -o /tmp/inchi_restore_bounds_test && /tmp/inchi_restore_bounds_test
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "inchi_fixmobh.h"

// (the refusal by the sentence its case is for: buildRestoreNetwork checks the endpoint and the group
//  ordinal in sequence, so "a runtime_error was thrown" passes with the endpoint guard deleted)
static bool throwsRuntimeWith(const std::function<void()>& fn, const std::string& reason) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(reason) != std::string::npos;
  }
  return false;
}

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
    check(throwsRuntimeWith([&] { (void)buildRestoreNetwork(at, {}, 0); },
                            "an endpoint of no tautomeric group"),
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
    {
      ParsedComponent comp;
      comp.atoms = {"C", "C"};
      comp.fixedH = {2, 2};
      comp.bonds = {{0, 1}};
      comp.stereoBonds = {{0, 0, "+"}};
      check(throwsRuntime([&] { (void)atomsFromComponent(comp); }),
            "atomsFromComponent rejects self-loop stereo bond");
    }
    {
      ParsedComponent comp;
      comp.atoms = {"C", "C"};
      comp.fixedH = {3, 3};
      comp.bonds = {{0, 1}};
      comp.stereoCentres = {{98, "+"}};
      check(throwsRuntime([&] { (void)atomsFromComponent(comp); }),
            "atomsFromComponent rejects stereo centre index >= n");
    }
    {
      ParsedComponent comp;
      comp.atoms = {"C", "C"};
      comp.fixedH = {3, 3};
      comp.bonds = {{0, 1}};
      comp.stereoCentres = {{-1, "+"}};
      check(throwsRuntime([&] { (void)atomsFromComponent(comp); }),
            "atomsFromComponent rejects negative stereo centre index");
    }
  };

  auto runStereoBounds = [&] {
    auto runFullInchi = [](const std::string& inchi) {
      Parsed p = parseInchi(inchi);
      Mol m = restoreParsed(p, nativeRestoreHooks());
      StereoMarks st = stereoOfParsed(p);
      auto tags = tagsFor(m, st.centres);
      (void)rdkitMoleculeOf(m, &tags, st.doubles);
    };

    // Bug 1: out-of-range /t stereo-centre indices (positive and negative)
    check(throwsRuntime([&] { runFullInchi("InChI=1S/C2H6/c1-2/h1-2H3/t99+"); }),
          "end-to-end rejects positive OOB /t stereo centre on C2H6");
    check(throwsRuntime([&] { runFullInchi("InChI=1S/CH4/h1H4/t0+"); }),
          "end-to-end rejects negative OOB /t stereo centre on CH4");
    check(throwsRuntime([&] { runFullInchi("InChI=1S/H2/h1H/t1+"); }),
          "end-to-end rejects /t stereo centre on H2 (n == 0)");
    check(throwsRuntime([&] { (void)stereoOfInchi("InChI=1S/C2H6/c1-2/h1-2H3/t99+"); }),
          "stereoOfInchi rejects positive OOB /t stereo centre");
    check(throwsRuntime([&] { (void)stereoOfInchi("InChI=1S/CH4/h1H4/t0+"); }),
          "stereoOfInchi rejects negative OOB /t stereo centre");

    // Bug 2: n <= 1 bypass of /b stereo-bond validation and empty fixedH on n == 1
    check(throwsRuntime([&] { runFullInchi("InChI=1S/CH4/h1H4/b1-99+"); }),
          "end-to-end rejects positive OOB /b stereo bond on CH4");
    check(throwsRuntime([&] { runFullInchi("InChI=1S/CH4/h1H4/b0-1+"); }),
          "end-to-end rejects negative OOB /b stereo bond on CH4");
    check(throwsRuntime([&] { runFullInchi("InChI=1S/CH4/h1H4/b1-1+"); }),
          "end-to-end rejects self-loop /b stereo bond on CH4");
    check(throwsRuntime([&] { runFullInchi("InChI=1S/H2/h1H/b1-99+"); }),
          "end-to-end rejects OOB /b stereo bond on H2");
    check(throwsRuntime([&] { runFullInchi("InChI=1S/CH4.C2H6/c;1-2/h1H4;1-2H3/b1-99+;"); }),
          "end-to-end rejects OOB /b stereo bond on leading n == 1 component in mixture");
    check(throwsRuntime([&] { (void)stereoOfInchi("InChI=1S/CH4/h1H4/b1-99+"); }),
          "stereoOfInchi rejects positive OOB /b stereo bond on CH4");
    check(throwsRuntime([&] { (void)stereoOfInchi("InChI=1S/H2/h1H/b1-99+"); }),
          "stereoOfInchi rejects OOB /b stereo bond on H2");
    {
      Parsed p;
      ParsedComponent comp;
      comp.atoms = {"C"};
      comp.fixedH = {};
      p.components.push_back(comp);
      check(throwsRuntime([&] { (void)restoreParsed(p, nativeRestoreHooks()); }),
            "restoreParsed rejects n == 1 component with empty fixedH");
    }

    // Direct caller bounds in tagsFor, setDirections, fragmentLabels, and inchiCleanUp
    {
      Mol m;
      m.atoms = {{6, 0, 3, 0}, {6, 0, 3, 0}};
      m.bonds = {{0, 1, 1}};
      check(throwsRuntime([&] { (void)tagsFor(m, {{99, true}}); }),
            "tagsFor rejects stereo centre index >= n");
      check(throwsRuntime([&] { (void)tagsFor(m, {{-1, true}}); }),
            "tagsFor rejects negative stereo centre index");
    }
    {
      Mol m;
      m.atoms = {{6, 0, 3, 0}, {6, 0, 3, 0}};
      m.bonds = {{0, 99, 1}};
      check(throwsRuntime([&] { (void)tagsFor(m, {{0, true}}); }),
            "tagsFor rejects out-of-range mol.bonds endpoint");
    }
    {
      lf::chem::Graph g;
      g.atoms.resize(1);
      check(throwsRuntime([&] { order_detail::setDirections(g, {{0, 99, false, false}}); }),
            "setDirections rejects double mark endpoint >= n");
      check(throwsRuntime([&] { order_detail::setDirections(g, {{-1, 0, false, false}}); }),
            "setDirections rejects negative double mark endpoint");
      check(throwsRuntime([&] { order_detail::setDirections(g, {{0, 0, false, false}}); }),
            "setDirections rejects self-loop double mark");
    }
    {
      lf::chem::Graph g;
      g.atoms.resize(2);
      lf::chem::Bond b;
      b.from = 0;
      b.to = 99;
      b.order = 1;
      g.bonds.push_back(b);
      check(throwsRuntime([&] { order_detail::setDirections(g, {{0, 1, false, false}}); }),
            "setDirections rejects out-of-range graph.bonds endpoint");
    }
    {
      check(throwsRuntime([&] { (void)order_detail::fragmentLabels(2, {{0, 99, 1}}); }),
            "fragmentLabels rejects bond endpoint >= n");
      check(throwsRuntime([&] { (void)order_detail::fragmentLabels(2, {{-1, 0, 1}}); }),
            "fragmentLabels rejects negative bond endpoint");
      check(throwsRuntime([&] { (void)order_detail::fragmentLabels(0, {{0, 0, 1}}); }),
            "fragmentLabels rejects non-empty bonds when n == 0");
      check(throwsRuntime([&] { (void)order_detail::fragmentLabels(-1, {}); }),
            "fragmentLabels rejects negative n");
    }
    {
      Mol m;
      m.atoms = {{7, 0, 2, 0}, {6, 0, 3, 0}};
      m.bonds = {{0, 99, 1}};
      check(throwsRuntime([&] { inchiCleanUp(m); }),
            "inchiCleanUp rejects out-of-range mol.bonds endpoint");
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

    // Valid single-atom, H2, and multi-component stereo mixtures must still restore cleanly.
    for (const char* valid : {
             "InChI=1S/CH4/h1H4",
             "InChI=1S/H2/h1H",
             "InChI=1S/H2.H2N2O2/c;3-1-2-4/h1H;3-4H/b;2-1+",
             "InChI=1S/H2.H3INOPS/c;1-4(2,3)5/h1H;2-3H,5H/t;4-/m.0/s1",
             "InChI=1S/CH4.C4H8/c;1-3-4-2/h1H4;3-4H,1-2H3/b;4-3+",
         }) {
      Parsed vp = parseInchi(valid);
      Mol vm = restoreParsed(vp, nativeRestoreHooks());
      StereoMarks vst = stereoOfParsed(vp);
      auto vtags = tagsFor(vm, vst.centres);
      (void)rdkitMoleculeOf(vm, &vtags, vst.doubles);
    }
  };

  if (mode == "neg_endpoint") runNegEndpoint();
  else if (mode == "oob_neighbor") runOobNeighbor();
  else if (mode == "asym_neighbor") runAsymNeighbor();
  else if (mode == "self_loop") runSelfLoopNeighbor();
  else if (mode == "valence_mismatch") runValenceMismatch();
  else if (mode == "comp_bounds") runCompBounds();
  else if (mode == "stereo_bounds") runStereoBounds();
  else if (mode == "valid_smoke") runValidSmoke();
  else {
    runNegEndpoint();
    runOobNeighbor();
    runAsymNeighbor();
    runSelfLoopNeighbor();
    runValenceMismatch();
    runCompBounds();
    runStereoBounds();
    runValidSmoke();
  }

  if (failed) return 1;
  std::cout << "inchi_restore_bounds_test: PASS (" << mode << ")\n";
  return 0;
}
