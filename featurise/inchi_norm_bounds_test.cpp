// Offline regression for element-table and inpAtomsFrom element bounds in inchi_norm.h:
//   - kElTable lookups (getElValence, getElType, isElAMetal, ifSkipAddH, isotopicMassOf)
//   - inpAtomsFrom rejects unknown elname or out-of-range z before kElTable indexing
//
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all featurise/inchi_norm_bounds_test.cpp -o /tmp/inchi_norm_bounds_test && /tmp/inchi_norm_bounds_test
#include <climits>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "inchi_norm.h"

static bool throwsMessage(const std::function<void()>& fn, const char* expectedSubstr) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(expectedSubstr) != std::string::npos;
  }
}

static lf::chem::inchi::NormInputAtom makeAtom(int z) {
  lf::chem::inchi::NormInputAtom a;
  a.z = z;
  return a;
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

  auto runElTableBounds = [&] {
    using N = norm_detail::N;
    for (int z : {INT_MIN, 0, 125, INT_MAX}) {
      check(N::getAtomicMassFromElnum(z) == 0, "unknown number has no mass");
      check(throwsMessage([&] { (void)N::elementSymbolOf(z); }, "inchi-norm: unknown element"),
            "unknown number has no symbol");
    }
    for (int badZ : {-100, -2, 125, norm_detail::ERR_ELEM, INT_MAX}) {
      check(N::getElType(badZ) == 0, "getElType returns 0 for out-of-range Z");
      check(N::isElAMetal(badZ) == 0, "isElAMetal returns 0 for out-of-range Z");
      check(N::ifSkipAddH(badZ) == 0, "ifSkipAddH returns 0 for out-of-range Z");
      check(N::getElValence(badZ, 0, 0) == 0, "getElValence returns 0 for out-of-range Z");
    }
    check(N::isElAMetal(26) == 1, "Fe (Z=26) remains a metal");
    check(N::isElAMetal(6) == 0, "C (Z=6) remains a non-metal");
    check(N::getElValence(6, 0, 0) == 4, "C neutral valence remains 4");

    NormInputAtom badSym;
    badSym.symbol = "Xx";
    badSym.isotope = 13;
    check(throwsMessage([&] { (void)N::isotopicMassOf(badSym); }, "inchi-norm: unknown element"),
          "isotopicMassOf rejects unknown symbol without OOB kElTable read");

    NormInputAtom badNum;
    badNum.z = 255;
    badNum.isotope = 13;
    check(throwsMessage([&] { (void)N::isotopicMassOf(badNum); }, "inchi-norm: unknown element"),
          "isotopicMassOf rejects out-of-range z without OOB kElTable read");
  };

  auto runInpElemBounds = [&] {
    {
      std::vector<NormInpAtom> atoms(1);
      atoms[0].elname = "Xx";
      check(throwsMessage([&] { (void)inchiNormalizeInp(atoms); }, "inchi-norm: unknown element"),
            "inchiNormalizeInp rejects unknown element symbol");
    }
    {
      std::vector<NormInpAtom> atoms(1);
      atoms[0].elname = "C";
      atoms[0].z = 255;
      check(throwsMessage([&] { (void)inchiNormalizeInp(atoms); }, "inchi-norm: unknown element"),
            "inchiNormalizeInp rejects out-of-range positive z");
    }
    {
      std::vector<NormInpAtom> atoms(1);
      atoms[0].elname = "C";
      atoms[0].z = -5;
      check(throwsMessage([&] { (void)inchiNormalizeInp(atoms); }, "inchi-norm: unknown element"),
            "inchiNormalizeInp rejects negative z");
    }
  };

  auto runValidSmoke = [&] {
    NormInputMol ethanol;
    ethanol.atoms = {makeAtom(6), makeAtom(6), makeAtom(8)};
    ethanol.bonds = {NormInputBond{0, 1, 1}, NormInputBond{1, 2, 1}};
    auto r = inchiNormalize(ethanol);
    check(r.components.size() == 1, "ethanol normalizes to 1 component");
    check(r.components[0].comp.atoms.size() == 3, "ethanol has 3 heavy atoms");

    NormInputMol iso;
    NormInputAtom c13;
    c13.z = 6;
    c13.isotope = 13;
    iso.atoms = {c13};
    auto rIso = inchiNormalize(iso);
    check(rIso.components.size() == 1, "13CH4 normalizes cleanly");

    std::vector<NormInpAtom> methane(1);
    methane[0].z = 6;
    methane[0].numH = 4;
    auto rInp = inchiNormalizeInp(methane);
    check(rInp.components.size() == 1, "valid NormInpAtom normalizes cleanly");
  };

  if (mode == "el_table") runElTableBounds();
  else if (mode == "inp_elem") runInpElemBounds();
  else if (mode == "valid_smoke") runValidSmoke();
  else {
    runElTableBounds();
    runInpElemBounds();
    runValidSmoke();
  }

  if (failed) return 1;
  std::cout << "inchi_norm_bounds_test: PASS (" << mode << ")\n";
  return 0;
}
