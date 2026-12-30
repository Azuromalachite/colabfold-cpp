// Standalone regression test for bond-type, duplicate-neighbor, and bond-symmetry validation in featurise/inchi_norm.h.
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/inchi_norm_symmetry_test.cpp -o /tmp/inchi_norm_symmetry_test && /tmp/inchi_norm_symmetry_test
#include "inchi_norm.h"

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

std::vector<lf::chem::inchi::NormInpAtom> makeNitromethane(bool asymmetric) {
  using lf::chem::inchi::NormInpAtom;
  std::vector<NormInpAtom> atoms(4);
  // 0: CH3-
  atoms[0].z = 6;
  atoms[0].numH = 3;
  atoms[0].neighbors = {1};
  atoms[0].bondTypes = {1};
  // 1: -N+(=O)(O-)
  atoms[1].z = 7;
  atoms[1].charge = 1;
  atoms[1].neighbors = {0, 2, 3};
  atoms[1].bondTypes = {1, 2, 1};
  // 2: =O
  atoms[2].z = 8;
  atoms[2].neighbors = {1};
  atoms[2].bondTypes = {2};
  // 3: -O- (if asymmetric, points to atom 0 instead of atom 1 -> twinIndex(at, 3, 1) == -1 in removeIonPairs)
  atoms[3].z = 8;
  atoms[3].charge = -1;
  atoms[3].neighbors = {asymmetric ? 0 : 1};
  atoms[3].bondTypes = {1};
  return atoms;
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

  auto runAsymNitro = [&] {
    auto asym = makeNitromethane(/*asymmetric=*/true);
    check(throwsRuntime([&] { (void)inchiNormalizeInp(asym); }),
          "inchiNormalizeInp rejects 4-atom asymmetric nitro graph");
    check(throwsRuntime([&] { (void)inchiNormalizeComponent(asym, 0); }),
          "inchiNormalizeComponent rejects 4-atom asymmetric nitro graph");
  };

  auto runBondTypeMismatch = [&] {
    std::vector<NormInpAtom> atoms(2);
    atoms[0].z = 6;
    atoms[0].numH = 3;
    atoms[0].neighbors = {1};
    atoms[0].bondTypes = {1};
    atoms[1].z = 6;
    atoms[1].numH = 2;
    atoms[1].neighbors = {0};
    atoms[1].bondTypes = {2};  // mismatched reciprocal bond order
    check(throwsRuntime([&] { (void)inchiNormalizeInp(atoms); }),
          "inchiNormalizeInp rejects mismatched reciprocal bond types");
  };

  auto runDuplicateNeighbor = [&] {
    std::vector<NormInpAtom> atoms(2);
    atoms[0].z = 6;
    atoms[0].neighbors = {1, 1};
    atoms[0].bondTypes = {1, 1};
    atoms[1].z = 6;
    atoms[1].neighbors = {0, 0};
    atoms[1].bondTypes = {1, 1};
    check(throwsRuntime([&] { (void)inchiNormalizeInp(atoms); }),
          "inchiNormalizeInp rejects duplicate neighbor entries");
  };

  auto runInvalidBondType = [&] {
    for (int badBt : {-1, 0, 5, 99}) {
      std::vector<NormInpAtom> atoms(2);
      atoms[0].z = 6;
      atoms[0].neighbors = {1};
      atoms[0].bondTypes = {badBt};
      atoms[1].z = 6;
      atoms[1].neighbors = {0};
      atoms[1].bondTypes = {badBt};
      check(throwsRuntime([&] { (void)inchiNormalizeInp(atoms); }),
            "inchiNormalizeInp rejects out-of-range bond type");
    }
  };

  auto runValidSmoke = [&] {
    auto valid = makeNitromethane(/*asymmetric=*/false);
    auto r = inchiNormalizeInp(valid);
    check(r.components.size() == 1 && r.components[0].comp.atoms.size() == 4,
          "valid symmetric nitromethane normalizes cleanly");
  };

  if (mode == "asym_nitro") runAsymNitro();
  else if (mode == "bond_mismatch") runBondTypeMismatch();
  else if (mode == "dup_neighbor") runDuplicateNeighbor();
  else if (mode == "bad_bond_type") runInvalidBondType();
  else if (mode == "valid_smoke") runValidSmoke();
  else {
    runAsymNitro();
    runBondTypeMismatch();
    runDuplicateNeighbor();
    runInvalidBondType();
    runValidSmoke();
  }

  if (failed) return 1;
  std::cout << "inchi_norm_symmetry_test: PASS (" << mode << ")\n";
  return 0;
}
