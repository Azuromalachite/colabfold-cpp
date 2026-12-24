// Offline ASan/UBSan regression for DEFAULT_VALENCE[118] global buffer overflow and empty-molecule iterateCIPRanks OOB.
// c++ -std=c++17 -O2 -fsanitize=address,undefined featurise/canon_rank_bounds_test.cpp -o /tmp/canon_rank_bounds_test && /tmp/canon_rank_bounds_test
#include "chem.h"
#include <cassert>
#include <iostream>

int main() {
  using namespace lf::chem;

  // 1. Periodic table lookup at Z=118 (Og) must stay in bounds (both direct and via rdkitMolecule aromaticity).
  assert(canon::defaultValence(118) == -1);
  assert(canon::outerElectrons(118) == 2);
  assert(canon::commonIsotope(118) == 294);
  Graph g;
  for (int elem : {6, 118, 6}) {
    Atom a; a.element = elem; a.hasHydrogens = true;
    g.atoms.push_back(a);
  }
  g.writtenNeighbours.resize(3);
  auto addBond = [&](int u, int v) {
    int idx = (int)g.bonds.size();
    g.bonds.push_back({u, v, 1.0});
    g.writtenNeighbours[u].push_back(idx);
    g.writtenNeighbours[v].push_back(idx);
  };
  addBond(0, 1); addBond(1, 2); addBond(2, 0);
  const auto mol = canon::rdkitMolecule(g);
  assert(mol.atoms.size() == 3);
  assert(sizeof(canon::DEFAULT_VALENCE) / sizeof(canon::DEFAULT_VALENCE[0]) == 119);

  // 2. Empty molecule must not dereference sortable[0] in iterateCIPRanks.
  const canon::RMolecule emptyMol{};
  const auto emptyCip = canon::assignAtomCIPRanks(emptyMol);
  assert(emptyCip.empty());
  const auto emptyCentres = canon::possibleStereoCentres(Graph{});
  assert(emptyCentres.empty());

  std::cout << "canon_rank bounds and empty-molecule tests passed\n";
  return 0;
}
