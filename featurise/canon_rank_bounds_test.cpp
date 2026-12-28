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

  // 3. countSwaps must reject mismatched vector sizes and countSwapsChecked must reject missing elements.
  {
    bool threw = false;
    try { (void)canon::countSwaps({1, 2, 3}, {1, 2}); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)canon::countSwaps({1, 2}, {1, 2, 3}); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    int ref[3] = {1, 2, 3}, probe[3] = {1, 2, 99};
    threw = false;
    try { (void)canon::countSwapsChecked(ref, probe, 3); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
  }

  // 4. rankMolAtoms must not overflow probe[8] or read uninitialized stack entries on malformed/duplicate chiral bonds.
  {
    auto makeMalformed = [](bool duplicateBack) {
      canon::View v;
      const int n = 10;
      v.heavyCount = n;
      v.m.atoms.resize(n);
      v.m.atomBonds.resize(n);
      for (int i = 0; i < n; ++i) {
        v.m.atoms[i].element = 6;
        v.m.atoms[i].rings = 1;
      }
      // Two symmetric ring atoms (0 and 1) tied until chiralityFtor runs; atom 2 is a degree-8 chiral center.
      v.m.atoms[2].tag = canon::CHI_CW;
      auto pushBond = [&](int u, int w, bool addToU, bool addToW) {
        int b = (int)v.m.bonds.size();
        v.m.bonds.push_back({b, u, w, 1.0, canon::SINGLE});
        if (addToU) v.m.atomBonds[u].push_back(b);
        if (addToW) v.m.atomBonds[w].push_back(b);
      };
      // Tie atoms 0 and 1 by giving both a bond to chiral atom 2.
      pushBond(0, 2, true, duplicateBack);
      pushBond(1, 2, true, duplicateBack);
      if (duplicateBack) {
        // Duplicate back-edges to 0 and 1 so nProbe < deg would leave probe[] uninitialized without the nProbe != deg guard.
        pushBond(0, 2, false, true);
        pushBond(1, 2, false, true);
        for (int k = 3; k <= 6; ++k) pushBond(2, k, true, true);
      } else {
        // 8 bonds on atom 2 none pointing back to 0 or 1 so nProbe would reach 9 and overflow probe[8].
        for (int k = 3; k <= 9; ++k) pushBond(2, k, true, true);
        pushBond(2, 3, true, false);
      }
      return v;
    };
    const auto r1 = canon::rankMolAtoms(makeMalformed(false));
    assert((int)r1.size() == 10);
    const auto r2 = canon::rankMolAtoms(makeMalformed(true));
    assert((int)r2.size() == 10);
  }

  std::cout << "canon_rank bounds and empty-molecule tests passed\n";
  return 0;
}
