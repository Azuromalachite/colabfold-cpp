// Standalone ASan/UBSan regression test for featurise/canon_rank.h:
//   1. assignAtomCIPRanks handles atom.map == INT32_MAX (including via SMILES "[C@H:2147483647](F)(Cl)Br"),
//      negative atom.map (including INT32_MIN), and extreme atom.isotope (INT32_MAX / INT32_MIN)
//      without signed 32-bit overflow UB, keeping mapnum normalized to [0, 1023].
//   2. perceiveAromaticity handles extreme atom.charge (INT32_MIN / INT32_MAX) without signed
//      32-bit overflow UB in countAtomElec / candidate(z - charge).
//   3. Positive controls preserve exact canonical ranks and aromaticity on standard molecules.
#include "chem.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

lf::chem::canon::RMolecule makeSixRing(int charge0) {
  using namespace lf::chem::canon;
  RMolecule m;
  m.atoms.resize(6);
  m.atomBonds.resize(6);
  for (int i = 0; i < 6; ++i) {
    m.atoms[i].element = 6;
    m.atoms[i].hs = 1;
    m.atoms[i].explicitHs = 0;
    m.atoms[i].charge = (i == 0) ? charge0 : 0;
    m.atoms[i].rings = 1;
  }
  std::vector<int> ring = {0, 1, 2, 3, 4, 5};
  std::vector<int> bondRing;
  for (int i = 0; i < 6; ++i) {
    RBond b;
    b.a = i;
    b.b = (i + 1) % 6;
    b.order = (i % 2 == 0) ? 2.0 : 1.0;
    b.type = (i % 2 == 0) ? DOUBLE : SINGLE;
    m.bonds.push_back(b);
    m.atomBonds[b.a].push_back(i);
    m.atomBonds[b.b].push_back(i);
    bondRing.push_back(i);
  }
  m.rings.push_back(ring);
  m.bondRings.push_back(bondRing);
  m.bondRingCount.assign(6, 1);
  m.bondMinRing.assign(6, 6);
  return m;
}

}  // namespace

int main() {
  using namespace lf::chem;

  // 1. Direct SMILES trigger: atom map INT32_MAX in chiral SMILES must not trigger UBSan.
  {
    const CanonRanks r = canonicalRankAtoms("[C@H:2147483647](F)(Cl)Br");
    require(r.heavyAtomNames.size() == 4, "chiral SMILES with INT32_MAX atom map has 4 heavy atoms");
    require(r.ranks.size() == 5, "chiral SMILES with INT32_MAX atom map has 5 total atoms (with H)");
    std::set<int> uniq(r.ranks.begin(), r.ranks.end());
    require(uniq.size() == 5, "all 5 atoms receive distinct canonical ranks");
  }

  // 2. Direct assignAtomCIPRanks with INT32_MAX / INT32_MIN / negative map and isotope extremes.
  {
    canon::RMolecule m;
    m.atoms.resize(5);
    m.atomBonds.resize(5);
    for (int i = 0; i < 5; ++i) m.atoms[i].element = 6;
    m.atoms[0].map = 0;          // mapnum = 0
    m.atoms[1].map = INT32_MAX;  // (INT32_MAX + 1) % 1024 == 0
    m.atoms[2].map = -2;         // (-2 + 1) mod 1024 == 1023 (non-negative)
    m.atoms[3].map = INT32_MIN;  // (INT32_MIN + 1) mod 1024 == 1 (non-negative)
    m.atoms[4].map = 5;          // (5 + 1) % 1024 == 6

    const std::vector<int> ranks = canon::assignAtomCIPRanks(m);
    require(ranks.size() == 5, "assignAtomCIPRanks returns 5 ranks");
    // map=0 and map=INT32_MAX both map to 0, map=INT32_MIN maps to 1, map=5 maps to 6, map=-2 maps to 1023.
    require(ranks[0] == ranks[1], "map=0 and map=INT32_MAX produce equal mod-1024 invariant (0)");
    require(ranks[0] < ranks[3], "map=0 (0) < map=INT32_MIN (1)");
    require(ranks[3] < ranks[4], "map=INT32_MIN (1) < map=5 (6)");
    require(ranks[4] < ranks[2], "map=5 (6) < map=-2 (1023)");
  }

  {
    canon::RMolecule m;
    m.atoms.resize(4);
    m.atomBonds.resize(4);
    for (int i = 0; i < 4; ++i) m.atoms[i].element = 6;
    m.atoms[0].isotope = INT32_MIN;
    m.atoms[1].isotope = 12;
    m.atoms[2].isotope = 13;
    m.atoms[3].isotope = INT32_MAX;

    const std::vector<int> ranks = canon::assignAtomCIPRanks(m);
    require(ranks.size() == 4, "extreme isotope assignAtomCIPRanks returns 4 ranks");
    require(ranks[0] < ranks[1] && ranks[1] < ranks[2], "INT32_MIN isotope < 12C < 13C");
  }

  // 3. perceiveAromaticity with INT32_MIN / INT32_MAX charge must not overflow z - charge.
  {
    canon::RMolecule mMin = makeSixRing(INT32_MIN);
    canon::perceiveAromaticity(mMin);
    require(!mMin.atoms[0].aromatic, "ring with INT32_MIN charge atom is not perceived aromatic");

    canon::RMolecule mMax = makeSixRing(INT32_MAX);
    canon::perceiveAromaticity(mMax);
    require(!mMax.atoms[0].aromatic, "ring with INT32_MAX charge atom is not perceived aromatic");
  }

  // 4. Positive controls: benzene aromaticity and normal chiral / isotope canonical ranks.
  {
    canon::RMolecule benz = makeSixRing(0);
    canon::perceiveAromaticity(benz);
    for (int i = 0; i < 6; ++i)
      require(benz.atoms[i].aromatic, "neutral Kekule benzene ring is perceived aromatic");

    const CanonRanks r1 = canonicalRankAtoms("[C@H:1](F)(Cl)Br");
    const CanonRanks r2 = canonicalRankAtoms("[C@H:1023](F)(Cl)Br");
    require(r1.heavyAtomNames.size() == 4 && r2.heavyAtomNames.size() == 4,
            "normal mapped chiral SMILES succeed");

    const CanonRanks iso1 = canonicalRankAtoms("[13CH3]C");
    require(iso1.heavyAtomNames.size() == 2 && iso1.ranks[0] != iso1.ranks[1],
            "isotope-labelled ethane distinguishes 13C from 12C");
  }

  std::printf("PASS canon_rank_overflow_test\n");
  return 0;
}
