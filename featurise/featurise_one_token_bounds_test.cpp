// Offline regression test for single-token indexing in featuriseProtein:
//   1. o.atomizeLigandBonded + o.ccdLigandRestype: when bonded ligands merge units,
//      unbonded freeResidue ligands occupy 1 token (not ligands[k].atoms.size()), so
//      reassignment must not overrun b.asymId/b.entityId or corrupt neighbor tokens.
//   2. o.ccdLigandBackboneBonds + o.modifiedAsOneToken: terminal ACE/NME caps occupy
//      1 token, so tokenOf() must return t (not t + k) instead of overflowing
//      b.bondMatrix or bonding an unrelated token.
//
// CPU-only:
//   g++ -std=c++17 -O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -pthread featurise/featurise_one_token_bounds_test.cpp -o /tmp/featurise_one_token_bounds_test && /tmp/featurise_one_token_bounds_test
#include "featurise.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace lf;

namespace {

int gFail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFail;
  }
}

Component makeComp(const std::string& code, const std::string& type, const std::string& parent,
                   const std::vector<std::tuple<std::string, int, bool>>& atoms,
                   const std::vector<std::pair<int, int>>& bonds) {
  Component c;
  c.code = code;
  c.type = type;
  c.parent = parent;
  for (size_t i = 0; i < atoms.size(); ++i) {
    CompAtom a;
    a.name = std::get<0>(atoms[i]);
    a.element = std::get<1>(atoms[i]);
    a.leaving = std::get<2>(atoms[i]);
    a.x = (double)i * 1.4;
    a.y = 0.0;
    a.z = 0.0;
    c.atoms.push_back(a);
  }
  for (auto [u, v] : bonds) c.bonds.push_back({u, v, 1});
  return c;
}

void testMergedLigandsWithFreeResidue() {
  Component lig0 = makeComp("LG0", "NON-POLYMER", "",
                            {{"C1", 6, false}, {"C2", 6, false}}, {{0, 1}});
  Component lig1 = makeComp("LG1", "NON-POLYMER", "",
                            {{"C1", 6, false}, {"C2", 6, false}}, {{0, 1}});
  Component ala = makeComp(
      "ALA", "L-PEPTIDE LINKING", "ALA",
      {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false}, {"O", 8, false}, {"CB", 6, false}},
      {{0, 1}, {1, 2}, {2, 3}, {1, 4}});

  // 1a. Free standard residue ALA is last ligand (1 token, 5 atoms): unpatched overruns
  //     b.asymId and b.entityId by 4 elements past b.tokens.
  {
    FeaturiseOptions o;
    o.atomizeLigandBonded = true;
    o.ccdLigandRestype = true;
    o.ligands.push_back(lig0);
    o.ligands.push_back(lig1);
    o.ligands.push_back(ala);
    // asym 0 = protein ("AA", 2 tokens), asym 1 = lig0 (2 tokens), asym 2 = lig1 (2 tokens),
    // asym 3 = ala (1 token) -> 7 tokens total.
    o.bonds.push_back({{1, 1, true, "C2"}, {2, 1, true, "C1"}});
    Batch b = featuriseProtein("AA", o);
    check(b.tokens == 7, "1a: expected 7 tokens");
    check(b.asymId[2] == b.asymId[4] && b.asymId[2] == b.asymId[5],
          "1a: bonded lig0/lig1 share asymId");
    check(b.entityId[2] == b.entityId[4] && b.entityId[2] == b.entityId[5],
          "1a: bonded lig0/lig1 share entityId");
    check(b.asymId[6] != b.asymId[2], "1a: unbonded ALA keeps distinct asymId");
  }

  // 1b. Free standard residue ALA is first ligand (token 2): unpatched overwrites
  //     bonded lig0/lig1 asymId/entityId at tokens 3..6 with ALA's unit.
  {
    FeaturiseOptions o;
    o.atomizeLigandBonded = true;
    o.ccdLigandRestype = true;
    o.ligands.push_back(ala);
    o.ligands.push_back(lig0);
    o.ligands.push_back(lig1);
    // asym 0 = protein (0..1), asym 1 = ala (2), asym 2 = lig0 (3..4), asym 3 = lig1 (5..6).
    o.bonds.push_back({{2, 1, true, "C2"}, {3, 1, true, "C1"}});
    Batch b = featuriseProtein("AA", o);
    check(b.tokens == 7, "1b: expected 7 tokens");
    check(b.asymId[3] == b.asymId[5] && b.asymId[4] == b.asymId[6],
          "1b: bonded lig0/lig1 share merged asymId");
    check(b.asymId[2] != b.asymId[3], "1b: ALA does not overwrite lig0 asymId");
    check(b.entityId[2] != b.entityId[3], "1b: ALA does not overwrite lig0 entityId");
  }
}

void testCcdLigandBackboneBondsOneToken() {
  // 2a. Terminal NME at residue 2 of a 2-residue protein with modifiedAsOneToken:
  //     "N" is at atom index k=1, so unpatched tokenOf() returns 1 + 1 == 2 == tokens,
  //     writing past the end of b.bondMatrix (2x2).
  {
    Component nme = makeComp("NME", "L-PEPTIDE LINKING", "",
                             {{"C", 6, false}, {"N", 7, false}}, {{0, 1}});
    FeaturiseOptions o;
    o.ccdLigandBackboneBonds = true;
    o.modifiedAsOneToken = true;
    o.modifications.push_back({0, 2, nme});
    Batch b = featuriseProtein("AA", o);
    check(b.tokens == 2, "2a: expected 2 tokens");
    check(b.hasBonds && b.bondMatrix.size() == 4, "2a: 2x2 bondMatrix");
    check(b.bondMatrix[0 * 2 + 1] == 1 && b.bondMatrix[1 * 2 + 0] == 1,
          "2a: bond links token 0 and terminal NME token 1");
  }

  // 2b. Terminal ACE at residue 1 of a 3-residue protein with modifiedAsOneToken:
  //     "C" is at atom index k=2, so unpatched tokenOf() returns 0 + 2 == 2 (wrong token!).
  {
    Component ace = makeComp("ACE", "L-PEPTIDE LINKING", "",
                             {{"CH3", 6, false}, {"O", 8, false}, {"C", 6, false}},
                             {{0, 2}, {1, 2}});
    FeaturiseOptions o;
    o.ccdLigandBackboneBonds = true;
    o.modifiedAsOneToken = true;
    o.modifications.push_back({0, 1, ace});
    Batch b = featuriseProtein("AAA", o);
    check(b.tokens == 3, "2b: expected 3 tokens");
    check(b.hasBonds && b.bondMatrix.size() == 9, "2b: 3x3 bondMatrix");
    check(b.bondMatrix[0 * 3 + 1] == 1 && b.bondMatrix[1 * 3 + 0] == 1,
          "2b: bond links ACE token 0 and residue 2 token 1");
    check(b.bondMatrix[2 * 3 + 1] == 0 && b.bondMatrix[1 * 3 + 2] == 0,
          "2b: no spurious bond to residue 3 token 2");
  }
}

}  // namespace

int main() {
  testMergedLigandsWithFreeResidue();
  testCcdLigandBackboneBondsOneToken();
  if (gFail) {
    std::fprintf(stderr, "FAILED (%d checks)\n", gFail);
    return 1;
  }
  std::printf("PASS featurise_one_token_bounds_test\n");
  return 0;
}
