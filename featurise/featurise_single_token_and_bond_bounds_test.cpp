// Offline regression test for featuriseProtein bounds and single-token indexing:
//   1. o.atomizedElementNames with oneToken modified residues (modifiedAsOneToken):
//      must restore in-token slots span.from * DENSE + at (clamped to DENSE),
//      not (span.from + at) * DENSE (heap-buffer-overflow / neighbor corruption).
//   2. o.atomizedElementNames with freeResidue ligands (ccdLigandRestype):
//      must skip free single-token ligands and index atomised ligands via ligandStart[k]
//      instead of advancing base by ligands[k].atoms.size().
//   3. o.unresolvedLeavingAtoms with an earlier freeResidue ligand:
//      must clear predDenseAtomMask via ligandStart[k], not a drifted base counter.
//   4. Negative bond endpoint asym under declaredBondLeavingAtoms, atomizeLigandBonded,
//      and atomizedBackboneBonds == 2: must not index kinds[-1] or chains[-1] before
//      tokenOfEndpoint rejects the out-of-range asym.
//
// CPU-only:
//   c++ -std=c++17 -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -pthread featurise/featurise_single_token_and_bond_bounds_test.cpp -o /tmp/featurise_single_token_and_bond_bounds_test && /tmp/featurise_single_token_and_bond_bounds_test
#include "featurise.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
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

std::string decodeAtomName(const std::vector<int>& chars, int flat) {
  std::string out;
  for (int c = 0; c < 4; ++c) {
    const int v = chars[(size_t)flat * 4 + c];
    if (v > 0 && v < 64) out.push_back((char)(v + 32));
  }
  return out;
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

void testOneTokenAtomizedElementNames() {
  // 1a. One-token modified residue at the end of a short chain (6 atoms, only 2 tokens total):
  //     on stock 2515dcf3, restore(span.from, span.atoms) overflows displayAtomNameChars.
  Component mod6 = makeComp(
      "SEP", "L-PEPTIDE LINKING", "SER",
      {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false},
       {"O", 8, false}, {"CB", 6, false}, {"OG", 8, false}},
      {{0, 1}, {1, 2}, {2, 3}, {1, 4}, {4, 5}});
  {
    FeaturiseOptions o;
    o.modifiedAsOneToken = true;
    o.atomizedElementNames = true;
    o.modifications.push_back({0, 2, mod6});
    Batch b = featuriseProtein("AA", o);
    check(b.tokens == 2, "1a: 2 tokens total");
    check(decodeAtomName(b.displayAtomNameChars, 1 * b.dense + 0) == "N", "1a: slot 0 restored to N");
    check(decodeAtomName(b.displayAtomNameChars, 1 * b.dense + 1) == "CA", "1a: slot 1 restored to CA");
    check(decodeAtomName(b.displayAtomNameChars, 1 * b.dense + 4) == "CB", "1a: slot 4 restored to CB");
    check(decodeAtomName(b.displayAtomNameChars, 1 * b.dense + 5) == "OG", "1a: slot 5 restored to OG");
    // Reference names still carry element-only names when atomizedElementNames is true.
    check(decodeAtomName(b.refAtomNameChars, 1 * b.dense + 1) == "C", "1a: ref slot 1 stays element C");
  }

  // 1b. One-token modified residue in the middle of a longer chain: neighboring tokens'
  //     display names must stay intact and all in-token slots must be restored.
  {
    FeaturiseOptions o;
    o.modifiedAsOneToken = true;
    o.atomizedElementNames = true;
    o.modifications.push_back({0, 2, mod6});
    Batch b = featuriseProtein("AAAAAAAA", o);
    check(b.tokens == 8, "1b: 8 tokens total");
    check(decodeAtomName(b.displayAtomNameChars, 1 * b.dense + 1) == "CA", "1b: mod slot 1 restored to CA");
    check(decodeAtomName(b.displayAtomNameChars, 1 * b.dense + 5) == "OG", "1b: mod slot 5 restored to OG");
    // Token 2 (standard ALA) slot 0 must remain N, not be overwritten with "CA".
    check(decodeAtomName(b.displayAtomNameChars, 2 * b.dense + 0) == "N", "1b: neighbor token 2 slot 0 intact");
    check(decodeAtomName(b.displayAtomNameChars, 3 * b.dense + 0) == "N", "1b: neighbor token 3 slot 0 intact");
  }

  // 1c. One-token modified residue with > DENSE atoms (extra atoms dropped at line 1402):
  //     restoration must clamp to b.dense and not overflow into the next token or past buffer.
  {
    std::vector<std::tuple<std::string, int, bool>> manyAtoms;
    for (int i = 0; i < 28; ++i)
      manyAtoms.push_back({"C" + std::to_string(i + 1), 6, false});
    Component bigMod = makeComp("BIG", "L-PEPTIDE LINKING", "ALA", manyAtoms, {});
    FeaturiseOptions o;
    o.modifiedAsOneToken = true;
    o.atomizedElementNames = true;
    o.modifications.push_back({0, 1, bigMod});
    Batch b = featuriseProtein("A", o);
    check(b.tokens == 1 && b.dense == 24, "1c: 1 token with dense 24");
    check(decodeAtomName(b.displayAtomNameChars, 0) == "C1", "1c: slot 0 restored to C1");
    check(decodeAtomName(b.displayAtomNameChars, 23) == "C24", "1c: slot 23 restored to C24");
  }
}

void testFreeResidueLigandAtomizedElementNames() {
  // Unbonded standard ALA ligand (5 atoms -> 1 token under ccdLigandRestype) followed by
  // a 2-atom non-polymer ligand (2 tokens). Total tokens = 1 + 1 + 2 = 4.
  Component freeAla = makeComp(
      "ALA", "L-PEPTIDE LINKING", "ALA",
      {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false}, {"O", 8, false}, {"CB", 6, false}},
      {{0, 1}, {1, 2}, {2, 3}, {1, 4}});
  Component lig2 = makeComp(
      "LG1", "NON-POLYMER", "",
      {{"C1", 6, false}, {"O1", 8, false}},
      {{0, 1}});
  FeaturiseOptions o;
  o.ccdLigandRestype = true;
  o.atomizedElementNames = true;
  o.ligands.push_back(freeAla);
  o.ligands.push_back(lig2);
  Batch b = featuriseProtein("A", o);
  check(b.tokens == 4, "2: 1 polymer + 1 freeResidue + 2 ligand atoms = 4 tokens");
  // Free ALA token (token 1) keeps its in-token atom names.
  check(decodeAtomName(b.displayAtomNameChars, 1 * b.dense + 0) == "N", "2: free ALA slot 0 is N");
  check(decodeAtomName(b.displayAtomNameChars, 1 * b.dense + 1) == "CA", "2: free ALA slot 1 is CA");
  check(decodeAtomName(b.displayAtomNameChars, 1 * b.dense + 4) == "CB", "2: free ALA slot 4 is CB");
  // Second ligand tokens (tokens 2 and 3) get restored display names C1, O1.
  check(decodeAtomName(b.displayAtomNameChars, 2 * b.dense + 0) == "C1", "2: ligand 2 token 2 restored to C1");
  check(decodeAtomName(b.displayAtomNameChars, 3 * b.dense + 0) == "O1", "2: ligand 2 token 3 restored to O1");
  check(decodeAtomName(b.refAtomNameChars, 2 * b.dense + 0) == "C", "2: ligand 2 ref name stays element C");
}

void testUnresolvedLeavingAtomsAfterFreeResidue() {
  // Ligand 0: free standard ALA (5 atoms -> 1 token, unbonded).
  // Ligand 1: non-polymer LG2 (2 atoms: C1 and leaving atom O1 -> 2 tokens) bonded at C1 to polymer chain 0.
  // Total tokens = 1 + 1 + 2 = 4.
  // On stock 2515dcf3, unresolvedLeavingAtoms advances base by 5 (atoms.size()) instead of 1,
  // writing predDenseAtomMask[(1 + 5 + 1) * DENSE] = 0 -> heap-buffer-overflow past 4 * DENSE!
  Component freeAla = makeComp(
      "ALA", "L-PEPTIDE LINKING", "ALA",
      {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false}, {"O", 8, false}, {"CB", 6, false}},
      {{0, 1}, {1, 2}, {2, 3}, {1, 4}});
  Component lig2 = makeComp(
      "LG2", "NON-POLYMER", "",
      {{"C1", 6, false}, {"O1", 8, true}},
      {{0, 1}});
  FeaturiseOptions o;
  o.ccdLigandRestype = true;
  o.unresolvedLeavingAtoms = true;
  o.ligands.push_back(freeAla);
  o.ligands.push_back(lig2);
  // Asym 0 = protein chain, asym 1 = freeAla, asym 2 = lig2.
  o.bonds.push_back({{0, 1, true, "CB"}, {2, 1, true, "C1"}});
  Batch b = featuriseProtein("A", o);
  check(b.tokens == 4, "3: 4 tokens total");
  // Token 2 is C1 (kept, mask == 1); token 3 is leaving O1 (cleared, mask == 0).
  check(b.predDenseAtomMask[(size_t)2 * b.dense] == 1, "3: bonded atom C1 remains masked-in");
  check(b.predDenseAtomMask[(size_t)3 * b.dense] == 0, "3: leaving atom O1 cleared in predDenseAtomMask");
}

void testNegativeBondAsymGuards() {
  Component lig = makeComp("LG1", "NON-POLYMER", "", {{"C1", 6, false}, {"O1", 8, true}}, {{0, 1}});

  auto expectOutOfRange = [](const char* label, const FeaturiseOptions& o) {
    bool threw = false;
    std::string msg;
    try {
      (void)featuriseProtein("AA", o);
    } catch (const std::runtime_error& e) {
      threw = true;
      msg = e.what();
    }
    if (!threw || msg.find("is not one this batch has") == std::string::npos) {
      std::fprintf(stderr, "FAIL: %s (threw=%d msg='%s')\n", label, (int)threw, msg.c_str());
      ++gFail;
    }
  };

  // 4a. declaredBondLeavingAtoms with negative bond.from.asym (stock reads kinds[-1]).
  {
    FeaturiseOptions o;
    o.declaredBondLeavingAtoms = true;
    o.ligands.push_back(lig);
    o.bonds.push_back({{-1, 1, true, "C"}, {1, 1, true, "C1"}});
    expectOutOfRange("4a: declaredBondLeavingAtoms negative from.asym", o);
  }

  // 4b. atomizeLigandBonded (RF3) with negative bond.from.asym (stock reads chains[-1]).
  {
    FeaturiseOptions o;
    o.atomizeLigandBonded = true;
    o.ligands.push_back(lig);
    o.bonds.push_back({{-1, 1, true, "CA"}, {1, 1, true, "C1"}});
    expectOutOfRange("4b: atomizeLigandBonded negative from.asym", o);
  }

  // 4c. atomizeLigandBonded (RF3) with negative bond.to.asym (stock reads chains[-1]).
  {
    FeaturiseOptions o;
    o.atomizeLigandBonded = true;
    o.ligands.push_back(lig);
    o.bonds.push_back({{1, 1, true, "C1"}, {-2, 1, true, "CA"}});
    expectOutOfRange("4c: atomizeLigandBonded negative to.asym", o);
  }

  // 4d. atomizedBackboneBonds == 2 (OpenBind-0) with negative bond.from.asym (stock reads chains[-1]).
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 2;
    o.ligands.push_back(lig);
    o.bonds.push_back({{-1, 1, true, "CA"}, {1, 1, true, "C1"}});
    expectOutOfRange("4d: atomizedBackboneBonds==2 negative from.asym", o);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string only = (argc > 1) ? argv[1] : "";
  if (only.empty() || only == "1") testOneTokenAtomizedElementNames();
  if (only.empty() || only == "2") testFreeResidueLigandAtomizedElementNames();
  if (only.empty() || only == "3") testUnresolvedLeavingAtomsAfterFreeResidue();
  if (only.empty() || only == "4") testNegativeBondAsymGuards();
  if (gFail) {
    std::fprintf(stderr, "featurise_single_token_and_bond_bounds_test: %d failures\n", gFail);
    return 1;
  }
  std::printf("featurise_single_token_and_bond_bounds_test: ok\n");
  return 0;
}
