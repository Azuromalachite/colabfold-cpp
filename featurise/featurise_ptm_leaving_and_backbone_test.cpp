// Offline regression test for modified-residue declared-bond leaving groups and
// atomizedBackboneBonds (modes 1 & 2) with bondless residues and modelResidueNumbers gaps.
#include "featurise.h"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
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

Component makeComponent(const std::string& code, const std::string& type,
                        const std::vector<std::tuple<std::string, int, bool>>& atoms,
                        const std::vector<std::pair<int, int>>& bonds) {
  Component c;
  c.code = code;
  c.type = type;
  c.parent = (type.find("RNA") != std::string::npos) ? "A" : "ALA";
  for (size_t i = 0; i < atoms.size(); ++i) {
    CompAtom a;
    a.name = std::get<0>(atoms[i]);
    a.element = std::get<1>(atoms[i]);
    a.leaving = std::get<2>(atoms[i]);
    a.x = (double)i * 1.5;
    a.y = 0.0;
    a.z = 0.0;
    c.atoms.push_back(a);
  }
  for (auto [u, v] : bonds) c.bonds.push_back({u, v, 1});
  return c;
}

std::set<std::string> spanAtomNames(const Batch& b, int residue) {
  std::set<std::string> out;
  for (const auto& s : b.modifiedSpans) {
    if (s.residue == residue) {
      for (const auto& a : s.atoms) out.insert(a.name);
    }
  }
  return out;
}

int tokenOfSpanAtom(const Batch& b, int residue, const std::string& name) {
  for (const auto& s : b.modifiedSpans) {
    if (s.residue != residue) continue;
    if (s.oneToken) return s.from;
    for (size_t k = 0; k < s.atoms.size(); ++k)
      if (s.atoms[k].name == name) return s.from + (int)k;
  }
  return -1;
}

float bondAt(const Batch& b, int i, int j) {
  if (!b.hasBonds || b.bondMatrix.empty()) return 0.f;
  return b.bondMatrix[(size_t)i * b.tokens + j];
}

float orderAt(const Batch& b, int i, int j) {
  if (!b.hasBonds || b.bondOrderMatrix.empty()) return 0.f;
  return b.bondOrderMatrix[(size_t)i * b.tokens + j];
}

void testDeclaredBondLeavingOnModifiedResidue() {
  // Modified residue with flagged OXT (drops == true), CG bonded to TWO separate flagged
  // leaving groups (OD1, OD2), and CD bonded to an unbonded flagged leaving atom OE2
  // (which must be kept, just as OCS keeps OD2).
  Component mod = makeComponent(
      "M2L", "L-PEPTIDE LINKING",
      {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false}, {"O", 8, false}, {"OXT", 8, true},
       {"CG", 6, false}, {"OD1", 8, true}, {"OD2", 8, true}, {"CD", 6, false}, {"OE2", 8, true}},
      {{0, 1}, {1, 2}, {2, 3}, {2, 4}, {1, 5}, {5, 6}, {5, 7}, {1, 8}, {8, 9}});
  Component lig = makeComponent("LG1", "NON-POLYMER", {{"C1", 6, false}, {"C2", 6, false}}, {{0, 1}});

  // 1a. Two declared bonds on CG with declaredBondLeavingAtoms: BOTH OD1 and OD2 must be dropped;
  // OXT is dropped (internal residue); unbonded OE2 is kept.
  {
    FeaturiseOptions o;
    o.declaredBondLeavingAtoms = true;
    o.modifications.push_back({0, 2, mod});
    o.ligands.push_back(lig);
    o.bonds.push_back({{0, 2, true, "CG"}, {1, 1, true, "C1"}});
    o.bonds.push_back({{0, 2, true, "CG"}, {1, 1, true, "C2"}});
    Batch b = featuriseProtein("AAA", o);
    auto kept = spanAtomNames(b, 1);
    check(kept.count("OXT") == 0, "1a: internal OXT dropped");
    check(kept.count("OD1") == 0, "1a: first leaving group OD1 dropped");
    check(kept.count("OD2") == 0, "1a: second leaving group OD2 dropped on second declared bond");
    check(kept.count("OE2") == 1, "1a: unbonded CCD leaving atom OE2 kept when drops==true");
  }

  // 1b. Single declared bond on CG: only OD1 (first group) dropped; OD2 and OE2 kept.
  {
    FeaturiseOptions o;
    o.declaredBondLeavingAtoms = true;
    o.modifications.push_back({0, 2, mod});
    o.ligands.push_back(lig);
    o.bonds.push_back({{0, 2, true, "CG"}, {1, 1, true, "C1"}});
    Batch b = featuriseProtein("AAA", o);
    auto kept = spanAtomNames(b, 1);
    check(kept.count("OXT") == 0, "1b: internal OXT dropped");
    check(kept.count("OD1") == 0, "1b: first leaving group OD1 dropped");
    check(kept.count("OD2") == 1, "1b: second leaving group OD2 kept with single bond");
    check(kept.count("OE2") == 1, "1b: unbonded OE2 kept");
  }

  // 1c. drops == false controls:
  // (i) No OXT + flagged OD1 + declared bond on CG -> OD1 dropped.
  {
    Component noOxt = makeComponent(
        "NOX", "L-PEPTIDE LINKING",
        {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false}, {"CG", 6, false}, {"OD1", 8, true}},
        {{0, 1}, {1, 2}, {1, 3}, {3, 4}});
    FeaturiseOptions o;
    o.declaredBondLeavingAtoms = true;
    o.modifications.push_back({0, 2, noOxt});
    o.ligands.push_back(lig);
    o.bonds.push_back({{0, 2, true, "CG"}, {1, 1, true, "C1"}});
    Batch b = featuriseProtein("AAA", o);
    auto kept = spanAtomNames(b, 1);
    check(kept.count("OD1") == 0, "1c(i): flagged OD1 dropped when OXT absent");
  }
  // (ii) IAS-like: unflagged OXT + flagged OD1 -> OXT kept, OD1 dropped.
  {
    Component iasLike = makeComponent(
        "ISL", "L-PEPTIDE LINKING",
        {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false}, {"OXT", 8, false}, {"CG", 6, false}, {"OD1", 8, true}},
        {{0, 1}, {1, 2}, {2, 3}, {1, 4}, {4, 5}});
    FeaturiseOptions o;
    o.declaredBondLeavingAtoms = true;
    o.modifications.push_back({0, 2, iasLike});
    o.ligands.push_back(lig);
    o.bonds.push_back({{0, 2, true, "CG"}, {1, 1, true, "C1"}});
    Batch b = featuriseProtein("AAA", o);
    auto kept = spanAtomNames(b, 1);
    check(kept.count("OXT") == 1, "1c(ii): unflagged OXT kept on IAS-like residue");
    check(kept.count("OD1") == 0, "1c(ii): flagged OD1 dropped on IAS-like residue");
  }
  // (iii) protenixConformers with unflagged OXT and no flagged atoms -> OXT kept.
  {
    Component unflagged = makeComponent(
        "UNF", "L-PEPTIDE LINKING",
        {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false}, {"OXT", 8, false}},
        {{0, 1}, {1, 2}, {2, 3}});
    FeaturiseOptions o;
    o.declaredBondLeavingAtoms = true;
    o.protenixConformers = true;
    o.modifications.push_back({0, 2, unflagged});
    Batch b = featuriseProtein("AAA", o);
    auto kept = spanAtomNames(b, 1);
    check(kept.count("OXT") == 1, "1c(iii): protenixConformers keeps unflagged OXT");
  }
}

void testAtomizedBackboneBondsWhenNoOtherBonds() {
  Component bondlessProt = makeComponent(
      "BNP", "L-PEPTIDE LINKING",
      {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false}, {"O", 8, false}},
      {});
  Component bondlessRna = makeComponent(
      "BNR", "RNA LINKING",
      {{"P", 15, false}, {"O5'", 8, false}, {"C3'", 6, false}, {"O3'", 8, false}},
      {});

  // 2a. Mode 1, multi-token bondless protein modified residue in "AAA" at pos 2.
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 1;
    o.modifications.push_back({0, 2, bondlessProt});
    Batch b = featuriseProtein("AAA", o);
    int tokN = tokenOfSpanAtom(b, 1, "N");
    int tokC = tokenOfSpanAtom(b, 1, "C");
    int tokNext = b.tokens - 1;
    check(b.hasBonds, "2a: mode 1 bondless protein sets hasBonds");
    check(tokN == 1 && tokC == 3 && tokNext == 5, "2a: expected token layout");
    check(bondAt(b, 0, tokN) == 1.f && bondAt(b, tokN, 0) == 1.f, "2a: prev-N backbone bond emitted");
    check(orderAt(b, 0, tokN) == 1.f && orderAt(b, tokN, 0) == 1.f, "2a: prev-N bond order == 1");
    check(bondAt(b, tokC, tokNext) == 1.f && bondAt(b, tokNext, tokC) == 1.f, "2a: C-next backbone bond emitted");
    check(orderAt(b, tokC, tokNext) == 1.f && orderAt(b, tokNext, tokC) == 1.f, "2a: C-next bond order == 1");
  }

  // 2b. Mode 1, one-token bondless protein modified residue in "AAA" at pos 2.
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 1;
    o.modifiedAsOneToken = true;
    o.modifications.push_back({0, 2, bondlessProt});
    Batch b = featuriseProtein("AAA", o);
    check(b.hasBonds, "2b: mode 1 oneToken bondless protein sets hasBonds");
    check(b.tokens == 3, "2b: 3 tokens");
    check(bondAt(b, 0, 1) == 1.f && bondAt(b, 1, 0) == 1.f, "2b: (0,1) backbone bond emitted");
    check(bondAt(b, 1, 2) == 1.f && bondAt(b, 2, 1) == 1.f, "2b: (1,2) backbone bond emitted");
    check(bondAt(b, 1, 1) == 0.f, "2b: no self-bond for bondless oneToken residue");
  }

  // 2c. Mode 1, bondless RNA modified residue in "AAA" at pos 2.
  {
    FeaturiseOptions o;
    o.chainKinds = {"rna"};
    o.atomizedBackboneBonds = 1;
    o.modifications.push_back({0, 2, bondlessRna});
    Batch b = featuriseProtein("AAA", o);
    int tokP = tokenOfSpanAtom(b, 1, "P");
    int tokO3 = tokenOfSpanAtom(b, 1, "O3'");
    int tokNext = b.tokens - 1;
    check(b.hasBonds, "2c: mode 1 bondless RNA sets hasBonds");
    check(bondAt(b, 0, tokP) == 1.f && bondAt(b, tokP, 0) == 1.f, "2c: prev-P backbone bond emitted");
    check(bondAt(b, tokO3, tokNext) == 1.f && bondAt(b, tokNext, tokO3) == 1.f, "2c: O3'-next backbone bond emitted");
  }

  // 2d. Mode 2, two adjacent bondless modified protein residues in "AAAA" at pos 2 and 3.
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 2;
    o.modifications.push_back({0, 2, bondlessProt});
    o.modifications.push_back({0, 3, bondlessProt});
    Batch b = featuriseProtein("AAAA", o);
    int r2N = tokenOfSpanAtom(b, 1, "N");
    int r2C = tokenOfSpanAtom(b, 1, "C");
    int r3N = tokenOfSpanAtom(b, 2, "N");
    int r3C = tokenOfSpanAtom(b, 2, "C");
    int tokLast = b.tokens - 1;
    check(b.hasBonds, "2d: mode 2 adjacent bondless proteins sets hasBonds");
    check(bondAt(b, r2C, r3N) == 1.f && bondAt(b, r3N, r2C) == 1.f, "2d: res2.C-res3.N bond emitted");
    check(bondAt(b, 0, r2N) == 0.f, "2d: mode 2 does not bond standard res1 to res2.N");
    check(bondAt(b, r3C, tokLast) == 0.f, "2d: mode 2 does not bond res3.C to standard res4");
  }

  // 2e. Controls where no backbone bond is actually emitted must keep hasBonds == false.
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 1;
    o.modifications.push_back({0, 1, bondlessProt});
    Batch b = featuriseProtein("A", o);
    check(!b.hasBonds && b.bondMatrix.empty(), "2e(i): single-residue bondless chain keeps hasBonds == false");
  }
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 2;
    o.modifications.push_back({0, 2, bondlessProt});
    Batch b = featuriseProtein("AAA", o);
    check(!b.hasBonds && b.bondMatrix.empty(), "2e(ii): mode 2 isolated bondless residue keeps hasBonds == false");
  }
}

void testAtomizedBackboneBondsRespectModelResidueNumberGaps() {
  Component protWithBonds = makeComponent(
      "BWP", "L-PEPTIDE LINKING",
      {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false}, {"O", 8, false}},
      {{0, 1}, {1, 2}, {2, 3}});
  Component bondlessProt = makeComponent(
      "BNP", "L-PEPTIDE LINKING",
      {{"N", 7, false}, {"CA", 6, false}, {"C", 6, false}, {"O", 8, false}},
      {});
  Component rnaWithBonds = makeComponent(
      "BWR", "RNA LINKING",
      {{"P", 15, false}, {"O5'", 8, false}, {"C3'", 6, false}, {"O3'", 8, false}},
      {{0, 1}, {1, 2}, {2, 3}});

  // 3a. Mode 1: gap before pos 2 (1, 5, 6) -> no (pos1, pos2.N), yes (pos2.C, pos3).
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 1;
    o.modifications.push_back({0, 2, protWithBonds});
    o.modelResidueNumbers = {{1, {1, 5, 6}}};
    Batch b = featuriseProtein("AAA", o);
    int tokN = tokenOfSpanAtom(b, 1, "N");
    int tokC = tokenOfSpanAtom(b, 1, "C");
    int tokNext = b.tokens - 1;
    check(bondAt(b, 0, tokN) == 0.f && bondAt(b, tokN, 0) == 0.f, "3a(i): mode 1 skips prev-N across gap");
    check(bondAt(b, tokC, tokNext) == 1.f && bondAt(b, tokNext, tokC) == 1.f, "3a(i): mode 1 keeps contiguous C-next");
  }

  // 3a(ii). Mode 1: gap after pos 2 (1, 2, 10) -> yes (pos1, pos2.N), no (pos2.C, pos3).
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 1;
    o.modifications.push_back({0, 2, protWithBonds});
    o.modelResidueNumbers = {{1, {1, 2, 10}}};
    Batch b = featuriseProtein("AAA", o);
    int tokN = tokenOfSpanAtom(b, 1, "N");
    int tokC = tokenOfSpanAtom(b, 1, "C");
    int tokNext = b.tokens - 1;
    check(bondAt(b, 0, tokN) == 1.f && bondAt(b, tokN, 0) == 1.f, "3a(ii): mode 1 keeps contiguous prev-N");
    check(bondAt(b, tokC, tokNext) == 0.f && bondAt(b, tokNext, tokC) == 0.f, "3a(ii): mode 1 skips C-next across gap");
  }

  // 3a(iii). Mode 1: bondless residue with gaps on BOTH sides -> hasBonds stays false.
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 1;
    o.modifications.push_back({0, 2, bondlessProt});
    o.modelResidueNumbers = {{1, {1, 5, 10}}};
    Batch b = featuriseProtein("AAA", o);
    check(!b.hasBonds && b.bondMatrix.empty(), "3a(iii): bondless residue gapped on both sides keeps hasBonds == false");
  }

  // 3b. Mode 2: gap between two modified residues (1, 5) -> no (res1.C, res2.N).
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 2;
    o.modifications.push_back({0, 1, protWithBonds});
    o.modifications.push_back({0, 2, protWithBonds});
    o.modelResidueNumbers = {{1, {1, 5}}};
    Batch b = featuriseProtein("AA", o);
    int r1C = tokenOfSpanAtom(b, 0, "C");
    int r2N = tokenOfSpanAtom(b, 1, "N");
    check(bondAt(b, r1C, r2N) == 0.f && bondAt(b, r2N, r1C) == 0.f, "3b(i): mode 2 skips C-N across gap");
  }
  {
    FeaturiseOptions o;
    o.atomizedBackboneBonds = 2;
    o.modifications.push_back({0, 1, bondlessProt});
    o.modifications.push_back({0, 2, bondlessProt});
    o.modelResidueNumbers = {{1, {1, 5}}};
    Batch b = featuriseProtein("AA", o);
    check(!b.hasBonds && b.bondMatrix.empty(), "3b(ii): mode 2 bondless gapped pair keeps hasBonds == false");
  }

  // 3c. Mode 1 nucleic acid with gap on second chain (asym 2).
  {
    FeaturiseOptions o;
    o.chainKinds = {"protein", "rna"};
    o.atomizedBackboneBonds = 1;
    o.modifications.push_back({1, 2, rnaWithBonds});
    o.modelResidueNumbers = {{2, {1, 2, 8}}};
    Batch b = featuriseProtein("A:AAA", o);
    int tokPrev = 1;  // first residue of chain 1 (token 0 is chain 0 residue 0)
    int tokP = tokenOfSpanAtom(b, 2, "P");
    int tokO3 = tokenOfSpanAtom(b, 2, "O3'");
    int tokNext = b.tokens - 1;
    check(bondAt(b, tokPrev, tokP) == 1.f && bondAt(b, tokP, tokPrev) == 1.f, "3c: nucleic mode 1 keeps contiguous prev-P");
    check(bondAt(b, tokO3, tokNext) == 0.f && bondAt(b, tokNext, tokO3) == 0.f, "3c: nucleic mode 1 skips O3'-next across gap");
  }
}

}  // namespace

int main() {
  testDeclaredBondLeavingOnModifiedResidue();
  testAtomizedBackboneBondsWhenNoOtherBonds();
  testAtomizedBackboneBondsRespectModelResidueNumberGaps();
  if (gFail != 0) {
    std::fprintf(stderr, "%d checks failed\n", gFail);
    return 1;
  }
  std::printf("featurise_ptm_leaving_and_backbone_test: all checks passed\n");
  return 0;
}
