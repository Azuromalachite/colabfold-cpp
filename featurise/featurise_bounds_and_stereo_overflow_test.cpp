// Standalone pure-CPU regression test for bounds and signed-overflow guards in featurise/featurise.h:
//   - glycanO1Leaving (negative chainCount, chainCount + ligands overflow, part from/count bounds)
//   - resolveBondAtoms (negative polymerChains, multi-residue component part from/count bounds)
//   - writeAtomName (negative flat index, flat * 4 + 4 > target.size(), flat == INT_MAX)
//   - componentStereoCentres (int64 total preventing signed int32 overflow + S/SE/P/AS false-positive bypass)
//   - atomGathers (pseudoBetaSlot < -1 or >= dense, INT_MAX signed overflow)
#include "featurise.h"

#include <climits>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

void expectThrowExact(const char* label, const std::string& expected, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()) == expected) return;
    std::cerr << "FAIL (" << label << "): expected exact message '" << expected
              << "', got '" << e.what() << "'\n";
    ++gFails;
    return;
  } catch (const std::exception& e) {
    std::cerr << "FAIL (" << label << "): unexpected exception type with message '" << e.what() << "'\n";
    ++gFails;
    return;
  }
  std::cerr << "FAIL (" << label << "): did not throw (expected '" << expected << "')\n";
  ++gFails;
}

lf::Component makeGlycanLigand() {
  lf::Component c;
  c.code = "NAG";
  c.glycan = true;
  c.atoms.resize(3);
  c.atoms[0].name = "C1";
  c.atoms[0].element = 6;
  c.atoms[1].name = "O1";
  c.atoms[1].element = 8;
  c.atoms[2].name = "C2";
  c.atoms[2].element = 6;
  c.bonds = {{0, 1, 1, 0}, {0, 2, 1, 0}};
  return c;
}

void testGlycanO1LeavingBounds() {
  lf::FeaturiseOptions o;
  const lf::Component valid = makeGlycanLigand();

  expectThrowExact("glycanO1Leaving negative chainCount",
                   "glycanO1Leaving: negative chainCount", [&] {
                     (void)lf::glycanO1Leaving(-1, {valid}, o);
                   });

  expectThrowExact("glycanO1Leaving chainCount + ligands overflow",
                   "glycanO1Leaving: chainCount + ligands.size() overflows int", [&] {
                     (void)lf::glycanO1Leaving(INT_MAX, {valid}, o);
                   });

  // Out-of-bounds residue parts (negative from, negative count, from + count > size, INT_MAX overflow)
  {
    lf::Component bad = valid;
    bad.residues = {{"NAG", -1, 2, true}};
    expectThrowExact("glycanO1Leaving negative part.from",
                     "glycanO1Leaving: residue atom range out of bounds", [&] {
                       (void)lf::glycanO1Leaving(0, {bad}, o);
                     });

    bad.residues = {{"NAG", 0, -1, true}};
    expectThrowExact("glycanO1Leaving negative part.count",
                     "glycanO1Leaving: residue atom range out of bounds", [&] {
                       (void)lf::glycanO1Leaving(0, {bad}, o);
                     });

    bad.residues = {{"NAG", 2, 2, true}};
    expectThrowExact("glycanO1Leaving from + count > atoms.size()",
                     "glycanO1Leaving: residue atom range out of bounds", [&] {
                       (void)lf::glycanO1Leaving(0, {bad}, o);
                     });

    bad.residues = {{"NAG", 1, INT_MAX, true}};
    expectThrowExact("glycanO1Leaving from + count signed overflow",
                     "glycanO1Leaving: residue atom range out of bounds", [&] {
                       (void)lf::glycanO1Leaving(0, {bad}, o);
                     });

    // Non-glycan part with bad span alongside a valid glycan part that drops O1 (protects withoutAtoms)
    bad.residues = {{"NAG", 0, 2, true}, {"MAN", 1, INT_MAX, false}};
    expectThrowExact("glycanO1Leaving non-glycan part overflow before withoutAtoms",
                     "glycanO1Leaving: residue atom range out of bounds", [&] {
                       (void)lf::glycanO1Leaving(0, {bad}, o);
                     });
  }

  // Positive control: unbonded glycan drops O1; O1-bonded glycan retains O1.
  {
    const auto dropped = lf::glycanO1Leaving(1, {valid}, o);
    check(dropped.size() == 1 && dropped[0].atoms.size() == 2,
          "glycanO1Leaving drops O1 on unbonded glycan");
    lf::FeaturiseOptions ob = o;
    lf::DeclaredBond b;
    b.from = {0, 1, true, "ND2"};
    b.to = {1, 1, true, "O1"};
    ob.bonds.push_back(b);
    const auto kept = lf::glycanO1Leaving(1, {valid}, ob);
    check(kept.size() == 1 && kept[0].atoms.size() == 3,
          "glycanO1Leaving keeps O1 when O1 is bonded");
  }
}

void testResolveBondAtomsBounds() {
  lf::FeaturiseOptions o;
  lf::Component lig;
  lig.code = "L2";
  lig.atoms.resize(3);
  lig.atoms[0].name = "C1";
  lig.atoms[1].name = "O1";
  lig.atoms[2].name = "N1";
  lig.residues = {{"A", 0, 2, false}, {"B", 2, 1, false}};
  o.ligands.push_back(lig);

  const std::map<int, std::map<std::string, std::string>> noRenames;

  // Negative polymerChains
  {
    lf::Expanded req;
    expectThrowExact("resolveBondAtoms negative polymerChains",
                     "resolveBondAtoms: negative polymerChains", [&] {
                       lf::resolveBondAtoms(req, -1, o, noRenames);
                     });
  }

  // Malformed residue spans on multi-residue ligand
  auto testBadSpan = [&](const char* label, int from, int count) {
    lf::FeaturiseOptions bo = o;
    bo.ligands[0].residues[1].from = from;
    bo.ligands[0].residues[1].count = count;
    lf::Expanded req;
    lf::DeclaredBond b;
    b.from = {0, 1, true, "CB"};
    b.to = {1, 2, true, "n1"};  // mixed/lowercase triggers lookup in residue 2
    req.bonds.push_back(b);
    expectThrowExact(label,
                     "resolveBondAtoms: component residue atom range out of bounds", [&] {
                       lf::resolveBondAtoms(req, 1, bo, noRenames);
                     });
  };
  testBadSpan("resolveBondAtoms negative part.from", -1, 1);
  testBadSpan("resolveBondAtoms negative part.count", 0, -1);
  testBadSpan("resolveBondAtoms from + count > atoms.size()", 2, 2);
  testBadSpan("resolveBondAtoms from + count signed overflow", 1, INT_MAX);

  // Positive control: lowercase atom name folds to uppercase when present in residue span.
  {
    lf::Expanded req;
    lf::DeclaredBond b;
    b.from = {0, 1, true, "cb"};
    b.to = {1, 2, true, "n1"};
    req.bonds.push_back(b);
    lf::resolveBondAtoms(req, 1, o, noRenames);
    check(req.bonds[0].from.atom == "CB" && req.bonds[0].to.atom == "N1",
          "resolveBondAtoms resolves valid lowercase names to uppercase");
  }
}

void testWriteAtomNameBounds() {
  std::vector<int> empty;
  expectThrowExact("writeAtomName empty target flat=0",
                   "writeAtomName: flat atom index out of bounds", [&] {
                     lf::writeAtomName(empty, 0, "CA", 6, false);
                   });

  std::vector<int> partial(3, 0);
  expectThrowExact("writeAtomName target.size()==3 flat=0",
                   "writeAtomName: flat atom index out of bounds", [&] {
                     lf::writeAtomName(partial, 0, "CA", 6, false);
                   });

  std::vector<int> buf(7, 0);
  expectThrowExact("writeAtomName negative flat=-1",
                   "writeAtomName: flat atom index out of bounds", [&] {
                     lf::writeAtomName(buf, -1, "CA", 6, false);
                   });
  expectThrowExact("writeAtomName negative flat=INT_MIN",
                   "writeAtomName: flat atom index out of bounds", [&] {
                     lf::writeAtomName(buf, INT_MIN, "CA", 6, false);
                   });
  expectThrowExact("writeAtomName flat=1 on size 7",
                   "writeAtomName: flat atom index out of bounds", [&] {
                     lf::writeAtomName(buf, 1, "CA", 6, false);
                   });
  expectThrowExact("writeAtomName flat=INT_MAX overflow",
                   "writeAtomName: flat atom index out of bounds", [&] {
                     lf::writeAtomName(buf, INT_MAX, "CA", 6, false);
                   });

  // Positive control
  std::vector<int> ok(8, -1);
  lf::writeAtomName(ok, 0, "CA", 6, false);
  lf::writeAtomName(ok, 1, "ignored", 8, true);
  check(ok[0] == ('C' - 32) && ok[1] == ('A' - 32) && ok[2] == 0 && ok[3] == 0,
        "writeAtomName writes name chars at flat=0");
  check(ok[4] == ('O' - 32) && ok[5] == 0 && ok[6] == 0 && ok[7] == 0,
        "writeAtomName writes element symbol at flat=1");
}

void testComponentStereoCentresOverflow() {
  // Construct a non-coplanar pyramidal centre with 3 distinct heavy neighbours (F, Cl, Br) and charge = INT_MAX.
  // In heavyOnly mode, implicit hydrogens approaches INT_MAX; previously `int total = n.size() + hydrogens`
  // triggered UBSan signed int32 overflow and wrapped negative, bypassing `total > 4` on S/SE/P (and overflowing
  // downstream degree+hs / rank entry loops in conformerStereoCentres).
  for (const char* centreElem : {"S", "SE", "P", "C"}) {
    lf::CompGraph g;
    g.names = {"X0", "F1", "CL1", "BR1"};
    g.elements = {centreElem, "F", "CL", "BR"};
    g.charges = {INT_MAX, 0, 0, 0};
    g.bonds = {{"X0", "F1", "SING"}, {"X0", "CL1", "SING"}, {"X0", "BR1", "SING"}};
    g.hasConformer = true;
    g.conformer = {
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    std::vector<lf::CompAtom> atoms(4);
    for (size_t i = 0; i < 4; ++i) atoms[i].name = g.names[i];
    const auto out = lf::componentStereoCentres(g, atoms, 0, 4);
    check(out.size() == 4 && out[0] == 0,
          "componentStereoCentres with charge=INT_MAX has no overflow and no false-positive centre");
  }

  // Also check tied heavy neighbours (F, F, Cl) with charge=INT_MAX so canonical rank refinement runs
  // without OOM or signed overflow in downstream conformerStereoCentres.
  {
    lf::CompGraph g;
    g.names = {"S0", "F1", "F2", "CL1"};
    g.elements = {"S", "F", "F", "CL"};
    g.charges = {INT_MAX, 0, 0, 0};
    g.bonds = {{"S0", "F1", "SING"}, {"S0", "F2", "SING"}, {"S0", "CL1", "SING"}};
    g.hasConformer = true;
    g.conformer = {
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    std::vector<lf::CompAtom> atoms(4);
    for (size_t i = 0; i < 4; ++i) atoms[i].name = g.names[i];
    const auto out = lf::componentStereoCentres(g, atoms, 0, 4);
    check(out.size() == 4 && out[0] == 0,
          "componentStereoCentres with tied neighbours and charge=INT_MAX avoids OOM and overflow");
  }

  // Positive control: normal tetrahedral chiral carbon (C bonded to F, Cl, Br, I) IS detected.
  {
    lf::CompGraph g;
    g.names = {"C0", "F1", "CL1", "BR1", "I1"};
    g.elements = {"C", "F", "CL", "BR", "I"};
    g.charges = {0, 0, 0, 0, 0};
    g.bonds = {{"C0", "F1", "SING"}, {"C0", "CL1", "SING"}, {"C0", "BR1", "SING"}, {"C0", "I1", "SING"}};
    g.hasConformer = true;
    g.conformer = {
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
        {-1.0, -1.0, -1.0},
    };
    std::vector<lf::CompAtom> atoms(5);
    for (size_t i = 0; i < 5; ++i) atoms[i].name = g.names[i];
    const auto out = lf::componentStereoCentres(g, atoms, 0, 5);
    check(out.size() == 5 && out[0] != 0,
          "componentStereoCentres still detects valid tetrahedral chiral carbon");
  }
}

void testAtomGathersPseudoBetaBounds() {
  auto makeBatch = [] {
    lf::Batch b;
    b.tokens = 3;
    b.dense = 4;
    return b;
  };

  {
    lf::Batch b = makeBatch();
    expectThrowExact("atomGathers rejects pseudoBetaSlot == -2",
                     "atomGathers: pseudoBetaSlot index out of bounds", [&] {
                       lf::atomGathers(b, {0, 4, 8}, {0, -2, 0}, false, false);
                     });
  }
  {
    lf::Batch b = makeBatch();
    expectThrowExact("atomGathers rejects pseudoBetaSlot == INT_MIN",
                     "atomGathers: pseudoBetaSlot index out of bounds", [&] {
                       lf::atomGathers(b, {0, 4, 8}, {INT_MIN, 0, 0}, false, false);
                     });
  }
  {
    lf::Batch b = makeBatch();
    expectThrowExact("atomGathers rejects pseudoBetaSlot == dense",
                     "atomGathers: pseudoBetaSlot index out of bounds", [&] {
                       lf::atomGathers(b, {0, 4, 8}, {0, 4, 0}, false, false);
                     });
  }
  {
    lf::Batch b = makeBatch();
    expectThrowExact("atomGathers rejects pseudoBetaSlot == INT_MAX",
                     "atomGathers: pseudoBetaSlot index out of bounds", [&] {
                       lf::atomGathers(b, {0, 4, 8}, {0, INT_MAX, 0}, false, false);
                     });
  }

  // Positive control: -1 sentinel and [0, dense - 1] slots succeed.
  {
    lf::Batch b = makeBatch();
    lf::atomGathers(b, {0, 4, 11}, {-1, 0, 3}, false, false);
    check(b.tokenAtomsToPseudoBeta.indices == std::vector<int>({-1, 4, 11}),
          "atomGathers writes exact pseudoBeta indices for [-1, 0, dense-1]");
    check(b.tokenAtomsToPseudoBeta.mask == std::vector<float>({0.0f, 1.0f, 1.0f}),
          "atomGathers writes exact pseudoBeta mask for [-1, 0, dense-1]");
  }
}

}  // namespace

int main() {
  testGlycanO1LeavingBounds();
  testResolveBondAtomsBounds();
  testWriteAtomNameBounds();
  testComponentStereoCentresOverflow();
  testAtomGathersPseudoBetaBounds();

  if (gFails != 0) {
    std::cerr << "featurise_bounds_and_stereo_overflow_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "featurise_bounds_and_stereo_overflow_test PASSED\n";
  return 0;
}
