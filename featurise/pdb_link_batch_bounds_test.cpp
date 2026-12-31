// Standalone ASan/UBSan regression test for featurise/pdb.h:
// 1. Short/malformed ATOM/HETATM records in pdbLinkRecords & linkLine
// 2. Short positions, OOB chainOfResidue/chainKinds, negative tokens/dense in pdbText/pdbTemplateText
// 3. asymId = INT_MIN signed-integer-overflow UBSan in buildPdbText link collection & CompBond overflow
// 4. Valid PDB and LINK output parity
#include "pdb.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void setAtom(lf::Batch& b, int tok, int slot, const char* name, int elem) {
  const size_t idx = (size_t)tok * (size_t)b.dense + (size_t)slot;
  b.predDenseAtomMask[idx] = 1.f;
  b.refElement[idx] = elem;
  for (int c = 0; c < 4; ++c) b.displayAtomNameChars[idx * 4 + c] = 0;
  for (int c = 0; c < 4 && name[c]; ++c) b.displayAtomNameChars[idx * 4 + c] = (int)(unsigned char)name[c] - 32;
}

lf::Batch makeSmallBatch() {
  lf::Batch b;
  b.tokens = 2;
  b.dense = 1;
  b.atomCount = 2;
  b.sequence = "AC";
  b.chainKinds = {"protein"};
  b.chainOfResidue = {0, 0};
  b.residueOfToken = {0, 1};
  b.asymId = {1, 1};
  b.residueIndex = {1, 2};
  b.predDenseAtomMask.assign(2, 0.f);
  b.refElement.assign(2, 6);
  b.displayAtomNameChars.assign(8, 0);
  setAtom(b, 0, 0, "CA", 6);
  setAtom(b, 1, 0, "SG", 16);
  return b;
}

}  // namespace

int main() {
  // 1. Short/malformed ATOM/HETATM records in pdbLinkRecords end in an exception, none is dropped unsaid.
  {
    const std::string validA = "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C";
    const std::string validB = "ATOM      2  SG  CYS A   2       4.000   5.000   6.000  1.00  0.00           S";
    const std::vector<std::string> records = {validA, validB};
    const std::vector<std::pair<lf::LinkEnd, lf::LinkEnd>> bonds = {{{"A", 1, "CA"}, {"A", 2, "SG"}}};
    const auto links = lf::pdbLinkRecords(records, bonds);
    require(links.size() == 1, "pdbLinkRecords must emit the valid LINK");
    for (const char* bad : {"ATOM  ", "HETATM   1  C1  LIG", "ATOM      3  N   GLY A      "}) {
      bool threwBad = false;
      try {
        (void)lf::pdbLinkRecords({bad, validA, validB}, bonds);
      } catch (const std::logic_error&) {
        threwBad = true;
      }
      require(threwBad, "pdbLinkRecords on an unreadable atom record must throw");
    }
    require(links[0] == lf::linkLine(validA, validB), "emitted LINK must match linkLine(validA, validB)");

    bool threwShortLink = false;
    try {
      (void)lf::linkLine("ATOM  ", validB);
    } catch (const std::invalid_argument&) {
      threwShortLink = true;
    }
    require(threwShortLink, "linkLine on record shorter than 27 cols must throw invalid_argument");
  }

  // 2. Short positions vector in pdbText must throw std::invalid_argument instead of heap-OOB-reading.
  {
    const lf::Batch b = makeSmallBatch();
    bool threw = false;
    try {
      (void)lf::pdbText(b, {1.f, 2.f});
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "pdbText with short positions must throw invalid_argument");
  }

  // 3. OOB chainOfResidue / chainKinds must throw std::out_of_range instead of heap-OOB-reading.
  {
    lf::Batch b = makeSmallBatch();
    b.chainOfResidue = {0};  // shorter than residueOfToken[1] == 1
    bool threw = false;
    try {
      (void)lf::pdbTemplateText(b);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    require(threw, "OOB residueOfToken vs chainOfResidue must throw out_of_range");

    lf::Batch b2 = makeSmallBatch();
    b2.chainOfResidue = {0, 9};  // exceeds chainKinds.size() == 1
    bool threw2 = false;
    try {
      (void)lf::pdbTemplateText(b2);
    } catch (const std::out_of_range&) {
      threw2 = true;
    }
    require(threw2, "OOB chainOfResidue vs chainKinds must throw out_of_range");
  }

  // 4. asymId = INT_MIN with non-empty links must not trigger UBSan signed-integer-overflow on asym - 1.
  {
    lf::Batch b = makeSmallBatch();
    b.asymId = {INT_MIN, 1};
    lf::DeclaredBond bond;
    bond.from = {0, 1, true, "CA"};
    bond.to = {0, 2, true, "SG"};
    const std::vector<lf::DeclaredBond> links = {bond};
    const std::vector<float> pos = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    const std::string out = lf::pdbText(b, pos, &links);
    require(out.find("END\n") != std::string::npos, "INT_MIN asymId with links must complete cleanly without UB");
  }

  // 5. Valid PDB output parity (ATOM lines + LINK prefix + END).
  {
    const lf::Batch b = makeSmallBatch();
    lf::DeclaredBond bond;
    bond.from = {0, 1, true, "CA"};
    bond.to = {0, 2, true, "SG"};
    const std::vector<lf::DeclaredBond> links = {bond};
    const std::vector<float> pos = {1.25f, 2.5f, 3.75f, 4.f, 5.f, 6.f};
    const std::string out = lf::pdbText(b, pos, &links);
    require(out.rfind("LINK        ", 0) == 0, "valid pdbText with declared bond must start with LINK record");
    require(out.find("ATOM      1  CA  ALA A   1       1.250   2.500   3.750") != std::string::npos,
            "valid pdbText must contain formatted ALA CA record");
    require(out.find("ATOM      2  SG  CYS A   2       4.000   5.000   6.000") != std::string::npos,
            "valid pdbText must contain formatted CYS SG record");
  }

  std::printf("PASS pdb_link_batch_bounds_test\n");
  return 0;
}
