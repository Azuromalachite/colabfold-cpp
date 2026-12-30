// A ring bond written with a different symbol at each end: the opener's symbol is the bond's, which
// is RDKit's rule and so genuine Boltz-2's. Before this was handled, chem.h refused these outright
// and three rows of fixtures/boltz2_standardise.tsv.gz were lost that Boltz-2 standardises.
//
//   c++ -std=c++17 -O2 -ffp-contract=off -Ifeaturise -I. featurise/chem_ring_bond_mismatch_test.cpp -o /tmp/t && /tmp/t
#include "smiles_standardise.h"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void expect(const std::string& in, const std::string& want) {
  std::string got;
  try {
    got = lf::chem::standardisedSmiles(in);
  } catch (const std::exception& e) {
    std::printf("FAIL: %s threw: %s\n", in.c_str(), e.what());
    ++failures;
    return;
  }
  if (got != want) {
    std::printf("FAIL: %s -> %s, want %s\n", in.c_str(), got.c_str(), want.c_str());
    ++failures;
  }
}

}  // namespace

int main() {
  // The opener wins, whichever way round the conflict is written. RDKit 2026.09.2 agrees on each.
  expect("C=1CCC#1", "C1=CCC1");   // the row in boltz2_standardise.tsv.gz that used to be refused
  expect("C#1CCC=1", "C1#CCC1");
  expect("C=1CCC-1", "C1=CCC1");
  expect("C-1CCC=1", "C1CCC1");
  expect("C=1CCCCC#1", "C1=CCCCC1");

  // An aromatic opener stays aromatic and is kekulised afterwards, so it closes double here
  // rather than taking the closer's single or triple.
  expect("C:1CCC-1", "C1=CCC1");
  expect("C:1CCC#1", "C1=CCC1");

  // A direction mark at the closing digit must not land on a non-single ring bond. KESTREL
  // caught this on the first revision: without the order test these three Z molecules embedded
  // differently from one another, because `direction` feeds `side` and so the geometry.
  // RDKit derives STEREOZ for all three, which is the behaviour matched here.
  expect("F/C=1.C(\\Cl)1", "F/C=C\\Cl");
  expect("F/C=1.C(\\Cl)/1", "F/C=C\\Cl");
  expect("F/C=1.C(\\Cl)\\1", "F/C=C\\Cl");
  expect("C=1CCC/1", "C1=CCC1");
  expect("C=1CCC\\1", "C1=CCC1");

  // Controls: agreeing ends, and one end unwritten, are unchanged by this.
  expect("C=1CCC=1", "C1=CCC1");
  expect("C=1CCC1", "C1=CCC1");
  expect("C1CCC#1", "C1#CCC1");
  expect("C1CCC1", "C1CCC1");

  if (failures) {
    std::printf("chem_ring_bond_mismatch_test: %d FAILED\n", failures);
    return 1;
  }
  std::printf("PASS chem_ring_bond_mismatch_test\n");
  return 0;
}
