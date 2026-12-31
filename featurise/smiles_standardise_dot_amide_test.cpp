/* Regression test for featurise/smiles_standardise.h Bad amide tautomer1/2
 * matching topologically non-ring C(O)=N double bonds written with SMILES
 * ring-closure digits (dot-disconnected notation, where b.ring is true even
 * though bondRingCount == 0).
 *
 * Compile & run:
 *   c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -ffp-contract=off -I. -Ifeaturise \
 *     featurise/smiles_standardise_dot_amide_test.cpp -o /tmp/ss_dot_amide && /tmp/ss_dot_amide
 */
#include "smiles_standardise.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void requireEq(const std::string& got, const std::string& want, const char* label) {
  if (got != want) {
    std::cerr << "FAIL [" << label << "]: got=" << got << " want=" << want << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  // Variant 1 ([NH1] -> [NH2]): acyclic C(O)=N written with dot + ring-closure digit.
  requireEq(lf::chem::standardisedSmiles("CC(O)=1.N1"),
            lf::chem::standardisedSmiles("CC(O)=N"),
            "dot-amide variant1 matches direct SMILES");
  requireEq(lf::chem::standardisedSmiles("CC(O)=1.N1"),
            "CC(N)=O",
            "dot-amide variant1 normalizes to acetamide");

  // Variant 2 ([NH0] -> [NH1]): N-substituted acyclic C(O)=N written with dot + ring-closure digit.
  requireEq(lf::chem::standardisedSmiles("CC(O)=1.N1C"),
            lf::chem::standardisedSmiles("CC(O)=NC"),
            "dot-amide variant2 matches direct SMILES");
  requireEq(lf::chem::standardisedSmiles("CC(O)=1.N1C"),
            "CNC(C)=O",
            "dot-amide variant2 normalizes to N-methylacetamide");

  // Reversed endpoint order (N before C across dot).
  requireEq(lf::chem::standardisedSmiles("N=1.C1(C)O"),
            "CC(N)=O",
            "dot-amide reversed endpoint order");

  // Negative control: genuine topological ring C(O)=N must NOT be tautomerized by !@ rule.
  requireEq(lf::chem::standardisedSmiles("OC1=NCCC1"),
            "OC1=NCCC1",
            "cyclic C(O)=N preserved");
  requireEq(lf::chem::standardisedSmiles("OC1=NC=CC1"),
            "OC1=NC=CC1",
            "cyclic hetero-ring C(O)=N preserved");

  std::printf("PASS smiles_standardise_dot_amide_test\n");
  return 0;
}
