/* Fast regression pin for featurise/smiles_standardise.h uncharge() surplus parity
 * against genuine Boltz-2 / RDKit Charge.cpp (`unsigned int neg_surplus`):
 * When 0 < negAtoms.size() < qMatched (surplus < 0, e.g. a flavin with two [n+]
 * and one phosphate [O-]), RDKit/Boltz-2 intentionally neutralizes the anion(s)
 * because `if (surplus)` is true and decrementing wraps past zero.
 *
 * Compile & run:
 *   c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -ffp-contract=off -I. -Ifeaturise \
 *     featurise/smiles_standardise_uncharge_surplus_test.cpp -o /tmp/ss_surp && /tmp/ss_surp
 */
#include "smiles_standardise.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  // 1. Real Boltz-2 fixture flavin (2 [n+] / 1 phosphate [O-], surplus = -1):
  //    genuine Boltz-2 neutralizes COP(=O)([O-])O -> COP(=O)(O)O.
  {
    const std::string in =
        "Cc1cc2c3c(c1C)C(C)(C)C[C@@H](CCc1c(F)c(F)c(F)c(F)c1F)[n+]3c1c(=O)[nH]c(=O)[nH]c1[n+]2"
        "C[C@H](O)[C@H](O)[C@H](O)COP(=O)([O-])O";
    const std::string want =
        "Cc1cc2c3c(c1C)C(C)(C)C[C@@H](CCc1c(F)c(F)c(F)c(F)c1F)[n+]3c1c(=O)[nH]c(=O)[nH]c1[n+]2"
        "C[C@H](O)[C@H](O)[C@H](O)COP(=O)(O)O";
    const std::string got = lf::chem::standardisedSmiles(in);
    require(got == want, ("Boltz-2 flavin parity mismatch: got " + got).c_str());
  }

  // 2. Fast-path & slow-path surplus sign cases (matching RDKit Uncharger):
  //    surplus < 0: neutralizes anions; surplus == 0: keeps balancing anion; surplus > 0: neutralizes excess.
  require(lf::chem::standardisedSmiles("C[N+](C)(C)CC([N+](C)(C)C)CC[O-]") ==
          "C[N+](C)(C)CC(CCO)[N+](C)(C)C",
          "2 N+ / 1 O- (surplus = -1) matches RDKit/Boltz-2 neutralization");
  require(lf::chem::standardisedSmiles("C[N+](C)(C)CC[O-]") ==
          "C[N+](C)(C)CC[O-]",
          "1 N+ / 1 O- (surplus = 0) retains balancing [O-]");
  require(lf::chem::standardisedSmiles("C[N+](C)(C)CC([O-])CC[O-]") ==
          "C[N+](C)(C)CC([O-])CCO",
          "1 N+ / 2 O- (surplus = +1) neutralizes one excess [O-]");

  std::printf("PASS smiles_standardise_uncharge_surplus_test (Boltz-2/RDKit parity pinned)\n");
  return 0;
}
