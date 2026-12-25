// Regression test for secondary phosphine and arsine bracket-H chirality idempotence in canon_rank.h.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread -Ifeaturise featurise/canon_rank_secondary_stereo_test.cpp -o /tmp/canon_rank_secondary_stereo_test
#include "smiles_standardise.h"
#include <iostream>
#include <string>
#include <vector>

int main() {
  int checks = 0;
  int failures = 0;
  auto check = [&](const std::string& input, const std::string& expected) {
    ++checks;
    const auto once = lf::chem::standardisedSmiles(input);
    const auto twice = lf::chem::standardisedSmiles(once);
    if (once != expected || twice != expected) {
      std::cerr << input << " -> " << once << " -> " << twice << ", expected " << expected << '\n';
      ++failures;
    }
  };

  // Preserving substituent order must preserve @ or @@; exchanging ethyl and methyl flips it.
  for (const std::string el : {"P", "As"}) {
    check("CC[" + el + "@H]C", "CC[" + el + "@H]C");
    check("CC[" + el + "@@H]C", "CC[" + el + "@@H]C");
    check("C[" + el + "@H]CC", "CC[" + el + "@@H]C");
    check("C[" + el + "@@H]CC", "CC[" + el + "@H]C");
    check("[" + el + "@H](C)CC", "CC[" + el + "@@H]C");
    check("[" + el + "@@H](C)CC", "CC[" + el + "@H]C");
    check("C[" + el + "@](CC)[H]", "CC[" + el + "@@H]C");
    check("C[" + el + "@]([H])CC", "CC[" + el + "@H]C");
  }
  check("C1CO[P@H]C1", "C1CO[P@H]C1");
  check("C1CO[P@@H]C1", "C1CO[P@@H]C1");
  check("C[P@H]C", "CPC");
  check("CC[P@H](=O)O", "CC[P@H](=O)O");
  check("C[C@@H](O)CC", "CC[C@@H](C)O");

  if (failures) {
    std::cerr << failures << "/" << checks << " secondary P/As stereo checks failed\n";
    return 1;
  }
  std::cout << "canon_rank_secondary_stereo_test: ok (" << checks << " checks)\n";
  return 0;
}
