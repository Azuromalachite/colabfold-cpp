// Standalone parity, rule-coverage, and performance regression test for
// smiles_standardise.h (union-find fragmentsOf, normalizer/alkoxide/uncharge/
// tartrate fast-paths, cached element symbols, zero-alloc SMILES writer).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/smiles_standardise_perf_parity_test.cpp -o /tmp/std_perf_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/smiles_standardise_perf_parity_test.cpp -o /tmp/std_perf_asan
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "smiles_standardise.h"

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

static void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

template <typename T>
static void mixVal(uint64_t& h, const T& v) {
  fnvMix(h, &v, sizeof(T));
}

static void mixStr(uint64_t& h, const std::string& s) {
  size_t n = s.size();
  mixVal(h, n);
  fnvMix(h, s.data(), n);
}

int main() {
  using Clock = std::chrono::steady_clock;

  // 1. Direct verification of every ChEMBL/RDKit standardisation branch:
  //    alkoxide split, normalizer rules, uncharger, tartrate flattening, E/Z & chiral tags.
  check(lf::chem::standardisedSmiles("C[N](=O)=O") == "C[N+](=O)[O-]", "nitro transform");
  check(lf::chem::standardisedSmiles("CS(=O)C") == "C[S+](C)[O-]", "sulfoxide transform");
  check(lf::chem::standardisedSmiles("CC(=O)[O-]") == "CC(=O)O", "carboxylate uncharge");
  check(lf::chem::standardisedSmiles("CC[NH3+]") == "CCN", "ammonium uncharge");
  check(lf::chem::standardisedSmiles("C[N+](C)(C)CC(=O)[O-]") == "C[N+](C)(C)CC(=O)[O-]", "betaine zwitterion kept");
  check(lf::chem::standardisedSmiles("[n-]1nnnc1") == "c1nnn[nH]1", "tetrazolate uncharge");
  check(lf::chem::standardisedSmiles("C/C=C/C") == "C/C=C/C", "E/Z preserved");
  check(lf::chem::standardisedSmiles("C/C=C/C=C\\C") == "C/C=C\\C=C\\C", "conjugated E/Z canonicalized");
  check(lf::chem::standardisedSmiles("O=C(O)[C@H](O)[C@@H](O)C(=O)O") == "O=C(O)C(O)C(O)C(=O)O", "tartrate flattened");
  check(lf::chem::standardisedSmiles("C[C@@H](O)CC") == "CC[C@@H](C)O", "chiral tag canonicalized");
  check(lf::chem::standardisedSmiles("CC(O)=NC") == "CNC(C)=O", "bad amide tautomer2");
  check(lf::chem::standardisedSmiles("C[N-][N+]#N") == "CN=[N+]=[N-]", "odd azide transform");
  check(lf::chem::standardisedSmiles("[Cl]") == "Cl", "isolated halogen normalize+uncharge");

  // Excluded metal must still throw
  {
    bool threw = false;
    try { (void)lf::chem::standardisedSmiles("[Fe+2]"); }
    catch (const std::runtime_error&) { threw = true; }
    check(threw, "excluded metal must throw");
  }

  // 2. Diverse corpus exercising neutral, charged, chiral, conjugated E/Z, cage, fused, and macrocycles.
  const std::vector<std::string> corpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "C12C3C4C1C5C2C3C45",
    "C1C2CC3CC1CC(C2)C3",
    "C1CCC2(CC1)CCCCC2",
    "C/C=C/C=C\\C=C/C(=O)[O-]",
    "O=C([O-])[C@H](O)[C@@H](O)C(=O)[O-]",
    "CS(=O)(=O)c1ccc([N](=O)=O)cc1",
    "C[S@](=O)c1ccccc1",
    "c1ccc2c(c1)[nH]c1ccccc12",
    "CC[NH+](CC)CC(=O)[O-]",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
    "CC(O)=N",
    "[Na]OC",
    "[CH3][CH2][C](=[O])[O-].[Na+]",
  };

  uint64_t hStd = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    mixStr(hStd, lf::chem::standardisedSmiles(smi));
  }

  check(hStd == 0x205a44ec18b13e54ULL, "standardisedSmiles bit-exact hash mismatch");

  // 3. Performance smoke check (100 iterations)
  auto t0 = Clock::now();
  size_t totalLen = 0;
  for (int it = 0; it < 100; ++it) {
    for (const auto& smi : corpus) {
      totalLen += lf::chem::standardisedSmiles(smi).size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalLen > 0, "non-zero standardised output");
  printf("smiles_standardise_perf_parity_test: OK std=%016llx ms=%.2f\n",
         (unsigned long long)hStd, ms);
  return 0;
}
