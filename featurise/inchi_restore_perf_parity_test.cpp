// Standalone parity, edge-case, and performance regression test for
// inchi_restore.h (reusable SearchState in BNS, stack ChargeVal + O(1)
// CN_LIST lookup, flat BFS/tVertex arrays, flat inchiCleanUp visited/used).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/inchi_restore_perf_parity_test.cpp -o /tmp/inchi_restore_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/inchi_restore_perf_parity_test.cpp -o /tmp/inchi_restore_asan
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "inchi_order.h"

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

static void mixStr(uint64_t& h, const std::string& s) {
  size_t n = s.size();
  fnvMix(h, &n, sizeof(n));
  fnvMix(h, s.data(), n);
}

int main() {
  using Clock = std::chrono::steady_clock;

  // Diverse corpus covering BNS bond restoration, mobile-H tautomers, nitro/azide/
  // sulfoxide valence-5 N cleanup, aromatic heterocycles, cages, E/Z & chiral stereo,
  // and multi-component salts.
  const std::vector<std::string> corpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "C12C3C4C1C5C2C3C45",
    "C1C2CC3CC1CC(C2)C3",
    "c1ccc([N+](=O)[O-])cc1",
    "CN=[N+]=[N-]",
    "c1nnn[nH]1",
    "CS(=O)C",
    "C/C=C/C=C\\C",
    "c1ccc2c(c1)[nH]c1ccccc12",
    "O=C(O)[C@H](O)[C@@H](O)C(=O)O",
    "CC(=O)[O-].[Na+]",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
    "Cc1ncc([N+](=O)[O-])n1CCO",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
  };

  uint64_t hRest = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    auto rt = lf::chem::inchi::inchiRoundTrip(smi);
    mixStr(hRest, lf::chem::inchi::roundTripSummaryJson(rt));
  }

  check(hRest == 0x47abc0c0c6197cb8ULL, "inchiRoundTrip bit-exact hash mismatch");

  // Performance smoke check (25 iterations)
  auto t0 = Clock::now();
  size_t totalAtoms = 0;
  for (int it = 0; it < 25; ++it) {
    for (const auto& smi : corpus) {
      auto rt = lf::chem::inchi::inchiRoundTrip(smi);
      totalAtoms += rt.atoms.size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalAtoms > 0, "non-zero restored atoms");
  printf("inchi_restore_perf_parity_test: OK rt=%016llx ms=%.2f\n",
         (unsigned long long)hRest, ms);
  return 0;
}
