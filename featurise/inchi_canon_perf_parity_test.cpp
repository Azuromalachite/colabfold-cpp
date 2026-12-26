// Standalone parity, edge-case, and performance regression test for
// inchi_canon.h (fixed std::array fields in InpAtom/SpAtom/Invariant/EN,
// stack inchiQsort, flat parent-tracked bridges in markRingSystems,
// cached elname, and single-component orderComponents fast-path).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/inchi_canon_perf_parity_test.cpp -o /tmp/inchi_canon_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/inchi_canon_perf_parity_test.cpp -o /tmp/inchi_canon_asan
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

  // Covers single-component fast-path AND multi-component CompINChI2 ordering,
  // bridges/ring systems, cages, spiro, tautomers, chiral & E/Z stereo perception.
  const std::vector<std::string> corpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "C12C3C4C1C5C2C3C45",
    "C1C2CC3CC1CC(C2)C3",
    "C1CCC2(CC1)CCCCC2",
    "C/C=C/C=C\\C",
    "CC=C=CC",
    "O=C(O)[C@H](O)[C@@H](O)C(=O)O",
    "O=C(O)[C@H](O)[C@H](O)C(=O)O",
    "c1ccc2c(c1)ccc1ccccc12",
    "c1ccc2c3c(ccc2c1)ccc1ccccc13",
    // Multi-component mixtures exercising CompINChI2 sorting
    "CC(=O)O.CCO.O",
    "c1ccccc1.CC(=O)[O-].[Na+]",
    "C[C@H](N)C(=O)O.C[C@@H](N)C(=O)O",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
  };

  uint64_t hCan = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    auto rt = lf::chem::inchi::inchiRoundTrip(smi);
    mixStr(hCan, lf::chem::inchi::roundTripSummaryJson(rt));
  }

  check(hCan == 0xd086ce3615d7d999ULL, "inchiRoundTrip bit-exact hash mismatch");

  // Verify empty and single-component orderComponents edge cases
  {
    std::vector<lf::chem::inchi::OrderComponent> empty;
    check(lf::chem::inchi::orderComponents(empty).empty(), "empty orderComponents");
    auto layers = lf::chem::inchi::inchiLayers("CCO");
    check(layers.components.size() == 1 && layers.order.size() == 3, "single-component ethanol");
  }

  // Performance smoke check (25 iterations)
  auto t0 = Clock::now();
  size_t totalComps = 0;
  for (int it = 0; it < 25; ++it) {
    for (const auto& smi : corpus) {
      auto layers = lf::chem::inchi::inchiLayers(smi);
      totalComps += layers.components.size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalComps > 0, "non-zero canonical components");
  printf("inchi_canon_perf_parity_test: OK rt=%016llx ms=%.2f\n",
         (unsigned long long)hCan, ms);
  return 0;
}
