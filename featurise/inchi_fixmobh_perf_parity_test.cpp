// Standalone parity, cache-safety, and performance regression test for
// inchi_fixmobh.h (lazy stereoMarks / allChargeEdges and provably-equivalent
// ReInchified reuse between fixMobileHRestored and restoreProtons).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/inchi_fixmobh_perf_parity_test.cpp -o /tmp/inchi_fixmobh_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/inchi_fixmobh_perf_parity_test.cpp -o /tmp/inchi_fixmobh_asan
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

  // Covers tautomers, zwitterions, protonated/deprotonated species, multi-component
  // salts, heterocycles, stereo double bonds & centres, and macrocycles.
  const std::vector<std::string> corpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "CC(=O)[O-]",
    "CC[NH3+]",
    "C[N+](C)(C)CC(=O)[O-]",
    "CC(=O)[O-].[Na+]",
    "CC[NH3+].[Cl-]",
    "c1nnn[nH]1",
    "c1ccc([N+](=O)[O-])cc1",
    "CS(=O)C",
    "O=C(O)[C@H](O)[C@@H](O)C(=O)O",
    "C/C=C/C=C\\C",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
    "CC(=O)O.CCO.O",
    "NC(Cc1c[nH]cn1)C(=O)O",
  };

  // 1. Fresh nativeRestoreHooks() per molecule AND reused single RestoreHooks across >40 calls
  uint64_t hFresh = 14695981039346656037ULL;
  uint64_t hReused = 14695981039346656037ULL;
  auto sharedHooks = lf::chem::inchi::nativeRestoreHooks();
  for (int rep = 0; rep < 3; ++rep) {
    for (const auto& smi : corpus) {
      std::string j1 = lf::chem::inchi::roundTripSummaryJson(lf::chem::inchi::inchiRoundTrip(smi));
      std::string j2 = lf::chem::inchi::roundTripSummaryJson(lf::chem::inchi::inchiRoundTrip(smi, sharedHooks));
      check(j1 == j2, "reused RestoreHooks must match fresh nativeRestoreHooks() identically");
      if (rep == 0) {
        mixStr(hFresh, j1);
        mixStr(hReused, j2);
      }
    }
  }
  check(hFresh == hReused, "fresh vs reused hooks hash mismatch");
  constexpr uint64_t kExpectedRtHash = 0x38a30f24c3c6825aULL;
  check(hFresh == kExpectedRtHash, "inchiRoundTrip corpus hash drifted from baseline");

  // 2. Performance smoke check (25 iterations)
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
  printf("inchi_fixmobh_perf_parity_test: OK rt=%016llx ms=%.2f\n",
         (unsigned long long)hFresh, ms);
  return 0;
}
