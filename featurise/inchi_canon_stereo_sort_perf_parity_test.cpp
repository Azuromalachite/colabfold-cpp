// Standalone parity, edge-case, and performance regression test for
// inchi_canon.h hot paths (stack buffers in setStereoBondsParity &
// isBondInNmaxMembRing, allocation-free 2-byte elCode skeletonInvariants,
// strict-total-order std::sort in differentiateRanks2 & fixCanonEquivalenceInfo,
// and pre-reserved removedH in inpAtomsFromComp).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/inchi_canon_stereo_sort_perf_parity_test.cpp -o /tmp/inchi_canon_ss_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/inchi_canon_stereo_sort_perf_parity_test.cpp -o /tmp/inchi_canon_ss_asan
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
  using namespace lf::chem::inchi;

  // Covers E/Z double bonds, cumulenes/allenes, ring stereo bonds (7-, 8-, 10-membered rings),
  // symmetric cages (heavy rank refinement), multi-element Hill invariants (including 1- & 2-letter
  // symbols and potential 2-byte straddling), tautomers, explicit H, and >256-atom heap fallback.
  std::vector<std::string> corpus = {
    "C/C=C/C",
    "C/C=C\\C",
    "C/C=C/C=C\\C=C/C",
    "CC=C=CC",
    "C1=CCCCCC1",
    "C1/C=C\\CCCCC1",
    "C1/C=C/CCCCCCC1",
    "C12C3C4C1C5C2C3C45",
    "C1C2CC3CC1CC(C2)C3",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
    "c1cc(Br)c(Cl)c(F)c1[Si](C)(C)P(=O)(O)O",
    "C[N+](=O)[O-]",
    "CN=[N+]=[N-]",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
  };

  // Large (>256 atom) ring with double bonds to exercise heap fallback in skeletonInvariants & isBondInNmaxMembRing
  {
    std::string big = "C1/C=C/";
    for (int i = 0; i < 260; ++i) big += "C";
    big += "1";
    corpus.push_back(big);
  }

  uint64_t hRes = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    try {
      auto rt = inchiRoundTrip(smi);
      mixStr(hRes, roundTripSummaryJson(rt));
    } catch (const std::exception& e) {
      mixStr(hRes, std::string("ERR:") + e.what());
    }
  }

  // Locked golden FNV-1a digest verified identically against baseline 9f15f3f5
  check(hRes == 0xe0e6be1986e8a11bULL, "inchi_canon_stereo_sort parity digest mismatch");

  // Performance smoke check (20 iterations)
  auto t0 = Clock::now();
  size_t totalLen = 0;
  for (int it = 0; it < 20; ++it) {
    for (size_t i = 0; i + 1 < corpus.size(); ++i) {
      auto rt = inchiRoundTrip(corpus[i]);
      totalLen += rt.mol.atoms.size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalLen > 0, "non-zero inchi output");
  std::printf("inchi_canon_stereo_sort_perf_parity_test: OK res=%016llx ms=%.2f\n",
              (unsigned long long)hRes, ms);
  return 0;
}
