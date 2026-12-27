// Standalone parity, edge-case, and performance regression test for
// inchi_restore.h BNS & network construction hot paths (touched-vertex O(|scanQ|)
// SearchState reset, iterative findBase, inlined BNS neighbor/rescap loops,
// SearchState reuse across restoreBonds passes, stack minRingThroughBond/vOf,
// cached CN_LIST(), move-based atomsFromComponent & restoreParsed).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/inchi_restore_bns_perf_parity_test.cpp -o /tmp/inchi_restore_bns_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/inchi_restore_bns_perf_parity_test.cpp -o /tmp/inchi_restore_bns_asan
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

  // Covers conjugated aromatics, fused heterocycles, pyridinium/N+ rings (6 & 8 membered),
  // mobile-H tautomers, nitro/azide/sulfone charge structs, cages, macrocycles, salts,
  // and large (>256 atom) ring/chain fallback paths.
  std::vector<std::string> corpus = {
    "c1ccccc1",
    "c1ccncc1",
    "c1ccc2ncccc2c1",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
    "c1ccc([N+](=O)[O-])cc1",
    "CN=[N+]=[N-]",
    "c1nnn[nH]1",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
    "C1=CC=C2C(=C1)C=CC3=CC=CC=C32",
    "C12C3C4C1C5C2C3C45",
    "C/C=C/C=C\\C=C/C",
    "CC(=O)[O-].[Na+]",
    "CC[NH3+].[Cl-]",
  };

  // Large (>256 atom) conjugated chain to exercise heap fallback in minRingThroughBond & SearchState growth
  {
    std::string big = "C1=";
    for (int i = 0; i < 140; ++i) big += "CC=";
    big += "C1";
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

  // Verify SearchState remains clean when reused across multiple independent networks
  {
    restore_detail::SearchState st;
    for (int k = 0; k < 4; ++k) {
      auto parsed = parseInchi("InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H");
      auto at = atomsFromComponent(parsed.components[0]);
      auto built = buildRestoreNetwork(at, parsed.components[0].groups, parsed.components[0].charge);
      int total = 0;
      for (int pass = 0; pass < 16; ++pass) {
        int d = balancedNetworkSearchWithState(built.net, st, true);
        if (d > 0) total += d;
        else break;
      }
      check(total == 3, "benzene restoration BNS flow must equal 3 on reused SearchState");
    }
  }

  // Locked golden FNV-1a digest verified identically against baseline 9f15f3f5
  check(hRes == 0xdb2610bae06bbe05ULL, "inchi_restore_bns parity digest mismatch");

  // Performance smoke check (20 iterations)
  auto t0 = Clock::now();
  size_t totalAtoms = 0;
  for (int it = 0; it < 20; ++it) {
    for (size_t i = 0; i + 1 < corpus.size(); ++i) {
      auto rt = inchiRoundTrip(corpus[i]);
      totalAtoms += rt.mol.atoms.size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalAtoms > 0, "non-zero atoms");
  std::printf("inchi_restore_bns_perf_parity_test: OK res=%016llx ms=%.2f\n",
              (unsigned long long)hRes, ms);
  return 0;
}
