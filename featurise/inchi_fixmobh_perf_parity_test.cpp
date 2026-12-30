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

  // 2. Direct stereoMarks (tetrahedral centre + allene graph path + double bond)
  {
    lf::chem::inchi::ParsedComponent comp;
    comp.atoms = {"C", "C", "C", "C", "O"};
    comp.fixedH = {2, 0, 2, 0, 1};
    comp.bonds = {{0, 1}, {1, 2}, {2, 3}, {3, 4}};
    comp.stereoCentres.push_back({1, "+"});  // fixedH==0 && "C" -> triggers allene graph path
    comp.stereoCentres.push_back({3, "+"});
    comp.stereoBonds.push_back({2, 3, "+"});
    const auto sm = lf::chem::inchi::stereoMarks(comp);
    check(sm.pParity.size() == 5 && sm.sbParity.size() == 5, "stereoMarks output sizes");
    check(sm.pParity[1] == 1 && sm.pParity[3] == 1, "stereoMarks pParity flags");
    check(sm.sbParity[2] == 1 && sm.sbParity[3] == 1, "stereoMarks sbParity flags");
    // Non-allene fast path (needGraph == false)
    comp.fixedH[1] = 1;
    comp.stereoCentres.resize(1);
    const auto smFast = lf::chem::inchi::stereoMarks(comp);
    check(smFast.pParity[1] == 1 && smFast.pParity[3] == 0, "stereoMarks fast path pParity");
  }

  // 3. Protonated/deprotonated chiral species (non-zero /p + stereo)
  for (const char* smi : {"[NH3+][C@@H](C)C(=O)O", "C[C@H](O)C(=O)[O-]", "N[C@@H](CC(=O)[O-])C(=O)O"}) {
    std::string j1 = lf::chem::inchi::roundTripSummaryJson(lf::chem::inchi::inchiRoundTrip(smi));
    std::string j2 = lf::chem::inchi::roundTripSummaryJson(lf::chem::inchi::inchiRoundTrip(smi, sharedHooks));
    check(j1 == j2 && !j1.empty(), "charged chiral species parity");
  }

  // 4. >128-atom connected component (isSingleComponent heap fallback) + disconnected >128
  {
    const int nBig = 140;
    std::string bigChain(nBig, 'C');
    auto rtBig = lf::chem::inchi::inchiRoundTrip(bigChain, sharedHooks);
    check((int)rtBig.atoms.size() == nBig, ">128-atom chain round-trip atom count");
    lf::chem::inchi::norm_detail::Atoms g(nBig);
    for (int i = 0; i < nBig; ++i) {
      g[i].valence = 0;
      if (i > 0) g[i].neighbor[g[i].valence++] = i - 1;
      if (i + 1 < nBig) g[i].neighbor[g[i].valence++] = i + 1;
    }
    check(lf::chem::inchi::fixmobh_detail::isSingleComponent(g, nBig), "140-atom chain connected");
    // Disconnect node 139
    g[138].valence = 1;
    g[139].valence = 0;
    check(!lf::chem::inchi::fixmobh_detail::isSingleComponent(g, nBig), "140-atom split disconnected");
  }

  // 5. inpAtomsFromRestore vector-length bounds guard
  {
    lf::chem::inchi::RestoreAtom bad;
    bad.z = 6;
    bad.valence = 2;
    bad.neighbor = {0};  // intentionally shorter than valence
    bad.bondType = {1, 1};
    bool threw = false;
    try {
      (void)lf::chem::inchi::fixmobh_detail::inpAtomsFromRestore({bad});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "inpAtomsFromRestore must reject neighbor.size() < valence");
    bad.neighbor = {0, 0};
    bad.bondType = {1};  // intentionally shorter than valence
    threw = false;
    try {
      (void)lf::chem::inchi::fixmobh_detail::inpAtomsFromRestore({bad});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "inpAtomsFromRestore must reject bondType.size() < valence");
  }

  // 6. Performance smoke check (25 iterations)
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
