// Standalone parity, edge-case, and performance regression test for
// inchi_restore.h non-BNS hot paths (inchiInput O(1) tables & view-bond reuse,
// inchiCleanUp target-element fast path, flat CSR fragmentLabels, targeted tagsFor,
// setDirections empty early-out, and flat-array bioemu2Names).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/inchi_restore_view_perf_parity_test.cpp -o /tmp/inchi_restore_view_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/inchi_restore_view_perf_parity_test.cpp -o /tmp/inchi_restore_view_asan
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

  // Covers C/H/O-only (inchiCleanUp early-out), N/S/Cl/Br cleanup, radicals,
  // perchlorate reverseCleanUp, chiral/achiral tagsFor, E/Z & STEREOANY doubles,
  // multi-component fragments, and bioemu2Names.
  const std::vector<std::string> corpus = {
    "CCCCCC(=O)O",
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "C/C=C/C=C\\C",
    "c1ccc([N+](=O)[O-])cc1",
    "CN=[N+]=[N-]",
    "CS(=O)(=O)Cl",
    "[O-][Cl+3]([O-])([O-])O",
    "[O]",
    "C[S@](=O)CC",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
    "CC(=O)[O-].[Na+]",
    "C[C@H](Br)Cl.CCO",
  };

  uint64_t hRes = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    // Exercise inchiInput directly
    auto inp = inchiInput(smi);
    for (const auto& a : inp.atoms) {
      fnvMix(hRes, &a.z, sizeof(a.z));
      fnvMix(hRes, &a.charge, sizeof(a.charge));
      fnvMix(hRes, &a.implicitH, sizeof(a.implicitH));
    }
    for (const auto& b : inp.bonds) {
      fnvMix(hRes, &b.a, sizeof(b.a));
      fnvMix(hRes, &b.b, sizeof(b.b));
      fnvMix(hRes, &b.order, sizeof(b.order));
      fnvMix(hRes, &b.begin, sizeof(b.begin));
    }
    try {
      auto rt = inchiRoundTrip(smi);
      mixStr(hRes, roundTripSummaryJson(rt));
    } catch (const std::exception& e) {
      mixStr(hRes, std::string("ERR:") + e.what());
    }
  }

  // Locked golden FNV-1a digest verified identically against baseline 92f649a9
  check(hRes == 0x700ccd77abc7586aULL, "inchi_restore_view parity digest mismatch");

  // Exercise STEREOANY ('?') double bond preservation in rdkitMoleculeOf
  {
    auto parsed = parseInchi("InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3/b4-3?");
    auto mol = restoreParsed(parsed, nativeRestoreHooks());
    auto st = stereoOfParsed(parsed);
    auto tags = tagsFor(mol, st.centres);
    auto view = rdkitMoleculeOf(mol, &tags, st.doubles);
    bool foundAny = false;
    for (const auto& b : view.m.bonds) if (b.stereo == lf::chem::canon::STEREOANY) foundAny = true;
    check(foundAny, "STEREOANY double bond must be preserved");
  }

  // Performance smoke check (25 iterations)
  auto t0 = Clock::now();
  size_t totalNames = 0;
  for (int it = 0; it < 25; ++it) {
    for (const auto& smi : corpus) {
      auto inp = inchiInput(smi);
      totalNames += bioemu2Names(inp.view).size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalNames > 0, "non-zero names");
  printf("inchi_restore_view_perf_parity_test: OK res=%016llx ms=%.2f\n",
         (unsigned long long)hRes, ms);
  return 0;
}
