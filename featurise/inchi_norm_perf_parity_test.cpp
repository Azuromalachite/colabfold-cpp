// Standalone parity, edge-case, and performance regression test for
// inchi_norm.h (fast getNumH, cached elementSymbolOf, flat CSR extractStructure,
// move-based single-component normalization, removeTerminalHDT early-out,
// iterative findBase, and templated fixSOxide).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/inchi_norm_perf_parity_test.cpp -o /tmp/inchi_norm_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/inchi_norm_perf_parity_test.cpp -o /tmp/inchi_norm_asan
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

  // 1. Explicit H / H2 / S-oxide / multi-component / tautomer normalization checks
  {
    using namespace lf::chem::inchi;
    // Explicit terminal H removal path in removeTerminalHDT (H-C-H + H2)
    NormInputMol ch4;
    ch4.atoms.push_back(NormInputAtom{6, "", 0, 0, std::nullopt, 0, 0});
    for (int i = 0; i < 4; ++i) {
      ch4.atoms.push_back(NormInputAtom{1, "", 0, 0, std::nullopt, 0, 0});
      ch4.bonds.push_back(NormInputBond{0, i + 1, 1});
    }
    auto res = inchiNormalize(ch4);
    check(res.components.size() == 1 && res.components[0].comp.atoms.size() == 1 &&
              res.components[0].comp.atoms[0].numH == 4,
          "explicit CH4 terminal H removal must fold 4 Hs onto C");

    // Explicit H2 path (numH == 2 && numAtoms == 2)
    NormInputMol h2;
    h2.atoms.push_back(NormInputAtom{1, "", 0, 0, std::nullopt, 0, 0});
    h2.atoms.push_back(NormInputAtom{1, "", 0, 0, std::nullopt, 0, 0});
    h2.bonds.push_back(NormInputBond{0, 1, 1});
    auto rh2 = inchiNormalize(h2);
    check(rh2.components.size() == 1 && rh2.components[0].comp.atoms.size() == 1 &&
              rh2.components[0].comp.atoms[0].numH == 1,
          "explicit H2 must fold to 1 H atom with numH=1");

    // Unknown element must still throw
    NormInputMol bad;
    bad.atoms.push_back(NormInputAtom{999, "", 0, 0, std::nullopt, 0, 0});
    bool threw = false;
    try { (void)inchiNormalize(bad); }
    catch (const std::runtime_error&) { threw = true; }
    check(threw, "unknown element Z=999 must throw");
  }

  // 2. Diverse corpus exercising S-oxides, nitro, azides, tautomers, salts, cages, macrocycles
  const std::vector<std::string> corpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "CS(=O)C",
    "CS(=O)(=O)C",
    "OS(=O)(=O)O",
    "c1ccc([N+](=O)[O-])cc1",
    "CN=[N+]=[N-]",
    "c1nnn[nH]1",
    "CC(=O)[O-].[Na+]",
    "CC[NH3+].[Cl-]",
    "C12C3C4C1C5C2C3C45",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
    "CC(=O)O.CCO.O",
  };

  uint64_t hNorm = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    auto rt = lf::chem::inchi::inchiRoundTrip(smi);
    mixStr(hNorm, lf::chem::inchi::roundTripSummaryJson(rt));
  }
  constexpr uint64_t kExpectedRtHash = 0x6964f43d2948cb15ULL;
  check(hNorm == kExpectedRtHash, "inchiRoundTrip corpus hash drifted from baseline");

  // 3. Performance smoke check (25 iterations)
  auto t0 = Clock::now();
  size_t totalComps = 0;
  for (int it = 0; it < 25; ++it) {
    for (const auto& smi : corpus) {
      auto layers = lf::chem::inchi::inchiLayers(smi);
      totalComps += layers.components.size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalComps > 0, "non-zero normalized components");
  printf("inchi_norm_perf_parity_test: OK rt=%016llx ms=%.2f\n",
         (unsigned long long)hNorm, ms);
  return 0;
}
