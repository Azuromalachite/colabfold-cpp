// Standalone parity, edge-case, and performance regression test for
// inchi_order.h (cached symbolOf, fast stereo0DOf without unconditional adjacency,
// flat local/index maps replacing std::map, single-component fast-path, and
// move-based parsedOfLayers inside inchiRoundTrip).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/inchi_order_perf_parity_test.cpp -o /tmp/inchi_order_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/inchi_order_perf_parity_test.cpp -o /tmp/inchi_order_asan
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

  // 1. symbolOf edge case: invalid Z throws
  {
    bool threw = false;
    try { (void)roundtrip_detail::symbolOf(0); }
    catch (const std::runtime_error&) { threw = true; }
    check(threw, "symbolOf(0) must throw");
    check(roundtrip_detail::symbolOf(17) == "Cl", "symbolOf(17) == Cl");
  }

  // 2. Diverse corpus: achiral, tetrahedral stereo, E/Z polyenes, multi-component salts,
  // explicit [H] removal, tautomers, macrocycles, and cages.
  const std::vector<std::string> corpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "C/C=C/C=C\\C",
    "C/C=C/C=C/C(=O)O",
    "O=C(O)[C@H](O)[C@@H](O)C(=O)O",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
    "CC(=O)[O-].[Na+]",
    "CC[NH3+].[Cl-]",
    "C[C@H](O)CC.C/C=C/C.O",
    "[H][C@](C)(N)C(=O)O",
    "c1nnn[nH]1",
    "C12C3C4C1C5C2C3C45",
  };

  uint64_t hOrder = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    // Exercise both inchiLayers + parsedOfLayers (const ref) and inchiRoundTrip (move path)
    auto layers = inchiLayers(smi);
    auto parsed = parsedOfLayers(layers);
    check(parsed.components.size() == layers.components.size(), "parsedOfLayers component count");
    auto rt = inchiRoundTrip(smi);
    mixStr(hOrder, roundTripSummaryJson(rt));
  }

  // Locked golden FNV-1a digest verified identically against baseline 92f649a9
  check(hOrder == 0x940c99a9783eda00ULL, "inchi_order parity digest mismatch");

  // 3. Performance smoke check (25 iterations)
  auto t0 = Clock::now();
  size_t totalAtoms = 0;
  for (int it = 0; it < 25; ++it) {
    for (const auto& smi : corpus) {
      auto rt = inchiRoundTrip(smi);
      totalAtoms += rt.atoms.size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalAtoms > 0, "non-zero atoms");
  printf("inchi_order_perf_parity_test: OK rt=%016llx ms=%.2f\n",
         (unsigned long long)hOrder, ms);
  return 0;
}
