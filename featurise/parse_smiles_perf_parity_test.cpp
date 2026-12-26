// Standalone parity, edge-case, and performance regression test for fast
// SMILES parsing, aromaticity/kekulization, and smallestRings() in chem.h.
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/parse_smiles_perf_parity_test.cpp -o /tmp/parse_smiles_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/parse_smiles_perf_parity_test.cpp -o /tmp/parse_smiles_asan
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

static void mixGraph(uint64_t& h, const lf::chem::Graph& g) {
  mixVal(h, g.atoms.size());
  mixVal(h, g.bonds.size());
  for (const auto& a : g.atoms) {
    mixStr(h, a.symbol);
    mixVal(h, a.element);
    mixVal(h, a.aromatic);
    mixVal(h, a.charge);
    mixVal(h, a.isotope);
    mixVal(h, a.hasHydrogens);
    mixVal(h, a.hydrogens);
    mixVal(h, a.chirality);
    mixVal(h, a.mapClass);
    mixVal(h, a.bracket);
  }
  for (const auto& b : g.bonds) {
    mixVal(h, b.from);
    mixVal(h, b.to);
    mixVal(h, b.order);
    mixVal(h, b.direction);
    mixVal(h, b.ring);
    mixVal(h, b.aromatic);
    mixVal(h, b.label);
    mixVal(h, b.fromOpener);
    mixVal(h, b.hasGeometryOrder);
    mixVal(h, b.geometryOrder);
  }
}

int main() {
  using Clock = std::chrono::steady_clock;

  // 1. Representative corpus covering aromaticity, heteroatoms, cages, fused
  //    polycycles, macrocycles, organometallics, stereo, isotopes, and fragments.
  const std::vector<std::string> corpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "c1ccc2c(c1)ccc1ccccc12",
    "c1ccc2c(c1)[nH]c1ccccc12",
    "c1ccsc1",
    "c1ccoc1",
    "c1cc[se]c1",
    "c1cc[te]c1",
    "c1cc[nH]c1",
    "c1ccpcc1",
    "c1cc[pH]c1",
    "c1cc[as]cc1",
    "c1cc[asH]c1",
    "c1ccncc1",
    "C12C3C4C1C5C2C3C45",
    "C1C2CC3CC1CC(C2)C3",
    "C1CCC2(CC1)CCCCC2",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "[13CH3]c1ccc([N+](=O)[O-])cc1.[Na+].[Cl-]",
    "C/C=C/C=C\\C",
    "c1ccc2c3c(ccc2c1)ccc1ccccc13",
    "c1ccc2c(c1)c1ccccc1c1ccccc21",
    // Multi-ring porphyrin-like macrocycle
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
    // >128-atom cyclic polymer exercising Bits heap-spill (>2 uint64 words)
    std::string("C1") + std::string(140, 'C') + "1",
    // >128-atom chain with two fused rings at both ends
    std::string("c1ccccc1") + std::string(130, 'C') + "c2ccc3ccccc3c2",
    // Disconnected
    "C.C.C.O",
    "[Fe+2].[Cl-].[Cl-]",
  };

  // Empty and unkekulizable SMILES must still throw std::runtime_error
  for (const char* bad : {"", "c1ccpc1"}) {
    bool threw = false;
    try { (void)lf::chem::parseSmiles(bad, true); }
    catch (const std::runtime_error&) { threw = true; }
    check(threw, "invalid SMILES must throw");
  }

  uint64_t hParse = 14695981039346656037ULL;
  uint64_t hRings = 14695981039346656037ULL;
  uint64_t hStd = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    for (bool kek : {false, true}) {
      auto g = lf::chem::parseSmiles(smi, kek);
      mixGraph(hParse, g);
      auto rings = lf::chem::smallestRings(g);
      mixVal(hRings, rings.size());
      for (const auto& r : rings) {
        mixVal(hRings, r.size());
        for (int a : r) mixVal(hRings, a);
      }
    }
    if (!smi.empty()) {
      try {
        mixStr(hStd, lf::chem::standardisedSmiles(smi));
      } catch (const std::exception&) {
        uint64_t errTag = 0xBAD00000ULL;
        mixVal(hStd, errTag);
      }
    }
  }

  check(hParse == 0x3584617e269cdb15ULL, "parseSmiles bit-exact hash mismatch");
  check(hRings == 0xf28cfc52e344e955ULL, "smallestRings bit-exact hash mismatch");
  check(hStd   == 0x258ce9d2b378e4c0ULL, "standardisedSmiles bit-exact hash mismatch");

  // Verify specific >128-atom macrocycle ring size (141-membered ring)
  {
    auto bigRing = lf::chem::parseSmiles(std::string("C1") + std::string(140, 'C') + "1", true);
    auto rings = lf::chem::smallestRings(bigRing);
    check(rings.size() == 1 && rings[0].size() == 141, "141-membered ring must be perceived");
  }

  // Verify aromatic heteroatom kekulization preserves expected ring bond counts
  {
    auto g = lf::chem::parseSmiles("c1ccc2c(c1)[nH]c1ccccc12", true);
    check(g.atoms.size() == 13 && g.bonds.size() == 15, "carbazole atom/bond count");
    int dbl = 0;
    for (const auto& b : g.bonds) if (b.order == 2) ++dbl;
    check(dbl == 6, "carbazole must kekulize to 6 double bonds");
  }

  // Performance smoke check (200 iterations over the corpus)
  auto t0 = Clock::now();
  size_t totalAtoms = 0;
  for (int it = 0; it < 200; ++it) {
    for (const auto& smi : corpus) {
      auto g = lf::chem::parseSmiles(smi, true);
      totalAtoms += g.atoms.size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalAtoms > 0, "non-zero parsed atoms");
  printf("parse_smiles_perf_parity_test: OK parse=%016llx rings=%016llx std=%016llx ms=%.2f\n",
         (unsigned long long)hParse, (unsigned long long)hRings, (unsigned long long)hStd, ms);
  return 0;
}
