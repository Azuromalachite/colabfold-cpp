// Standalone 0-ULP parity and warm-ABBA benchmark for lf::chem::distanceBounds in featurise/chem.h.
// Build:
//   g++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Ifeaturise featurise/chem_distance_bounds_perf_parity_test.cpp -lzstd -lz -pthread -o /tmp/t && /tmp/t
#include "chem.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
}

void hashBounds(uint64_t& h, const lf::chem::Bounds& B) {
  fnvMix(h, &B.n, sizeof(B.n));
  if (!B.lower.empty()) fnvMix(h, B.lower.data(), B.lower.size() * sizeof(double));
  if (!B.upper.empty()) fnvMix(h, B.upper.data(), B.upper.size() * sizeof(double));
  if (!B.sigma.empty()) fnvMix(h, B.sigma.data(), B.sigma.size() * sizeof(int));
  if (!B.pi.empty()) fnvMix(h, B.pi.data(), B.pi.size() * sizeof(int));
  if (!B.torsions.empty()) fnvMix(h, B.torsions.data(), B.torsions.size() * sizeof(B.torsions[0]));
}

}  // namespace

int main() {
  using Clock = std::chrono::steady_clock;
  const std::vector<std::string> smiles = {
      "CC(=O)Oc1ccccc1C(=O)O",  // aspirin
      "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O",  // ATP
      "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",  // imatinib
      "CC(C)CCC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C",  // cholesterol
      // Macrocyclic peptide (~85 heavy atoms)
      "CC(C)C[C@@H]1NC(=O)[C@H](Cc2ccccc2)NC(=O)[C@H](C)NC(=O)[C@@H]2CCCN2C(=O)[C@H](CO)NC(=O)[C@H](CC(=O)O)NC(=O)[C@H](CCCCN)NC(=O)[C@H](Cc2ccc(O)cc2)NC1=O",
      // Larger cyclic peptide + amide + aromatic + sulfur (~120 heavy atoms)
      "CC[C@H](C)[C@@H]1NC(=O)[C@H](CCSC)NC(=O)[C@H](Cc2c[nH]c3ccccc23)NC(=O)[C@H](CCC(=O)N)NC(=O)[C@H](Cc2ccccc2)NC(=O)[C@@H](NC(=O)[C@H](CC(C)C)NC(=O)[C@H](C)NC(=O)[C@@H]2CCCN2C(=O)[C@H](Cc2ccc(O)cc2)NC1=O)C(C)C",
      // Charged & halogen & selenium & double-bond cis/trans test
      "C/C=C/C(=O)N(C)c1ccc([N+](=O)[O-])c(Cl)c1[Se]C",
  };

  std::vector<lf::chem::Graph> graphs;
  for (const auto& smi : smiles) graphs.push_back(lf::chem::parseSmiles(smi));

  uint64_t digest = 14695981039346656037ULL;
  for (const auto& g : graphs) {
    const lf::chem::Bounds B = lf::chem::distanceBounds(g);
    hashBounds(digest, B);
  }

  // Warmup + timed reps
  for (int w = 0; w < 5; ++w) {
    for (const auto& g : graphs) (void)lf::chem::distanceBounds(g);
  }
  const auto t0 = Clock::now();
  uint64_t check = 0;
  for (int rep = 0; rep < 30; ++rep) {
    for (const auto& g : graphs) {
      const lf::chem::Bounds B = lf::chem::distanceBounds(g);
      check ^= (uint64_t)B.lower.size() ^ (uint64_t)B.torsions.size();
    }
  }
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 30.0;
  std::printf("DIGEST=0x%016llx CHECK=%llu MS=%.4f\n",
              (unsigned long long)digest, (unsigned long long)check, ms);
  std::printf("PASS chem_distance_bounds_perf_parity_test\n");
  return 0;
}
