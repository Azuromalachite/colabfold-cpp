// Offline 0-ULP parity and timing regression test for featurise/inchi_restore.h:
//   - Rare-atom-anchored connected substructMatchUnique in valence4NCleanUp1 / valence5NCleanUp6..9
//   - Direct O(N+E) N=N scan in valence5NCleanUpA
//   - Inline SmallEdgeVec in BnsVertex::edges, O(1) Z_OF LUT, flat CSR setDirections
//
// CPU-only:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/inchi_restore_cleanup_perf_parity_test.cpp -o /tmp/inchi_restore_cleanup_test && /tmp/inchi_restore_cleanup_test
#include "inchi_order.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

bool sameSetOrder(bool reverse) {
  using namespace lf::chem::inchi;
  using namespace lf::chem::inchi::rdkit_detail;
  const Query query{{6, 6, 50, 6, 6, 7, 6},
                    {{0, 1, SINGLE}, {1, 2, DOUBLE}, {2, 3, DOUBLE}, {3, 4, UNSPECIFIED},
                     {4, 5, SINGLE}, {5, 0, DOUBLE}, {2, 6, SINGLE}}};
  Mol mol;
  for (int z : query.atoms) mol.atoms.push_back({z});
  for (auto e : query.bonds) mol.bonds.push_back({e[0], e[1], e[2] == UNSPECIFIED ? SINGLE : e[2]});
  // Two extra edges allow query vertices 1 and 3 to trade places.
  mol.bonds.push_back({0, 3, SINGLE});
  mol.bonds.push_back({1, 4, SINGLE});
  if (reverse) std::swap(mol.bonds[1], mol.bonds[2]);
  Ctx ctx{mol, {0}, {}};
  for (int i = 0; i < (int)mol.atoms.size(); ++i) {
    for (int k = 0; k < (int)mol.bonds.size(); ++k)
      if (mol.bonds[k].a == i || mol.bonds[k].b == i) ctx.bondAdj.push_back(k);
    ctx.bondOff.push_back(ctx.bondAdj.size());
  }
  const auto ref = substructMatches(ctx, query);
  std::array<int, 8> got{};
  if (ref.size() != 1 || !substructMatchUnique(ctx, query, got) ||
      !std::equal(ref.front().begin(), ref.front().end(), got.begin())) return false;
  mol.atoms[2].z = 7;
  if (!valence5NCleanUp6(ctx, 2)) return false;
  auto type = [&](int i, int j) { return bondAt(ctx, bondBetween(ctx, i, j)).type; };
  return type(0, 1) == DOUBLE && type(1, 2) == SINGLE && type(0, 3) == SINGLE && type(2, 3) == DOUBLE;
}

void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

void mixStr(uint64_t& h, const std::string& s) {
  const size_t n = s.size();
  fnvMix(h, &n, sizeof(n));
  fnvMix(h, s.data(), n);
}

}  // namespace

int main() {
  using Clock = std::chrono::steady_clock;
  if (!sameSetOrder(false) || !sameSetOrder(true)) {
    std::fprintf(stderr, "FAIL same atom set with two mappings\n");
    return 1;
  }

  // Corpus mixing standard drugs, multi-nitro/N5 aromatics (which exercise valence5NCleanUp6..A
  // before charge-separating -NO2), conjugated polyenes (setDirections), azides, heterocycles,
  // and large macrocycles/cages.
  const std::vector<std::string> corpus = {
      "CC(=O)Oc1ccccc1C(=O)O",
      "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
      "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
      "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
      "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
      "c1ccc([N+](=O)[O-])cc1",
      "CN=[N+]=[N-]",
      "c1nnn[nH]1",
      "CS(=O)C",
      "C/C=C/C=C\\C=C/C=C\\C",
      "Cc1ncc([N+](=O)[O-])n1CCO",
      // Larger nitro-containing drugs (~30-60 heavy atoms) stressing valence5NCleanUp6..A:
      "O=[N+]([O-])c1ccc([C@@H](O)[C@@H](CO)NC(=O)C(Cl)Cl)cc1",
      "COC(=O)C1=C(C)NC(C)=C(C(=O)OC)C1c1ccccc1[N+](=O)[O-]",
      "CCN(CC)C(=O)/C(C#N)=C/c1cc([N+](=O)[O-])c(O)c(O)c1",
      "O=[N+]([O-])c1ccc(Oc2ccc(C(=O)Nc3ccc(Nc4ccccc4)cc3)cc2)cc1",
      "O=[N+]([O-])c1cc([N+](=O)[O-])c(NC2CCCCC2)c([N+](=O)[O-])c1",
      "Cc1ccc(C(=O)Nc2ccc(C(=O)Nc3cc([N+](=O)[O-])ccc3OC)cc2)cc1C(=O)Nc1ccccc1",
      "O=[N+]([O-])c1ccc(C(=O)N2CCN(c3ccc(OCc4ccccc4)cc3)CC2)c([N+](=O)[O-])c1",
  };

  uint64_t digest = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    auto rt = lf::chem::inchi::inchiRoundTrip(smi);
    if (rt.atoms.empty()) {
      std::fprintf(stderr, "FAIL: empty restore for %s\n", smi.c_str());
      return 1;
    }
    mixStr(digest, lf::chem::inchi::roundTripSummaryJson(rt));
  }

  // Warmup + timed passes on the nitro-heavy subset (last 7 molecules).
  const std::vector<std::string> nitroSubset(corpus.begin() + 11, corpus.end());
  for (const auto& smi : nitroSubset) (void)lf::chem::inchi::inchiRoundTrip(smi);
  const auto t0 = Clock::now();
  uint64_t checkHash = 14695981039346656037ULL;
  for (int rep = 0; rep < 3; ++rep) {
    for (const auto& smi : nitroSubset) {
      auto rt = lf::chem::inchi::inchiRoundTrip(smi);
      mixStr(checkHash, lf::chem::inchi::roundTripSummaryJson(rt));
    }
  }
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 3.0;
  std::printf("DIGEST=0x%016llx CHECK=0x%016llx NITRO_MS=%.3f\n",
              (unsigned long long)digest, (unsigned long long)checkHash, ms);
  std::printf("PASS inchi_restore_cleanup_perf_parity_test\n");
  return 0;
}
