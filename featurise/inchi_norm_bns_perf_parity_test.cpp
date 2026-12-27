// Standalone parity, edge-case, and performance regression test for
// inchi_norm.h BNS search & input normalization hot paths (direct-indexed
// bnsSearch neighbor/rescap loops without EdgePtr overhead, pre-sized
// CGroup/CCandidate/SCandidate & altp vectors, and move-based inpAtomsFrom /
// inchiNormalizeInp / inchiNormalizeComponent).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/inchi_norm_bns_perf_parity_test.cpp -o /tmp/inchi_norm_bns_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/inchi_norm_bns_perf_parity_test.cpp -o /tmp/inchi_norm_bns_asan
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

  // Covers alternating bond marking, TACN/tautomer groups, positive charge migration,
  // salt charge groups, radicals (BNS_EF_RAD_SRCH), S-oxides, nitro/azide, and
  // inchiNormalizeInp / inchiNormalizeComponent move paths.
  const std::vector<std::string> corpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
    "c1nnn[nH]1",
    "c1ccc([N+](=O)[O-])cc1",
    "CN=[N+]=[N-]",
    "CS(=O)C",
    "CS(=O)(=O)C",
    "OS(=O)(=O)O",
    "[O]",
    "C[CH2]",
    "CC(=O)[O-].[Na+]",
    "CC[NH3+].[Cl-]",
    "NC(=N)N",
    "O=C(O)c1ccc(N)cc1",
  };

  uint64_t hRes = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    try {
      auto rt = inchiRoundTrip(smi);
      mixStr(hRes, roundTripSummaryJson(rt));
    } catch (const std::exception& e) {
      mixStr(hRes, std::string("ERR:") + e.what());
    }
  }

  // Exercise inchiNormalizeInp and inchiNormalizeComponent directly
  {
    std::vector<NormInpAtom> atoms(3);
    atoms[0].z = 6; atoms[0].neighbors = {1, 2}; atoms[0].bondTypes = {1, 2}; atoms[0].numH = 1;
    atoms[1].z = 8; atoms[1].neighbors = {0};    atoms[1].bondTypes = {1};    atoms[1].numH = 1;
    atoms[2].z = 8; atoms[2].neighbors = {0};    atoms[2].bondTypes = {2};    atoms[2].numH = 0;
    auto nr = inchiNormalizeInp(atoms);
    check(nr.components.size() == 1 && nr.components[0].comp.tgroups.size() == 1,
          "formic acid inchiNormalizeInp must produce 1 t-group");
    auto nc = inchiNormalizeComponent(atoms, 0);
    check(!nc.deleted && nc.comp.tgroups.size() == 1,
          "formic acid inchiNormalizeComponent must produce 1 t-group");
  }

  // Locked golden FNV-1a digest verified identically against baseline 9f15f3f5
  check(hRes == 0xd214b74e34db7876ULL, "inchi_norm_bns parity digest mismatch");

  // Performance smoke check (25 iterations)
  auto t0 = Clock::now();
  size_t totalComps = 0;
  for (int it = 0; it < 25; ++it) {
    for (const auto& smi : corpus) {
      auto layers = inchiLayers(smi);
      totalComps += layers.components.size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalComps > 0, "non-zero components");
  std::printf("inchi_norm_bns_perf_parity_test: OK res=%016llx ms=%.2f\n",
              (unsigned long long)hRes, ms);
  return 0;
}
