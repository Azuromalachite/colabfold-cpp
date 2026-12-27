// Standalone parity, edge-case, and performance regression test for
// canon_rank.h (perceiveAromaticity early-outs & index-only candidate rings,
// rdkitMolecule degree pre-reservation, rdkitViewOfGraph lazy adjacency and
// pre-reserved AddHs, and legacyStereoPerception stack buffers / ring-stereo fast path).
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/canon_rank_view_perf_parity_test.cpp -o /tmp/canon_rank_view_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/canon_rank_view_perf_parity_test.cpp -o /tmp/canon_rank_view_asan
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "chem.h"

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

int main() {
  using Clock = std::chrono::steady_clock;
  using namespace lf::chem;

  // Covers acyclic, saturated rings, fused aromatics, chiral centres, E/Z polyenes,
  // cis/trans ring stereo (1,4-dimethylcyclohexane), secondary phosphine/arsine, and salts.
  const std::vector<std::string> corpus = {
    "CCCCCC(=O)O",
    "C1CCCCC1",
    "C[C@H]1CC[C@@H](C)CC1",
    "C[C@H]1CC[C@H](C)CC1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "C/C=C/C=C\\C",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
    "C[P@H]CC",
    "C[As@H]CC",
    "C[S@](=O)CC",
    "C12C3C4C1C5C2C3C45",
    "CC(=O)[O-].[Na+]",
  };

  uint64_t hView = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    Graph g = parseSmiles(smi, true);
    for (bool addHs : {false, true}) {
      auto v = canon::rdkitViewOfGraph(g, nullptr, addHs, true);
      int n = (int)v.m.atoms.size();
      int nb = (int)v.m.bonds.size();
      fnvMix(hView, &v.heavyCount, sizeof(v.heavyCount));
      fnvMix(hView, &n, sizeof(n));
      fnvMix(hView, &nb, sizeof(nb));
      for (const auto& a : v.m.atoms) {
        fnvMix(hView, &a.element, sizeof(a.element));
        fnvMix(hView, &a.tag, sizeof(a.tag));
        fnvMix(hView, &a.aromatic, sizeof(a.aromatic));
        fnvMix(hView, &a.hs, sizeof(a.hs));
        fnvMix(hView, &a.rings, sizeof(a.rings));
      }
      for (const auto& b : v.m.bonds) {
        fnvMix(hView, &b.a, sizeof(b.a));
        fnvMix(hView, &b.b, sizeof(b.b));
        fnvMix(hView, &b.type, sizeof(b.type));
        fnvMix(hView, &b.stereo, sizeof(b.stereo));
        fnvMix(hView, &b.aromatic, sizeof(b.aromatic));
      }
      for (const auto& rs : v.m.ringStereo) {
        size_t rsz = rs.size();
        fnvMix(hView, &rsz, sizeof(rsz));
        for (int x : rs) fnvMix(hView, &x, sizeof(x));
      }
    }
    // Also exercise presetTags path (lazy adjacency skipped)
    std::vector<int> preset(g.atoms.size(), canon::CHI_UNSPECIFIED);
    if (!preset.empty()) preset[0] = canon::CHI_CW;
    auto vp = canon::rdkitViewOfGraph(g, &preset, true, true);
    for (const auto& a : vp.m.atoms) fnvMix(hView, &a.tag, sizeof(a.tag));
  }

  // Locked golden FNV-1a digest verified identically against baseline 92f649a9
  check(hView == 0xdaf6923ff4de469aULL, "rdkitViewOfGraph parity digest mismatch");

  // Performance smoke check (50 iterations)
  auto t0 = Clock::now();
  size_t totalAtoms = 0;
  for (int it = 0; it < 50; ++it) {
    for (const auto& smi : corpus) {
      auto v = canon::rdkitView(smi);
      totalAtoms += v.m.atoms.size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalAtoms > 0, "non-zero atoms");
  printf("canon_rank_view_perf_parity_test: OK view=%016llx ms=%.2f\n",
         (unsigned long long)hView, ms);
  return 0;
}
