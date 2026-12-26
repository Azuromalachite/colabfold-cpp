// Standalone parity, edge-case, and performance regression test for
// SmallVec-backed adjacency, flat aromaticity/CIP arrays, and HanoiRunner
// scratch reuse in canon_rank.h.
//
// Compile & run:
//   g++ -O3 -std=c++17 -Wall -Wextra featurise/canon_rank_perf_parity_test.cpp -o /tmp/canon_rank_test
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined featurise/canon_rank_perf_parity_test.cpp -o /tmp/canon_rank_asan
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

int main() {
  using Clock = std::chrono::steady_clock;

  // 1. Direct SmallVec spill/copy/move/sort stress test (degree > 6).
  {
    lf::chem::Graph g;
    // Star graph: central metal atom (index 0) bonded to 10 ligands (> SmallVec inline cap 6)
    lf::chem::Atom center;
    center.symbol = "Fe";
    center.element = 26;
    center.bracket = true;
    g.atoms.push_back(center);
    for (int i = 0; i < 10; ++i) {
      lf::chem::Atom lig;
      lig.symbol = (i % 2 == 0) ? "N" : "O";
      lig.element = (i % 2 == 0) ? 7 : 8;
      lig.bracket = true;
      g.atoms.push_back(lig);
      lf::chem::Bond b;
      b.from = 0;
      b.to = i + 1;
      b.order = 1;
      g.bonds.push_back(b);
    }
    auto rd = lf::chem::canon::rdkitMolecule(g);
    auto cip = lf::chem::canon::assignAtomCIPRanks(rd);
    auto view = lf::chem::canon::rdkitViewOfGraph(g);
    auto ranks = lf::chem::canon::rankMolAtoms(view);
    check(cip.size() == 11 && ranks.size() == 11, "high-degree star graph must rank all 11 atoms");
    check(view.m.atomBonds[0].size() == 10, "high-degree star atom must retain all 10 incident bonds");
    // Exercise copy & move on View and re-rank
    auto viewCopy = view;
    auto viewMoved = std::move(viewCopy);
    auto ranks2 = lf::chem::canon::rankMolAtoms(viewMoved);
    check(ranks == ranks2, "copy/move of high-degree View must preserve ranks");
  }

  // 2. Diverse corpus covering chiral centers, E/Z bonds, CIP recursion, cages,
  //    spiro, fused aromatics, macrocycles, isotopes, and hypervalent centers.
  const std::vector<std::string> corpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "C[C@H](O)C(=O)O",
    "O=C(O)[C@H](O)[C@@H](O)C(=O)O",
    "O=C(O)[C@H](O)[C@H](O)C(=O)O",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "C12C3C4C1C5C2C3C45",
    "C1C2CC3CC1CC(C2)C3",
    "C1CCC2(CC1)CCCCC2",
    "C/C=C/C=C\\C",
    "F[S](F)(F)(F)(F)F",
    "[W](C)(C)(C)(C)(C)(C)(C)C",
    "c1ccc2c(c1)ccc1ccccc12",
    "c1ccc2c3c(ccc2c1)ccc1ccccc13",
    "[13CH3][C@H](O)[14CH2]C",
    "C",
    "CC",
  };

  uint64_t hCanon = 14695981039346656037ULL;
  uint64_t hStd = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    auto g = lf::chem::parseSmiles(smi, true);
    auto rd = lf::chem::canon::rdkitMolecule(g);
    auto cip = lf::chem::canon::assignAtomCIPRanks(rd);
    for (int c : cip) mixVal(hCanon, c);
    auto view = lf::chem::canon::rdkitViewOfGraph(g);
    auto ranks = lf::chem::canon::rankMolAtoms(view);
    for (int rk : ranks) mixVal(hCanon, rk);
    auto cr = lf::chem::canonicalRankAtoms(smi);
    for (int rk : cr.ranks) mixVal(hCanon, rk);
    for (const auto& nm : cr.heavyAtomNames) mixStr(hCanon, nm);
    try {
      mixStr(hStd, lf::chem::standardisedSmiles(smi));
    } catch (const std::exception&) {
      uint64_t errTag = 0xBAD00000ULL;
      mixVal(hStd, errTag);
    }
  }

  check(hCanon == 0x5f011e7f4b2251bbULL, "canon_rank bit-exact hash mismatch");
  check(hStd   == 0xb8f9b77ae59832dbULL, "standardisedSmiles bit-exact hash mismatch");

  // 3. Performance smoke check (100 iterations over the corpus)
  auto t0 = Clock::now();
  size_t totalRanked = 0;
  for (int it = 0; it < 100; ++it) {
    for (const auto& smi : corpus) {
      auto g = lf::chem::parseSmiles(smi, true);
      auto view = lf::chem::canon::rdkitViewOfGraph(g);
      auto ranks = lf::chem::canon::rankMolAtoms(view);
      totalRanked += ranks.size();
    }
  }
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  check(totalRanked > 0, "non-zero ranked atoms");
  printf("canon_rank_perf_parity_test: OK canon=%016llx std=%016llx ms=%.2f\n",
         (unsigned long long)hCanon, (unsigned long long)hStd, ms);
  return 0;
}
