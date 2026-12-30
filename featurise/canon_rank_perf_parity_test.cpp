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

  // 2b. Extended edge-case parity lock (empty, singleton, symmetric cages, fused polyaromatics,
  //     cyclic peptide macrocycle, dendrimer, disconnected chiral salts, ringStereo, possibleStereoCentres).
  {
    auto mixI = [](uint64_t& h, const std::vector<int>& v) {
      size_t n = v.size();
      mixVal(h, n);
      if (n) fnvMix(h, v.data(), n * sizeof(int));
    };
    auto mixC = [](uint64_t& h, const std::vector<char>& v) {
      size_t n = v.size();
      mixVal(h, n);
      if (n) fnvMix(h, v.data(), n);
    };
    std::string d3 = "C";
    for (int k = 0; k < 3; ++k) d3 = "C(" + d3 + ")(" + d3 + ")" + d3;
    const std::vector<std::string> extra = {
      "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67",
      "C1CC2C3CC(C1)C4CC(C2)C5CC(C3)C(C4)C5",
      "c1ccc2c(c1)ccc3c2ccc4c3cccc4",
      "c1cc2cccc3ccc4cccc1c4c23",
      "c1ccccc1",
      "C1=CC=C2C(=C1)C=CC3=CC4=CC=CC=C4C=C32",
      "C[C@H]1CC[C@@H](C)CC1.C[C@H]1CC[C@H](C)CC1.C[C@@H]1CC[C@H](C)CC1",
      "CC(=O)[O-].CC(=O)[O-].CC(=O)[O-].[Al+3]",
      "CC[C@H]1C(=O)N(C)[C@@H](CC(C)C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N[C@H](C)C(=O)N[C@@H](C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N[C@@H](C(C)C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N(C)CC(=O)N(C)[C@@H](C(C)C)C(=O)N1",
      "O=C(O)[C@@H]1CCCN1C(=O)[C@@H](Cc2ccccc2)NC(=O)[C@@H](Cc3ccc(O)cc3)NC(=O)[C@@H](CC(C)C)NC(=O)[C@@H](CCC(=O)O)NC(=O)[C@@H](CCCCN)NC(=O)[C@@H](CO)NC(=O)[C@H](C)N",
      d3,
      "C12C3C4C5C1C6C2C7C3C8C4C9C5C6C7C89",
      "C/C=C/C=C\\C/C=C/C=C\\C/C=C/C=C\\C/C=C/C=C\\C",
      "[Na+]",
    };
    uint64_t hExtra = 14695981039346656037ULL;
    lf::chem::Graph empty;
    auto ve = lf::chem::canon::rdkitViewOfGraph(empty);
    mixI(hExtra, lf::chem::canon::rankMolAtoms(ve));
    mixI(hExtra, lf::chem::rdkitBondOrders(empty));
    mixC(hExtra, lf::chem::canon::possibleStereoCentres(empty));
    for (const auto& s : extra) {
      auto g = lf::chem::parseSmiles(s, true);
      auto v = lf::chem::canon::rdkitViewOfGraph(g);
      mixI(hExtra, lf::chem::canon::rankMolAtoms(v));
      mixI(hExtra, lf::chem::canon::assignAtomCIPRanks(v.m));
      mixI(hExtra, lf::chem::rdkitBondOrders(g));
      mixC(hExtra, lf::chem::canon::possibleStereoCentres(g));
      for (const auto& rs : v.m.ringStereo) mixI(hExtra, rs);
    }
    check(hExtra == 0xddb8d20d7ece876cULL, "extended edge-case parity hash mismatch");
  }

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
