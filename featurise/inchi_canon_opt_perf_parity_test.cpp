// Standalone parity, edge-case, and performance regression test for
// featurise/inchi_canon.h (deque RankStack/NodeSets, inline Partition arrays,
// reused NonStereoWork with lazy ring neighbor lists, packed degree<=4 uint64
// neighbor keys with WL frontier fast-partition, raw-pointer sorting helpers,
// and uint16_t BFS level stack in isBondInNmaxMembRing).
//
// Compile & run:
//   g++ -O3 -std=c++17 -ffp-contract=off -Wall -Wextra -I. featurise/inchi_canon_opt_perf_parity_test.cpp -o /tmp/t && /tmp/t
//   g++ -O2 -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -I. featurise/inchi_canon_opt_perf_parity_test.cpp -o /tmp/t_asan && /tmp/t_asan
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

static void mixInt(uint64_t& h, int v) { fnvMix(h, &v, sizeof(v)); }

static void mixNumbering(uint64_t& h, const lf::chem::inchi::Numbering& num) {
  mixInt(h, (int)num.rank.size());
  for (int x : num.rank) mixInt(h, x);
  for (int x : num.symmRank) mixInt(h, x);
  for (int x : num.tgroupRank) mixInt(h, x);
  mixInt(h, num.hasStereo ? 1 : 0);
  mixInt(h, (int)num.stereoCentres.size());
  for (const auto& s : num.stereoCentres) { mixInt(h, s.atom); mixInt(h, s.rank); mixStr(h, s.parity); }
  mixInt(h, (int)num.stereoBonds.size());
  for (const auto& s : num.stereoBonds) {
    mixInt(h, s.a); mixInt(h, s.b); mixInt(h, s.rankA); mixInt(h, s.rankB); mixStr(h, s.parity);
  }
  mixInt(h, num.inverted ? 1 : 0);
  mixInt(h, num.absolute ? 1 : 0);
  mixInt(h, num.compInv2Abs ? (*num.compInv2Abs + 100) : 0);
}

static lf::chem::inchi::Comp makeHyperRing(int n) {
  lf::chem::inchi::Comp comp;
  comp.atoms.resize(n);
  for (int i = 0; i < n; ++i) {
    const int prev = (i + n - 1) % n;
    const int next = (i + 1) % n;
    const int opp = (i + n / 2) % n;
    comp.atoms[i].z = 6;
    comp.atoms[i].neighbors = {prev, next, opp};
    comp.atoms[i].bondTypes = std::vector<int>{1, 1, 1};
    comp.atoms[i].numH = 1;
    comp.atoms[i].chemBondsValence = 3;
    comp.atoms[i].hTotal = 1;
    comp.atoms[i].origIndex = i;
  }
  return comp;
}

static lf::chem::inchi::Comp makeChiralRing(int k) {
  lf::chem::inchi::Comp comp;
  const int n = 2 * k;
  comp.atoms.resize(n);
  std::vector<lf::chem::inchi::Stereo0D> st;
  for (int i = 0; i < k; ++i) {
    const int prev = (i + k - 1) % k;
    const int next = (i + 1) % k;
    const int sub = k + i;
    comp.atoms[i].z = 6;
    comp.atoms[i].neighbors = {prev, next, sub};
    comp.atoms[i].bondTypes = std::vector<int>{1, 1, 1};
    comp.atoms[i].numH = 1;
    comp.atoms[i].chemBondsValence = 3;
    comp.atoms[i].hTotal = 1;
    comp.atoms[i].origIndex = i;
    comp.atoms[sub].z = 8;
    comp.atoms[sub].neighbors = {i};
    comp.atoms[sub].bondTypes = std::vector<int>{1};
    comp.atoms[sub].numH = 1;
    comp.atoms[sub].chemBondsValence = 1;
    comp.atoms[sub].hTotal = 1;
    comp.atoms[sub].origIndex = sub;
    lf::chem::inchi::Stereo0D s;
    s.type = 't'; s.central = i;
    s.neighbor = {prev, next, sub, i};
    s.parity = (i % 2 == 0) ? "odd" : "even";
    st.push_back(s);
  }
  comp.stereo0D = st;
  return comp;
}

static lf::chem::inchi::Comp makeCycleComp(int n) {
  lf::chem::inchi::Comp comp;
  comp.atoms.resize(n);
  for (int i = 0; i < n; ++i) {
    comp.atoms[i].z = 6;
    comp.atoms[i].neighbors = {(i + n - 1) % n, (i + 1) % n};
    comp.atoms[i].numH = 2;
    comp.atoms[i].origIndex = i;
  }
  comp.atoms[0].z = 7;  // break full cyclic symmetry once to drive O(n) WL frontier steps
  comp.atoms[0].numH = 1;
  return comp;
}

int main() {
  using Clock = std::chrono::steady_clock;
  using namespace lf::chem::inchi;

  const std::vector<std::string> corpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
    "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O",
    "c1cc(Br)c(Cl)c(F)c1[Si](C)(C)P(=O)(O)O",
    "FS(F)(F)(F)(F)F",  // deg > 4 fallback in tryPackNeighKey4
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
    "C12C3C4C1C5C2C3C45",
    "C1C2CC3CC1CC(C2)C3",
    "C1C2CC3CC1CC(C2)(C3)C45CC6CC(C4)CC(C6)C5",
    "C1CCC2(CC1)CCCCC2",
    "c1ccc2c(c1)ccc1ccccc12",
    "c1ccc2c3c(ccc2c1)ccc1ccccc13",
    "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67",
    "C1=CC=C2C(=C1)C=CC3=CC4=CC=CC=C4C=C32",
    "C/C=C/C=C\\C",
    "C/C=C/C=C\\C=C/C",
    "CC=C=CC",
    "C1=CCCCCC1",
    "C1/C=C\\CCCCC1",
    "C1/C=C/CCCCCCC1",
    "C1/C=C/C=C\\C=C/C=C\\C=C/C=C\\1",
    "O=C(O)[C@H](O)[C@@H](O)C(=O)O",
    "O=C(O)[C@H](O)[C@H](O)C(=O)O",
    "C[C@@H]1O[C@H](O[C@@H]2[C@@H](O)[C@H](O)[C@@H](CO)O[C@H]2O)[C@H](O)[C@@H](O)[C@H]1O",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "CC(C)C[C@H](NC(=O)[C@@H](CC1=CC=CC=C1)NC(=O)[C@H](C)N)C(=O)N[C@@H](CC(=O)O)C(=O)N[C@@H](CO)C(=O)O",
    "CC[C@H](C)[C@H]1NC(=O)[C@H](CC(C)C)NC(=O)[C@@H](C)NC(=O)[C@H](CC2=CC=CC=C2)NC(=O)[C@H](C(C)C)NC(=O)[C@H](CCC(=O)O)NC(=O)[C@H](CC(C)O)NC1=O",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
    "C1=CC2=CC3=CC=C(N3)C=C4C=CC(=N4)C=C5C=CC(=CC1=N2)N5",
    "C[N+](=O)[O-]",
    "CN=[N+]=[N-]",
    "CC(=O)O.CCO.O",
    "c1ccccc1.CC(=O)[O-].[Na+]",
    "C[C@H](N)C(=O)O.C[C@@H](N)C(=O)O",
    "C[C@H]1[C@@H](C)[C@@H]2[C@H](C)[C@@H](C)[C@H]1[C@@H]2C",
    "O[C@H]1[C@@H](O)[C@H](O)[C@@H](O)[C@H](O)[C@@H]1O",
    "O[C@H]1[C@H](O)[C@H](O)[C@H](O)[C@H](O)[C@H]1O",
    "C[C@H]1CC[C@H](C)[C@@H](C)C1",
    "C1[C@H](O)[C@@H](O)[C@H](O)[C@@H](O)[C@H](O)[C@@H](O)C1",
    "C1=CC(=O)C(O)=CC1=O",
    "O=C1[C@H](O)[C@@H](O)[C@H](O)[C@@H](O)C1=O",
    "C[C@H]1C[C@H]2C[C@H](C1)C[C@H](C)C2",
    "O[C@H]1C[C@H](O)C2(C1)C[C@H](O)C[C@H](O)C2",
    "C[C@H](O)[C@@H](O)[C@H](C)[C@@H](O)[C@H](O)[C@@H](C)[C@H](O)[C@@H](O)[C@H](C)[C@@H](O)C(=O)O",
    "C1/C=C/" + std::string(260, 'C') + "1",
  };

  uint64_t h = 14695981039346656037ULL;
  for (const auto& smi : corpus) {
    try {
      auto rt = inchiRoundTrip(smi);
      mixStr(h, roundTripSummaryJson(rt));
      auto L = inchiLayers(smi);
      mixInt(h, (int)L.order.size());
      for (int x : L.order) mixInt(h, x);
      for (const auto& oc : L.components) {
        mixInt(h, (int)oc.atoms.size());
        for (const auto& a : oc.atoms) mixStr(h, a);
        for (const auto& b : oc.bonds) { mixInt(h, b.first); mixInt(h, b.second); }
        for (int x : oc.fixedH) mixInt(h, x);
        mixInt(h, oc.charge);
        for (const auto& s : oc.stereoCentres) { mixInt(h, s.atom); mixStr(h, s.parity); }
        for (const auto& s : oc.stereoBonds) { mixInt(h, s.a); mixInt(h, s.b); mixStr(h, s.parity); }
        mixInt(h, oc.compInv2Abs ? (*oc.compInv2Abs + 100) : 0);
        mixInt(h, oc.inverted ? 1 : 0);
      }
    } catch (const std::exception& e) {
      mixStr(h, std::string("ERR:") + e.what());
    }
  }

  // Direct canonicalNumbering stress: symmetric cages, chiral rings, >512-atom cycle (heap fallback), 1-atom
  Comp oneAtom;
  oneAtom.atoms.resize(1);
  oneAtom.atoms[0].z = 6;
  oneAtom.atoms[0].numH = 4;
  mixNumbering(h, canonicalNumbering(oneAtom));
  mixNumbering(h, canonicalNumbering(makeHyperRing(16)));
  mixNumbering(h, canonicalNumbering(makeChiralRing(10)));
  mixNumbering(h, canonicalNumbering(makeChiralRing(12)));
  mixNumbering(h, canonicalNumbering(makeCycleComp(520)));

  if (std::getenv("PRINT_DIGEST")) {
    std::printf("digest=0x%016llxULL\n", (unsigned long long)h);
    return 0;
  }
  // Golden FNV-1a digest verified byte-exact against unmodified origin/faster@4014fd1
  check(h == 0x2cb8f7d14f914b3bULL, "inchi_canon_opt_perf_parity_test digest mismatch");

  // Performance smoke check
  auto t0 = Clock::now();
  volatile size_t sink = 0;
  const Comp cyc260 = makeCycleComp(260);
  const Comp cr10 = makeChiralRing(10);
  for (int it = 0; it < 5; ++it) {
    sink += canonicalNumbering(cyc260).rank.size();
    sink += canonicalNumbering(cr10).stereoCentres.size();
  }
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  std::printf("inchi_canon_opt_perf_parity_test: OK h=%016llx ms=%.2f\n",
              (unsigned long long)h, ms);
  return 0;
}
