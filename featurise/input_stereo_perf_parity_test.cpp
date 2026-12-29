// Standalone parity, edge-case, and performance regression test for featurise/input_stereo.h
// (flat kidPool_ + inline 3-rule sortedOff cache + stack-disciplined BFS queue_ in CipRanker,
// CSR adjacency + timestamped blossomMark in kekuliseAromatic, and static coord column names
// + unordered_map atom index in validateStereo).
//
// Compile & run:
//   g++ -O3 -std=c++17 -ffp-contract=off -Wall -Wextra -Ifeaturise -I. featurise/input_stereo_perf_parity_test.cpp -o /tmp/t && /tmp/t
//   g++ -O2 -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise -I. featurise/input_stereo_perf_parity_test.cpp -o /tmp/t_asan && /tmp/t_asan
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "folding_input.h"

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

static void mixInt(uint64_t& h, int v) { fnvMix(h, &v, sizeof(v)); }

using Neigh = lf::input::CipRanker::Neighbour;

// Builds a deep near-symmetric chiral carbon with 4 long branches differing only at the far tip
// (Rule 1a heavy element, Rule 1b ring-closure depth, Rule 2 H/D/T isotope) -> exercises deep
// sphere-by-sphere expansion, sortedChildren caching, and repeated BFS queue reuse.
static std::pair<lf::input::CipRanker, std::vector<int>> makeDeepCipCase(int armLen, int variant) {
  std::vector<int> z, mass;
  std::vector<std::vector<Neigh>> bonds;
  auto addAtom = [&](int zi, int mi) {
    const int id = (int)z.size();
    z.push_back(zi);
    mass.push_back(mi);
    bonds.emplace_back();
    return id;
  };
  auto link = [&](int a, int b, int ord) {
    bonds[a].push_back({b, ord});
    bonds[b].push_back({a, ord});
  };
  const int centre = addAtom(6, 0);
  std::vector<int> subs;
  for (int b = 0; b < 4; ++b) {
    int prev = centre;
    for (int step = 0; step < armLen; ++step) {
      const int cur = addAtom(6, 0);
      link(prev, cur, (step % 2 == 1 && b < 2) ? 2 : 1);
      // Add identical side methyl/ring branches to trigger large CIP digraph growth & Rule 1b checks
      if (step < armLen - 1) {
        const int s1 = addAtom(6, 0);
        const int s2 = addAtom(6, 0);
        link(cur, s1, 1);
        link(cur, s2, 1);
        if (step % 2 == 0) link(s1, s2, 1);  // 3-membered ring closure duplicate!
      }
      prev = cur;
    }
    if (variant == 0) {
      const int tips[4] = {9, 8, 7, 1};  // F > O > N > H (Rule 1a)
      const int t = addAtom(tips[b], 0);
      link(prev, t, 1);
    } else if (variant == 1) {
      // Isotopes H/D/T + F (Rule 2 + Rule 1a)
      const int tipZ[4] = {1, 1, 1, 6};
      const int tipM[4] = {1, 2, 3, 0};
      const int t = addAtom(tipZ[b], tipM[b]);
      link(prev, t, 1);
    } else {
      // Identical atoms with different ring-closure distances / branch multiplicity (Rule 1b)
      const int r1 = addAtom(6, 0);
      const int r2 = addAtom(6, 0);
      link(prev, r1, 1);
      link(prev, r2, 1);
      if (b == 0) link(r1, r2, 2);
      else if (b == 1) link(r1, r2, 1);
      else if (b == 2) { const int r3 = addAtom(6, 0); link(r2, r3, 1); }
    }
    subs.push_back(bonds[centre][b].atom);
  }
  return {lf::input::CipRanker(std::move(z), std::move(mass), std::move(bonds)), std::move(subs)};
}

// Builds a large fused aromatic grid (rows x cols hexagons) with odd-ring caps to trigger
// Edmonds' blossom contractions, optional atoms, and P-92.1.4.4 duplicateZ2 averaging.
static void makeFusedAromatic(int nHex, bool addAzulene,
                              std::vector<int>& z, std::vector<int>& charge,
                              std::vector<std::array<int, 3>>& bonds) {
  z.clear();
  charge.clear();
  bonds.clear();
  auto addC = [&](int zi = 6, int ci = 0) {
    const int id = (int)z.size();
    z.push_back(zi);
    charge.push_back(ci);
    return id;
  };
  // Chain of fused 6-membered rings (anthracene/naphthacene/polyacene) + optional 5-7 azulene cap
  int a = addC(), b = addC();
  bonds.push_back({a, b, 0});
  for (int h = 0; h < nHex; ++h) {
    const int c = addC(h % 5 == 2 ? 7 : 6, 0);
    const int d = addC();
    const int e = addC();
    const int f = addC();
    bonds.push_back({b, c, 0});
    bonds.push_back({c, d, 0});
    bonds.push_back({d, e, 0});
    bonds.push_back({e, f, 0});
    bonds.push_back({f, a, 0});
    a = d;
    b = e;
  }
  if (addAzulene) {
    // 5-membered pyrrole-like cap (odd-cycle blossom contraction, valid Kekule matching via optional N!)
    const int p0 = addC(), p1 = addC(7, 0), p2 = addC();
    bonds.push_back({a, p0, 0});
    bonds.push_back({p0, p1, 0});
    bonds.push_back({p1, p2, 0});
    bonds.push_back({p2, b, 0});
    // Cross-linked pentalene/indole-like fused 5-6 system with an odd-cycle blossom
    const int q0 = addC(), q1 = addC(), q2 = addC(), q3 = addC(7, 0), q4 = addC();
    bonds.push_back({q0, q1, 0});
    bonds.push_back({q1, q2, 0});
    bonds.push_back({q2, q3, 0});
    bonds.push_back({q3, q4, 0});
    bonds.push_back({q4, q0, 0});
    const int r0 = addC(), r1 = addC(), r2 = addC(7, 0), r3 = addC(), r4 = addC();
    bonds.push_back({q0, r0, 0});
    bonds.push_back({r0, r1, 0});
    bonds.push_back({r1, r2, 0});
    bonds.push_back({r2, r3, 0});
    bonds.push_back({r3, r4, 0});
    bonds.push_back({r4, q1, 0});
  }
}

// Dendrimer-like near-symmetric tetrahedral centre of depth D with ring closures and double bonds
// differing only at the far leaves -> forces deep CIP digraph growth & repeated sortedChildren/compare calls.
static std::pair<lf::input::CipRanker, std::vector<int>> makeDendrimer(int depth, bool withDouble) {
  std::vector<int> z, mass;
  std::vector<std::vector<Neigh>> bonds;
  auto add = [&](int zi, int mi = 0) {
    const int id = (int)z.size();
    z.push_back(zi);
    mass.push_back(mi);
    bonds.emplace_back();
    return id;
  };
  auto link = [&](int a, int b, int ord = 1) {
    bonds[a].push_back({b, ord});
    bonds[b].push_back({a, ord});
  };
  const int centre = add(6);
  std::vector<int> subs;
  auto build = [&](auto& self, int parent, int d, int tipZ, int tipM) -> int {
    const int cur = add(6);
    link(parent, cur, (withDouble && d == 2) ? 2 : 1);
    if (d == 0) {
      const int t = add(tipZ, tipM);
      link(cur, t, 1);
      return cur;
    }
    const int k1 = self(self, cur, d - 1, tipZ, tipM);
    const int k2 = self(self, cur, d - 1, tipZ, tipM);
    if (d == 1) link(k1, k2, 1);  // ring closure -> Rule 1b!
    return cur;
  };
  const int leafZ[4] = {9, 8, 7, 1};
  const int leafM[4] = {0, 0, 0, 1};
  for (int b = 0; b < 4; ++b) subs.push_back(build(build, centre, depth, leafZ[b], leafM[b]));
  return {lf::input::CipRanker(std::move(z), std::move(mass), std::move(bonds)), std::move(subs)};
}

// High-degree centre (20 distinct substituents -> exercises CipRanker stack->heap spill path!)
static std::pair<lf::input::CipRanker, std::vector<int>> makeHighDegreeCase() {
  std::vector<int> z{6}, mass{0};
  std::vector<std::vector<Neigh>> bonds(1);
  std::vector<int> subs;
  for (int i = 0; i < 20; ++i) {
    const int id = (int)z.size();
    z.push_back(7 + i);
    mass.push_back(0);
    bonds.emplace_back();
    bonds[0].push_back({id, 1});
    bonds[id].push_back({0, 1});
    subs.push_back(id);
  }
  return {lf::input::CipRanker(std::move(z), std::move(mass), std::move(bonds)), std::move(subs)};
}

// Builds a simple aromatic C/N 6-ring with one chiral substituent for duplicateZ2 CIP check.
static void testAromCycleCip(uint64_t& h) {
  std::vector<int> z{6, 6, 7, 6, 6, 6, 6, 1, 9, 8};
  std::vector<int> charge(10, 0);
  std::vector<std::array<int, 3>> bonds = {
      {0, 1, 0}, {1, 2, 0}, {2, 3, 0}, {3, 4, 0}, {4, 5, 0}, {5, 0, 0},
      {0, 6, 1}, {6, 7, 1}, {6, 8, 1}, {6, 9, 1}};
  std::vector<int> dupZ2;
  lf::input::kekuliseAromatic(z, charge, bonds, &dupZ2);
  for (int x : dupZ2) mixInt(h, x);
  std::vector<std::vector<Neigh>> adj(10);
  for (const auto& b : bonds) {
    adj[b[0]].push_back({b[1], b[2]});
    adj[b[1]].push_back({b[0], b[2]});
  }
  lf::input::CipRanker ranker(z, std::vector<int>(10, 0), adj, dupZ2);
  const auto ord = ranker.order(6, {0, 7, 8, 9});
  for (int x : ord) mixInt(h, x);
}

static uint64_t runParity() {
  uint64_t h = 14695981039346656037ULL;
  for (int armLen : {3, 5, 7}) {
    for (int var : {0, 1, 2}) {
      auto [ranker, subs] = makeDeepCipCase(armLen, var);
      const auto ord = ranker.order(0, subs);
      for (int x : ord) mixInt(h, x);
    }
  }
  {
    auto [ranker, subs] = makeHighDegreeCase();
    const auto ord = ranker.order(0, subs);
    for (int x : ord) mixInt(h, x);
  }
  testAromCycleCip(h);
  for (int d : {4, 5, 6}) {
    auto dend = makeDendrimer(d, d == 5);
    const auto ord = dend.first.order(0, dend.second);
    for (int x : ord) mixInt(h, x);
  }
  for (int nHex : {2, 6, 12, 24}) {
    for (bool az : {false, true}) {
      std::vector<int> z, charge, dupZ2;
      std::vector<std::array<int, 3>> bonds;
      makeFusedAromatic(nHex, az, z, charge, bonds);
      lf::input::kekuliseAromatic(z, charge, bonds, &dupZ2);
      for (const auto& b : bonds) mixInt(h, b[2]);
      for (int d : dupZ2) mixInt(h, d);
    }
  }
  return h;
}

template <class Fn>
static double medianMs(int warmups, int reps, Fn&& fn) {
  for (int i = 0; i < warmups; ++i) fn();
  std::vector<double> ts;
  ts.reserve((size_t)reps);
  for (int i = 0; i < reps; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

static void runBench() {
  volatile uint64_t sink = 0;
  auto dend5 = makeDendrimer(5, true);
  auto dend6 = makeDendrimer(6, false);

  std::printf("%-30s %8.3f ms\n", "cip_dendrimer5_100x", medianMs(2, 7, [&] {
    for (int i = 0; i < 100; ++i) sink += dend5.first.order(0, dend5.second)[0];
  }));
  std::printf("%-30s %8.3f ms\n", "cip_dendrimer6_50x", medianMs(2, 7, [&] {
    for (int i = 0; i < 50; ++i) sink += dend6.first.order(0, dend6.second)[0];
  }));

  auto deep5 = makeDeepCipCase(5, 0);
  auto deep7Iso = makeDeepCipCase(7, 1);
  auto deep7Ring = makeDeepCipCase(7, 2);
  auto hiDeg = makeHighDegreeCase();

  std::printf("%-30s %8.3f ms\n", "cip_deep5_rule1a_400x", medianMs(2, 7, [&] {
    for (int i = 0; i < 400; ++i) sink += deep5.first.order(0, deep5.second)[0];
  }));
  std::printf("%-30s %8.3f ms\n", "cip_deep7_isotope_200x", medianMs(2, 7, [&] {
    for (int i = 0; i < 200; ++i) sink += deep7Iso.first.order(0, deep7Iso.second)[0];
  }));
  std::printf("%-30s %8.3f ms\n", "cip_deep7_ring_1b_200x", medianMs(2, 7, [&] {
    for (int i = 0; i < 200; ++i) sink += deep7Ring.first.order(0, deep7Ring.second)[0];
  }));
  std::printf("%-30s %8.3f ms\n", "cip_highdeg20_1000x", medianMs(2, 7, [&] {
    for (int i = 0; i < 1000; ++i) sink += hiDeg.first.order(0, hiDeg.second)[0];
  }));

  std::vector<int> z24, ch24, dup24;
  std::vector<std::array<int, 3>> b24, b24Work;
  makeFusedAromatic(24, true, z24, ch24, b24);
  std::printf("%-30s %8.3f ms\n", "kekule_arom24_blossom_200x", medianMs(2, 7, [&] {
    for (int i = 0; i < 200; ++i) {
      b24Work = b24;
      lf::input::kekuliseAromatic(z24, ch24, b24Work, &dup24);
      sink += (uint64_t)b24Work[0][2];
    }
  }));
  (void)sink;
}

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) {
    runBench();
    return 0;
  }
  const uint64_t h = runParity();
  if (std::getenv("PRINT_DIGEST")) {
    std::printf("digest=0x%016llxULL\n", (unsigned long long)h);
    return 0;
  }
  // Golden FNV-1a digest verified identically against unmodified origin/faster@4014fd1
  check(h == 0x8b9a28e5b5788cccULL, "input_stereo_perf_parity_test digest mismatch");
  std::printf("input_stereo_perf_parity_test: OK h=%016llx\n", (unsigned long long)h);
  return 0;
}
