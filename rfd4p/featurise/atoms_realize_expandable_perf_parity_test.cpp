// Regression & warm-ABBA perf-parity test for single-pass realizeExpandableSegments in rfd4p/featurise/atoms.h.
// Compile: g++ -std=c++17 -O3 -Wall -Wextra -Werror -Irfd4p/featurise rfd4p/featurise/atoms_realize_expandable_perf_parity_test.cpp -o atoms_realize_test

#include "atoms.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rfd4p;
using namespace rfd4p::atoms;

namespace {

uint64_t fnvMix(uint64_t h, uint64_t v) {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

uint64_t fnvStr(uint64_t h, const std::string& s) {
  h = fnvMix(h, (uint64_t)s.size());
  for (unsigned char c : s) h = fnvMix(h, (uint64_t)c);
  return h;
}

uint64_t fnvDouble(uint64_t h, double d) {
  if (std::isnan(d)) return fnvMix(h, 0x7ff8000000000000ULL);
  uint64_t u = 0;
  std::memcpy(&u, &d, sizeof(u));
  return fnvMix(h, u);
}

uint64_t hashAtomArray(const AtomArray& a) {
  uint64_t h = 14695981039346656037ULL;
  h = fnvMix(h, (uint64_t)a.n());
  h = fnvMix(h, (uint64_t)a.site.noBFactorColumn);
  for (size_t i = 0; i < a.n(); ++i) {
    h = fnvStr(h, a.site.chainId[i]);
    h = fnvMix(h, (uint64_t)(int64_t)a.site.resId[i]);
    h = fnvMix(h, (uint64_t)(int64_t)a.site.authSeqId[i]);
    h = fnvStr(h, a.site.resName[i]);
    h = fnvStr(h, a.site.atomName[i]);
    h = fnvStr(h, a.site.element[i]);
    h = fnvMix(h, (uint64_t)(int64_t)a.site.atomicNumber[i]);
    h = fnvDouble(h, a.site.x[i]);
    h = fnvDouble(h, a.site.y[i]);
    h = fnvDouble(h, a.site.z[i]);
    h = fnvDouble(h, a.site.occupancy[i]);
    if (a.ids.chainIid.size() == a.n()) h = fnvStr(h, a.ids.chainIid[i]);
    if (a.withinChainSourceResIdx.size() == a.n()) {
      h = fnvMix(h, (uint64_t)(int64_t)a.withinChainSourceResIdx[i]);
    }
    if (a.isProtein.size() == a.n()) h = fnvMix(h, (uint64_t)a.isProtein[i]);
  }
  for (const auto& [k, v] : a.ann.ints) {
    h = fnvStr(h, k);
    h = fnvMix(h, (uint64_t)v.size());
    for (int x : v) h = fnvMix(h, (uint64_t)(int64_t)x);
  }
  for (const auto& [k, v] : a.ann.strings) {
    h = fnvStr(h, k);
    h = fnvMix(h, (uint64_t)v.size());
    for (const auto& s : v) h = fnvStr(h, s);
  }
  for (const auto& [k, v] : a.ann.floats) {
    h = fnvStr(h, k);
    h = fnvMix(h, (uint64_t)v.size());
    for (double d : v) h = fnvDouble(h, d);
  }
  h = fnvMix(h, (uint64_t)a.bonds.size());
  for (const cif::Bond& b : a.bonds) {
    h = fnvMix(h, (uint64_t)(int64_t)b.u);
    h = fnvMix(h, (uint64_t)(int64_t)b.v);
    h = fnvMix(h, (uint64_t)(int64_t)b.type);
  }
  return h;
}

AtomArray makeSyntheticComplex(size_t nAtoms, int nChains, const std::vector<int>& sentPos,
                               bool include3Wide, bool withChainIid) {
  AtomArray a;
  a.site.n = nAtoms;
  a.site.chainId.resize(nAtoms);
  a.site.chainType.assign(nAtoms, 0);
  a.site.resId.resize(nAtoms);
  a.site.authSeqId.resize(nAtoms);
  a.site.insCode.assign(nAtoms, "");
  a.site.resName.assign(nAtoms, "ALA");
  a.site.atomName.assign(nAtoms, "CA");
  a.site.element.assign(nAtoms, "C");
  a.site.atomicNumber.assign(nAtoms, 6);
  a.site.x.resize(nAtoms);
  a.site.y.resize(nAtoms);
  a.site.z.resize(nAtoms);
  a.site.bFactor.assign(nAtoms, 20.0);
  a.site.occupancy.assign(nAtoms, 1.0);
  a.site.hetero.assign(nAtoms, 0);
  a.site.isPolymer.assign(nAtoms, 1);
  a.site.charge.assign(nAtoms, 0);
  a.site.labelEntityId.assign(nAtoms, 1);
  if (withChainIid) a.ids.chainIid.resize(nAtoms);
  a.ids.moleculeIid.assign(nAtoms, 0);

  for (size_t i = 0; i < nAtoms; ++i) {
    const int c = (int)(i * (size_t)nChains / std::max<size_t>(1, nAtoms));
    const std::string cid(1, (char)('A' + (c % 26)));
    a.site.chainId[i] = cid;
    if (withChainIid) a.ids.chainIid[i] = cid + "_" + std::to_string(c);
    a.site.resId[i] = (int)(i % 500) + 1;
    a.site.authSeqId[i] = (int)(i % 500) + 101;
    a.site.x[i] = (double)i * 0.5;
    a.site.y[i] = (double)(i % 17) * 0.25;
    a.site.z[i] = (double)(i % 13) * -0.125;
    a.ids.moleculeIid[i] = c;
  }

  a.ann.ints["annotation_expsegmin_1_residue"].assign(nAtoms, -1);
  a.ann.ints["annotation_expsegmax_1_residue"].assign(nAtoms, -1);
  a.ann.ints["custom_int"].resize(nAtoms);
  a.ann.strings["custom_str"].resize(nAtoms);
  a.ann.floats["custom_f1"].resize(nAtoms);
  if (include3Wide) a.ann.floats["custom_f3"].resize(nAtoms * 3);
  for (size_t i = 0; i < nAtoms; ++i) {
    a.ann.ints["custom_int"][i] = (int)(i * 7 + 3);
    a.ann.strings["custom_str"][i] = "s" + std::to_string(i % 19);
    a.ann.floats["custom_f1"][i] = (double)i * 0.125;
    if (include3Wide) {
      a.ann.floats["custom_f3"][i * 3] = (double)i + 0.1;
      a.ann.floats["custom_f3"][i * 3 + 1] = (double)i + 0.2;
      a.ann.floats["custom_f3"][i * 3 + 2] = (double)i + 0.3;
    }
  }
  for (int p : sentPos) {
    a.ann.ints["annotation_expsegmin_1_residue"][(size_t)p] = 0;
    a.ann.ints["annotation_expsegmax_1_residue"][(size_t)p] = 30;
  }
  // Backbone + ring-closure + non-neighbour bonds onto sentinels.
  for (size_t i = 0; i + 1 < nAtoms; ++i) {
    if (a.site.chainId[i] == a.site.chainId[i + 1]) {
      a.bonds.push_back({(int)i, (int)(i + 1), tables::BT_SINGLE});
    }
  }
  if (nAtoms >= 12) {
    a.bonds.push_back({1, (int)(nAtoms - 2), tables::BT_DOUBLE});  // spanning bond
    if (!sentPos.empty()) {
      const int sp = sentPos[0];
      if (sp >= 3) a.bonds.push_back({sp - 3, sp, tables::BT_DOUBLE});  // non-nearest left bond onto sentinel
      if (sp + 3 < (int)nAtoms) a.bonds.push_back({sp, sp + 3, tables::BT_TRIPLE});  // non-nearest right bond
    }
  }
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  bool benchMode = (argc > 1 && std::string(argv[1]) == "--bench");
  uint64_t totalDigest = 14695981039346656037ULL;

  // Case 1: Mixed segLen (0, 1, 5, 0, 0 adjacent, 3) with multi-chain, 3-wide floats, spanning + non-nearest bonds.
  {
    std::vector<int> sents = {0, 4, 5, 6, 12, 19};
    AtomArray a = makeSyntheticComplex(20, 3, sents, true, true);
    // Add extra spanning bond across adjacent zero-length sentinels 4,5,6 + reverse-ordered bond
    a.bonds.push_back({8, 2, tables::BT_DOUBLE});
    a.bonds.push_back({3, 7, tables::BT_DOUBLE});
    PipelineRng rng(42);
    realizeExpandableSegments(a, rng, {0, 0, 0, 2, 1, 4});
    totalDigest = fnvMix(totalDigest, hashAtomArray(a));
  }

  // Case 2: All atoms are sentinels and all lengths == 0 (totalOut == 0 edge case).
  {
    AtomArray a = makeSyntheticComplex(3, 1, {0, 1, 2}, true, false);
    PipelineRng rng(7);
    realizeExpandableSegments(a, rng, {0, 0, 0});
    if (a.n() != 0 || !a.bonds.empty()) {
      std::fprintf(stderr, "FAIL: expected empty array on all-zero sentinels\n");
      return 1;
    }
    totalDigest = fnvMix(totalDigest, hashAtomArray(a));
  }

  // Case 3: Duplicate bonds colliding with segLen==0 bridge (checks stable_sort tie order).
  {
    AtomArray a = makeSyntheticComplex(6, 1, {2}, false, false);
    a.bonds.push_back({1, 3, tables::BT_DOUBLE});
    a.bonds.push_back({1, 3, tables::BT_TRIPLE});
    PipelineRng rng(11);
    realizeExpandableSegments(a, rng, {0});
    totalDigest = fnvMix(totalDigest, hashAtomArray(a));
  }

  // Case 4: Residue index overflow & suffix residue index overflow exact exception checks.
  {
    AtomArray a = makeSyntheticComplex(5, 1, {2}, false, true);
    a.site.resId[2] = INT32_MAX - 1;
    PipelineRng rng(1);
    bool threw = false;
    try {
      realizeExpandableSegments(a, rng, {5});
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("residue index overflow") != std::string::npos;
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL: expected residue index overflow throw\n");
      return 1;
    }

    AtomArray b = makeSyntheticComplex(5, 1, {1}, false, true);
    b.site.authSeqId[4] = INT32_MAX - 1;
    bool threwSuffix = false;
    try {
      realizeExpandableSegments(b, rng, {4});
    } catch (const std::runtime_error& e) {
      threwSuffix = std::string(e.what()).find("suffix residue index overflow") != std::string::npos;
    }
    if (!threwSuffix) {
      std::fprintf(stderr, "FAIL: expected suffix residue index overflow throw\n");
      return 1;
    }
  }

  // Case 4b: Short optional annotation columns must not create empty keys on nonempty output,
  //          so subsequent concat() with another array carrying those keys succeeds cleanly.
  {
    AtomArray a = makeSyntheticComplex(6, 1, {2}, false, true);
    a.ann.ints["opt_short_i"] = {7};
    a.ann.strings["opt_short_s"] = {"x"};
    a.ann.floats["opt_short_f"] = {1.5};
    PipelineRng rng(13);
    realizeExpandableSegments(a, rng, {3});
    if (a.n() != 8) { std::fprintf(stderr, "FAIL: unexpected expanded size\n"); return 1; }
    if (a.ann.ints.count("opt_short_i") || a.ann.strings.count("opt_short_s") ||
        a.ann.floats.count("opt_short_f")) {
      std::fprintf(stderr, "FAIL: short optional annotation leaked empty key into expanded output\n");
      return 1;
    }
    AtomArray b = makeSyntheticComplex(2, 1, {}, false, true);
    b.ann.ints["opt_short_i"] = {10, 20};
    b.ann.strings["opt_short_s"] = {"p", "q"};
    b.ann.floats["opt_short_f"] = {2.0, 3.0};
    const AtomArray merged = concat({a, b});
    if (merged.n() != 10 || merged.ann.ints.at("opt_short_i").size() != 10 ||
        merged.ann.strings.at("opt_short_s").size() != 10 ||
        merged.ann.floats.at("opt_short_f").size() != 10) {
      std::fprintf(stderr, "FAIL: concat after expand with short optional columns failed\n");
      return 1;
    }
  }

  // Case 5: Large realistic multi-sentinel workload (N=4000 atoms, K=32 sentinels, 4 chains).
  std::vector<int> bigSents;
  std::vector<int> bigLens;
  for (int k = 0; k < 32; ++k) {
    bigSents.push_back(50 + k * 120);
    bigLens.push_back((k % 5 == 0) ? 0 : ((k % 4) * 5 + 3));
  }
  const AtomArray bigBase = makeSyntheticComplex(4000, 4, bigSents, true, true);
  {
    AtomArray a = bigBase;
    PipelineRng rng(99);
    realizeExpandableSegments(a, rng, bigLens);
    totalDigest = fnvMix(totalDigest, hashAtomArray(a));
  }

  std::printf("DIGEST=%016llx\n", (unsigned long long)totalDigest);

  if (benchMode) {
    // Warmup
    for (int w = 0; w < 3; ++w) {
      AtomArray a = bigBase;
      PipelineRng rng(99);
      realizeExpandableSegments(a, rng, bigLens);
      if (a.n() == 0) return 2;
    }
    constexpr int ITERS = 25;
    auto t0 = std::chrono::steady_clock::now();
    size_t sink = 0;
    for (int it = 0; it < ITERS; ++it) {
      AtomArray a = bigBase;
      PipelineRng rng(99);
      realizeExpandableSegments(a, rng, bigLens);
      sink += a.n() + a.bonds.size();
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
    std::printf("BENCH_MS=%.4f sink=%zu\n", ms, sink);
  }
  return 0;
}
