// Bit-exact parity, edge-case, and benchmark test for rfd4p/featurise/conditions.h.
#include "conditions.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace rfd4p;

namespace {

uint64_t mix(uint64_t h, uint64_t v) {
  h ^= v;
  return h * 1099511628211ULL;
}

uint64_t mixStr(uint64_t h, const std::string& s) {
  for (unsigned char c : s) h = mix(h, c);
  return mix(h, 0xffu);
}

uint64_t hashDouble(uint64_t h, double d) {
  uint64_t u;
  if (std::isnan(d)) u = 0x7ff8000000000000ULL;
  else std::memcpy(&u, &d, 8);
  return mix(h, u);
}

atoms::AtomArray makeComplex(size_t nRes, int nChains) {
  atoms::AtomArray a;
  const char* resNames[4] = {"ALA", "LEU", "VAL", "GLY"};
  const char* chNames[6] = {"A", "B", "C", "D", "E", "F"};
  int tok = 0;
  for (size_t r = 0; r < nRes; ++r) {
    const int ch = (int)(r % (size_t)nChains);
    const int rid = (int)(r / (size_t)nChains) + 1;
    const int base = (int)a.site.n;
    for (int k = 0; k < 2; ++k) {
      a.site.n++;
      a.site.atomName.push_back(k == 0 ? "N" : "CA");
      a.site.element.push_back(k == 0 ? "N" : "C");
      a.site.atomicNumber.push_back(k == 0 ? 7 : 6);
      a.site.resName.push_back(resNames[r % 4]);
      a.site.chainId.push_back(chNames[ch]);
      a.site.insCode.push_back("");
      a.site.resId.push_back(rid);
      a.site.authSeqId.push_back(rid);
      a.site.charge.push_back(0);
      a.site.isPolymer.push_back(1);
      a.site.isAromatic.push_back(0);
      a.site.chainType.push_back(tables::CT_POLYPEPTIDE_L);
      a.site.x.push_back((double)r * 1.5 + k * 0.5);
      a.site.y.push_back((double)ch * 10.0 + k * 0.3);
      a.site.z.push_back((double)(r % 7) * 0.4);
      a.tokenId.push_back(tok);
    }
    ++tok;
    a.bonds.push_back({base, base + 1, tables::BT_SINGLE});
  }
  a.ids = cif::computeIds(a.site, a.bonds);
  return a;
}

uint64_t hashAtomArray(uint64_t h, const atoms::AtomArray& a) {
  h = mix(h, a.n());
  for (int v : a.site.resId) h = mix(h, (uint64_t)(uint32_t)v);
  for (const auto& [k, vec] : a.ann.ints) {
    h = mixStr(h, k);
    for (int v : vec) h = mix(h, (uint64_t)(uint32_t)v);
  }
  for (const auto& [k, vec] : a.ann.floats) {
    h = mixStr(h, k);
    for (double d : vec) h = hashDouble(h, d);
  }
  for (const auto& [k, vec] : a.ann.strings) {
    h = mixStr(h, k);
    for (const auto& s : vec) h = mixStr(h, s);
  }
  return h;
}

atoms::AtomArray makeGroupedArray(size_t nAtoms, int nGroups, bool sparseIds) {
  atoms::AtomArray a = makeComplex(nAtoms / 2, 4);
  const size_t n = a.n();
  std::vector<double> absCrd(n * 3, NAN), intCrd(n * 3, NAN);
  std::vector<int> grp(n, -1);
  for (size_t i = 0; i < n; ++i) {
    if (i % 10 == 0) {
      absCrd[i * 3] = 1.0; absCrd[i * 3 + 1] = 2.0; absCrd[i * 3 + 2] = 3.0;
      grp[i] = 0;
    } else if (i % 10 != 9) {
      int g = (int)((i % (size_t)nGroups) + 1);
      if (sparseIds && g > nGroups / 2) g = 100000 + g;
      grp[i] = g;
      intCrd[i * 3] = (double)i;
      intCrd[i * 3 + 1] = (double)i * 0.5;
      intCrd[i * 3 + 2] = -1.0;
    }
  }
  a.ann.floats["condition_coordinate_1_atom"] = std::move(absCrd);
  a.ann.floats["condition_InternalCoordinate_1_atom"] = std::move(intCrd);
  a.ann.ints["condition_CoordinateGroup_1_atom"] = std::move(grp);
  return a;
}

conditions::Spec makeApplySpec(int nGroups) {
  conditions::Spec spec;
  // C_CRD true/false overlapping arms
  {
    conditions::Entry eAll{"sel('A') | sel('B')", "", false, 1};
    conditions::Entry eDrop{"sel('A/*/[1-5]/*')", "", false, 1};
    spec.push_back({"C_CRD", {{"true", {eAll}}, {"false", {eDrop}}}});
  }
  // C_CRDGRP positive + null reset
  {
    conditions::Entry e1{"sel('C/*/[1-20]/*')", "", false, 1};
    conditions::Entry e2{"sel('C/*/[5-8]/*')", "", false, 1};
    spec.push_back({"C_CRDGRP", {{"7", {e1}}, {"null", {e2}}}});
  }
  // C_SEQ true/false
  {
    conditions::Entry e1{"sel('A')", "", false, 1};
    conditions::Entry e2{"sel('A/*/[2-4]/*')", "", false, 1};
    spec.push_back({"C_SEQ", {{"true", {e1}}, {"false", {e2}}}});
  }
  // C_RAS enum int + name
  {
    conditions::Entry e1{"sel('B/*/[1-10]/*')", "", false, 1};
    spec.push_back({"C_RAS", {{"1", {e1}}}});
  }
  // C_CENTROID
  {
    conditions::Entry e1{"sel('D/*/[1-10]/*')", "", false, 1};
    spec.push_back({"C_CENTROID", {{"1.25, -2.5, 3.75", {e1}}}});
  }
  // C_IDXGRP
  {
    conditions::Entry e1{"sel('D/*/[1-10]/*')", "", false, 1};
    spec.push_back({"C_IDXGRP", {{"5", {e1}}}});
  }
  // C_IDX with many group labels (triggers pendingIndexGroups + sync_index_groups)
  {
    std::vector<conditions::Entry> entries;
    for (int g = 0; g < nGroups; ++g) {
      const int r = (g % 100) + 1;
      entries.push_back({"sel('A/*/[" + std::to_string(r) + "]/*')", "grp_" + std::to_string(g), true, 2});
    }
    spec.push_back({"C_IDX", {{"false", std::move(entries)}}});
  }
  return spec;
}

uint64_t runParity() {
  uint64_t h = 14695981039346656037ULL;

  // 1. assertCoordinateGroups dense + mixed/split/merge + sparse (>65536)
  for (bool sparse : {false, true}) {
    auto a = makeGroupedArray(240, 24, sparse);
    const auto old = a.ann.ints.at("condition_CoordinateGroup_1_atom");
    auto next = old;
    // Split one group, renumber another identically, clear one to -1
    for (size_t i = 0; i < next.size(); ++i) {
      if (old[i] == 2) next[i] = sparse ? 200002 : 99;
      else if (old[i] == 3) next[i] = (i % 2 == 0) ? 3 : 50;
      else if (old[i] == 4) next[i] = -1;
    }
    conditions::assertCoordinateGroups(a, next, old);
    h = hashAtomArray(h, a);
    for (int v : next) h = mix(h, (uint64_t)(uint32_t)v);
  }

  // 2. separateCoordinateGroups dense + sparse + absent group array
  {
    std::vector<atoms::AtomArray> arrs;
    arrs.push_back(makeGroupedArray(120, 12, false));
    arrs.push_back(makeGroupedArray(120, 12, true));
    auto noGrp = makeComplex(10, 2);
    arrs.push_back(std::move(noGrp));
    conditions::separateCoordinateGroups(arrs);
    for (const auto& a : arrs) h = hashAtomArray(h, a);
  }

  // 3. normalizeCatLabel
  h = mixStr(h, conditions::normalizeCatLabel("x.x.x"));
  h = mixStr(h, conditions::normalizeCatLabel("x.x.x.x"));
  if (!tables::CATH_C.empty()) {
    const std::string c0 = tables::CATH_C.begin()->first;
    h = mixStr(h, conditions::normalizeCatLabel(c0 + ".x.x"));
    h = mixStr(h, conditions::normalizeCatLabel(c0 + ".x.x.x"));
  }
  if (!tables::CATH_A.empty()) {
    const std::string a0 = tables::CATH_A.begin()->first;
    h = mixStr(h, conditions::normalizeCatLabel(a0 + ".x"));
    h = mixStr(h, conditions::normalizeCatLabel(a0 + ".x.x"));
  }
  if (!tables::CATH_T.empty()) {
    const std::string t0 = tables::CATH_T.begin()->first;
    h = mixStr(h, conditions::normalizeCatLabel(t0));
    h = mixStr(h, conditions::normalizeCatLabel(t0 + ".x"));
  }

  // 4. applyConditions (including pre-existing index-group for sync_index_groups + originalResId swap)
  {
    auto a = makeComplex(160, 4);
    std::vector<int> origRes(a.n());
    for (size_t i = 0; i < a.n(); ++i) origRes[i] = a.site.resId[i] + 1000;
    std::vector<int> preIdxGrp(a.n());
    for (size_t i = 0; i < a.n(); ++i) preIdxGrp[i] = (int)(i % 5) - 2;
    a.ann.ints["condition_index-group_1_token"] = preIdxGrp;
    auto spec = makeApplySpec(30);
    // Shift selection range to match origRes (+1000)
    for (auto& [nm, arms] : spec) {
      (void)nm;
      for (auto& [val, ents] : arms) {
        (void)val;
        for (auto& e : ents) {
          if (e.select == "sel('A/*/[1-5]/*')") e.select = "sel('A/*/[1001-1005]/*')";
        }
      }
    }
    conditions::applyConditions(a, spec, origRes);
    h = hashAtomArray(h, a);
    // Verify original resId restored
    assert(a.site.resId[0] == 1);
  }
  return h;
}

void runBench() {
  auto timeMs = [](const char* name, auto&& fn, int warm, int reps) {
    volatile size_t sink = 0;
    for (int i = 0; i < warm; ++i) sink += fn();
    std::vector<double> ts;
    ts.reserve((size_t)reps);
    for (int i = 0; i < reps; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      sink += fn();
      auto t1 = std::chrono::steady_clock::now();
      ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    (void)sink;
    std::printf("%s=%.3f ", name, ts[ts.size() / 2]);
  };

  const auto grpBase = makeGroupedArray(2000, 400, false);
  const auto grpOld = grpBase.ann.ints.at("condition_CoordinateGroup_1_atom");
  auto grpNext = grpOld;
  for (size_t i = 0; i < grpNext.size(); ++i) if (grpOld[i] == 10) grpNext[i] = 500;
  timeMs("assertGrp", [&] {
    auto a = grpBase;
    conditions::assertCoordinateGroups(a, grpNext, grpOld);
    return a.ann.floats.at("condition_InternalCoordinate_1_atom").size();
  }, 1, 7);

  std::vector<atoms::AtomArray> sepBase;
  for (int k = 0; k < 4; ++k) sepBase.push_back(makeGroupedArray(1500, 300, false));
  timeMs("sepGrp", [&] {
    auto arrs = sepBase;
    conditions::separateCoordinateGroups(arrs);
    return arrs.back().ann.ints.at("condition_CoordinateGroup_1_atom").size();
  }, 1, 7);

  const auto appBase = makeComplex(600, 4);
  const auto appSpec = makeApplySpec(80);
  timeMs("apply", [&] {
    auto a = appBase;
    a.ann.ints["condition_index-group_1_token"] = std::vector<int>(a.n(), 1);
    conditions::applyConditions(a, appSpec, {});
    return a.ann.ints.at("condition_index-group_1_token").size();
  }, 1, 5);
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  const uint64_t h = runParity();
  if (argc == 2 && std::strcmp(argv[1], "--hash") == 0) {
    std::printf("hash=%016llx\n", (unsigned long long)h);
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
    runBench();
    return 0;
  }
  std::printf("rfd4p::conditions parity passed | hash=%016llx\n", (unsigned long long)h);
  return 0;
}
