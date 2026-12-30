// Standalone parity + benchmark suite for rfd4p::contig (W95).
// Verifies byte-exact parity across parseContig, parseContigInt, parseToken,
// flankingBondAtoms, installSentinelBonds, insertExpandableSegment (hole-fit,
// shift, newChain, multi-col annotations, condition_index-group_1_token, bonds),
// and applyContig (multi-chain, leading all-expandable reorder, negative resIds,
// de-novo chain id generation).
#include "contig.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ct = rfd4p::contig;
namespace at = rfd4p::atoms;
namespace cf = rfd4p::cif;
namespace tb = rfd4p::tables;

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

void fnvByte(uint64_t& h, uint8_t b) { h ^= b; h *= kFnvPrime; }
void fnvInt(uint64_t& h, int64_t v) {
  const uint64_t u = static_cast<uint64_t>(v);
  for (int i = 0; i < 8; ++i) fnvByte(h, static_cast<uint8_t>((u >> (i * 8)) & 0xff));
}
void fnvDouble(uint64_t& h, double d) {
  if (std::isnan(d)) { fnvInt(h, 0x7ff8000000000000ULL); return; }
  uint64_t u = 0;
  std::memcpy(&u, &d, 8);
  fnvInt(h, static_cast<int64_t>(u));
}
void fnvStr(uint64_t& h, const std::string& s) {
  for (unsigned char ch : s) fnvByte(h, ch);
  fnvByte(h, 0xff);
}

void hashAtomArray(uint64_t& h, const at::AtomArray& a) {
  fnvInt(h, static_cast<int64_t>(a.n()));
  for (size_t i = 0; i < a.n(); ++i) {
    fnvStr(h, a.site.chainId[i]);
    fnvStr(h, a.site.resName[i]);
    fnvStr(h, a.site.atomName[i]);
    fnvStr(h, a.site.element[i]);
    fnvStr(h, a.site.insCode[i]);
    fnvStr(h, a.site.chemCompType[i]);
    fnvInt(h, a.site.resId[i]);
    fnvInt(h, a.site.authSeqId[i]);
    fnvInt(h, a.site.labelEntityId[i]);
    fnvInt(h, a.site.chainType[i]);
    fnvInt(h, a.site.hetero[i]);
    fnvInt(h, a.site.isPolymer[i]);
    fnvDouble(h, a.site.x[i]);
    fnvDouble(h, a.site.y[i]);
    fnvDouble(h, a.site.z[i]);
    fnvDouble(h, a.site.occupancy[i]);
    fnvDouble(h, a.site.bFactor[i]);
  }
  if (!a.ids.chainIid.empty()) {
    fnvInt(h, static_cast<int64_t>(a.ids.chainIid.size()));
    for (const auto& s : a.ids.chainIid) fnvStr(h, s);
  }
  fnvInt(h, static_cast<int64_t>(a.bonds.size()));
  for (const auto& b : a.bonds) {
    fnvInt(h, b.u);
    fnvInt(h, b.v);
    fnvInt(h, b.type);
  }
  fnvInt(h, static_cast<int64_t>(a.ann.ints.size()));
  for (const auto& kv : a.ann.ints) {
    fnvStr(h, kv.first);
    fnvInt(h, static_cast<int64_t>(kv.second.size()));
    for (int v : kv.second) fnvInt(h, v);
  }
  fnvInt(h, static_cast<int64_t>(a.ann.floats.size()));
  for (const auto& kv : a.ann.floats) {
    fnvStr(h, kv.first);
    fnvInt(h, static_cast<int64_t>(kv.second.size()));
    for (double v : kv.second) fnvDouble(h, v);
  }
  fnvInt(h, static_cast<int64_t>(a.ann.strings.size()));
  for (const auto& kv : a.ann.strings) {
    fnvStr(h, kv.first);
    fnvInt(h, static_cast<int64_t>(kv.second.size()));
    for (const auto& s : kv.second) fnvStr(h, s);
  }
}

at::AtomArray makeProtein(const std::vector<std::string>& chainIds, int resPerChain,
                          int startResId, int step, bool addAnns) {
  static constexpr const char* kAtoms[5] = {"N", "CA", "C", "O", "CB"};
  static constexpr const char* kElems[5] = {"N", "C", "C", "O", "C"};
  const size_t total = chainIds.size() * static_cast<size_t>(resPerChain) * 5;
  at::AtomArray a;
  a.site.n = total;
  at::forEachColumn(a, [total](auto& col) {
    using V = std::decay_t<decltype(col)>;
    if constexpr (std::is_same_v<V, std::vector<std::string>>) col.assign(total, std::string());
    else if constexpr (std::is_same_v<V, std::vector<double>>) col.assign(total, 0.0);
    else col.assign(total, 0);
  });
  size_t idx = 0;
  for (size_t ci = 0; ci < chainIds.size(); ++ci) {
    int prevC = -1;
    for (int r = 0; r < resPerChain; ++r) {
      const int rid = startResId + r * step;
      const int base = static_cast<int>(idx);
      for (int k = 0; k < 5; ++k) {
        a.site.chainId[idx] = chainIds[ci];
        a.site.resName[idx] = (r % 2 == 0) ? "ALA" : "VAL";
        a.site.atomName[idx] = kAtoms[k];
        a.site.element[idx] = kElems[k];
        a.site.resId[idx] = rid;
        a.site.authSeqId[idx] = rid;
        a.site.atomId[idx] = static_cast<int>(idx + 1);
        a.site.labelEntityId[idx] = static_cast<int>(ci + 1);
        a.site.chainType[idx] = tb::CT_POLYPEPTIDE_L;
        a.site.isPolymer[idx] = 1;
        a.site.occupancy[idx] = 1.0;
        a.site.bFactor[idx] = 20.0 + static_cast<double>(r % 15);
        a.site.labelAltId[idx] = ".";
        a.site.chemCompType[idx] = "L-PEPTIDE LINKING";
        a.site.x[idx] = static_cast<double>(r) * 3.8 + k * 0.6;
        a.site.y[idx] = static_cast<double>(ci) * 10.0 + (k % 2);
        a.site.z[idx] = static_cast<double>(k) * 0.3;
        ++idx;
      }
      a.bonds.push_back(cf::Bond{base + 0, base + 1, tb::BT_SINGLE});
      a.bonds.push_back(cf::Bond{base + 1, base + 2, tb::BT_SINGLE});
      a.bonds.push_back(cf::Bond{base + 2, base + 3, tb::BT_DOUBLE});
      a.bonds.push_back(cf::Bond{base + 1, base + 4, tb::BT_SINGLE});
      if (prevC >= 0) a.bonds.push_back(cf::Bond{prevC, base + 0, tb::BT_SINGLE});
      prevC = base + 2;
    }
  }
  if (addAnns) {
    a.ann.ints["condition_index_1_residue"].assign(total, 0);
    a.ann.ints["condition_index-group_1_token"].assign(total, 2);
    a.ann.ints["custom_int"].assign(total, 7);
    a.ann.floats["custom_float"].assign(total, 1.5);
    a.ann.strings["condition_cath-label_1_residue"].assign(total, "1.2.3.4");
    a.ann.strings["custom_str"].assign(total, "abc");
  }
  a.ids = cf::computeIds(a.site, a.bonds);
  return a;
}

std::string makeLongContig() {
  std::string s;
  for (int i = 0; i < 25; ++i) {
    if (!s.empty()) s += ", ";
    s += "seg" + std::to_string(i) + ":" + std::to_string(1 + i % 7) + "-" + std::to_string(8 + i % 9) + "P";
    s += ", A" + std::to_string(i * 4 + 1) + "-" + std::to_string(i * 4 + 3);
    if (i % 5 == 4) s += ", /0";
  }
  return s;
}

template <class Fn>
double timeMs(Fn&& fn, int iters) {
  fn();  // warmup
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t sink = 0;
  for (int i = 0; i < iters; ++i) sink += fn();
  const auto t1 = std::chrono::steady_clock::now();
  if (sink == 0xdeadbeefULL) std::cerr << sink;
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
  const bool checkVec3 = argc > 1 && std::strcmp(argv[1], "--check-vec3") == 0;
  if (checkVec3) {
    // Regression check for 3-column custom float annotations (triggers OOB read in 4014fd1).
    at::AtomArray p = makeProtein({"A"}, 4, 1, 1, true);
    p.ann.floats["custom_vec3"].assign(p.n() * 3, 2.25);
    const auto out = ct::insertExpandableSegment(&p, 2, 5, ct::InsertWhere{5, true, false, "", -1});
    const auto& v = out.ann.floats.at("custom_vec3");
    if (v.size() != out.n() * 3) return 1;
    if (!std::isnan(v[5 * 3]) || !std::isnan(v[5 * 3 + 1]) || !std::isnan(v[5 * 3 + 2])) return 2;
    if (v[0] != 2.25 || v[6 * 3] != 2.25) return 3;
    std::printf("contig_perf_parity_test --check-vec3: OK\n");
    return 0;
  }
  uint64_t h = kFnvOffset;

  // 1. parseContigInt edge cases.
  {
    int v = 0;
    const std::vector<std::tuple<std::string, int, int>> cases = {
        {"0", 0, 100}, {"42", 0, 100}, {"-5", -10, 10}, {"-5", 0, 10},
        {"101", 0, 100}, {"", -10, 10}, {"-", -10, 10}, {"12a", 0, 100},
        {"99999999999999999999999999", 0, 1000}, {"2147483647", INT32_MIN + 1, INT32_MAX},
        {"-2147483647", INT32_MIN + 1, INT32_MAX}, {"-2147483648", INT32_MIN + 1, INT32_MAX}};
    for (const auto& tc : cases) {
      v = -999;
      const bool ok = ct::parseContigInt(std::get<0>(tc), std::get<1>(tc), std::get<2>(tc), v);
      fnvByte(h, ok ? 1 : 0);
      fnvInt(h, v);
    }
  }

  // 2. parseContig parity.
  const std::string longContig = makeLongContig();
  for (const std::string& cs : {
           std::string("A16-35, 5-10P, /0, B-5--1, B1-10, seg:0-100R, 3D"),
           std::string("  10-20P , /0 , C100 ,  linker:2-2  "),
           longContig}) {
    const auto toks = ct::parseContig(cs);
    fnvInt(h, static_cast<int64_t>(toks.size()));
    for (const auto& t : toks) {
      fnvInt(h, static_cast<int>(t.kind));
      fnvStr(h, t.name);
      fnvInt(h, t.segMin);
      fnvInt(h, t.segMax);
      fnvInt(h, t.chainType);
      fnvStr(h, t.chainId);
      fnvInt(h, t.start);
      fnvInt(h, t.end);
    }
  }

  // 3. insertExpandableSegment edge cases (hole-fit, shift, newChain, empty, annotations).
  {
    const at::AtomArray empty;
    const auto denovo = ct::insertExpandableSegment(&empty, 3, 7, ct::InsertWhere{-1, true, true, "Z", tb::CT_RNA});
    hashAtomArray(h, denovo);

    const at::AtomArray holey = makeProtein({"A", "B"}, 4, 10, 5, true);
    const auto holeFit = ct::insertExpandableSegment(&holey, 1, 4, ct::InsertWhere{5, true, false, "", -1});
    hashAtomArray(h, holeFit);
    const auto headFit = ct::insertExpandableSegment(&holey, 2, 2, ct::InsertWhere{0, true, false, "", -1});
    hashAtomArray(h, headFit);

    const at::AtomArray tight = makeProtein({"A", "B"}, 6, -2, 1, true);
    const auto shifted = ct::insertExpandableSegment(&tight, 4, 8, ct::InsertWhere{10, true, false, "", -1});
    hashAtomArray(h, shifted);
    const auto tail = ct::insertExpandableSegment(&tight, 5, 5, ct::InsertWhere{29, false, false, "", -1});
    hashAtomArray(h, tail);
    const auto nc = ct::insertExpandableSegment(&tight, 2, 9, ct::InsertWhere{-1, true, true, "X", tb::CT_DNA});
    hashAtomArray(h, nc);
  }

  // 4. applyContig end-to-end cases.
  const at::AtomArray prot4 = makeProtein({"A", "B", "C", "D"}, 120, 1, 1, true);
  {
    // Leading all-expandable run (forces pending + reorder) + mid/tail expandable + preserved.
    const auto r1 = ct::applyContig(prot4, "lead:5-12P, /0, 3-6P, A5-30, mid:2-8P, A40-80, tail:4-9P, /0, B10-60, /0, C1-50");
    hashAtomArray(h, r1.atomArray);
    for (int v : r1.originalResId) fnvInt(h, v);

    // Negative residue numbers + shift to 1.
    const at::AtomArray negProt = makeProtein({"A"}, 20, -10, 1, true);
    const auto r2 = ct::applyContig(negProt, "A-10--5, 2-4P, A-2-5");
    hashAtomArray(h, r2.atomArray);
    for (int v : r2.originalResId) fnvInt(h, v);

    // Pure de-novo (20 all-expandable runs on empty input).
    std::string dn;
    for (int i = 0; i < 20; ++i) {
      if (i) dn += ", /0, ";
      dn += "d" + std::to_string(i) + ":" + std::to_string(3 + i % 5) + "-" + std::to_string(10 + i % 5) + "P";
    }
    const at::AtomArray empty;
    const auto r3 = ct::applyContig(empty, dn);
    hashAtomArray(h, r3.atomArray);
    for (int v : r3.originalResId) fnvInt(h, v);
  }

  if (!bench) {
    std::printf("contig_perf_parity_test: OK h=%016llx\n",
                static_cast<unsigned long long>(h));
    return 0;
  }

  const at::AtomArray prot200 = makeProtein({"A", "B"}, 100, 1, 1, true);  // 1000 atoms
  const std::string cMultiExp =
      "A1-10, s1:2-5P, A15-25, s2:2-5P, A30-40, s3:2-5P, A45-55, s4:2-5P, A60-70, s5:2-5P, "
      "A75-85, s6:2-5P, A90-100, /0, B1-20, s7:3-6P, B25-50, s8:3-6P, B55-80, s9:3-6P, B85-100";
  const std::string c4ch = "lead:4-8P, /0, A1-100, 2-5P, /0, B1-100, 2-5P, /0, C1-100, /0, D1-100";
  std::string cDenovo;
  for (int i = 0; i < 20; ++i) {
    if (i) cDenovo += ", /0, ";
    cDenovo += "n" + std::to_string(i) + ":5-12P";
  }
  const at::AtomArray empty;

  auto run = [](const char* label, double ms) { std::printf("%-30s %8.3f ms\n", label, ms); };
  run("parseContig_60tok_5000x", timeMs([&]() -> uint64_t {
        return ct::parseContig(longContig).size();
      }, 5000));
  run("insertExpandable_1000at_120x", timeMs([&]() -> uint64_t {
        return ct::insertExpandableSegment(&prot200, 3, 7, ct::InsertWhere{400, true, false, "", -1}).n();
      }, 120));
  run("applyContig_multiExp_40x", timeMs([&]() -> uint64_t {
        return ct::applyContig(prot200, cMultiExp).atomArray.n();
      }, 40));
  run("applyContig_4ch_480res_20x", timeMs([&]() -> uint64_t {
        return ct::applyContig(prot4, c4ch).atomArray.n();
      }, 20));
  run("applyContig_denovo_20run_150x", timeMs([&]() -> uint64_t {
        return ct::applyContig(empty, cDenovo).atomArray.n();
      }, 150));
  return 0;
}
