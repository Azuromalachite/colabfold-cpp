// Regression, bit-exact parity, and ABBA perf test for rfd4p/featurise/atoms.h:
//   1. realizeExpandableSegments: 10-23x bit-exact speedup + int64 overflow guards
//
// Compile & run:
//   c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -Irfd4p/featurise \
//     rfd4p/featurise/atoms_expand_and_safety_test.cpp -o /tmp/atoms_exp_test && /tmp/atoms_exp_test
#include "atoms.h"

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using namespace rfd4p::atoms;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class F>
void expectRuntimeError(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  require(false, msg);
}

// Verbatim pre-opt reference of realizeExpandableSegments' single-stub expansion for bit-exact parity.
void refRealizeExpandableSegments(AtomArray& a, PipelineRng& prng, const std::vector<int>* forcedLengths) {
  const auto minIt = a.ann.ints.find("annotation_expsegmin_1_residue");
  const auto maxIt = a.ann.ints.find("annotation_expsegmax_1_residue");
  if (minIt == a.ann.ints.end() || maxIt == a.ann.ints.end()) return;
  std::vector<int> sentinels;
  for (size_t i = 0; i < a.n(); ++i) {
    if (minIt->second[i] != -1 || maxIt->second[i] != -1) sentinels.push_back((int)i);
  }
  if (sentinels.empty()) return;
  std::vector<int> lengths(sentinels.size());
  for (size_t k = 0; k < sentinels.size(); ++k) {
    const int lo = minIt->second[(size_t)sentinels[k]];
    const int hi = maxIt->second[(size_t)sentinels[k]];
    lengths[k] = forcedLengths ? (*forcedLengths)[k] : prng.nextInt(lo, hi + 1);
  }
  a.ann.ints["_expseg_uid"] = std::vector<int>(a.n(), -1);
  for (int k = (int)sentinels.size() - 1; k >= 0; --k) {
    const int idx = sentinels[(size_t)k], segLen = lengths[(size_t)k];
    int prevNeighbour = -1, nextNeighbour = -1;
    for (const rfd4p::cif::Bond& b : a.bonds) {
      const int other = b.u == idx ? b.v : (b.v == idx ? b.u : -1);
      if (other < 0) continue;
      if (other < idx) prevNeighbour = std::max(prevNeighbour, other);
      else if (nextNeighbour == -1 || other < nextNeighbour) nextNeighbour = other;
    }
    const int baseResId = a.site.resId[(size_t)idx];
    const std::string chainIid = a.ids.chainIid.empty() ? a.site.chainId[(size_t)idx] : a.ids.chainIid[(size_t)idx];
    std::vector<AtomArray> parts;
    if (idx > 0) parts.push_back(slice(a, 0, idx));
    AtomArray single = slice(a, idx, idx + 1);
    single.site.resName[0] = "<M>";
    single.site.atomName[0] = "UNK";
    single.site.element[0] = "X";
    single.site.atomicNumber[0] = 0;
    single.site.x[0] = single.site.y[0] = single.site.z[0] = NAN;
    single.site.occupancy[0] = 0.0;
    single.ann.ints["_expseg_uid"][0] = k;
    if (segLen > 0) {
      std::vector<AtomArray> stubs;
      for (int sIdx = 0; sIdx < segLen; ++sIdx) {
        AtomArray st = single;
        st.site.resId[0] = baseResId + sIdx;
        st.site.authSeqId[0] = baseResId + sIdx;
        stubs.push_back(std::move(st));
      }
      AtomArray run = concat(stubs);
      run.bonds.clear();
      for (int sIdx = 0; sIdx + 1 < segLen; ++sIdx) {
        run.bonds.push_back({sIdx, sIdx + 1, rfd4p::tables::BT_SINGLE});
      }
      parts.push_back(std::move(run));
    }
    if (idx + 1 < (int)a.n()) {
      AtomArray suffix = slice(a, idx + 1, (int)a.n());
      if (segLen != 1) {
        for (size_t i = 0; i < suffix.n(); ++i) {
          const std::string cid = suffix.ids.chainIid.empty() ? suffix.site.chainId[i] : suffix.ids.chainIid[i];
          if (cid != chainIid) continue;
          suffix.site.resId[i] += segLen - 1;
          suffix.site.authSeqId[i] += segLen - 1;
        }
      }
      parts.push_back(std::move(suffix));
    }
    std::vector<rfd4p::cif::Bond> kept;
    for (const rfd4p::cif::Bond& b : a.bonds) {
      const int u = std::min(b.u, b.v), v = std::max(b.u, b.v);
      const bool endsOnIt = (u == idx && v != nextNeighbour) || (v == idx && u != prevNeighbour);
      if ((u < idx && v > idx) || (endsOnIt && segLen > 0)) kept.push_back({u, v > idx ? v + segLen - 1 : v, b.type});
    }
    a = parts.empty() ? slice(a, 0, 0) : concat(parts);
    a.bonds.insert(a.bonds.end(), kept.begin(), kept.end());
    if (segLen > 0) {
      if (prevNeighbour != -1) a.bonds.push_back({prevNeighbour, idx, rfd4p::tables::BT_SINGLE});
      if (nextNeighbour != -1) a.bonds.push_back({idx + segLen - 1, nextNeighbour + segLen - 1, rfd4p::tables::BT_SINGLE});
    } else if (prevNeighbour != -1 && nextNeighbour != -1) {
      a.bonds.push_back({prevNeighbour, nextNeighbour - 1, rfd4p::tables::BT_SINGLE});
    }
  }
  std::stable_sort(a.bonds.begin(), a.bonds.end(), [](const rfd4p::cif::Bond& x, const rfd4p::cif::Bond& y) {
    return x.u != y.u ? x.u < y.u : x.v < y.v;
  });
  computeWithinChainSourceResIdx(a);
  ensureChemicalFlags(a);
}

bool doubleVecBitEq(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 8);
    std::memcpy(&ub, &b[i], 8);
    if (ua != ub) return false;
  }
  return true;
}

bool atomArrayBitEq(const AtomArray& a, const AtomArray& b) {
  if (a.n() != b.n() || a.site.noBFactorColumn != b.site.noBFactorColumn || a.site.extra != b.site.extra) return false;
  if (a.bonds.size() != b.bonds.size()) return false;
  for (size_t i = 0; i < a.bonds.size(); ++i) {
    if (a.bonds[i].u != b.bonds[i].u || a.bonds[i].v != b.bonds[i].v || a.bonds[i].type != b.bonds[i].type) return false;
  }
  bool ok = true;
  AtomArray aCopy = a, bCopy = b;
  forEachColumnPair(aCopy, bCopy, [&](auto& ca, auto& cb) {
    if constexpr (std::is_same_v<std::decay_t<decltype(ca)>, std::vector<double>>) {
      if (!doubleVecBitEq(ca, cb)) ok = false;
    } else {
      if (ca != cb) ok = false;
    }
  });
  if (!ok) return false;
  if (a.ann.ints != b.ann.ints || a.ann.strings != b.ann.strings) return false;
  if (a.ann.floats.size() != b.ann.floats.size()) return false;
  for (const auto& [k, va] : a.ann.floats) {
    auto it = b.ann.floats.find(k);
    if (it == b.ann.floats.end() || !doubleVecBitEq(va, it->second)) return false;
  }
  return true;
}

AtomArray makeExpandableFixture(int baseResId = 10) {
  const std::string cif =
      "data_exp\n"
      "loop_\n"
      "_entity.id\n_entity.type\n1 polymer\n"
      "loop_\n"
      "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
      "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
      "ATOM 1 N N . ALA A 1 1 0.0 0.0 0.0 1.0 10.0 1 A 1\n"
      "ATOM 2 C CA . ALA A 1 1 1.4 0.0 0.0 1.0 10.0 1 A 1\n"
      "ATOM 3 C CA . ALA A 1 2 2.8 0.0 0.0 1.0 10.0 2 A 1\n"
      "ATOM 4 N N . ALA A 1 3 4.2 0.0 0.0 1.0 10.0 3 A 1\n"
      "ATOM 5 C CA . ALA A 1 3 5.6 0.0 0.0 1.0 10.0 3 A 1\n";
  AtomArray a = fromCif(cif, true);
  a.site.resId[2] = baseResId;
  a.site.authSeqId[2] = baseResId;
  a.site.resId[3] = a.site.resId[4] = baseResId + 1;
  a.site.authSeqId[3] = a.site.authSeqId[4] = baseResId + 1;
  a.ann.ints["annotation_expsegmin_1_residue"] = {-1, -1, 0, -1, -1};
  a.ann.ints["annotation_expsegmax_1_residue"] = {-1, -1, 2000, -1, -1};
  a.ann.strings["condition_sequence_1_residue"] = {"ALA", "ALA", "<M>", "ALA", "ALA"};
  a.ann.floats["condition_coordinate_1_atom"].assign(a.n() * 3, NAN);
  a.ann.floats["condition_coordinate_1_atom"][6] = 1.25;
  a.ann.floats["condition_coordinate_1_atom"][7] = -2.5;
  a.ann.floats["condition_coordinate_1_atom"][8] = 3.75;
  a.ann.floats["condition_sequence-probability-ALA_1_residue"] = {1.0, 1.0, 0.25, 1.0, 1.0};
  a.bonds.push_back({1, 2, rfd4p::tables::BT_SINGLE});
  a.bonds.push_back({2, 3, rfd4p::tables::BT_SINGLE});
  return a;
}

AtomArray makeSingleAtomForAsm() {
  const std::string cif =
      "data_asm\n"
      "loop_\n_entity.id\n_entity.type\n1 polymer\n"
      "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
      "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
      "ATOM 1 C CA . ALA A 1 1 10.0 20.0 30.0 1.0 10.0 1 A 1\n";
  return fromCif(cif, true);
}

rfd4p::cif::Block makeAsmBlock(const std::string& operExpr, const std::string& m11, const std::string& v1) {
  rfd4p::cif::Block blk;
  blk["pdbx_struct_assembly_gen"]["assembly_id"] = {"1"};
  blk["pdbx_struct_assembly_gen"]["oper_expression"] = {operExpr};
  blk["pdbx_struct_assembly_gen"]["asym_id_list"] = {"A"};
  blk["pdbx_struct_oper_list"]["id"] = {"1"};
  blk["pdbx_struct_oper_list"]["matrix[1][1]"] = {m11};
  blk["pdbx_struct_oper_list"]["matrix[1][2]"] = {"0"};
  blk["pdbx_struct_oper_list"]["matrix[1][3]"] = {"0"};
  blk["pdbx_struct_oper_list"]["matrix[2][1]"] = {"0"};
  blk["pdbx_struct_oper_list"]["matrix[2][2]"] = {"1"};
  blk["pdbx_struct_oper_list"]["matrix[2][3]"] = {"0"};
  blk["pdbx_struct_oper_list"]["matrix[3][1]"] = {"0"};
  blk["pdbx_struct_oper_list"]["matrix[3][2]"] = {"0"};
  blk["pdbx_struct_oper_list"]["matrix[3][3]"] = {"1"};
  blk["pdbx_struct_oper_list"]["vector[1]"] = {v1};
  blk["pdbx_struct_oper_list"]["vector[2]"] = {"0"};
  blk["pdbx_struct_oper_list"]["vector[3]"] = {"0"};
  return blk;
}

#ifndef _WIN32
template <class F>
bool exitsNonZero(F&& fn) {
  std::fflush(nullptr);
  pid_t pid = fork();
  if (pid == 0) {
    fn();
    _exit(0);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) return false;
  return WIFEXITED(status) && WEXITSTATUS(status) != 0;
}
#endif

}  // namespace

int main() {
  // 1. Bit-exact parity across segLen in {0, 1, 5, 200, 500, 1000, 2000}
  for (int segLen : {0, 1, 5, 200, 500, 1000, 2000}) {
    AtomArray aRef = makeExpandableFixture(10);
    AtomArray aOpt = aRef;
    PipelineRng r1(42), r2(42);
    std::vector<int> forced = {segLen};
    refRealizeExpandableSegments(aRef, r1, &forced);
    realizeExpandableSegments(aOpt, r2, forced);
    require(atomArrayBitEq(aRef, aOpt), "realizeExpandableSegments bit-exact parity");
  }
  std::printf("realizeExpandableSegments parity (segLen 0..2000): 0 DIFFS\n");

  // 2. Overflow guards (previously UBSan signed int overflow!)
  {
    AtomArray a = makeExpandableFixture(INT32_MAX - 2);
    PipelineRng rng(1);
    std::vector<int> forced = {5};
    expectRuntimeError([&] { realizeExpandableSegments(a, rng, forced); }, "baseResId overflow guard");
  }
  {
    AtomArray a = makeExpandableFixture(10);
    a.site.resId[3] = INT32_MAX - 2;
    a.site.resId[4] = INT32_MAX - 2;
    PipelineRng rng(1);
    std::vector<int> forced = {5};
    expectRuntimeError([&] { realizeExpandableSegments(a, rng, forced); }, "suffix resId overflow guard");
  }
  std::printf("realizeExpandableSegments overflow guards: PASS\n");

  // 2b. biologicalAssemblyOne strict matrix/vector & oper_expression validation
  {
    const AtomArray one = makeSingleAtomForAsm();
    const AtomArray ok = biologicalAssemblyOne(one, makeAsmBlock("1", "1.0", "2.5"));
    require(ok.n() == 1 && ok.site.x[0] == 12.5 && ok.site.y[0] == 20.0 && ok.site.z[0] == 30.0,
            "biologicalAssemblyOne valid identity+shift");
    require(parseOperationExpression("  (1) \t (2,3)  ") == parseOperationExpression("(1)(2,3)"),
            "spaces between complete groups keep both operations");
    require(parseOperationExpression("1,2") == parseOperationExpression("(1,2)"),
            "plain lists and single groups agree");
    for (const char* expr : {"(1),2", "2,(1)", "(1)2(3)", "(1))", "((1))"})
      expectRuntimeError([&] { (void)parseOperationExpression(expr); }, expr);
#ifndef _WIN32
    require(exitsNonZero([&] { (void)biologicalAssemblyOne(one, makeAsmBlock("1", "?", "0")); }),
            "biologicalAssemblyOne must reject '?' matrix entry");
    require(exitsNonZero([&] { (void)biologicalAssemblyOne(one, makeAsmBlock("1", "1.0", ".")); }),
            "biologicalAssemblyOne must reject '.' vector entry");
    require(exitsNonZero([&] { (void)biologicalAssemblyOne(one, makeAsmBlock("1", "1.0abc", "0")); }),
            "biologicalAssemblyOne must reject trailing-garbage matrix entry");
    require(exitsNonZero([&] { (void)biologicalAssemblyOne(one, makeAsmBlock("1", "0x1p0", "0")); }),
            "biologicalAssemblyOne must reject C99 hex float matrix entry");
    require(exitsNonZero([&] {
              (void)biologicalAssemblyOne(one, makeAsmBlock("1", std::string("1.0\0garbage", 11), "0"));
            }),
            "biologicalAssemblyOne must reject embedded NUL in matrix entry");
    require(exitsNonZero([&] { (void)biologicalAssemblyOne(one, makeAsmBlock("(1)()", "1.0", "0")); }),
            "biologicalAssemblyOne must reject malformed oper_expression '(1)()'");
#endif
  }
  std::printf("biologicalAssemblyOne matrix/vector & oper_expression guards: PASS\n");

  // 2c. unindexFlaggedTokens signed-int overflow guards (previously UBSan crashes!)
  {
    auto makeUnidx = [&](int res0, int res1, int grp0, int grp1) {
      AtomArray a = makeExpandableFixture(10);
      // 3 residues: atoms [0,1] (indexed), [2] (unindexed), [3,4] (indexed)
      a.site.resId[0] = a.site.resId[1] = res0;
      a.site.resId[2] = res1;
      a.site.resId[3] = a.site.resId[4] = res0 + 1;
      a.ann.ints["condition_index_1_residue"] = {1, 1, 0, 1, 1};
      a.ann.ints["condition_index-group_1_token"] = {grp0, grp0, grp1, grp0, grp0};
      a.tokenId = {0, 0, 1, 2, 2};
      ensureChemicalFlags(a);
      a.atomize.assign(a.n(), 0);
      return a;
    };
    {
      AtomArray a = makeUnidx(1, INT32_MAX, 0, 1);
      expectRuntimeError([&] { unindexFlaggedTokens(a, true); }, "unindexFlaggedTokens resId=INT32_MAX overflow");
    }
    {
      AtomArray a = makeUnidx(INT32_MAX - 6, -10, 0, 1);
      // offset = (INT32_MAX - 4) - (-10) = INT32_MAX + 6 (previously UBSan int overflow!);
      // final copied resId = -10 + offset = INT32_MAX - 4 (fits in int32!).
      unindexFlaggedTokens(a, true);
      require(a.site.resId.back() == INT32_MAX - 4, "unindexFlaggedTokens valid wide resId offset");
    }
    {
      AtomArray a = makeUnidx(1, 2, INT32_MAX - 5, -10);
      // shift = (INT32_MAX - 5) - (-10) + 1 = INT32_MAX + 6 (previously UBSan int overflow!);
      // final shifted fullGrp = -10 + shift = INT32_MAX - 4 (fits in int32!).
      unindexFlaggedTokens(a, true);
      require(a.ann.ints["condition_index-group_1_token"].back() == INT32_MAX - 4,
              "unindexFlaggedTokens valid wide index-group shift");
    }
    {
      AtomArray a = makeUnidx(1, 2, INT32_MAX, -10);
      // shift = INT32_MAX - (-10) + 1 = INT32_MAX + 11; final fullGrp = INT32_MAX + 1 -> throws!
      expectRuntimeError([&] { unindexFlaggedTokens(a, true); }, "unindexFlaggedTokens fullGrp overflow");
    }
    {
      // Discarded removed residue at INT32_MIN must NOT trigger spurious collapsed-resId overflow throw.
      AtomArray a = makeExpandableFixture(10);
      a.site.resId[0] = a.site.resId[1] = 1;
      a.site.resId[2] = INT32_MIN;
      a.site.resId[3] = a.site.resId[4] = 10;
      a.ann.ints["condition_index_1_residue"] = {0, 0, 0, 1, 1};
      a.ann.ints["condition_index-group_1_token"] = {0, 0, 1, 2, 2};
      a.tokenId = {0, 0, 1, 2, 2};
      ensureChemicalFlags(a);
      a.atomize.assign(a.n(), 0);
      unindexFlaggedTokens(a, true);
      require(a.site.resId[0] == 8 && a.site.resId[1] == 8,
              "unindexFlaggedTokens skips removed INT32_MIN residue without throwing");
    }
  }
  std::printf("unindexFlaggedTokens int64 overflow guards: PASS\n");

  // 3. Paired ABBA benchmark
  for (int segLen : {200, 500, 1000, 2000}) {
    const AtomArray base = makeExpandableFixture(10);
    std::vector<int> forced = {segLen};
    constexpr int REPS = 20;
    auto runRef = [&]() {
      size_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < REPS; ++i) {
        AtomArray a = base;
        PipelineRng rng(1);
        refRealizeExpandableSegments(a, rng, &forced);
        sink += a.n();
      }
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999999u) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
    };
    auto runOpt = [&]() {
      size_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < REPS; ++i) {
        AtomArray a = base;
        PipelineRng rng(1);
        realizeExpandableSegments(a, rng, forced);
        sink += a.n();
      }
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999999u) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
    };
    (void)runRef(); (void)runOpt();
    const double a1 = runRef(), b1 = runOpt(), b2 = runOpt(), a2 = runRef();
    const double refMs = 0.5 * (a1 + a2), optMs = 0.5 * (b1 + b2);
    std::printf("segLen=%4d | orig=%.3f ms  opt=%.3f ms  speedup=%5.2fx  (DIFFS=0)\n",
                segLen, refMs, optMs, refMs / optMs);
  }

  std::printf("PASS atoms_expand_and_safety_test\n");
  return 0;
}
