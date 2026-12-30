// Standalone regression tests for OOB read/write and bounds guards in rfd4p/src/metrics.h:
//   1. coordsWithInsertion(): condAt == -1 must not read in.coordGroup[-1] OOB or wipe valid motif coords to NaN.
//   2. maskRegionsWithContacts(): coord.size() != cand.size() must not read/write OOB, and false regions must stay false.
//   3. unindexedInsertionMapping() & designArray(): proposed source/target mismatch and out-of-range token/condAt bounds.
//
// Compile & run:
//   c++ -std=c++17 -O1 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES \
//     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
//     -fsanitize=undefined -fno-sanitize-recover=all -Irfd4p/src \
//     rfd4p/src/metrics_bounds_safety_test.cpp -o /tmp/metrics_bounds_test && /tmp/metrics_bounds_test
#include "../featurise/tables.inc"
#include "../../featurise/jsnum.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rfd4p {
using lf::jsNumber;
inline std::string inferElement(const std::string& atomName) {
  return atomName.empty() ? "C" : atomName.substr(0, 1);
}
inline bool tokenIsUnindexed(const int* condIndex, int tk) {
  if (!condIndex) return false;
  for (int s = 0; s < 37; ++s) if (condIndex[(size_t)tk * 37 + s]) return false;
  return true;
}
inline std::string unpackString(const int* w, int words) {
  std::string out;
  for (int k = 0; k < words * 4; ++k) {
    const char c = (char)(((uint32_t)w[k / 4] >> (8 * (k % 4))) & 0xffu);
    if (!c) break;
    out += c;
  }
  return out;
}
struct Insertion {
  std::vector<int> target;
  std::vector<int> source;
};
struct AtomRecord {
  bool het = false, unindexedInsertion = false;
  std::string atomName, resName, chain, insCode, element, srcComp;
  int resId = 0, entity = 0, charge = 0;
  float b = 0, occ = 1, x = 0, y = 0, z = 0;
  int token = 0, inAt = -1, condAt = -1, resTok = 0;
  bool atomized = false, crd = false, internal = false, grafted = false;
  int group = -1, crdAt = -1, intAt = -1;
  std::string ownSrc = ".";
};
}  // namespace rfd4p

#define RFD4P_GENERATE_STUB_INCLUDED
#include "metrics.h"

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class E, class F>
void expectThrows(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const E&) {
    return;
  }
  require(false, msg);
}

}  // namespace

int main() {
  using namespace rfd4p::metrics;

  // 1. coordsWithInsertion(): grafted atom with condAt == -1 and NaN crdValue must not read coordGroup[-1]
  //    (previously if coordGroup[-1] == 42, placed != expected wiped valid motif coords at atom 1 to NaN!).
  {
    Array a;
    a.n = 2;
    a.coord = {0.f, 0.f, 0.f, 5.f, 6.f, 7.f};
    a.grafted = {1, 1};
    a.condAt = {-1, 0};
    a.crdValue = {{NAN, NAN, NAN}, {1.0, 2.0, 3.0}};
    a.intCrd = {{NAN, NAN, NAN}, {NAN, NAN, NAN}};
    a.crdsrc = {0, 0};
    a.coordGroup = {-1, -1};
    a.uii = {1, 1};
    a.hasInput = {0, 1};

    // Place sentinel 42 at buf[0] and pass &buf[1] as coordGroup so coordGroup[-1] == 42 if read OOB!
    std::vector<int> buf(38, -1);
    buf[0] = 42;
    std::vector<int> condIdx(37, 0);  // token 0 is unindexed
    std::vector<float> condCrd(37 * 3, NAN);
    condCrd[0] = 1.f; condCrd[1] = 2.f; condCrd[2] = 3.f;
    Inputs in;
    in.nTokens = 1;
    in.condIndex = condIdx.data();
    in.coordGroup = buf.data() + 1;
    in.condCoord = condCrd.data();
    in.inAtom.assign(IN_ATOM_WORDS, 0);
    in.inAtom[0] = 0;   // atom 0 belongs to token 0 (unindexed)
    in.inAtom[1] = 16;  // flags & 16 -> expected == 1 (unpatched 4014fd1 saw placed==2 != 1 and wiped cwi[3..5] to NaN!)
    in.inAtom[4] = 0;   // slot 0 -> condAt 0 has finite condCoord

    rfd4p::Insertion prop;
    prop.source = {0};
    prop.target = {0};
    std::vector<double> cwi;
    require(coordsWithInsertion(a, in, prop, cwi), "coordsWithInsertion succeeded");
    require(cwi.size() == 6 && cwi[3] == 1.0 && cwi[4] == 2.0 && cwi[5] == 3.0,
            "valid motif coords preserved when sibling grafted atom has condAt == -1");

    // Also test ca >= in.nTokens * 37 upper bound (must not read past coordGroup end or wipe cwi[3..5]).
    a.condAt[0] = 37;
    require(coordsWithInsertion(a, in, prop, cwi), "coordsWithInsertion high condAt safe");
    require(cwi.size() == 6 && cwi[3] == 1.0 && cwi[4] == 2.0 && cwi[5] == 3.0,
            "valid motif coords preserved when sibling grafted atom has condAt >= nTokens*37");
  }
  std::printf("PASS coordsWithInsertion negative-index condAt guard\n");

  // 2. maskRegionsWithContacts(): mismatched coord/cand lengths must not read/write OOB, and false segments stay false.
  {
    const std::vector<V3> pts3 = {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {2.f, 0.f, 0.f}};
    const auto r1 = maskRegionsWithContacts(pts3, {true}, 1, 0.5, 5.0);
    require(r1.size() == 1 && r1[0], "coord.size() > cand.size() safe");
    const auto r2 = maskRegionsWithContacts({{0.f, 0.f, 0.f}}, {true, true, true}, 0, 0.5, 5.0);
    require(r2.size() == 3 && r2[0] && !r2[1] && !r2[2], "cand.size() > coord.size() safe");
    // False segments must stay false even when minContacts <= 0!
    const auto r3 = maskRegionsWithContacts(pts3, {true, false, true}, 0, 0.5, 5.0);
    require(r3.size() == 3 && r3[0] && !r3[1] && r3[2], "false segment stays false when minContacts == 0");
  }
  std::printf("PASS maskRegionsWithContacts bounds & false-region guards\n");

  // 3. unindexedInsertionMapping() & designArray() bounds validation.
  {
    // Mismatched proposed.source / proposed.target lengths must not read proposed.target OOB.
    Array a;
    a.n = 1;
    a.uii = {1};
    a.tokenId = {0};
    a.resName = {"ALA"};
    std::vector<int> condIdx(37, 0);
    Inputs in;
    in.nTokens = 1;
    in.condIndex = condIdx.data();
    in.seq = {0x00414C41, 0};      // "ALA"
    in.resName = {0x00414C41, 0};  // "ALA"
    rfd4p::Insertion prop;
    prop.source = {0, 1, 2};
    prop.target = {0};             // shorter than source
    const auto vals = unindexedInsertionMapping(a, in, prop);
    require(vals.size() == 2 && vals[0].second == 0.0 && vals[1].second == 0.0,
            "unindexedInsertionMapping handles target shorter than source");

    // designArray() out-of-range token / resTok / condAt must throw std::out_of_range instead of OOB read.
    rfd4p::AtomRecord rec;
    rec.token = 5;
    rec.resTok = 0;
    Inputs smallIn;
    smallIn.chainIid.assign(4, 0);
    smallIn.compType.assign(8, 0);
    smallIn.tok.assign(3, 0);
    smallIn.seq.assign(2, 0);
    smallIn.seqProb.assign(28, 0.f);
    smallIn.hot.assign(37, 0);
    expectThrows<std::out_of_range>([&] { (void)designArray({rec}, smallIn); },
                                    "designArray OOB token must throw");
    rec.token = 0;
    rec.resTok = 5;
    expectThrows<std::out_of_range>([&] { (void)designArray({rec}, smallIn); },
                                    "designArray OOB resTok must throw");
    rec.resTok = 0;
    rec.condAt = 99;
    expectThrows<std::out_of_range>([&] { (void)designArray({rec}, smallIn); },
                                    "designArray OOB condAt must throw");

    // designArray() OOB crdAt / intAt must throw std::out_of_range.
    std::vector<float> dummyCond(37 * 3, 0.f);
    smallIn.nTokens = 1;
    smallIn.condCoord = dummyCond.data();
    smallIn.condIntCrd = dummyCond.data();
    rec.condAt = 0;
    rec.crdAt = 37;
    expectThrows<std::out_of_range>([&] { (void)designArray({rec}, smallIn); },
                                    "designArray OOB crdAt must throw");
    rec.crdAt = -1;
    rec.intAt = 37;
    expectThrows<std::out_of_range>([&] { (void)designArray({rec}, smallIn); },
                                    "designArray OOB intAt must throw");

    // extendRegion() with shorter ext vector must not read ext OOB.
    const auto extOut = extendRegion({true, false}, {true});
    require(extOut.size() == 2 && extOut[0] && !extOut[1], "extendRegion shorter ext safe");

    // structureComparison() with mask longer than c.size()/3 must not read c OOB.
    const auto cmp = structureComparison({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1});
    require(cmp.ok && cmp.n == 1 && cmp.rmsd == 0.0, "structureComparison longer mask safe");

    // unindexedInsertionMapping() & sequenceSimilarityToInput() short seq/tok must throw.
    Inputs shortSeq = in;
    shortSeq.seq.clear();
    expectThrows<std::out_of_range>([&] { (void)unindexedInsertionMapping(a, shortSeq, prop); },
                                    "unindexedInsertionMapping short seq must throw");
    Inputs shortTok;
    shortTok.nTokens = 1;
    Array protA;
    protA.n = 1; protA.isProtein = {1}; protA.resName = {"ALA"}; protA.chainIid = {"A"}; protA.resId = {1};
    expectThrows<std::out_of_range>([&] { (void)sequenceSimilarityToInput(protA, shortTok); },
                                    "sequenceSimilarityToInput short tok must throw");
  }
  std::printf("PASS unindexedInsertionMapping & designArray bounds guards\n");
  return 0;
}
