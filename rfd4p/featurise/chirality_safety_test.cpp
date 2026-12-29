// Regression tests for OOB, length-mismatch, and signed-overflow guards in rfd4p/featurise/chirality.h:
//   1. resolveStereoCoords: short/empty condition_coordinate_1_atom, condition_InternalCoordinate_1_atom,
//      and condition_CoordinateGroup_1_atom annotations fall back safely without OOB reads.
//   2. annotate() & features(): out-of-range bonds, mismatched stereo/atomize/tokenIds lengths, and
//      slotOwner int32 overflow.
//   3. alignVectors(), idealizeCoords(), and classifyDoubleBond() input size guards.
//
// Compile & run:
//   c++ -std=c++17 -O1 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES \
//     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
//     -fsanitize=undefined -fno-sanitize-recover=all -Irfd4p/featurise \
//     rfd4p/featurise/chirality_safety_test.cpp -o /tmp/chir_safety && /tmp/chir_safety
#include "chirality.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rfd4p::chirality;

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

rfd4p::cif::AtomSite makeFourAtomSite() {
  rfd4p::cif::AtomSite s;
  s.n = 4;
  s.chainId = {"A", "A", "A", "A"};
  s.resName = {"LIG", "LIG", "LIG", "LIG"};
  s.resId = {1, 1, 1, 1};
  s.insCode = {"", "", "", ""};
  s.atomName = {"C1", "N1", "O1", "S1"};
  s.element = {"C", "N", "O", "S"};
  s.atomicNumber = {6, 7, 8, 16};
  s.isPolymer = {0, 0, 0, 0};
  s.x = {0.0, 1.0, -1.0, 0.0};
  s.y = {0.0, 1.0, -1.0, 1.0};
  s.z = {0.0, 1.0, 1.0, -1.0};
  return s;
}

}  // namespace

int main() {
  // 1. resolveStereoCoords with empty/short annotation columns must fall back to AtomSite without OOB.
  {
    const auto s = makeFourAtomSite();
    rfd4p::cif::Annotations ann;
    ann.floats["condition_coordinate_1_atom"] = {};
    ann.floats["condition_InternalCoordinate_1_atom"] = {1.0, 2.0, 3.0};
    ann.ints["condition_CoordinateGroup_1_atom"] = {0};
    const Coords c = resolveStereoCoords({0, 1, 2, 3}, ann, s);
    require(c.xyz == nullptr && c.at(1, 0) == 1.0, "short annotations fall back to AtomSite");
    const Coords cEmpty = resolveStereoCoords({}, ann, s);
    require(cEmpty.xyz == nullptr, "empty indices fall back to AtomSite");
    const Coords cNeg = resolveStereoCoords({-1, 0}, ann, s);
    require(cNeg.xyz == nullptr, "negative index falls back to AtomSite");
  }
  std::printf("PASS resolveStereoCoords bounds guards\n");

  // 2. annotate() & features(): bond OOB, mismatched vector lengths, and slotOwner int32 overflow.
  {
    const auto s = makeFourAtomSite();
    rfd4p::cif::Annotations ann;
    expectThrows<std::out_of_range>([&] { (void)annotate(s, {{0, 99, 1}}, ann, {}); },
                                    "annotate OOB bond must throw");
    expectThrows<std::invalid_argument>([&] { (void)annotate(s, {}, ann, {1}); },
                                        "annotate mismatched atomize length must throw");

    Stereo st;
    st.chiralType = {1, 0, 0, 0};
    st.stereogenicBondAtoms = {0, 0, 0, 0};
    const std::vector<rfd4p::cif::Bond> tetBonds = {{0, 1, 1}, {0, 2, 1}, {0, 3, 1}};
    expectThrows<std::out_of_range>([&] { (void)features(s, {{0, 99, 1}}, ann, st, {}, {}); },
                                    "features OOB bond must throw");
    Stereo badSt;
    badSt.chiralType = {1};
    badSt.stereogenicBondAtoms = {0, 0, 0, 0};
    expectThrows<std::invalid_argument>([&] { (void)features(s, tetBonds, ann, badSt, {}, {}); },
                                        "features mismatched stereo length must throw");
    expectThrows<std::invalid_argument>([&] { (void)features(s, tetBonds, ann, st, {0, 1}, {}); },
                                        "features mismatched tokenIds length must throw");
    expectThrows<std::overflow_error>([&] {
      (void)features(s, tetBonds, ann, st, {INT32_MAX, 1, 2, 3}, {1, 1, 1, 1});
    }, "features slotOwner int32 overflow must throw");
  }
  std::printf("PASS annotate & features bounds + slotOwner overflow guards\n");

  // 3. alignVectors, idealizeCoords, and classifyDoubleBond input size guards.
  {
    expectThrows<std::invalid_argument>([&] {
      (void)alignVectors({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}, {{1.0, 0.0, 0.0}});
    }, "alignVectors mismatched lengths must throw");
    require(idealizeCoords({}, "tetrahedral").empty(), "idealizeCoords empty input returns empty");
    bool ok = true;
    const int side = classifyDoubleBond({{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}}, ok);
    require(side == 0 && !ok, "classifyDoubleBond short input returns 0 / ok=false without OOB");
  }
  std::printf("PASS alignVectors / idealizeCoords / classifyDoubleBond guards\n");
  return 0;
}
