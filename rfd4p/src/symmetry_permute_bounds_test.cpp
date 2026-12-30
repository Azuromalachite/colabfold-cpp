// Regression tests for coordinate/mask/unit-row/limit bounds in rfd4p/src/symmetry.h:
//   - atomPermutation(), permuteGtAtoms(), extractSubunitGroups(), subunitCandidates(), permuteGtSubunits().
//
// Compile & run:
//   c++ -std=c++17 -O1 -Wall -Wextra -ffp-contract=off \
//     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
//     -fsanitize=undefined -fno-sanitize-recover=all -Irfd4p/src \
//     rfd4p/src/symmetry_permute_bounds_test.cpp -o /tmp/sym_pb && /tmp/sym_pb
#include "symmetry.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace rfd4p::symmetry;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Ex, class F>
void expectThrows(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const Ex&) {
    return;
  }
  require(false, msg);
}

View makeSimpleView(int n) {
  View v;
  v.n = n;
  v.molIid.assign((size_t)n, 0);
  v.molEntity.assign((size_t)n, 0);
  v.resName.assign((size_t)n, "LIG");
  v.atomName.assign((size_t)n, "C1");
  v.element.assign((size_t)n, "C");
  v.isPolymer.assign((size_t)n, 0);
  v.chainId.assign((size_t)n, "A");
  v.resId.assign((size_t)n, 1);
  return v;
}

}  // namespace

int main() {
  // 1. atomPermutation() bounds
  {
    const std::vector<double> xyz2(6, 0.0);
    const std::vector<double> xyzShort(3, 0.0);
    const std::vector<uint8_t> mask2 = {1, 1};
    const std::vector<uint8_t> shortMask = {1};
    const std::vector<int> shortCls = {0};
    const std::vector<std::vector<std::vector<int>>> okUnits = {{{0, 1}, {1, 0}}};
    const std::vector<std::vector<std::vector<int>>> raggedUnits = {{{0, 1}, {1}}};
    const std::vector<std::vector<std::vector<int>>> oobUnits = {{{0, 2}, {1, 0}}};
    const std::vector<std::vector<std::vector<int>>> negUnits = {{{-1, 0}, {0, 1}}};

    expectThrows<std::invalid_argument>([&] { (void)atomPermutation(xyzShort, xyz2, mask2, okUnits, nullptr, nullptr); },
                                        "short pred");
    expectThrows<std::invalid_argument>([&] { (void)atomPermutation(xyz2, xyzShort, mask2, okUnits, nullptr, nullptr); },
                                        "short gt");
    expectThrows<std::invalid_argument>([&] { (void)atomPermutation(xyz2, xyz2, mask2, okUnits, &shortCls, nullptr); },
                                        "short atomClasses");
    expectThrows<std::invalid_argument>([&] { (void)atomPermutation(xyz2, xyz2, mask2, okUnits, nullptr, &shortMask); },
                                        "short frameMask");
    expectThrows<std::invalid_argument>([&] { (void)atomPermutation(xyz2, xyz2, mask2, raggedUnits, nullptr, nullptr); },
                                        "ragged unit row");
    expectThrows<std::out_of_range>([&] { (void)atomPermutation(xyz2, xyz2, mask2, oobUnits, nullptr, nullptr); },
                                    "unit idx >= n");
    expectThrows<std::out_of_range>([&] { (void)atomPermutation(xyz2, xyz2, mask2, negUnits, nullptr, nullptr); },
                                    "unit idx < 0");

    // Control: valid call succeeds
    const auto p = atomPermutation(xyz2, xyz2, mask2, okUnits, nullptr, nullptr);
    require(p.size() == 2, "valid atomPermutation");
  }
  std::printf("PASS atomPermutation bounds\n");

  // 2. permuteGtAtoms() bounds
  {
    View vNeg; vNeg.n = -1;
    expectThrows<std::invalid_argument>([&] { (void)permuteGtAtoms({}, {}, vNeg, nullptr, nullptr); },
                                        "negative view.n");
    const View v2 = makeSimpleView(2);
    const std::vector<double> xyz2(6, 0.0), xyzShort(3, 0.0);
    const std::vector<int> shortCls = {0};
    const std::vector<uint8_t> shortMask = {1};
    expectThrows<std::invalid_argument>([&] { (void)permuteGtAtoms(xyzShort, xyz2, v2, nullptr, nullptr); },
                                        "short pred");
    expectThrows<std::invalid_argument>([&] { (void)permuteGtAtoms(xyz2, xyzShort, v2, nullptr, nullptr); },
                                        "short gt");
    expectThrows<std::invalid_argument>([&] { (void)permuteGtAtoms(xyz2, xyz2, v2, &shortCls, nullptr); },
                                        "short atomClasses");
    expectThrows<std::invalid_argument>([&] { (void)permuteGtAtoms(xyz2, xyz2, v2, nullptr, &shortMask); },
                                        "short frameMask");
  }
  std::printf("PASS permuteGtAtoms bounds\n");

  // 3. extractSubunitGroups / subunitCandidates / permuteGtSubunits bounds
  {
    View vNeg; vNeg.n = -2;
    expectThrows<std::invalid_argument>([&] { (void)detail::extractSubunitGroups(vNeg, {}, 10); },
                                        "extractSubunitGroups negative v.n");
    expectThrows<std::invalid_argument>([&] { (void)subunitCandidates(vNeg, {}, 10); },
                                        "subunitCandidates negative v.n");
    expectThrows<std::invalid_argument>([&] { (void)permuteGtSubunits({}, {}, vNeg, {}, {}); },
                                        "permuteGtSubunits negative v.n");

    View v2 = makeSimpleView(2);
    expectThrows<std::invalid_argument>([&] { (void)detail::extractSubunitGroups(v2, {0}, 10); },
                                        "short classes");
    View vBad = v2;
    vBad.molIid.pop_back();
    expectThrows<std::invalid_argument>([&] { (void)detail::extractSubunitGroups(vBad, {0, 0}, 10); },
                                        "short View.molIid");

    const std::vector<double> xyz2(6, 0.0), xyzShort(3, 0.0);
    const std::vector<uint8_t> m2 = {1, 1}, mShort = {1};
    expectThrows<std::invalid_argument>([&] { (void)permuteGtSubunits(xyzShort, xyz2, v2, m2, m2); },
                                        "permuteGtSubunits short pred");
    expectThrows<std::invalid_argument>([&] { (void)permuteGtSubunits(xyz2, xyzShort, v2, m2, m2); },
                                        "permuteGtSubunits short gt");
    expectThrows<std::invalid_argument>([&] { (void)permuteGtSubunits(xyz2, xyz2, v2, mShort, m2); },
                                        "permuteGtSubunits short frame");
    expectThrows<std::invalid_argument>([&] { (void)permuteGtSubunits(xyz2, xyz2, v2, m2, mShort); },
                                        "permuteGtSubunits short score");
  }
  std::printf("PASS subunit & permuteGtSubunits bounds\n");
  return 0;
}
