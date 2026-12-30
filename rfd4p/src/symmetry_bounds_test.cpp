// Standalone bounds regression test for rfd4p/src/symmetry.h.
// Build:
//   g++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Irfd4p/src rfd4p/src/symmetry_bounds_test.cpp -o symmetry_bounds_test
#include "symmetry.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <class Ex>
bool throwsEx(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const Ex&) {
    return true;
  }
}

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL symmetry_bounds_test: %s\n", msg);
    return false;
  }
  return true;
}

}  // namespace

int main() {
  using namespace rfd4p::symmetry;
  bool ok = true;

  // 1. automorphismsCore / automorphisms: labels.size() < edges.size() must throw std::invalid_argument.
  ok &= check(throwsEx<std::invalid_argument>([] {
                (void)detail::automorphismsCore({0, 0}, {{0, 1, SINGLE}}, {}, 1000);
              }),
              "automorphismsCore short labels did not throw invalid_argument");
  ok &= check(throwsEx<std::invalid_argument>([] {
                (void)automorphisms({"C", "C"}, {{0, 1, SINGLE}, {1, 0, DOUBLE}}, {1.0}, 1000);
              }),
              "automorphisms short labels did not throw invalid_argument");
  ok &= check(throwsEx<std::invalid_argument>([] {
                (void)automorphisms({"C"}, {{0, 0, SINGLE}}, {}, 1000);
              }),
              "automorphisms short labels with n==1 did not throw invalid_argument");

  // 2. automorphismsCore / automorphisms: OOB edge endpoints must throw std::out_of_range.
  ok &= check(throwsEx<std::out_of_range>([] {
                (void)detail::automorphismsCore({0, 0}, {{-1, 0, SINGLE}}, {1.0}, 1000);
              }),
              "automorphismsCore negative u did not throw out_of_range");
  ok &= check(throwsEx<std::out_of_range>([] {
                (void)detail::automorphismsCore({0, 0}, {{0, 2, SINGLE}}, {1.0}, 1000);
              }),
              "automorphismsCore v >= n did not throw out_of_range");
  ok &= check(throwsEx<std::out_of_range>([] {
                (void)automorphisms({"C", "C"}, {{0, 99, SINGLE}}, {1.0}, 1000);
              }),
              "automorphisms OOB endpoint did not throw out_of_range");
  ok &= check(throwsEx<std::out_of_range>([] {
                (void)detail::automorphismsCore({0, 0, 3}, {{0, 1, SINGLE}}, {1.0}, 1000, 2);
              }),
              "automorphismsCore OOB knownNumClasses initCls did not throw out_of_range");

  // 3. Preserve valid automorphisms behavior (simple, multigraph, self-loop, NaN label).
  {
    const auto pSimple = automorphisms({"C", "C"}, {{0, 1, SINGLE}}, {1.0}, 1000);
    ok &= check(pSimple.size() == 2, "valid symmetric edge should have 2 automorphisms");

    const auto pMulti = automorphisms({"C", "C", "O", "O"},
                                      {{0, 1, SINGLE}, {0, 1, DOUBLE}, {0, 2, SINGLE}, {1, 3, SINGLE}},
                                      {1.0, 2.0, 1.0, 1.0}, 1000);
    ok &= check(pMulti.size() == 2, "valid multigraph should have 2 automorphisms");

    const auto pLoop = automorphisms({"C", "C"}, {{0, 0, SINGLE}, {1, 1, SINGLE}, {0, 1, DOUBLE}},
                                     {1.0, 1.0, 2.0}, 1000);
    ok &= check(pLoop.size() == 2, "valid self-loop graph should have 2 automorphisms");

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const auto pNan = automorphisms({"C", "C", "O", "O"},
                                    {{0, 1, SINGLE}, {0, 2, SINGLE}, {1, 3, SINGLE}},
                                    {qnan, 1.0, 1.0}, 1000);
    ok &= check(pNan.size() == 1, "NaN edge label graph should keep identity only");
  }

  // 4. heavyNeighbours: negative v.n, short v.element, and OOB bonds.
  {
    View v;
    v.n = -1;
    ok &= check(throwsEx<std::invalid_argument>([&] { (void)heavyNeighbours(v); }),
                "heavyNeighbours negative v.n did not throw invalid_argument");
  }
  {
    View v;
    v.n = 3;
    v.element = {"C", "C"};
    ok &= check(throwsEx<std::invalid_argument>([&] { (void)heavyNeighbours(v); }),
                "heavyNeighbours short v.element did not throw invalid_argument");
  }
  {
    View v;
    v.n = 2;
    v.element = {"C", "O"};
    v.bonds = {{-1, 0, SINGLE}};
    ok &= check(throwsEx<std::out_of_range>([&] { (void)heavyNeighbours(v); }),
                "heavyNeighbours negative bond endpoint did not throw out_of_range");
    v.bonds = {{0, 2, SINGLE}};
    ok &= check(throwsEx<std::out_of_range>([&] { (void)heavyNeighbours(v); }),
                "heavyNeighbours high bond endpoint did not throw out_of_range");
    v.bonds = {{0, 1, SINGLE}};
    const auto h = heavyNeighbours(v);
    ok &= check(h == std::vector<int>({1, 1}), "heavyNeighbours valid bond mismatch");
  }

  // 5. detail::bucketUnitBonds: negative v.n, OOB unitAtoms, OOB bonds.
  {
    View v;
    v.n = -2;
    detail::UnitPartition up;
    ok &= check(throwsEx<std::invalid_argument>([&] { detail::bucketUnitBonds(v, up); }),
                "bucketUnitBonds negative v.n did not throw invalid_argument");
  }
  {
    View v;
    v.n = 2;
    v.bonds = {{0, 2, SINGLE}};
    detail::UnitPartition up;
    up.unitOff = {0, 2};
    up.unitAtoms = {0, 1};
    ok &= check(throwsEx<std::out_of_range>([&] { detail::bucketUnitBonds(v, up); }),
                "bucketUnitBonds high bond endpoint did not throw out_of_range");
    v.bonds = {{-1, 1, SINGLE}};
    ok &= check(throwsEx<std::out_of_range>([&] { detail::bucketUnitBonds(v, up); }),
                "bucketUnitBonds negative bond endpoint did not throw out_of_range");
    v.bonds = {{0, 1, SINGLE}};
    up.unitAtoms = {0, 5};
    ok &= check(throwsEx<std::out_of_range>([&] { detail::bucketUnitBonds(v, up); }),
                "bucketUnitBonds OOB unitAtom did not throw out_of_range");
    up.unitAtoms = {0};
    up.unitOff = {0, 2};
    ok &= check(throwsEx<std::out_of_range>([&] { detail::bucketUnitBonds(v, up); }),
                "bucketUnitBonds past-end unitOff did not throw out_of_range");
    up.unitAtoms = {0, 1};
    up.unitOff = {-1, 1};
    ok &= check(throwsEx<std::out_of_range>([&] { detail::bucketUnitBonds(v, up); }),
                "bucketUnitBonds negative unitOff did not throw out_of_range");
    up.unitOff = {1, 0};
    ok &= check(throwsEx<std::out_of_range>([&] { detail::bucketUnitBonds(v, up); }),
                "bucketUnitBonds descending unitOff did not throw out_of_range");
    up.unitOff = {0, 2};
    up.unitAtoms = {0, 1};
    detail::bucketUnitBonds(v, up);
    ok &= check(up.unitBonds.size() == 1 && up.unitBonds[0].i == 0 && up.unitBonds[0].j == 1,
                "bucketUnitBonds valid case mismatch");
  }

  if (!ok) return 1;
  std::printf("PASS symmetry_bounds_test\n");
  return 0;
}
