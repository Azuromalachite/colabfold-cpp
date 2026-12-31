// Standalone regression test for bounds guards in rfd4p/featurise/selection.h:
//   1. has_bonds(): out-of-range bond endpoints throw Error instead of OOB write.
//   2. has_nan_coord(): truncated site x/y/z coordinate columns throw Error instead of OOB read.
//   3. apply_and_spread('chain', ...): missing/truncated chainIid and site.chainId throw Error.
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer \
//     -Irfd4p/featurise rfd4p/featurise/selection_bounds_test.cpp -o /tmp/selection_bounds_test && \
//     /tmp/selection_bounds_test
#include "selection.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace rfd4p::selection::query;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Fn>
void expectQueryError(Fn&& fn, const char* needle, const char* msg) {
  try {
    fn();
  } catch (const Error& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return;
    std::cerr << "FAIL: " << msg << " (unexpected message: " << e.what() << ")\n";
    std::exit(1);
  }
  require(false, msg);
}

rfd4p::atoms::AtomArray makeBaseArray() {
  rfd4p::atoms::AtomArray a;
  a.site.n = 3;
  a.site.atomName = {"N", "CA", "C"};
  a.site.element = {"N", "C", "C"};
  a.site.atomicNumber = {7, 6, 6};
  a.site.resName = {"ALA", "ALA", "ALA"};
  a.site.chainId = {"A", "A", "B"};
  a.site.insCode = {"", "", ""};
  a.site.resId = {1, 1, 2};
  a.site.authSeqId = {1, 1, 2};
  a.site.charge = {0, 0, 0};
  a.site.isPolymer = {1, 1, 1};
  a.site.isAromatic = {0, 0, 0};
  a.site.chainType = {rfd4p::tables::CT_POLYPEPTIDE_L, rfd4p::tables::CT_POLYPEPTIDE_L,
                      rfd4p::tables::CT_POLYPEPTIDE_L};
  a.site.x = {0.0, 1.0, 2.0};
  a.site.y = {0.0, 0.0, 0.0};
  a.site.z = {0.0, 0.0, 0.0};
  a.site.occupancy = {1.0, 1.0, 1.0};
  a.ids.chainIid = {"A_1", "A_1", "B_1"};
  a.ids.moleculeId = {0, 0, 1};
  a.ids.moleculeIid = {0, 0, 1};
  a.tokenId = {0, 0, 1};
  return a;
}

std::vector<uint8_t> evalMask(const rfd4p::atoms::AtomArray& a, const std::string& expr) {
  const Node tree = Parser(expr).parse();
  return detail::ensureBoolMove(detail::evaluateFast(tree, a), a.n());
}

}  // namespace

int main() {
  // 1. has_bonds(): valid baseline + OOB endpoint rejection.
  {
    auto a = makeBaseArray();
    a.bonds = {{0, 1, 1}};
    const auto m = evalMask(a, "has_bonds()");
    require(m == std::vector<uint8_t>({1, 1, 0}), "has_bonds valid baseline");

    a.bonds = {{-1, 0, 1}};
    expectQueryError([&] { (void)evalMask(a, "has_bonds()"); }, "bond endpoint out of range",
                     "has_bonds must reject negative bond.u");

    a.bonds = {{0, -1, 1}};
    expectQueryError([&] { (void)evalMask(a, "has_bonds()"); }, "bond endpoint out of range",
                     "has_bonds must reject negative bond.v");

    a.bonds = {{3, 0, 1}};
    expectQueryError([&] { (void)evalMask(a, "has_bonds()"); }, "bond endpoint out of range",
                     "has_bonds must reject bond.u >= n");

    a.bonds = {{0, 3, 1}};
    expectQueryError([&] { (void)evalMask(a, "has_bonds()"); }, "bond endpoint out of range",
                     "has_bonds must reject bond.v >= n");
  }

  // 2. has_nan_coord(): valid baseline + truncated coordinate column rejection.
  {
    auto a = makeBaseArray();
    a.site.y[1] = NAN;
    const auto m = evalMask(a, "has_nan_coord()");
    require(m == std::vector<uint8_t>({0, 1, 0}), "has_nan_coord valid baseline");

    {
      auto bad = makeBaseArray();
      bad.site.x.pop_back();
      expectQueryError([&] { (void)evalMask(bad, "has_nan_coord()"); },
                       "coordinate columns do not match AtomArray length",
                       "has_nan_coord must reject truncated x column");
    }
    {
      auto bad = makeBaseArray();
      bad.site.y.clear();
      expectQueryError([&] { (void)evalMask(bad, "has_nan_coord()"); },
                       "coordinate columns do not match AtomArray length",
                       "has_nan_coord must reject empty y column");
    }
    {
      auto bad = makeBaseArray();
      bad.site.z.pop_back();
      expectQueryError([&] { (void)evalMask(bad, "has_nan_coord()"); },
                       "coordinate columns do not match AtomArray length",
                       "has_nan_coord must reject truncated z column");
    }
  }

  // 3. apply_and_spread('chain', ...): valid chainIid/chainId baselines + missing chainId rejection.
  {
    auto a = makeBaseArray();
    const auto mIid = evalMask(a, "apply_and_spread('chain', res_id, 'max') == 2");
    require(mIid == std::vector<uint8_t>({0, 0, 1}), "apply_and_spread chain via chainIid baseline");

    a.ids.chainIid.clear();
    const auto mCid = evalMask(a, "apply_and_spread('chain', res_id, 'max') == 2");
    require(mCid == std::vector<uint8_t>({0, 0, 1}), "apply_and_spread chain fallback to chainId baseline");

    a.site.chainId.pop_back();
    expectQueryError([&] { (void)evalMask(a, "apply_and_spread('chain', res_id, 'max') == 2"); },
                     "no chain_id annotation",
                     "apply_and_spread('chain', ...) must reject truncated fallback chainId");

    a.site.chainId.clear();
    expectQueryError([&] { (void)evalMask(a, "apply_and_spread('chain', res_id, 'max') == 2"); },
                     "no chain_id annotation",
                     "apply_and_spread('chain', ...) must reject empty fallback chainId");
  }

  std::puts("selection_bounds_test: PASS");
  return 0;
}
