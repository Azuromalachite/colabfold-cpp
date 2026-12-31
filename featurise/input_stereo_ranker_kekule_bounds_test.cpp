// Standalone ASan/UBSan regression test for CipRanker and kekuliseAromatic bounds guards in featurise/input_stereo.h:
//   1. CipRanker constructor: mismatched mass, bonds, duplicateZ2 lengths and out-of-range neighbour atom indices.
//   2. CipRanker::order(): negative and out-of-range centre index.
//   3. kekuliseAromatic(): mismatched charge length and negative bond order.
//   4. Valid CipRanker and kekuliseAromatic controls succeed cleanly.
//
// Compile & run:
//   g++ -std=c++20 -O0 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/input_stereo_ranker_kekule_bounds_test.cpp -o /tmp/is_rk_bounds && /tmp/is_rk_bounds
#include "chem.h"
#include "input_stereo.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using lf::input::CipRanker;
using Neigh = CipRanker::Neighbour;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Ex, class Fn>
void expectThrowsContaining(Fn&& fn, const char* needle, const char* label) {
  try {
    fn();
  } catch (const Ex& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return;
    std::fprintf(stderr, "FAIL (%s): unexpected message: %s\n", label, e.what());
    std::exit(1);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (%s): wrong exception type: %s\n", label, e.what());
    std::exit(1);
  }
  std::fprintf(stderr, "FAIL (%s): expected exception containing '%s'\n", label, needle);
  std::exit(1);
}

}  // namespace

int main() {
  // 1. CipRanker constructor validation.
  {
    expectThrowsContaining<std::invalid_argument>(
        [] {
          CipRanker r({6, 8, 7}, {0}, {{{1, 1}, {2, 1}}, {{0, 1}}, {{0, 1}}});
          (void)r;
        },
        "mass length", "CipRanker short mass");

    expectThrowsContaining<std::invalid_argument>(
        [] {
          CipRanker r({6, 8, 7}, {0, 0, 0}, {{{1, 1}, {2, 1}}});
          (void)r;
        },
        "bonds length", "CipRanker short bonds");

    expectThrowsContaining<std::invalid_argument>(
        [] {
          CipRanker r({6, 8, 7}, {0, 0, 0}, {{{1, 1}, {2, 1}}, {{0, 1}}, {{0, 1}}}, {12});
          (void)r;
        },
        "duplicateZ2 length", "CipRanker short duplicateZ2");

    expectThrowsContaining<std::out_of_range>(
        [] {
          CipRanker r({6, 8}, {0, 0}, {{{-1, 1}}, {{0, 1}}});
          (void)r;
        },
        "neighbour atom index", "CipRanker negative neighbour");

    expectThrowsContaining<std::out_of_range>(
        [] {
          CipRanker r({6, 8}, {0, 0}, {{{5, 1}}, {{0, 1}}});
          (void)r;
        },
        "neighbour atom index", "CipRanker OOB neighbour");
  }

  // 2. CipRanker::order() centre bounds.
  {
    CipRanker r({6, 9, 8, 7, 1}, {0, 0, 0, 0, 1},
                {{{1, 1}, {2, 1}, {3, 1}, {4, 1}}, {{0, 1}}, {{0, 1}}, {{0, 1}}, {{0, 1}}});
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)r.order(-1, {1, 2, 3, 4}); },
        "centre atom index", "CipRanker::order negative centre");
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)r.order(5, {1, 2, 3, 4}); },
        "centre atom index", "CipRanker::order OOB centre");

    // Valid order: F(9) > O(8) > N(7) > H(1).
    const auto ranked = r.order(0, {4, 3, 2, 1});
    require(ranked == std::vector<int>({1, 2, 3, 4}), "valid CipRanker::order ranking");
  }

  // 3. kekuliseAromatic() charge length and negative bond order validation.
  {
    std::vector<int> z(6, 6);
    std::vector<int> shortCharge(2, 0);
    std::vector<std::array<int, 3>> ring = {
        {0, 1, 0}, {1, 2, 0}, {2, 3, 0}, {3, 4, 0}, {4, 5, 0}, {5, 0, 0},
    };
    expectThrowsContaining<std::invalid_argument>(
        [&] { lf::input::kekuliseAromatic(z, shortCharge, ring); },
        "charge length", "kekuliseAromatic short charge");

    // Negative bond order previously subtracted from valence and could mask overvalent carbons.
    std::vector<int> charge(6, 0);
    std::vector<std::array<int, 3>> negBond = ring;
    negBond.push_back({0, 3, -2});
    expectThrowsContaining<std::invalid_argument>(
        [&] { lf::input::kekuliseAromatic(z, charge, negBond); },
        "negative bond order", "kekuliseAromatic negative bond order");

    // Valid benzene ring still kekulises cleanly.
    std::vector<int> dupZ2;
    lf::input::kekuliseAromatic(z, charge, ring, &dupZ2);
    int doubles = 0;
    for (const auto& b : ring) doubles += b[2] == 2;
    require(doubles == 3 && dupZ2.size() == 6 && dupZ2[0] == 12, "valid benzene kekulisation");
  }

  std::printf("PASS input_stereo_ranker_kekule_bounds_test\n");
  return 0;
}
