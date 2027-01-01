// Standalone pure-CPU regression test for bounds and overflow guards in rfd4p/featurise/atoms.h:
//   - computeTokenPathLengths (length mismatch, negative indices, cutoff range, maxNode == INT_MAX)
//   - defaultIndexGroups (moleculeIid.size() < a.n())
//   - bondFlankingResidues (prevRes/nextRes bounds, residue atom span bounds, short site columns)
//   - materializeInternalCoords (pre-existing annotation sizes < n / < 3*n, n > SIZE_MAX/3, short x/y/z)
#include "atoms.h"

#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using rfd4p::atoms::AtomArray;
using rfd4p::atoms::PipelineRng;

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

void expectThrowExact(const char* label, const std::string& expected, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()) == expected) return;
    std::cerr << "FAIL (" << label << "): expected exact message '" << expected
              << "', got '" << e.what() << "'\n";
    ++gFails;
    return;
  } catch (const std::exception& e) {
    std::cerr << "FAIL (" << label << "): unexpected exception type with message '" << e.what() << "'\n";
    ++gFails;
    return;
  }
  std::cerr << "FAIL (" << label << "): did not throw (expected '" << expected << "')\n";
  ++gFails;
}

AtomArray makeTwoAla() {
  AtomArray a;
  a.site.n = 4;
  a.site.resName = {"ALA", "ALA", "ALA", "ALA"};
  a.site.atomName = {"N", "C", "N", "C"};
  a.site.chainType.assign(4, rfd4p::tables::CT_POLYPEPTIDE_L);
  a.site.x = {0.0, 1.0, 2.0, 3.0};
  a.site.y = {0.0, 0.0, 0.0, 0.0};
  a.site.z = {0.0, 0.0, 0.0, 0.0};
  a.ids.moleculeIid = {0, 0, 1, 1};
  return a;
}

void testComputeTokenPathLengths() {
  expectThrowExact("computeTokenPathLengths tok1/tok2 length mismatch",
                   "computeTokenPathLengths: tok1 and tok2 length mismatch", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({0, 1}, {1}, {0, 1}, 8);
                   });

  expectThrowExact("computeTokenPathLengths tok1/tok2 mismatch with empty sources",
                   "computeTokenPathLengths: tok1 and tok2 length mismatch", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({0}, {}, {}, 8);
                   });

  expectThrowExact("computeTokenPathLengths negative index in tok1",
                   "computeTokenPathLengths: negative token index in tok1", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({-1}, {0}, {0}, 8);
                   });

  expectThrowExact("computeTokenPathLengths negative index in tok2",
                   "computeTokenPathLengths: negative token index in tok2", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({0}, {-1}, {0}, 8);
                   });

  expectThrowExact("computeTokenPathLengths negative index in sources",
                   "computeTokenPathLengths: negative token index in sources", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({0}, {1}, {-1, 0}, 8);
                   });

  expectThrowExact("computeTokenPathLengths INT_MIN in sources",
                   "computeTokenPathLengths: negative token index in sources", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({}, {}, {INT_MIN}, 8);
                   });

  expectThrowExact("computeTokenPathLengths cutoff < 0",
                   "computeTokenPathLengths: cutoff out of range [0, INT16_MAX - 1]", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({0}, {1}, {0, 1}, -1);
                   });

  expectThrowExact("computeTokenPathLengths cutoff == INT16_MAX",
                   "computeTokenPathLengths: cutoff out of range [0, INT16_MAX - 1]", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({0}, {1}, {0, 1}, INT16_MAX);
                   });

  expectThrowExact("computeTokenPathLengths cutoff == INT_MAX",
                   "computeTokenPathLengths: cutoff out of range [0, INT16_MAX - 1]", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({0}, {1}, {0, 1}, INT_MAX);
                   });

  expectThrowExact("computeTokenPathLengths maxNode == INT_MAX in tok1",
                   "computeTokenPathLengths: token index INT_MAX overflows node count", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({INT_MAX}, {0}, {0}, 8);
                   });

  expectThrowExact("computeTokenPathLengths maxNode == INT_MAX in sources",
                   "computeTokenPathLengths: token index INT_MAX overflows node count", [&] {
                     (void)rfd4p::atoms::computeTokenPathLengths({0}, {1}, {0, INT_MAX}, 8);
                   });

  // Positive controls: cutoff=0, cutoff=2, and cutoff=INT16_MAX-1 (32766 -> farVal=32767)
  {
    const auto d0 = rfd4p::atoms::computeTokenPathLengths({0, 1}, {1, 2}, {0, 2}, 0);
    check(d0 == std::vector<int16_t>({0, 1, 1, 0}),
          "computeTokenPathLengths cutoff=0 marks connected pair with farVal=1");

    const auto d2 = rfd4p::atoms::computeTokenPathLengths({0, 1, 2}, {1, 2, 3}, {0, 2, 3, 4}, 2);
    check(d2.size() == 16 && d2[0 * 4 + 1] == 2 && d2[0 * 4 + 2] == 3 && d2[0 * 4 + 3] == 0,
          "computeTokenPathLengths computes exact shortest paths, cutoff+1, and 0 for disconnected");

    const auto dMax = rfd4p::atoms::computeTokenPathLengths({0, 1}, {1, 2}, {0, 2}, INT16_MAX - 1);
    check(dMax == std::vector<int16_t>({0, 2, 2, 0}),
          "computeTokenPathLengths accepts cutoff == INT16_MAX - 1 without truncation");
  }
}

void testDefaultIndexGroups() {
  AtomArray a = makeTwoAla();
  a.ids.moleculeIid = {0, 0};  // shorter than n == 4
  expectThrowExact("defaultIndexGroups short moleculeIid",
                   "defaultIndexGroups: moleculeIid shorter than atom count", [&] {
                     (void)rfd4p::atoms::defaultIndexGroups(a);
                   });

  a.ids.moleculeIid.clear();
  expectThrowExact("defaultIndexGroups empty moleculeIid with n > 0",
                   "defaultIndexGroups: moleculeIid shorter than atom count", [&] {
                     (void)rfd4p::atoms::defaultIndexGroups(a);
                   });

  // Positive control (including trailing element > n ignored safely)
  a.ids.moleculeIid = {10, 10, 20, 20, 99};
  a.ann.ints["condition_index_1_residue"] = {1, 1, 0, 0};
  const auto grp = rfd4p::atoms::defaultIndexGroups(a);
  check(grp == std::vector<int>({0, 0, 2, 2}),
        "defaultIndexGroups assigns dense molecule groups then unindexed run groups");
}

void testBondFlankingResidues() {
  AtomArray a = makeTwoAla();
  const std::vector<int> bounds = {0, 2, 4};

  expectThrowExact("bondFlankingResidues bounds too short",
                   "bondFlankingResidues: residue index out of bounds", [&] {
                     rfd4p::atoms::bondFlankingResidues(a, 0, 0, {0});
                   });

  expectThrowExact("bondFlankingResidues negative prevRes",
                   "bondFlankingResidues: residue index out of bounds", [&] {
                     rfd4p::atoms::bondFlankingResidues(a, -1, 1, bounds);
                   });

  expectThrowExact("bondFlankingResidues negative nextRes",
                   "bondFlankingResidues: residue index out of bounds", [&] {
                     rfd4p::atoms::bondFlankingResidues(a, 0, -1, bounds);
                   });

  expectThrowExact("bondFlankingResidues prevRes + 1 >= bounds.size()",
                   "bondFlankingResidues: residue index out of bounds", [&] {
                     rfd4p::atoms::bondFlankingResidues(a, 2, 1, bounds);
                   });

  expectThrowExact("bondFlankingResidues nextRes + 1 >= bounds.size()",
                   "bondFlankingResidues: residue index out of bounds", [&] {
                     rfd4p::atoms::bondFlankingResidues(a, 0, 2, bounds);
                   });

  expectThrowExact("bondFlankingResidues negative span start",
                   "bondFlankingResidues: residue atom span out of bounds", [&] {
                     rfd4p::atoms::bondFlankingResidues(a, 0, 1, {-1, 2, 4});
                   });

  expectThrowExact("bondFlankingResidues empty span ePrev == sPrev",
                   "bondFlankingResidues: residue atom span out of bounds", [&] {
                     rfd4p::atoms::bondFlankingResidues(a, 0, 1, {2, 2, 4});
                   });

  expectThrowExact("bondFlankingResidues inverted span eNext < sNext",
                   "bondFlankingResidues: residue atom span out of bounds", [&] {
                     rfd4p::atoms::bondFlankingResidues(a, 0, 1, {0, 2, 1});
                   });

  expectThrowExact("bondFlankingResidues span past n",
                   "bondFlankingResidues: residue atom span out of bounds", [&] {
                     rfd4p::atoms::bondFlankingResidues(a, 0, 1, {0, 2, 5});
                   });

  {
    AtomArray badSite = a;
    badSite.site.atomName.pop_back();
    expectThrowExact("bondFlankingResidues short site columns",
                     "bondFlankingResidues: site columns shorter than atom count", [&] {
                       rfd4p::atoms::bondFlankingResidues(badSite, 0, 1, bounds);
                     });
  }

  // Positive control: links residue 0 C (atom 1) to residue 1 N (atom 2) once without duplicating.
  rfd4p::atoms::bondFlankingResidues(a, 0, 1, bounds);
  rfd4p::atoms::bondFlankingResidues(a, 0, 1, bounds);
  check(a.bonds.size() == 1 && a.bonds[0].u == 1 && a.bonds[0].v == 2 &&
            a.bonds[0].type == rfd4p::tables::BT_SINGLE,
        "bondFlankingResidues adds single C-N bond without duplication");
}

void testMaterializeInternalCoords() {
  PipelineRng prng(42);

  {
    AtomArray a = makeTwoAla();
    a.ann.ints["condition_CoordinateGroup_1_atom"] = {1, 1};  // < n (4)
    expectThrowExact("materializeInternalCoords short CoordinateGroup",
                     "materializeInternalCoords: condition_CoordinateGroup_1_atom shorter than atom count", [&] {
                       rfd4p::atoms::materializeInternalCoords(a, prng);
                     });
  }

  {
    AtomArray a = makeTwoAla();
    a.ann.ints["condition_CoordinateGroup_1_atom"] = {1, 1, -1, -1};
    a.ann.floats["condition_InternalCoordinate_1_atom"] = {NAN, NAN, NAN};  // < 3 * n (12)
    expectThrowExact("materializeInternalCoords short InternalCoordinate",
                     "materializeInternalCoords: condition_InternalCoordinate_1_atom shorter than 3 * atom count", [&] {
                       rfd4p::atoms::materializeInternalCoords(a, prng);
                     });
  }

  {
    AtomArray huge;
    huge.site.n = SIZE_MAX / 3 + 1;
    expectThrowExact("materializeInternalCoords n > SIZE_MAX / 3",
                     "materializeInternalCoords: atom count overflows coordinate buffer", [&] {
                       rfd4p::atoms::materializeInternalCoords(huge, prng);
                     });
  }

  {
    AtomArray a = makeTwoAla();
    a.ann.ints["condition_CoordinateGroup_1_atom"] = {1, 1, -1, -1};
    a.site.z.resize(1);  // shorter than n
    expectThrowExact("materializeInternalCoords short live coordinates",
                     "materializeInternalCoords: live coordinate columns shorter than atom count", [&] {
                       rfd4p::atoms::materializeInternalCoords(a, prng);
                     });
  }

  // Positive control: identity rotation centres group 1 ({0,0,0}, {1,0,0}) to ({-0.5,0,0}, {0.5,0,0}).
  {
    AtomArray a = makeTwoAla();
    a.ann.ints["condition_CoordinateGroup_1_atom"] = {1, 1, -1, -1};
    const std::map<int, std::array<std::array<double, 3>, 3>> rots = {
        {1, {{{{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}, {{0.0, 0.0, 1.0}}}}}};
    rfd4p::atoms::materializeInternalCoords(a, prng, rots);
    const auto& ic = a.ann.floats.at("condition_InternalCoordinate_1_atom");
    check(ic.size() == 12 && std::fabs(ic[0] - (-0.5)) < 1e-12 && std::fabs(ic[3] - 0.5) < 1e-12 &&
              std::isnan(ic[6]),
          "materializeInternalCoords materializes centred coordinates for group 1 and leaves -1 NaN");
  }
}

}  // namespace

int main() {
  testComputeTokenPathLengths();
  testDefaultIndexGroups();
  testBondFlankingResidues();
  testMaterializeInternalCoords();

  if (gFails != 0) {
    std::cerr << "atoms_pathlen_and_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "atoms_pathlen_and_bounds_test PASSED\n";
  return 0;
}
