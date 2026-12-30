// Regression tests for short pre-existing annotation OOB guards in rfd4p/featurise/conditions.h.
// Compile & run:
//   c++ -std=c++17 -O1 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES \
//     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
//     -fsanitize=undefined -fno-sanitize-recover=all -Ifeaturise \
//     rfd4p/featurise/conditions_short_annotation_test.cpp -o /tmp/cond_short && /tmp/cond_short
#include "conditions.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using namespace rfd4p::conditions;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

rfd4p::atoms::AtomArray makeTwoAtoms() {
  rfd4p::atoms::AtomArray a;
  a.site.n = 2;
  a.site.atomName = {"CA", "CA"};
  a.site.element = {"C", "C"};
  a.site.atomicNumber = {6, 6};
  a.site.resName = {"ALA", "GLY"};
  a.site.chainId = {"A", "A"};
  a.site.insCode = {"", ""};
  a.site.resId = {1, 2};
  a.site.authSeqId = {1, 2};
  a.site.charge = {0, 0};
  a.site.isPolymer = {1, 1};
  a.site.isAromatic = {0, 0};
  a.site.chainType = {rfd4p::tables::CT_POLYPEPTIDE_L, rfd4p::tables::CT_POLYPEPTIDE_L};
  a.site.x = {1.0, 2.0};
  a.site.y = {2.0, 3.0};
  a.site.z = {3.0, 4.0};
  a.ids.chainIid = {"A_1", "A_1"};
  a.ids.pnUnitIid = {"A_1", "A_1"};
  a.ids.moleculeIid = {0, 0};
  a.ids.moleculeEntity = {1, 1};
  a.tokenId = {0, 1};
  return a;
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
  // 1. separateCoordinateGroups() with short pre-existing condition_CoordinateGroup_1_atom must not read OOB.
  {
    std::vector<rfd4p::atoms::AtomArray> arrs = {makeTwoAtoms()};
    arrs[0].ann.ints["condition_CoordinateGroup_1_atom"] = {1};  // length 1 < n=2
    separateCoordinateGroups(arrs);
  }
#ifndef _WIN32
  // assertCoordinateGroups() with short groups/old must refuse cleanly (exit 1) instead of OOB read.
  {
    auto a = makeTwoAtoms();
    require(exitsNonZero([&] { assertCoordinateGroups(a, {0}, {-1, -1}); }),
            "assertCoordinateGroups short groups must exit non-zero cleanly");
    require(exitsNonZero([&] { assertCoordinateGroups(a, {-1, -1}, {-1}); }),
            "assertCoordinateGroups short old must exit non-zero cleanly");
  }
#endif
  std::printf("PASS separateCoordinateGroups & assertCoordinateGroups short-annotation guards\n");

  // 2. applyConditions() with short pre-existing annotations across C_CRD, C_CRDGRP, C_SEQ, C_IDX (+ pendingIndexGroups).
  {
    Entry all;
    all.select = "sel('A')";
    all.keys = 1;

    // C_CRD with short condition_coordinate_1_atom and short condition_CoordinateGroup_1_atom
    {
      auto a = makeTwoAtoms();
      a.ann.floats["condition_coordinate_1_atom"] = {1.0};
      a.ann.ints["condition_CoordinateGroup_1_atom"] = {0};
      applyConditions(a, {{"C_CRD", {{"true", {all}}}}}, {1, 2});
      require(a.ann.floats["condition_coordinate_1_atom"].size() == 6 &&
                  a.ann.ints["condition_CoordinateGroup_1_atom"] == std::vector<int>({0, 0}),
              "C_CRD reinitializes short coord and crdgrp vectors");
    }
    // C_CRDGRP with short condition_CoordinateGroup_1_atom
    {
      auto a = makeTwoAtoms();
      a.ann.ints["condition_CoordinateGroup_1_atom"] = {0};
      applyConditions(a, {{"C_CRDGRP", {{"1", {all}}}}}, {1, 2});
      require(a.ann.ints["condition_CoordinateGroup_1_atom"] == std::vector<int>({1, 1}),
              "C_CRDGRP reinitializes short vector");
    }
    // C_SEQ with short condition_sequence_1_residue
    {
      auto a = makeTwoAtoms();
      a.ann.strings["condition_sequence_1_residue"] = {"ALA"};
      applyConditions(a, {{"C_SEQ", {{"true", {all}}}}}, {1, 2});
      require(a.ann.strings["condition_sequence_1_residue"] == std::vector<std::string>({"ALA", "GLY"}),
              "C_SEQ reinitializes short vector");
    }
    // C_IDX (false + group) with short condition_index_1_residue and short condition_index-group_1_token
    {
      auto a = makeTwoAtoms();
      a.ann.ints["condition_index_1_residue"] = {1};
      a.ann.ints["condition_index-group_1_token"] = {0};
      Entry unidx = all;
      unidx.hasGroup = true;
      unidx.group = "g1";
      applyConditions(a, {{"C_IDX", {{"false", {unidx}}}}}, {1, 2});
      require(a.ann.ints["condition_index_1_residue"] == std::vector<int>({0, 0}) &&
                  a.ann.ints["condition_index-group_1_token"].size() == 2,
              "C_IDX reinitializes short index & index-group vectors");
    }
  }
  std::printf("PASS applyConditions short-annotation guards\n");
  return 0;
}
