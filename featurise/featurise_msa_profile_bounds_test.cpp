// Regression test for featurise.h MSA profile bounds:
//   1. proteinOnlyMsa dropping all extra unpaired rows (heap-buffer-overflow in accumProfBlockDual)
//   2. proteinOnlyMsa dropping paired rows shifting unpairedFrom / pairedRows
//   3. explicit unpairedFrom >= sequences without profileMsa
//   4. useFlatMsa + fastContig with empty/short profileDel8 and col0 > 0 (nullptr + offset UB/SEGV)
// Compile & run:
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -pthread -Ifeaturise featurise/featurise_msa_profile_bounds_test.cpp -o /tmp/featurise_msa_profile_bounds_test && /tmp/featurise_msa_profile_bounds_test
#include "featurise.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

int main() {
  using namespace lf;

  // Case 1: proteinOnlyMsa drops all extra rows (RNA-only unpaired row) so sequences shrinks from 2 to 1.
  // Before fix: unpairedFrom stayed 1 == sequences, causing heap-buffer-overflow in accumProfBlockDual.
  {
    FeaturiseOptions o;
    o.chainKinds = {"protein", "rna"};
    o.proteinOnlyMsa = true;
    // 4 MSA columns: cols 0..1 = protein AA, cols 2..3 = RNA AA (RNA 'A' is code 22).
    o.msa = {{(int8_t)MSA_GAP, (int8_t)MSA_GAP, 22, 22}};
    o.deletionMatrix = {{0, 0, 0, 0}};
    Batch b = featuriseProtein("AA:AA", o);
    assert(b.sequences == 1);
    assert(b.pairedRows == 0);
    for (int t : {0, 1}) {
      assert(std::fabs(b.profile[(size_t)t * RESTYPES + 0] - 1.0f) < 1e-6f);
      assert(std::fabs(b.deletionMean[t]) < 1e-6f);
    }
  }

  // Case 2: proteinOnlyMsa drops a paired RNA-only row (row 2 < unpairedFrom=3) while keeping
  // paired protein row 1 and unpaired protein row 3. unpairedFrom and b.pairedRows must remap from 3 to 2.
  {
    FeaturiseOptions o;
    o.chainKinds = {"protein", "rna"};
    o.proteinOnlyMsa = true;
    o.hasUnpairedFrom = true;
    o.unpairedFrom = 3;
    o.msa = {
        {7, 7, 22, 22},                                      // row 1: paired protein GLY (kept -> row 1)
        {(int8_t)MSA_GAP, (int8_t)MSA_GAP, 22, 22},          // row 2: paired RNA-only (dropped)
        {19, 19, (int8_t)MSA_GAP, (int8_t)MSA_GAP},          // row 3: unpaired protein VAL (kept -> row 2)
    };
    o.deletionMatrix = {{0, 0, 0, 0}, {0, 0, 0, 0}, {2, 2, 0, 0}};
    Batch b = featuriseProtein("AA:AA", o);
    assert(b.sequences == 3);
    assert(b.pairedRows == 2);
    // Profile is over unpaired rows only (new row 2 -> VAL=19, deletion=2).
    for (int t : {0, 1}) {
      assert(std::fabs(b.profile[(size_t)t * RESTYPES + 19] - 1.0f) < 1e-6f);
      assert(std::fabs(b.profile[(size_t)t * RESTYPES + 7]) < 1e-6f);
      assert(std::fabs(b.deletionMean[t] - 2.0f) < 1e-6f);
    }
  }

  // Case 3: caller explicitly sets unpairedFrom == sequences (all rows paired, 0 unpaired rows)
  // without profileMsa: must fall back safely to query row instead of reading past b.msa.
  {
    FeaturiseOptions o;
    o.hasUnpairedFrom = true;
    o.unpairedFrom = 2;
    o.msa = {{7, 7}};
    o.deletionMatrix = {{1, 1}};
    Batch b = featuriseProtein("AA", o);
    assert(b.sequences == 2);
    assert(b.pairedRows == 2);
    for (int t : {0, 1}) {
      assert(std::fabs(b.profile[(size_t)t * RESTYPES + 0] - 1.0f) < 1e-6f);
      assert(std::fabs(b.deletionMean[t]) < 1e-6f);
    }
  }

  // Case 4: useFlatMsa + fastContig profile with empty profileDel8 and col0 > 0.
  // Chain A (RNA, ownProfile=true under proteinOnlyMsa) occupies cols 0..1; Chain B (protein) starts at col0 = 2.
  // Before fix: pDel8 == nullptr -> pDel8 + col0 = (const uint8_t*)2 -> UB/SEGV inside accumProfBlockDual.
  {
    FeaturiseOptions o;
    o.chainKinds = {"rna", "protein"};
    o.msaCoversNucleic = true;
    o.proteinOnlyMsa = true;
    o.useFlatMsa = true;
    o.flatMsa.width = 4;
    o.flatMsa.rows = 1;
    const std::vector<int8_t> msaData = {22, 22, 0, 7};
    o.flatMsa.msa.assign(msaData.data(), msaData.data() + msaData.size());
    o.flatMsa.profileRows = 2;
    o.flatMsa.profileWidth = 4;
    const std::vector<int8_t> profData = {
        22, 22, 0, 0,
        22, 22, 0, 7,
    };
    o.flatMsa.profileMsa.assign(profData.data(), profData.data() + profData.size());
    o.flatMsa.profileDel8.clear();
    Batch b = featuriseProtein("AA:AA", o);
    assert(std::fabs(b.profile[2 * RESTYPES + 0] - 1.0f) < 1e-6f);
    assert(std::fabs(b.profile[3 * RESTYPES + 0] - 0.5f) < 1e-6f);
    assert(std::fabs(b.profile[3 * RESTYPES + 7] - 0.5f) < 1e-6f);
    assert(std::fabs(b.deletionMean[2]) < 1e-6f);
    assert(std::fabs(b.deletionMean[3]) < 1e-6f);

    // Also test the overflow branch (profRowHasOv non-empty) with empty profileDel8.
    o.flatMsa.profileDelOverflow = {{2, 300}};
    Batch bOv = featuriseProtein("AA:AA", o);
    assert(std::fabs(bOv.profile[2 * RESTYPES + 0] - 1.0f) < 1e-6f);
    assert(std::fabs(bOv.profile[3 * RESTYPES + 0] - 0.5f) < 1e-6f);
    assert(std::fabs(bOv.profile[3 * RESTYPES + 7] - 0.5f) < 1e-6f);
    assert(std::fabs(bOv.deletionMean[2]) < 1e-6f);
    assert(std::fabs(bOv.deletionMean[3]) < 1e-6f);

    // Case 5a: populated-then-cleared profileDel8 (data() != nullptr, empty() == true)
    // must still treat deletions as absent and stay safe on the fastContig path.
    const std::vector<uint8_t> delFull = {0, 0, 1, 2, 0, 0, 3, 4};
    o.flatMsa.profileDel8.assign(delFull.data(), delFull.data() + delFull.size());
    o.flatMsa.profileDel8.clear();
    o.flatMsa.profileDelOverflow.clear();
    Batch bCleared = featuriseProtein("AA:AA", o);
    assert(std::fabs(bCleared.profile[2 * RESTYPES + 0] - 1.0f) < 1e-6f);
    assert(std::fabs(bCleared.profile[3 * RESTYPES + 0] - 0.5f) < 1e-6f);
    assert(std::fabs(bCleared.profile[3 * RESTYPES + 7] - 0.5f) < 1e-6f);
    assert(std::fabs(bCleared.deletionMean[2]) < 1e-6f);
    assert(std::fabs(bCleared.deletionMean[3]) < 1e-6f);

    // Case 5b: truncated profileDel8 (1 row present out of profileRows=2) must fall back safely.
    const std::vector<uint8_t> delTrunc = {0, 0, 2, 4};
    o.flatMsa.profileDel8.assign(delTrunc.data(), delTrunc.data() + delTrunc.size());
    Batch bTrunc = featuriseProtein("AA:AA", o);
    assert(std::fabs(bTrunc.profile[2 * RESTYPES + 0] - 1.0f) < 1e-6f);
    assert(std::fabs(bTrunc.profile[3 * RESTYPES + 0] - 0.5f) < 1e-6f);
    assert(std::fabs(bTrunc.profile[3 * RESTYPES + 7] - 0.5f) < 1e-6f);
    assert(std::fabs(bTrunc.deletionMean[2] - 1.0f) < 1e-6f);
    assert(std::fabs(bTrunc.deletionMean[3] - 2.0f) < 1e-6f);
  }

  std::cout << "featurise_msa_profile_bounds_test: ok\n";
  return 0;
}
