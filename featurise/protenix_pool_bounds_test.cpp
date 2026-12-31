// Standalone ASan/UBSan regression test for featurise/protenix_pool.h:
//   1. protenixMsaDnaUnknown validates T >= 0, R >= 0, isDna/residueOfToken >= T, and R <= msa.size() / T.
//   2. applyProtenixMsa validates b.tokens >= 0 and parallel Batch arrays, and avoids signed 32-bit
//      overflow on residueIndex[t] == INT_MIN and asymId[t] == INT_MIN.
//   3. Positive controls verify DNA unknown remapping (30 -> 31) and standard Protenix MSA application.
#include "protenix_pool.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

lf::Batch makeProteinBatch(int T) {
  lf::Batch b;
  b.tokens = T;
  b.sequences = 1;
  b.seqMask.assign((size_t)T, 1.0f);
  b.asymId.assign((size_t)T, 1);
  b.residueIndex.resize((size_t)T);
  b.residueOfToken.resize((size_t)T);
  for (int t = 0; t < T; ++t) {
    b.residueIndex[(size_t)t] = t + 1;
    b.residueOfToken[(size_t)t] = t;
  }
  b.msa.assign((size_t)T, 0);
  b.deletionMatrix.assign((size_t)T, 0);
  b.msaMask.assign((size_t)T, 1);
  b.profile.assign((size_t)T * lf::RESTYPES, 0.0f);
  b.deletionMean.assign((size_t)T, 0.0f);
  return b;
}

}  // namespace

int main() {
  using namespace lf;

  // 1. protenixMsaDnaUnknown bounds validation.
  {
    Batch bNegT;
    bNegT.tokens = -1;
    bNegT.sequences = 1;
    require(throwsRuntime([&] { protenixMsaDnaUnknown(bNegT); }),
            "protenixMsaDnaUnknown rejects negative tokens");

    Batch bNegR;
    bNegR.tokens = 2;
    bNegR.sequences = -2;
    require(throwsRuntime([&] { protenixMsaDnaUnknown(bNegR); }),
            "protenixMsaDnaUnknown rejects negative sequences");

    Batch bShortDna;
    bShortDna.tokens = 4;
    bShortDna.sequences = 1;
    bShortDna.isDna = {1, 1};
    bShortDna.residueOfToken = {0, 1, 2, 3};
    bShortDna.msa = {30, 30, 30, 30};
    require(throwsRuntime([&] { protenixMsaDnaUnknown(bShortDna); }),
            "protenixMsaDnaUnknown rejects short isDna");

    Batch bShortRes;
    bShortRes.tokens = 4;
    bShortRes.sequences = 1;
    bShortRes.isDna = {1, 1, 1, 1};
    bShortRes.residueOfToken = {0, 1};
    bShortRes.msa = {30, 30, 30, 30};
    require(throwsRuntime([&] { protenixMsaDnaUnknown(bShortRes); }),
            "protenixMsaDnaUnknown rejects short residueOfToken");

    Batch bShortMsa;
    bShortMsa.tokens = 4;
    bShortMsa.sequences = 3;
    bShortMsa.isDna = {1, 1, 1, 1};
    bShortMsa.residueOfToken = {0, 1, 2, 3};
    bShortMsa.msa.assign(8, 30);  // 2 rows instead of 3
    require(throwsRuntime([&] { protenixMsaDnaUnknown(bShortMsa); }),
            "protenixMsaDnaUnknown rejects msa smaller than sequences * tokens");

    // Prepack case (empty msa) remains a safe no-op for valid non-negative dimensions.
    Batch bPrepack;
    bPrepack.tokens = 4;
    bPrepack.sequences = 2;
    protenixMsaDnaUnknown(bPrepack);

    // Positive control: DNA polymer columns remap 30 -> 31, non-DNA and free ligand stay 30.
    Batch bOk;
    bOk.tokens = 3;
    bOk.sequences = 2;
    bOk.isDna = {1, 1, 0};
    bOk.residueOfToken = {0, -1, 1};  // token 1 is free DN ligand (residueOfToken < 0)
    bOk.msa = {30, 30, 30, 30, 30, 30};
    protenixMsaDnaUnknown(bOk);
    require(bOk.msa[0] == 31 && bOk.msa[3] == 31, "DNA polymer column remapped 30 -> 31");
    require(bOk.msa[1] == 30 && bOk.msa[4] == 30, "free DN ligand stays 30");
    require(bOk.msa[2] == 30 && bOk.msa[5] == 30, "non-DNA column stays 30");
  }

  // 2. applyProtenixMsa bounds validation.
  const std::vector<PxChain> protChains = {
      {"ACDEFG", "protein", "", ">q\nACDEFG\n>h1\nWCDEFG\n"},
  };
  {
    Batch bNeg = makeProteinBatch(6);
    bNeg.tokens = -1;
    require(throwsRuntime([&] { (void)applyProtenixMsa(bNeg, protChains); }),
            "applyProtenixMsa rejects negative tokens");

    Batch bShortMask = makeProteinBatch(6);
    bShortMask.seqMask.pop_back();
    require(throwsRuntime([&] { (void)applyProtenixMsa(bShortMask, protChains); }),
            "applyProtenixMsa rejects short seqMask");

    Batch bShortAsym = makeProteinBatch(6);
    bShortAsym.asymId.pop_back();
    require(throwsRuntime([&] { (void)applyProtenixMsa(bShortAsym, protChains); }),
            "applyProtenixMsa rejects short asymId");

    Batch bShortResIdx = makeProteinBatch(6);
    bShortResIdx.residueIndex.pop_back();
    require(throwsRuntime([&] { (void)applyProtenixMsa(bShortResIdx, protChains); }),
            "applyProtenixMsa rejects short residueIndex");

    Batch bShortMsa = makeProteinBatch(6);
    bShortMsa.msa.pop_back();
    require(throwsRuntime([&] { (void)applyProtenixMsa(bShortMsa, protChains); }),
            "applyProtenixMsa rejects short msa");
  }

  // 3. applyProtenixMsa with INT_MIN residueIndex and INT_MIN asymId (no signed overflow UB).
  {
    Batch b = makeProteinBatch(7);
    b.residueIndex[0] = INT_MIN;  // triggers residueIndex[t] - 1 overflow without widening
    b.asymId[6] = INT_MIN;        // triggers asym - 1 overflow without widening
    b.residueOfToken[6] = -1;
    b.msa = {0, 4, 3, 6, 13, 7, 20};
    const bool applied = applyProtenixMsa(b, protChains);
    require(applied, "applyProtenixMsa succeeds with INT_MIN residueIndex and asymId");
    // Row 0 = paired query (maxP=1), Row 1 = unpaired query, Row 2 = unpaired homolog h1.
    require(b.sequences == 3 && b.pairedRows == 1, "3 MSA rows built (1 paired + 2 unpaired)");
    // Token 0 has col=-1 (skipped from MSA scatter -> stays gap on homolog row 2).
    require(b.msa[2 * 7 + 0] == MSA_GAP, "INT_MIN residueIndex token stays gap on homolog row");
    // Token 1 maps to col 1 ('C' == 4) on homolog row 2.
    require(b.msa[2 * 7 + 1] == 4, "valid token 1 copies homolog residue");
    // Token 6 (non-protein asymId == INT_MIN) reads its query (20) on all rows.
    require(b.msa[1 * 7 + 6] == 20 && b.msa[2 * 7 + 6] == 20,
            "INT_MIN asymId non-protein token reads query on non-query rows");
  }

  // 4. Positive control: normal protein batch aligns all 6 positions cleanly.
  {
    Batch b = makeProteinBatch(6);
    b.msa = {0, 4, 3, 6, 13, 7};
    const bool applied = applyProtenixMsa(b, protChains);
    require(applied && b.sequences == 3 && b.pairedRows == 1,
            "positive control applies 3 rows (1 paired + 2 unpaired)");
    require(b.msa[2 * 6 + 0] == 17 && b.msa[2 * 6 + 1] == 4,
            "homolog row carries W (17) at col 0 and C (4) at col 1");
  }

  std::printf("PASS protenix_pool_bounds_test\n");
  return 0;
}
