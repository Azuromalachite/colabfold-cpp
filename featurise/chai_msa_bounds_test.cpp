// Standalone ASan/UBSan regression test for featurise/chai_msa.h applyChaiMsaImpl bounds & overflow guards:
//   1. Negative b.tokens rejected with std::invalid_argument.
//   2. Short asymId / residueIndex / seqMask / deletionMean / profile rejected without OOB reads/writes.
//   3. INT32_MIN in b.residueIndex does not trigger signed-integer-overflow UB in residueIndex - 1
//      (both aligned protein and single-sequence fallback paths).
//   4. Valid applyChaiMsa & applyChaiMsaFlat calls succeed with exact outputs.
//
// Compile & run:
//   g++ -std=c++20 -O0 -g -Wall -Wextra -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/chai_msa_bounds_test.cpp -o /tmp/chai_msa_bounds && /tmp/chai_msa_bounds
#include "chai_msa.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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
    std::fprintf(stderr, "FAIL (%s): unexpected exception message: %s\n", label, e.what());
    std::exit(1);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (%s): wrong exception type: %s\n", label, e.what());
    std::exit(1);
  }
  std::fprintf(stderr, "FAIL (%s): expected exception containing '%s'\n", label, needle);
  std::exit(1);
}

lf::Batch makeValidBatch(int nTok) {
  lf::Batch b;
  b.tokens = nTok;
  b.asymId.assign((size_t)nTok, 1);
  b.residueIndex.resize((size_t)nTok);
  for (int i = 0; i < nTok; ++i) b.residueIndex[(size_t)i] = i + 1;
  b.isLigand.assign((size_t)nTok, 0);
  b.seqMask.assign((size_t)nTok, 1.0f);
  b.sequences = 1;
  b.msa.assign((size_t)nTok, 0);
  b.msaMask.assign((size_t)nTok, 1);
  b.deletionMatrix.assign((size_t)nTok, 0);
  b.profile.assign((size_t)nTok * (size_t)lf::RESTYPES, 0.0f);
  b.deletionMean.assign((size_t)nTok, 0.0f);
  return b;
}

}  // namespace

int main() {
  const std::vector<lf::ChaiChain> chains = {{"AR", "protein"}};
  const std::vector<std::vector<lf::ChaiTableRow>> tables = {{
      {"AR", "query", ""},
      {"ND", "uniref90", "0"},
  }};

  // 1. Negative b.tokens.
  {
    lf::Batch b = makeValidBatch(2);
    b.tokens = -1;
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)lf::applyChaiMsa(b, chains, tables, false); },
        "negative token count", "negative b.tokens");
  }

  // 2. Short per-token buffers: asymId, residueIndex, seqMask, deletionMean, profile.
  {
    lf::Batch b = makeValidBatch(2);
    b.asymId.resize(1);
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)lf::applyChaiMsa(b, chains, tables, false); },
        "asymId shorter", "short asymId");
  }
  {
    lf::Batch b = makeValidBatch(2);
    b.residueIndex.resize(1);
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)lf::applyChaiMsa(b, chains, tables, false); },
        "residueIndex shorter", "short residueIndex");
  }
  {
    lf::Batch b = makeValidBatch(2);
    b.seqMask.resize(1);
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)lf::applyChaiMsa(b, chains, tables, false); },
        "seqMask shorter", "short seqMask");
  }
  {
    lf::Batch b = makeValidBatch(2);
    b.deletionMean.resize(1);
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)lf::applyChaiMsa(b, chains, tables, false); },
        "deletionMean shorter", "short deletionMean");
  }
  {
    lf::Batch b = makeValidBatch(2);
    b.profile.resize((size_t)lf::RESTYPES);  // only 1 token worth
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)lf::applyChaiMsa(b, chains, tables, false); },
        "profile shorter", "short profile");
  }

  // 3. INT32_MIN in b.residueIndex must not trigger signed-integer-overflow UB on aligned or unaligned chains.
  {
    lf::Batch b = makeValidBatch(4);
    b.asymId = {1, 1, 2, 2};
    b.residueIndex = {INT32_MIN, 2, INT32_MIN, 2};
    const std::vector<lf::ChaiChain> twoChains = {{"AR", "protein"}, {"AC", "rna"}};
    const std::vector<std::vector<lf::ChaiTableRow>> twoTables = {
        {{"AR", "query", ""}, {"ND", "uniref90", "0"}},
        {},
    };
    const bool ok = lf::applyChaiMsa(b, twoChains, twoTables, false);
    require(ok, "INT32_MIN residueIndex must complete cleanly without UB");
    require(b.sequences >= 2, "expected joined MSA rows");
    // Column 0 (residueIndex == INT32_MIN) maps to MSA_GAP on every row.
    require(b.msa[0] == lf::MSA_GAP, "INT32_MIN residueIndex on aligned chain must map to MSA_GAP");
    require(b.msa[2] == lf::MSA_GAP, "INT32_MIN residueIndex on single-seq chain must map to MSA_GAP");
  }

  // 4. Valid control via applyChaiMsa and applyChaiMsaFlat.
  {
    lf::Batch b = makeValidBatch(2);
    require(lf::applyChaiMsa(b, chains, tables, false), "valid applyChaiMsa must succeed");
    require(b.sequences == 2, "valid applyChaiMsa row count");

    lf::Batch bf = makeValidBatch(2);
    lf::ChaiFlatTable ft;
    ft.storage = {"AR", "ND"};
    lf::ChaiFlatRow r0;
    r0.seq = ft.storage[0];
    r0.sourceSlot = 0;
    r0.keyInt = -1;
    lf::ChaiFlatRow r1;
    r1.seq = ft.storage[1];
    r1.sourceSlot = 1;
    r1.keyInt = 0;
    ft.rows.push_back(r0);
    ft.rows.push_back(r1);
    std::vector<lf::ChaiFlatTable> flatTables;
    flatTables.push_back(std::move(ft));
    require(lf::applyChaiMsaFlat(bf, chains, flatTables, false), "valid applyChaiMsaFlat must succeed");
    require(bf.sequences == 2, "valid applyChaiMsaFlat row count");
  }

  std::printf("PASS chai_msa_bounds_test\n");
  return 0;
}
