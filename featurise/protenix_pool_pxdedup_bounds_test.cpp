// Standalone ASan/UBSan regression test for pxDedup seqs/descs length mismatch in featurise/protenix_pool.h.
// Build and run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Ifeaturise featurise/protenix_pool_pxdedup_bounds_test.cpp -o /tmp/protenix_pool_pxdedup_bounds_test && /tmp/protenix_pool_pxdedup_bounds_test
#include "protenix_pool.h"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

void expectThrow(const char* label, const char* expectedMsg, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& ex) {
    const std::string got = ex.what();
    if (got == expectedMsg) return;
    std::fprintf(stderr, "FAIL (%s): expected \"%s\", got \"%s\"\n",
                 label, expectedMsg, got.c_str());
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected throw \"%s\", but succeeded\n", label, expectedMsg);
  ++gFailed;
}

}  // namespace

int main() {
  using namespace lf;

  // 1. descs shorter than seqs (previously ASan heap-buffer-overflow read at m.descs[i]).
  {
    PxMsa mEmptyDescs;
    mEmptyDescs.seqs = {"ACDEFG", "GHIKLM"};
    expectThrow("pxDedup empty descs with non-empty seqs",
                "pxDedup: mismatched seqs and descs counts",
                [&] { (void)pxDedup(mEmptyDescs); });

    PxMsa mShortDescs;
    mShortDescs.seqs = {"ACDEFG", "GHIKLM", "NPQRST"};
    mShortDescs.descs = {"query"};
    expectThrow("pxDedup short descs",
                "pxDedup: mismatched seqs and descs counts",
                [&] { (void)pxDedup(mShortDescs); });

    // Even when the extra sequence is a duplicate of row 0 (same uppercase key after stripping
    // lowercase A3M insertions), mismatched counts must be rejected.
    PxMsa mDupShortDescs;
    mDupShortDescs.seqs = {"ACDEFG", "xACyDEFzG"};
    mDupShortDescs.descs = {"query"};
    expectThrow("pxDedup duplicate seq with short descs",
                "pxDedup: mismatched seqs and descs counts",
                [&] { (void)pxDedup(mDupShortDescs); });
  }

  // 2. descs longer than seqs (including empty seqs with orphan desc).
  {
    PxMsa mLongDescs;
    mLongDescs.seqs = {"ACDEFG"};
    mLongDescs.descs = {"query", "extra"};
    expectThrow("pxDedup extra descs",
                "pxDedup: mismatched seqs and descs counts",
                [&] { (void)pxDedup(mLongDescs); });

    PxMsa mOrphanDesc;
    mOrphanDesc.descs = {"orphan"};
    expectThrow("pxDedup empty seqs with orphan desc",
                "pxDedup: mismatched seqs and descs counts",
                [&] { (void)pxDedup(mOrphanDesc); });
  }

  // 3. Positive controls: empty PxMsa and valid deduplication preserving first description.
  {
    const PxMsa emptyOut = pxDedup(PxMsa{});
    check(emptyOut.seqs.empty() && emptyOut.descs.empty(), "pxDedup empty input returns empty");

    PxMsa valid;
    valid.seqs = {"ACDEFG", "xACyDEFzG", "GHIKLM", "aGHbIKcLMd", "NPQRST"};
    valid.descs = {"d0", "d1", "d2", "d3", "d4"};
    const PxMsa out = pxDedup(valid);
    check(out.seqs.size() == 3 && out.descs.size() == 3, "pxDedup retains 3 unique sequences");
    check(out.seqs[0] == "ACDEFG" && out.descs[0] == "d0", "pxDedup row 0 preserved");
    check(out.seqs[1] == "GHIKLM" && out.descs[1] == "d2", "pxDedup row 1 preserved");
    check(out.seqs[2] == "NPQRST" && out.descs[2] == "d4", "pxDedup row 2 preserved");
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "protenix_pool_pxdedup_bounds_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("protenix_pool_pxdedup_bounds_test passed");
  return 0;
}
