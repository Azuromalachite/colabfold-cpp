// Standalone regression test for remaining structuralLayout and addStructural
// Batch bounds checks (aatype, asymId, non-empty cyclicPeriod) in featurise/af3_extras.h.
#include "af3_extras.h"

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

void expectThrow(const char* label, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected std::runtime_error but succeeded\n", label);
  ++gFailed;
}

lf::Batch makeBatch(int tokens, int dense) {
  lf::Batch b;
  b.tokens = tokens;
  b.dense = dense;
  const size_t slots = (size_t)tokens * (size_t)dense;
  b.refPos.assign(slots * 3u, 0.0f);
  b.refMask.assign(slots, 0.0f);
  b.refElement.assign(slots, 6);
  b.refCharge.assign(slots, 0);
  b.refAtomNameChars.assign(slots * 4u, 0);
  b.refSpaceUid.assign(slots, 0);
  b.residueIndex.assign((size_t)tokens, 1);
  b.tokenIndex.assign((size_t)tokens, 1);
  b.asymId.assign((size_t)tokens, 1);
  b.entityId.assign((size_t)tokens, 1);
  b.symId.assign((size_t)tokens, 1);
  b.aatype.assign((size_t)tokens, 0);
  b.residueOfToken.assign((size_t)tokens, 0);
  b.seqMask.assign((size_t)tokens, 1.0f);
  b.chainKinds = {"protein"};
  b.chainOfResidue = {0};
  for (int t = 0; t < tokens; ++t) {
    if (dense > 0) {
      b.refMask[(size_t)t * (size_t)dense] = 1.0f;
      b.refAtomNameChars[(size_t)t * (size_t)dense * 4u + 0] = 'C' - 32;
      b.refAtomNameChars[(size_t)t * (size_t)dense * 4u + 1] = 'A' - 32;
    }
  }
  return b;
}

}  // namespace

int main() {
  using namespace lf;

  // 1. structuralLayout must reject aatype shorter than tokens before indexing b.aatype[token].
  {
    Batch b = makeBatch(3, 2);
    b.aatype.resize(1);
    expectThrow("structuralLayout short aatype", [&] {
      (void)structuralLayout(b);
    });
    expectThrow("addStructural short aatype", [&] {
      Entries e;
      addStructural(e, b);
    });
  }

  // 2. structuralLayout must reject asymId shorter than tokens before indexing b.asymId[token].
  {
    Batch b = makeBatch(3, 2);
    b.asymId.resize(1);
    expectThrow("structuralLayout short asymId", [&] {
      (void)structuralLayout(b);
    });
    expectThrow("addStructural short asymId", [&] {
      Entries e;
      addStructural(e, b);
    });
  }

  // 3. addStructural must reject non-empty cyclicPeriod shorter than tokens before take().
  {
    Batch b = makeBatch(3, 2);
    b.cyclicPeriod = {3};
    expectThrow("addStructural short non-empty cyclicPeriod", [&] {
      Entries e;
      addStructural(e, b);
    });
  }

  // 4. Positive controls: empty cyclicPeriod and full-length cyclicPeriod both succeed.
  {
    Batch b = makeBatch(3, 2);
    Entries e1;
    addStructural(e1, b);
    check(structuralLayout(b).tokens == 3, "valid structuralLayout produces 3 tokens");

    b.cyclicPeriod = {3, 3, 3};
    Entries e2;
    addStructural(e2, b);
    check(true, "addStructural with full-length cyclicPeriod succeeds");
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "af3_extras_layout_cyclic_bounds_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("af3_extras_layout_cyclic_bounds_test passed");
  return 0;
}
