// Standalone regression test for 0-depth chain heap-buffer-overflow in featurise/chai_pool.h (computeChaiJoinRows & chaiJoin).
// Build and run from repository root:
//   g++ -O2 -std=c++20 -pthread -fsanitize=address,undefined -Ifeaturise featurise/chai_join_zero_depth_oob_test.cpp -o chai_join_zero_depth_oob_test && ./chai_join_zero_depth_oob_test
#include <chai_pool.h>
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
  // 1. Fast byte-token path (allByte == true) with a 0-depth chain:
  //    previously inserted QUERY_KEY -> 0 into ukeys[c], then wrote used[0] = 1 on a 0-length vector
  //    and dereferenced empty m.tokens.data().
  {
    lf::ChaiContext emptyCtx;
    emptyCtx.depth = 0;
    emptyCtx.width = 4;
    const lf::ChaiJoined j = lf::chaiJoin({emptyCtx}, {{0, 1, 2, 3}}, 4);
    assert(j.depth == 0);
  }

  // 2. Mixed 0-depth chain + populated chain (fast byte path):
  {
    lf::ChaiContext emptyCtx;
    emptyCtx.depth = 0;
    emptyCtx.width = 2;

    lf::ChaiContext pop;
    pop.depth = 2;
    pop.width = 2;
    pop.tokens = {0, 1, 2, 3};
    pop.deletions = {0, 0, 0, 0};
    pop.mask = {1, 1, 1, 1};
    pop.source = {1, 1, 1, 1};
    pop.key = {-999, -999, 5, 5};

    const lf::ChaiJoined j = lf::chaiJoin({emptyCtx, pop}, {{0, 1}, {2, 3}}, 4);
    assert(j.depth == 2);
  }

  // 3. Fallback non-byte token path (token value > 255) with a 0-depth chain:
  {
    lf::ChaiContext emptyCtx;
    emptyCtx.depth = 0;
    emptyCtx.width = 2;

    lf::ChaiContext wide;
    wide.depth = 2;
    wide.width = 2;
    wide.tokens = {300, 1, 2, 3};
    wide.deletions = {0, 0, 0, 0};
    wide.mask = {1, 1, 1, 1};
    wide.source = {1, 1, 1, 1};
    wide.key = {-999, -999, 5, 5};

    const lf::ChaiJoined j = lf::chaiJoin({emptyCtx, wide}, {{0, 1}, {2, 3}}, 4);
    assert(j.depth == 2);
  }

  std::printf("chai_join_zero_depth_oob_test: ok\n");
  return 0;
}
