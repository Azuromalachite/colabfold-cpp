// g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/search_merge_by_value_test.cpp -o /tmp/search_merge_by_value_test && /tmp/search_merge_by_value_test
#include "search.h"
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

int main() {
  const std::vector<std::string> unpaired = {
      ">qA\nACDEF\n>uA1\nACDDaF\n>uA2\n-CDEF\n",
      ">qB\nGHIK\n>uB1\nGHLK\n",
  };
  const std::vector<std::string> paired = {
      ">qA\nACDEF\n>p1\nACDEY\n>p2\n-----\n",
      ">qB\nGHIK\n>p1\nGHIR\n>p2\nGHLK\n",
  };

  for (const std::string& model : {std::string("af3"), std::string("multimer")}) {
    for (bool splitBlocks : {true, false}) {
      // Lvalue-reference callback (zero-copy fast path).
      auto byRef = lf::search::mergeByChain(
          unpaired, model, true,
          [&](size_t c) -> const std::string& { return paired[c]; },
          splitBlocks);

      // Value-returning callback: previously bound a temporary to const auto&, leaving
      // RawA3m::src dangling before stripJoinedQuery(pRaw) (heap-use-after-free).
      auto byVal = lf::search::mergeByChain(
          unpaired, model, true,
          [&](size_t c) -> std::string {
            std::string copy = paired[c];
            return copy;
          },
          splitBlocks);

      assert(byVal.hasPaired == byRef.hasPaired);
      assert(byVal.a3m == byRef.a3m);
      assert(byVal.paired == byRef.paired);
      assert(byVal.unpaired == byRef.unpaired);
      assert(byVal.unpairedProfile == byRef.unpairedProfile);
      assert(byVal.hasPaired);
      assert(!byVal.a3m.empty());
    }
  }

  std::printf("search_merge_by_value_test: ok\n");
  return 0;
}
