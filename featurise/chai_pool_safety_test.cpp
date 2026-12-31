#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "chai_pool.h"

namespace {

template <class Fn>
void expectThrows(const char* name, Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s did not throw\n", name);
  std::exit(1);
}

}  // namespace

int main() {
  // 1. Out-of-range sourceSlot in chaiA3mTableFlat and chaiParseFlatIndices
  expectThrows("chaiA3mTableFlat sourceSlot>=6", [] {
    (void)lf::chaiA3mTableFlat(">q\nACDE\n", 6);
  });
  expectThrows("chaiParseFlatIndices sourceSlot>=6", [] {
    std::vector<lf::ChaiFlatRow> rows;
    rows.push_back({"ACDE", 7, -1});
    (void)lf::chai_detail::chaiParseFlatIndices(rows);
  });

  // 2. chaiSplitMerged with chainIds shorter than lengths
  expectThrows("chaiSplitMerged short chainIds", [] {
    (void)lf::chaiSplitMerged(">101\t102\nACDE\n", {2, 2}, {101});
  });

  // 3. chaiJoin invalid tokens, short tokenOf, out-of-range tokenOf, negative dims, short buffers
  expectThrows("chaiJoin negative tokens", [] {
    std::vector<lf::ChaiContext> chains;
    std::vector<std::vector<int>> tokenOf;
    (void)lf::chaiJoin(chains, tokenOf, -4);
  });
  expectThrows("chaiJoin short tokenOf", [] {
    lf::ChaiContext c;
    c.depth = 1;
    c.width = 2;
    c.tokens = {0, 1};
    c.deletions = {0, 0};
    c.mask = {1, 1};
    c.source = {2, 2};
    c.key = {-1, -1};
    (void)lf::chaiJoin({c}, {}, 2);
  });
  expectThrows("chaiJoin tokenOf index out of range", [] {
    lf::ChaiContext c;
    c.depth = 1;
    c.width = 2;
    c.tokens = {0, 1};
    c.deletions = {0, 0};
    c.mask = {1, 1};
    c.source = {2, 2};
    c.key = {-1, -1};
    (void)lf::chaiJoin({c}, {{0, 5}}, 2);
  });
  expectThrows("chaiJoin short context buffers", [] {
    lf::ChaiContext c;
    c.depth = 2;
    c.width = 2;
    c.tokens = {0, 1};
    c.deletions = {0, 0, 0, 0};
    c.mask = {1, 1, 1, 1};
    c.source = {2, 2, 2, 2};
    c.key = {-1, -1, -1, -1};
    (void)lf::chaiJoin({c}, {{0, 1}}, 2);
  });

  // 4. chaiJoinIntoBatch invalid arguments
  expectThrows("chaiJoinIntoBatch negative tokens", [] {
    lf::Batch b;
    lf::chai_detail::chaiJoinIntoBatch(b, {}, {}, -1);
  });
  expectThrows("chaiJoinIntoBatch null buffer on non-empty chain", [] {
    lf::Batch b;
    std::vector<lf::chai_detail::ChaiCompactContext> chains(1);
    chains[0].depth = 1;
    chains[0].width = 2;
    chains[0].rowKey = {-1};
    chains[0].rowSource = {2};
    lf::chai_detail::chaiJoinIntoBatch(b, chains, {{0, 1}}, 2);
  });

  // 5. Valid sanity check
  lf::ChaiContext ok;
  ok.depth = 1;
  ok.width = 2;
  ok.tokens = {0, 1};
  ok.deletions = {0, 0};
  ok.mask = {1, 1};
  ok.source = {4, 4};
  ok.key = {-1, -1};
  auto joined = lf::chaiJoin({ok}, {{0, 1}}, 2);
  if (joined.depth != 1 || joined.tokens.size() != 2 || joined.tokens[0] != 0 || joined.tokens[1] != 1) {
    std::fprintf(stderr, "FAIL: valid chaiJoin mismatch\n");
    return 1;
  }

  std::puts("PASS chai_pool_safety_test");
  return 0;
}
