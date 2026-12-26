// Standalone regression test for null-deref / OOB indexing in featurise/rf3_pool.h::rf3_detail::joinEntitiesByIndex()
// when falling back mid-join from compact fast uint32_t tax keys to string tax keys.
// Build and run from repository root:
//   g++ -O2 -std=c++20 -pthread -fsanitize=address,undefined -Ifeaturise featurise/rf3_join_synthtax_oob_test.cpp -o rf3_join_synthtax_oob_test && ./rf3_join_synthtax_oob_test
#include <rf3_pool.h>
#include <cassert>
#include <cstdio>
#include <memory>
#include <vector>

static lf::rf3_detail::CompactMsa makeEntity(uint32_t key1, int8_t res0, int8_t res1) {
  lf::rf3_detail::CompactMsa m;
  m.rows = 2;
  m.width = 1;
  m.msa = std::make_unique<int8_t[]>(2);
  m.ins = std::make_unique<uint8_t[]>(2);
  m.msa[0] = res0;
  m.msa[1] = res1;
  m.ins[0] = 0;
  m.ins[1] = 0;
  m.taxKey = {1u, key1};  // 1u = "query", key1 = sparse tax key
  return m;
}

int main() {
  // Sparse uint32_t tax keys with spanNum = 1031073 - 900001 + 1 = 131073 > 131072
  // forces computeSharedCompactRanks() to return false (didFast == false).
  // Previously, joinEntitiesByIndex() called entityTaxStr(e) (indexing empty synthTax[e])
  // BEFORE synthTax.resize(E), causing immediate OOB / null-pointer dereference.
  std::vector<lf::rf3_detail::CompactMsa> entities;
  entities.push_back(makeEntity(900001u, 0, 1));
  entities.push_back(makeEntity(1031073u, 2, 3));

  const auto res = lf::rf3_detail::joinEntitiesByIndex(entities, uint32_t{}, /*useCompactFast=*/true);
  assert(res.cols.size() == 2);
  assert(!res.pairedRows.empty());  // query row 0 pairs across both entities
  assert(res.cols[0][0] == 0 && res.cols[1][0] == 0);

  // Also test when a sparse key DOES match across entities after switching mid-join.
  std::vector<lf::rf3_detail::CompactMsa> matched;
  matched.push_back(makeEntity(1100001u, 0, 1));
  matched.push_back(makeEntity(1100001u, 2, 3));
  // Add a third row on entity 0 to force spanNum > 131072 while still sharing 1100001u.
  {
    lf::rf3_detail::CompactMsa& m0 = matched[0];
    m0.rows = 3;
    m0.msa = std::make_unique<int8_t[]>(3);
    m0.ins = std::make_unique<uint8_t[]>(3);
    m0.msa[0] = 0; m0.msa[1] = 1; m0.msa[2] = 4;
    m0.ins[0] = 0; m0.ins[1] = 0; m0.ins[2] = 0;
    m0.taxKey = {1u, 900001u, 1100001u};
  }
  const auto res2 = lf::rf3_detail::joinEntitiesByIndex(matched, uint32_t{}, /*useCompactFast=*/true);
  assert(res2.pairedRows.size() == 2);  // query + shared sparse tax key 1100001u

  std::printf("rf3_join_synthtax_oob_test: ok\n");
  return 0;
}
