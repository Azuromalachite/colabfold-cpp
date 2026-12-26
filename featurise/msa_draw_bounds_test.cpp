#include "msa_draw.h"

#include <cassert>
#include <iostream>
#include <vector>

int main() {
  // 1. msaNativeRows / msaDrawRows("native", ...) with rows == 0 or cutoff <= 0
  // previously computed count = 1, allocated order(0), and swapped order[0] OOB.
  auto empty0 = lf::msaDrawRows("native", 1, 0, 0, 64);
  assert(empty0.empty());
  auto emptyNeg = lf::msaNativeRows(1, 0, -5, 64);
  assert(emptyNeg.empty());
  auto emptyCut = lf::msaNativeRows(1, 0, 10, 0);
  assert(emptyCut.empty());

  // Valid small call still works and stays within [0, rows).
  auto valid = lf::msaNativeRows(42, 0, 5, 3);
  assert(!valid.empty() && valid.size() <= 3);
  for (int r : valid) assert(r >= 0 && r < 5);

  // 2. msaChainOccupancy & msaSlotSources must check non-positive dimensions
  // before allocating (size_t)rows * (size_t)chains / (size_t)S * (size_t)chains.
  lf::MsaPoolView pool{};
  std::vector<int> chainOf = {0, 0, 1, 1};
  auto occNegRows = lf::msaChainOccupancy(pool, -1, 4, chainOf, 2);
  assert(occNegRows.empty());
  auto occNegChains = lf::msaChainOccupancy(pool, 4, 4, chainOf, -1);
  assert(occNegChains.empty());

  std::vector<int> chosen = {0};
  std::vector<uint8_t> occ = {1, 1};
  auto srcNegChains = lf::msaSlotSources(chosen, occ, 1, -1, 1, 0, false);
  assert(srcNegChains.empty());
  // Valid rows == 1, chains == 2 must still return chosen replicated per chain.
  auto srcOneRow = lf::msaSlotSources(chosen, occ, 1, 2, 1, 0, false);
  assert(srcOneRow.size() == 2 && srcOneRow[0] == 0 && srcOneRow[1] == 0);

  std::cout << "msa_draw_bounds_test: OK\n";
  return 0;
}
