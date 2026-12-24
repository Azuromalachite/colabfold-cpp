// Offline regression for pairA3msBySpecies excluding query row 0 from species pairing.
// c++ -std=c++17 -O2 featurise/msa_species_query_row_test.cpp -o /tmp/msa_species_query_row_test && /tmp/msa_species_query_row_test
#include "msa.h"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

int main() {
  // 1. Both query headers carry the same UniProt species: query row {0, 0} must not be duplicated.
  {
    const std::vector<std::string> texts = {
        ">sp|P1|A_HUMAN\nAC\n>sp|P2|A_ECOLI\nAD\n",
        ">sp|Q1|B_HUMAN\nFG\n>sp|Q2|B_ECOLI\nFH\n",
    };
    std::string out;
    std::vector<std::vector<int>> picked;
    const bool ok = lf::pairA3msBySpecies(texts, false, {true, true}, out, &picked);
    assert(ok);
    assert((picked == std::vector<std::vector<int>>{{0, 0}, {1, 1}}));
  }

  // 2. Only chain 0's query header carries HUMAN while chain 1 has a HUMAN homolog at row 1:
  //    chain 0's query row 0 must not steal chain 1's homolog row 1; row 1 pairs with row 1.
  {
    const std::vector<std::string> texts = {
        ">sp|P1|A_HUMAN\nAC\n>sp|P3|A_HUMAN\nAE\n",
        ">query\nFG\n>sp|Q3|B_HUMAN\nFI\n",
    };
    std::string out;
    std::vector<std::vector<int>> picked;
    const bool ok = lf::pairA3msBySpecies(texts, false, {true, true}, out, &picked);
    assert(ok);
    assert((picked == std::vector<std::vector<int>>{{0, 0}, {1, 1}}));
  }

  // 3. Only query rows carry species (no homolog rows): returns false rather than duplicating query.
  {
    const std::vector<std::string> texts = {
        ">sp|P1|A_HUMAN\nAC\n",
        ">sp|Q1|B_HUMAN\nFG\n",
    };
    std::string out;
    std::vector<std::vector<int>> picked;
    assert(!lf::pairA3msBySpecies(texts, false, {true, true}, out, &picked));
  }

  std::cout << "pairA3msBySpecies query-row exclusion tests passed\n";
  return 0;
}
