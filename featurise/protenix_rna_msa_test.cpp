#include "protenix_pool.h"
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
  using namespace lf;

  Batch b;
  b.tokens = 9;
  b.sequences = 1;
  b.seqMask.assign(9, 1.0f);
  b.asymId = {1, 1, 1, 1, 1, 1, 1, 1, 2};
  b.residueIndex = {1, 2, 3, 4, 5, 6, 7, 8, 1};
  b.residueOfToken = {0, 1, 2, 3, 4, 5, 6, 7, -1};
  b.msa = {21, 22, 23, 24, 21, 22, 23, 24, 20};
  b.deletionMatrix.assign(9, 0);
  b.msaMask.assign(9, 1);
  b.profile.assign(9 * RESTYPES, 0.0f);
  b.deletionMean.assign(9, 0.0f);

  std::vector<PxChain> chains = {
    {"ACGUACGU", "rna", "", ">q\nACGUACGU\n>h1\nACGUAGGU\n>h1_dup\nACGUAGGU\n"},
    {"", "ligand", "", ""},
  };

  const bool applied = applyProtenixMsa(b, chains);
  assert(applied);
  assert(b.sequences == 3);
  assert(b.pairedRows == 1);
  for (int r = 0; r < b.sequences; ++r)
    assert(b.msa[(size_t)r * b.tokens + 8] == 20);

  std::vector<PxChain> pairedOnly = {
    {"ACGUACGU", "rna", ">q\nACGUACGU\n>h1\nACGUAGGU\n", ""},
  };
  Batch b2 = b;
  b2.sequences = 1;
  b2.msa.resize(9);
  assert(!applyProtenixMsa(b2, pairedOnly));

  printf("protenix_rna_msa_test: ok\n");
  return 0;
}
