// Standalone regression test for heap-buffer-underflow on non-positive residueIndex in featurise/rf3_pool.h::applyRf3Msa().
// Build and run from repository root:
//   g++ -O2 -std=c++20 -pthread -fsanitize=address,undefined -Ifeaturise featurise/rf3_apply_neg_col_underflow_test.cpp -o rf3_apply_neg_col_underflow_test && ./rf3_apply_neg_col_underflow_test
#include <rf3_pool.h>
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

int main() {
  // Batch with residueIndex = {-10, 1, 2, 3} produces selCols = {-11, 0, 1, 2}.
  // useContig is false (c0 = -11 < 0), routing into the non-contiguous scatter loop which previously
  // read mSrc[-11] / iSrc[-11] (heap-buffer-underflow) and could write OOB into dstCounts.
  lf::Batch b;
  b.tokens = 4;
  b.seqMask = {1.0f, 1.0f, 1.0f, 1.0f};
  b.asymId = {1, 1, 1, 1};
  b.residueIndex = {-10, 1, 2, 3};  // selCols[0] = -11 -> mSrc[-11] underflows m.msa heap buffer on row 1
  b.residueOfToken = {0, 1, 2, 3};
  b.isLigand = {0, 0, 0, 0};
  b.aatype = {0, 4, 3, 6};  // A, C, D, E
  b.msa = {0, 4, 3, 6};
  b.profile.assign(4 * 32, 0.0f);
  b.deletionMean.assign(4, 0.0f);

  const bool ok = lf::applyRf3Msa(
      b,
      {"ACDE"},
      {"protein"},
      {""},
      {">q\nACDE\n>h1\nACDF\n"},
      {""});
  assert(ok);
  assert(b.msa.size() == 8);
  // Row 1, token 0 (col = -1) must safely stay MSA_GAP (21) with 0 deletions.
  assert(b.msa[1 * 4 + 0] == 21);
  assert(b.deletionMatrix[1 * 4 + 0] == 0);
  // Row 1, tokens 1..3 (cols 0..2) must copy from hit h1 ("ACD").
  assert(b.msa[1 * 4 + 1] == 0);  // A
  assert(b.msa[1 * 4 + 2] == 4);  // C
  assert(b.msa[1 * 4 + 3] == 3);  // D

  std::printf("rf3_apply_neg_col_underflow_test: ok\n");
  return 0;
}
