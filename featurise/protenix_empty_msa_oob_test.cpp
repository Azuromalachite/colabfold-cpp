// Standalone regression test for empty-MSA OOB deref in featurise/protenix_pool.h (pxFeaturize & pxFeaturizeCompact).
// Build and run from repository root:
//   g++ -O2 -std=c++20 -pthread -fsanitize=address,undefined -Ifeaturise featurise/protenix_empty_msa_oob_test.cpp -o protenix_empty_msa_oob_test && ./protenix_empty_msa_oob_test
#include <protenix_pool.h>
#include <cassert>
#include <cstdio>

int main() {
  const lf::PxMsa empty1 = lf::pxParse("");
  const lf::PxMsa empty2 = lf::pxParse("# comment-only header\n\n   \n");
  assert(empty1.seqs.empty() && empty2.seqs.empty());

  const lf::PxFeat f1 = lf::pxFeaturize(empty1, "protein");
  assert(f1.rows == 0 && f1.cols == 0 && f1.msa.empty() && f1.del.empty());

  const lf::PxFeat f2 = lf::pxFeaturize(empty2, "rna");
  assert(f2.rows == 0 && f2.cols == 0 && f2.msa.empty() && f2.del.empty());

  const lf::detail::PxCompact c1 = lf::detail::pxFeaturizeCompact(empty1, "protein");
  assert(c1.rows == 0 && c1.cols == 0 && c1.msa.empty() && c1.del.empty());

  const lf::detail::PxCompact c2 = lf::detail::pxFeaturizeCompact(empty2, "dna");
  assert(c2.rows == 0 && c2.cols == 0 && c2.msa.empty() && c2.del.empty());

  std::printf("protenix_empty_msa_oob_test: ok\n");
  return 0;
}
