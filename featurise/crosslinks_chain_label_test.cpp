// Offline regression for expandCrosslinks ignoring stale thread-local chainNames() from prior folds.
// c++ -std=c++17 -O2 -ffp-contract=off featurise/crosslinks_chain_label_test.cpp -o /tmp/crosslinks_chain_label_test && /tmp/crosslinks_chain_label_test
#include "folding_input.h"
#include <cassert>
#include <iostream>
#include <string>

int main() {
  // Simulate a prior fold on the same thread leaving stale entries in thread_local chainNames().
  chainNames() = {"STALE_1", "STALE_2", "STALE_3"};

  lf::Json job = lf::parseJson(
      R"({"name":"xlinks","modelSeeds":[1],"dialect":"alphafold3","version":4,)"
      R"("sequences":[{"protein":{"id":"A","sequence":"AKAK"}}],)"
      R"("crosslinks":[{"name":"DSSO","residue_pairs":[[["A",2],["A",4]]]}]})");

  lf::input::expandCrosslinks(job);

  const lf::Json* seqs = job.get("sequences");
  assert(seqs && seqs->isArray() && seqs->a.size() == 2);
  const lf::Json* lig = seqs->a[1].get("ligand");
  assert(lig && lig->get("id") && lig->get("id")->s == "B");

  const lf::Json* pairs = job.get("bondedAtomPairs");
  assert(pairs && pairs->isArray() && pairs->a.size() == 2);
  assert(pairs->a[0].a[1].a[0].s == "B");
  assert(pairs->a[1].a[1].a[0].s == "B");

  std::cout << "expandCrosslinks thread-local chainNames isolation test passed\n";
  return 0;
}
