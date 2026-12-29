// Head-to-tail cyclic chains: colabfold-jax's cyclic_period (model_features.py), the period of each token's chain.
//
// A cyclic chain's relative-position offset i - j is wrapped modulo its period before clipping,
//   d - p * round(d / p)   (p of token j; round half to even, as jnp.round and torch.round),
// so its termini read as neighbours. The period is the chain's RESIDUE count (unique residue indices), not its token
// count: an atomised residue is many tokens at one index. 0 is "not cyclic", and a job with no cyclic chain writes no
// period at all, so every other job's model.bin is the bytes it was.
#pragma once
#include <algorithm>
#include "chai_cyclic.h"
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace lf {

// chainOfToken[t]: the token's polymer chain (0-based, chains' order) or -1 (a ligand, padding); cyclic[c]: that chain
// wraps. Empty when nothing is cyclic.
inline std::vector<int> cyclicPeriods(const std::vector<int>& chainOfToken, const std::vector<int>& residueIndex,
                                      const std::vector<char>& cyclic) {
  if (std::find(cyclic.begin(), cyclic.end(), (char)1) == cyclic.end()) return {};
  std::vector<std::set<int>> residues(cyclic.size());
  for (size_t t = 0; t < chainOfToken.size(); ++t) {
    const int c = chainOfToken[t];
    if (c >= 0 && c < (int)cyclic.size() && cyclic[c]) residues[c].insert(residueIndex.at(t));
  }
  std::vector<int> period(chainOfToken.size(), 0);
  for (size_t t = 0; t < chainOfToken.size(); ++t) {
    const int c = chainOfToken[t];
    if (c >= 0 && c < (int)cyclic.size() && cyclic[c]) period[t] = (int)residues[c].size();
  }
  return period;
}

// The wrapped offset, as a host loop or a test computes it (the kernels write the same expression).
inline int cyclicOffset(int d, int period) {
  return chaiCyclicOffset(d, period);
}

}  // namespace lf
