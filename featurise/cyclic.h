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

// RoseTTAFold3 is told of a head-to-tail protein ring twice: its offsets wrap, and the token bond matrix joins the first
// residue's N to the last residue's C, both ways (rf3/data/cyclic_transform.py AddCyclicBonds). Its ends
// still stop 3.3 A apart (SFTI-1, kalata B1), with the bond or without. A chain whose end residues do not have exactly one
// such atom each gets no bond, as there.
template <class Batch>
inline void joinRingEnds(Batch& b, const std::vector<int>& chainOfToken, const std::vector<std::string>& kinds,
                         const std::vector<char>& cyclic) {
  const size_t n = (size_t)b.tokens;
  for (size_t c = 0; c < cyclic.size(); ++c) {
    if (!cyclic[c] || c >= kinds.size() || kinds[c] != "protein") continue;
    int first = 0, last = 0;
    bool any = false;
    for (size_t t = 0; t < n; ++t) if (chainOfToken[t] == (int)c) {
      const int r = b.residueIndex.at(t);
      first = any ? std::min(first, r) : r; last = any ? std::max(last, r) : r; any = true;
    }
    if (!any || first == last) continue;
    // the one token of residue r that holds the atom of this one-letter name, or -1
    auto holder = [&](int r, char name) {
      int at = -1;
      for (size_t t = 0; t < n; ++t) if (chainOfToken[t] == (int)c && b.residueIndex[t] == r)
        for (int k = 0; k < b.dense; ++k) {
          const int* s = &b.displayAtomNameChars.at((t * b.dense + k) * 4 + 3) - 3;
          if (s[0] != name - 32 || s[1] || s[2] || s[3]) continue;
          if (at >= 0) return -1;
          at = (int)t;
        }
      return at;
    };
    const int head = holder(first, 'N'), tail = holder(last, 'C');
    if (head < 0 || tail < 0) continue;
    if (b.bondMatrix.empty()) b.bondMatrix.assign(n * n, 0);
    if (b.bondOrderMatrix.empty()) b.bondOrderMatrix.assign(n * n, 0);
    b.hasBonds = true;
    for (size_t at : {(size_t)head * n + tail, (size_t)tail * n + head}) b.bondMatrix.at(at) = b.bondOrderMatrix.at(at) = 1;
  }
}

// The wrapped offset, as a host loop or a test computes it (the kernels write the same expression).
inline int cyclicOffset(int d, int period) {
  return chaiCyclicOffset(d, period);
}

}  // namespace lf
