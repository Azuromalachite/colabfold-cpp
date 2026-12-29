// The one-letter chain names of a PDB file. An id of one letter keeps it. A longer id takes the letter of its place among
// the chains, as it always has, unless another chain has that letter: then the first one still free. ("AA" beside "A" was
// written A, so two chains shared a name, their bonds and a propagation's coordinates with it.) Past 62 chains letters repeat.
#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace lf {
inline std::vector<char> pdbChainLetters(const std::vector<std::string>& ids) {
  static const char L[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  constexpr size_t N = sizeof(L) - 1;
  bool used[256] = {};
  for (const auto& id : ids) if (id.size() == 1) used[(unsigned char)id[0]] = true;
  std::vector<char> out(ids.size());
  for (size_t c = 0; c < ids.size(); ++c) {
    if (ids[c].size() == 1) { out[c] = ids[c][0]; continue; }
    char l = L[c % N];
    for (size_t k = 0; used[(unsigned char)l] && k < N; ++k) if (!used[(unsigned char)L[k]]) l = L[k];
    used[(unsigned char)l] = true;
    out[c] = l;
  }
  return out;
}
}  // namespace lf
