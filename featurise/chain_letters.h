// The one-letter chain names of a PDB file, by pdb.h's rule (chainChar): the job's own ids when every one is a single letter,
// otherwise A, B, C ... by place among the chains. (OFold and BioEmu2 decided id by id, so "AA" beside "A" was written A too: two
// chains shared a name, and their bonds and a propagation's coordinates with it.) Past 62 chains letters repeat.
#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace lf {
inline std::vector<char> pdbChainLetters(const std::vector<std::string>& ids) {
  static const char L[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  bool own = true;
  for (const auto& id : ids) own &= id.size() == 1;
  std::vector<char> out(ids.size());
  for (size_t c = 0; c < ids.size(); ++c) out[c] = own ? ids[c][0] : L[c % (sizeof(L) - 1)];
  return out;
}
}  // namespace lf
