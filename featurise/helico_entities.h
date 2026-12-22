// Open-Athena/helico data.py tokenize_sequences uses the first representative with
// difflib.SequenceMatcher(None, representative, sequence).ratio() >= 0.95.
// The order matters. For example, a chain can be missing its first residues.
#pragma once
#include <algorithm>
#include <array>
#include <string_view>
#include <vector>

namespace lf {
inline bool helicoSameEntity(std::string_view a, std::string_view b) {
  if (a == b) return true;
  const auto enough = [&](size_t matches) { return 40 * matches >= 19 * (a.size() + b.size()); };
  if (!enough(std::min(a.size(), b.size()))) return false;

  // SequenceMatcher's default autojunk excludes popular letters from the
  // start of a match. They can still extend a block, even an empty one.
  std::array<std::vector<size_t>, 256> positions;
  for (size_t j = 0; j < b.size(); ++j) positions[(unsigned char)b[j]].push_back(j);
  if (b.size() >= 200)
    for (auto& indices : positions) if (indices.size() > b.size() / 100 + 1) indices.clear();

  struct Range { size_t a0, a1, b0, b1; };
  std::vector<Range> regions{{0, a.size(), 0, b.size()}};
  size_t matches = 0;
  while (!regions.empty()) {
    const auto [a0, a1, b0, b1] = regions.back();
    regions.pop_back();
    size_t x = a0, y = b0, best = 0;
    // Longest contiguous block, ties by earliest position in a, then b.
    std::vector<size_t> prev(b1 - b0 + 1), next(prev.size());
    for (size_t i = a0; i < a1; ++i) {
      const auto& row = positions[(unsigned char)a[i]];
      for (size_t j : row) {
        if (j < b0) continue;
        if (j >= b1) break;
        const size_t length = prev[j - b0] + 1;
        next[j - b0 + 1] = length;
        if (length > best) { best = length; x = i + 1 - best; y = j + 1 - best; }
      }
      prev.swap(next);
      if (i > a0)
        for (size_t j : positions[(unsigned char)a[i - 1]]) if (b0 <= j && j < b1) next[j - b0 + 1] = 0;
    }
    while (x > a0 && y > b0 && a[x - 1] == b[y - 1]) { --x; --y; ++best; }
    while (x + best < a1 && y + best < b1 && a[x + best] == b[y + best]) ++best;
    if (!best) continue;
    matches += best;
    if (enough(matches)) return true;
    if (x > a0 && y > b0) regions.push_back({a0, x, b0, y});
    if (x + best < a1 && y + best < b1) regions.push_back({x + best, a1, y + best, b1});
  }
  return false;
}
}  // namespace lf
