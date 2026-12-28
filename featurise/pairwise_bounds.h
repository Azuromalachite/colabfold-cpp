#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>
#include "bioemu2_steering.h"

namespace lf {

// Emit each pair of placed atoms once. A negative slot marks an unplaced atom.
// classes uses bit 0 for a bond and bit 1 for an angle. A pair may have both.
inline void emitPairwiseBounds(const bioemu2::ComponentBounds& cb, const bioemu2::tier2::Comp& comp,
                               const std::vector<int>& slot, std::vector<float>& index,
                               std::vector<float>& second, std::vector<float>& lower,
                               std::vector<float>& upperBound, std::vector<float>& isBond,
                               std::vector<float>& isAngle, size_t (&classes)[4]) {
  const auto& adj = comp.neighbours;
  for (size_t i = 0; i < slot.size(); ++i) if (slot[i] >= 0)
    for (size_t j = i + 1; j < slot.size(); ++j) if (slot[j] >= 0) {
      // In a three-membered ring a bond is also the end pair of an angle.
      const bool bond = cb.topo[i][j] == 1;
      bool angle = cb.topo[i][j] == 2;
      if (bond) for (int k : adj[i])
        if (std::find(adj[j].begin(), adj[j].end(), k) != adj[j].end()) { angle = true; break; }
      index.push_back((float)slot[i]); second.push_back((float)slot[j]);
      lower.push_back((float)cb.lower[i][j]); upperBound.push_back((float)cb.upper[i][j]);
      isBond.push_back(bond ? 1.f : 0.f); isAngle.push_back(angle ? 1.f : 0.f);
      ++classes[(bond ? 1 : 0) | (angle ? 2 : 0)];
    }
}

}  // namespace lf
