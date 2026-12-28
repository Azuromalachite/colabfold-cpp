// Exercise the actual selector and exporter. Compile with LF_PHYS_GUIDE=0 to check the disabled path.
#ifndef LF_PHYS_GUIDE
#define LF_PHYS_GUIDE 1
#endif
#include "af3_export.h"

int main() {
  std::vector<float> index, orient;
  // NOS's coplanar example reads near zero in one order and near pi in another.
  const std::vector<float> flat = {0,0,0, 1,0,0, 2,1,0, -1,2,0, -2,-1,0};
  lf::chiralGuidance({0,1,2,3, 0,1,2,4, 0,1,3,2}, flat, index, orient);
  if (!index.empty() || !orient.empty()) return 1;

  std::vector<lf::CompAtom> atoms(5);
  for (auto& a : atoms) a.element = 6;
  atoms[0].stereo = true;
  const std::vector<lf::CompBond> bonds = {{4,0,1}, {0,2,1}, {1,0,1}, {0,3,1}};
  const auto keys = lf::chiralKeysOf(atoms, bonds, 0, -1, nullptr, true);
  if (keys.size() != 4 || lf::chiralKeysOf(atoms, bonds).size() != 12) return 2;
  std::vector<int> slots;
  for (const auto& k : keys) slots.insert(slots.end(), k.begin(), k.end());
  const std::vector<float> pos = {0,0,0, 1,1,1, 1,-1,-1, -1,1,-1, -1,-1,1};
  lf::chiralGuidance(slots, pos, index, orient, true);
#if LF_PHYS_GUIDE
  if (index != std::vector<float>{1,2,3,0, 1,2,4,0, 1,3,4,0, 2,3,4,0} ||
      orient != std::vector<float>{-1,1,-1,1}) return 3;
  lf::chiralGuidance(slots, pos, index, orient);
  if (index != std::vector<float>{0,1,2,3} || orient != std::vector<float>{1}) return 4;
#else
  if (!index.empty() || !orient.empty()) return 5;
#endif
  lf::chiralGuidance(slots, flat, index, orient, true);
  if (!index.empty() || !orient.empty()) return 6;
  atoms[4].element = 12;
  if (!lf::chiralKeysOf(atoms, bonds, 0, -1, nullptr, true).empty()) return 7;
  if (lf::chiralKeysOf(atoms, bonds, 0, 4, nullptr, true).size() != 1) return 8;
  return 0;
}
