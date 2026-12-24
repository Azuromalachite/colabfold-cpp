// Minimal CPU stub of rfd4p/src/generate.cuh for header-only oracle unit tests.
#pragma once
#include "../featurise/tables.inc"
#include "../../featurise/jsnum.h"
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace rfd4p {

using lf::jsNumber;

inline std::string inferElement(const std::string& atomName) {
  return atomName.empty() ? "C" : atomName.substr(0, 1);
}

inline bool tokenIsUnindexed(const int* condIndex, int tk) {
  if (!condIndex) return false;
  for (int s = 0; s < 37; ++s) if (condIndex[(size_t)tk * 37 + s]) return false;
  return true;
}

inline std::string unpackString(const int* w, int words) {
  std::string out;
  for (int k = 0; k < words * 4; ++k) {
    const char c = (char)(((uint32_t)w[k / 4] >> (8 * (k % 4))) & 0xffu);
    if (!c) break;
    out += c;
  }
  return out;
}

struct Insertion {
  std::vector<int> target;
  std::vector<int> source;
};

struct AtomRecord {
  bool het = false, unindexedInsertion = false;
  std::string atomName, resName, chain, insCode, element, srcComp = ".";
  int resId = 1, entity = 0, charge = 0;
  double b = NAN, occ = 1.0;
  float x = 0, y = 0, z = 0;
  int token = -1, inAt = -1, condAt = -1, resTok = -1;
  bool atomized = false, crd = false, internal = false;
  bool grafted = false;
  int group = -1, crdAt = -1, intAt = -1;
  std::string ownSrc = ".";
};

}  // namespace rfd4p
