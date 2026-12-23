// CPU-only. Compile with c++ -std=c++17 featurise/esmfold2_conformers_test.cpp
#include "tables.h"
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using Point = std::array<float, 3>;

Point position(const std::string& residue, const std::string& atom) {
  for (const auto& entry : lf::esmfold2Conformers())
    if (residue == entry.residue)
      for (const auto& a : entry.atoms)
        if (atom == a.name) return {float(a.x), float(a.y), float(a.z)};
  throw std::runtime_error("Missing ESMFold2 reference atom " + residue + " " + atom);
}

void check(const std::string& residue, const std::string& atom, const Point& expected) {
  if (position(residue, atom) != expected)
    throw std::runtime_error("ESMFold2 reference precision lost for " + residue + " " + atom);
}
}  // namespace

int main() {
  // Biohub esm 3.5.1 get_ccd_conformer, biohub/ESMFold2 ccd.pkl at
  // 8fc3ff471022fdce52c77030685eb775de0c00a3. Compare the float32 values
  // consumed by ref_pos. Rounding to six significant digits changes all three.
  check("ASN", "N", {-1.33322322f, -1.70995796f, 1.02959287f});
  check("DT", "P", {2.90680814f, 1.97464824f, -1.14285874f});
  check("NAG", "C1", {0.903717399f, -1.26560545f, 0.104755305f});
  std::cout << "ESMFold2 reference coordinates match the Biohub float32 values\n";
}
