#include "chem.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

int main() {
  // Valid bracket atoms still parse normally.
  {
    auto g = lf::chem::parseSmiles("[13C@@H](F)(Cl)Br");
    assert(g.atoms.size() == 4);
    assert(g.atoms[0].isotope == 13 && g.atoms[0].chirality == 2 && g.atoms[0].hydrogens == 1);
  }
  {
    auto g = lf::chem::parseSmiles("[Fe+3]");
    assert(g.atoms.size() == 1 && g.atoms[0].charge == 3);
  }
  {
    auto g = lf::chem::parseSmiles("[O--]");
    assert(g.atoms.size() == 1 && g.atoms[0].charge == -2);
  }

  // Overflowing integer fields previously threw std::out_of_range from std::stoi or overflowed.
  for (const char* bad : {
           "[999999999999999999C]",
           "[CH999999999999999999]",
           "[C+999999999999999999]",
           "[C:999999999999999999]",
       }) {
    bool threw = false;
    try {
      (void)lf::chem::parseSmiles(bad);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("out-of-range") != std::string::npos;
    }
    assert(threw);
  }

  // Very long bracket atom previously overflowed the stack inside libstdc++ std::regex.
  {
    std::string huge = "[C" + std::string(50000, '+') + "]";
    bool threw = false;
    try {
      (void)lf::chem::parseSmiles(huge);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  // Written atom count cap prevents unbounded allocation.
  {
    std::string many(9000, 'C');
    bool threw = false;
    try {
      (void)lf::chem::parseSmiles(many);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("too many atoms") != std::string::npos;
    }
    assert(threw);
  }

  std::printf("smiles_safety_test: ok\n");
  return 0;
}
