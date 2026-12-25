// Regression test for order-independent aromatic CIP ranking (IUPAC P-92.1.4.4) in input_stereo.h.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread -Ifeaturise featurise/input_stereo_arom_cip_test.cpp -o /tmp/input_stereo_arom_cip_test
#include "smiles_standardise.h"
#include "input_stereo.h"
#include <iostream>
#include <string>
#include <vector>

namespace {

enum class Pair { Equal, Methyl, Imine, Alkene };

// A is 2-pyridyl, optionally methylated para to the attachment. For R/S,
// det(O-H, A0-H, B0-H) = +16. For E/Z, A0 and F lie on the same side.
std::string makePyridylCcd(Pair pair, char label, int swapMask) {
  const bool ez = label == 'E' || label == 'Z';
  const bool twoRings = pair == Pair::Equal || pair == Pair::Methyl;
  std::string text = R"(data_PYR
_chem_comp.id PYR
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
PYR C C 0 )";
  text += ez ? 'N' : label;
  text += " 0 0 0\n";
  if (ez) text += "PYR Y C 0 N 0 0 1.35\nPYR F F 0 N 0.8 -0.8 2\nPYR H H 0 N -0.7 0.7 2\n";
  else text += "PYR O O 0 N 1 1 1\nPYR HO H 0 N 1.9 1 1\nPYR H H 0 N -1 -1 1\n";
  text += R"(PYR A0 C 0 N 1 -1 -1
PYR A1 N 0 N 2.4 -1 -1
PYR A2 C 0 N 3.1 -2.2 -1
PYR A3 C 0 N 2.4 -3.4 -1
PYR A4 C 0 N 1 -3.4 -1
PYR A5 C 0 N 0.3 -2.2 -1
PYR B0 C 0 N -1 1 -1
PYR B1 N 0 N -2.4 1 -1
)";
  if (twoRings) {
    text += R"(PYR B2 C 0 N -3.1 2.2 -1
PYR B3 C 0 N -2.4 3.4 -1
PYR B4 C 0 N -1 3.4 -1
PYR B5 C 0 N -0.3 2.2 -1
)";
  } else {
    text += "PYR B2 C 0 N -0.3 2.2 -1\n";
    if (pair == Pair::Alkene) text += "PYR B3 O 0 N -3.1 2.2 -1\n";
  }
  if (pair == Pair::Methyl) text += "PYR M C 0 N 3.1 -4.7 -1\n";
  text += R"(loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_stereo_config
PYR C A0 SING N
PYR C B0 SING N
)";
  if (ez) {
    text += "PYR Y F SING N\nPYR Y H SING N\nPYR C Y DOUB ";
    text += label;
    text += '\n';
  } else {
    text += "PYR C O SING N\nPYR O HO SING N\nPYR C H SING N\n";
  }
  if (pair == Pair::Methyl) text += "PYR A3 M SING N\n";
  if (pair == Pair::Imine) text += "PYR B0 B1 DOUB N\nPYR B0 B2 SING N\n";
  if (pair == Pair::Alkene) text += "PYR B0 B1 SING N\nPYR B1 B3 SING N\nPYR B0 B2 DOUB N\n";
  for (int r = 0; r < (twoRings ? 2 : 1); ++r) {
    const std::string prefix = r ? "B" : "A";
    std::vector<std::string> rows;
    for (int i = 0; i < 6; ++i)
      rows.push_back("PYR " + prefix + std::to_string(i) + " " + prefix + std::to_string((i + 1) % 6) + " AROM N\n");
    if (swapMask & (1 << r)) std::swap(rows.front(), rows.back());
    for (const auto& row : rows) text += row;
  }
  return text;
}

}  // namespace

int main() {
  int checks = 0;
  int failures = 0;
  auto checkCcd = [&](Pair pair, const std::string& labels, char expected) {
    const int variants = pair == Pair::Imine || pair == Pair::Alkene ? 2 : 4;
    for (int mask = 0; mask < variants; ++mask) {
      for (char label : labels) {
        ++checks;
        std::string error;
        try { lf::input::validateCcdReferences(makePyridylCcd(pair, label, mask)); }
        catch (const std::runtime_error& e) { error = e.what(); }
        const bool ok = !expected
                            ? error.find("cannot distinguish") != std::string::npos
                            : (label == expected ? error.empty()
                                                 : error.find("conflicts with its reference geometry") != std::string::npos);
        if (!ok) {
          std::cerr << "CCD pair=" << static_cast<int>(pair) << " mask=" << mask << " " << label
                    << ": " << (error.empty() ? "accepted" : error) << '\n';
          ++failures;
        }
      }
    }
  };

  checkCcd(Pair::Equal, "RS", 0);
  checkCcd(Pair::Equal, "EZ", 0);
  checkCcd(Pair::Methyl, "RS", 'S');
  checkCcd(Pair::Methyl, "EZ", 'Z');
  // [N,(N),C] > [N,(6.5),C] > [N,C,(C)] tests both sides of the half-integer duplicate priority.
  checkCcd(Pair::Imine, "RS", 'R');
  checkCcd(Pair::Alkene, "RS", 'S');

  if (failures) {
    std::cerr << failures << "/" << checks << " aromatic CIP checks failed\n";
    return 1;
  }
  std::cout << "input_stereo_arom_cip_test: ok (" << checks << " checks)\n";
  return 0;
}
