// Offline regression for non-finite determinant/projection overflow in lf::input::validateStereo.
// c++ -std=c++17 -O1 -fsanitize=address,undefined featurise/input_stereo_overflow_test.cpp -o /tmp/input_stereo_overflow_test && /tmp/input_stereo_overflow_test
#include "chem.h"
#include "input_stereo.h"
#include <cassert>
#include <iostream>
#include <string>

static bool refused(const std::string& cifText, const std::string& reason) {
  try {
    lf::input::validateStereo(lf::input::cif(cifText));
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(reason) != std::string::npos;
  }
  return false;
}

int main() {
  // 1. Coplanar/duplicate finite coords at 1e200 overflow determinant to inf - inf = NaN.
  //    Without !std::isfinite(volume), std::abs(NaN) < 1e-8 is false and NaN < 0 ? "R" : "S" silently accepts "S".
  const std::string tetOverflow =
      "data_TETO\n"
      "_chem_comp.id TETO\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "TETO C1 C 0 S 0.0 0.0 0.0\n"
      "TETO BR1 BR 0 N 1e200 0.0 0.0\n"
      "TETO CL1 CL 0 N 0.0 1e200 1e200\n"
      "TETO F1 F 0 N 0.0 1e200 1e200\n"
      "TETO H1 H 0 N 0.0 0.0 0.0\n"
      "loop_\n"
      "_chem_comp_bond.comp_id\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "TETO C1 BR1 SING\n"
      "TETO C1 CL1 SING\n"
      "TETO C1 F1 SING\n"
      "TETO C1 H1 SING\n";
  assert(refused(tetOverflow, "Degenerate tetrahedral"));

  // 2. Cis (Z) alkene with finite 1e200 coords overflows dot(axis, axis) to +inf -> l = r = NaN -> sign = NaN.
  //    Without !std::isfinite(length)/!std::isfinite(sign), NaN > 0 ? "Z" : "E" silently accepts inverted "E".
  const std::string ezOverflow =
      "data_EZO\n"
      "_chem_comp.id EZO\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "EZO C1 C 0 N 0.0 0.0 0.0\n"
      "EZO C2 C 0 N 1e200 0.0 0.0\n"
      "EZO F1 F 0 N 1e200 1e200 0.0\n"
      "EZO F2 F 0 N 2e200 1e200 0.0\n"
      "loop_\n"
      "_chem_comp_bond.comp_id\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "_chem_comp_bond.pdbx_stereo_config\n"
      "EZO C1 C2 DOUB E\n"
      "EZO C1 F1 SING N\n"
      "EZO C2 F2 SING N\n";
  assert(refused(ezOverflow, "Degenerate double-bond"));

  // 3. Unit-length axis with 1e200 substituent coords: length is finite (1.0), but sign overflows to +inf/NaN.
  const std::string ezSignOverflow =
      "data_EZS\n"
      "_chem_comp.id EZS\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "EZS C1 C 0 N 0.0 0.0 0.0\n"
      "EZS C2 C 0 N 1.0 0.0 0.0\n"
      "EZS F1 F 0 N 0.0 1e200 1e200\n"
      "EZS F2 F 0 N 1.0 1e200 -1e200\n"
      "loop_\n"
      "_chem_comp_bond.comp_id\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "_chem_comp_bond.pdbx_stereo_config\n"
      "EZS C1 C2 DOUB E\n"
      "EZS C1 F1 SING N\n"
      "EZS C2 F2 SING N\n";
  assert(refused(ezSignOverflow, "Degenerate E/Z"));

  std::cout << "input_stereo non-finite overflow tests passed\n";
  return 0;
}
