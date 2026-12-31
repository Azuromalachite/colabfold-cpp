// Regression test for featurise/input_stereo.h validateStereo():
//   1. Reject self-loop bonds (u == v).
//   2. Reject duplicate bonds between the same atom pair.
//   3. Reject missing _chem_comp_atom.atom_id or _chem_comp_bond.atom_id_{1,2} with std::runtime_error.
//   4. Valid tetrahedral R-chiral CCD still passes.
#include "folding_input.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

template <class Fn>
void expectRuntimeError(Fn&& fn, const char* needle, const char* label) {
  try {
    fn();
  } catch (const std::out_of_range& e) {
    throw std::runtime_error(std::string(label) + ": threw raw out_of_range instead of runtime_error: " + e.what());
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return;
    throw std::runtime_error(std::string(label) + ": unexpected runtime_error: " + e.what());
  }
  throw std::runtime_error(std::string(label) + ": expected runtime_error containing '" + needle + "'");
}

}  // namespace

int main() {
  // 1. Self-loop bond on an achiral CCD must be rejected.
  {
    const std::string text =
        "data_SL1\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_stereo_config\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "C1 C 0 N 0.0 0.0 0.0\n"
        "O1 O 0 N 1.4 0.0 0.0\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n"
        "_chem_comp_bond.atom_id_2\n"
        "_chem_comp_bond.value_order\n"
        "C1 C1 SING\n"
        "C1 O1 SING\n";
    expectRuntimeError([&] { lf::input::validateStereo(lf::input::cif(text)); },
                       "self-bond", "self-loop bond");
  }

  // 2. Duplicate bond on a 3-neighbor chiral center must be rejected cleanly.
  {
    const std::string text =
        "data_DUP\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_stereo_config\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "C1 C 0 R 0.0 0.0 0.0\n"
        "F1 F 0 N 1.0 1.0 1.0\n"
        "O1 O 0 N 1.0 -1.0 -1.0\n"
        "N1 N 0 N -1.0 1.0 -1.0\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n"
        "_chem_comp_bond.atom_id_2\n"
        "_chem_comp_bond.value_order\n"
        "C1 F1 SING\n"
        "C1 O1 SING\n"
        "C1 N1 SING\n"
        "N1 C1 SING\n";
    expectRuntimeError([&] { lf::input::validateStereo(lf::input::cif(text)); },
                       "Duplicate CCD bond", "duplicate bond");
  }

  // 3. Missing required columns must throw std::runtime_error, not raw map::at std::out_of_range.
  {
    const std::string noAtomId =
        "data_NOAT\n"
        "_chem_comp_atom.type_symbol C\n";
    expectRuntimeError([&] { lf::input::validateStereo(lf::input::cif(noAtomId)); },
                       "missing atom_id", "missing chem_comp_atom.atom_id");

    const std::string noBondId =
        "data_NOBD\n"
        "_chem_comp_atom.atom_id C1\n"
        "_chem_comp_atom.type_symbol C\n"
        "_chem_comp_bond.value_order SING\n";
    expectRuntimeError([&] { lf::input::validateStereo(lf::input::cif(noBondId)); },
                       "missing atom_id_1", "missing chem_comp_bond.atom_id_1");
  }

  // 4. Valid tetrahedral chiral CCD (Br > Cl > F > H, R configuration) still validates cleanly.
  {
    const std::string valid =
        "data_CHIR\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_stereo_config\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "C1 C 0 R 0.0 0.0 0.0\n"
        "BR1 BR 0 N 0.0 1.0 1.0\n"
        "CL1 CL 0 N 1.0 -1.0 0.0\n"
        "F1 F 0 N -1.0 -1.0 0.0\n"
        "H1 H 0 N 0.0 0.0 -1.0\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n"
        "_chem_comp_bond.atom_id_2\n"
        "_chem_comp_bond.value_order\n"
        "C1 BR1 SING\n"
        "C1 CL1 SING\n"
        "C1 F1 SING\n"
        "C1 H1 SING\n";
    lf::input::validateStereo(lf::input::cif(valid));
  }

  std::printf("input_stereo_bounds_test: ok\n");
  return 0;
}
