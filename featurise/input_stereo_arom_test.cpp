// Offline regression for CIP priority ranking across CCD value_order=AROM bonds in lf::input::validateStereo.
// c++ -std=c++17 -O2 featurise/input_stereo_arom_test.cpp -o /tmp/input_stereo_arom_test && /tmp/input_stereo_arom_test
#include "chem.h"
#include "input_stereo.h"
#include <cassert>
#include <iostream>
#include <string>

static std::string phenylethanolCcd(const char* config) {
  // 1-phenylethanol with value_order=AROM on the phenyl ring.
  // Around C1 at (0,0,0):
  //   O1  at ( 1,  1,  1)  [priority 1]
  //   C2  at ( 1, -1, -1)  [phenyl ipso, priority 2]
  //   C8  at (-1,  1, -1)  [methyl, priority 3]
  //   H1  at (-1, -1,  1)  [priority 4]
  // det(O1-H1, C2-H1, C8-H1) = +16 > 0 -> (S) under input_stereo.h convention.
  return std::string(
      "data_PHE1\n"
      "_chem_comp.id PHE1\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "PHE1 C1 C 0 ") + config + " 0.0 0.0 0.0\n"
      "PHE1 O1 O 0 N 1.0 1.0 1.0\n"
      "PHE1 H2 H 0 N 1.8 1.0 1.0\n"
      "PHE1 C2 C 0 N 1.0 -1.0 -1.0\n"
      "PHE1 C3 C 0 N 2.0 -1.0 -1.0\n"
      "PHE1 C4 C 0 N 2.5 -2.0 -1.0\n"
      "PHE1 C5 C 0 N 2.0 -3.0 -1.0\n"
      "PHE1 C6 C 0 N 1.0 -3.0 -1.0\n"
      "PHE1 C7 C 0 N 0.5 -2.0 -1.0\n"
      "PHE1 C8 C 0 N -1.0 1.0 -1.0\n"
      "PHE1 H3 H 0 N -1.8 1.0 -1.0\n"
      "PHE1 H4 H 0 N -1.0 1.8 -1.0\n"
      "PHE1 H5 H 0 N -1.0 1.0 -1.8\n"
      "PHE1 H1 H 0 N -1.0 -1.0 1.0\n"
      "loop_\n"
      "_chem_comp_bond.comp_id\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "PHE1 C1 O1 SING\n"
      "PHE1 O1 H2 SING\n"
      "PHE1 C1 C2 SING\n"
      "PHE1 C1 C8 SING\n"
      "PHE1 C1 H1 SING\n"
      "PHE1 C8 H3 SING\n"
      "PHE1 C8 H4 SING\n"
      "PHE1 C8 H5 SING\n"
      "PHE1 C2 C3 AROM\n"
      "PHE1 C3 C4 AROM\n"
      "PHE1 C4 C5 AROM\n"
      "PHE1 C5 C6 AROM\n"
      "PHE1 C6 C7 AROM\n"
      "PHE1 C7 C2 AROM\n";
}

static std::string phenylPyridylCcd(const char* config) {
  // Stereocenter C1 bonded to O1 (1), 2-pyridyl C2 (2), phenyl C8 (3), H1 (4), both rings value_order=AROM.
  return std::string(
      "data_PYR1\n"
      "_chem_comp.id PYR1\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "PYR1 C1 C 0 ") + config + " 0.0 0.0 0.0\n"
      "PYR1 O1 O 0 N 1.0 1.0 1.0\n"
      "PYR1 H2 H 0 N 1.8 1.0 1.0\n"
      "PYR1 C2 C 0 N 1.0 -1.0 -1.0\n"
      "PYR1 N3 N 0 N 2.0 -1.0 -1.0\n"
      "PYR1 C4 C 0 N 2.5 -2.0 -1.0\n"
      "PYR1 C5 C 0 N 2.0 -3.0 -1.0\n"
      "PYR1 C6 C 0 N 1.0 -3.0 -1.0\n"
      "PYR1 C7 C 0 N 0.5 -2.0 -1.0\n"
      "PYR1 C8 C 0 N -1.0 1.0 -1.0\n"
      "PYR1 C9 C 0 N -2.0 1.0 -1.0\n"
      "PYR1 C10 C 0 N -2.5 2.0 -1.0\n"
      "PYR1 C11 C 0 N -2.0 3.0 -1.0\n"
      "PYR1 C12 C 0 N -1.0 3.0 -1.0\n"
      "PYR1 C13 C 0 N -0.5 2.0 -1.0\n"
      "PYR1 H1 H 0 N -1.0 -1.0 1.0\n"
      "loop_\n"
      "_chem_comp_bond.comp_id\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "PYR1 C1 O1 SING\n"
      "PYR1 O1 H2 SING\n"
      "PYR1 C1 C2 SING\n"
      "PYR1 C1 C8 SING\n"
      "PYR1 C1 H1 SING\n"
      "PYR1 C2 N3 AROM\n"
      "PYR1 N3 C4 AROM\n"
      "PYR1 C4 C5 AROM\n"
      "PYR1 C5 C6 AROM\n"
      "PYR1 C6 C7 AROM\n"
      "PYR1 C7 C2 AROM\n"
      "PYR1 C8 C9 AROM\n"
      "PYR1 C9 C10 AROM\n"
      "PYR1 C10 C11 AROM\n"
      "PYR1 C11 C12 AROM\n"
      "PYR1 C12 C13 AROM\n"
      "PYR1 C13 C8 AROM\n";
}

int main() {
  // 1. Valid (S)-1-phenylethanol with AROM ring bonds must pass; opposite (R) must fail.
  lf::input::validateStereo(lf::input::cif(phenylethanolCcd("S")));
  bool wrongRejected = false;
  try {
    lf::input::validateStereo(lf::input::cif(phenylethanolCcd("R")));
  } catch (const std::runtime_error& e) {
    wrongRejected = std::string(e.what()).find("conflicts with its reference geometry") != std::string::npos;
  }
  assert(wrongRejected);

  // 2. Stereocenter with two distinct AROM rings (2-pyridyl vs phenyl) must resolve CIP ranks cleanly.
  lf::input::validateStereo(lf::input::cif(phenylPyridylCcd("S")));
  bool wrongPyrRejected = false;
  try {
    lf::input::validateStereo(lf::input::cif(phenylPyridylCcd("R")));
  } catch (const std::runtime_error& e) {
    wrongPyrRejected = std::string(e.what()).find("conflicts with its reference geometry") != std::string::npos;
  }
  assert(wrongPyrRejected);

  std::cout << "CCD AROM bond CIP ranking and validateStereo tests passed\n";
  return 0;
}
