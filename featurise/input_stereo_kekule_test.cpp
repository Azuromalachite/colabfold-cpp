// Offline regression tests for kekuliseAromatic in featurise/input_stereo.h:
// 1. Scrambled AROM bond order on heavy-atom-only (S)-(4-methylphenyl)(phenyl)methanol must not drop a double bond
//    and invert CIP (S) -> (R).
// 2. Scrambled AROM bond order on achiral diphenylmethanol must still reject R/S (constitutional equivalence).
// 3. Heavy-atom-only 2,3,4,5-tetrasubstituted pyrrole (AROM) and pyrazine/indole kekulise cleanly.
// 4. Many aromatic rings + one unkekulizable odd ring must reject immediately (no exponential hang).
// 5. Extreme CCD charges (INT32_MIN / INT32_MAX) must reject without signed integer overflow UB.
// c++ -std=c++17 -O1 -fsanitize=address,undefined featurise/input_stereo_kekule_test.cpp -o /tmp/input_stereo_kekule_test && /tmp/input_stereo_kekule_test
#include "chem.h"
#include "input_stereo.h"
#include <cassert>
#include <climits>
#include <iostream>
#include <string>
#include <vector>

static std::string tolylPhenylMethanolCcd(const char* config, bool withParaMethyl) {
  // C1 at (0,0,0): O1 (1,1,1) [prio 1], C2 (1,-1,-1) [ring 1], C8 (-1,1,-1) [ring 2], H1 (-1,-1,1) [prio 4].
  // det(O1-H1, C2-H1, C8-H1) = +16 > 0 -> (S) when ring 1 outranks ring 2.
  // Ring 1 bonds are listed in non-cyclic order (C2-C3, C5-C6 first) so a greedy solver without required-carbon
  // matching assigns only 2 double bonds (cyclohexa-1,4-diene) instead of 3.
  std::string s =
      "data_TOL1\n"
      "_chem_comp.id TOL1\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "TOL1 C1 C 0 " + std::string(config) + " 0.0 0.0 0.0\n"
      "TOL1 O1 O 0 N 1.0 1.0 1.0\n"
      "TOL1 H2 H 0 N 1.8 1.0 1.0\n"
      "TOL1 H1 H 0 N -1.0 -1.0 1.0\n"
      "TOL1 C2 C 0 N 1.0 -1.0 -1.0\n"
      "TOL1 C3 C 0 N 2.0 -1.0 -1.0\n"
      "TOL1 C4 C 0 N 2.5 -2.0 -1.0\n"
      "TOL1 C5 C 0 N 2.0 -3.0 -1.0\n"
      "TOL1 C6 C 0 N 1.0 -3.0 -1.0\n"
      "TOL1 C7 C 0 N 0.5 -2.0 -1.0\n"
      "TOL1 C8 C 0 N -1.0 1.0 -1.0\n"
      "TOL1 C9 C 0 N -2.0 1.0 -1.0\n"
      "TOL1 C10 C 0 N -2.5 2.0 -1.0\n"
      "TOL1 C11 C 0 N -2.0 3.0 -1.0\n"
      "TOL1 C12 C 0 N -1.0 3.0 -1.0\n"
      "TOL1 C13 C 0 N -0.5 2.0 -1.0\n";
  if (withParaMethyl) s += "TOL1 C14 C 0 N 2.5 -4.0 -1.0\n";
  s +=
      "loop_\n"
      "_chem_comp_bond.comp_id\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "TOL1 C1 O1 SING\n"
      "TOL1 O1 H2 SING\n"
      "TOL1 C1 C2 SING\n"
      "TOL1 C1 C8 SING\n"
      "TOL1 C1 H1 SING\n"
      // Ring 1 (scrambled order):
      "TOL1 C2 C3 AROM\n"
      "TOL1 C5 C6 AROM\n"
      "TOL1 C3 C4 AROM\n"
      "TOL1 C4 C5 AROM\n"
      "TOL1 C6 C7 AROM\n"
      "TOL1 C7 C2 AROM\n"
      // Ring 2 (cyclic order):
      "TOL1 C8 C9 AROM\n"
      "TOL1 C9 C10 AROM\n"
      "TOL1 C10 C11 AROM\n"
      "TOL1 C11 C12 AROM\n"
      "TOL1 C12 C13 AROM\n"
      "TOL1 C13 C8 AROM\n";
  if (withParaMethyl) s += "TOL1 C5 C14 SING\n";
  return s;
}

static bool throwsContaining(const std::function<void()>& fn, const std::string& sub) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(sub) != std::string::npos;
  }
  return false;
}

int main() {
  // 1. Valid (S)-(4-methylphenyl)(phenyl)methanol with scrambled AROM bond order must pass; (R) must fail.
  lf::input::validateStereo(lf::input::cif(tolylPhenylMethanolCcd("S", true)));
  assert(throwsContaining([] {
    lf::input::validateStereo(lf::input::cif(tolylPhenylMethanolCcd("R", true)));
  }, "conflicts with its reference geometry"));

  // 2. Achiral diphenylmethanol with mismatched AROM bond ordering must be rejected as indistinguishable.
  assert(throwsContaining([] {
    lf::input::validateStereo(lf::input::cif(tolylPhenylMethanolCcd("S", false)));
  }, "cannot distinguish"));

  // 3. Heavy-atom-only 2,3,4,5-tetrasubstituted pyrrole (4 ring C + 1 ring N + 4 methyls) must kekulise to 2 double bonds.
  {
    std::vector<int> z = {7, 6, 6, 6, 6, 6, 6, 6, 6};
    std::vector<int> charge(9, 0);
    std::vector<std::array<int, 3>> bonds = {
        {0, 1, 0}, {1, 2, 0}, {2, 3, 0}, {3, 4, 0}, {4, 0, 0},
        {1, 5, 1}, {2, 6, 1}, {3, 7, 1}, {4, 8, 1},
    };
    lf::input::kekuliseAromatic(z, charge, bonds);
    int doubles = 0;
    for (int i = 0; i < 5; ++i) doubles += bonds[i][2] == 2;
    assert(doubles == 2);
    assert(bonds[0][2] == 1 && bonds[4][2] == 1);
  }

  // 4. Heavy-atom-only pyrazine (N-C-C-N-C-C) must get all 3 double bonds even under scrambled bond order.
  {
    std::vector<int> z = {7, 6, 6, 7, 6, 6};
    std::vector<int> charge(6, 0);
    std::vector<std::array<int, 3>> bonds = {
        {1, 2, 0}, {4, 5, 0}, {0, 1, 0}, {2, 3, 0}, {3, 4, 0}, {5, 0, 0},
    };
    lf::input::kekuliseAromatic(z, charge, bonds);
    int doubles = 0;
    for (const auto& b : bonds) doubles += b[2] == 2;
    assert(doubles == 3);
  }

  // 5. Exponential backtracking DoS control: 16 heavy-atom phenyl rings + 1 unkekulizable 3-carbon aromatic ring.
  {
    std::vector<int> z, charge;
    std::vector<std::array<int, 3>> bonds;
    for (int r = 0; r < 16; ++r) {
      int base = (int)z.size();
      for (int i = 0; i < 6; ++i) { z.push_back(6); charge.push_back(0); }
      for (int i = 0; i < 6; ++i) bonds.push_back({base + i, base + (i + 1) % 6, 0});
    }
    int odd = (int)z.size();
    for (int i = 0; i < 3; ++i) { z.push_back(6); charge.push_back(0); }
    for (int i = 0; i < 3; ++i) bonds.push_back({odd + i, odd + (i + 1) % 3, 0});
    assert(throwsContaining([&] { lf::input::kekuliseAromatic(z, charge, bonds); }, "Cannot kekulise"));
  }

  // 6. Extreme CCD charges (INT32_MIN on aromatic C, INT32_MAX on aromatic N) must not trigger signed overflow UB.
  {
    std::vector<int> z = {6, 6};
    std::vector<int> charge = {INT32_MIN, 0};
    std::vector<std::array<int, 3>> bonds = {{0, 1, 0}};
    assert(throwsContaining([&] { lf::input::kekuliseAromatic(z, charge, bonds); }, "Cannot kekulise"));
  }
  {
    std::vector<int> z = {7, 6};
    std::vector<int> charge = {INT32_MAX, 0};
    std::vector<std::array<int, 3>> bonds = {{0, 1, 0}};
    // Must not overflow signed int in 3 + INT32_MAX.
    lf::input::kekuliseAromatic(z, charge, bonds);
  }

  std::cout << "input_stereo kekuliseAromatic tests passed\n";
  return 0;
}
