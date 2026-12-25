// Standalone regression test for zero-heavy-atom float divide-by-zero UB in featurise/ccd.h::parseCcdComponent().
// Build and run from repository root:
//   g++ -O2 -std=c++20 -fsanitize=address,undefined,float-divide-by-zero -Ifeaturise featurise/ccd_zero_heavy_divzero_test.cpp -o ccd_zero_heavy_divzero_test && ./ccd_zero_heavy_divzero_test
#include <ccd.h>
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

int main() {
  // Hydrogen-only CCD component (e.g., H2 / D2) has heavyIdx.size() == 0.
  // parseCcdComponent() must throw the intended std::runtime_error("H2 has no heavy atoms")
  // rather than evaluating 0.0 / 0.0 during coordinate centering.
  const std::string h2 =
      "data_H2\n"
      "_chem_comp.id H2\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "H2 H1 H 0.0 0.0 0.0\n"
      "H2 H2 H 0.74 0.0 0.0\n";

  bool threw = false;
  try {
    (void)lf::parseCcdComponent(h2);
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("has no heavy atoms") != std::string::npos;
  }
  assert(threw);

  std::printf("ccd_zero_heavy_divzero_test: ok\n");
  return 0;
}
