// g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/ccd_bounds_test.cpp -o /tmp/ccd_bounds_test && /tmp/ccd_bounds_test
#include "ccd.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

static std::string makeCcd(const std::string& charge, const std::string& x1, const std::string& x2) {
  return
      "data_TST\n"
      "_chem_comp.id TST\n"
      "_chem_comp.type NON-POLYMER\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C " + charge + " N N " + x1 + " 0.0 0.0\n"
      "C2 C 0 N N " + x2 + " 1.5 0.0\n"
      "#\n";
}

static void expectThrows(const std::string& cif, const char* what) {
  bool threw = false;
  try {
    (void)lf::parseCcdComponent(cif);
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "expected throw for %s\n", what);
    assert(false);
  }
}

int main() {
  // Valid CCD with normal charge and missing '?' charge succeeds.
  {
    auto ok = lf::parseCcdComponent(makeCcd("-1", "0.0", "1.5"));
    assert(ok.atoms.size() == 2 && ok.atoms[0].charge == -1.0);
    assert(ok.graph.charges.size() == 2 && ok.graph.charges[0] == -1);
    auto qmark = lf::parseCcdComponent(makeCcd("?", "0.0", "1.5"));
    assert(qmark.atoms[0].charge == 0.0 && qmark.graph.charges[0] == 0);
  }

  // Overflowing charge (1e300 caused float-cast-overflow UB in (int)std::trunc(v)) must throw cleanly.
  expectThrows(makeCcd("1e300", "0.0", "1.5"), "charge 1e300");
  expectThrows(makeCcd("-999", "0.0", "1.5"), "charge -999");
  // A charge that is no number is 0 (atomworks' unknown_charge_policy "zero").
  {
    auto bad = lf::parseCcdComponent(makeCcd("bad", "0.0", "1.5"));
    assert(bad.atoms[0].charge == 0.0 && bad.graph.charges[0] == 0);
  }

  // Coordinates exceeding FLT_MAX must throw cleanly instead of overflowing float downstream.
  expectThrows(makeCcd("0", "1e308", "0.0"), "coord 1e308");
  expectThrows(makeCcd("0", "1e40", "-1e40"), "coord 1e40");

  std::printf("ccd_bounds_test: ok\n");
  return 0;
}
