// Standalone regression test for leading-whitespace handling in featurise/templates.h::cif_detail::parseInt().
// Build and run from repository root:
//   g++ -O2 -std=c++20 -fsanitize=address,undefined -Ifeaturise featurise/templates_parseint_ws_test.cpp -o templates_parseint_ws_test && ./templates_parseint_ws_test
#include <templates.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>

int main() {
  // 1. Direct parity with jsParseInt on leading ASCII whitespace (including quoted CIF numeric tokens).
  assert(lf::cif_detail::parseInt(" 1") == 1.0);
  assert(lf::cif_detail::parseInt("\t-42") == -42.0);
  assert(lf::cif_detail::parseInt("  +123abc") == 123.0);
  assert(lf::cif_detail::parseInt("   123456789012345678") == lf::jsParseInt("   123456789012345678"));
  assert(std::isnan(lf::cif_detail::parseInt("   ")));
  assert(std::isnan(lf::cif_detail::parseInt(" ?")));
  assert(std::isnan(lf::cif_detail::parseInt(" .")));

  // 2. parseCifPolySeq must not drop rows whose quoted _entity_poly_seq.num carries leading whitespace.
  const std::string polyCif =
      "data_test\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n"
      "_entity_poly_seq.num\n"
      "_entity_poly_seq.mon_id\n"
      "1 ' 1' ALA\n"
      "1 \" 2\" GLY\n";
  const auto poly = lf::parseCifPolySeq(polyCif);
  assert(poly.count("1") == 1);
  assert(poly.at("1").size() == 2);
  assert(poly.at("1")[0].first == 1 && poly.at("1")[0].second == "ALA");
  assert(poly.at("1")[1].first == 2 && poly.at("1")[1].second == "GLY");

  // 3. parseCifAtoms must parse quoted leading-whitespace _atom_site.label_seq_id cleanly.
  const std::string atomCif =
      "data_test\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.label_entity_id\n"
      "ATOM CA ALA A ' 5' 5 1.0 2.0 3.0 1\n";
  const auto atoms = lf::parseCifAtoms(atomCif);
  assert(atoms.size() == 1);
  assert(atoms[0].labelSeq == 5.0);

  std::printf("templates_parseint_ws_test: ok\n");
  return 0;
}
