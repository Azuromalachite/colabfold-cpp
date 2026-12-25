#include "ccd.h"
#include "job.h"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
  using namespace lf;

  // 1. splitCifDataBlocks must ignore `data_` lines inside `;...;` multiline text blocks.
  const std::string twoBlocksWithDecoy =
      "data_AAA\n"
      "# _chem_comp.id FAKE_COMMENT\n"
      "_chem_comp.id AAA\n"
      "_chem_comp.name\n"
      ";Long name mentioning\n"
      "data_DECOY_INSIDE_SEMI\n"
      "_chem_comp.id DECOY_INSIDE_SEMI\n"
      ";\n"
      "_chem_comp.type\n"
      ";D-saccharide, alpha linking\n"
      ";\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0 N N 0.0 0.0 0.0\n"
      "O1 O 0 Y N 1.4 0.0 0.0\n"
      "data_BBB\n"
      "_chem_comp.id\n"
      "BBB\n"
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
      "C1 C 0 N N 0.0 0.0 0.0\n";

  const auto blocks = splitCifDataBlocks(twoBlocksWithDecoy);
  assert(blocks.size() == 2);
  const auto codes = userCcdCodes(twoBlocksWithDecoy);
  assert(codes.size() == 2 && codes[0] == "AAA" && codes[1] == "BBB");

  // 2. cifValue & parseCcdComponent skip comments/semicolon decoys and read multiline/next-line values.
  assert(cifValue(blocks[0], "_chem_comp.id") == "AAA");
  assert(cifValue(blocks[1], "_chem_comp.id") == "BBB");
  Component aaa = parseCcdComponent(blocks[0]);
  assert(aaa.code == "AAA");
  assert(aaa.glycan == true);
  assert(aaa.atoms.size() == 2);

  // 3. loopOf reads semicolon multiline cells cleanly inside a loop and single-item category.
  const std::string loopSemi =
      "data_T\n"
      "loop_\n"
      "_demo.k\n"
      "_demo.v\n"
      "a\n"
      ";line one\n"
      "data_not_a_block\n"
      "line two\n"
      ";\n"
      "b plain\n";
  CifLoop l = loopOf(loopSemi, "_demo");
  assert(l.rows.size() == 2);
  assert(l.rows[0][0] == "a");
  assert(l.rows[0][1] == "line one\ndata_not_a_block\nline two");
  assert(l.rows[1][0] == "b" && l.rows[1][1] == "plain");

  // 4. Unterminated semicolon text block throws explicitly instead of silently truncating.
  bool threw = false;
  try {
    (void)loopOf("data_T\nloop_\n_demo.k\n;unterminated\n", "_demo");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);

  std::cout << "ccd_multiline_test: ok\n";
  return 0;
}
