// Offline regression for comments / semicolon text fields / quoted values mentioning _entity_poly_seq. or
// _pdbx_poly_seq_scheme. in lf::residuesFromCif.
// c++ -std=c++17 -O1 -fsanitize=address,undefined featurise/template_seqtable_comment_test.cpp -o /tmp/template_seqtable_comment_test && /tmp/template_seqtable_comment_test
#include "templates.h"
#include <cassert>
#include <iostream>
#include <string>

static std::string templateCifWithPrefix(const std::string& extra) {
  return "data_T\n" + extra +
         "loop_\n"
         "_atom_site.group_PDB\n"
         "_atom_site.label_atom_id\n"
         "_atom_site.label_comp_id\n"
         "_atom_site.label_asym_id\n"
         "_atom_site.label_entity_id\n"
         "_atom_site.label_seq_id\n"
         "_atom_site.auth_asym_id\n"
         "_atom_site.auth_seq_id\n"
         "_atom_site.Cartn_x\n"
         "_atom_site.Cartn_y\n"
         "_atom_site.Cartn_z\n"
         "_atom_site.occupancy\n"
         "_atom_site.pdbx_PDB_model_num\n"
         "ATOM CA ALA A 1 10 A 10 0.0 0.0 0.0 1.0 1\n"
         "ATOM CA GLY A 1 20 A 20 3.8 0.0 0.0 1.0 1\n";
}

int main() {
  // 1. Comment mentioning _entity_poly_seq. must not suppress sequential renumbering.
  {
    auto s = lf::residuesFromCif(templateCifWithPrefix("# stripped _entity_poly_seq. table\n"), nullptr);
    assert(s.counted == 2);
    assert(s.residues.size() == 2 && s.residues[0].labelSeq == 1 && s.residues[1].labelSeq == 2);
  }

  // 2. Semicolon text field mentioning _entity_poly_seq. must not suppress sequential renumbering.
  {
    auto s = lf::residuesFromCif(
        templateCifWithPrefix("_struct.title\n;\n_entity_poly_seq. omitted during trimming\n;\n"), nullptr);
    assert(s.counted == 2);
    assert(s.residues.size() == 2 && s.residues[0].labelSeq == 1 && s.residues[1].labelSeq == 2);
  }

  // 3. Quoted tag value mentioning _pdbx_poly_seq_scheme. must not suppress sequential renumbering.
  {
    auto s = lf::residuesFromCif(
        templateCifWithPrefix("_struct.title 'no _pdbx_poly_seq_scheme. present'\n"), nullptr);
    assert(s.counted == 2);
    assert(s.residues.size() == 2 && s.residues[0].labelSeq == 1 && s.residues[1].labelSeq == 2);
  }

  // 4. Genuine _entity_poly_seq. loop must still disable renumbering (counted == 0, original labelSeq 10, 20 kept).
  {
    auto s = lf::residuesFromCif(
        templateCifWithPrefix(
            "loop_\n"
            "_entity_poly_seq.entity_id\n"
            "_entity_poly_seq.num\n"
            "_entity_poly_seq.mon_id\n"
            "1 10 ALA\n"
            "1 20 GLY\n"),
        nullptr);
    assert(s.counted == 0);
    assert(s.residues.size() == 2 && s.residues[0].labelSeq == 10 && s.residues[1].labelSeq == 20);
  }

  std::cout << "residuesFromCif sequence-table tag detection tests passed\n";
  return 0;
}
