// Standalone regression test for mmCIF `data_` splitting inside `;...;` semicolon text fields
// in featurise/folding_output.h::publishCif() and featurise/ccd.h::ccdFile().
// Build and run from repository root:
//   g++ -O2 -std=c++20 -pthread -fsanitize=address,undefined -Ifeaturise featurise/cif_data_split_semicolon_test.cpp -o cif_data_split_semicolon_test && ./cif_data_split_semicolon_test
#include <folding_output.h>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>
#include <unistd.h>

int main() {
  const std::string ccdBlock =
      "data_MYL\n"
      "_chem_comp.id MYL\n"
      "_chem_comp.name\n"
      ";Custom ligand\n"
      "data_note\n"
      ";\n"
      "_chem_comp.type NON-POLYMER\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "MYL C1 C 0.0 0.0 0.0\n"
      "data_MY2\t# trailing comment after tab\n"
      "_chem_comp.id MY2\n"
      "_chem_comp.type NON-POLYMER\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "MY2 O1 O 0.0 0.0 0.0\n";

  // 1. publishCif() must not split job.userCCD on `data_note` inside a `;...;` field.
  {
    const std::string predCif =
        "data_pred\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "HETATM 1 C C1 MYL A . 1 0.0 0.0 0.0\n";
    auto predicted = lf::input::cif(predCif);

    lf::Json job = lf::input::object();
    lf::input::field(job, "userCCD") = lf::input::value(ccdBlock);
    lf::Json seqs = lf::input::array();
    lf::Json ent = lf::input::object();
    lf::Json lig = lf::input::object();
    lf::input::field(lig, "id") = lf::input::value("A");
    lf::Json codes = lf::input::array();
    codes.a.push_back(lf::input::value("MYL"));
    lf::input::field(lig, "ccdCodes") = std::move(codes);
    lf::input::field(ent, "ligand") = std::move(lig);
    seqs.a.push_back(std::move(ent));
    lf::input::field(job, "sequences") = std::move(seqs);

    lf::input::publishCif(predicted, job, {{"A", "A"}});
    assert(predicted.count("chem_comp") == 1);
    assert(predicted.at("chem_comp").at("id").size() == 1);
    assert(predicted.at("chem_comp").at("id")[0] == "MYL");
    assert(predicted.count("chem_comp_atom") == 1);
    assert(predicted.at("chem_comp_atom").at("atom_id").size() == 1);
    assert(predicted.at("chem_comp_atom").at("atom_id")[0] == "C1");
  }

  // 2. ccdFile() / ccdFileText() must not truncate `MYL` at `\ndata_note` inside `;...;`
  //    and must stop `data_MY2\t...` block key at tab whitespace.
  {
    const std::string tmpPath = "/tmp/cif_data_split_semicolon_" + std::to_string(::getpid()) + ".cif";
    {
      std::ofstream out(tmpPath, std::ios::binary);
      out << ccdBlock;
    }
    const std::string mylText = lf::ccdFileText(tmpPath, "MYL");
    const auto myl = lf::parseCcdComponent(mylText);
    assert(myl.code == "MYL" && myl.atoms.size() == 1 && myl.atoms[0].name == "C1");

    const std::string my2Text = lf::ccdFileText(tmpPath, "MY2");
    const auto my2 = lf::parseCcdComponent(my2Text);
    assert(my2.code == "MY2" && my2.atoms.size() == 1 && my2.atoms[0].name == "O1");
    std::remove(tmpPath.c_str());
  }

  std::printf("cif_data_split_semicolon_test: ok\n");
  return 0;
}
