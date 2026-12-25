#include "bioemu2_features.h"
#include "bioemu2_steering.h"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
  using namespace lf;

  // 1. BioEmu2 rejects cyclic polymer chains explicitly instead of silently dropping the cyclic flag.
  {
    const Json jobDoc = parseJson(R"({
      "name": "cyc",
      "sequences": [{"protein": {"id": "A", "sequence": "ACDEF", "cyclic": true}}]
    })");
    bool threw = false;
    try {
      (void)bioemu2::jobFromAf3Json(jobDoc);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("cyclic") != std::string::npos;
    }
    assert(threw);
  }

  // 2. BioEmu2 rejects protein templates explicitly because it has no template stack.
  {
    const Json jobDoc = parseJson(R"({
      "name": "tmpl",
      "sequences": [{"protein": {"id": "A", "sequence": "ACDEF", "templates": [{"mmcif": "data_x"}]}}]
    })");
    bool threw = false;
    try {
      (void)bioemu2::jobFromAf3Json(jobDoc);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("template") != std::string::npos;
    }
    assert(threw);
  }

  // 3. Job userCCD is parsed into job.userCcd and resolved by featurise() & ligandTables()
  //    even when the fallback CcdReader returns empty.
  {
    const Json jobDoc = parseJson(R"({
      "name": "userccd",
      "userCCD": "data_U99\n_chem_comp.id U99\n_chem_comp.type NON-POLYMER\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_stereo_config\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C 0 N N 0.0 0.0 0.0\nO1 O 0 N N 1.4 0.0 0.0\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\nC1 O1 SING N\n",
      "sequences": [
        {"protein": {"id": "A", "sequence": "ACDE"}},
        {"ligand": {"id": "B", "ccdCodes": ["U99"]}}
      ]
    })");
    bioemu2::Job job = bioemu2::jobFromAf3Json(jobDoc);
    assert(job.userCcd.count("U99") == 1);
    bioemu2::CcdReader emptyCcd = [](const std::string&) { return std::string(); };
    std::map<std::string, bioemu2::Template> emptySmiles;
    bioemu2::Features F = bioemu2::featurise(job, emptyCcd, "structure", nullptr, emptySmiles);
    assert(F.tokens == 6);  // 4 protein residues + 2 heavy atoms of U99
    bioemu2::LigandTables L = bioemu2::ligandTables(F, emptyCcd, &job.userCcd);
    assert(!L.boundsI.empty());
  }

  std::cout << "bioemu2_userccd_guards_test: ok\n";
  return 0;
}
