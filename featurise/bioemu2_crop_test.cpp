// Test the published AtomWorks dimer controls with no weights or GPU.
// c++ -std=c++17 -O0 -pthread featurise/bioemu2_crop_test.cpp -ldl -o /tmp/bioemu2_crop_test
// /tmp/bioemu2_crop_test "$ATOMWORKS_CASES"
#include "bioemu2_physicality.h"
#include <iostream>

int main(int argc, char** argv) {
  using namespace lf;
  namespace ph = bioemu2::physicality;
  if (argc != 2) return 2;
  try {
    for (std::string name : {"bare", "context"}) {
      const auto block = input::cif(input::read(input::fs::path(argv[1]) / "crops" / (name + ".cif")));
      const auto& sites = block.at("atom_site");
      std::map<std::tuple<std::string, int, std::string>, ph::Point> positions;
      for (size_t i = 0; i < sites.at("label_atom_id").size(); ++i) {
        auto key = std::make_tuple(sites.at("label_asym_id")[i], std::stoi(sites.at("auth_seq_id")[i]),
                                   sites.at("label_atom_id")[i]);
        positions[key] = {std::stod(sites.at("Cartn_x")[i]), std::stod(sites.at("Cartn_y")[i]),
                          std::stod(sites.at("Cartn_z")[i])};
      }
      const auto job = bioemu2::jobFromAf3Json(parseJson(R"({"sequences":[
          {"protein":{"id":"A","sequence":"LYIQGGPSPPP"}},
          {"protein":{"id":"B","sequence":"NLYIQWLKDGGPSSGRPPPS"}}]})"));
      auto f = bioemu2::featurise(job, {}, "structure", nullptr, {});
      const std::vector<int> kept{2,3,4,5,10,11,12,13,17,18,19};
      auto numbering = [&](const std::string& chain, int r) {return chain == "A" ? kept.at(r - 1) : r;};
      // Same token positions as the exporter's modelResidueNumbering adjustment.
      for (size_t i = 0; i < kept.size(); ++i) f.ints.at("residue_index")[i] = kept[i] - kept[0];
      const auto topology = ph::metadata(f, job, numbering);
      std::vector<ph::Point> coordinates;
      for (const auto& [chain, r, atom] : f.atomKeys)
        coordinates.push_back(positions.at({chain, numbering(chain, r), atom}));
      ph::Protein protein(topology);
      const auto graph = ph::topology(protein), geometry = ph::geometry(protein, coordinates);
      int peptides = 0;
      for (auto [a,b] : protein.bonds)
        if (protein.resOf[a] != protein.resOf[b]) ++peptides;
      std::cout << name << " peptide links " << peptides << ", bad backbone "
                << geometry.at("bad_bonds_backbone") << ", graph mismatches " << graph.at("bonds_mismatch") << '\n';
      // A has 11 residues in three segments. B has all 20 in one segment.
      if (peptides != 27 || geometry.at("bad_bonds_backbone") || graph.at("bonds_mismatch")) return 1;
      // Losing a real link must still fail the independent topology check.
      auto edge = std::find_if(protein.bonds.begin(), protein.bonds.end(), [&](auto bond) {
        return protein.resOf[bond.first] != protein.resOf[bond.second];
      });
      protein.bonds.erase(edge);
      if (ph::topology(protein).at("bonds_mismatch") != 1) return 1;
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
