// PDB chain letters and a component with a quadruple bond (colabfold-cpp #419), and SMILES cleaning as RDKit's.
//   g++ -std=c++17 -O2 -Wall -Ifeaturise featurise/chain_letters_test.cpp -ldl -pthread -o /tmp/chain_letters_test && /tmp/chain_letters_test
#include "chain_letters.h"
#include "chem.h"
#include "input_stereo.h"
#include <cstdlib>
#include <iostream>

static void require(bool ok, const char* what) { if (!ok) { std::cerr << "FAIL: " << what << "\n"; std::exit(1); } }
static std::string letters(const std::vector<std::string>& ids) { auto v = lf::pdbChainLetters(ids); return std::string(v.begin(), v.end()); }

int main() {
  require(letters({"A", "B"}) == "AB" && letters({"H", "L"}) == "HL", "one-letter ids stay");
  require(letters({"H1", "L1"}) == "AB" && letters({"H", "LL"}) == "HB" && letters({"A", "AB"}) == "AB", "names that did not clash stay");
  require(letters({"AA", "A"}) == "BA" && letters({"AA", "A", "B"}) == "CAB" && letters({"B", "BB"}) == "BA", "names that clashed differ");
  { std::vector<std::string> many; for (int i = 0; i < 70; ++i) many.push_back("c" + std::to_string(i));
    const std::string s = letters(many); require(s[0] == 'A' && s[61] == '9' && s[62] == 'A' && s[69] == 'H', "past 62 chains"); }
  auto charges = [](const char* smiles) { std::string s; for (auto& a : lf::chem::parseSmiles(smiles).atoms) s += std::to_string(a.charge) + " "; return s; };
  // RDKit (2026.09.3) cleans both ends of this one, and the bundles are made to read as RDKit does: keep it
  require(charges("O=N#N") == "-1 1 -1 " && charges("N#N=O") == "-1 1 -1 ", "O=N#N as RDKit");
  require(charges("CN=N#N") == "0 0 1 -1 ", "an azide as before");
  const std::string quad = "data_MOQ\n_chem_comp.id MOQ\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_stereo_config\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\nMO1 MO 0 N 0.0 0.0 0.0\nMO2 MO 0 N 2.1 0.0 0.0\nloop_\n_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\nMO1 MO2 QUAD\n";
  lf::input::validateStereo(lf::input::cif(quad));
  std::cout << "chain_letters_test: ok\n";
}
