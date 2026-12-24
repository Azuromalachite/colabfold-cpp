#include "chem.h"
#include "folding_output.h"
#include <iostream>

using namespace lf::input;

static Block publish(const Block& component) {
  auto job = object();
  field(job, "userCCD") = value(serialize(component, "ETO"));
  Block out;
  out["atom_site"] = {{"id", {"1"}}, {"label_asym_id", {"L"}}, {"auth_seq_id", {"1"}},
      {"label_comp_id", {"ETO"}}, {"label_atom_id", {"C1"}}, {"Cartn_x", {"0"}}, {"Cartn_y", {"0"}}, {"Cartn_z", {"0"}}};
  out["chem_comp_atom"] = {{"comp_id", {"ALA", "ETO"}}, {"atom_id", {"CA", "old"}}};
  publishCif(out, job, {{"L","L"}});
  return out;
}

int main() {
  try {
    Block ccd;
    ccd["chem_comp"]["id"] = {"ETO"};
    ccd["chem_comp_atom"] = {{"atom_id", {"C1","C2","O1"}}, {"type_symbol", {"C","C","O"}},
        {"model_Cartn_x", {"0","1.5","2"}}, {"model_Cartn_y", {"0","0","1.3"}}, {"model_Cartn_z", {"0","0","0"}},
        {"comp_id", {"ETO","ETO","ETO"}}};
    ccd["chem_comp_bond"] = {{"atom_id_1", {"C1","C2"}}, {"atom_id_2", {"C2","O1"}},
        {"value_order", {"SING","SING"}}, {"comp_id", {"ETO","ETO"}}};
    const auto expected = publish(ccd);
    const auto& atoms = expected.at("chem_comp_atom");
    if (atoms.at("comp_id") != std::vector<std::string>{"ALA","ETO","ETO","ETO"} ||
        atoms.at("atom_id") != std::vector<std::string>{"CA","C1","C2","O1"} || expected.at("chem_comp_bond") != ccd.at("chem_comp_bond"))
      throw std::runtime_error("Explicit component merge changed unrelated rows or lost chemistry");
    for (bool atom : {true, false}) for (bool bond : {true, false}) {
      auto abbreviated = ccd;
      if (!atom) abbreviated.at("chem_comp_atom").erase("comp_id");
      if (!bond) abbreviated.at("chem_comp_bond").erase("comp_id");
      if (publish(abbreviated) != expected) throw std::runtime_error("Missing child comp_id changed publication");
    }
    for (const auto* category : {"chem_comp_atom", "chem_comp_bond"}) {
      auto invalid = ccd;
      invalid.at(category).at("comp_id").back() = "ALA";
      try { publish(invalid); }
      catch (const std::runtime_error&) { continue; }
      throw std::runtime_error("Accepted an inconsistent child comp_id");
    }
    std::cout << "Single-component userCCD publication passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
