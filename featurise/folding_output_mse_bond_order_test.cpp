#include "chem.h"
#include "folding_output.h"
#include <iostream>

using namespace lf::input;

// Like the native writer, emit the link without an order, here with the Cys first.
static std::string order(const lf::Json& job, int residue, const std::string& comp, const std::string& atom) {
  Block out;
  out["atom_site"] = {{"id", {"1","2"}}, {"label_asym_id", {"A","B"}}, {"auth_seq_id", {std::to_string(residue),"105"}},
      {"label_comp_id", {comp,"CYS"}}, {"label_atom_id", {atom,"SG"}}, {"type_symbol", {atom == "SE" ? "SE" : "S","S"}},
      {"Cartn_x", {"1","2"}}, {"Cartn_y", {"0","0"}}, {"Cartn_z", {"0","0"}}};
  auto& link = out["struct_conn"];
  link = {{"id", {"1"}}, {"conn_type_id", {"covale"}},
      {"ptnr1_label_asym_id", {"B"}}, {"ptnr1_auth_seq_id", {"105"}}, {"ptnr1_label_atom_id", {"SG"}},
      {"ptnr2_label_asym_id", {"A"}}, {"ptnr2_auth_seq_id", {std::to_string(residue)}}, {"ptnr2_label_atom_id", {atom}}};
  const auto sites = out.at("atom_site");
  publishCif(out, job, {{"A","A"},{"B","B"}});
  if (out.at("atom_site") != sites || at(link, "ptnr2_label_atom_id", 0) != atom)
    throw std::runtime_error("Publication changed an emitted endpoint");
  return at(link, "pdbx_value_order", 0);
}

int main() {
  try {
    auto job = json(R"({"sequences":[{"protein":{"id":"A","sequence":"AMM",
        "modifications":[{"ptmPosition":2,"ptmType":"MSE"}]}},{"protein":{"id":"B","sequence":"C"}}],
        "residueNumbering":{"A":[11,42,83],"B":[105]},"bondedAtomPairs":[[["A",2,"SE"],["B",1,"SG"]]],
        "bondedAtomTypes":["covale"],"bondedAtomOrders":["sing"]})");
    if (order(job, 42, "MET", "SD") != "sing") throw std::runtime_error("Converted MSE lost its single bond");
    if (order(job, 42, "MSE", "SE") != "sing" || order(job, 42, "MSE", "SD") != "?")
      throw std::runtime_error("Unconverted selenium was aliased");
    const auto ligand = json(R"({"sequences":[{"ligand":{"id":"A","ccdCodes":["MSE"]}},{"protein":{"id":"B","sequence":"C"}}],
        "residueNumbering":{"B":[105]},"bondedAtomPairs":[[["A",1,"SE"],["B",1,"SG"]]],"bondedAtomOrders":["sing"]})");
    if (order(ligand, 1, "MET", "SD") != "sing" || order(ligand, 1, "MSE", "SE") != "sing")
      throw std::runtime_error("Free MSE ligand lost its order");
    auto& pairs = field(job, "bondedAtomPairs");
    pairs = json(R"([[["A",3,"SE"],["B",1,"SG"]]])");
    if (order(job, 83, "MET", "SD") != "?") throw std::runtime_error("SE matched an ordinary methionine");
    pairs = json(R"([[["A",3,"SD"],["B",1,"SG"]]])");
    if (order(job, 83, "MET", "SD") != "sing") throw std::runtime_error("Explicit SD lost its order");

    pairs = json(R"([[["A",2,"SE"],["B",1,"SG"]],[["B",1,"SG"],["A",2,"SD"]]])");
    field(job, "bondedAtomTypes") = json(R"(["covale","covale"])");
    field(job, "bondedAtomOrders") = json(R"(["sing","doub"])");
    bool refused = false;
    try { order(job, 42, "MET", "SD"); }
    catch (const std::runtime_error& e) { refused = std::string(e.what()) == "Conflicting input bond metadata"; }
    if (!refused) throw std::runtime_error("Conflicting orders on a converted endpoint were accepted");
    std::cout << "MSE bond order publication passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
