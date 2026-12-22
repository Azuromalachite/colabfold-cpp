#include "chem.h"
#include "folding_output.h"
#include <iostream>

int main() {
  using namespace lf::input;
  try {
    const auto job = json(R"({"sequences":[{"protein":{"id":"X","sequence":"CCC"}},
        {"protein":{"id":"Y","sequence":"C"}},{"rna":{"id":"Z","sequence":"ACG"}}],
        "residueNumbering":{"X":[101,205,909],"Y":[12],"Z":[1,6,30]}})");
    Block output;
    auto& sites = output["atom_site"];
    auto atom = [&](const std::string& chain, int residue, const std::string& name, const std::string& comp) {
      sites["id"].push_back(std::to_string(sites["id"].size()+1));
      sites["label_asym_id"].push_back(chain);
      sites["auth_seq_id"].push_back(std::to_string(residue));
      sites["label_atom_id"].push_back(name);
      sites["label_comp_id"].push_back(comp);
      sites["type_symbol"].push_back(name.substr(0,1));
      for (const auto* axis : {"Cartn_x", "Cartn_y", "Cartn_z"}) sites[axis].push_back("1.25");
    };
    for (int residue : {101,205,909}) for (const auto* name : {"N","C","SG"}) atom("X",residue,name,"CYS");
    for (const auto* name : {"N","C","SG"}) atom("Y",12,name,"CYS");
    for (int residue : {1,6,30}) for (const auto* name : {"P","O3'"}) atom("Z",residue,name,"A");
    const auto originalSites = sites;
    auto& links = output["struct_conn"];
    auto link = [&](const std::string& id, Endpoint a, Endpoint b, const std::string& order = "sing") {
      links["id"].push_back(id); links["conn_type_id"].push_back("covale"); links["pdbx_value_order"].push_back(order);
      for (const auto& [prefix, end] : {std::pair{"ptnr1_",a}, std::pair{"ptnr2_",b}}) {
        links[std::string(prefix)+"label_asym_id"].push_back(std::get<0>(end));
        links[std::string(prefix)+"auth_seq_id"].push_back(std::to_string(std::get<1>(end)));
        links[std::string(prefix)+"label_atom_id"].push_back(std::get<2>(end));
      }
    };
    link("peptide", {"X",101,"C"}, {"X",205,"N"});
    link("reversed_peptide", {"X",909,"N"}, {"X",205,"C"});
    link("cycle", {"X",909,"C"}, {"X",101,"N"});
    link("gap", {"X",101,"C"}, {"X",909,"N"});
    link("crosschain", {"X",101,"C"}, {"Y",12,"N"});
    link("disulfide", {"X",101,"SG"}, {"X",909,"SG"});
    link("crosschain_disulfide", {"X",101,"SG"}, {"Y",12,"SG"});
    link("non_single", {"X",101,"C"}, {"X",205,"N"}, "doub");
    link("phosphodiester", {"Z",1,"O3'"}, {"Z",6,"P"});
    link("rna_cycle", {"Z",30,"O3'"}, {"Z",1,"P"});
    const auto raw = output;
    publishCif(output, job, {{"X","X"},{"Y","Y"},{"Z","Z"}});
    const std::vector<std::string> expected{"cycle","gap","crosschain","disulfide","crosschain_disulfide","non_single","rna_cycle"};
    if (output.at("struct_conn").at("id") != expected || output.at("atom_site") != originalSites)
      throw std::runtime_error("Unexpected connection filtering or changed atom data");
    if (output.at("struct_conn").at("conn_type_id") != std::vector<std::string>{"covale","covale","covale","disulf","disulf","covale","covale"})
      throw std::runtime_error("Incorrect disulfide classification");
    // A cropped structural chain can have adjacent positions without a bond.
    // Keep an unexpected native edge visible instead of making it implicit.
    auto structural = job;
    field(structural, "_bondsAreTopology") = boolean(true);
    field(structural, "bondedAtomPairs") = json(R"([[["X",2,"C"],["X",3,"N"]],[["Z",1,"O3'"],["Z",2,"P"]]])");
    auto normalized = raw;
    publishCif(normalized, structural, {{"X","X"},{"Y","Y"},{"Z","Z"}});
    auto structuralExpected = expected;
    structuralExpected.insert(structuralExpected.begin(), "peptide");
    if (normalized.at("struct_conn").at("id") != structuralExpected || normalized.at("atom_site") != originalSites)
      throw std::runtime_error("Unexpected structural backbone edge was hidden");
    const auto structuralOnce = normalized;
    publishCif(normalized, structural, {{"X","X"},{"Y","Y"},{"Z","Z"}});
    if (normalized != structuralOnce) throw std::runtime_error("Structural publication is not idempotent");
    auto implicit = raw;
    implicit.erase("struct_conn");
    publishCif(implicit, structural, {{"X","X"},{"Y","Y"},{"Z","Z"}});
    if (implicit.at("atom_site") != originalSites || implicit.count("struct_conn"))
      throw std::runtime_error("Atom-only structural output changed");
    field(structural, "_bondsAreTopology") = boolean(false);
    normalized = raw;
    publishCif(normalized, structural, {{"X","X"},{"Y","Y"},{"Z","Z"}});
    if (normalized != output) throw std::runtime_error("Ordinary JSON publication changed");
    // Repeated finalization must be stable; an all-backbone table is omitted.
    const auto once = output;
    publishCif(output, job, {{"X","X"},{"Y","Y"},{"Z","Z"}});
    if (output != once) throw std::runtime_error("Publication is not idempotent");
    links.clear();
    link("only_peptide", {"X",101,"C"}, {"X",205,"N"});
    publishCif(output, job, {{"X","X"},{"Y","Y"},{"Z","Z"}});
    if (output.count("struct_conn")) throw std::runtime_error("Empty connection category retained");
    // A chain entry without an id is refused, never read through a null
    bool refused = false;
    try { auto unnamed = raw; publishCif(unnamed, json(R"({"sequences":[{"protein":{"sequence":"CCC"}},
        {"protein":{"id":"Y","sequence":"C"}},{"rna":{"id":"Z","sequence":"ACG"}}]})"), {{"X","X"},{"Y","Y"},{"Z","Z"}}); }
    catch (const std::runtime_error& e) { refused = std::string(e.what()) == "chain ID must be a string"; }
    if (!refused) throw std::runtime_error("A chain without an id was not refused");
    std::cout << "Connection conventions, atom preservation and repeat publication passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
