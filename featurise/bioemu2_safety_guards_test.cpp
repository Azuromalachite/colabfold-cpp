// Regression test for BioEmu2 isLeavingAtomDonor bounds, case-insensitive bondedAtomOrders, and empty steeringTables.
// g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/bioemu2_safety_guards_test.cpp -o /tmp/bioemu2_safety_guards_test && /tmp/bioemu2_safety_guards_test
#include "bioemu2_features.h"
#include "bioemu2_steering.h"
#include <cassert>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

int main() {
  using namespace lf;

  // 1a. isLeavingAtomDonor: missing pdbx_leaving_atom_flag column in _chem_comp_atom must return false (no OOB read).
  {
    const std::string missingLeaveCol =
        "data_X1\n"
        "_chem_comp.id X1\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "C1 C\n"
        "O1 O\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n"
        "_chem_comp_bond.atom_id_2\n"
        "C1 O1\n";
    assert(!bioemu2::isLeavingAtomDonor(missingLeaveCol, {"C1"}));
  }

  // 1b. isLeavingAtomDonor: missing atom_id_2 column in _chem_comp_bond when leaving atoms exist must return false (no OOB read).
  {
    const std::string missingBondCol =
        "data_X2\n"
        "_chem_comp.id X2\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.pdbx_leaving_atom_flag\n"
        "C1 C N\n"
        "OXT O Y\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n"
        "C1\n";
    assert(!bioemu2::isLeavingAtomDonor(missingBondCol, {"C1"}));
  }

  // 1c. isLeavingAtomDonor positive control: heavy leaving atom bonded to query atom returns true; unrelated atom returns false.
  {
    const std::string validCcd =
        "data_X3\n"
        "_chem_comp.id X3\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.pdbx_leaving_atom_flag\n"
        "N N N\n"
        "C C N\n"
        "OXT O Y\n"
        "H H Y\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n"
        "_chem_comp_bond.atom_id_2\n"
        "N H\n"
        "C OXT\n";
    assert(bioemu2::isLeavingAtomDonor(validCcd, {"C"}));
    assert(!bioemu2::isLeavingAtomDonor(validCcd, {"N"}));
  }

  // 2. bondedAtomOrders uppercase/mixed-case "SING" / "Sing" under _bondsAreTopology must match "sing" and drop implicit backbone links.
  {
    auto countKept = [](const std::string& order, bool topology) {
      const std::string text =
          "{\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"AGS\"}}],"
          "\"bondedAtomPairs\":[[[\"A\",1,\"C\"],[\"A\",2,\"N\"]]],"
          "\"bondedAtomTypes\":[\"covale\"],"
          "\"bondedAtomOrders\":[\"" + order + "\"]" +
          (topology ? ",\"_bondsAreTopology\":true" : "") + "}";
      return bioemu2::jobFromAf3Json(parseJson(text)).bonds.size();
    };
    assert(countKept("SING", true) == 0);
    assert(countKept("Sing", true) == 0);
    assert(countKept("sing", true) == 0);
    // Positive controls: non-single order or non-topology job still keeps the bond.
    assert(countKept("DOUB", true) == 1);
    assert(countKept("SING", false) == 1);
  }

  // 3a. steeringTables on empty Features (asym_id empty) must not dereference std::max_element end iterator.
  {
    bioemu2::Features emptyF;
    emptyF.ints["asym_id"] = {};
    emptyF.ints["entity_id"] = {};
    bioemu2::Stereo emptyStereo;
    bioemu2::SteeringTables T = bioemu2::steeringTables(emptyF, emptyStereo, nullptr);
    assert(T.ints.at("chain_sizes").empty());
    assert(T.ints.at("atom_pad_mask").empty());
    assert(T.ints.at("symmetric_chain_index").empty());
  }

  // 3b. steeringTables positive control on a valid non-empty protein Features.
  {
    const Json jobDoc = parseJson(R"({"name":"ok","sequences":[{"protein":{"id":"A","sequence":"AG"}}]})");
    bioemu2::Job job = bioemu2::jobFromAf3Json(jobDoc);
    bioemu2::CcdReader emptyCcd = [](const std::string&) { return std::string(); };
    std::map<std::string, bioemu2::Template> emptySmiles;
    bioemu2::Features F = bioemu2::featurise(job, emptyCcd, "structure", nullptr, emptySmiles);
    bioemu2::Stereo emptyStereo;
    bioemu2::SteeringTables T = bioemu2::steeringTables(F, emptyStereo, nullptr);
    assert(T.ints.at("chain_sizes").size() == 1);
    assert(T.ints.at("chain_sizes")[0] == F.atoms);
  }

  std::printf("bioemu2_safety_guards_test: ok\n");
  return 0;
}
