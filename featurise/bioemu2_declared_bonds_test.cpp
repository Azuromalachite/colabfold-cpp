// Offline BioEmu2 backbone-topology regression: no CCD, weights or GPU required.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/bioemu2_declared_bonds_test.cpp -ldl -o /tmp/bioemu2_declared_bonds_test
// A structural prepare-input job (_bondsAreTopology) lists the polymer backbone's own links; BioEmu2 must drop them
// as a sequence input never has them (implicitBackboneLink, job.h), and keep every other declared bond.
#include "bioemu2_features.h"
#include <cassert>
#include <iostream>
using namespace lf;

static size_t kept(const std::string& kind, const std::string& sequence, const std::string& pair, const std::string& order,
                   bool topology, const std::string& modifications = "") {
  const std::string text = "{\"sequences\":[{\"" + kind + "\":{\"id\":\"A\",\"sequence\":\"" + sequence + "\"" + modifications +
      "}}],\"bondedAtomPairs\":[" + pair + "],\"bondedAtomTypes\":[\"covale\"],\"bondedAtomOrders\":[\"" + order + "\"]" +
      (topology ? ",\"_bondsAreTopology\":true" : "") + "}";
  return bioemu2::jobFromAf3Json(parseJson(text)).bonds.size();
}

int main() {
  // protein C-N and nucleic O3'-P between neighbours: dropped under topology, either order of the two ends
  for (bool reverse : {false, true}) {
    auto pair = [&](const std::string& a, const std::string& b) { return "[" + (reverse ? b + "," + a : a + "," + b) + "]"; };
    assert(kept("protein", "AGS", pair("[\"A\",1,\"C\"]", "[\"A\",2,\"N\"]"), "sing", true) == 0);
    assert(kept("rna", "ACG", pair("[\"A\",1,\"O3'\"]", "[\"A\",2,\"P\"]"), "sing", true) == 0);
    assert(kept("dna", "ACG", pair("[\"A\",2,\"O3'\"]", "[\"A\",3,\"P\"]"), "sing", true) == 0);
    // ...kept: a job's own bond (no topology), not single, not neighbours, other atoms, the wrong direction
    assert(kept("protein", "AGS", pair("[\"A\",1,\"C\"]", "[\"A\",2,\"N\"]"), "sing", false) == 1);
    assert(kept("protein", "AGS", pair("[\"A\",1,\"C\"]", "[\"A\",2,\"N\"]"), "doub", true) == 1);
    assert(kept("protein", "AGS", pair("[\"A\",1,\"C\"]", "[\"A\",2,\"N\"]"), "?", true) == 1);
    assert(kept("protein", "AGS", pair("[\"A\",1,\"C\"]", "[\"A\",3,\"N\"]"), "sing", true) == 1);
    assert(kept("protein", "AGS", pair("[\"A\",1,\"N\"]", "[\"A\",2,\"C\"]"), "sing", true) == 1);
    assert(kept("rna", "ACG", pair("[\"A\",1,\"P\"]", "[\"A\",2,\"O3'\"]"), "sing", true) == 1);
    assert(kept("protein", "AGS", pair("[\"A\",1,\"O3'\"]", "[\"A\",2,\"P\"]"), "sing", true) == 1);
    // ...and a modified residue's link, on either end
    for (int at : {1, 2})
      assert(kept("protein", "SSS", pair("[\"A\",1,\"C\"]", "[\"A\",2,\"N\"]"), "sing", true,
                  ",\"modifications\":[{\"ptmType\":\"SEP\",\"ptmPosition\":" + std::to_string(at) + "}]") == 1);
  }
  std::cout << "BioEmu2 backbone topology and declared-bond controls passed\n";
  return 0;
}
