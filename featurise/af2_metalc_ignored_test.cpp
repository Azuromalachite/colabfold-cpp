// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/af2_metalc_ignored_test.cpp -ldl -o /tmp/af2_metalc_ignored_test && /tmp/af2_metalc_ignored_test
// A metalc bond in an AlphaFold 2 job is left out, as colabfold-jax leaves it out of covalent_bond_pairs: a job with one
// featurises as the job without it, with or without structural topology (af2_topology_test.py holds the export to
// that). colabfold-cpp#130 refused it instead, which turned af2_topology_test.py red.
#include "af2_export.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

int main() {
  using namespace lf;
  auto accepted = [](const std::string& jsonText) {
    Json job = parseJson(jsonText);
    const auto expanded = expandEntities(jobFromJson(jsonText).entities);
    assert(expanded.coordinationBonds.size() == 1);
    try { checkAf2Bonds(expanded, job); } catch (const std::exception& e) {
      fprintf(stderr, "FAILED: a metalc bond was refused: %s\n", e.what());
      return false;
    }
    return true;
  };
  bool ok = accepted(R"({
    "name": "metalc_plain",
    "sequences": [{"protein": {"id": "A", "sequence": "ACDEF"}}],
    "bondedAtomPairs": [[["A", 2, "SG"], ["A", 4, "OE1"]]],
    "bondedAtomTypes": ["metalc"],
    "bondedAtomOrders": ["sing"]
  })");
  ok = accepted(R"({
    "name": "metalc_topology",
    "_bondsAreTopology": true,
    "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
    "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]], [["A", 2, "C"], ["A", 3, "N"]]],
    "bondedAtomTypes": ["metalc", "covale"],
    "bondedAtomOrders": ["sing", "sing"]
  })") && ok;
  // ...and a covalent bond is still refused outside structural topology
  {
    const std::string text = R"({"name": "covale", "sequences": [{"protein": {"id": "A", "sequence": "ACDEF"}}],
      "bondedAtomPairs": [[["A", 2, "SG"], ["A", 4, "SG"]]], "bondedAtomTypes": ["covale"], "bondedAtomOrders": ["sing"]})";
    bool threw = false;
    try { checkAf2Bonds(expandEntities(jobFromJson(text).entities), parseJson(text)); }
    catch (const std::runtime_error& e) { threw = std::string(e.what()).find("no declared bond") != std::string::npos; }
    if (!threw) { fprintf(stderr, "FAILED: a covalent bond was accepted\n"); ok = false; }
  }
  if (!ok) return 1;
  printf("af2_metalc_ignored_test: ok\n");
  return 0;
}
