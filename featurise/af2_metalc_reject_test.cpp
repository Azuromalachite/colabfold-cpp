#include "af2_export.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

int main() {
  using namespace lf;

  auto expectRefused = [](const std::string& jsonText) {
    Json job = parseJson(jsonText);
    const auto parsed = jobFromJson(jsonText);
    const auto expanded = expandEntities(parsed.entities);
    assert(expanded.bonds.empty());
    assert(expanded.coordinationBonds.size() == 1);
    bool threw = false;
    try {
      checkAf2Bonds(expanded, job);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("no declared bond") != std::string::npos;
    }
    assert(threw);
  };

  expectRefused(R"({
    "name": "metalc_plain",
    "sequences": [{"protein": {"id": "A", "sequence": "ACDEF"}}, {"ligand": {"id": "B", "ccdCodes": ["ZN"]}}],
    "bondedAtomPairs": [[["A", 2, "SG"], ["B", 1, "ZN"]]],
    "bondedAtomTypes": ["metalc"],
    "bondedAtomOrders": ["sing"]
  })");

  expectRefused(R"({
    "name": "metalc_topology",
    "_bondsAreTopology": true,
    "sequences": [{"protein": {"id": "A", "sequence": "ACDEF"}}, {"ligand": {"id": "B", "ccdCodes": ["ZN"]}}],
    "bondedAtomPairs": [[["A", 2, "SG"], ["B", 1, "ZN"]]],
    "bondedAtomTypes": ["metalc"],
    "bondedAtomOrders": ["sing"]
  })");

  printf("af2_metalc_reject_test: ok\n");
  return 0;
}
