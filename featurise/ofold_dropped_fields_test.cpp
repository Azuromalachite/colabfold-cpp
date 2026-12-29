// Regression test: OFold refuses cyclicChains/cyclic/constraints/userCCDPath, duplicate mods, and wrong parent residues.
// g++ -std=c++17 -O1 -g -ffp-contract=off -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/ofold_dropped_fields_test.cpp -ldl -o /tmp/ofold_dropped_fields_test && /tmp/ofold_dropped_fields_test
#include "ofold_features.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

static void expectThrows(const std::string& json, const std::string& want, const char* label) {
  bool hit = false;
  try {
    (void)lf::ofold::inputFromJob(json);
  } catch (const std::runtime_error& e) {
    hit = std::string(e.what()).find(want) != std::string::npos;
    if (!hit) std::fprintf(stderr, "Case %s wrong message: %s (expected substring: %s)\n", label, e.what(), want.c_str());
  }
  if (!hit) {
    std::fprintf(stderr, "FAIL: %s\n", label);
    std::exit(1);
  }
}

int main() {
  // Positive control: empty cyclicChains/constraints, cyclic=false, and SEP on S succeed.
  const auto ok = lf::ofold::inputFromJob(R"({
    "dialect": "alphafold3",
    "cyclicChains": [],
    "constraints": [],
    "sequences": [{"protein": {"id": "A", "sequence": "AS", "cyclic": false, "modifications": [{"ptmType": "SEP", "ptmPosition": 2}]}}]
  })");
  assert(ok.chains.size() == 1 && ok.chains[0].codes[1] == "SEP");

  expectThrows(R"({"dialect":"alphafold3","cyclicChains":["A"],"sequences":[{"protein":{"id":"A","sequence":"AA"}}]})", "cyclicChains", "cyclic_list");
  expectThrows(R"({"dialect":"alphafold3","cyclicChains":"bad","sequences":[{"protein":{"id":"A","sequence":"AA"}}]})", "cyclicChains", "cyclic_str");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","cyclic":true}}]})", "cyclic", "entity_cyclic_true");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","cyclic":"true"}}]})", "cyclic", "entity_cyclic_str");
  expectThrows(R"({"dialect":"alphafold3","constraints":"bad","sequences":[{"protein":{"id":"A","sequence":"AA"}}]})", "constraints", "constraints_str");
  expectThrows(R"({"dialect":"alphafold3","constraints":[{"pocket":{"binder":"A","contacts":[["A",1]],"maxDistance":8.0}}],"sequences":[{"protein":{"id":"A","sequence":"AA"}}]})", "constraints", "constraints_pocket");
  expectThrows(R"({"dialect":"alphafold3","userCCDPath":"/nope.cif","sequences":[{"protein":{"id":"A","sequence":"AA"}}]})", "userCCDPath", "userCCDPath");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","modifications":[{"ptmType":"SEP","ptmPosition":1}]}}]})", "modifies S", "mod_wrong_parent");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AS","modifications":[{"ptmType":"SEP","ptmPosition":2},{"ptmType":"TPO","ptmPosition":2}]}}]})", "two modifications", "mod_dup");

  std::printf("ofold_dropped_fields_test: ok\n");
  return 0;
}
