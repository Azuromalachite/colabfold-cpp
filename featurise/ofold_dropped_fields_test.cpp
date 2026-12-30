// Regression test: OFold refuses a malformed cyclicChains/cyclic, constraints, userCCDPath, duplicate mods, and wrong parent residues.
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

  // An empty alignment path asks for no alignment, as it does on the AlphaFold 3 reader, and is not refused.
  const auto blankPath = lf::ofold::inputFromJob(
      R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","unpairedMsaPath":""}}]})");
  assert(blankPath.chains.size() == 1);

  // (a cyclic chain is read now: cyclic_chains_test.cpp)
  expectThrows(R"({"dialect":"alphafold3","cyclicChains":["Z"],"sequences":[{"protein":{"id":"A","sequence":"AA"}}]})", "cyclicChains", "cyclic_unknown");
  expectThrows(R"({"dialect":"alphafold3","cyclicChains":"bad","sequences":[{"protein":{"id":"A","sequence":"AA"}}]})", "cyclicChains", "cyclic_str");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","cyclic":"true"}}]})", "cyclic", "entity_cyclic_str");
  expectThrows(R"({"dialect":"alphafold3","constraints":"bad","sequences":[{"protein":{"id":"A","sequence":"AA"}}]})", "constraints", "constraints_str");
  expectThrows(R"({"dialect":"alphafold3","constraints":[{"pocket":{"binder":"A","contacts":[["A",1]],"maxDistance":8.0}}],"sequences":[{"protein":{"id":"A","sequence":"AA"}}]})", "constraints", "constraints_pocket");
  expectThrows(R"({"dialect":"alphafold3","userCCDPath":"/nope.cif","sequences":[{"protein":{"id":"A","sequence":"AA"}}]})", "userCCDPath", "userCCDPath");
  // (an alignment named by a path, as userCCDPath above: read as absent, the chain folded single-sequence at exit 0)
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","unpairedMsaPath":"p.a3m"}}]})", "unpairedMsaPath is not read", "unpaired_path");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","pairedMsaPath":"p.a3m"}}]})", "pairedMsaPath is not read", "paired_path");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"rna":{"id":"B","sequence":"ACGU","unpairedMsaPath":"r.a3m"}}]})", "unpairedMsaPath is not read", "rna_unpaired_path");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","unpairedMsaPath":7}}]})", "must be a string", "unpaired_path_number");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","modifications":[{"ptmType":"SEP","ptmPosition":1}]}}]})", "modifies S", "mod_wrong_parent");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AS","modifications":[{"ptmType":"SEP","ptmPosition":2},{"ptmType":"TPO","ptmPosition":2}]}}]})", "two modifications", "mod_dup");

  std::printf("ofold_dropped_fields_test: ok\n");
  return 0;
}
