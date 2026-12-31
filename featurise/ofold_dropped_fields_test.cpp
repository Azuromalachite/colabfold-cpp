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

  // The unknown-field refusal itself: before it, a field this reader does not know was dropped without
  // a word - count: 3 folded one copy, a misspelt "modification" folded the plain residue, and "cyclic"
  // on a ligand went nowhere. One case per family, since the list is per family.
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","count":3}}]})", "count is not a field of this entry", "unknown_protein_count");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AS","modification":[]}}]})", "modification is not a field of this entry", "unknown_protein_modification_singular");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"rna":{"id":"B","sequence":"ACGU","glycans":[]}}]})", "glycans is not a field of this entry", "unknown_rna_glycans");
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"ligand":{"id":"L","ccdCodes":["ATP"],"cyclic":true}}]})", "cyclic is not a field of this entry", "unknown_ligand_cyclic");
  // proteinContext is a protein's alone, so the same key is taken on one family and refused on another.
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"rna":{"id":"B","sequence":"ACGU","proteinContext":{}}}]})", "proteinContext is not a field of this entry", "unknown_rna_proteincontext");
  // The sentence names OFold, not AlphaFold 3: on RNA and DNA this reader takes templates and the
  // alignment fields, which the AlphaFold 3 dialect refuses, so the two lists are not the same.
  expectThrows(R"({"dialect":"alphafold3","sequences":[{"dna":{"id":"D","sequence":"ACGT","glycans":[]}}]})", "OFold takes", "unknown_names_ofold");
  // A field the list does hold is still taken, on the family that holds it.
  const auto rnaTemplatesOk = lf::ofold::inputFromJob(
      R"({"dialect":"alphafold3","sequences":[{"rna":{"id":"B","sequence":"ACGU","templates":[]}}]})");
  assert(rnaTemplatesOk.chains.size() == 1);

  std::printf("ofold_dropped_fields_test: ok\n");
  return 0;
}
