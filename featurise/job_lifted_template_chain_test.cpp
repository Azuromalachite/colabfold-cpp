// Regression test for job.h jobFromJson() lifted template chain index synchronization.
// Build from repo root:
//   c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -pthread -Ifeaturise featurise/job_lifted_template_chain_test.cpp -ldl -o /tmp/job_lifted_template_chain_test && /tmp/job_lifted_template_chain_test
#include "job.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lf;

static void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAILED: %s\n", what);
    std::exit(1);
  }
}

static std::string af3Job(const std::string& sequences) {
  return R"({"dialect": "alphafold3", "version": 2, "name": "t", "modelSeeds": [1], "sequences": [)" + sequences + "]}";
}

int main() {
  // 1. Empty "id": [] on a preceding protein, rna, or dna entry must advance polymerCopy by 1
  // (matching copiesOf() and expandEntities()), so the following protein's template targets chain 3.
  {
    const std::string j = af3Job(
        R"({"protein": {"id": [], "sequence": "ACDEFGHIK"}},)"
        R"({"rna": {"id": [], "sequence": "ACGU"}},)"
        R"({"dna": {"id": [], "sequence": "ACGT"}},)"
        R"({"protein": {"id": "D", "sequence": "LMNPQRSTV", "templates": [{"mmcif": "data_T\n_atom_site.id 1\n"}]}})");
    std::vector<std::vector<JobTemplate>> lifted;
    Job job = jobFromJson(j, &lifted);
    Expanded ex = expandEntities(job.entities);
    check(ex.chains.size() == 4, "case1: expected 4 expanded polymer chains");
    check(lifted.size() == 1 && lifted[0].size() == 1, "case1: expected 1 lifted template");
    check(lifted[0][0].chain == 3, "case1: lifted template chain must match expanded polymer index 3");
  }

  // 2. Empty "id": [] on a protein carrying its own template must lift it for chain 0
  // (parity with jobFromJson(..., nullptr)) rather than silently dropping it.
  {
    const std::string j = af3Job(
        R"({"protein": {"id": [], "sequence": "ACDEFGHIK", "templates": [{"mmcif": "data_T\n_atom_site.id 1\n"}]}})");
    Job direct = jobFromJson(j, nullptr);
    std::vector<std::vector<JobTemplate>> lifted;
    Job job = jobFromJson(j, &lifted);
    Expanded ex = expandEntities(job.entities);
    check(direct.entities.size() == 1 && direct.entities[0].templ.has_value(), "case2: direct path keeps template");
    check(ex.chains.size() == 1, "case2: expected 1 expanded polymer chain");
    check(lifted.size() == 1 && lifted[0].size() == 1, "case2: lifted path must keep template");
    check(lifted[0][0].chain == 0, "case2: lifted template must target chain 0");
  }

  // 3. Empty "id": [] with a malformed template must still be validated and rejected.
  {
    const std::string j = af3Job(
        R"({"protein": {"id": [], "sequence": "ACDEFGHIK", "templates": [{"mmcif": ""}]}})");
    bool threw = false;
    try {
      std::vector<std::vector<JobTemplate>> lifted;
      (void)jobFromJson(j, &lifted);
    } catch (const std::exception& e) {
      threw = std::string(e.what()).find("give the mmCIF inline") != std::string::npos;
    }
    check(threw, "case3: malformed template on empty id=[] must be rejected");
  }

  // 4. Mixed alphafoldserver polymer entries (proteinChain, dnaSequence, rnaSequence with count)
  // before an alphafold3 multi-copy protein with templates; ligands must not shift polymer indices.
  {
    const std::string j = R"({
      "name": "mixed_dialect",
      "modelSeeds": [1],
      "sequences": [
        {"ligand": {"id": "L", "ccdCodes": ["ATP"]}},
        {"proteinChain": {"sequence": "ACDEFGHIK", "count": 2}},
        {"dnaSequence": {"sequence": "ACGT"}},
        {"rnaSequence": {"sequence": "ACGU", "count": 2}},
        {"protein": {"id": ["F", "G"], "sequence": "LMNPQRSTV", "templates": [{"mmcif": "data_T\n_atom_site.id 1\n"}]}}
      ]
    })";
    std::vector<std::vector<JobTemplate>> lifted;
    Job job = jobFromJson(j, &lifted);
    Expanded ex = expandEntities(job.entities);
    check(ex.chains.size() == 7 && ex.ligands.size() == 1, "case4: expected 7 polymer chains + 1 ligand");
    check(lifted.size() == 1 && lifted[0].size() == 2, "case4: expected 2 lifted template copies");
    check(lifted[0][0].chain == 5 && lifted[0][1].chain == 6,
          "case4: lifted template copies must target polymer chains 5 and 6");
  }

  // 5. Invalid count on a preceding proteinChain still triggers the exact main-loop refusal.
  {
    const std::string j = R"({
      "name": "bad_count",
      "modelSeeds": [1],
      "sequences": [
        {"proteinChain": {"sequence": "ACDEFGHIK", "count": 0}},
        {"protein": {"id": "B", "sequence": "LMNPQRSTV", "templates": [{"mmcif": "data_T\n_atom_site.id 1\n"}]}}
      ]
    })";
    bool refused = false;
    try {
      std::vector<std::vector<JobTemplate>> lifted;
      (void)jobFromJson(j, &lifted);
    } catch (const Refusal& r) {
      refused = std::string(r.what()).find("count 0") != std::string::npos;
    }
    check(refused, "case5: invalid proteinChain count must still produce exact refusal");
  }

  std::puts("job_lifted_template_chain_test: ok");
  return 0;
}
