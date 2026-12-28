// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/job_chain_ids_test.cpp -ldl -o /tmp/job_chain_ids_test && /tmp/job_chain_ids_test
// Two AlphaFold 3 input rules (job.h jobFromJson): a chain id is upper-case ASCII letters and names one chain
// (google-deepmind/alphafold3 f43dfb8), and an empty template map written as `templateIndices: null` by
// AlphaFold < 3.0.4 is read as [] (2546145). The refusal sentences are web/job-json.js's, byte for byte.
#include "job.h"
#include <cassert>
#include <iostream>
using namespace lf;

static std::string refusal(const std::string& text) {
  try { jobFromJson(text); } catch (const Refusal& r) { return r.what(); }
  return "(no refusal)";
}
static std::string open(const std::string& sequences) {
  return R"({"dialect": "alphafold3", "version": 2, "name": "t", "modelSeeds": [1], "sequences": [)" + sequences + "]}";
}

int main() {
  // accepted: what AlphaFold 3 accepts
  Job ok = jobFromJson(open(R"({"protein": {"id": ["A", "AB"], "sequence": "ACDEFGHIK"}},)"
                            R"({"ligand": {"id": "ZZ", "ccdCodes": ["ATP"]}})"));
  assert(ok.entities.size() == 2);
  for (std::string id : {"a", "A1", "A B", ""}) {
    std::string got = refusal(open(R"({"protein": {"id": ")" + id + R"(", "sequence": "ACDEFGHIK"}})"));
    assert(got == "chain id \"" + id + "\" is not upper-case letters A-Z, which AlphaFold 3 requires");
  }
  assert(refusal(open(R"({"protein": {"id": ["A", "B"], "sequence": "ACDEFGHIK"}},)"
                      R"({"ligand": {"id": "A", "ccdCodes": ["ATP"]}})"))
         == "chain id \"A\" names two chains, and AlphaFold 3 refuses a duplicate id");

  auto templ = [](const std::string& map) {
    return open(R"({"protein": {"id": "A", "sequence": "ACDEFGHIK", "templates": [{"mmcif": "data_T\n_atom_site.id 1", )"
                + map + "}]}}");
  };
  Job empty = jobFromJson(templ(R"("queryIndices": [], "templateIndices": null)"));
  assert(empty.entities[0].templ && empty.entities[0].templ->hasMapping && empty.entities[0].templ->mapping.empty());
  assert(refusal(templ(R"("queryIndices": [0], "templateIndices": null)")).find("one length") != std::string::npos);
  // ...and through the exporters' lift (jobFromJson with `lifted`, web/job-json.js liftJobTemplates)
  std::vector<std::vector<JobTemplate>> lifted;
  jobFromJson(templ(R"("queryIndices": [], "templateIndices": null)"), &lifted);
  assert(lifted.size() == 1 && lifted[0].size() == 1 && lifted[0][0].hasMapping && lifted[0][0].mapping.empty());
  // Both template readers use nonnegative int32 indices.
  for (const char* badMap : {R"("queryIndices": [-1], "templateIndices": [0])",
                             R"("queryIndices": ["x"], "templateIndices": [0])",
                             R"("queryIndices": [0], "templateIndices": [1.5])",
                             R"("queryIndices": [2147483648], "templateIndices": [0])",
                             R"("queryIndices": [0], "templateIndices": [1e30])"}) {
    for (bool lift : {false, true}) {
      try { jobFromJson(templ(badMap), lift ? &lifted : nullptr); assert(false); }
      catch (const std::exception& e) { assert(std::string(e.what()).find("queryIndices") != std::string::npos); }
    }
  }
  const auto limit = jobFromJson(templ(R"("queryIndices": [0], "templateIndices": [2147483647])"));
  assert(limit.entities[0].templ->mapping[0].second == INT32_MAX);
  auto copies = [](const std::string& n) {
    return R"([{"sequences":[{"proteinChain":{"sequence":"A","count":)" + n + "}}]}]";
  };
  assert(jobFromJson(copies("10000")).entities[0].copies == 10000);
  for (const auto n : {"10001", "1e30"}) assert(refusal(copies(n)).find("10,000") != std::string::npos);
  {
    std::string rnaTempl = open(R"({"rna": {"id": "A", "sequence": "ACGU", "templates": [{"mmcif": "data_T\n_atom_site.id 1"}]}})");
    std::string why;
    try { std::vector<std::vector<JobTemplate>> l; jobFromJson(rnaTempl, &l); }
    catch (const Refusal& r) { why = r.what(); }
    assert(why.find("templates") != std::string::npos);
  }
  // crosslink bridge ligands keep an empty ligandIds slot so chainIdsByAsym gives them a fresh unused id
  Job xlJob = jobFromJson(open(R"({"protein": {"id": "C", "sequence": "KACDEFGHIK"}},)"
                               R"({"protein": {"id": "B", "sequence": "KACDEFGHIK"}})"));
  xlJob.entities.push_back(Entity{"crosslink", "DSSO: A1 - B1"});
  Expanded xlEx = expandEntities(xlJob.entities);
  std::vector<std::string> xlIds = chainIdsByAsym(xlEx);
  assert(xlIds.size() == 3 && xlIds[0] == "C" && xlIds[1] == "B" && xlIds[2] == "A");
  std::cout << "job_chain_ids_test: ok\n";
}
