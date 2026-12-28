// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/job_bounds_test.cpp -o /tmp/job_bounds_test && /tmp/job_bounds_test
#include "job.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

static void expectJobThrows(const std::string& json, const char* what) {
  bool threw = false;
  try {
    (void)lf::jobFromJson(json);
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "expected throw for %s\n", what);
    assert(false);
  }
}

int main() {
  // Matching parent letters can belong to different chain kinds.
  assert(lf::modificationProblem({"TPO", 1}, "T", {}, "dna"));
  assert(lf::modificationProblem({" cso ", 1}, "C", {}, "rna"));
  assert(!lf::modificationProblem({"CSO", 1}, "C"));
  assert(!lf::modificationProblem({"PCA", 1}, "Q"));
  assert(!lf::modificationProblem({"DI", 1}, "I", {}, "dna"));

  // 1. parseBond must return nullopt (not throw std::out_of_range from std::stoi) on overflowing residue numbers.
  auto okBond = lf::parseBond("A10:SG-B20:SG");
  assert(okBond.has_value() && okBond->first.chain == "A" && okBond->first.residue == 10 && okBond->first.atom == "SG");
  auto bigBond = lf::parseBond("A999999999999999-B1");
  assert(!bigBond.has_value());
  auto zeroBond = lf::parseBond("A0-B1");
  assert(!zeroBond.has_value());

  // 2. Huge count (1e20) must be rejected instead of triggering float-cast-overflow UB or OOM.
  expectJobThrows(
      R"({"name":"t","sequences":[{"protein":{"sequence":"ACDE","count":1e20}}]})",
      "count 1e20");

  // 3. Overflowing queryIndices / templateIndices (1e20) must be rejected instead of float-cast-overflow UB.
  expectJobThrows(
      R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE","templates":[{"mmcif":"data_x","queryIndices":[1e20],"templateIndices":[0]}]}}]})",
      "template queryIndices 1e20");

  // 4. Overflowing bond / constraint residue indices & maxDistance > FLT_MAX must be rejected.
  expectJobThrows(
      R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"bondedAtomPairs":[[["A",1e20,"CA"],["A",1,"CA"]]]})",
      "bondedAtomPairs residue 1e20");
  expectJobThrows(
      R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"constraints":[{"contact":{"token1":["A",1],"token2":["A",2],"maxDistance":1e308}}]})",
      "constraint maxDistance 1e308");

  std::printf("job_bounds_test: ok\n");
  return 0;
}
