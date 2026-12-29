// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/job_bounds_test.cpp -o /tmp/job_bounds_test && /tmp/job_bounds_test
#include "job.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

// (the baseline the bound below is measured against: if the same job without the bad value also throws, the case
//  proves nothing about the bound, which is how "count 1e20" came to pass with the count check deleted)
static void expectJobFolds(const std::string& json, const char* what) {
  try {
    (void)lf::jobFromJson(json);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "expected %s to be read, got \"%s\"\n", what, e.what());
    assert(false);
  }
}

// (the message, not merely that something threw: every bound below is also refused further on in the same
//  words minus the entity path, so asking only for a throw let the bound itself be deleted unnoticed - the
//  count case kept passing with its check gone, answered by a later checkedInt saying "At most 10,000
//  copies" with no "sequences[0] (proteinChain):" in front of it)
static void expectJobThrows(const std::string& json, const char* what, const char* message) {
  std::string got;
  try {
    (void)lf::jobFromJson(json);
  } catch (const std::exception& e) {
    got = e.what();
  }
  if (got != message) {
    std::fprintf(stderr, "expected %s to be refused with \"%s\", got \"%s\"\n", what, message, got.c_str());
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
  // (as "protein" this threw "count is not a field of this entry": the alphafold3 dialect takes no count at all, so a
  //  valid count threw the same and copiesOf was never reached. proteinChain is the kind that counts)
  expectJobFolds(
      R"({"name":"t","sequences":[{"proteinChain":{"sequence":"ACDE","count":2}}]})",
      "count 2");
  expectJobThrows(
      R"({"name":"t","sequences":[{"proteinChain":{"sequence":"ACDE","count":1e20}}]})",
      "count 1e20",
      "sequences[0] (proteinChain): At most 10,000 copies");

  // 3. Overflowing queryIndices / templateIndices (1e20) must be rejected instead of float-cast-overflow UB.
  expectJobThrows(
      R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE","templates":[{"mmcif":"data_x","queryIndices":[1e20],"templateIndices":[0]}]}}]})",
      "template queryIndices 1e20",
      "sequences[0] (protein): queryIndices and templateIndices hold whole numbers from 0");

  // 4. Overflowing bond / constraint residue indices & maxDistance > FLT_MAX must be rejected.
  expectJobThrows(
      R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"bondedAtomPairs":[[["A",1e20,"CA"],["A",1,"CA"]]]})",
      "bondedAtomPairs residue 1e20",
      "bondedAtomPairs[0] from: residue 100000000000000000000 is not a position");
  expectJobThrows(
      R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"constraints":[{"contact":{"token1":["A",1],"token2":["A",2],"maxDistance":1e308}}]})",
      "constraint maxDistance 1e308",
      "constraints[0]: maxDistance must be a finite positive number of Angstrom a float32 holds");

  std::printf("job_bounds_test: ok\n");
  return 0;
}
