// Offline regression for AlphaFold 2 & ESMFold2 topology bond validation and bounds guards:
//   - af2_export.h: checkAf2Bonds skips metalc bond orders, case-folds "SING", rejects non-boolean
//     _bondsAreTopology, and validates bondedAtomTypes/bondedAtomOrders array/length/string invariants
//   - af2_export.h: makeA3mFeatures uses 64-bit sum for chainLengths and checks chainSequences.size()
//   - esmfold2_export.h: esmfold2DeclaredBonds validates bondedAtomPairs/Types/Orders array/length
//     invariants before indexing, and MSA merge guards zero-length memcmp against nullptr UB
//
// Compile & run:
//   g++ -O2 -std=c++20 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -pthread -I featurise featurise/af2_esmfold2_topology_bounds_test.cpp -ldl -o /tmp/af2_esmfold2_topology_bounds_test && /tmp/af2_esmfold2_topology_bounds_test
#include "af2_export.h"
#include "esmfold2_export.h"
#include <cassert>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

bool throwsWith(const std::function<void()>& fn, const char* substr, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string what = e.what();
    if (!substr || what.find(substr) != std::string::npos) return true;
    std::fprintf(stderr, "FAIL (%s): unexpected error message: %s (expected substring: %s)\n",
                 label, what.c_str(), substr);
    ++gFailed;
    return false;
  }
  std::fprintf(stderr, "FAIL (%s): expected exception containing \"%s\" but succeeded\n",
               label, substr ? substr : "");
  ++gFailed;
  return false;
}

bool doesNotThrow(const std::function<void()>& fn, const char* label) {
  try {
    fn();
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (%s): unexpected exception: %s\n", label, e.what());
    ++gFailed;
    return false;
  }
}

void testAf2CheckBonds() {
  using namespace lf;

  // 1. Structural topology with a metalc coordination bond carrying mmCIF order "?" / "." / "doub"
  //    must be accepted (metalc is ignored by AF2, matching job.h, af3_export.h, esmfold2_export.h).
  for (const char* metalOrder : {"?", ".", "doub", "sing"}) {
    const std::string text = std::string(R"({
      "name": "metalc_topo_order",
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
      "bondedAtomPairs": [[["A", 1, "SG"], ["A", 3, "OE1"]], [["A", 1, "C"], ["A", 2, "N"]]],
      "bondedAtomTypes": ["metalc", "covale"],
      "bondedAtomOrders": [")") + metalOrder + R"(", "sing"]
    })";
    const Json job = parseJson(text);
    const Expanded expanded = expandEntities(jobFromJson(text).entities);
    check(expanded.coordinationBonds.size() == 1 && expanded.bonds.size() == 1,
          "jobFromJson splits metalc and covale bonds");
    doesNotThrow([&] { checkAf2Bonds(expanded, job); }, "AF2 accepts metalc with any valid order in topology");
  }

  // 2. Uppercase "SING" in bondedAtomOrders (valid per job.h) must be accepted in structural topology.
  {
    const std::string text = R"({
      "name": "upper_sing",
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
      "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]]],
      "bondedAtomTypes": ["covale"],
      "bondedAtomOrders": ["SING"]
    })";
    const Json job = parseJson(text);
    const Expanded expanded = expandEntities(jobFromJson(text).entities);
    doesNotThrow([&] { checkAf2Bonds(expanded, job); }, "AF2 accepts uppercase SING in topology");
  }

  // 3. A covalent non-single bond alongside a metalc bond must STILL be rejected.
  {
    const std::string text = R"({
      "name": "covale_doub_with_metalc",
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
      "bondedAtomPairs": [[["A", 1, "SG"], ["A", 3, "OE1"]], [["A", 1, "C"], ["A", 2, "N"]]],
      "bondedAtomTypes": ["metalc", "covale"],
      "bondedAtomOrders": ["?", "doub"]
    })";
    const Json job = parseJson(text);
    const Expanded expanded = expandEntities(jobFromJson(text).entities);
    throwsWith([&] { checkAf2Bonds(expanded, job); }, "single peptide bonds",
               "AF2 still refuses non-single covalent bond alongside metalc");
  }

  // 4. Non-boolean _bondsAreTopology must be rejected (matching af3_export.h, esmfold2_export.h, bioemu2_features.h).
  for (const char* badVal : {R"("true")", "1", "null"}) {
    const std::string text = std::string(R"({
      "name": "bad_topo",
      "_bondsAreTopology": )") + badVal + R"(,
      "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}]
    })";
    const Json job = parseJson(text);
    const Expanded expanded = expandEntities(jobFromJson(text).entities);
    throwsWith([&] { checkAf2Bonds(expanded, job); }, "_bondsAreTopology must be boolean",
               "AF2 rejects non-boolean _bondsAreTopology");
  }

  // 5. Direct checkAf2Bonds calls with mismatched bondedAtomTypes/bondedAtomOrders lengths or non-arrays must throw.
  {
    const std::string validText = R"({
      "name": "direct_mismatch",
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
      "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]]]
    })";
    const Expanded expanded = expandEntities(jobFromJson(validText).entities);
    const Json shortTypes = parseJson(R"({
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
      "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]]],
      "bondedAtomTypes": [],
      "bondedAtomOrders": ["sing"]
    })");
    throwsWith([&] { checkAf2Bonds(expanded, shortTypes); }, "bondedAtomTypes must match",
               "AF2 rejects mismatched bondedAtomTypes length");

    const Json badOrders = parseJson(R"({
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
      "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]]],
      "bondedAtomOrders": "sing"
    })");
    throwsWith([&] { checkAf2Bonds(expanded, badOrders); }, "bondedAtomOrders must match",
               "AF2 rejects non-array bondedAtomOrders");
  }
}

void testAf2ChainLengthAndSequenceBounds() {
  using namespace lf;
  const std::string a3m = ">q\nACDEFG\n";

  // 6. Mismatched chainSequences length must throw cleanly instead of reading OOB.
  {
    Af2Options o;
    o.recycles = 0;
    o.maxMsa = 4;
    o.maxExtra = 4;
    o.chainAware = true;
    o.chainLengths = {3, 3};
    o.chainSequences = {"ACD"};  // shorter than chainLengths!
    throwsWith([&] { (void)makeA3mFeatures(a3m, o); }, "chain sequences",
               "makeA3mFeatures rejects chainSequences shorter than chainLengths");
  }

  // 7. Overflowing chainLengths sum ({INT_MAX, 1}) must throw cleanly without signed 32-bit overflow UB.
  {
    Af2Options o;
    o.recycles = 0;
    o.maxMsa = 4;
    o.maxExtra = 4;
    o.chainLengths = {INT_MAX, 1};
    throwsWith([&] { (void)makeA3mFeatures(a3m, o); }, "chain lengths sum",
               "makeA3mFeatures rejects overflowing chainLengths sum");
  }

  // Valid two-chain control still succeeds.
  {
    Af2Options o;
    o.recycles = 0;
    o.maxMsa = 4;
    o.maxExtra = 4;
    o.chainAware = true;
    o.chainLengths = {3, 3};
    o.chainSequences = {"ACD", "EFG"};
    doesNotThrow([&] {
      const Af2Features f = makeA3mFeatures(a3m, o);
      check(f.length == 6 && f.chainAware && f.asymId.size() == 6 && f.asymId[0] == 0 && f.asymId[3] == 1,
            "valid two-chain makeA3mFeatures output");
    }, "valid two-chain makeA3mFeatures");
  }
}

void testEsmfold2DeclaredBondsAndMsaBounds() {
  using namespace lf;

  // 8. Direct esmfold2DeclaredBonds call with shorter bondedAtomTypes / bondedAtomOrders must throw, not OOB.
  {
    const std::string validText = R"({
      "name": "ef2_direct",
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
      "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]]]
    })";
    const Expanded expanded = expandEntities(jobFromJson(validText).entities);

    const Json shortTypes = parseJson(R"({
      "_bondsAreTopology": true,
      "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]]],
      "bondedAtomTypes": []
    })");
    throwsWith([&] { (void)esmfold2DeclaredBonds(expanded, shortTypes); }, "bondedAtomTypes must match",
               "esmfold2DeclaredBonds rejects shorter bondedAtomTypes without OOB");

    const Json shortOrders = parseJson(R"({
      "_bondsAreTopology": true,
      "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]]],
      "bondedAtomTypes": ["covale"],
      "bondedAtomOrders": []
    })");
    throwsWith([&] { (void)esmfold2DeclaredBonds(expanded, shortOrders); }, "bondedAtomOrders must match",
               "esmfold2DeclaredBonds rejects shorter bondedAtomOrders without OOB");

    // Valid uppercase SING + metalc "?" in structural topology drops implicit peptide bond cleanly.
    const std::string validTopo = R"({
      "name": "ef2_valid_topo",
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
      "bondedAtomPairs": [[["A", 1, "SG"], ["A", 3, "OE1"]], [["A", 1, "C"], ["A", 2, "N"]]],
      "bondedAtomTypes": ["metalc", "covale"],
      "bondedAtomOrders": ["?", "SING"]
    })";
    const Json validTopoJson = parseJson(validTopo);
    const Expanded validTopoExp = expandEntities(jobFromJson(validTopo).entities);
    doesNotThrow([&] {
      const auto retained = esmfold2DeclaredBonds(validTopoExp, validTopoJson);
      check(retained.empty(), "esmfold2DeclaredBonds drops implicit single peptide bond with metalc '?' and 'SING'");
    }, "esmfold2DeclaredBonds valid metalc + SING");
  }

  // 9. Empty-query paired + unpaired MSA merge must not invoke memcmp(nullptr, nullptr, 0) UB.
  {
    const auto tmpPath = std::filesystem::temp_directory_path() / "lf_ef2_empty_query_msa_test.json";
    {
      std::ofstream out(tmpPath);
      out << R"({"name":"empty_q","dialect":"alphafold3","version":3,"modelSeeds":[1],)"
          << R"("sequences":[{"protein":{"id":"A","sequence":"ACG","pairedMsa":">q\n","unpairedMsa":">q\n"}}]})";
    }
    throwsWith([&] {
      (void)exportEsmfold2(Args({"unused-out", "--job=" + tmpPath.string()}));
    }, "ESMFold2 MSA query is not its sequence", "exportEsmfold2 empty-query paired+unpaired MSA rejected cleanly");
    std::error_code ec;
    std::filesystem::remove(tmpPath, ec);
  }
}

}  // namespace

int main() {
  testAf2CheckBonds();
  testAf2ChainLengthAndSequenceBounds();
  testEsmfold2DeclaredBondsAndMsaBounds();
  if (gFailed) {
    std::fprintf(stderr, "af2_esmfold2_topology_bounds_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("af2_esmfold2_topology_bounds_test: PASS\n");
  return 0;
}
