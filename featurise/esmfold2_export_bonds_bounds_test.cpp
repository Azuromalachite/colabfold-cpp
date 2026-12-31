// Offline regression test for lf::esmfold2DeclaredBonds bounds and empty-array guards:
//   1. Empty JSON array `[]` throws std::runtime_error instead of std::out_of_range from raw.a.at(0).
//   2. Short request.chainKinds (chainKinds.size() < chains.size()) throws std::runtime_error instead of
//      reading out of bounds at request.chainKinds[a.asym].
//   3. Negative endpoint asym indices and ligand asym indices (>= chains.size()) stay safe without OOB.
//   4. Valid 1-element array wrapper and matching chainKinds preserve implicit-backbone filtering semantics.
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/esmfold2_export_bonds_bounds_test.cpp -o /tmp/esmfold2_export_bonds_bounds_test && /tmp/esmfold2_export_bonds_bounds_test
#include "esmfold2_export.h"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* label) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", label);
    ++gFailed;
  }
}

void expectRuntimeErrorExact(const std::function<void()>& fn, const std::string& expected, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    const std::string got = e.what();
    if (got != expected) {
      std::fprintf(stderr, "FAIL (%s): expected runtime_error \"%s\", got \"%s\"\n",
                   label, expected.c_str(), got.c_str());
      ++gFailed;
    }
    return;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (%s): expected std::runtime_error \"%s\", got non-runtime_error: %s\n",
                 label, expected.c_str(), e.what());
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected std::runtime_error \"%s\", but succeeded\n",
               label, expected.c_str());
  ++gFailed;
}

lf::DeclaredBond makeBond(int asymA, int resA, const char* atomA, int asymB, int resB, const char* atomB) {
  lf::DeclaredBond b;
  b.from.asym = asymA;
  b.from.residue = resA;
  b.from.atom = atomA;
  b.from.hasAtom = true;
  b.to.asym = asymB;
  b.to.residue = resB;
  b.to.atom = atomB;
  b.to.hasAtom = true;
  return b;
}

void testEmptyJsonArrayRefusal() {
  lf::Expanded req;
  const lf::Json emptyArr = lf::parseJson("[]");
  expectRuntimeErrorExact([&] { (void)lf::esmfold2DeclaredBonds(req, emptyArr); },
                          "ESMFold2 job JSON array is empty",
                          "empty JSON array throws runtime_error instead of out_of_range");
}

void testShortChainKindsRefusal() {
  const lf::Json topoJob = lf::parseJson(R"({
    "_bondsAreTopology": true,
    "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]]],
    "bondedAtomTypes": ["covale"],
    "bondedAtomOrders": ["sing"]
  })");

  // Case A: empty chainKinds with 1 polymer chain (a.asym == 0 >= chainKinds.size() == 0).
  {
    lf::Expanded req;
    req.chains = {"ACG"};
    req.chainKinds = {};
    req.bonds = {makeBond(0, 1, "C", 0, 2, "N")};
    expectRuntimeErrorExact([&] { (void)lf::esmfold2DeclaredBonds(req, topoJob); },
                            "Topology bond chain index 0 exceeds request.chainKinds",
                            "empty chainKinds throws instead of OOB at chain 0");
  }

  // Case B: 2 polymer chains, only 1 chainKind entry, topology bond on chain 1 (a.asym == 1 >= chainKinds.size() == 1).
  {
    lf::Expanded req;
    req.chains = {"ACG", "ACGU"};
    req.chainKinds = {"protein"};
    req.bonds = {makeBond(1, 1, "O3'", 1, 2, "P")};
    const lf::Json rnaTopoJob = lf::parseJson(R"({
      "_bondsAreTopology": true,
      "bondedAtomPairs": [[["B", 1, "O3'"], ["B", 2, "P"]]],
      "bondedAtomTypes": ["covale"],
      "bondedAtomOrders": ["sing"]
    })");
    expectRuntimeErrorExact([&] { (void)lf::esmfold2DeclaredBonds(req, rnaTopoJob); },
                            "Topology bond chain index 1 exceeds request.chainKinds",
                            "short chainKinds throws instead of OOB at chain 1");
  }
}

void testNegativeAndLigandAsymSafety() {
  const lf::Json topoJob = lf::parseJson(R"({
    "_bondsAreTopology": true,
    "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]]],
    "bondedAtomTypes": ["covale"],
    "bondedAtomOrders": ["sing"]
  })");

  // Negative asym indices must never index chains or chainKinds; bond is retained safely.
  {
    lf::Expanded req;
    req.chains = {"ACG"};
    req.chainKinds = {"protein"};
    req.bonds = {makeBond(-1, 1, "C", -1, 2, "N")};
    const auto retained = lf::esmfold2DeclaredBonds(req, topoJob);
    check(retained.size() == 1 && retained[0].from.asym == -1 && retained[0].to.asym == -1,
          "negative asym bond retained safely without OOB");
  }

  // Mixed negative b.asym with valid a.asym must not index OOB.
  {
    lf::Expanded req;
    req.chains = {"ACG"};
    req.chainKinds = {"protein"};
    req.bonds = {makeBond(0, 1, "C", -1, 2, "N")};
    const auto retained = lf::esmfold2DeclaredBonds(req, topoJob);
    check(retained.size() == 1 && retained[0].from.asym == 0 && retained[0].to.asym == -1,
          "mixed negative b.asym bond retained safely without OOB");
  }

  // Ligand-chain asym (>= chains.size()) must NOT trigger chainKinds refusal; ligand bond is retained.
  {
    lf::Expanded req;
    req.chains = {"ACG"};
    req.chainKinds = {"protein"};
    req.bonds = {makeBond(1, 1, "C1", 1, 2, "C2")};
    const auto retained = lf::esmfold2DeclaredBonds(req, topoJob);
    check(retained.size() == 1 && retained[0].from.asym == 1 && retained[0].to.asym == 1,
          "ligand-chain bond (asym >= chains.size()) retained safely");
  }
}

void testValidArrayAndBackboneControls() {
  // Valid 1-element JSON array wrapping a topology job drops implicit peptide link and keeps disulfide.
  const lf::Json arrJob = lf::parseJson(R"([{
    "_bondsAreTopology": true,
    "bondedAtomPairs": [
      [["A", 1, "C"], ["A", 2, "N"]],
      [["A", 1, "SG"], ["A", 3, "SG"]]
    ],
    "bondedAtomTypes": ["covale", "covale"],
    "bondedAtomOrders": ["sing", "sing"]
  }])");

  lf::Expanded req;
  req.chains = {"CGC"};
  req.chainKinds = {"protein"};
  req.bonds = {
      makeBond(0, 1, "C", 0, 2, "N"),
      makeBond(0, 1, "SG", 0, 3, "SG"),
  };

  const auto retained = lf::esmfold2DeclaredBonds(req, arrJob);
  check(retained.size() == 1, "array-wrapped topology drops implicit C-N and keeps SG-SG");
  if (retained.size() == 1) {
    check(retained[0].from.residue == 1 && retained[0].from.atom == "SG" &&
              retained[0].to.residue == 3 && retained[0].to.atom == "SG",
          "retained bond is disulfide SG-SG");
  }
}

}  // namespace

int main() {
  testEmptyJsonArrayRefusal();
  testShortChainKindsRefusal();
  testNegativeAndLigandAsymSafety();
  testValidArrayAndBackboneControls();
  if (gFailed) {
    std::fprintf(stderr, "esmfold2_export_bonds_bounds_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("esmfold2_export_bonds_bounds_test: PASS\n");
  return 0;
}
