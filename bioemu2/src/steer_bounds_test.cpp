#include "steer.h"

#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

be2steer::Spec makeSpec(const std::string& kind, double tol = 10.0) {
  be2steer::Spec s;
  s.kind = kind;
  s.sigmaTolerance = tol;
  return s;
}

void testHostTablesSymMismatch() {
  be2steer::Tables t;
  t.nPad = 4;
  t.chainSizes = {2, 2};
  t.symA = {0, 1};
  t.symB = {1};  // shorter than symA
  bool threw = false;
  try { be2steer::hostTables(t, {}); } catch (const std::runtime_error&) { threw = true; }
  check(threw, "hostTables throws on symA/symB length mismatch");
}

void testHostTablesSymOutOfBounds() {
  // Negative index
  {
    be2steer::Tables t;
    t.nPad = 4;
    t.chainSizes = {2, 2};
    t.symA = {-1};
    t.symB = {0};
    bool threw = false;
    try { be2steer::hostTables(t, {}); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "hostTables throws on negative symA index");
  }
  // Index >= chainSizes.size()
  {
    be2steer::Tables t;
    t.nPad = 4;
    t.chainSizes = {2, 2};
    t.symA = {0};
    t.symB = {2};
    bool threw = false;
    try { be2steer::hostTables(t, {}); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "hostTables throws on symB >= chainSizes.size()");
  }
}

void testHostTablesRefNotTriplet() {
  // bondRef length not divisible by 3 (e.g. 4 reads bondRef[4], bondRef[5] OOB)
  {
    be2steer::Tables t;
    t.nPad = 2;
    t.bondRef = {1.0, 2.0, 0.1, 1.5};
    bool threw = false;
    try { be2steer::hostTables(t, {makeSpec("BondLengthPotential")}); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "hostTables throws on bondRef.size() % 3 != 0");
  }
  // angleRef length not divisible by 3
  {
    be2steer::Tables t;
    t.nPad = 3;
    t.angleRef = {90.0, 120.0, 5.0, 100.0, 110.0};
    bool threw = false;
    try { be2steer::hostTables(t, {makeSpec("BondAnglePotential")}); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "hostTables throws on angleRef.size() % 3 != 0");
  }
}

void testBondBoundsLengthMismatch() {
  const std::vector<double> coords = {0, 0, 0, 2, 0, 0, 4, 0, 0};
  const std::vector<be2steer::Spec> specs = {makeSpec("BondLengthPotential")};

  // bondJ shorter than bondI
  {
    be2steer::Tables t;
    t.nPad = 3;
    t.bondI = {0, 1};
    t.bondJ = {1};
    t.bondLower[0] = {1.0, 1.0};
    t.bondUpper[0] = {2.0, 2.0};
    bool threwEval = false;
    try { (void)be2steer::energy("BondLengthPotential", 0, coords.data(), t, {}); } catch (const std::runtime_error&) { threwEval = true; }
    check(threwEval, "evalSpecScalar throws when bondJ.size() < bondI.size()");
    bool threwPlan = false;
    try {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, specs, true);
    } catch (const std::runtime_error&) { threwPlan = true; }
    check(threwPlan, "CompiledPlan::build throws when bondJ.size() < bondI.size()");
  }

  // bondLower / bondUpper shorter than bondI
  {
    be2steer::Tables t;
    t.nPad = 3;
    t.bondI = {0, 1};
    t.bondJ = {1, 2};
    t.bondLower[0] = {1.0};
    t.bondUpper[0] = {2.0, 2.0};
    bool threwEval = false;
    try { (void)be2steer::energy("BondLengthPotential", 0, coords.data(), t, {}); } catch (const std::runtime_error&) { threwEval = true; }
    check(threwEval, "evalSpecScalar throws when bondLower shorter than bondI");
    bool threwPlan = false;
    try {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, specs, false);
    } catch (const std::runtime_error&) { threwPlan = true; }
    check(threwPlan, "CompiledPlan::build throws when bondLower shorter than bondI");
  }
}

void testAngleBoundsLengthMismatch() {
  const std::vector<double> coords = {0, 0, 0, 1, 0, 0, 1, 1, 0, 2, 1, 0};
  const std::vector<be2steer::Spec> specs = {makeSpec("BondAnglePotential")};

  // angleC shorter than angleI
  {
    be2steer::Tables t;
    t.nPad = 4;
    t.angleI = {0, 1};
    t.angleJ = {2, 3};
    t.angleC = {1};
    t.angleLower[0] = {0.5, 0.5};
    t.angleUpper[0] = {2.5, 2.5};
    bool threwEval = false;
    try { (void)be2steer::energy("BondAnglePotential", 0, coords.data(), t, {}); } catch (const std::runtime_error&) { threwEval = true; }
    check(threwEval, "evalSpecScalar throws when angleC.size() < angleI.size()");
    bool threwPlan = false;
    try {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, specs, true);
    } catch (const std::runtime_error&) { threwPlan = true; }
    check(threwPlan, "CompiledPlan::build throws when angleC.size() < angleI.size()");
  }

  // angleUpper shorter than angleI
  {
    be2steer::Tables t;
    t.nPad = 4;
    t.angleI = {0, 1};
    t.angleJ = {2, 3};
    t.angleC = {1, 2};
    t.angleLower[0] = {0.5, 0.5};
    t.angleUpper[0] = {2.5};
    bool threwEval = false;
    try { (void)be2steer::energy("BondAnglePotential", 0, coords.data(), t, {}); } catch (const std::runtime_error&) { threwEval = true; }
    check(threwEval, "evalSpecScalar throws when angleUpper shorter than angleI");
    bool threwPlan = false;
    try {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, specs, false);
    } catch (const std::runtime_error&) { threwPlan = true; }
    check(threwPlan, "CompiledPlan::build throws when angleUpper shorter than angleI");
  }
}

void testValidPositiveControl() {
  be2steer::Tables t;
  t.nPad = 3;
  t.chainSizes = {2, 2};
  t.symA = {0};
  t.symB = {1};
  t.bondI = {0};
  t.bondJ = {1};
  t.bondRef = {1.0, 2.0, 0.1};
  t.angleI = {0};
  t.angleJ = {2};
  t.angleC = {1};
  t.angleRef = {80.0, 100.0, 2.0};
  const std::vector<be2steer::Spec> specs = {makeSpec("BondLengthPotential"), makeSpec("BondAnglePotential")};
  be2steer::hostTables(t, specs);
  check(t.pairA.size() == 1 && t.pairB.size() == 1, "valid hostTables populates pairA/pairB");
  be2steer::detail::CompiledPlan plan;
  plan.build(t, specs, true);
  const std::vector<double> coords = {0, 0, 0, 1.5, 0, 0, 1.5, 1.5, 0};
  const double eb = be2steer::energy("BondLengthPotential", 0, coords.data(), t, {});
  const double ea = be2steer::energy("BondAnglePotential", 1, coords.data(), t, {});
  check(eb == 0.0 && ea == 0.0, "valid bond and angle potentials evaluate cleanly to 0 within bounds");
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--case=", 7) == 0) only = argv[i] + 7;
  }
  auto run = [&](const char* name, auto fn) {
    if (only.empty() || only == name) fn();
  };
  run("sym-mismatch", testHostTablesSymMismatch);
  run("sym-oob", testHostTablesSymOutOfBounds);
  run("ref-triplet", testHostTablesRefNotTriplet);
  run("bond-bounds", testBondBoundsLengthMismatch);
  run("angle-bounds", testAngleBoundsLengthMismatch);
  run("positive", testValidPositiveControl);

  if (gFails) {
    std::cerr << "steer_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "steer_bounds_test PASSED\n";
  return 0;
}
