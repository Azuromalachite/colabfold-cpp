// Standalone UBSan/ASan regression test for rfd4p/featurise/links.h formal-charge overflow guards.
#include "links.h"
#include <cassert>
#include <climits>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

struct TestSite {
  size_t n = 2;
  std::vector<std::string> element, atomName, resName, chainId, insCode;
  std::vector<int> resId, charge, chainType;
  std::vector<double> x, y, z;
};

using TestDict = rfd4p::links::Dictionary<std::map<std::string, std::map<std::string, std::vector<std::string>>>>;

TestSite makePairSite(const std::string& el0, int q0) {
  TestSite s;
  s.n = 2;
  s.element = {el0, "C"};
  s.atomName = {el0, "C"};
  s.resName = {"ALA", "ALA"};
  s.chainId = {"A", "A"};
  s.insCode = {"", ""};
  s.resId = {1, 2};
  s.charge = {q0, 0};
  s.chainType = {0, 0};
  s.x = {0.0, 1.4};
  s.y = {0.0, 0.0};
  s.z = {0.0, 0.0};
  return s;
}

}  // namespace

int main() {
  TestDict dict;
  dict.polymerizationAtoms = [](const std::string&, int) -> std::pair<std::string, std::string> {
    return {"C", "N"};
  };

  // 1. validateInferredPolymerBond with INT_MAX charge must not trigger UBSan signed-integer-overflow.
  {
    const TestSite s = makePairSite("N", INT_MAX);
    const std::vector<double> deg = {1.0, 1.0};
    rfd4p::links::validateInferredPolymerBond(s, 0, 1, deg, [](int) { return false; }, dict);
  }

  // 2. INT_MAX formal charge on N in overvalent() must not trigger UBSan signed-integer-overflow.
  {
    const TestSite s = makePairSite("N", INT_MAX);
    rfd4p::links::LinkState<TestSite, TestDict> L(s, dict, {{0, 1, rfd4p::links::SINGLE}});
    const std::vector<double> deg = {1.0, 1.0};
    assert(!L.overvalent(0, deg));
  }

  // 3. Large bond-type degreeWeight (INT_MAX) with O(charge=-3) passes validValence() without throwing
  //    (bondOrder=1, charge in [-4,4]), then reaches resolveOvervalentAtoms() with excess=2147483648.0 > INT_MAX:
  //    must not trigger UBSan float-cast-overflow when computing hydrogen drop count.
  {
    const TestSite s = makePairSite("O", -3);
    rfd4p::links::LinkState<TestSite, TestDict> L(s, dict, {{0, 1, INT_MAX}});
    const auto impacted = L.resolveOvervalentAtoms();
    assert(impacted.size() == 2);
  }

  // 4. Full resolveLinkChemistry with O(charge=-3) and large bond type must never trigger UBSan
  //    (throws expected Unresolved link valence runtime_error, never out-of-table probe error or UB).
  {
    const TestSite s = makePairSite("O", -3);
    bool threwExpected = false;
    try {
      (void)rfd4p::links::resolveLinkChemistry(s, dict, {{0, 1, INT_MAX}});
    } catch (const std::runtime_error& e) {
      threwExpected = std::string(e.what()).find("Unresolved link valence") != std::string::npos;
    }
    assert(threwExpected);
  }

  // 5. Boundary deg=13 (where deg+h reaches 17 > 16) must skip out-of-table probes and throw
  //    "Unresolved link valence", never "outside the generated table".
  {
    const TestSite s = makePairSite("O", 0);
    bool threwExpected = false;
    try {
      (void)rfd4p::links::resolveLinkChemistry(s, dict, {{0, 1, 13}});
    } catch (const std::runtime_error& e) {
      const std::string msg = e.what();
      threwExpected = msg.find("Unresolved link valence") != std::string::npos &&
                      msg.find("outside the generated table") == std::string::npos;
    }
    assert(threwExpected);
  }

  std::printf("PASS links_charge_overflow_test\n");
  return 0;
}
