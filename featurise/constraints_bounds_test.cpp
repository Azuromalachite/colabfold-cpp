// Standalone ASan/UBSan regression test for featurise/constraints.h bounds guards.
// Build:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/constraints_bounds_test.cpp -o /tmp/constraints_bounds_test && /tmp/constraints_bounds_test
#include "constraints.h"
#include <cassert>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct MiniSpan { int from = 0; std::vector<std::string> atomNames; };
struct MiniBatch {
  int tokens = 2, dense = 2;
  std::vector<std::string> chains = {"A", "A"};
  std::vector<std::string> chainKinds = {"protein", "protein"};
  std::vector<int> asymId = {1, 2};
  std::vector<int> residueIndex = {1, 1};
  std::vector<float> refMask = {1.f, 0.f, 1.f, 1.f};
  std::vector<MiniSpan> ligandSpans;
};

bool throwsRuntime(const std::function<void()>& fn) {
  try { fn(); return false; } catch (const std::runtime_error&) { return true; }
}

}  // namespace

int main() {
  // 1. Out-of-bounds ligandSpan in constraintTokens must throw rather than heap-OOB-write.
  {
    MiniBatch b;
    b.ligandSpans = {{-1, {"C1"}}};
    assert(throwsRuntime([&] { (void)lf::constraintTokens(b); }));
    b.ligandSpans = {{2, {"C1"}}};
    assert(throwsRuntime([&] { (void)lf::constraintTokens(b); }));
    b.ligandSpans = {{1, {"C1", "C2"}}};
    assert(throwsRuntime([&] { (void)lf::constraintTokens(b); }));
  }

  // 2. Short refMask or negative tokens/dense must throw cleanly.
  {
    MiniBatch b;
    b.refMask.pop_back();
    assert(throwsRuntime([&] { (void)lf::constraintTokens(b); }));
    MiniBatch bNeg;
    bNeg.tokens = -1;
    assert(throwsRuntime([&] { (void)lf::constraintTokens(bNeg); }));
  }

  // 3. boltz2ForcePairs called with constraintTokens(b, everyAtom=false) must throw cleanly
  //    instead of heap-OOB-reading empty atomSlots.
  {
    MiniBatch b;
    const lf::ConstraintTokens tNoAtoms = lf::constraintTokens(b, /*everyAtom=*/false);
    lf::Constraint c;
    c.kind = lf::Constraint::Contact;
    c.token1 = {0, 1, false, ""};
    c.token2 = {1, 1, false, ""};
    c.maxDistance = 6.0;
    c.force = true;
    std::vector<float> pairs, thr, grp, neg;
    assert(throwsRuntime([&] { lf::boltz2ForcePairs(tNoAtoms, {c}, pairs, thr, grp, neg); }));

    // With everyAtom=true, valid forced contact emits exact Cartesian product (slot 0 x slots {2, 3}).
    const lf::ConstraintTokens tAtoms = lf::constraintTokens(b, /*everyAtom=*/true);
    lf::boltz2ForcePairs(tAtoms, {c}, pairs, thr, grp, neg);
    assert(pairs.size() == 4 && pairs[0] == 0.f && pairs[1] == 2.f && pairs[2] == 0.f && pairs[3] == 3.f);
    assert(thr.size() == 2 && grp.size() == 2 && neg.size() == 2);
  }

  // 4. Negative t.tokens in boltz2ConstraintFeatures / chai1ConstraintFeatures must throw.
  {
    lf::ConstraintTokens t;
    t.tokens = -1;
    std::vector<int> cls;
    std::vector<float> thr, con, poc;
    assert(throwsRuntime([&] { lf::boltz2ConstraintFeatures(t, {}, cls, thr); }));
    assert(throwsRuntime([&] { lf::chai1ConstraintFeatures(t, {}, con, poc); }));
  }

  std::printf("PASS constraints_bounds_test\n");
  return 0;
}
