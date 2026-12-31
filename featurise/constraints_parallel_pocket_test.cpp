// Standalone ASan/UBSan regression test for featurise/constraints.h:
// 1. Short parallel arrays in ConstraintTokens (asym, residue, ligandAtom) in boltzTokens/binderTokens/boltz2/chai1
// 2. batch.asymId[i] == INT_MIN signed-integer-overflow UBSan in constraintTokens
// 3. Pocket constraint with empty contacts and NaN/non-positive maxDistance in boltz2ConstraintFeatures
// 4. Valid constraint feature generation parity
#include "constraints.h"

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

struct MiniSpan {
  int from = 0;
  std::vector<std::string> atomNames;
};

struct MiniBatch {
  int tokens = 2, dense = 1;
  std::vector<std::string> chains = {"A"};
  std::vector<std::string> chainKinds = {"protein"};
  std::vector<int> asymId = {1, 2};
  std::vector<int> residueIndex = {1, 1};
  std::vector<float> refMask = {1.f, 1.f};
  std::vector<MiniSpan> ligandSpans = {{1, {"C1"}}};
};

}  // namespace

int main() {
  // 1. Short parallel arrays in ConstraintTokens must throw std::runtime_error instead of heap-OOB-reading.
  {
    lf::ConstraintTokens t;
    t.tokens = 3;
    t.polymerChains = 1;
    t.chains = {"AAA"};
    t.chainKinds = {"protein"};
    t.asym = {0};  // shorter than tokens=3
    t.residue = {1, 2, 3};
    t.ligandAtom = {"", "", ""};

    require(throwsRuntime([&] { (void)lf::binderTokens(t, 0, "test"); }),
            "binderTokens with short asym must throw");
    require(throwsRuntime([&] { (void)lf::boltzTokens(t, {0, 1, false, ""}, "test"); }),
            "boltzTokens with short asym must throw");

    std::vector<int> cls;
    std::vector<float> thr, con, poc;
    require(throwsRuntime([&] { lf::boltz2ConstraintFeatures(t, {}, cls, thr); }),
            "boltz2ConstraintFeatures with short asym must throw");
    require(throwsRuntime([&] { lf::chai1ConstraintFeatures(t, {}, con, poc); }),
            "chai1ConstraintFeatures with short asym must throw");

    // Short ligandAtom on a ligand lookup in boltzTokens must throw.
    lf::ConstraintTokens tLig;
    tLig.tokens = 2;
    tLig.polymerChains = 1;
    tLig.asym = {0, 1};
    tLig.residue = {1, 1};
    tLig.ligandAtom = {""};  // shorter than tokens=2
    require(throwsRuntime([&] { (void)lf::boltzTokens(tLig, {1, 1, true, "C1"}, "test"); }),
            "boltzTokens ligand lookup with short ligandAtom must throw");
  }

  // 2. batch.asymId[i] == INT_MIN must not trigger UBSan signed-integer-overflow (INT_MIN - 1).
  {
    MiniBatch b;
    b.asymId = {INT_MIN, 1};
    b.ligandSpans.clear();
    const lf::ConstraintTokens t = lf::constraintTokens(b);
    require(t.asym.size() == 2 && t.asym[0] == -1 && t.asym[1] == 0,
            "INT_MIN asymId must map safely to -1 without UB while valid asymId=1 maps to 0");
  }

  // 3. Pocket constraint with empty contacts and NaN / negative / Inf maxDistance must throw in boltz2ConstraintFeatures.
  {
    MiniBatch b;
    const lf::ConstraintTokens t = lf::constraintTokens(b);
    for (double badDist : {std::numeric_limits<double>::quiet_NaN(), -1.0, 0.0,
                           std::numeric_limits<double>::infinity()}) {
      lf::Constraint c;
      c.kind = lf::Constraint::Pocket;
      c.binder = 1;
      c.contacts = {};
      c.maxDistance = badDist;
      std::vector<int> cls;
      std::vector<float> thr;
      require(throwsRuntime([&] { lf::boltz2ConstraintFeatures(t, {c}, cls, thr); }),
              "boltz2ConstraintFeatures must reject invalid maxDistance even when pocket contacts is empty");
    }
  }

  // 4. Valid constraint feature generation parity (Boltz-2 and Chai-1).
  {
    MiniBatch b;
    const lf::ConstraintTokens t = lf::constraintTokens(b);
    lf::Constraint p;
    p.kind = lf::Constraint::Pocket;
    p.binder = 1;
    p.contacts = {{0, 1, false, ""}};
    p.maxDistance = 6.5;
    std::vector<int> cls;
    std::vector<float> thr;
    lf::boltz2ConstraintFeatures(t, {p}, cls, thr);
    require(cls.size() == 4 && cls[0 * 2 + 1] == lf::CC_POCKET_BINDER && cls[1 * 2 + 0] == lf::CC_BINDER_POCKET,
            "valid boltz2 pocket classes must match expected matrix entries");
    require(thr[0 * 2 + 1] == 6.5f && thr[1 * 2 + 0] == 6.5f,
            "valid boltz2 pocket threshold must match 6.5");

    std::vector<float> con, poc;
    lf::chai1ConstraintFeatures(t, {p}, con, poc);
    require(poc.size() == 4 && poc[0 * 2 + 1] == 6.5f && poc[1 * 2 + 0] == -1.f,
            "valid chai1 pocket matrix must match expected entries");
  }

  std::printf("PASS constraints_parallel_pocket_test\n");
  return 0;
}
