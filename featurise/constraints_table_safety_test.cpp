// Regression tests for safety guards and NaN strict-weak-ordering fixes in featurise/constraints.h:
//   1. boltz2ContactTable: float-cast-overflow guard (NaN, +/-Inf, >= 2^31, < -2^31),
//      threshold bounds for cls >= 2, C >= 0, and NaN non-aliasing with finite thresholds.
//   2. chai1RestraintTable: pocket length mismatch (raw-pointer OOB), C >= 0, and
//      NaN non-aliasing with finite restraints.
//   3. boltz2ForcePairs & chai1ConstraintFeatures: consistent constraintDistanceOk checks.
//
// Compile & run:
//   c++ -std=c++17 -O1 -Wall -Wextra -ffp-contract=off \
//     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
//     -fsanitize=undefined -fno-sanitize-recover=all -Ifeaturise \
//     featurise/constraints_table_safety_test.cpp -o /tmp/cts_test && /tmp/cts_test
#include "constraints.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace lf;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class F>
void expectThrows(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  require(false, msg);
}

}  // namespace

int main() {
  constexpr int C = 4;
  std::vector<float> fourierW(C, 0.25f), fourierB(C, 0.1f);
  std::vector<float> encoderW((4 + C) * C, 0.05f), encoderB(C, 0.0f);
  std::vector<float> unspec(C, 1.0f), unsel(C, 2.0f);
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();

  // 1. boltz2ContactTable guards & NaN strict-weak-ordering non-aliasing
  {
    // Mixed finite (6.0f) + NaN thresholds must NOT alias NaN to 6.0f (previously collapsed to 1 finite row!)
    const ContactTable mixed = boltz2ContactTable({2.f, 2.f, 2.f}, {6.f, qnan, qnan},
                                                  fourierW.data(), fourierB.data(),
                                                  encoderW.data(), encoderB.data(),
                                                  unspec.data(), unsel.data(), C);
    require(mixed.entries == 2, "boltz2ContactTable NaN must not alias finite threshold");
    require(mixed.index[0] == 0.f && mixed.index[1] == 1.f && mixed.index[2] == 1.f,
            "boltz2ContactTable NaN index slots");
    require(std::isfinite(mixed.table[0]) && std::isnan(mixed.table[(size_t)C]),
            "boltz2ContactTable finite row stays finite and NaN row propagates NaN");

    // Non-finite and out-of-int32-range classes must throw instead of UBSan float-cast-overflow
    for (float badCls : {qnan, pinf, -pinf, 2147483648.0f, -4294967296.0f}) {
      expectThrows([&] {
        (void)boltz2ContactTable({0.f, badCls}, {0.f, 6.f}, fourierW.data(), fourierB.data(),
                                 encoderW.data(), encoderB.data(), unspec.data(), unsel.data(), C);
      }, "boltz2ContactTable out-of-range/non-finite class must throw");
    }

    // Short threshold vector for cls >= 2 must throw instead of reading OOB
    expectThrows([&] {
      (void)boltz2ContactTable({0.f, 2.f}, {0.f}, fourierW.data(), fourierB.data(),
                               encoderW.data(), encoderB.data(), unspec.data(), unsel.data(), C);
    }, "boltz2ContactTable short threshold must throw");

    // Negative channel count C must throw
    expectThrows([&] {
      (void)boltz2ContactTable({0.f}, {0.f}, fourierW.data(), fourierB.data(),
                               encoderW.data(), encoderB.data(), unspec.data(), unsel.data(), -1);
    }, "boltz2ContactTable negative C must throw");
  }
  std::printf("PASS boltz2ContactTable safety & NaN ordering tests\n");

  // 2. chai1RestraintTable guards & NaN strict-weak-ordering non-aliasing
  {
    std::vector<float> weights(14 * C, 0.1f);
    // Mixed finite (8.0f) + NaN must NOT alias NaN to 8.0f (previously collapsed to 1 finite non-zero row!)
    const ContactTable mixed = chai1RestraintTable({-1.f, 8.f, qnan, qnan}, {-1.f, -1.f, -1.f, -1.f},
                                                   weights.data(), C);
    require(mixed.entries == 3 && mixed.index[0] == 0.f && mixed.index[1] == 1.f &&
                mixed.index[2] == 2.f && mixed.index[3] == 2.f,
            "chai1RestraintTable NaN must not alias finite contact");
    const ContactTable mixedP = chai1RestraintTable({-1.f, -1.f, -1.f}, {-1.f, 10.f, qnan},
                                                    weights.data(), C);
    require(mixedP.entries == 3 && mixedP.index[1] == 1.f && mixedP.index[2] == 2.f,
            "chai1RestraintTable NaN must not alias finite pocket");

    // Pocket shorter or longer than contact must throw instead of raw-pointer heap OOB read
    expectThrows([&] { (void)chai1RestraintTable({-1.f, 8.f}, {-1.f}, weights.data(), C); },
                 "chai1RestraintTable short pocket must throw");
    expectThrows([&] { (void)chai1RestraintTable({-1.f}, {-1.f, 8.f}, weights.data(), C); },
                 "chai1RestraintTable long pocket must throw");

    // Negative channel count C must throw
    expectThrows([&] { (void)chai1RestraintTable({-1.f}, {-1.f}, weights.data(), -1); },
                 "chai1RestraintTable negative C must throw");
  }
  std::printf("PASS chai1RestraintTable safety & NaN ordering tests\n");

  // 3. boltz2ForcePairs & chai1ConstraintFeatures consistent constraintDistanceOk guards
  {
    ConstraintTokens ct;
    ct.tokens = 2;
    ct.polymerChains = 1;
    ct.chains = {"AA"};
    ct.chainKinds = {"protein"};
    ct.asym = {0, 0};
    ct.residue = {1, 2};
    ct.atomSlots = {{0}, {1}};

    Constraint badForce;
    badForce.kind = Constraint::Contact;
    badForce.force = true;
    badForce.token1 = {0, 1, false, ""};
    badForce.token2 = {0, 2, false, ""};

    for (double badDist : {0.0, -5.0, -1e39, 1e-50, 1e39, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
      badForce.maxDistance = badDist;
      std::vector<float> p, th, g, neg, cMat, pMat;
      expectThrows([&] { boltz2ForcePairs(ct, {badForce}, p, th, g, neg); },
                   "boltz2ForcePairs bad maxDistance must throw");
      expectThrows([&] { chai1ConstraintFeatures(ct, {badForce}, cMat, pMat); },
                   "chai1ConstraintFeatures bad maxDistance must throw");
    }

    badForce.maxDistance = 8.0;
    std::vector<float> p, th, g, neg, cMat, pMat;
    boltz2ForcePairs(ct, {badForce}, p, th, g, neg);
    require(p.size() == 2 && th.size() == 1 && th[0] == 8.f, "boltz2ForcePairs valid distance");
    chai1ConstraintFeatures(ct, {badForce}, cMat, pMat);
    require(cMat.size() == 4 && cMat[1] == 8.f, "chai1ConstraintFeatures valid distance");
  }
  std::printf("PASS boltz2ForcePairs & chai1ConstraintFeatures maxDistance tests\n");
  return 0;
}
