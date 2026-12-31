#include "steer.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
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

void expectThrow(const char* msg, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::cerr << "FAIL (expected throw): " << msg << "\n";
  ++gFails;
}

be2steer::Spec makeSpec(const std::string& kind) {
  be2steer::Spec s;
  s.kind = kind;
  return s;
}

void testSymComBounds() {
  const std::vector<double> coords = {0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0};
  const std::map<std::string, double> prm = {{"buffer", 5.0}};

  // Negative nPad
  {
    be2steer::Tables t;
    t.nPad = -1;
    expectThrow("SK_SYM_COM negative nPad in evalSpecScalar", [&] {
      (void)be2steer::energy("SymmetricChainCOMPotential", 0, coords.data(), t, prm);
    });
    expectThrow("CompiledPlan::build negative nPad", [&] {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, {makeSpec("SymmetricChainCOMPotential")}, false);
    });
  }

  // Short pad / chain relative to nPad
  {
    be2steer::Tables t;
    t.nPad = 4;
    t.pad = {1, 1};
    t.chain = {0, 1, 0, 1};
    t.chainSizes = {2, 2};
    t.pairA = {0};
    t.pairB = {1};
    expectThrow("SK_SYM_COM short pad in evalSpecScalar", [&] {
      (void)be2steer::energy("SymmetricChainCOMPotential", 0, coords.data(), t, prm);
    });
    expectThrow("SK_SYM_COM short pad in CompiledPlan::build", [&] {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, {makeSpec("SymmetricChainCOMPotential")}, false);
    });
  }

  // Active atom chain out of [0, nChain)
  {
    be2steer::Tables t;
    t.nPad = 2;
    t.pad = {1, 1};
    t.chain = {0, 2};
    t.chainSizes = {1, 1};
    t.pairA = {0};
    t.pairB = {1};
    expectThrow("SK_SYM_COM active chain >= nChain", [&] {
      (void)be2steer::energy("SymmetricChainCOMPotential", 0, coords.data(), t, prm);
    });
    expectThrow("SK_SYM_COM active chain >= nChain in CompiledPlan::build", [&] {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, {makeSpec("SymmetricChainCOMPotential")}, false);
    });
  }

  // Short pairB or out-of-range pa/pb
  {
    be2steer::Tables t;
    t.nPad = 2;
    t.pad = {1, 1};
    t.chain = {0, 1};
    t.chainSizes = {1, 1};
    t.pairA = {0, 1};
    t.pairB = {1};
    expectThrow("SK_SYM_COM short pairB", [&] {
      (void)be2steer::energy("SymmetricChainCOMPotential", 0, coords.data(), t, prm);
    });
    t.pairB = {1, 5};
    expectThrow("SK_SYM_COM pb >= nChain", [&] {
      (void)be2steer::energy("SymmetricChainCOMPotential", 0, coords.data(), t, prm);
    });
    t.pairA = {-1, 0};
    t.pairB = {0, 1};
    expectThrow("SK_SYM_COM negative pa", [&] {
      (void)be2steer::energy("SymmetricChainCOMPotential", 0, coords.data(), t, prm);
    });
  }

  // Positive controls: padded sentinel t.chain[a] ignored, empty tables return 0.0 cleanly
  {
    be2steer::Tables t;
    t.nPad = 3;
    t.pad = {1, 1, 0};
    t.chain = {0, 1, -99};  // padded atom sentinel must be ignored
    t.chainSizes = {1, 1};
    t.pairA = {0};
    t.pairB = {1};
    std::vector<double> grad(9, 0.0);
    const double e = be2steer::energy("SymmetricChainCOMPotential", 0, coords.data(), t, prm, grad.data(), 1.0);
    check(std::fabs(e - 4.0) < 1e-12, "SK_SYM_COM ignores padded sentinel chain and computes exact energy");

    be2steer::Tables emptyT;
    emptyT.nPad = 0;
    check(be2steer::energy("SymmetricChainCOMPotential", 0, coords.data(), emptyT, prm) == 0.0,
          "SK_SYM_COM empty nPad=0 nChain=0 returns 0.0");
  }
}

void testPoseBustersBounds() {
  const std::vector<double> coords = {0, 0, 0, 1.5, 0, 0, 3.0, 0, 0};
  const std::map<std::string, double> prm = {{"bond_buffer", 0.2}, {"angle_buffer", 0.2}, {"clash_buffer", 0.15}};
  const std::vector<be2steer::Spec> specs = {makeSpec("PoseBustersPotential")};

  // Truncated rbUpper
  {
    be2steer::Tables t;
    t.nPad = 3;
    t.rbI = {0, 1};
    t.rbJ = {1, 2};
    t.rbBond = {1, 1};
    t.rbAngle = {0, 0};
    t.rbLower = {1.0, 1.0};
    t.rbUpper = {2.0};  // shorter than rbI
    expectThrow("SK_POSEBUSTERS short rbUpper in evalSpecScalar", [&] {
      (void)be2steer::energy("PoseBustersPotential", 0, coords.data(), t, prm);
    });
    expectThrow("SK_POSEBUSTERS short rbUpper in CompiledPlan::build", [&] {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, specs, true);
    });

    be2steer::detail::CompiledPlan rawPlan;
    rawPlan.kinds = {be2steer::detail::SK_POSEBUSTERS};
    std::vector<be2steer::detail::FlatParams> fps(1);
    fps[0].bondBuffer = 0.2;
    fps[0].angleBuffer = 0.2;
    fps[0].clashBuffer = 0.15;
    std::vector<be2steer::detail::ParticleGdState::RbStepBounds> rbStep;
    expectThrow("prepareRbStepBounds short rbUpper", [&] {
      be2steer::detail::prepareRbStepBounds(t, rawPlan, fps, rbStep);
    });

    be2steer::detail::ParticleGdState::RbStepBounds shortB;
    shortB.lo = {1.0};
    shortB.hi = {2.0};
    shortB.lo2Safe = {1.0};
    shortB.hi2Safe = {4.0};
    be2steer::detail::Bitset64 bits;
    expectThrow("evalLocalSpecActive short RbStepBounds", [&] {
      (void)be2steer::detail::evalLocalSpecActive(be2steer::detail::SK_POSEBUSTERS, 0, coords.data(), t, rawPlan,
                                                  fps[0], shortB, nullptr, 1.0, true, bits);
    });
  }

  // Truncated rbJ during buildIncidence even when specs has no PoseBusters spec
  {
    be2steer::Tables t;
    t.nPad = 3;
    t.rbI = {0, 1};
    t.rbJ = {1};
    expectThrow("CompiledPlan::build incidence short rbJ", [&] {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, {}, true);
    });
  }
}

void testChiralStereoAndClashBounds() {
  const std::vector<double> coords = {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1};
  const std::map<std::string, double> prm = {{"buffer", 0.5}, {"minimum_distance", 2.0}};

  // Chiral short chiralOri
  {
    be2steer::Tables t;
    t.nPad = 4;
    t.chiral = {{0, 1, 2, 3}, {1, 2, 3, 0}};
    t.chiralOri = {1};
    expectThrow("SK_CHIRAL short chiralOri in evalSpecScalar", [&] {
      (void)be2steer::energy("ChiralAtomPotential", 0, coords.data(), t, prm);
    });
    expectThrow("SK_CHIRAL short chiralOri in CompiledPlan::build", [&] {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, {makeSpec("ChiralAtomPotential")}, false);
    });
    be2steer::detail::CompiledPlan rawPlan;
    be2steer::detail::FlatParams fp;
    fp.buffer = 0.5;
    be2steer::detail::ParticleGdState::RbStepBounds rbB;
    be2steer::detail::Bitset64 bits;
    expectThrow("SK_CHIRAL short chiralOri in evalLocalSpecActive", [&] {
      (void)be2steer::detail::evalLocalSpecActive(be2steer::detail::SK_CHIRAL, 0, coords.data(), t, rawPlan,
                                                  fp, rbB, nullptr, 1.0, true, bits);
    });
  }

  // Stereo short stereoOri
  {
    be2steer::Tables t;
    t.nPad = 4;
    t.stereo = {{0, 1, 2, 3}, {1, 2, 3, 0}};
    t.stereoOri = {0};
    expectThrow("SK_STEREO short stereoOri in evalSpecScalar", [&] {
      (void)be2steer::energy("StereoBondPotential", 0, coords.data(), t, prm);
    });
    expectThrow("SK_STEREO short stereoOri in CompiledPlan::build", [&] {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, {makeSpec("StereoBondPotential")}, false);
    });
    be2steer::detail::CompiledPlan rawPlan;
    be2steer::detail::FlatParams fp;
    fp.buffer = 0.5;
    be2steer::detail::ParticleGdState::RbStepBounds rbB;
    be2steer::detail::Bitset64 bits;
    expectThrow("SK_STEREO short stereoOri in evalLocalSpecActive", [&] {
      (void)be2steer::detail::evalLocalSpecActive(be2steer::detail::SK_STEREO, 0, coords.data(), t, rawPlan,
                                                  fp, rbB, nullptr, 1.0, true, bits);
    });
  }

  // Local clash short clashJ
  {
    be2steer::Tables t;
    t.nPad = 4;
    t.clashI = {0, 1};
    t.clashJ = {2};
    expectThrow("SK_LOCAL_CLASH short clashJ in evalSpecScalar", [&] {
      (void)be2steer::energy("PolymerLocalClashPotential", 0, coords.data(), t, prm);
    });
    expectThrow("SK_LOCAL_CLASH short clashJ in CompiledPlan::build", [&] {
      be2steer::detail::CompiledPlan plan;
      plan.build(t, {makeSpec("PolymerLocalClashPotential")}, true);
    });
    be2steer::detail::CompiledPlan rawPlan;
    be2steer::detail::FlatParams fp;
    fp.minDistance = 2.0;
    be2steer::detail::ParticleGdState::RbStepBounds rbB;
    be2steer::detail::Bitset64 bits;
    expectThrow("SK_LOCAL_CLASH short clashJ in evalLocalSpecActive", [&] {
      (void)be2steer::detail::evalLocalSpecActive(be2steer::detail::SK_LOCAL_CLASH, 0, coords.data(), t, rawPlan,
                                                  fp, rbB, nullptr, 1.0, true, bits);
    });
  }

  // Positive control: valid tables across all four potentials
  {
    be2steer::Tables t;
    t.nPad = 4;
    t.rbI = {0};
    t.rbJ = {1};
    t.rbBond = {1};
    t.rbAngle = {0};
    t.rbLower = {1.0};
    t.rbUpper = {1.0};
    t.chiral = {{0, 1, 2, 3}};
    t.chiralOri = {1};
    t.stereo = {{0, 1, 2, 3}};
    t.stereoOri = {1};
    t.clashI = {0};
    t.clashJ = {1};
    const std::vector<be2steer::Spec> specs = {
        makeSpec("PoseBustersPotential"), makeSpec("ChiralAtomPotential"),
        makeSpec("StereoBondPotential"), makeSpec("PolymerLocalClashPotential")};
    be2steer::detail::CompiledPlan plan;
    plan.build(t, specs, true);
    check(std::isfinite(be2steer::energy("PoseBustersPotential", 0, coords.data(), t,
                                         {{"bond_buffer", 0.2}, {"angle_buffer", 0.2}, {"clash_buffer", 0.15}})),
          "valid PoseBusters evaluates cleanly");
    check(std::isfinite(be2steer::energy("ChiralAtomPotential", 1, coords.data(), t, prm)),
          "valid ChiralAtom evaluates cleanly");
    check(std::isfinite(be2steer::energy("StereoBondPotential", 2, coords.data(), t, prm)),
          "valid StereoBond evaluates cleanly");
    check(be2steer::energy("PolymerLocalClashPotential", 3, coords.data(), t, prm) > 0.0,
          "valid PolymerLocalClash evaluates cleanly");
  }
}

}  // namespace

int main() {
  testSymComBounds();
  testPoseBustersBounds();
  testChiralStereoAndClashBounds();

  if (gFails != 0) {
    std::cerr << "steer_parallel_table_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "steer_parallel_table_bounds_test PASSED\n";
  return 0;
}
