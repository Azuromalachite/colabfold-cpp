// Standalone regression test for fused single-channel VDW mask filtering and inactive-channel NaN Verlet invalidation.
// Build and run from repository root:
//   g++ -O2 -std=c++20 -pthread -fsanitize=address,undefined,float-cast-overflow bioemu2/src/steer_vdw_mask_verlet_test.cpp -o steer_vdw_mask_verlet_test && ./steer_vdw_mask_verlet_test
#include "steer.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

static be2steer::Spec makeVdwSpec(const std::string& kind, bool withBuffer, double buffer, double interval = 1.0) {
  be2steer::Spec s;
  s.kind = kind;
  if (withBuffer) s.params["buffer"] = be2steer::Param::constant(buffer);
  s.params["guidance_weight"] = be2steer::Param::constant(1.0);
  s.params["guidance_interval"] = be2steer::Param::constant(interval);
  s.params["resampling_weight"] = be2steer::Param::constant(1.0);
  return s;
}

static double singleEnergy(const be2steer::Spec& spec, int idx, const double* c,
                           const be2steer::Tables& t, const be2steer::StepParams& prm, double* grad) {
  std::map<std::string, double> at;
  for (const auto& k : be2steer::paramNames()) at[k] = prm.buffers.at(k)[idx];
  return be2steer::energy(spec.kind, idx, c, t, at, grad, 1.0);
}

int main() {
  // 1. Single-chain system where interMask includes non-polymer atoms (polyMask == 0):
  //    energies() fused path must NOT score non-polymer atoms inside IntraChainVDWOverlapPotential.
  {
    be2steer::Tables t;
    t.nPad = 3;
    t.pad = {1, 1, 1};
    t.chain = {0, 0, 0};
    t.radius = {1.7, 1.7, 1.7};
    t.interMask = {1, 1, 1};
    t.polyMask = {0, 0, 1};
    t.chainSizes = {3};

    std::vector<double> c = {
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        100.0, 0.0, 0.0,
    };
    const std::vector<be2steer::Spec> specs = {
        makeVdwSpec("InterChainVDWOverlapPotential", true, 0.225),
        makeVdwSpec("IntraChainVDWOverlapPotential", true, 0.225),
    };
    be2steer::hostTables(t, specs);
    const auto prm = be2steer::stepParameters(0.3, specs);
    const std::vector<double> ones = {1.0, 1.0};
    std::vector<double> gFused(c.size(), 0.0), gSingle(c.size(), 0.0);
    const auto eFused = be2steer::energies(c.data(), t, prm, specs, gFused.data(), &ones, false);
    const double eInter = singleEnergy(specs[0], 0, c.data(), t, prm, gSingle.data());
    const double eIntra = singleEnergy(specs[1], 1, c.data(), t, prm, gSingle.data());
    assert(eInter == 0.0);
    assert(eIntra == 0.0);
    assert(std::fabs(eFused[0] - eInter) < 1e-12);
    assert(std::fabs(eFused[1] - eIntra) < 1e-12);
    for (size_t i = 0; i < gSingle.size(); ++i) {
      assert(std::fabs(gFused[i] - gSingle[i]) < 1e-12);
    }
  }

  // 2. Inactive InterChainVDW (missing buffer -> NaN) with NaN on an interMask-only atom must not
  //    enter the spatial grid (avoiding float-cast-overflow UB on (int)((NaN - lo) * invCell)).
  {
    be2steer::Tables t;
    t.nPad = 3;
    t.pad = {1, 1, 1};
    t.chain = {0, 1, 1};
    t.radius = {1.7, 1.7, 1.7};
    t.interMask = {1, 1, 1};
    t.polyMask = {0, 1, 1};
    t.chainSizes = {1, 2};

    std::vector<double> c = {
        std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0,
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
    };
    const std::vector<be2steer::Spec> specs = {
        makeVdwSpec("InterChainVDWOverlapPotential", false, 0.0),
        makeVdwSpec("IntraChainVDWOverlapPotential", true, 0.225),
    };
    be2steer::hostTables(t, specs);
    const auto prm = be2steer::stepParameters(0.3, specs);
    const std::vector<double> ones = {1.0, 1.0};
    std::vector<double> gFused(c.size(), 0.0), gSingle(c.size(), 0.0);
    const auto eFused = be2steer::energies(c.data(), t, prm, specs, gFused.data(), &ones, false);
    const double eIntra = singleEnergy(specs[1], 1, c.data(), t, prm, gSingle.data());
    assert(std::fabs(eFused[1] - eIntra) < 1e-12);
  }

  // 3. evalCompiledStep Verlet displacement check: a NaN on an inactive interMask-only atom must not
  //    abort displacement checking of active polymer atoms and return a stale Verlet list.
  {
    be2steer::Tables t;
    t.nPad = 4;
    t.pad = {1, 1, 1, 1};
    t.chain = {0, 1, 1, 1};
    t.radius = {1.7, 1.7, 1.7, 1.7};
    t.interMask = {1, 1, 1, 1};
    t.polyMask = {0, 1, 1, 1};
    t.chainSizes = {1, 3};

    const std::vector<be2steer::Spec> specs = {
        makeVdwSpec("InterChainVDWOverlapPotential", true, 0.225, 5.0),
        makeVdwSpec("IntraChainVDWOverlapPotential", true, 0.225, 3.0),
    };
    be2steer::hostTables(t, specs);
    const auto prm = be2steer::stepParameters(0.3, specs);
    be2steer::detail::CompiledPlan plan;
    plan.build(t, specs, true);
    std::vector<be2steer::detail::FlatParams> fps;
    be2steer::detail::extractAllFlatParams(prm, specs.size(), fps);
    be2steer::detail::ParticleGdState st;
    st.ws.invalidateVerlet();

    // Step 0: both channels run, populating union Verlet list with polymer atoms far apart (no clash).
    std::vector<double> c = {
        50.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        20.0, 0.0, 0.0,
        40.0, 0.0, 0.0,
    };
    std::vector<double> eOut(specs.size(), 0.0), gOut(c.size(), 0.0);
    const std::vector<double> wBoth = {1.0, 1.0};
    be2steer::detail::evalCompiledStep(c.data(), t, plan, fps, specs, nullptr,
                                       true, &eOut, gOut.data(), &wBoth,
                                       true, &st, st.ws, true, 1.15);
    assert(eOut[1] == 0.0);

    // Later step: only IntraChainVDW runs; atom 0 (interMask-only) becomes NaN and polymer atom 2
    // moves by 19 A into a 1.0 A clash with atom 1!
    c[0] = std::numeric_limits<double>::quiet_NaN();
    c[6] = 1.0;
    std::fill(gOut.begin(), gOut.end(), 0.0);
    const std::vector<double> wIntraOnly = {0.0, 1.0};
    be2steer::detail::evalCompiledStep(c.data(), t, plan, fps, specs, nullptr,
                                       false, nullptr, gOut.data(), &wIntraOnly,
                                       false, &st, st.ws, true, 1.15);
    std::vector<double> gRef(c.size(), 0.0);
    const double eRef = singleEnergy(specs[1], 1, c.data(), t, prm, gRef.data());
    assert(eRef > 1.0);
    assert(std::fabs(gOut[3] - gRef[3]) < 1e-12);
    assert(std::fabs(gOut[6] - gRef[6]) < 1e-12);
  }

  std::printf("steer_vdw_mask_verlet_test: ok\n");
  return 0;
}
