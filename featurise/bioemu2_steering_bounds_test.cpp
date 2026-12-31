// Standalone regression test for remaining NaN/overflow and bounds guards in
// featurise/bioemu2_steering.h:
//   1. tier2::dihedral(): zero-length central bond returns 0.0 instead of 0/0 = NaN.
//   2. componentBounds() angleAt(): overflow/underflow-scale coordinates compute accurate
//      1-4 bounds instead of collapsing via dot(u,u)*dot(v,v) overflow or underflow, while
//      preserving 0.0 degrees for coincident atoms.
//   3. Graph::bondsOnly(): truncated tokenIdxAtAtom throws std::runtime_error consistently.
#include "bioemu2_steering.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace lf::bioemu2;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Fn>
void expectThrows(Fn&& fn, const char* needle, const char* msg) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return;
    std::cerr << "FAIL: " << msg << " (unexpected message: " << e.what() << ")\n";
    std::exit(1);
  }
  require(false, msg);
}

tier2::Comp makeCollinearChain4(double scale) {
  // Straight chain along +x: angles at C2 and C3 are pi radians (180 degrees), so cis == trans == 3*scale.
  // With unpatched angleAt at scale=1e100, dot(u,u)*dot(v,v) overflows to +inf so dot(u,v)/sqrt(inf)=0,
  // giving acos(0) = pi/2 instead of pi and producing wrong 1-4 bounds (lower != 3*scale).
  // At scale=1e-100, dot(u,u)*dot(v,v) underflows to 0.0 so 0/0 collapses to 0 radians instead of pi,
  // giving cis=trans=1*scale instead of 3*scale.
  tier2::Comp c;
  c.names = {"C1", "C2", "C3", "C4"};
  c.element = {"C", "C", "C", "C"};
  c.xyz = {
      {0.0, 0.0, 0.0},
      {scale, 0.0, 0.0},
      {2.0 * scale, 0.0, 0.0},
      {3.0 * scale, 0.0, 0.0},
  };
  c.neighbours = {{1}, {0, 2}, {1, 3}, {2}};
  return c;
}

}  // namespace

int main() {
  // 1. tier2::dihedral: zero-length central bond returns 0.0 instead of NaN.
  {
    const double phi = tier2::dihedral({1.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                       {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0});
    require(std::isfinite(phi) && phi == 0.0, "tier2::dihedral with p1==p2 must return 0.0");

    const double phi90 = tier2::dihedral({1.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                         {0.0, 0.0, 1.0}, {0.0, 1.0, 1.0});
    require(std::isfinite(phi90) && std::fabs(std::fabs(phi90) - M_PI / 2.0) < 1e-12,
            "tier2::dihedral preserves non-degenerate 90-degree torsion");
  }

  // 2. componentBounds() angleAt: overflow-scale and underflow-scale accuracy + coincident finiteness.
  {
    // Underflow scale (1e-100): true collinear 1-4 distance is 3e-100 (cis == trans == 3e-100).
    // Unpatched underflows dot(u,u)*dot(v,v) -> 0 -> 0/0 -> angle=0 -> cis=trans=1e-100.
    // Note: triangle smoothing uses L[0][1]=1e-100-0.01 < 0 and U[0][1]=1e-100+0.01, so check
    // exact 1-4 lower bound which stays at 3e-100 (vs 1e-100 unpatched).
    const double sTiny = 1e-100;
    const auto bTiny = componentBounds(makeCollinearChain4(sTiny));
    require(std::isfinite(bTiny.lower[0][3]) && std::isfinite(bTiny.upper[0][3]),
            "componentBounds at 1e-100 scale stays finite");
    require(std::fabs(bTiny.lower[0][3] - 3.0 * sTiny) < 1e-110,
            "componentBounds at 1e-100 scale preserves collinear 3*s lower bound (no underflow angle collapse)");

    // Overflow scale (1e100): true collinear 1-4 distance is 3e100.
    // Unpatched overflows dot(u,u)*dot(v,v) -> inf -> dot/inf=0 -> angle=pi/2 -> cis=1e100, trans=sqrt(5)*1e100.
    const double sHuge = 1e100;
    const auto bHuge = componentBounds(makeCollinearChain4(sHuge));
    require(std::isfinite(bHuge.lower[0][3]) && std::isfinite(bHuge.upper[0][3]),
            "componentBounds at 1e100 scale stays finite");
    require(bHuge.lower[0][3] > 2.9 * sHuge,
            "componentBounds at 1e100 scale preserves collinear 3*s lower bound (no overflow angle collapse)");

    // Coincident atoms still keep finite bounds (0 degrees).
    tier2::Comp cCoinc = makeCollinearChain4(1.5);
    cCoinc.xyz[1] = cCoinc.xyz[0];
    const auto bCoinc = componentBounds(cCoinc);
    require(std::isfinite(bCoinc.lower[0][3]) && std::isfinite(bCoinc.upper[0][3]),
            "componentBounds with coincident atoms keeps finite 1-4 bounds");
  }

  // 3. Graph::bondsOnly(): truncated tokenIdxAtAtom throws std::runtime_error consistently.
  {
    const auto job = jobFromAf3Json(lf::parseJson(
        R"({"name":"prot","dialect":"alphafold3","version":4,"modelSeeds":[1],)"
        R"("sequences":[{"protein":{"id":"A","sequence":"AA"}}]})"));
    CcdReader emptyCcd;
    const Features baseF = featurise(job, emptyCcd, "structure", nullptr, {});
    const auto validBonds = Graph::bondsOnly(baseF);
    require(!validBonds.empty(), "Graph::bondsOnly valid baseline");

    Features bad = baseF;
    bad.tokenIdxAtAtom.pop_back();
    expectThrows([&] { (void)Graph::bondsOnly(bad); }, "do not match names size",
                 "Graph::bondsOnly must throw std::runtime_error on truncated tokenIdxAtAtom");
  }

  std::puts("bioemu2_steering_bounds_test: PASS");
  return 0;
}
