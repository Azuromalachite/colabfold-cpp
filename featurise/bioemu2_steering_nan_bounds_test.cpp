// Standalone ASan/UBSan regression test for featurise/bioemu2_steering.h:
//   1. componentBounds(..., planarRings=true): flatInRing must return false when a ring atom has
//      NaN/Inf coordinates instead of letting std::fabs(NaN) > PLANAR_RING_FLAT evaluate false
//      and silently tightening 1-4 bounds as planar.
//   2. componentBounds(...): angleAt must return NaN when bonded atoms are coincident (denom == 0)
//      or non-finite, instead of collapsing std::min(1.0, NaN) == 1.0 -> acos(1.0) == 0.0.
//   3. Positive controls: finite planar benzene tightens para 1-4 bounds under planarRings=true,
//      and a valid finite 4-atom chain computes tight finite cis/trans 1-4 bounds.
#include "bioemu2_steering.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

lf::bioemu2::tier2::Comp makeHexagon(bool nanFifthAtom) {
  using namespace lf::bioemu2::tier2;
  Comp c;
  const double R = 1.40;
  for (int i = 0; i < 6; ++i) {
    c.names.push_back("C" + std::to_string(i + 1));
    c.element.push_back("C");
    const double th = (2.0 * M_PI * i) / 6.0;
    c.xyz.push_back({R * std::cos(th), R * std::sin(th), 0.0});
    c.neighbours.push_back({(i + 1) % 6, (i + 5) % 6});
  }
  if (nanFifthAtom) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    c.xyz[5] = {qnan, qnan, qnan};
  }
  return c;
}

lf::bioemu2::tier2::Comp makeChain4(bool coincident01) {
  using namespace lf::bioemu2::tier2;
  Comp c;
  c.names = {"C0", "C1", "C2", "C3"};
  c.element = {"C", "C", "C", "C"};
  c.neighbours = {{1}, {0, 2}, {1, 3}, {2}};
  if (coincident01) {
    c.xyz = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {1.5, 0.0, 0.0}, {2.25, 1.3, 0.0}};
  } else {
    c.xyz = {{-0.75, 1.3, 0.0}, {0.0, 0.0, 0.0}, {1.5, 0.0, 0.0}, {2.25, 1.3, 0.0}};
  }
  return c;
}

}  // namespace

int main() {
  using namespace lf::bioemu2;

  // 1. 6-membered ring with NaN on atom 5: flatInRing(0,1,2,3) must NOT classify ring as planar.
  {
    const tier2::Comp cNan = makeHexagon(/*nanFifthAtom=*/true);
    const ComponentBounds cbPlanar = componentBounds(cNan, /*planarRings=*/true);
    const ComponentBounds cbNoPlanar = componentBounds(cNan, /*planarRings=*/false);
    // Para pair (0, 3) has finite coordinates (d = 2.80 A). If flatInRing wrongly returned true,
    // upper[0][3] - lower[0][3] would be ~0.20 A (d +/- 0.10). Without planar tightening, the
    // cis-to-trans span is much wider (> 0.5 A) and matches planarRings=false.
    const double spanPlanar = cbPlanar.upper[0][3] - cbPlanar.lower[0][3];
    const double spanNoPlanar = cbNoPlanar.upper[0][3] - cbNoPlanar.lower[0][3];
    require(std::isfinite(spanPlanar) && spanPlanar > 0.5,
            "NaN ring atom must prevent planar-ring 1-4 tightening");
    require(std::fabs(spanPlanar - spanNoPlanar) < 1e-12,
            "NaN ring 1-4 span must match non-planar cis/trans fallback");
  }

  // 2. Coincident atoms 0 and 1 in 0-1-2-3 chain: angleAt(0,1,2) must return NaN, not acos(1.0)=0.
  {
    const tier2::Comp cCoinc = makeChain4(/*coincident01=*/true);
    const ComponentBounds cb = componentBounds(cCoinc, /*planarRings=*/false);
    require(std::isnan(cb.lower[0][3]) && std::isnan(cb.upper[0][3]),
            "coincident atoms must propagate NaN 1-4 bounds instead of collapsing angleAt to 0");
  }

  // 3. 4-membered ring with NaN atom also must not pass flatInRing.
  {
    tier2::Comp sq;
    sq.names = {"C0", "C1", "C2", "C3"};
    sq.element = {"C", "C", "C", "C"};
    sq.neighbours = {{1, 3}, {0, 2}, {1, 3}, {2, 0}};
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    sq.xyz = {{0.0, 0.0, 0.0}, {1.5, 0.0, 0.0}, {1.5, 1.5, 0.0}, {qnan, 1.5, 0.0}};
    const ComponentBounds cb = componentBounds(sq, /*planarRings=*/true);
    require(std::isnan(cb.lower[0][3]) && std::isnan(cb.upper[0][3]),
            "4-ring with NaN atom preserves NaN bounds");
  }

  // 4. Positive controls: finite planar hexagon tightens para 1-4 to +/- 0.10; valid chain is finite.
  {
    const tier2::Comp cFlat = makeHexagon(/*nanFifthAtom=*/false);
    const ComponentBounds cbPlanar = componentBounds(cFlat, /*planarRings=*/true);
    const ComponentBounds cbFree = componentBounds(cFlat, /*planarRings=*/false);
    const double spanPlanar = cbPlanar.upper[0][3] - cbPlanar.lower[0][3];
    const double spanFree = cbFree.upper[0][3] - cbFree.lower[0][3];
    require(std::fabs(spanPlanar - 0.20) < 1e-9,
            "finite planar benzene tightens para 1-4 span to 0.20 A");
    require(spanFree > 0.5, "non-planar flag keeps full cis/trans span on benzene");

    const tier2::Comp cOk = makeChain4(/*coincident01=*/false);
    const ComponentBounds cbOk = componentBounds(cOk, /*planarRings=*/false);
    require(std::isfinite(cbOk.lower[0][3]) && std::isfinite(cbOk.upper[0][3]) &&
            cbOk.lower[0][3] > 0.0 && cbOk.upper[0][3] > cbOk.lower[0][3],
            "valid finite 4-atom chain has finite ordered 1-4 bounds");
  }

  std::printf("PASS bioemu2_steering_nan_bounds_test\n");
  return 0;
}
