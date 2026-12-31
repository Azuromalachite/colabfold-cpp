// Standalone collecting-assertion ASan/UBSan regression test for SpatialGrid3D in rfd4p/src/metrics.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -D_USE_MATH_DEFINES -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Irfd4p/src rfd4p/src/metrics_spatial_grid_bounds_test.cpp -o /tmp/metrics_spatial_grid_bounds_test
#include "../featurise/tables.inc"
#include "../../featurise/jsnum.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace rfd4p {
using lf::jsNumber;
inline std::string inferElement(const std::string& atomName) {
  return atomName.empty() ? "C" : atomName.substr(0, 1);
}
inline bool tokenIsUnindexed(const int* condIndex, int tk) {
  if (!condIndex) return false;
  for (int s = 0; s < 37; ++s) if (condIndex[(size_t)tk * 37 + s]) return false;
  return true;
}
inline std::string unpackString(const int* w, int words) {
  std::string out;
  for (int k = 0; k < words * 4; ++k) {
    const char c = (char)(((uint32_t)w[k / 4] >> (8 * (k % 4))) & 0xffu);
    if (!c) break;
    out += c;
  }
  return out;
}
struct Insertion {
  std::vector<int> target;
  std::vector<int> source;
};
struct AtomRecord {
  bool het = false, unindexedInsertion = false;
  std::string atomName, resName, chain, insCode, element, srcComp;
  int resId = 0, entity = 0, charge = 0;
  float b = 0, occ = 1, x = 0, y = 0, z = 0;
  int token = 0, inAt = -1, condAt = -1, resTok = 0;
  bool atomized = false, crd = false, internal = false, grafted = false;
  int group = -1, crdAt = -1, intAt = -1;
  std::string ownSrc = ".";
};
}  // namespace rfd4p

#define RFD4P_GENERATE_STUB_INCLUDED
#include "metrics.h"

int main() {
  using rfd4p::metrics::SpatialGrid3D;

  int fails = 0;
  auto check = [&](bool cond, const char* msg) {
    if (!cond) {
      std::fprintf(stderr, "FAIL: %s\n", msg);
      ++fails;
    }
  };

  // 1. Default-constructed (unbuilt) SpatialGrid3D must return false, not SEGV on empty table.
  {
    SpatialGrid3D g;
    int hits = 0;
    const bool ok = g.forEachNeighbor(0.0, 0.0, 0.0, [&](uint32_t) { ++hits; return true; });
    check(!ok && hits == 0, "unbuilt SpatialGrid3D::forEachNeighbor must return false without crashing");
  }

  // 2. Normal build + query finds expected neighbor, and NaN/Inf queries return false (no float-to-int UB).
  {
    const std::vector<std::array<double, 3>> pts = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {10.0, 0.0, 0.0}};
    SpatialGrid3D g;
    const bool built = g.build(pts.size(), 2.0, [&](size_t i, double out[3]) {
      out[0] = pts[i][0]; out[1] = pts[i][1]; out[2] = pts[i][2];
    });
    check(built, "normal build must succeed");
    int hits = 0;
    check(g.forEachNeighbor(0.5, 0.0, 0.0, [&](uint32_t) { ++hits; return true; }),
          "finite in-bounds query must return true");
    check(hits == 2, "normal query must visit the 2 nearby points");

    for (double bad : {NAN, INFINITY, -INFINITY}) {
      int badHits = 0;
      check(!g.forEachNeighbor(bad, 0.0, 0.0, [&](uint32_t) { ++badHits; return true; }),
            "non-finite x query must return false");
      check(!g.forEachNeighbor(0.0, bad, 0.0, [&](uint32_t) { ++badHits; return true; }),
            "non-finite y query must return false");
      check(!g.forEachNeighbor(0.0, 0.0, bad, [&](uint32_t) { ++badHits; return true; }),
            "non-finite z query must return false");
      check(badHits == 0, "non-finite queries must not invoke callback");
    }

    // 3. Failed rebuild must clear stale table/items so subsequent forEachNeighbor returns false.
    const bool badRebuild = g.build(1, 0.0, [&](size_t, double out[3]) {
      out[0] = 0.0; out[1] = 0.0; out[2] = 0.0;
    });
    check(!badRebuild, "build with cellSize=0 must fail");
    int staleHits = 0;
    check(!g.forEachNeighbor(0.5, 0.0, 0.0, [&](uint32_t) { ++staleHits; return true; }),
          "forEachNeighbor after failed rebuild must return false");
    check(staleHits == 0, "failed rebuild must not retain stale items");
  }

  // 4. Tiny cellSize causing cell index overflow beyond int64_t must fail cleanly without UB.
  {
    SpatialGrid3D g;
    const bool ok1 = g.build(1, 1e-20, [&](size_t, double out[3]) {
      out[0] = 1.0; out[1] = 0.0; out[2] = 0.0;
    });
    check(!ok1, "build with tiny cellSize overflowing int64_t must return false");

    const bool ok2 = g.build(1, 1e-320, [&](size_t, double out[3]) {
      out[0] = 0.0; out[1] = 0.0; out[2] = 0.0;
    });
    check(!ok2, "build with subnormal cellSize (1/cellSize == inf) must return false");
  }

  // 5. Build with origin point and tiny cellSize=1e-18 succeeds at (0,0,0),
  //    then querying at x=100.0 (1e20 > INT64_MAX) must return false without float-to-int UB.
  {
    SpatialGrid3D g;
    const bool ok = g.build(1, 1e-18, [&](size_t, double out[3]) {
      out[0] = 0.0; out[1] = 0.0; out[2] = 0.0;
    });
    check(ok, "build at origin with cellSize=1e-18 should succeed");
    int hits = 0;
    check(!g.forEachNeighbor(100.0, 0.0, 0.0, [&](uint32_t) { ++hits; return true; }),
          "query overflowing int64_t cell index must return false without UB");
  }

  if (fails != 0) {
    std::fprintf(stderr, "metrics_spatial_grid_bounds_test: %d failure(s)\n", fails);
    return 1;
  }
  std::printf("metrics_spatial_grid_bounds_test: PASS\n");
  return 0;
}
