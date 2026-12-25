// Standalone regression test for spatial-hash integer/float UB and 0/0 division in rfd4p/src/metrics.h::clashMetrics().
// Build and run from repository root:
//   g++ -O2 -std=c++20 -fsanitize=address,undefined,float-divide-by-zero,float-cast-overflow -D_USE_MATH_DEFINES -Irfd4p/src rfd4p/src/metrics_clash_ub_test.cpp -o metrics_clash_ub_test && ./metrics_clash_ub_test
#include "../featurise/tables.inc"
#include "../../featurise/jsnum.h"
#include <cassert>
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

static rfd4p::metrics::Array makeAtoms(const std::vector<std::array<float, 3>>& pts) {
  rfd4p::metrics::Array a;
  a.n = (int)pts.size();
  for (int i = 0; i < a.n; ++i) {
    a.coord.push_back(pts[i][0]);
    a.coord.push_back(pts[i][1]);
    a.coord.push_back(pts[i][2]);
    a.crd.push_back(0);
    a.isPolymer.push_back(1);
    a.chainIid.push_back("A_1");
    a.resId.push_back(i + 1);
    a.atomName.push_back("CA");
    a.resName.push_back("ALA");
    a.element.push_back("C");
  }
  return a;
}

int main() {
  // 1. Empty array must return NaN fractions without evaluating 0.0 / 0 (float-divide-by-zero).
  {
    rfd4p::metrics::Array empty;
    auto v = rfd4p::metrics::clashMetrics(empty);
    assert(v.size() == 6);
    assert(std::isnan(v[0].second));
  }

  // 2. Exact float32 coordinate yielding std::floor(y / 1.5) == INT64_MIN must not trigger
  //    INT64_MIN + (-1) signed-integer-overflow in HALF_SHELL neighbor offsets.
  {
    auto a = makeAtoms({{0.0f, -13835058055282163712.0f, 0.0f}});
    auto v = rfd4p::metrics::clashMetrics(a);
    assert(v[0].second == 0.0);
  }

  // 3. Very large finite coordinates (|c / threshold| > 2^63) must not trigger float-cast-overflow
  //    and must still detect genuine clashes among nearby large or normal-range atoms.
  {
    auto a = makeAtoms({
        {1e20f, 1e20f, 0.0f},
        {0.0f, 0.0f, 0.0f},
        {0.5f, 0.0f, 0.0f},
    });
    auto v = rfd4p::metrics::clashMetrics(a);
    // Atoms 1 and 2 are 0.5 A apart (< 1.5 A), so 2/3 atoms clash.
    assert(std::fabs(v[0].second - (2.0 / 3.0)) < 1e-12);
  }

  std::printf("metrics_clash_ub_test: ok\n");
  return 0;
}
