// Offline regression for ESMFold2 modification position validation (no float-cast-overflow UB).
// Compile & run:
//   g++ -std=c++20 -O0 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/esmfold2_mod_position_float_overflow_test.cpp -o /tmp/ef2_mod_pos_test && /tmp/ef2_mod_pos_test
#include "esmfold2_export.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

void expectThrow(const char* msg, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL (expected throw): %s\n", msg);
  ++gFails;
}

lf::Expanded makeTopologyRequest(double modPos) {
  lf::Expanded req;
  req.chains = {"AG"};
  req.chainKinds = {"protein"};
  req.bonds.push_back({{0, 1, true, "C"}, {0, 2, true, "N"}, 1});
  req.modifications.push_back({0, modPos, "SEP"});
  return req;
}

}  // namespace

int main() {
  const lf::Json topoJson = lf::parseJson(
      R"({"_bondsAreTopology":true,"bondedAtomPairs":[[["A",1,"C"],["A",2,"N"]]],"bondedAtomTypes":["covale"],"bondedAtomOrders":["sing"]})");

  // 1. Out-of-range, negative, non-integer, and non-finite modification positions must throw
  //    instead of triggering float-cast-overflow UB on (uint32_t)m.position.
  const double badPositions[] = {
      -1.0,
      0.0,
      1.5,
      3.0e9,
      5.0e9,
      1.0e20,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
  };
  for (double pos : badPositions) {
    const lf::Expanded req = makeTopologyRequest(pos);
    expectThrow("esmfold2DeclaredBonds rejects invalid modification position", [&] {
      (void)lf::esmfold2DeclaredBonds(req, topoJson);
    });
  }

  // 2. Positive controls: valid modification marks residue 1 as modified (retains C-N bond),
  //    while unmodified topology strips the implicit C-N backbone link.
  {
    const lf::Expanded modified = makeTopologyRequest(1.0);
    const auto kept = lf::esmfold2DeclaredBonds(modified, topoJson);
    check(kept.size() == 1, "modified residue retains declared C-N bond under topology");

    lf::Expanded unmodified = makeTopologyRequest(1.0);
    unmodified.modifications.clear();
    const auto stripped = lf::esmfold2DeclaredBonds(unmodified, topoJson);
    check(stripped.empty(), "unmodified adjacent C-N backbone link is stripped under topology");
  }

  // 3. Preserve existing empty JSON array and chainKinds bounds guards.
  {
    const lf::Expanded req = makeTopologyRequest(1.0);
    const lf::Json emptyArr = lf::parseJson("[]");
    expectThrow("esmfold2DeclaredBonds rejects empty JSON array", [&] {
      (void)lf::esmfold2DeclaredBonds(req, emptyArr);
    });

    lf::Expanded badKinds = makeTopologyRequest(1.0);
    badKinds.modifications.clear();
    badKinds.chainKinds.clear();
    expectThrow("esmfold2DeclaredBonds rejects short chainKinds", [&] {
      (void)lf::esmfold2DeclaredBonds(badKinds, topoJson);
    });
  }

  if (gFails != 0) return 1;
  std::printf("PASS esmfold2_mod_position_float_overflow_test\n");
  return 0;
}
