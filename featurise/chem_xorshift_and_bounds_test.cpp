// Standalone regression test for lf::chem::Xorshift non-finite seeds and bounds validation
// in smoothBounds, projectOntoBounds, boundsError, refineCoordinates, and adjacency
// in featurise/chem.h.
//
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/chem_xorshift_and_bounds_test.cpp -o /tmp/chem_xorshift_and_bounds_test && /tmp/chem_xorshift_and_bounds_test
#include "chem.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Fn>
static void expectThrowsExact(Fn&& fn, const std::string& expected, const char* label) {
  ++gChecks;
  std::string got;
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error& e) {
    threw = true;
    got = e.what();
  }
  if (!threw) {
    std::fprintf(stderr, "FAIL (%s): expected throw \"%s\", but did not throw\n", label, expected.c_str());
    std::exit(1);
  }
  if (got.empty() || got != expected) {
    std::fprintf(stderr, "FAIL (%s): expected \"%s\", got \"%s\"\n", label, expected.c_str(), got.c_str());
    std::exit(1);
  }
}

static lf::chem::Bounds makeBounds(int n, double lo = 1.0, double hi = 2.0) {
  lf::chem::Bounds B;
  B.n = n;
  B.lower.assign((size_t)n * (size_t)n, lo);
  B.upper.assign((size_t)n * (size_t)n, hi);
  for (int i = 0; i < n; ++i) {
    B.lower[(size_t)i * (size_t)n + (size_t)i] = 0.0;
    B.upper[(size_t)i * (size_t)n + (size_t)i] = 0.0;
  }
  return B;
}

}  // namespace

int main() {
  // 1. Xorshift(double): NaN / +-Infinity must map to s=0 -> state=1 (matching JS ToUint32) without UB.
  {
    lf::chem::Xorshift ref0(0.0);
    const double first0 = ref0();

    lf::chem::Xorshift rNan(std::numeric_limits<double>::quiet_NaN());
    lf::chem::Xorshift rInf(std::numeric_limits<double>::infinity());
    lf::chem::Xorshift rNInf(-std::numeric_limits<double>::infinity());
    lf::chem::Xorshift rNegZero(-0.0);
    check(rNan.state == 1u, "Xorshift(NaN) state == 1");
    check(rInf.state == 1u, "Xorshift(+Inf) state == 1");
    check(rNInf.state == 1u, "Xorshift(-Inf) state == 1");
    check(rNegZero.state == 1u, "Xorshift(-0.0) state == 1");
    check(rNan() == first0 && rInf() == first0 && rNInf() == first0 && rNegZero() == first0,
          "Xorshift non-finite seeds produce identical sequence to seed 0");

    lf::chem::Xorshift rNeg1(-1.0);
    check(rNeg1.state == 0xFFFFFFFFu, "Xorshift(-1.0) state == 0xFFFFFFFF");
    lf::chem::Xorshift rFrac(42.9);
    check(rFrac.state == 42u, "Xorshift(42.9) truncates to 42");
    lf::chem::Xorshift rWrap(4294967296.0 + 7.0);
    check(rWrap.state == 7u, "Xorshift wraps modulo 2^32");
  }

  // 2. adjacency: out-of-range bond endpoints refused cleanly.
  {
    lf::chem::Graph g;
    g.atoms.resize(2);

    g.bonds = {{-1, 1, 1.0}};
    expectThrowsExact([&]() { (void)lf::chem::adjacency(g); },
                      "adjacency: bond from index out of range", "adjacency negative from");
    g.bonds = {{2, 1, 1.0}};
    expectThrowsExact([&]() { (void)lf::chem::adjacency(g); },
                      "adjacency: bond from index out of range", "adjacency from == n");
    g.bonds = {{0, -1, 1.0}};
    expectThrowsExact([&]() { (void)lf::chem::adjacency(g); },
                      "adjacency: bond to index out of range", "adjacency negative to");
    g.bonds = {{0, 2, 1.0}};
    expectThrowsExact([&]() { (void)lf::chem::adjacency(g); },
                      "adjacency: bond to index out of range", "adjacency to == n");

    g.bonds = {{0, 1, 2.0}};
    const auto adj = lf::chem::adjacency(g);
    check(adj.size() == 2 && adj[0].size() == 1 && adj[1].size() == 1 &&
          adj[0][0].atom == 1 && adj[1][0].atom == 0 && adj[0][0].order == 2.0,
          "adjacency valid 2-atom graph");
  }

  // 3. smoothBounds: negative n, short lower/upper, and valid triangle smoothing.
  {
    {
      lf::chem::Bounds B; B.n = -1;
      expectThrowsExact([&]() { (void)lf::chem::smoothBounds(B); },
                        "smoothBounds: negative atom count", "smoothBounds negative n");
    }
    {
      lf::chem::Bounds B = makeBounds(3); B.lower.pop_back();
      expectThrowsExact([&]() { (void)lf::chem::smoothBounds(B); },
                        "smoothBounds: lower bounds shorter than n * n", "smoothBounds short lower");
    }
    {
      lf::chem::Bounds B = makeBounds(3); B.upper.pop_back();
      expectThrowsExact([&]() { (void)lf::chem::smoothBounds(B); },
                        "smoothBounds: upper bounds shorter than n * n", "smoothBounds short upper");
    }
    {
      lf::chem::Bounds B0; B0.n = 0;
      check(lf::chem::smoothBounds(B0) == 0, "smoothBounds n=0");

      lf::chem::Bounds B = makeBounds(3, 1.0, 10.0);
      B.upper[0 * 3 + 1] = B.upper[1 * 3 + 0] = 2.0;
      B.upper[1 * 3 + 2] = B.upper[2 * 3 + 1] = 2.0;
      check(lf::chem::smoothBounds(B) == 0, "smoothBounds valid triangle");
      check(std::fabs(B.upper[0 * 3 + 2] - 4.0) < 1e-12 && std::fabs(B.upper[2 * 3 + 0] - 4.0) < 1e-12,
            "smoothBounds tightens 0-2 upper bound to 4.0");
    }
  }

  // 4. projectOntoBounds: negative n, short lower/upper/coords, and valid projection.
  {
    {
      lf::chem::Bounds B; B.n = -1;
      std::vector<double> p;
      expectThrowsExact([&]() { (void)lf::chem::projectOntoBounds(p, B, 5); },
                        "projectOntoBounds: negative atom count", "projectOntoBounds negative n");
    }
    {
      lf::chem::Bounds B = makeBounds(2); B.lower.pop_back();
      std::vector<double> p(6, 0.0);
      expectThrowsExact([&]() { (void)lf::chem::projectOntoBounds(p, B, 5); },
                        "projectOntoBounds: lower bounds shorter than n * n", "projectOntoBounds short lower");
    }
    {
      lf::chem::Bounds B = makeBounds(2); B.upper.pop_back();
      std::vector<double> p(6, 0.0);
      expectThrowsExact([&]() { (void)lf::chem::projectOntoBounds(p, B, 5); },
                        "projectOntoBounds: upper bounds shorter than n * n", "projectOntoBounds short upper");
    }
    {
      lf::chem::Bounds B = makeBounds(2);
      std::vector<double> p(5, 0.0);
      expectThrowsExact([&]() { (void)lf::chem::projectOntoBounds(p, B, 5); },
                        "projectOntoBounds: coordinates shorter than n * 3", "projectOntoBounds short coords");
    }
    {
      lf::chem::Bounds B = makeBounds(2, 1.5, 1.5);
      std::vector<double> p = {0.0, 0.0, 0.0, 5.0, 0.0, 0.0};
      const double worst = lf::chem::projectOntoBounds(p, B, 50);
      const double dist = std::fabs(p[3] - p[0]);
      check(worst < 1e-6 && std::fabs(dist - 1.5) < 1e-5, "projectOntoBounds valid 2-atom projection");
    }
  }

  // 5. boundsError: negative n, short buffers, OOB planar/torsion/linear/chiral indices, and valid eval.
  {
    const lf::chem::Bounds B4 = makeBounds(4, 1.0, 3.0);
    const std::vector<double> p4 = {
        0.0, 0.0, 0.0,
        1.5, 0.0, 0.0,
        0.0, 1.5, 0.0,
        0.0, 0.0, 1.5,
    };
    const lf::chem::Restraints emptyR;

    {
      lf::chem::Bounds B; B.n = -1;
      expectThrowsExact([&]() { (void)lf::chem::boundsError({}, B, emptyR, nullptr); },
                        "boundsError: negative atom count", "boundsError negative n");
    }
    {
      auto B = B4; B.lower.pop_back();
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B, emptyR, nullptr); },
                        "boundsError: lower bounds shorter than n * n", "boundsError short lower");
    }
    {
      auto B = B4; B.upper.pop_back();
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B, emptyR, nullptr); },
                        "boundsError: upper bounds shorter than n * n", "boundsError short upper");
    }
    {
      auto pShort = p4; pShort.pop_back();
      expectThrowsExact([&]() { (void)lf::chem::boundsError(pShort, B4, emptyR, nullptr); },
                        "boundsError: coordinates shorter than n * 3", "boundsError short coords");
    }
    {
      std::vector<double> gShort(11, 0.0);
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B4, emptyR, &gShort); },
                        "boundsError: gradient shorter than n * 3", "boundsError short gradient");
    }
    {
      lf::chem::Restraints R; R.planar.push_back({0, 1, 2, 4});
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B4, R, nullptr); },
                        "boundsError: planar restraint atom index out of range", "boundsError OOB planar hi");
      R.planar[0] = {-1, 1, 2, 3};
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B4, R, nullptr); },
                        "boundsError: planar restraint atom index out of range", "boundsError OOB planar neg");
    }
    {
      auto B = B4; B.torsions.push_back({0, 1, 2, 4, 1});
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B, emptyR, nullptr); },
                        "boundsError: torsion atom index out of range", "boundsError OOB torsion hi");
      B.torsions[0] = {0, -1, 2, 3, 1};
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B, emptyR, nullptr); },
                        "boundsError: torsion atom index out of range", "boundsError OOB torsion neg");
    }
    {
      lf::chem::Restraints R; R.linear.push_back({0, 1, 4});
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B4, R, nullptr); },
                        "boundsError: linear restraint atom index out of range", "boundsError OOB linear hi");
      R.linear[0] = {0, -1, 2};
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B4, R, nullptr); },
                        "boundsError: linear restraint atom index out of range", "boundsError OOB linear neg");
    }
    {
      lf::chem::Restraints R; R.chiral.push_back({0, {0, 1, 2, 4}, 1});
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B4, R, nullptr); },
                        "boundsError: chiral restraint atom index out of range", "boundsError OOB chiral hi");
      R.chiral[0] = {0, {-1, 1, 2, 3}, 1};
      expectThrowsExact([&]() { (void)lf::chem::boundsError(p4, B4, R, nullptr); },
                        "boundsError: chiral restraint atom index out of range", "boundsError OOB chiral neg");
    }
    {
      std::vector<double> grad(12, 0.0);
      const double e0 = lf::chem::boundsError(p4, B4, emptyR, nullptr);
      const double e1 = lf::chem::boundsError(p4, B4, emptyR, &grad);
      check(std::isfinite(e0) && e0 == e1, "boundsError valid grad/nograd parity");
    }
  }

  // 6. refineCoordinates: negative n, short buffers, OOB restraint/torsion indices, and valid refinement.
  {
    const lf::chem::Bounds B4 = makeBounds(4, 1.0, 3.0);
    const std::vector<double> p4 = {
        0.0, 0.0, 0.0,
        1.5, 0.0, 0.0,
        0.0, 1.5, 0.0,
        0.0, 0.0, 1.5,
    };
    const lf::chem::Restraints emptyR;

    {
      lf::chem::Bounds B; B.n = -1;
      expectThrowsExact([&]() { (void)lf::chem::refineCoordinates({}, B, emptyR); },
                        "refineCoordinates: negative atom count", "refineCoordinates negative n");
    }
    {
      auto B = B4; B.lower.pop_back();
      expectThrowsExact([&]() { (void)lf::chem::refineCoordinates(p4, B, emptyR); },
                        "refineCoordinates: lower bounds shorter than n * n", "refineCoordinates short lower");
    }
    {
      auto B = B4; B.upper.pop_back();
      expectThrowsExact([&]() { (void)lf::chem::refineCoordinates(p4, B, emptyR); },
                        "refineCoordinates: upper bounds shorter than n * n", "refineCoordinates short upper");
    }
    {
      auto pShort = p4; pShort.pop_back();
      expectThrowsExact([&]() { (void)lf::chem::refineCoordinates(pShort, B4, emptyR); },
                        "refineCoordinates: coordinates shorter than n * 3", "refineCoordinates short coords");
    }
    {
      lf::chem::Restraints R; R.planar.push_back({0, 1, 2, 4});
      expectThrowsExact([&]() { (void)lf::chem::refineCoordinates(p4, B4, R); },
                        "refineCoordinates: planar restraint atom index out of range", "refineCoordinates OOB planar");
    }
    {
      auto B = B4; B.torsions.push_back({0, 1, 2, 4, 1});
      expectThrowsExact([&]() { (void)lf::chem::refineCoordinates(p4, B, emptyR); },
                        "refineCoordinates: torsion atom index out of range", "refineCoordinates OOB torsion");
    }
    {
      lf::chem::Restraints R; R.linear.push_back({0, 1, 4});
      expectThrowsExact([&]() { (void)lf::chem::refineCoordinates(p4, B4, R); },
                        "refineCoordinates: linear restraint atom index out of range", "refineCoordinates OOB linear");
    }
    {
      lf::chem::Restraints R; R.chiral.push_back({0, {0, 1, 2, 4}, 1});
      expectThrowsExact([&]() { (void)lf::chem::refineCoordinates(p4, B4, R); },
                        "refineCoordinates: chiral restraint atom index out of range", "refineCoordinates OOB chiral");
    }
    {
      const lf::chem::Bounds B2 = makeBounds(2, 1.5, 1.5);
      const std::vector<double> p2 = {0.0, 0.0, 0.0, 2.5, 0.0, 0.0};
      const auto refined = lf::chem::refineCoordinates(p2, B2, emptyR);
      check(refined.coordinates.size() == 6 && std::isfinite(refined.error) && refined.error < 1e-6,
            "refineCoordinates valid 2-atom refinement");
    }
  }

  std::printf("chem_xorshift_and_bounds_test: ok (%d checks)\n", gChecks);
  return 0;
}
