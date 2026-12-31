#include "relax.h"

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

omm_relax::System makeValidTwoAtom() {
  omm_relax::System s;
  s.n = 2;
  s.x = {0.0, 0.0, 0.0, 0.2, 0.0, 0.0};
  s.q = {0.1, -0.1};
  s.sig = {0.3, 0.3};
  s.eps = {0.1, 0.1};
  return s;
}

void testEnergyHostBounds() {
  using namespace omm_relax;
  double f[12] = {};

  // Negative S.n
  {
    System s;
    s.n = -1;
    expectThrow("energyHost rejects negative S.n", [&] {
      (void)energyHost(s, nullptr, f, {}, {}, 0.0);
    });
  }

  // OOB bond / angle / torsion / exception endpoints
  {
    System s = makeValidTwoAtom();
    s.bonds = {{0, 2, 0.15, 1000.0}};
    expectThrow("energyHost rejects bond endpoint >= n", [&] {
      (void)energyHost(s, s.x.data(), f, {0, 0}, s.x, 0.0);
    });
    s.bonds = {{-1, 1, 0.15, 1000.0}};
    expectThrow("energyHost rejects negative bond endpoint", [&] {
      (void)energyHost(s, s.x.data(), f, {0, 0}, s.x, 0.0);
    });
  }

  {
    System s = makeValidTwoAtom();
    s.angles = {{0, 1, 2, 1.5, 100.0}};
    expectThrow("energyHost rejects angle endpoint >= n", [&] {
      (void)energyHost(s, s.x.data(), f, {0, 0}, s.x, 0.0);
    });
  }

  {
    System s = makeValidTwoAtom();
    s.torsions = {{0, 1, 0, -1, 2, 0.0, 5.0}};
    expectThrow("energyHost rejects negative torsion endpoint", [&] {
      (void)energyHost(s, s.x.data(), f, {0, 0}, s.x, 0.0);
    });
  }

  {
    System s = makeValidTwoAtom();
    s.exceptions = {{0, 5, 0.0, 1.0, 0.0}};
    expectThrow("energyHost rejects exception endpoint >= n", [&] {
      (void)energyHost(s, s.x.data(), f, {0, 0}, s.x, 0.0);
    });
  }

  // Short q / sig / eps when n > 1
  {
    System s = makeValidTwoAtom();
    s.q.pop_back();
    expectThrow("energyHost rejects short q when n > 1", [&] {
      (void)energyHost(s, s.x.data(), f, {0, 0}, s.x, 0.0);
    });
  }
  {
    System s = makeValidTwoAtom();
    s.sig.pop_back();
    expectThrow("energyHost rejects short sig when n > 1", [&] {
      (void)energyHost(s, s.x.data(), f, {0, 0}, s.x, 0.0);
    });
  }
  {
    System s = makeValidTwoAtom();
    s.eps.pop_back();
    expectThrow("energyHost rejects short eps when n > 1", [&] {
      (void)energyHost(s, s.x.data(), f, {0, 0}, s.x, 0.0);
    });
  }

  // Short restrain or short x0 when restrained
  {
    System s = makeValidTwoAtom();
    expectThrow("energyHost rejects short restrain", [&] {
      (void)energyHost(s, s.x.data(), f, {0}, s.x, 10.0);
    });
    expectThrow("energyHost rejects short x0 when restrained", [&] {
      (void)energyHost(s, s.x.data(), f, {0, 1}, {0.0, 0.0, 0.0}, 10.0);
    });
    // Unrestrained with empty x0 remains valid
    const Energies e = energyHost(s, s.x.data(), f, {0, 0}, {}, 10.0);
    check(std::isfinite(e.total()) && e.restraint == 0.0,
          "energyHost allows empty x0 when no atom is restrained");
  }

  // Critical positive control: n == 1 with empty q/sig/eps MUST remain valid
  {
    System s1;
    s1.n = 1;
    s1.x = {1.0, 2.0, 3.0};
    const double x1[3] = {1.5, 2.0, 3.0};
    double f1[3] = {};
    const Energies e = energyHost(s1, x1, f1, {1}, s1.x, 4.0);
    check(e.nonbonded == 0.0 && std::fabs(e.restraint - 0.5) < 1e-12 && std::fabs(f1[0] + 2.0) < 1e-12,
          "energyHost preserves n==1 with empty q/sig/eps");
  }

  // n == 0 positive control
  {
    System s0;
    s0.n = 0;
    const Energies e = energyHost(s0, nullptr, nullptr, {}, {}, 0.0);
    check(e.total() == 0.0, "energyHost allows n==0 cleanly");
  }
}

void testKeepOneAltLocBounds() {
  using namespace omm_relax;
  Structure s;
  Residue r;
  r.name = "ALA";
  r.chain = "A";
  r.id = "   1 ";
  r.atoms = {
      {"CA", "C", {0.0, 0.0, 0.0}, 0.0},
      {"CA", "C", {0.1, 0.0, 0.0}, 0.0},
  };
  s.chains.push_back({r});

  // Fewer tags than total atoms must throw before mutating structure
  expectThrow("keepOneAltLoc rejects tags shorter than totalAtoms", [&] {
    keepOneAltLoc(s, {{"A", "ALA", 0.6}});
  });
  check(s.chains[0][0].atoms.size() == 2, "keepOneAltLoc leaves structure intact on error");

  // Valid tags select higher occupancy conformer
  keepOneAltLoc(s, {{"A", "ALA", 0.3}, {"B", "VAL", 0.7}});
  check(s.chains[0][0].atoms.size() == 1 && s.chains[0][0].name == "VAL",
        "keepOneAltLoc keeps highest-occupancy altloc cleanly");
}

}  // namespace

int main() {
  testEnergyHostBounds();
  testKeepOneAltLocBounds();

  if (gFails != 0) {
    std::cerr << "relax_energyhost_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "relax_energyhost_bounds_test PASSED\n";
  return 0;
}
