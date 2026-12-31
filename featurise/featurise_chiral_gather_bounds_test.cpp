#include "featurise.h"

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

void testChiralKeysOfBounds() {
  std::vector<lf::CompAtom> atoms(6);
  for (int i = 0; i < 6; ++i) {
    atoms[i].name = "C" + std::to_string(i);
    atoms[i].element = 6;
  }
  atoms[2].stereo = true;
  const std::vector<lf::CompBond> bonds = {{2, 3, 1}, {2, 4, 1}, {2, 5, 1}};

  // Bugfix: from > 0 with count == -1 previously set count = atoms.size() and read OOB!
  {
    const auto keys = lf::chiralKeysOf(atoms, bonds, 2, -1, nullptr, true);
    check(keys.size() == 1 && keys[0] == std::array<int, 4>{2, 3, 4, 5},
          "chiralKeysOf(from=2, count=-1) spans remaining atoms without OOB");
  }

  expectThrow("chiralKeysOf rejects negative from", [&] {
    (void)lf::chiralKeysOf(atoms, bonds, -1, 1);
  });
  expectThrow("chiralKeysOf rejects from > atoms.size()", [&] {
    (void)lf::chiralKeysOf(atoms, bonds, 7, 0);
  });
  expectThrow("chiralKeysOf rejects from + count > atoms.size()", [&] {
    (void)lf::chiralKeysOf(atoms, bonds, 4, 3);
  });

  const std::vector<char> shortStereo = {0, 0, 1};
  expectThrow("chiralKeysOf rejects short stereo mask", [&] {
    (void)lf::chiralKeysOf(atoms, bonds, 0, 6, &shortStereo);
  });
}

void testComponentStereoCentresBounds() {
  std::vector<lf::CompAtom> atoms(2);
  atoms[0].name = "C1";
  atoms[1].name = "C2";

  // Short graph.elements
  {
    lf::CompGraph g;
    g.names = {"C1", "C2"};
    g.elements = {"C"};
    expectThrow("componentStereoCentres rejects short elements", [&] {
      (void)lf::componentStereoCentres(g, atoms, 0, 2);
    });
  }

  // Short graph.conformer when hasConformer is true
  {
    lf::CompGraph g;
    g.names = {"C1", "C2"};
    g.elements = {"C", "C"};
    g.hasConformer = true;
    g.conformer = {{0.0, 0.0, 0.0}};
    expectThrow("componentStereoCentres rejects short conformer", [&] {
      (void)lf::componentStereoCentres(g, atoms, 0, 2);
    });
  }

  // Out-of-bounds [from, from + count]
  {
    lf::CompGraph g;
    g.names = {"C1", "C2"};
    g.elements = {"C", "C"};
    expectThrow("componentStereoCentres rejects negative from", [&] {
      (void)lf::componentStereoCentres(g, atoms, -1, 1);
    });
    expectThrow("componentStereoCentres rejects negative count", [&] {
      (void)lf::componentStereoCentres(g, atoms, 0, -1);
    });
    expectThrow("componentStereoCentres rejects from + count > atoms.size()", [&] {
      (void)lf::componentStereoCentres(g, atoms, 1, 2);
    });
    const auto out = lf::componentStereoCentres(g, atoms, 0, 2);
    check(out.size() == 2, "valid componentStereoCentres returns atom-sized vector");
  }
}

void testLeavingGroupsBounds() {
  lf::Component c;
  c.code = "TST";
  c.atoms.resize(3);
  c.atoms[0].name = "C1";
  c.atoms[1].name = "O1";
  c.atoms[1].leaving = true;
  c.atoms[2].name = "O2";
  c.atoms[2].leaving = true;
  c.bonds = {{0, 1, 1}, {1, 2, 1}};

  // Valid range
  {
    const auto got = lf::leavingGroups(c, 0, 3, "C1", 1);
    check(got == std::vector<int>({1, 2}), "valid leavingGroups finds leaving group");
  }

  // Invalid [from, from + length]
  expectThrow("leavingGroups rejects negative from", [&] {
    (void)lf::leavingGroups(c, -1, 1, "C1", 1);
  });
  expectThrow("leavingGroups rejects negative length", [&] {
    (void)lf::leavingGroups(c, 0, -1, "C1", 1);
  });
  expectThrow("leavingGroups rejects from + length > atoms.size()", [&] {
    (void)lf::leavingGroups(c, 1, 3, "C1", 1);
  });

  // OOB bond endpoints
  c.bonds.push_back({0, 5, 1});
  expectThrow("leavingGroups rejects bond endpoint >= atoms.size()", [&] {
    (void)lf::leavingGroups(c, 0, 3, "C1", 1);
  });
  c.bonds.back() = {-1, 0, 1};
  expectThrow("leavingGroups rejects negative bond endpoint", [&] {
    (void)lf::leavingGroups(c, 0, 3, "C1", 1);
  });
}

void testAtomGathersBounds() {
  // Negative tokens
  {
    lf::Batch b;
    b.tokens = -1;
    b.dense = 24;
    expectThrow("atomGathers rejects negative tokens", [&] {
      lf::atomGathers(b, {}, {}, false, false);
    });
  }
  // dense <= 0 with tokens > 0 or non-empty realAtoms
  {
    lf::Batch b;
    b.tokens = 2;
    b.dense = 0;
    expectThrow("atomGathers rejects dense==0 with tokens > 0", [&] {
      lf::atomGathers(b, {}, {0, 0}, false, false);
    });
  }
  {
    lf::Batch b;
    b.tokens = 0;
    b.dense = 0;
    expectThrow("atomGathers rejects dense==0 with non-empty realAtoms", [&] {
      lf::atomGathers(b, {0}, {}, false, false);
    });
  }
  // realAtoms out of [0, tokens * dense)
  {
    lf::Batch b;
    b.tokens = 2;
    b.dense = 4;
    expectThrow("atomGathers rejects realAtoms >= tokens*dense", [&] {
      lf::atomGathers(b, {0, 8}, {0, 0}, false, false);
    });
    expectThrow("atomGathers rejects negative realAtoms", [&] {
      lf::atomGathers(b, {-1}, {0, 0}, false, false);
    });
  }
  // Short pseudoBetaSlot
  {
    lf::Batch b;
    b.tokens = 2;
    b.dense = 4;
    expectThrow("atomGathers rejects short pseudoBetaSlot", [&] {
      lf::atomGathers(b, {0, 4}, {0}, false, false);
    });
  }
  // Positive control
  {
    lf::Batch b;
    b.tokens = 2;
    b.dense = 4;
    lf::atomGathers(b, {0, 1, 4}, {0, 0}, false, false);
    check(b.atomCount == 3 && b.queriesToTokenAtoms.indices[4] == 2 && b.tokenAtomsToPseudoBeta.indices[1] == 4,
          "valid atomGathers populates gather tables cleanly");
  }
}

}  // namespace

int main() {
  testChiralKeysOfBounds();
  testComponentStereoCentresBounds();
  testLeavingGroupsBounds();
  testAtomGathersBounds();

  if (gFails != 0) {
    std::cerr << "featurise_chiral_gather_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "featurise_chiral_gather_bounds_test PASSED\n";
  return 0;
}
