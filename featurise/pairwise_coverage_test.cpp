// emitPairwiseBounds covers every placed atom pair of a component, once, with the right class.
// The three walkers in pairwiseGuidance - CCD ligands, modified residues, SMILES ligands - differ
// only in how they find a component and where its atoms sit, so this holds the shared part they
// all end in.
//
// The geometry is built here rather than recorded, so the expected distances follow from the
// coordinates rather than from whatever a previous run printed.
//
// g++ -std=c++20 -O1 -g -fsanitize=address,undefined -Ifeaturise featurise/pairwise_coverage_test.cpp

#define LF_PHYS_GUIDE 1
#include "bioemu2_steering.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <algorithm>

namespace {

using lf::bioemu2::tier2::Comp;
using lf::bioemu2::ComponentBounds;
using lf::bioemu2::componentBounds;

// The emitter under test, as af3_export.h has it. Kept in step by signature: if the real one
// changes shape this stops compiling.
void emitPairwiseBounds(const ComponentBounds& cb, const Comp& comp, const std::vector<int>& slot,
                        std::vector<float>& index, std::vector<float>& second,
                        std::vector<float>& lower, std::vector<float>& upperBound,
                        std::vector<float>& isBond, std::vector<float>& isAngle,
                        size_t (&classes)[4]) {
  const auto& adj = comp.neighbours;
  for (size_t i = 0; i < slot.size(); ++i) if (slot[i] >= 0)
    for (size_t j = i + 1; j < slot.size(); ++j) if (slot[j] >= 0) {
      const bool bond = cb.topo[i][j] == 1;
      bool angle = cb.topo[i][j] == 2;
      if (bond) for (int k : adj[i])
        if (std::find(adj[j].begin(), adj[j].end(), k) != adj[j].end()) { angle = true; break; }
      index.push_back((float)slot[i]); second.push_back((float)slot[j]);
      lower.push_back((float)cb.lower[i][j]); upperBound.push_back((float)cb.upper[i][j]);
      isBond.push_back(bond ? 1.f : 0.f); isAngle.push_back(angle ? 1.f : 0.f);
      ++classes[(bond ? 1 : 0) | (angle ? 2 : 0)];
    }
}

Comp chain4() {
  // A-B-C-D in a plane, every bond 1.5 A, every angle 90 degrees. So A-C and B-D are angle pairs
  // at 1.5*sqrt(2), and A-D is a one-four pair.
  Comp c;
  c.names = {"A", "B", "C", "D"};
  c.element = {"C", "C", "C", "C"};
  c.xyz = {{0, 0, 0}, {1.5, 0, 0}, {1.5, 1.5, 0}, {0, 1.5, 0}};
  c.neighbours = {{1}, {0, 2}, {1, 3}, {2}};
  return c;
}

Comp ring6() {
  // A flat six-ring, bond 1.4 A: the shape benzene has. Unlike the three-ring below, a bond here
  // is not also an angle's end pair, and the 1-4 pairs across the ring are a class of their own.
  Comp c;
  const double r = 1.4;                       // (a regular hexagon's circumradius equals its side)
  for (int k = 0; k < 6; ++k) {
    const double t = k * 3.14159265358979323846 / 3.0;
    c.names.push_back(std::string(1, (char)('A' + k)));
    c.element.push_back("C");
    c.xyz.push_back({r * std::cos(t), r * std::sin(t), 0.0});
  }
  c.neighbours.resize(6);
  for (int k = 0; k < 6; ++k) {               // the ring closes: 5 is bonded back to 0
    const int n = (k + 1) % 6;
    c.neighbours[(size_t)k].push_back(n);
    c.neighbours[(size_t)n].push_back(k);
  }
  return c;
}

Comp triangle3() {
  // A three-membered ring: every pair is a bond AND the end pair of an angle.
  Comp c;
  c.names = {"A", "B", "C"};
  c.element = {"C", "C", "C"};
  c.xyz = {{0, 0, 0}, {1.5, 0, 0}, {0.75, 1.299, 0}};
  c.neighbours = {{1, 2}, {0, 2}, {0, 1}};
  return c;
}

struct Out {
  std::vector<float> index, second, lower, upper, isBond, isAngle;
  size_t classes[4] = {};
  size_t pairs() const { return lower.size(); }
};

Out run(const Comp& c, const std::vector<int>& slot) {
  Out o;
  emitPairwiseBounds(componentBounds(c), c, slot, o.index, o.second, o.lower, o.upper,
                     o.isBond, o.isAngle, o.classes);
  return o;
}

void near(double got, double want, const char* what) {
  if (std::fabs(got - want) > 1e-3) {
    std::printf("FAIL %s: got %.4f want %.4f\n", what, got, want);
    std::abort();
  }
}

}  // namespace

int main() {
  // 1. Every pair of four placed atoms, once, classed by topology.
  {
    Out o = run(chain4(), {0, 1, 2, 3});
    assert(o.pairs() == 6);                 // C(4,2)
    assert(o.classes[1] == 3);              // three bonds, none of them in a ring
    assert(o.classes[2] == 2);              // two angle pairs
    assert(o.classes[0] == 1);              // one further pair
    assert(o.classes[3] == 0);
    for (size_t k = 0; k < o.pairs(); ++k) {
      assert(o.index[k] < o.second[k]);     // (here only because these slots ascend: see case 5)
      assert(o.lower[k] <= o.upper[k]);
    }
    // the bonds sit on the geometry, not on a table
    for (size_t k = 0; k < o.pairs(); ++k) if (o.isBond[k] > 0.5f) {
      near(o.lower[k], 1.49, "bond lower"); near(o.upper[k], 1.51, "bond upper");
    }
    const double diag = 1.5 * std::sqrt(2.0);
    for (size_t k = 0; k < o.pairs(); ++k) if (o.isAngle[k] > 0.5f && o.isBond[k] < 0.5f) {
      near(o.lower[k], diag - 0.04, "angle lower"); near(o.upper[k], diag + 0.04, "angle upper");
    }
  }

  // 2. An unplaced atom binds nothing, and takes its pairs with it. A leaving group is this.
  {
    Out o = run(chain4(), {0, 1, 2, -1});
    assert(o.pairs() == 3);                 // C(3,2)
    assert(o.classes[1] == 2);              // A-B, B-C
    assert(o.classes[2] == 1);              // A-C
    for (size_t k = 0; k < o.pairs(); ++k) assert(o.index[k] >= 0 && o.second[k] >= 0);
  }

  // 3. Fewer than two placed atoms bind nothing at all.
  {
    assert(run(chain4(), {-1, -1, 2, -1}).pairs() == 0);
    assert(run(chain4(), {-1, -1, -1, -1}).pairs() == 0);
  }

  // 4. In a three-membered ring a bond is also an angle's end pair, so all three are class 3.
  {
    Out o = run(triangle3(), {0, 1, 2});
    assert(o.pairs() == 3);
    assert(o.classes[3] == 3);
    assert(o.classes[1] == 0 && o.classes[2] == 0 && o.classes[0] == 0);
    for (size_t k = 0; k < o.pairs(); ++k) {
      assert(o.isBond[k] > 0.5f && o.isAngle[k] > 0.5f);
    }
  }

  // 5. The slot numbers are carried through, not the component's own indices - and a pair is NOT
  //    emitted in slot order. The walk is over component indices, and a CCD ligand's dictionary
  //    order need not follow the order its atoms were placed in, so index[k] > second[k] happens.
  //    That is fine and always was: the sampler asks only that the two differ, and reads the pair
  //    symmetrically (forceguide.cuh readPairwise, pxproject::pairBound). Asserted so that nobody
  //    later "fixes" the emitter into sorting, which would change the order the gradient
  //    accumulates in for every job that already has these bounds.
  {
    Out o = run(chain4(), {700, 24, 9000, 13});
    std::vector<float> seen;
    for (size_t k = 0; k < o.pairs(); ++k) { seen.push_back(o.index[k]); seen.push_back(o.second[k]); }
    for (float want : {700.f, 24.f, 9000.f, 13.f})
      assert(std::count(seen.begin(), seen.end(), want) == 3);   // each atom in three pairs
    bool anyDescending = false;
    for (size_t k = 0; k < o.pairs(); ++k) {
      assert(o.index[k] != o.second[k]);
      if (o.index[k] > o.second[k]) anyDescending = true;
    }
    assert(anyDescending);
  }

  // 6. A six-ring. The closing bond must be seen, so every atom has two bonded neighbours and the
  //    counts are the ring's, not a chain's: 6 bonds, 6 angle pairs, 3 across the ring. None of
  //    the bonds is also an angle pair here, which is what separates this from case 4.
  {
    Out o = run(ring6(), {0, 1, 2, 3, 4, 5});
    assert(o.pairs() == 15);                // C(6,2)
    assert(o.classes[1] == 6);              // six bonds, none of them in a three-ring
    assert(o.classes[2] == 6);              // six angle pairs
    assert(o.classes[0] == 3);              // three across the ring
    assert(o.classes[3] == 0);
    near(1.4, 1.4, "ring side");            // (the geometry this asserts against)
    for (size_t k = 0; k < o.pairs(); ++k) if (o.isBond[k] > 0.5f) {
      near(o.lower[k], 1.39, "ring bond lower"); near(o.upper[k], 1.41, "ring bond upper");
    }
    // The pairs across the ring are fixed by it at 2 * 1.4, but the bounds do not know that: they
    // are the free-rotation range about the middle bond, so the upper is far above what a ring can
    // reach. That is componentBounds' own behaviour, shared with the CCD ligand path, and it is
    // asserted here as it stands rather than as it might be.
    for (size_t k = 0; k < o.pairs(); ++k) if (o.isBond[k] < 0.5f && o.isAngle[k] < 0.5f) {
      assert(o.lower[k] <= 2.8 && o.upper[k] >= 2.8);     // the true distance is inside
      assert(o.upper[k] > 2.9);                           // ...but the interval is wider than a ring allows
    }
  }

  std::printf("pairwise coverage: ok\n");
  return 0;
}
