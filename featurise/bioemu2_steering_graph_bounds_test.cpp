#include "bioemu2_steering.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <map>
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

lf::bioemu2::Features makeMinimalProtein() {
  using namespace lf::bioemu2;
  Features f;
  f.names = {"N", "CA", "C"};
  f.labels = {"ALA", "ALA", "ALA"};
  f.residueIdx = {0, 0, 0};
  f.atomAsym = {0, 0, 0};
  f.molType = {PROTEIN, PROTEIN, PROTEIN};
  f.residueType = {2, 2, 2};
  f.tokenIdxAtAtom = {0, 0, 0};
  f.ints["residue_index"] = {0};
  // Intentionally leave f.element empty: Graph(f, false) must allow empty f.element.
  return f;
}

void testGraphAndBuildBondsValidation() {
  using namespace lf::bioemu2;

  // Positive control: Graph(f, false) with empty f.element succeeds
  {
    const Features f = makeMinimalProtein();
    Graph g(f, false);
    check(g.residue.size() == 3 && g.bonds.size() >= 2,
          "Graph(f, false) accepts empty f.element and builds standard bonds");
  }

  // Short labels / molType / atomAsym in bondsOnly & Graph ctor
  {
    Features f = makeMinimalProtein();
    f.labels.pop_back();
    expectThrow("bondsOnly rejects short labels", [&] { (void)Graph::bondsOnly(f); });
    expectThrow("Graph ctor rejects short labels", [&] { (void)Graph(f, false); });
  }
  {
    Features f = makeMinimalProtein();
    f.molType.pop_back();
    expectThrow("bondsOnly rejects short molType", [&] { (void)Graph::bondsOnly(f); });
    expectThrow("Graph ctor rejects short molType", [&] { (void)Graph(f, false); });
  }
  {
    Features f = makeMinimalProtein();
    f.atomAsym.pop_back();
    expectThrow("bondsOnly rejects short atomAsym", [&] { (void)Graph::bondsOnly(f); });
    expectThrow("Graph ctor rejects short atomAsym", [&] { (void)Graph(f, false); });
  }
  // Short residueType / tokenIdxAtAtom in Graph ctor
  {
    Features f = makeMinimalProtein();
    f.residueType.pop_back();
    expectThrow("Graph ctor rejects short residueType", [&] { (void)Graph(f, false); });
  }
  {
    Features f = makeMinimalProtein();
    f.tokenIdxAtAtom.pop_back();
    expectThrow("Graph ctor rejects short tokenIdxAtAtom", [&] { (void)Graph(f, false); });
  }
}

void testBondAndAngleReferenceWithPopulateFalseAndBounds() {
  using namespace lf::bioemu2;
  Stereo st;
  st.bonds["ALA"]["CA_N"] = {1.458, 0.019};
  st.angles["ALA"]["C_CA_N"] = {111.2, 2.8};

  const Features f = makeMinimalProtein();
  Graph gFull(f, true);
  Graph gLite(f, false);
  std::map<std::string, std::pair<bool, Ref3>> p1, p2;

  const Ref3 bFull = bondReference(gFull, 0, 1, st, p1);
  const Ref3 bLite = bondReference(gLite, 0, 1, st, p2);
  check(bLite == bFull && std::fabs(bLite[0] - 1.458) < 1e-12,
        "bondReference works cleanly on Graph(F, false) and matches Graph(F, true)");

  p1.clear();
  p2.clear();
  const Ref3 aFull = angleReference(gFull, 0, 1, 2, st, p1);
  const Ref3 aLite = angleReference(gLite, 0, 1, 2, st, p2);
  check(aLite == aFull && std::fabs(aLite[0] - 111.2) < 1e-12,
        "angleReference works cleanly on Graph(F, false) and matches Graph(F, true)");

  // Out-of-bounds indices must throw
  expectThrow("bondReference rejects negative index", [&] { (void)bondReference(gLite, -1, 1, st, p1); });
  expectThrow("bondReference rejects index >= n", [&] { (void)bondReference(gLite, 0, 3, st, p1); });
  expectThrow("angleReference rejects negative index", [&] { (void)angleReference(gLite, -1, 1, 2, st, p1); });
  expectThrow("angleReference rejects index >= n", [&] { (void)angleReference(gLite, 0, 1, 3, st, p1); });
}

void testLigandTablesAndComponentBounds() {
  using namespace lf::bioemu2;

  // ligandTables mismatched parallel arrays
  {
    Features f = makeMinimalProtein();
    f.molType.pop_back();
    CcdReader dummyCcd;
    expectThrow("ligandTables rejects short molType", [&] { (void)ligandTables(f, dummyCcd); });
  }
  {
    Features f = makeMinimalProtein();
    f.atomAsym.pop_back();
    CcdReader dummyCcd;
    expectThrow("ligandTables rejects short atomAsym", [&] { (void)ligandTables(f, dummyCcd); });
  }
  {
    Features f = makeMinimalProtein();
    f.residueIdx.pop_back();
    CcdReader dummyCcd;
    expectThrow("ligandTables rejects short residueIdx", [&] { (void)ligandTables(f, dummyCcd); });
  }

  // tier2::topological OOB neighbour indices
  expectThrow("topological rejects negative neighbour", [&] {
    (void)tier2::topological({{-1}, {}});
  });
  expectThrow("topological rejects neighbour >= n", [&] {
    (void)tier2::topological({{2}, {}});
  });

  // componentBounds mismatched element / xyz / neighbours
  {
    tier2::Comp c;
    c.names = {"C1", "C2"};
    c.element = {"C"};  // short
    c.xyz = {{0, 0, 0}, {1.5, 0, 0}};
    c.neighbours = {{1}, {0}};
    expectThrow("componentBounds rejects short element", [&] { (void)componentBounds(c); });
  }
  {
    tier2::Comp c;
    c.names = {"C1", "C2"};
    c.element = {"C", "C"};
    c.xyz = {{0, 0, 0}};  // short
    c.neighbours = {{1}, {0}};
    expectThrow("componentBounds rejects short xyz", [&] { (void)componentBounds(c); });
  }
  {
    tier2::Comp c;
    c.names = {"C1", "C2"};
    c.element = {"C", "C"};
    c.xyz = {{0, 0, 0}, {1.5, 0, 0}};
    c.neighbours = {{1}};  // short
    expectThrow("componentBounds rejects short neighbours", [&] { (void)componentBounds(c); });
  }
  {
    tier2::Comp c;
    c.names = {"C1", "C2"};
    c.element = {"C", "C"};
    c.xyz = {{0, 0, 0}, {1.5, 0, 0}};
    c.neighbours = {{5}, {0}};
    expectThrow("componentBounds rejects OOB neighbour", [&] { (void)componentBounds(c); });
  }

  // Positive control: valid componentBounds
  {
    tier2::Comp c;
    c.names = {"C1", "C2"};
    c.element = {"C", "C"};
    c.xyz = {{0, 0, 0}, {1.5, 0, 0}};
    c.neighbours = {{1}, {0}};
    const ComponentBounds cb = componentBounds(c);
    check(cb.lower.size() == 2 && std::fabs(cb.lower[0][1] - 1.49) < 1e-12,
          "valid componentBounds computes expected distance bounds");
  }
}

}  // namespace

int main() {
  testGraphAndBuildBondsValidation();
  testBondAndAngleReferenceWithPopulateFalseAndBounds();
  testLigandTablesAndComponentBounds();

  if (gFails != 0) {
    std::cerr << "bioemu2_steering_graph_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "bioemu2_steering_graph_bounds_test PASSED\n";
  return 0;
}
