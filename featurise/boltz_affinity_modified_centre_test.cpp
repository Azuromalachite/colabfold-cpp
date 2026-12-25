// Regression test for modified-residue centre atoms in boltz_affinity.h:
// single-token modifications (Boltz-2 modifiedAsOneToken) use their first retained atom (atom_center = 0),
// matching featurise.h rather than looking up CA/C1'.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread -Ifeaturise featurise/boltz_affinity_modified_centre_test.cpp -o /tmp/boltz_affinity_modified_centre_test
#include "boltz_affinity.h"
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lf;

namespace {

FeaturiseOptions withBinder() {
  FeaturiseOptions o;
  o.modifiedAsOneToken = true;
  o.terminalAtoms = 1;
  Component ligand;
  ligand.code = "LIG";
  ligand.atoms = {{"C1", 6}, {"C2", 6}};
  ligand.bonds = {{0, 1, 1}};
  o.ligands.push_back(ligand);
  return o;
}

void testTerminalCap() {
  auto o = withBinder();
  Component ace;
  ace.code = "ACE";
  ace.atoms = {{"C", 6}, {"O", 8}, {"CH3", 6}};
  ace.bonds = {{0, 1, 2}, {0, 2, 1}};
  o.modifications.push_back({0, 1, ace});
  const Batch b = featuriseProtein("XAG", o);
  if (boltzAffinityCrop(b, b.refPos, 2) != std::vector<int>{0, 1, 2, 3, 4})
    throw std::runtime_error("ACE cap should fit without a CA atom");
}

void testCropCentre(bool modified) {
  auto o = withBinder();
  if (modified) {
    Component sep;
    sep.code = "SEP";
    sep.atoms = {{"N", 7}, {"CA", 6}, {"C", 6}, {"O", 8}, {"CB", 6}, {"OG", 8},
                 {"P", 15}, {"O1P", 8}, {"O2P", 8}, {"O3P", 8}};
    o.modifications.push_back({1, 5, sep});
  }
  // Only one of the two 10-residue chains fits after the nearest 190 tokens.
  // Chain 2 wins only if its modified residue uses N (first atom); with ordinary SER, chain 3 wins on CA.
  const Batch b = featuriseProtein(std::string(190, 'G') + ":AAAASAAAAA:AAAASAAAAA", o);
  std::vector<float> xyz(b.refPos.size(), 0);
  for (int t = 0; t < b.tokens; ++t) {
    for (int a = 0; a < b.dense; ++a) {
      const size_t flat = (size_t)t * b.dense + a;
      const auto name = atomNameAt(b, flat);
      float x = b.isLigand[t] ? 0.f : t < 190 ? 4.f + 0.1f * t : 30.f;
      if (t == 194) x = name == "N" ? 24.25f : 25.7f;
      if (t == 204) x = name == "N" ? 25.5f : 25.f;
      xyz[flat * 3] = x;
    }
  }
  const auto kept = boltzAffinityCrop(b, xyz, 4);
  std::vector<int> expected;
  for (int t = 0; t < b.tokens; ++t)
    if (b.asymId[t] != (modified ? 3 : 2)) expected.push_back(t);
  if (kept != expected) throw std::runtime_error("wrong 10-residue chain retained at 200-token limit");
}

}  // namespace

int main() {
  int failures = 0;
  auto run = [&](const char* name, auto fn) {
    try { fn(); }
    catch (const std::exception& e) {
      std::cerr << name << ": " << e.what() << '\n';
      ++failures;
    }
  };
  run("ACE cap", testTerminalCap);
  run("SEP modified centre", [] { testCropCentre(true); });
  run("SER standard control", [] { testCropCentre(false); });
  if (failures) return 1;
  std::cout << "boltz_affinity_modified_centre_test: ok (3 checks)\n";
  return 0;
}
