// Offline regression test: parseBond preserves exact case-sensitive atom IDs (matching
// colabfold-js entities.js parseBond and featurise/job.h bondedAtomPairs) so mixed-case
// ligand atom names like Cl1 or Br1 are not uppercased to CL1/BR1 and dropped on lookup.
//
// Build and run:
//   g++ -O2 -std=c++20 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS
//       -fsanitize=address,undefined -pthread -I featurise featurise/job_parsebond_case_test.cpp -lz -ldl
//       -o /tmp/opencode/job_parsebond_case_test && /tmp/opencode/job_parsebond_case_test

#include "featurise.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

}  // namespace

int main() {
  // 1. Direct parseBond: chain letters uppercase, atom IDs preserve exact case.
  {
    const auto b = lf::parseBond("a12:SG - b1:Cl1");
    require(b.has_value(), "parseBond a12:SG - b1:Cl1");
    require(b->first.chain == "A" && b->first.residue == 12 && b->first.hasAtom && b->first.atom == "SG",
            "first end chain uppercased, atom SG preserved");
    require(b->second.chain == "B" && b->second.residue == 1 && b->second.hasAtom && b->second.atom == "Cl1",
            "second end chain uppercased, mixed-case atom Cl1 preserved");
  }

  // 2. Prime-containing and coordination bonds preserve exact atom case.
  {
    const auto coord = lf::parseBond("A5:NE2 > B1:Fe1");
    require(coord.has_value(), "parseBond coordination Fe1");
    require(coord->first.atom == "NE2" && coord->second.atom == "Fe1", "Fe1 case preserved");

    const auto ribose = lf::parseBond("a1:O3' - b2:P");
    require(ribose.has_value(), "parseBond prime atom O3'");
    require(ribose->first.chain == "A" && ribose->first.atom == "O3'" && ribose->second.atom == "P",
            "O3' preserved");
  }

  // 3. End-to-end jobFromJson + expandEntities preserves exact mixed-case atom IDs from bondedAtomPairs.
  {
    lf::Json doc = lf::parseJobJson(
        R"({
          "name": "mixed_case_bond_atom",
          "sequences": [
            {"protein": {"id": "A", "sequence": "ACDE"}},
            {"ligand": {"id": "B", "ccdCodes": ["LIG"]}}
          ],
          "bondedAtomPairs": [[["A", 2, "sg"], ["B", 1, "Cl1"]]]
        })");
    const lf::Job job = lf::jobFromJson(doc);
    lf::Expanded exp = lf::expandEntities(job.entities);
    require(exp.bonds.size() == 1, "one expanded bond");
    require(exp.bonds[0].from.hasAtom && exp.bonds[0].from.atom == "sg", "expanded from atom sg");
    require(exp.bonds[0].to.hasAtom && exp.bonds[0].to.atom == "Cl1",
            "expanded to atom preserves mixed-case Cl1 (not CL1)");
    lf::FeaturiseOptions o;
    o.ligands.resize(1);
    o.ligands[0].atoms = {{"CL1"}, {"Cl1"}};
    lf::resolveBondAtoms(exp, 1, o, {});
    require(exp.bonds[0].from.atom == "SG", "legacy lower-case protein atom resolves");
    require(exp.bonds[0].to.atom == "Cl1", "exact ligand atom wins even with CL1 first");
  }

  // 4. A nearby part cannot supply the exact match. A modified residue may have both.
  {
    lf::Expanded exp;
    exp.coordinationBonds.push_back({{0, 2, true, "Sg"}, {1, 2, true, "Cl1"}});
    lf::FeaturiseOptions o;
    o.modifications.push_back({0, 2, {}});
    o.modifications.back().component.atoms = {{"SG"}, {"Sg"}};
    o.ligands.resize(1);
    o.ligands[0].atoms = {{"Cl1"}, {"CL1"}};
    o.ligands[0].residues = {{"A", 0, 1}, {"B", 1, 1}};
    lf::resolveBondAtoms(exp, 1, o, {});
    require(exp.coordinationBonds[0].from.atom == "Sg", "exact modified atom wins");
    require(exp.coordinationBonds[0].to.atom == "CL1", "fallback in addressed part only");
  }

  // 5. Resolve against SMILES source IDs before canonical renaming, exactly once.
  {
    lf::Expanded exp;
    exp.bonds.push_back({{0, 1, true, "Cl1"}, {0, 1, true, "cl1"}});
    lf::FeaturiseOptions o;
    o.ligands.resize(1);
    lf::resolveBondAtoms(exp, 0, o, {{0, {{"Cl1", "CL1"}, {"CL1", "CL2"}}}});
    require(exp.bonds[0].from.atom == "CL1" && exp.bonds[0].to.atom == "CL2", "SMILES source names");
  }

  std::printf("job_parsebond_case_test: ok\n");
  return 0;
}
