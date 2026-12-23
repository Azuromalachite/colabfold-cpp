// Offline ESMFold2 covalent-bond regression: no CCD, weights or GPU required.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/esmfold2_declared_bonds_test.cpp -ldl -o /tmp/esmfold2_declared_bonds_test
// esm 1b5207346e24, prepare_input.py:1021-1044 projects every supplied covalent bond over valid atoms.
#include "esmfold2_export.h"
#include <cassert>
#include <iostream>
#include <unistd.h>
using namespace lf;

template<class T> std::vector<T> values(const Entries& entries, const std::string& name) {
  for (const auto& entry : entries.list) if (entry.name == name) {
    std::vector<T> out(entry.size());
    if (!out.empty()) std::memcpy(out.data(), entry.data(), out.size() * sizeof(T));
    return out;
  }
  throw std::runtime_error("missing " + name);
}

int main() {
  char path[] = "/tmp/esmfold2-bonds-XXXXXX";
  int fd = mkstemp(path); assert(fd >= 0); close(fd);
  struct Case { const char *name, *sequence, *from, *to; int a, b; };
  const std::vector<Case> cases = {
      {"disulfide", "CGC", R"(["A",1,"SG"])", R"(["A",3,"SG"])", 0, 2},
      {"head-to-tail", "AGA", R"(["A",3,"C"])", R"(["A",1,"N"])", 2, 0},
      {"adjacent sidechain", "CC", R"(["A",1,"SG"])", R"(["A",2,"SG"])", 0, 1},
      {"explicit backbone", "AG", R"(["A",1,"C"])", R"(["A",2,"N"])", 0, 1},
  };
  auto run = [&](const std::string& sequences, const std::string& bonds, const std::string& extra = "") {
    std::ofstream(path) << R"({"name":"declared-bonds","dialect":"alphafold3","version":3,"modelSeeds":[1],"sequences":[)"
                        << sequences << "],\"bondedAtomPairs\":[" << bonds << "]" << extra << "}";
    std::vector<std::string> args{"unused-output", "--job=" + std::string(path)};
    if (extra.find("_bondsAreTopology") != std::string::npos) args.push_back("--annotated-topology");
    return exportEsmfold2(Args(args)).entries;
  };
  auto protein = [](const std::string& sequence) {
    return R"({"protein":{"id":"A","sequence":")" + sequence + R"("}})";
  };
  for (const auto& c : cases) {
    const auto unlinked = values<float>(run(protein(c.sequence), ""), "token_bonds");
    for (float value : unlinked) assert(value == 0);
    std::vector<float> forward;
    for (bool reverse : {false, true}) {
      const auto out = run(protein(c.sequence), "[" + std::string(reverse ? c.to : c.from) + "," + (reverse ? c.from : c.to) + "]");
      const int n = values<int>(out, "token_index").size();
      const auto bonds = values<float>(out, "token_bonds");
      for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b)
        assert(bonds[a * n + b] == ((a == c.a && b == c.b) || (a == c.b && b == c.a) ? 1.f : 0.f));
      if (!reverse) forward = bonds;
      else assert(bonds == forward);
    }
    std::cout << c.name << " and unlinked/reverse controls passed\n";
  }
  // The job parser still refuses same-residue declarations; absent links stay
  // absent even when author residue numbers contain gaps.
  bool refused = false;
  try { run(protein("C"), R"([["A",1,"CB"],["A",1,"SG"]])"); }
  catch (const Refusal&) { refused = true; }
  assert(refused);
  auto gapped = run(protein("CGC"), "", R"(,"modelResidueNumbering":{"A":[1,5,8]})");
  assert(values<int>(gapped, "residue_index") == std::vector<int>({0,4,7}));
  for (float value : values<float>(gapped, "token_bonds")) assert(value == 0);
  for (bool reverse : {false, true}) for (const std::string order : {"sing", "doub", "?"}) {
    const std::string pair = reverse ? R"([["A",2,"N"],["A",1,"C"]])" : R"([["A",1,"C"],["A",2,"N"]])";
    auto topology = run(protein("AG"), pair,
        R"(,"_bondsAreTopology":true,"bondedAtomTypes":["covale"],"bondedAtomOrders":[")" + order +
        R"("],"residueNumbering":{"A":[10,20]})");
    const float edge = order == "sing" ? 0.f : 1.f;
    assert(values<float>(topology, "token_bonds") == std::vector<float>({0,edge,edge,0}));
  }
  for (const auto& c : cases) {
    auto topology = run(protein(c.sequence), "[" + std::string(c.from) + "," + c.to + "]",
        R"(,"_bondsAreTopology":true,"bondedAtomTypes":["covale"],"bondedAtomOrders":["sing"])");
    const auto bonds = values<float>(topology, "token_bonds");
    const int n = std::strlen(c.sequence);
    const float edge = std::string(c.name) == "explicit backbone" ? 0.f : 1.f;
    assert(bonds[c.a * n + c.b] == edge && bonds[c.b * n + c.a] == edge);
  }
  // A metalc bond is no restraint (colabfold-jax's _restraint_bond_pairs is covale-only): the job without it.
  for (const std::string flag : {"", R"(,"_bondsAreTopology":false)", R"(,"_bondsAreTopology":true)"}) {
    const auto typed = run(protein("CC"), R"([["A",1,"SG"],["A",2,"SG"]])",
                           flag + R"(,"bondedAtomTypes":["metalc"],"bondedAtomOrders":["sing"])");
    const auto plain = run(protein("CC"), "", flag);
    assert(values<float>(typed, "token_bonds") == values<float>(plain, "token_bonds"));
    for (float value : values<float>(typed, "token_bonds")) assert(value == 0);
  }
  // Existing polymer-ligand and ligand-internal edges remain symmetric.
  // Annotated RNA/DNA topology must match sequence-only features. Explicit
  // JSON bonds, uncertain bond orders and non-backbone links remain restraints.
  for (const std::string kind : {"rna", "dna"}) {
    const std::string sequence = kind == "rna" ? "ACGU" : "ACGT";
    const std::string nucleic = "{\"" + kind + "\":{\"id\":\"A\",\"sequence\":\"" + sequence + "\"}}";
    const auto implicit = values<float>(run(nucleic, ""), "token_bonds");
    assert(implicit == std::vector<float>(16, 0));
    for (int position = 1; position < 4; ++position)
      for (bool reverse : {false, true}) for (bool topology : {false, true})
        for (const std::string order : {"sing", "doub", "?"}) {
          const std::string from = "[\"A\"," + std::to_string(position) + ",\"O3'\"]";
          const std::string to = "[\"A\"," + std::to_string(position + 1) + ",\"P\"]";
          const std::string pair = "[" + (reverse ? to : from) + "," + (reverse ? from : to) + "]";
          const std::string metadata = std::string(",\"_bondsAreTopology\":") + (topology ? "true" : "false") +
              ",\"bondedAtomTypes\":[\"covale\"],\"bondedAtomOrders\":[\"" + order + "\"],\"residueNumbering\":{\"A\":[10,20,30,40]}";
          auto expected = implicit;
          if (!topology || order != "sing") expected[(position - 1) * 4 + position] = expected[position * 4 + position - 1] = 1;
          assert(values<float>(run(nucleic, pair, metadata), "token_bonds") == expected);
        }
    for (const std::string pair : {R"([["A",1,"O3'"],["A",3,"P"]])", R"([["A",1,"P"],["A",2,"O3'"]])"}) {
      const auto explicitBonds = values<float>(run(nucleic, pair), "token_bonds");
      assert(explicitBonds != implicit);
      assert(values<float>(run(nucleic, pair,
          R"(,"_bondsAreTopology":true,"bondedAtomTypes":["covale"],"bondedAtomOrders":["sing"])") , "token_bonds") == explicitBonds);
    }
    for (int position : {1, 2}) {
      const std::string modified = "{\"" + kind + "\":{\"id\":\"A\",\"sequence\":\"AG\",\"modifications\":[{\"modificationType\":\"ZMOD\",\"basePosition\":" + std::to_string(position) + "}]}}";
      const std::string ccd = R"(,"userCCD":"data_ZMOD\n_chem_comp.id ZMOD\n_chem_comp.type 'RNA LINKING'\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nP P 0 0 0\n\"O3'\" O 1.5 0 0\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\nP \"O3'\" SING\n")";
      for (bool reverse : {false, true}) {
        const std::string pair = reverse ? R"([["A",2,"P"],["A",1,"O3'"]])" : R"([["A",1,"O3'"],["A",2,"P"]])";
        const auto explicitBonds = values<float>(run(modified, pair, ccd), "token_bonds");
        assert(explicitBonds != values<float>(run(modified, "", ccd), "token_bonds"));
        assert(values<float>(run(modified, pair, ccd +
            R"(,"_bondsAreTopology":true,"bondedAtomTypes":["covale"],"bondedAtomOrders":["sing"])") , "token_bonds") == explicitBonds);
      }
    }
  }
  const auto ethane = chem::canonicallyNamed(chem::smilesComponent("CC", "LIG"));
  const auto ligand = run(protein("C") + R"(,{"ligand":{"id":"L","smiles":"CC"}})",
      R"([["A",1,"SG"],["L",1,")" + ethane.atoms.front().name + R"("]])");
  const auto ligandBonds = values<float>(ligand, "token_bonds");
  assert(ligandBonds.size() == 9);
  assert(ligandBonds[1] == 1 && ligandBonds[3] == 1);
  assert(ligandBonds[5] == 1 && ligandBonds[7] == 1);
  const std::string modified = R"({"protein":{"id":"M","sequence":"S","modifications":[{"ptmType":"ZMOD","ptmPosition":1}]}},{"protein":{"id":"A","sequence":"A"}})";
  const std::string ccd = R"(,"userCCD":"data_ZMOD\n_chem_comp.id ZMOD\n_chem_comp.type 'L-PEPTIDE LINKING'\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nN N 0 0 0\nC C 1.5 0 0\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\nN C SING\n")";
  for (bool linked : {false, true}) for (bool reverse : {false, true}) for (bool topology : {false, true}) {
    const std::string pair = !linked ? "" : reverse ? R"([["A",1,"N"],["M",1,"C"]])" : R"([["M",1,"C"],["A",1,"N"]])";
    const std::string metadata = topology ? (linked
        ? R"(,"_bondsAreTopology":true,"bondedAtomTypes":["covale"],"bondedAtomOrders":["sing"])"
        : R"(,"_bondsAreTopology":true,"bondedAtomTypes":[],"bondedAtomOrders":[])") : "";
    const auto bonds = values<float>(run(modified, pair, ccd + metadata), "token_bonds");
    assert(bonds == std::vector<float>({0,1,0, 1,0,linked ? 1.f : 0.f, 0,linked ? 1.f : 0.f,0}));
  }
  std::remove(path);
  std::cout << "ESMFold2 authored covalent, gap and ligand contracts passed\n";
}
