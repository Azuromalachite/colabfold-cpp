// Offline CPU regression for ESMFold2's protein links and nucleotide representatives.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/esmfold2_backbone_and_unk_nuc_test.cpp -ldl -o /tmp/ef2-backbone
#include "esmfold2_export.h"
#include <cstring>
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
  int failures = 0;
  auto check = [&](bool ok, const std::string& label) {
    if (!ok) { std::cerr << "FAIL " << label << '\n'; ++failures; }
  };
  using Edges = std::vector<std::pair<int, int>>;
  auto bonds = [&](const std::string& label, const Entries& entries, int n, const Edges& edges) {
    std::vector<float> expected(n * n, 0);
    for (auto [i, j] : edges) expected[i * n + j] = expected[j * n + i] = 1;
    check(values<float>(entries, "token_bonds") == expected, label + " token_bonds");
  };

  char path[] = "/tmp/esmfold2-backbone-XXXXXX";
  int fd = mkstemp(path);
  if (fd < 0) throw std::runtime_error("mkstemp failed");
  close(fd);
  // Minimal DAL heavy-atom table in CCD order. Its N and C are tokens 1 and 3 in A(DAL)G.
  const std::string dal = R"(,"modifications":[{"ptmType":"DAL","ptmPosition":2}])";
  const std::string ccd =
      R"(,"userCCD":"data_DAL\n_chem_comp.id DAL\n_chem_comp.type 'D-PEPTIDE LINKING'\n_chem_comp.mon_nstd_parent_comp_id ALA\n)"
      R"(loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n)"
      R"(_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n)"
      R"(N N -1.4 0 0\nCA C 0 0 0\nC C 0.5 1.4 0\nO O 1.6 1.6 0\nCB C 0.5 -0.7 1.2\n)"
      R"(loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n)"
      R"(N CA SING\nCA C SING\nC O DOUB\nCA CB SING\n")";
  auto job = [&](const std::string& seq, const std::string& mod, const std::string& extra = "") {
    std::ofstream(path) << R"({"name":"links","dialect":"alphafold3","version":3,"modelSeeds":[1],)"
                        << R"("sequences":[{"protein":{"id":"A","sequence":")" << seq << '"' << mod
                        << "}}]" << (mod.empty() ? "" : ccd) << extra << "}";
    return exportEsmfold2(Args({"unused-output", "--job=" + std::string(path)})).entries;
  };
  const std::string outputGap = R"(,"residueNumbering":{"A":[1,7,8]})";
  const std::string modelGap = R"(,"modelResidueNumbering":{"A":[1,7,8]})";
  const std::string declared = R"(,"bondedAtomPairs":[[["A",1,"C"],["A",2,"N"]]])";
  const Edges denseDal = {{1,2}, {2,3}, {3,4}, {2,5}, {0,1}, {3,6}};
  bonds("DAL dense", job("AAG", dal), 7, denseDal);
  bonds("DAL output gap", job("AAG", dal, outputGap), 7, denseDal);
  bonds("DAL model gap", job("AAG", dal, modelGap), 7, {{1,2}, {2,3}, {3,4}, {2,5}, {3,6}});
  bonds("DAL declared across gap", job("AAG", dal, modelGap + declared), 7, denseDal);
  bonds("DAL declared alternative", job("AAG", dal, R"(,"bondedAtomPairs":[[["A",2,"CB"],["A",1,"CB"]]])"),
        7, {{1,2}, {2,3}, {3,4}, {2,5}, {0,5}, {3,6}});

  auto sequence = [](const std::string& seq) {
    return exportEsmfold2(Args({"unused-output", "--sequence=" + seq})).entries;
  };
  bonds("AAG", sequence("AAG"), 3, {});
  bonds("AXG", sequence("AXG"), 3, {{0,1}, {1,2}});
  bonds("AXXG", sequence("AXXG"), 4, {{0,1}, {1,2}, {2,3}});
  bonds("AXG model gap", job("AXG", "", modelGap), 3, {{1,2}});
  bonds("AXG declared across gap", job("AXG", "", modelGap + declared), 3, {{0,1}, {1,2}});
  bonds("AX:GA", sequence("AX:GA"), 4, {{0,1}});
  bonds("XAG", sequence("XAG"), 3, {{0,1}});
  bonds("X(DAL)G", job("XAG", dal), 7, denseDal);
  std::remove(path);

  const auto ligand = exportEsmfold2(Args({"unused-output", "--sequence=AX", "--smiles=CC"})).entries;
  check(values<int>(ligand, "res_type") == std::vector<int>({2,22,22,22}), "X and ligand res_type");
  check(values<int>(ligand, "mol_type") == std::vector<int>({0,0,3,3}), "X and ligand mol_type");
  bonds("AX plus ligand", ligand, 4, {{0,1}, {2,3}});

  for (const std::string kind : {"rna", "dna"}) {
    const auto e = exportEsmfold2(Args({"unused-output", "--sequence=ANC", "--kinds=" + kind})).entries;
    const std::vector<int> types = kind == "rna" ? std::vector<int>{23,27,25} : std::vector<int>{28,32,30};
    check(values<int>(e, "res_type") == types, kind + " ANC res_type");
    const auto reps = values<int>(e, "distogram_atom_idx"), names = values<int>(e, "ref_atom_name_chars");
    const auto tokens = values<int>(e, "atom_to_token");
    const auto mask = values<float>(e, "atom_mask");
    const std::string targets[] = {"C4", "C1'", "C2"};
    for (int t = 0; t < 3; ++t) {
      const int a = reps.at(t);
      std::string name;
      for (int k = 0; k < 4; ++k) if (int c = names.at(4 * a + k)) name += char(c + 32);
      check(mask.at(a) && tokens.at(a) == t && name == targets[t],
            kind + " ANC token " + std::to_string(t) + " expected " + targets[t] + ", got " + name);
    }
  }
  if (failures) return 1;
  std::cout << "ESMFold2 backbone bonds and nucleotide representatives passed\n";
}
