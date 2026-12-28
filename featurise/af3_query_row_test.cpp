// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/af3_query_row_test.cpp -ldl -o /tmp/af3_query_row_test && /tmp/af3_query_row_test
// AlphaFold 3's query-only alignment (alphafold3/model/features.py:510-572): a monomer or homomer carries the query
// twice (its unpaired MSA and its query-only "paired" one, never deduplicated); a heteromer pairs and then drops the
// unpaired copy, leaving one row. The export decides that (af3_export.h duplicateQueryRow); this holds the option's
// contract and the separate public-JSON/annotated-topology polymer bond policies.
#include "featurise.h"
#include <cassert>
#include <iostream>
using namespace lf;

float edge(const Batch& b, int i, int j) { return b.bondMatrix.empty() ? 0 : b.bondMatrix[i * b.tokens + j]; }

int main() {
  FeaturiseOptions single;
  single.duplicateQueryRow = false;
  auto one = featuriseProtein("AA", single);
  assert(one.sequences == 1);
  single.duplicateQueryRow = true;
  auto two = featuriseProtein("AA", single);
  assert(two.sequences == 2 && one.profile == two.profile);
  single.msa = {{1, 2}};
  auto live = featuriseProtein("AA", single);
  single.duplicateQueryRow = false;
  auto unchanged = featuriseProtein("AA", single);
  assert(live.msa == unchanged.msa && live.msaMask == unchanged.msaMask && live.deletionMatrix == unchanged.deletionMatrix);
  for (const auto& atom : {"CA", "SG"})
    for (bool acrossChains : {false, true}) {
      FeaturiseOptions link;   // (AF3's dialect: declaredPolymerBonds null)
      link.bonds = {{{0, 1, true, atom}, {acrossChains ? 1 : 0, acrossChains ? 1 : 2, true, atom}}};
      auto af3 = featuriseProtein(acrossChains ? "C:C" : "CC", link);
      assert(edge(af3, 0, 1) == 0 && edge(af3, 1, 0) == 0);
    }
  // A standard -> modified -> modified -> standard backbone: preserve only
  // explicit topology links as directed features, never infer missing links.
  auto modified = [](const std::string& code) {
    return parseCcdComponent("data_" + code + "\n_chem_comp.id " + code +
        "\n_chem_comp.type 'L-PEPTIDE LINKING'\n#\nloop_\n_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "N N 0 0 0\nC C 1 0 0\n#\n");
  };
  FeaturiseOptions topology;
  topology.modifications = {{0, 2, modified("SEP")}, {0, 3, modified("TPO")}};
  topology.bonds = {{{0, 1, true, "C"}, {0, 2, true, "N"}},
                    {{0, 2, true, "C"}, {0, 3, true, "N"}},
                    {{0, 3, true, "C"}, {0, 4, true, "N"}}};
  topology.topologyCovalentBonds = {true, true, true};
  const auto ordinary = featuriseProtein("GSTD", topology);
  topology.annotatedPolymerBonds = true;
  const auto annotated = featuriseProtein("GSTD", topology);
  for (auto [a, b] : {std::pair{0, 1}, std::pair{2, 3}, std::pair{4, 5}}) {
    assert(edge(ordinary, a, b) == 0);
    assert(edge(annotated, a, b) == 1 && edge(annotated, b, a) == 0);
  }
  assert(ordinary.refPos == annotated.refPos && ordinary.msa == annotated.msa);
  topology.topologyCovalentBonds[1] = false;
  assert(edge(featuriseProtein("GSTD", topology), 2, 3) == 0);
  topology.bonds.erase(topology.bonds.begin() + 1);
  topology.topologyCovalentBonds.erase(topology.topologyCovalentBonds.begin() + 1);
  assert(edge(featuriseProtein("GSTD", topology), 2, 3) == 0);
  // Authored crosslinks keep their direction; canonical adjacent backbone and
  // intra-residue pairs stay implicit. Covalent typing and explicit opt-in are
  // independently required, without changing ordinary JSON's policy.
  auto crosslink = [&](const std::string& sequence, const std::vector<FeaturiseOptions::Mod>& mods,
                       const DeclaredBond& bond, int from, int to, bool retained) {
    for (bool annotated : {false, true})
      for (bool covalent : {false, true}) {
        FeaturiseOptions o;
        o.modifications = mods; o.bonds = {bond};
        o.annotatedPolymerBonds = annotated; o.topologyCovalentBonds = {covalent};
        const auto b = featuriseProtein(sequence, o);
        assert(edge(b, from, to) == (annotated && covalent && retained ? 1 : 0));
        if (from != to) assert(edge(b, to, from) == 0);
      }
  };
  crosslink("CGC", {}, {{0, 1, true, "SG"}, {0, 3, true, "SG"}}, 0, 2, true);
  crosslink("CGC", {}, {{0, 3, true, "SG"}, {0, 1, true, "SG"}}, 2, 0, true);
  crosslink("GC", {}, {{0, 1, true, "C"}, {0, 2, true, "N"}}, 0, 1, false);
  crosslink("GC", {}, {{0, 2, true, "SG"}, {0, 2, true, "CB"}}, 1, 1, false);
  crosslink("S:S", {{0, 1, modified("SEP")}, {1, 1, modified("SEP")}},
            {{0, 1, true, "N"}, {1, 1, true, "N"}}, 0, 2, true);
  crosslink("S", {{0, 1, modified("SEP")}}, {{0, 1, true, "N"}, {0, 1, true, "C"}}, 0, 1, false);
  // CJW3-3: queryOnce deduplicates a query-only MSA on boltz2/rf3 even when paired with a ligand or nucleic chain.
  const Component lig = parseCcdComponent(
      "data_LIG\n_chem_comp.id LIG\n_chem_comp.type NON-POLYMER\n#\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C 0 0 0\n#\n");
  for (bool rf3 : {false, true}) {
    FeaturiseOptions withLig;
    withLig.queryOnce = true;
    withLig.ligandMsaUnk = true;
    withLig.ligandResidueRestype = rf3;
    withLig.proteinOnlyMsa = true;
    withLig.ligands = {lig};
    withLig.msa = {{0, 0}};
    assert(featuriseProtein("AA", withLig).sequences == 1);
    withLig.msa = {{1, 2}};
    assert(featuriseProtein("AA", withLig).sequences == 2);

    FeaturiseOptions withDna;
    withDna.queryOnce = true;
    withDna.ligandMsaUnk = true;
    withDna.ligandResidueRestype = rf3;
    withDna.proteinOnlyMsa = true;
    withDna.chainKinds = {"protein", "dna"};
    withDna.msa = {{0, 0}};
    assert(featuriseProtein("AA:AC", withDna).sequences == 1);
    withDna.msa = {{1, 2}};
    assert(featuriseProtein("AA:AC", withDna).sequences == 2);
  }
  // queryOnce collapse must also clamp pairedRows <= sequences.
  {
    FeaturiseOptions pairedSelf;
    pairedSelf.queryOnce = true;
    pairedSelf.msa = {{0, 0}, {0, 0}};
    pairedSelf.hasUnpairedFrom = true;
    pairedSelf.unpairedFrom = 2;
    const auto b = featuriseProtein("AA", pairedSelf);
    assert(b.sequences == 1 && b.pairedRows == 1);
  }
  std::cout << "AF3 query-row and polymer-polymer bond controls passed\n";
}
