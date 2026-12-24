// c++ -std=c++17 -O2 -Wall -Wextra -I rfd4p/featurise rfd4p/featurise/atoms_concat_float_cols_test.cpp -o atoms_concat_float_cols_test
#include "atoms.h"
#include "chirality.h"
#include "conditions.h"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

int main() {
  // Valid mmCIF whose only _atom_site row is filtered out (non-letter label_alt_id='1'),
  // yielding n == 0 while still carrying a 3-wide float annotation category.
  const std::string cifEmptyWithCoord =
      "data_empty\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.id\n"
      "_atom_site.type_symbol\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "_atom_site.B_iso_or_equiv\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.pdbx_PDB_model_num\n"
      "_atom_site.mask_coordinate_1_atom\n"
      "ATOM 1 C CA 1 ALA A 1 1 0.0 0.0 0.0 1.0 0.0 1 A 1 0\n"
      "loop_\n"
      "_entity.id\n"
      "_entity.type\n"
      "1 polymer\n"
      "loop_\n"
      "_condition_coordinate_1_atom.idx0\n"
      "_condition_coordinate_1_atom.val0\n"
      "_condition_coordinate_1_atom.val1\n"
      "_condition_coordinate_1_atom.val2\n"
      "0 1.0 2.0 3.0\n";

  // Valid 2-residue L-ALA protein mmCIF with no _condition_coordinate_1_atom loop.
  const std::string cifProtein =
      "data_ala\n"
      "loop_\n"
      "_entity.id\n"
      "_entity.type\n"
      "1 polymer\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.id\n"
      "_atom_site.type_symbol\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "_atom_site.B_iso_or_equiv\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.pdbx_PDB_model_num\n"
      "ATOM 1 N N . ALA B 1 1 0.0 0.0 0.0 1.0 0.0 1 B 1\n"
      "ATOM 2 C CA . ALA B 1 1 1.458 0.0 0.0 1.0 0.0 1 B 1\n"
      "ATOM 3 C C . ALA B 1 1 2.009 1.420 0.0 1.0 0.0 1 B 1\n"
      "ATOM 4 O O . ALA B 1 1 1.251 2.390 0.0 1.0 0.0 1 B 1\n"
      "ATOM 5 C CB . ALA B 1 1 2.000 -0.770 1.200 1.0 0.0 1 B 1\n"
      "ATOM 6 N N . ALA B 1 2 3.330 1.500 0.0 1.0 0.0 2 B 1\n"
      "ATOM 7 C CA . ALA B 1 2 4.000 2.790 0.0 1.0 0.0 2 B 1\n"
      "ATOM 8 C C . ALA B 1 2 5.510 2.650 0.0 1.0 0.0 2 B 1\n"
      "ATOM 9 O O . ALA B 1 2 6.080 1.560 0.0 1.0 0.0 2 B 1\n"
      "ATOM 10 C CB . ALA B 1 2 3.550 3.600 1.210 1.0 0.0 2 B 1\n";

  const auto p1 = rfd4p::atoms::fromCif(cifEmptyWithCoord, true);
  const auto p2 = rfd4p::atoms::fromCif(cifProtein, true);
  assert(p1.n() == 0);
  assert(p1.ann.floats.count("condition_coordinate_1_atom") == 1);
  assert(p2.n() == 10);

  auto joined = rfd4p::atoms::concat({p1, p2});
  assert(joined.n() == 10);
  assert(joined.ann.floats.at("condition_coordinate_1_atom").size() == joined.n() * 3);

  // Downstream consumers that index condition_coordinate_1_atom by idx * 3 + {0,1,2}.
  {
    auto forChirality = joined;
    std::vector<uint8_t> atomize(forChirality.n(), 1);
    auto st = rfd4p::chirality::annotate(forChirality.site, forChirality.bonds, forChirality.ann, atomize);
    (void)st;
  }
  {
    auto forConditions = joined;
    rfd4p::conditions::Spec conds = {{"C_CRD", {{"true", {{"chain_id == 'B'", "", false, 1}}}}}};
    std::vector<int> origResId = forConditions.site.resId;
    rfd4p::conditions::applyConditions(forConditions, conds, origResId);
    assert(forConditions.ann.floats.at("condition_coordinate_1_atom").size() == forConditions.n() * 3);
  }

  // Same check for another 3-wide float annotation (centroid) when only the empty part declares it.
  {
    auto e = p1;
    e.ann.floats["condition_ChainCentroid_1_atom"] = {};
    auto j = rfd4p::atoms::concat({e, p2});
    assert(j.ann.floats.at("condition_ChainCentroid_1_atom").size() == j.n() * 3);
  }

  std::cout << "rfd4p atoms::concat floatCols test passed\n";
  return 0;
}
