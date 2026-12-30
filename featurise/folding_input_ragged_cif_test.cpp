// Offline ASan/UBSan regression for coordinate-conditioned annotated CIFs omitting occupancy / B_iso_or_equiv.
// c++ -std=c++17 -O1 -g -fsanitize=address,undefined -pthread featurise/folding_input_ragged_cif_test.cpp -ldl -o /tmp/folding_input_ragged_cif_test && /tmp/folding_input_ragged_cif_test
#include "folding_input.h"
#include <cassert>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>

using namespace lf;

int main() {
  char path[] = "/tmp/annotated-no-bfac-XXXXXX.cif";
  int fd = mkstemps(path, 4); assert(fd >= 0); close(fd);
  std::ofstream(path)
      << "data_minimal_cond\n"
      << "loop_\n_entity_poly.entity_id\n_entity_poly.type\n1 polypeptide(L)\n"
      << "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\n"
      << "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      << "1 1 ALA\n1 2 GLY\n"
      << "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      << "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
      << "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
      << "_atom_site.Cartn_z\n_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n"
      << "_atom_site.pdbx_PDB_model_num\n_atom_site.mask_coordinate_1_atom\n"
      << "ATOM 1 N N . ALA A 1 1 0.0 0.0 0.0 1 A 1 1\n"
      << "ATOM 2 C CA . ALA A 1 1 1.4 0.0 0.0 1 A 1 1\n"
      << "ATOM 3 C C . ALA A 1 1 2.4 1.0 0.0 1 A 1 1\n"
      << "ATOM 4 N N . GLY A 1 2 3.8 1.0 0.0 2 A 1 1\n"
      << "ATOM 5 C CA . GLY A 1 2 5.2 1.0 0.0 2 A 1 1\n"
      << "ATOM 6 C C . GLY A 1 2 6.2 2.0 0.0 2 A 1 1\n";

  auto prepared = lf::input::prepare(path, Args({"unused", "--model=af2_ptm"}));
  const Json* seqs = prepared.job.get("sequences");
  assert(seqs && seqs->isArray() && seqs->a.size() == 1);
  const Json* prot = seqs->a[0].get("protein");
  assert(prot);
  const Json* tpls = prot->get("templates");
  assert(tpls && tpls->isArray() && tpls->a.size() == 1);
  const Json* mmcif = tpls->a[0].get("mmcif");
  assert(mmcif && mmcif->isString() && mmcif->s.find("_atom_site.B_iso_or_equiv") != std::string::npos);

  std::remove(path);

  // 2. Strict CIF mixing a single-valued _chem_comp_atom item with a multi-row loop must throw cleanly instead of OOB.
  {
    char p2[] = "/tmp/mixed-chem-comp-XXXXXX.cif";
    int fd2 = mkstemps(p2, 4); assert(fd2 >= 0); close(fd2);
    std::ofstream(p2)
        << "data_mixed_cc\n"
        << "_chem_comp_atom.extra_tag single_val\n"
        << "loop_\n_chem_comp.id\n_chem_comp.type\nLIG non-polymer\n"
        << "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
        << "LIG C1 C\nLIG C2 C\n"
        << "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
        << "LIG C1 C2 SING\n"
        << "loop_\n_struct_asym.id\n_struct_asym.entity_id\nL 1\n"
        << "loop_\n_entity.id\n_entity.type\n1 non-polymer\n"
        << "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        << "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
        << "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        << "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
        << "HETATM 1 C C1 . LIG L 1 . 0.0 0.0 0.0 1 L 1\n"
        << "HETATM 2 C C2 . LIG L 1 . 1.5 0.0 0.0 1 L 1\n";
    bool threw = false;
    try { (void)lf::input::prepare(p2, Args({"unused", "--family=alphafold3"})); }
    catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("chem_comp_atom.extra_tag has fewer rows") != std::string::npos;
      if (!threw) std::cerr << "unexpected diagnostic: " << e.what() << '\n';
    }
    std::remove(p2);
    if (!threw) { std::cerr << "FAIL: mixed single-item + loop _chem_comp_atom did not throw\n"; return 1; }
  }

  // 3. Strict CIF mixing a single-valued _atom_site item with a multi-row loop must throw cleanly instead of OOB.
  {
    char p3[] = "/tmp/mixed-atom-site-XXXXXX.cif";
    int fd3 = mkstemps(p3, 4); assert(fd3 >= 0); close(fd3);
    std::ofstream(p3)
        << "data_mixed_as\n"
        << "_atom_site.extra_col single_val\n"
        << "loop_\n_entity_poly.entity_id\n_entity_poly.type\n1 polypeptide(L)\n"
        << "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\n"
        << "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
        << "1 1 ALA\n1 2 GLY\n"
        << "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        << "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
        << "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
        << "_atom_site.Cartn_z\n_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n"
        << "_atom_site.pdbx_PDB_model_num\n_atom_site.mask_coordinate_1_atom\n"
        << "ATOM 1 N N . ALA A 1 1 0.0 0.0 0.0 1 A 1 1\n"
        << "ATOM 2 C CA . ALA A 1 1 1.4 0.0 0.0 1 A 1 1\n"
        << "ATOM 3 C C . ALA A 1 1 2.4 1.0 0.0 1 A 1 1\n"
        << "ATOM 4 N N . GLY A 1 2 3.8 1.0 0.0 2 A 1 1\n"
        << "ATOM 5 C CA . GLY A 1 2 5.2 1.0 0.0 2 A 1 1\n"
        << "ATOM 6 C C . GLY A 1 2 6.2 2.0 0.0 2 A 1 1\n";
    bool threw = false;
    try { (void)lf::input::prepare(p3, Args({"unused", "--model=af2_ptm"})); }
    catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("atom_site.extra_col has fewer rows") != std::string::npos;
      if (!threw) std::cerr << "unexpected diagnostic: " << e.what() << '\n';
    }
    std::remove(p3);
    if (!threw) { std::cerr << "FAIL: mixed single-item + loop _atom_site did not throw\n"; return 1; }
  }

  std::cout << "Annotated CIF coordinate template without B_iso_or_equiv/occupancy test passed\n";
  return 0;
}
