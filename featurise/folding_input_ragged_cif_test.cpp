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
  std::cout << "Annotated CIF coordinate template without B_iso_or_equiv/occupancy test passed\n";
  return 0;
}
