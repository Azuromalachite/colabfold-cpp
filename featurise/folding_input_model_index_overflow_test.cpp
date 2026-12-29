// Standalone ASan/UBSan regression for signed overflow in folding_input.h modelIndex calculation.
// Build and run from repository root:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread featurise/folding_input_model_index_overflow_test.cpp -ldl -o /tmp/folding_input_model_index_overflow_test && /tmp/folding_input_model_index_overflow_test
#include "folding_input.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

using namespace lf;

namespace {

std::string writeTwoResCif(const char* group, const char* comp, int seq0, int seq1, bool linked) {
  char path[] = "/tmp/model-idx-ovf-XXXXXX.cif";
  int fd = mkstemps(path, 4);
  assert(fd >= 0);
  close(fd);
  std::ofstream out(path);
  out << "data_model_idx_ovf\n";
  if (std::string(group) == "ATOM") {
    out << "loop_\n_entity_poly.entity_id\n_entity_poly.type\n1 polypeptide(L)\n"
        << "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\n"
        << "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
        << "1 1 ALA\n1 2 GLY\n";
  } else {
    out << "loop_\n_entity.id\n_entity.type\n1 non-polymer\n"
        << "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\n";
  }
  out << "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      << "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
      << "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
      << "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
      << "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  if (std::string(group) == "ATOM") {
    out << "ATOM 1 N N . ALA A 1 " << seq0 << " 0.0 0.0 0.0 1.0 20.0 1 A 1\n"
        << "ATOM 2 C CA . ALA A 1 " << seq0 << " 1.4 0.0 0.0 1.0 20.0 1 A 1\n"
        << "ATOM 3 C C . ALA A 1 " << seq0 << " 2.4 1.0 0.0 1.0 20.0 1 A 1\n"
        << "ATOM 4 N N . GLY A 1 " << seq1 << (linked ? " 3.7 1.0 0.0" : " 9.0 9.0 9.0") << " 1.0 20.0 2 A 1\n"
        << "ATOM 5 C CA . GLY A 1 " << seq1 << (linked ? " 5.1 1.0 0.0" : " 10.4 9.0 9.0") << " 1.0 20.0 2 A 1\n"
        << "ATOM 6 C C . GLY A 1 " << seq1 << (linked ? " 6.1 2.0 0.0" : " 11.4 10.0 9.0") << " 1.0 20.0 2 A 1\n";
    if (linked) {
      out << "loop_\n_struct_conn.id\n_struct_conn.conn_type_id\n_struct_conn.pdbx_value_order\n"
          << "_struct_conn.ptnr1_label_asym_id\n_struct_conn.ptnr1_label_comp_id\n_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_label_atom_id\n"
          << "_struct_conn.ptnr2_label_asym_id\n_struct_conn.ptnr2_label_comp_id\n_struct_conn.ptnr2_label_seq_id\n_struct_conn.ptnr2_label_atom_id\n"
          << "cov1 covale sing A ALA " << seq0 << " C A GLY " << seq1 << " N\n";
    }
  } else {
    out << "HETATM 1 MG MG . " << comp << " A 1 . 0.0 0.0 0.0 1.0 20.0 " << seq0 << " A 1\n"
        << "HETATM 2 MG MG . " << comp << " A 1 . 9.0 9.0 9.0 1.0 20.0 " << seq1 << " A 1\n";
  }
  return path;
}

void expectOverflow(const std::string& path, const char* label) {
  bool threw = false;
  try {
    (void)lf::input::prepare(path, Args({"unused", "--model=af2_ptm"}));
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("Model residue index exceeds 32-bit integer range") != std::string::npos;
    if (!threw) fprintf(stderr, "%s: unexpected error: %s\n", label, e.what());
  }
  unlink(path.c_str());
  assert(threw);
}

std::vector<int64_t> modelNums(const std::string& path) {
  auto prepared = lf::input::prepare(path, Args({"unused", "--model=af2_ptm"}));
  unlink(path.c_str());
  const Json* mrn = prepared.job.get("modelResidueNumbering");
  assert(mrn && mrn->isObject());
  const Json* arr = mrn->get("A");
  assert(arr && arr->isArray());
  std::vector<int64_t> out;
  for (const auto& v : arr->a) out.push_back((int64_t)v.n);
  return out;
}

}  // namespace

int main() {
  // Positive: unlinked gap preserves delta; linked backbone advances by 1.
  assert((modelNums(writeTwoResCif("ATOM", "ALA", 1, 5, false)) == std::vector<int64_t>{1, 5}));
  assert((modelNums(writeTwoResCif("ATOM", "ALA", 1, 5, true)) == std::vector<int64_t>{1, 2}));
  // Descending extreme labels previously overflowed signed int (-2000000000 - 2000000000 -> +294967296).
  assert((modelNums(writeTwoResCif("ATOM", "ALA", 2000000000, -2000000000, false)) == std::vector<int64_t>{1, 2}));
  // Ascending extreme labels previously overflowed signed int (2000000000 - -2000000000 -> -294967296 -> 1).
  expectOverflow(writeTwoResCif("ATOM", "ALA", -2000000000, 2000000000, false), "protein ascending extreme");
  // Step exactly pushes modelIndex (1) past INT32_MAX (1 + 2147483647).
  expectOverflow(writeTwoResCif("ATOM", "ALA", 0, 2147483647, false), "protein int32_max step");
  // Same check for non-polymer chains whose modelResidueNumbering is not bounded by af3_export.
  expectOverflow(writeTwoResCif("HETATM", "MG", -2000000000, 2000000000, false), "ligand ascending extreme");
  // Boundary valid: modelIndex reaches INT32_MAX exactly without overflowing.
  assert((modelNums(writeTwoResCif("ATOM", "ALA", 1, 2147483647, false)) == std::vector<int64_t>{1, 2147483647}));
  {
    const std::string p = writeTwoResCif("HETATM", "MG", 1, 2147483647, false);
    auto prepared = lf::input::prepare(p, Args({"unused", "--model=af2_ptm"}));
    unlink(p.c_str());
    assert(prepared.job.get("modelResidueNumbering")->get("A") == nullptr);
  }
  puts("folding_input_model_index_overflow_test: ok");
  return 0;
}
