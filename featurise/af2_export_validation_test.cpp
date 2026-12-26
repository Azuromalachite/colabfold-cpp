// Offline ASan/UBSan regression for AF2 export option validation, empty --sequence chains, and monomer template scoping.
// c++ -std=c++17 -O1 -g -fsanitize=address,undefined -pthread featurise/af2_export_validation_test.cpp -ldl -o /tmp/af2_export_validation_test && /tmp/af2_export_validation_test
#include "af2_export.h"
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace lf;

static bool throwsOnExport(const std::vector<std::string>& args) {
  try {
    exportAf2(Args(args));
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

static std::vector<int> readI32(const Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) {
    if (e.name == name) {
      std::vector<int> out(e.size());
      if (!out.empty()) std::memcpy(out.data(), e.data(), out.size() * sizeof(int));
      return out;
    }
  }
  throw std::runtime_error("missing entry " + name);
}

static std::string jsonEscape(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '\n') out += "\\n";
    else { if (c == '"' || c == '\\') out += '\\'; out += c; }
  }
  return out + "\"";
}

int main() {
  char wdir[] = "/tmp/af2-export-weights-XXXXXX";
  assert(mkdtemp(wdir) != nullptr);
  const std::string wflag = "--weights=" + std::string(wdir);
  std::ofstream(std::string(wdir) + "/model.idx") << "m meta/multimer 0\n";

  // 1. Negative --recycles, negative --max-extra, out-of-range/NaN --msa-mask, and empty --sequence chains must throw.
  assert(throwsOnExport({"unused", wflag, "--sequence=ACDEFGHK", "--recycles=-1"}));
  assert(throwsOnExport({"unused", wflag, "--sequence=ACDEFGHK", "--max-extra=-1"}));
  assert(throwsOnExport({"unused", wflag, "--sequence=ACDEFGHK", "--msa-mask=2.0"}));
  assert(throwsOnExport({"unused", wflag, "--sequence=ACDEFGHK", "--msa-mask=-0.1"}));
  assert(throwsOnExport({"unused", wflag, "--sequence=ACDEFGHK", "--msa-mask=NaN"}));
  assert(throwsOnExport({"unused", wflag, "--sequence=ACDE::FGHI"}));
  assert(throwsOnExport({"unused", wflag, "--sequence=:ACDE"}));
  assert(throwsOnExport({"unused", wflag, "--sequence=ACDE:"}));

  // 2. Monomer multi-chain job with template on chain A must not bleed onto untemplated chain B.
  char path[] = "/tmp/af2-export-val-XXXXXX";
  int fd = mkstemp(path); assert(fd >= 0); close(fd);
  const std::string seqB = "ACDEFGHK";
  const char* res3[] = {"ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "LYS"};
  std::string cif =
      "data_T\n"
      "loop_\n_entity_poly.entity_id\n_entity_poly.type\n1 polypeptide(L)\n"
      "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\n"
      "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n";
  for (int i = 0; i < 8; ++i) cif += "1 " + std::to_string(i + 1) + " " + res3[i] + "\n";
  cif +=
      "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
      "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  int serial = 1;
  for (int i = 0; i < 8; ++i) {
    const double x = 3.8 * i;
    cif += "ATOM " + std::to_string(serial++) + " N N . " + res3[i] + " A 1 " + std::to_string(i + 1) + " ? " + std::to_string(x) + " 0 0 1 0 " + std::to_string(i + 1) + " A 1\n";
    cif += "ATOM " + std::to_string(serial++) + " C CA . " + res3[i] + " A 1 " + std::to_string(i + 1) + " ? " + std::to_string(x + 1.4) + " 0 0 1 0 " + std::to_string(i + 1) + " A 1\n";
    cif += "ATOM " + std::to_string(serial++) + " C C . " + res3[i] + " A 1 " + std::to_string(i + 1) + " ? " + std::to_string(x + 2.4) + " 1 0 1 0 " + std::to_string(i + 1) + " A 1\n";
  }
  std::ofstream(path) << R"({"name":"bleed","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
      << R"({"protein":{"id":"A","sequence":"WWWWWWWW","unpairedMsa":"","pairedMsa":"","templates":[{"mmcif":)"
      << jsonEscape(cif) << R"(}]}},)"
      << R"({"protein":{"id":"B","sequence":")" << seqB << R"(","unpairedMsa":"","pairedMsa":"","templates":[]}}]})";
  auto out = exportAf2(Args({"unused", wflag, "--job=" + std::string(path)}));
  const auto tAatype = readI32(out.entries, "t/aatype");
  assert(tAatype.size() == 16);
  for (size_t i = 8; i < 16; ++i) assert(tAatype[i] == 21);  // untemplated chain B stays GAP

  std::remove(path);
  std::remove((std::string(wdir) + "/model.idx").c_str());
  rmdir(wdir);
  std::cout << "AF2 export validation and monomer template scoping tests passed\n";
  return 0;
}
