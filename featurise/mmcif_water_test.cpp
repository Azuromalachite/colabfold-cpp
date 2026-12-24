// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/mmcif_water_test.cpp -ldl -o /tmp/mmcif_water_test && /tmp/mmcif_water_test
// A structure given as a job folds without its waters, as stock AlphaFold 3's from_mmcif (include_water=False) and
// WATER_TYPES (HOH, DOD) have it - and says so. 1UBQ.cif folded its 58 waters as a ligand chain: 134 tokens, not 76.
#include "folding_input.h"
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace lf;

static void check(bool ok, const std::string& message) { if (!ok) throw std::runtime_error(message); }

static std::string cif(const std::string& extraEntities, const std::string& extraAsym, const std::string& rows) {
  return "data_test\nloop_\n_entity.id\n_entity.type\n1 polymer\n" + extraEntities +
         "loop_\n_entity_poly.entity_id\n_entity_poly.type\n1 'polypeptide(L)'\n"
         "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\n" + extraAsym +
         "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n1 1 ALA\n1 2 GLY\n"
         "loop_\n_atom_site.id\n_atom_site.group_PDB\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
         "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
         "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
         "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
         "1 ATOM N N  ALA A 1 1 1 0 0 0 1 0\n"
         "2 ATOM C CA ALA A 1 1 1 1 0 0 1 0\n"
         "3 ATOM C C  ALA A 1 1 1 2 1 0 1 0\n"
         "4 ATOM N N  GLY A 1 2 2 3 1 0 1 0\n"
         "5 ATOM C CA GLY A 1 2 2 4 1 0 1 0\n"
         "6 ATOM C C  GLY A 1 2 2 5 2 0 1 0\n" + rows + "#\n";
}

// prepare() with its stderr captured.
static std::pair<Json, std::string> prepared(const fs::path& dir, const std::string& text) {
  input::write(dir / "in.cif", text);
  const auto log = dir / "stderr.txt";
  fflush(stderr);
  const int saved = dup(2);
  check(freopen(log.c_str(), "w", stderr) != nullptr, "cannot capture stderr");
  Json job;
  try { job = input::prepare(dir / "in.cif", Args({"--family=alphafold3"})).job; }
  catch (...) { fflush(stderr); dup2(saved, 2); close(saved); throw; }
  fflush(stderr); dup2(saved, 2); close(saved);
  return {job, input::read(log)};
}

static void run() {
  const auto dir = fs::temp_directory_path() / ("mmcif_water_test_" + std::to_string(getpid()));
  fs::create_directories(dir);
  // Two HOH and one DOD on their own water chains, as an RCSB entry carries them.
  const auto [job, log] = prepared(dir, cif("2 water\n", "W 2\nV 2\n",
      "7 HETATM O O HOH W 2 . 101 9 9 9 1 0\n"
      "8 HETATM O O HOH W 2 . 102 12 9 9 1 0\n"
      "9 HETATM O O DOD V 2 . 103 15 9 9 1 0\n"));
  const auto& sequences = job.get("sequences")->a;
  check(sequences.size() == 1, "waters folded as " + std::to_string(sequences.size() - 1) + " more chains");
  check(sequences[0].o[0].first == "protein" && sequences[0].o[0].second.get("sequence")->s == "AG", "protein chain");
  check(log.find("dropped 3 waters, as AlphaFold 3 does") != std::string::npos, "the drop was not stated: " + log);

  // Without waters nothing is said, and the job is the same.
  const auto [plain, quiet] = prepared(dir, cif("", "", ""));
  check(quiet.find("water") == std::string::npos, "stated a drop that did not happen: " + quiet);
  check(input::dump(*plain.get("sequences")) == input::dump(*job.get("sequences")), "waters changed the protein chain");
  fs::remove_all(dir);
}

int main() {
  try { run(); } catch (const std::exception& e) { std::cout << "mmcif water: FAILED: " << e.what() << "\n"; return 1; }
  std::cout << "mmcif water: ok\n";
  return 0;
}
