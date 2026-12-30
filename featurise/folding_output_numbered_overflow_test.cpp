// g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/folding_output_numbered_overflow_test.cpp -o /tmp/folding_output_numbered_overflow_test && /tmp/folding_output_numbered_overflow_test
#include "folding_output.h"
#include <cassert>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

template <class Fn>
static void expectOutOfRange(Fn fn, const char* what) {
  bool threw = false;
  try {
    fn();
  } catch (const std::out_of_range&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "expected std::out_of_range for %s\n", what);
    assert(false);
  }
}

int main() {
  using namespace lf::input;

  const auto job = json(
      R"({"sequences":[{"protein":{"id":"A","sequence":"AC"}}],"residueNumbering":{"A":[101,102]}})");
  const auto* rnMap = job.get("residueNumbering");
  assert(rnMap != nullptr);

  // Valid 1-based positions still map cleanly.
  assert(numbered(job, "residueNumbering", "A", 1) == 101);
  assert(numbered(job, "residueNumbering", "A", 2) == 102);
  assert(out_detail::numberedFromMap(rnMap, "residueNumbering", "A", 1) == 101);
  assert(out_detail::numberedFromMap(rnMap, "residueNumbering", "A", 2) == 102);

  // INT32_MIN previously caused signed-integer-overflow UB in (position - 1).
  for (int bad : {INT32_MIN, -1, 0, 3}) {
    expectOutOfRange([&]() { (void)numbered(job, "residueNumbering", "A", bad); }, "numbered");
    expectOutOfRange([&]() { (void)out_detail::numberedFromMap(rnMap, "residueNumbering", "A", bad); },
                     "numberedFromMap");
  }

  // prepareFinalizeOne with token_res_ids = [-2147483648] and residueNumbering present.
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "folding_output_numbered_overflow_test";
  fs::create_directories(tmpDir);
  const fs::path cifPath = tmpDir / "sample.cif";
  const fs::path confPath = tmpDir / "sample_confidences.json";
  const fs::path sumPath = tmpDir / "sample_summary_confidences.json";
  write(cifPath,
        "data_S\n"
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
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 1.0 90.0 1 ALA A 1\n");
  write(confPath, R"({"token_chain_ids":["A"],"token_res_ids":[-2147483648],"pae":[[0.0]]})");
  write(sumPath, R"({"ranking_score":0.5})");

  expectOutOfRange([&]() {
    (void)prepareFinalizeOne(job, nullptr, nullptr, cifPath, "af3");
  }, "prepareFinalizeOne INT32_MIN");

  fs::remove_all(tmpDir);
  std::printf("folding_output_numbered_overflow_test: ok\n");
  return 0;
}
