// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/af3_export_bounds_test.cpp -o /tmp/af3_export_bounds_test && /tmp/af3_export_bounds_test
#include "af3_export.h"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

// (a throw alone proved nothing for the exportAf3 cases below: with no --no-weights every one of them threw
//  "the native featuriser writes the input alone", and with --no-weights but no --family, "--family=<model> names
//  the dialect" - the valid command too, so the flag under test was never reached. They now name the flag)
static void expectThrowsNaming(void (*fn)(), const char* what, const char* needle) {
  std::string message;
  try { fn(); } catch (const std::exception& e) { message = e.what(); }
  if (message.find(needle) == std::string::npos) {
    std::fprintf(stderr, "expected a throw naming \"%s\" for %s, got \"%s\"\n", needle, what, message.c_str());
    assert(false);
  }
}
static void expectThrows(void (*fn)(), const char* what) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "expected throw for %s\n", what);
    assert(false);
  }
}

// A job of one 12-residue chain with six templates, each its own backbone.
static std::string sixTemplateJob() {
  const std::string sequence(12, 'A');
  std::string cif = "data_x\n_entry.id x\n_pdbx_audit_revision_history.revision_date 2001-01-01\nloop_\n";
  for (const char* c : {"group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
                        "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
                        "B_iso_or_equiv", "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num"})
    cif += std::string("_atom_site.") + c + "\n";
  std::string indices;
  int id = 0;
  for (int r = 0; r < 12; ++r) {
    const char* names[4] = {"N", "CA", "C", "O"};
    const double dx[4] = {0, 1.4, 2.4, 2.9};
    for (int k = 0; k < 4; ++k) {
      char line[160];
      std::snprintf(line, sizeof line, "ATOM %d %c %s . ALA A 1 %d ? %.3f %.3f %.3f 1.00 10.0 %d A 1\n", ++id, names[k][0], names[k],
                    r + 1, r * 3.8 + dx[k], dx[k], (double)(r % 3), r + 1);
      cif += line;
    }
    indices += (r ? "," : "") + std::to_string(r);
  }
  std::string text;
  for (char c : cif + "#\n") text += c == '\n' ? std::string("\\n") : std::string(1, c);
  const std::string one = "{\"mmcif\":\"" + text + "\",\"queryIndices\":[" + indices + "],\"templateIndices\":[" + indices + "]}";
  std::string templates = one;
  for (int k = 1; k < 6; ++k) templates += "," + one;
  return "{\"name\":\"t\",\"modelSeeds\":[1],\"dialect\":\"alphafold3\",\"version\":1,\"sequences\":[{\"protein\":{\"id\":\"A\","
         "\"sequence\":\"" + sequence + "\",\"unpairedMsa\":\"\",\"pairedMsa\":\"\",\"templates\":[" + templates + "]}}]}";
}

int main() {
  // 1. modelResidueNumbering with 1e20 previously cast (int)value.n BEFORE checking range -> float-cast-overflow UB.
  expectThrows([]() {
    auto j = lf::parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"AC"}}],"modelResidueNumbering":{"A":[1,1e20]}})");
    (void)lf::residueNumbers(j, "modelResidueNumbering");
  }, "modelResidueNumbering 1e20");

  // 2. Unknown chain ID in modelResidueNumbering must throw instead of silently being ignored.
  expectThrows([]() {
    auto j = lf::parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"AC"}}],"modelResidueNumbering":{"Z":[1,2]}})");
    (void)lf::residueNumbers(j, "modelResidueNumbering");
  }, "modelResidueNumbering unknown chain");

  // 3. templateQueryChain(INT32_MAX) must be rejected (p.queryChain + 1 would overflow int32).
  expectThrows([]() { (void)lf::templateQueryChain("2147483647"); }, "templateQueryChain INT32_MAX");

  // 4. Non-finite --seed or out-of-range --max-msa / --atomize must throw cleanly.
  // (the baseline the four below are measured against: without the bad flag the same command must fold, or a
  //  throw proves nothing about the flag)
  { lf::Args a({"--sequence=ACDE", "--no-weights", "--family=alphafold3"}); (void)lf::exportAf3(a); }
  { lf::Args a({"--sequence=ACDE", "--no-weights", "--family=rosettafold3"}); (void)lf::exportAf3(a); }
  expectThrowsNaming([]() {
    lf::Args a({"--sequence=ACDE", "--no-weights", "--family=alphafold3", "--seed=nan"});
    (void)lf::exportAf3(a);
  }, "exportAf3 --seed=nan", "--seed=nan");
  expectThrowsNaming([]() {
    lf::Args a({"--sequence=ACDE", "--no-weights", "--family=alphafold3", "--max-msa=1e20"});
    (void)lf::exportAf3(a);
  }, "exportAf3 --max-msa=1e20", "--max-msa=1e20");
  expectThrowsNaming([]() {
    // (rosettafold3, the family that atomises: under alphafold3 this threw "does not atomise a standard residue",
    //  which is a different refusal and not the int32 bound this case is for)
    lf::Args a({"--sequence=ACDE", "--no-weights", "--family=rosettafold3", "--atomize=1e20@0"});
    (void)lf::exportAf3(a);
  }, "exportAf3 --atomize=1e20@0", "--atomize");

  // 5. --template-slots is a whole number: atoi read "abc" and "0x8" as 0 (four slots kept) and "8x" as 8.
  for (const char* bad : {"abc", "8x", "-3", "0", "1.5", "nan", "2147483648", "1e20"}) {
    bool threw = false;
    try { (void)lf::templateSlots(lf::Args({std::string("--template-slots=") + bad})); }
    catch (const std::exception&) { threw = true; }
    if (!threw) { std::fprintf(stderr, "expected throw for --template-slots=%s\n", bad); assert(false); }
  }
  expectThrowsNaming([]() {
    lf::Args a({"--sequence=ACDE", "--no-weights", "--family=alphafold3", "--template-slots=abc"});
    (void)lf::exportAf3(a);
  }, "exportAf3 --template-slots=abc", "--template-slots=abc");
  assert(lf::templateSlots(lf::Args(std::vector<std::string>{})) == 4);
  assert(lf::templateSlots(lf::Args({"--template-slots=2"})) == 4);     // (never fewer than a fold reads)
  assert(lf::templateSlots(lf::Args({"--template-slots=20"})) == 20);
  assert(lf::templateSlots(lf::Args({"--template-slots=0x8"})) == 8);   // (as --max-msa=0x8)

  // 6. ...and through a job, whose reader takes the count too: six templates, four of them kept unless more are asked for.
  {
    const std::string path = (std::filesystem::temp_directory_path() / ("template_slots_" + std::to_string(getpid()) + ".json")).string();
    std::ofstream(path) << sixTemplateJob();
    auto kept = [&](std::vector<std::string> flags) {
      flags.insert(flags.end(), {"--family=openfold3", "--no-weights", "--job=" + path});
      int n = 0;
      for (const auto& e : lf::exportAf3(lf::Args(flags)).entries.list)
        n += e.name.rfind("template.", 0) == 0 && e.name.size() > 7 && e.name.compare(e.name.size() - 7, 7, ".aatype") == 0;
      return n;
    };
    const int absent = kept({}), four = kept({"--template-slots=4"}), six = kept({"--template-slots=6"}), twenty = kept({"--template-slots=20"});
    bool junk = false, wide = false;
    try { (void)kept({"--template-slots=8x"}); } catch (const std::exception& e) { junk = std::string(e.what()).find("--template-slots=8x") == 0; }
    try { (void)kept({"--template-slots=2147483648"}); } catch (const std::exception& e) { wide = std::string(e.what()).find("--template-slots=2147483648") == 0; }
    std::filesystem::remove(path);
    if (absent != 4 || four != 4 || six != 6 || twenty != 6 || !junk || !wide) {
      std::fprintf(stderr, "--template-slots on a job: absent %d, 4 %d, 6 %d, 20 %d, 8x %s, 2147483648 %s\n", absent, four, six, twenty,
                   junk ? "refused" : "taken", wide ? "refused" : "taken");
      assert(false);
    }
  }

  std::printf("af3_export_bounds_test: ok\n");
  return 0;
}
