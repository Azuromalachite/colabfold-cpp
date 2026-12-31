// Regression test for featurise/folding_input.h security & cutoff guards:
//   1. Plain JSON cannot set coordinateTarget: true to bypass --max-template-date.
//   2. Non-boolean coordinateTarget is rejected (not silently treated as false).
//   3. Valid annotated coordinateTarget: true still passes.
//   4. --sandbox-paths enforces relative containment on nucleo.templates[].path and inlines valid paths.
#include "folding_input.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}

void writeFile(const fs::path& p, const std::string& body) {
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  out << body;
  require(out.good(), "writeFile failed");
}

template <class Fn>
void expectThrows(Fn&& fn, const char* needle, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return;
    throw std::runtime_error(std::string(label) + ": unexpected error: " + e.what());
  }
  throw std::runtime_error(std::string(label) + ": expected throw containing '" + needle + "'");
}

const std::string kPostCutoffCif =
    "data_TPL\n"
    "_pdbx_audit_revision_history.revision_date 2026-06-01\n"
    "loop_\n"
    "_atom_site.group_PDB\n"
    "_atom_site.id\n"
    "_atom_site.type_symbol\n"
    "_atom_site.label_atom_id\n"
    "_atom_site.label_comp_id\n"
    "_atom_site.label_asym_id\n"
    "_atom_site.label_seq_id\n"
    "_atom_site.Cartn_x\n"
    "_atom_site.Cartn_y\n"
    "_atom_site.Cartn_z\n"
    "ATOM 1 C CA ALA A 1 0.0 0.0 0.0\n";

const std::string kPreCutoffCif =
    "data_TPL\n"
    "_pdbx_audit_revision_history.revision_date 2020-01-15\n"
    "loop_\n"
    "_atom_site.group_PDB\n"
    "_atom_site.id\n"
    "_atom_site.type_symbol\n"
    "_atom_site.label_atom_id\n"
    "_atom_site.label_comp_id\n"
    "_atom_site.label_asym_id\n"
    "_atom_site.label_seq_id\n"
    "_atom_site.Cartn_x\n"
    "_atom_site.Cartn_y\n"
    "_atom_site.Cartn_z\n"
    "ATOM 1 C CA ALA A 1 0.0 0.0 0.0\n";

}  // namespace

int main() {
  std::string tmpl = (fs::temp_directory_path() / "lf_fi_sec_XXXXXX").string();
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* made = ::mkdtemp(buf.data());
  require(made != nullptr, "mkdtemp failed");
  const fs::path root(made);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{root};

  const fs::path jobDir = root / "jobdir";
  fs::create_directories(jobDir);
  const fs::path src = jobDir / "job.json";

  // 1. Plain JSON cannot bypass --max-template-date via coordinateTarget: true.
  {
    lf::Json job = lf::parseJson(
        R"({"name":"t","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"A","unpairedMsa":"","pairedMsa":"","templates":[)"
        R"({"mmcif":)" + lf::input::dump(lf::input::value(kPostCutoffCif)) +
        R"(,"queryIndices":[0],"templateIndices":[0],"coordinateTarget":true}]}}]})");
    expectThrows([&] { lf::input::resolveJson(job, src, "af3", false, "2021-09-30", false); },
                 "coordinateTarget is reserved", "plain JSON coordinateTarget bypass");
  }

  // 2. Non-boolean coordinateTarget on annotated job must be rejected.
  {
    lf::Json job = lf::parseJson(
        R"({"name":"t","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"A","unpairedMsa":"","pairedMsa":"","templates":[)"
        R"({"mmcif":)" + lf::input::dump(lf::input::value(kPreCutoffCif)) +
        R"(,"queryIndices":[0],"templateIndices":[0],"coordinateTarget":"true"}]}}]})");
    expectThrows([&] { lf::input::resolveJson(job, src, "af3", true, "2021-09-30", false); },
                 "coordinateTarget must be boolean", "non-boolean coordinateTarget");
  }

  // 3. Valid annotated coordinateTarget: true still passes even with post-cutoff date.
  {
    lf::Json job = lf::parseJson(
        R"({"name":"t","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"A","unpairedMsa":"","pairedMsa":"","templates":[)"
        R"({"mmcif":)" + lf::input::dump(lf::input::value(kPostCutoffCif)) +
        R"(,"queryIndices":[0],"templateIndices":[0],"coordinateTarget":true}]}}]})");
    lf::input::resolveJson(job, src, "af3", true, "2021-09-30", false);
  }

  // 4. --sandbox-paths blocks absolute and '..' escape paths in nucleo.templates[].path.
  {
    writeFile(root / "secret.pdb", "ATOM      1  P     A A   1       0.000   0.000   0.000  1.00  0.00           P\n");
    const std::string absSecret = (root / "secret.pdb").string();
    lf::Json jobAbs = lf::parseJson(
        R"({"name":"n","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)"
        R"({"rna":{"id":"A","sequence":"ACGU","unpairedMsa":""}}],)"
        R"("nucleo":{"templates":[{"path":)" + lf::input::dump(lf::input::value(absSecret)) + R"(}]}})");
    expectThrows([&] { lf::input::resolveJson(jobAbs, src, "nucleo1", false, "", true); },
                 "relative path within the job directory", "sandbox absolute nucleo template");

    lf::Json jobRelEsc = lf::parseJson(
        R"({"name":"n","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)"
        R"({"rna":{"id":"A","sequence":"ACGU","unpairedMsa":""}}],)"
        R"("nucleo":{"templates":[{"path":"../secret.pdb"}]}})");
    expectThrows([&] { lf::input::resolveJson(jobRelEsc, src, "nucleo1", false, "", true); },
                 "escapes the job directory", "sandbox relative escape nucleo template");
  }

  // 5. Valid relative nucleo.templates[].path inside jobDir is inlined into 'text' and 'path' is removed.
  {
    const std::string rnaPdb = "ATOM      1  P     A A   1       1.000   2.000   3.000  1.00  0.00           P\n";
    writeFile(jobDir / "tpls" / "rna.pdb", rnaPdb);
    lf::Json jobOk = lf::parseJson(
        R"({"name":"n","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)"
        R"({"rna":{"id":"A","sequence":"ACGU","unpairedMsa":""}}],)"
        R"("nucleo":{"templates":[{"path":"tpls/rna.pdb"}]}})");
    lf::input::resolveJson(jobOk, src, "nucleo1", false, "", true);
    const lf::Json* tpl0 = &jobOk.get("nucleo")->get("templates")->a.at(0);
    require(tpl0->get("path") == nullptr, "nucleo template path must be erased after inlining");
    require(tpl0->get("text") != nullptr && tpl0->get("text")->s == rnaPdb, "nucleo template text must be inlined");
  }

  std::printf("folding_input_security_guards_test: ok\n");
  return 0;
}
