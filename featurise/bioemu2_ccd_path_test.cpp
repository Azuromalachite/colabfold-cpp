// Regression test for BioEmu-2 CCD lookup hardening in featurise/bioemu2_export.h
// and featurise/bioemu2-probe.cpp:
//   1. Path traversal in ligand ccdCodes is rejected by ccdCode() before fixture/ccd-dir reads.
//   2. exportBioemu2 does not crash when HOME is unset/empty on protein-only or --ccd jobs.
//   3. Explicit --ccd dictionary takes precedence over $HOME/.cache/localfold/tools/fixtures/ccd/.
#include "bioemu2_export.h"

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

struct EnvGuard {
  std::string key;
  bool had = false;
  std::string old;
  explicit EnvGuard(const char* k, const char* val) : key(k) {
    if (const char* cur = std::getenv(k)) { had = true; old = cur; }
    if (val) setenv(k, val, 1);
    else unsetenv(k);
  }
  ~EnvGuard() {
    if (had) setenv(key.c_str(), old.c_str(), 1);
    else unsetenv(key.c_str());
  }
};

std::string miniCcd(const std::string& code, double x1) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.3f", x1);
  return "data_" + code + "\n"
         "loop_\n"
         "_chem_comp_atom.comp_id\n"
         "_chem_comp_atom.atom_id\n"
         "_chem_comp_atom.type_symbol\n"
         "_chem_comp_atom.charge\n"
         "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
         "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
         "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
         + code + " C1 C 0 0.000 0.000 0.000\n"
         + code + " O1 O 0 " + std::string(buf) + " 0.000 0.000\n"
         "loop_\n"
         "_chem_comp_bond.comp_id\n"
         "_chem_comp_bond.atom_id_1\n"
         "_chem_comp_bond.atom_id_2\n"
         "_chem_comp_bond.value_order\n"
         + code + " C1 O1 SING\n";
}

}  // namespace

int main() {
  std::string tmpl = (fs::temp_directory_path() / "lf_be2_ccd_path_XXXXXX").string();
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* made = ::mkdtemp(buf.data());
  require(made != nullptr, "mkdtemp failed");
  const fs::path root(made);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{root};

  // 1. Path traversal in ligand ccdCodes must be rejected by ccdCode() rather than reading outside fixtures dir.
  {
    const fs::path fakeHome = root / "home1";
    const fs::path fixturesDir = fakeHome / ".cache" / "localfold" / "tools" / "fixtures" / "ccd";
    fs::create_directories(fixturesDir);
    writeFile(fakeHome / ".cache" / "localfold" / "tools" / "fixtures" / "TRAV.cif", miniCcd("TRAV", 1.400));
    const fs::path jobPath = root / "trav_job.json";
    writeFile(jobPath,
              R"({"dialect":"alphafold3","version":1,"name":"trav","modelSeeds":[1],"sequences":[)"
              R"({"protein":{"id":"A","sequence":"ACDE","unpairedMsa":"","pairedMsa":""}},)"
              R"({"ligand":{"id":"B","ccdCodes":["../TRAV"]}}]})");
    EnvGuard home("HOME", fakeHome.c_str());
    bool rejected = false;
    try {
      (void)lf::exportBioemu2(lf::Args({(root / "out_trav").string(), "--job=" + jobPath.string()}));
    } catch (const std::exception& e) {
      rejected = std::string(e.what()).find("not a CCD code") != std::string::npos;
    }
    require(rejected, "traversal ccdCode '../TRAV' must throw ccdCode() error");
  }

  // 2. Unset HOME must not crash exportBioemu2 on a protein-only job.
  {
    const fs::path jobPath = root / "prot_job.json";
    writeFile(jobPath,
              R"({"dialect":"alphafold3","version":1,"name":"prot","modelSeeds":[1],"sequences":[)"
              R"({"protein":{"id":"A","sequence":"ACDE","unpairedMsa":"","pairedMsa":""}}]})");
    EnvGuard home("HOME", nullptr);
    const auto res = lf::exportBioemu2(lf::Args({(root / "out_nohome").string(), "--job=" + jobPath.string()}));
    require(!res.pdb.empty() && !res.entries.list.empty(), "protein-only exportBioemu2 should succeed with HOME unset");
  }

  // 3. Explicit --ccd dictionary must take precedence over fixtures/ccd/<CODE>.cif.
  {
    const fs::path fakeHome = root / "home3";
    const fs::path fixturesDir = fakeHome / ".cache" / "localfold" / "tools" / "fixtures" / "ccd";
    writeFile(fixturesDir / "Z9Q.cif",
              "data_Z9Q\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n"
              "_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
              "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
              "_chem_comp_atom.pdbx_model_Cartn_z_ideal\nZ9Q C1 C 0 0.0 0.0 0.0\n");
    const fs::path dictPath = root / "custom_dict.cif";
    writeFile(dictPath, miniCcd("Z9Q", 1.500));
    const fs::path jobPath = root / "ccd_prec_job.json";
    writeFile(jobPath,
              R"({"dialect":"alphafold3","version":1,"name":"prec","modelSeeds":[1],"sequences":[)"
              R"({"protein":{"id":"A","sequence":"AC","unpairedMsa":"","pairedMsa":""}},)"
              R"({"ligand":{"id":"B","ccdCodes":["Z9Q"]}}]})");
    EnvGuard home("HOME", fakeHome.c_str());
    const auto res = lf::exportBioemu2(lf::Args({(root / "out_prec").string(),
                                                 "--job=" + jobPath.string(),
                                                 "--ccd=" + dictPath.string()}));
    require(res.pdb.find(" O1 ") != std::string::npos, "--ccd dictionary entry (with O1) must win over 1-atom fixture");
  }

  std::printf("bioemu2_ccd_path_test: ok\n");
  return 0;
}
