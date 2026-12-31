// Regression test for featurise/folding_input.h:
// 1. nucleo.templates[*].path must be resolved and sandbox-checked via resolveFileField.
// 2. coordinateTarget must be boolean (no non-Bool Json::b type-confusion UB), while
//    preserving authored coordinateTarget: true on plain JSON (see folding_input_test.py).
#include "folding_input.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace {
struct TempDir {
  fs::path dir;
  TempDir() {
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = fs::temp_directory_path() / ("lf_fi_guard_" + std::to_string(ticks));
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void writeText(const fs::path& p, const std::string& s) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary);
  f << s;
}

template <class Fn>
void expectThrowContains(const char* what, const char* needle, Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return;
    throw std::runtime_error(std::string(what) + ": unexpected error '" + e.what() + "', wanted '" + needle + "'");
  }
  throw std::runtime_error(std::string(what) + ": expected throw containing '" + needle + "'");
}

const std::string kMiniCif =
    "data_T\n"
    "_pdbx_audit_revision_history.revision_date 2025-01-01\n"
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
    "ATOM 1 N N ALA A 1 0.0 0.0 0.0\n";
}  // namespace

int main() {
  TempDir tmp;
  const fs::path work = tmp.dir / "work";
  const fs::path outside = tmp.dir / "secret.cif";
  fs::create_directories(work);
  writeText(outside, kMiniCif);
  writeText(work / "local_rna.cif", kMiniCif);

  // 1. nucleo.templates[*].path escaping job directory must be rejected under sandboxPaths=true
  {
    const fs::path jobPath = work / "job_escape.json";
    lf::Json job = lf::parseJson(
        "{\"dialect\":\"alphafold3\",\"version\":1,\"name\":\"n1\",\"modelSeeds\":[1],"
        "\"nucleo\":{\"templates\":[{\"path\":\"../secret.cif\"}]},"
        "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"A\",\"unpairedMsa\":\"\",\"pairedMsa\":\"\"}}]}");
    expectThrowContains("nucleo.templates sandbox escape", "escapes the job directory", [&] {
      lf::input::resolveJson(job, jobPath, "nucleo1", false, "2020-01-01", true);
    });
  }

  // 2. nucleo.templates[*].path inside job directory must be inlined into "text"
  {
    const fs::path jobPath = work / "job_ok.json";
    lf::Json job = lf::parseJson(
        "{\"dialect\":\"alphafold3\",\"version\":1,\"name\":\"n2\",\"modelSeeds\":[1],"
        "\"nucleo\":{\"templates\":[{\"path\":\"local_rna.cif\"}]},"
        "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"A\",\"unpairedMsa\":\"\",\"pairedMsa\":\"\"}}]}");
    lf::input::resolveJson(job, jobPath, "nucleo1", false, "2020-01-01", true);
    const auto* nuc = job.get("nucleo");
    const auto* tmpls = nuc ? nuc->get("templates") : nullptr;
    if (!tmpls || tmpls->a.empty()) throw std::runtime_error("missing nucleo.templates");
    const auto& t0 = tmpls->a.at(0);
    if (lf::Json::absent(t0.get("text")) || t0.get("text")->s.find("data_T") == std::string::npos)
      throw std::runtime_error("nucleo.templates local file was not inlined into text");
    if (!lf::Json::absent(t0.get("path")))
      throw std::runtime_error("nucleo.templates path field was not cleared after inlining");
  }

  // 3. Malformed nucleo types must throw cleanly
  {
    const fs::path jobPath = work / "job_bad.json";
    lf::Json job = lf::parseJson(
        "{\"dialect\":\"alphafold3\",\"version\":1,\"name\":\"n3\",\"modelSeeds\":[1],"
        "\"nucleo\":123,"
        "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"A\",\"unpairedMsa\":\"\",\"pairedMsa\":\"\"}}]}");
    expectThrowContains("nucleo non-object", "nucleo must be an object", [&] {
      lf::input::resolveJson(job, jobPath, "nucleo1", false, "2020-01-01", true);
    });
  }

  // 4. Non-boolean coordinateTarget (string / number / object) must be rejected (no Json::b UB)
  for (const char* badVal : {"\"true\"", "1", "{}"}) {
    const fs::path jobPath = work / "job_ct_bad.json";
    lf::Json job = lf::parseJson(
        std::string("{\"dialect\":\"alphafold3\",\"version\":1,\"name\":\"ct\",\"modelSeeds\":[1],"
                    "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"A\",\"unpairedMsa\":\"\",\"pairedMsa\":\"\","
                    "\"templates\":[{\"mmcif\":\"") +
        "data_T\\n_pdbx_audit_revision_history.revision_date 2025-01-01\\nloop_\\n_atom_site.id\\n1\\n" +
        "\",\"queryIndices\":[0],\"templateIndices\":[0],\"coordinateTarget\":" + badVal + "}]}}]}");
    expectThrowContains("non-boolean coordinateTarget", "coordinateTarget must be boolean", [&] {
      lf::input::resolveJson(job, jobPath, "af3", false, "2020-01-01", true);
    });
  }

  // 5. Boolean coordinateTarget: true on plain JSON must still be allowed (BoundaryTest contract)
  {
    const fs::path jobPath = work / "job_ct_true.json";
    lf::Json job = lf::parseJson(
        "{\"dialect\":\"alphafold3\",\"version\":1,\"name\":\"ct_ok\",\"modelSeeds\":[1],"
        "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"A\",\"unpairedMsa\":\"\",\"pairedMsa\":\"\","
        "\"templates\":[{\"mmcif\":\"data_T\\n_pdbx_audit_revision_history.revision_date 2025-01-01\\n"
        "loop_\\n_atom_site.id\\n1\\n\",\"queryIndices\":[0],\"templateIndices\":[0],\"coordinateTarget\":true}]}}]}");
    lf::input::resolveJson(job, jobPath, "af3", false, "2020-01-01", true);
  }

  std::puts("folding_input_security_guards_test: ok");
  return 0;
}
