// Offline regression test: exportEsmfold2 resolves relative unpairedMsaPath / pairedMsaPath
// relative to the job JSON directory (matching exportAf3) instead of refusing or looking in CWD.
//
// Build and run:
//   g++ -O2 -std=c++20 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS
//       -fsanitize=address,undefined -fno-sanitize-recover=all -pthread -I featurise
//       featurise/esmfold2_job_msa_path_test.cpp -lz -ldl
//       -o /tmp/opencode/esmfold2_job_msa_path_test && /tmp/opencode/esmfold2_job_msa_path_test

#include "esmfold2_export.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}

void writeFile(const std::filesystem::path& p, const std::string& body) {
  if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  out << body;
  require(out.good(), "writeFile failed");
}

struct CwdGuard {
  std::filesystem::path prev;
  explicit CwdGuard(const std::filesystem::path& next) : prev(std::filesystem::current_path()) {
    std::filesystem::current_path(next);
  }
  ~CwdGuard() {
    std::error_code ec;
    std::filesystem::current_path(prev, ec);
  }
};

const lf::Entries::E& findEntry(const lf::Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) {
    if (e.name == name) return e;
  }
  throw std::runtime_error("missing entry: " + name);
}

std::vector<int> intValues(const lf::Entries& entries, const std::string& name) {
  const auto& e = findEntry(entries, name);
  require(e.isInt(), "expected int entry");
  std::vector<int> out(e.size());
  if (!out.empty()) std::memcpy(out.data(), e.data(), out.size() * sizeof(int));
  return out;
}

}  // namespace

int main() {
  std::string tmpl = (std::filesystem::temp_directory_path() / "lf_ef2_msa_basedir_XXXXXX").string();
  std::vector<char> tmplBuf(tmpl.begin(), tmpl.end());
  tmplBuf.push_back('\0');
  char* made = ::mkdtemp(tmplBuf.data());
  require(made != nullptr, "mkdtemp failed");
  const std::filesystem::path tmpRoot(made);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmpRoot};

  try {
    const auto jobDir = tmpRoot / "nested_job_dir";
    const auto msaRel = std::filesystem::path("msas") / "chain_a.a3m";
    const auto pairedRel = std::filesystem::path("msas") / "paired_a.a3m";

    // Plant CWD decoys at tmpRoot/msas/{chain_a,paired_a}.a3m with different residues (G=9, V=20)
    // to prove exportEsmfold2 reads both unpairedMsaPath and pairedMsaPath from jobDir (S=17, GAP=1).
    writeFile(tmpRoot / msaRel, ">query\nAG\n>cwd_unpaired_decoy\nGG\n");
    writeFile(tmpRoot / pairedRel, ">query\nAG\n>cwd_paired_decoy\nVG\n");
    writeFile(jobDir / msaRel, ">query\nAG\n>u1\nA-\n");
    writeFile(jobDir / pairedRel, ">query\nAG\n>p1\nSG\n");

    const auto jobPath = jobDir / "job.json";
    writeFile(jobPath,
              "{\n"
              "  \"name\": \"ef2_rel_msa\",\n"
              "  \"modelSeeds\": [42],\n"
              "  \"sequences\": [\n"
              "    {\n"
              "      \"protein\": {\n"
              "        \"id\": \"A\",\n"
              "        \"sequence\": \"AG\",\n"
              "        \"pairedMsaPath\": \"msas/paired_a.a3m\",\n"
              "        \"unpairedMsaPath\": \"msas/chain_a.a3m\"\n"
              "      }\n"
              "    }\n"
              "  ]\n"
              "}\n");

    const auto outDir = tmpRoot / "out";

    // 1. Absolute --job path from a different CWD resolves both pairedMsaPath & unpairedMsaPath
    //    relative to jobDir (ignoring both CWD decoys). ESM protein codes: GAP=1, A=2, G=9, S=17.
    {
      CwdGuard cwd(tmpRoot);
      const auto res = lf::exportEsmfold2(lf::Args({outDir.string(), "--job=" + jobPath.string()}));
      require(findEntry(res.entries, "meta/msa_depth").value == "3",
              "meta/msa_depth == 3 (dedup query + paired p1 + unpaired u1)");
      const auto rows = intValues(res.entries, "msa/rows");
      require(rows == (std::vector<int>{2, 9, 17, 9, 2, 1}),
              "msa/rows decoded from jobDir paired/unpaired MSAs, not CWD decoys");
    }

    // 2. Relative --job path from tmpRoot (nested_job_dir/job.json).
    {
      CwdGuard cwd(tmpRoot);
      const auto res =
          lf::exportEsmfold2(lf::Args({outDir.string(), "--job=nested_job_dir/job.json"}));
      require(findEntry(res.entries, "meta/msa_depth").value == "3",
              "relative --job resolves MSAs against job parent dir");
      const auto rows = intValues(res.entries, "msa/rows");
      require(rows == (std::vector<int>{2, 9, 17, 9, 2, 1}),
              "relative --job decoded exact jobDir MSA rows");
    }

    // 3. Bare filename --job=job.json inside jobDir exercises the !has_parent_path() -> "." branch.
    {
      CwdGuard cwd(jobDir);
      const auto res = lf::exportEsmfold2(lf::Args({outDir.string(), "--job=job.json"}));
      require(findEntry(res.entries, "meta/msa_depth").value == "3",
              "bare --job=job.json resolves relative MSA paths against '.'");
      const auto rows = intValues(res.entries, "msa/rows");
      require(rows == (std::vector<int>{2, 9, 17, 9, 2, 1}),
              "bare --job=job.json decoded exact MSA rows");
    }

    // 4. CWD-only relative MSA path must be refused with lf::Refusal when absent from jobDir.
    {
      writeFile(tmpRoot / "cwd_only.a3m", ">query\nAG\n>only_in_cwd\nGG\n");
      const auto badJob = jobDir / "bad_job.json";
      writeFile(badJob,
                "{\n"
                "  \"name\": \"ef2_cwd_only\",\n"
                "  \"modelSeeds\": [42],\n"
                "  \"sequences\": [\n"
                "    {\n"
                "      \"protein\": {\n"
                "        \"id\": \"A\",\n"
                "        \"sequence\": \"AG\",\n"
                "        \"unpairedMsaPath\": \"cwd_only.a3m\",\n"
                "        \"pairedMsa\": \"\"\n"
                "      }\n"
                "    }\n"
                "  ]\n"
                "}\n");
      CwdGuard cwd(tmpRoot);
      bool refused = false;
      try {
        (void)lf::exportEsmfold2(lf::Args({outDir.string(), "--job=" + badJob.string()}));
      } catch (const lf::Refusal& e) {
        refused = std::string(e.what()).find("not found beside") != std::string::npos;
      }
      require(refused, "CWD-only relative unpairedMsaPath must raise lf::Refusal mentioning 'not found beside'");
    }

    // 5. Absolute unpairedMsaPath inside --job still works alongside relative base dir.
    {
      const auto absMsa = tmpRoot / "abs_only" / "chain_abs.a3m";
      writeFile(absMsa, ">query\nAG\n>abs1\nSG\n");
      const auto absJob = jobDir / "abs_job.json";
      writeFile(absJob,
                "{\n"
                "  \"name\": \"ef2_abs_msa\",\n"
                "  \"modelSeeds\": [42],\n"
                "  \"sequences\": [\n"
                "    {\n"
                "      \"protein\": {\n"
                "        \"id\": \"A\",\n"
                "        \"sequence\": \"AG\",\n"
                "        \"unpairedMsaPath\": \"" +
                    absMsa.string() +
                    "\",\n"
                    "        \"pairedMsa\": \"\"\n"
                    "      }\n"
                    "    }\n"
                    "  ]\n"
                    "}\n");
      CwdGuard cwd(tmpRoot);
      const auto res = lf::exportEsmfold2(lf::Args({outDir.string(), "--job=" + absJob.string()}));
      require(findEntry(res.entries, "meta/msa_depth").value == "2",
              "absolute unpairedMsaPath meta/msa_depth == 2");
      const auto rows = intValues(res.entries, "msa/rows");
      require(rows == (std::vector<int>{2, 9, 17, 9}),
              "absolute unpairedMsaPath decoded exact MSA rows");
    }

    // 6. --a3m overrides the job's relative unpairedMsaPath/pairedMsaPath.
    {
      const auto cliA3m = tmpRoot / "cli_override.a3m";
      writeFile(cliA3m, ">query\nAG\n>cli1\nGG\n");
      CwdGuard cwd(tmpRoot);
      const auto res = lf::exportEsmfold2(
          lf::Args({outDir.string(), "--job=" + jobPath.string(), "--a3m=" + cliA3m.string()}));
      require(findEntry(res.entries, "meta/msa_depth").value == "2",
              "--a3m override replaces job MSA depth");
      const auto rows = intValues(res.entries, "msa/rows");
      require(rows == (std::vector<int>{2, 9, 9, 9}),
              "--a3m override decoded CLI alignment rows instead of jobDir MSAs");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }

  std::printf("esmfold2_job_msa_path_test: ok\n");
  return 0;
}
