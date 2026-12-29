// Regression test for standalone --seed/--seeds mutual override across --batch and --server,
// bioemu2 --serve BIOEMU2_INPUT refusals, and empty/whitespace/bare --max-msa rejections in
// esmfold2_export.h and bioemu2_export.h.
// g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-maybe-uninitialized -Wno-missing-field-initializers -Wno-format-truncation -fsanitize=address,undefined -pthread featurise/standalone_r10_guards_test.cpp featurise/standalone.cpp -ldl -o /tmp/opencode/standalone_r10_guards_test && /tmp/opencode/standalone_r10_guards_test
#include "bioemu2_export.h"
#include "esmfold2_export.h"
#include "standalone_api.h"
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using Flags = std::vector<std::string>;

static void require(bool cond, const char* what) {
  if (!cond) throw std::runtime_error(std::string("check failed: ") + what);
}

template <class Fn>
static void expectThrows(Fn&& fn, const std::string& needle, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (msg.find(needle) == std::string::npos)
      throw std::runtime_error(std::string(label) + ": expected '" + needle + "' in '" + msg + "'");
    return;
  }
  throw std::runtime_error(std::string(label) + ": expected exception containing '" + needle + "'");
}

static void writeFile(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  require(static_cast<bool>(out), "cannot open file for writing");
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
  require(static_cast<bool>(out), "failed writing file");
}

static std::string readAll(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  require(static_cast<bool>(in), "cannot open file for reading");
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

static int runCli(const char* port, Flags args, int (*fold)(int, char**)) {
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);
  return lf::standalone::main(port, static_cast<int>(args.size()), argv.data(), fold);
}

static int noopFold(int, char**) { return 0; }

static std::atomic<int> gBatchJobsSeen{0};
static std::string gLastBatchJobText;
static std::string gLastPreparedJobJson;

struct TempDirGuard {
  fs::path orig;
  fs::path dir;
  ~TempDirGuard() {
    std::error_code ec;
    if (!orig.empty()) fs::current_path(orig, ec);
    if (!dir.empty()) fs::remove_all(dir, ec);
  }
};

static const std::string kRawCif =
    "data_pred\nloop_\n"
    "_atom_site.id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n"
    "_atom_site.label_comp_id\n_atom_site.label_atom_id\n_atom_site.type_symbol\n"
    "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
    "1 A 1 42 ALA CA C 1.0 2.0 3.0 90.0\n";
static const std::string kRawConf = R"({"token_chain_ids":["A"],"token_res_ids":[1],"pae":[[0.5]]})";

static void writePredOutputsForJob(const std::string& jobText) {
  std::istringstream in(jobText);
  std::string line, outPath;
  while (std::getline(in, line))
    if (line.compare(0, 6, "--out=") == 0) outPath = line.substr(6);
  if (outPath.empty()) return;
  const fs::path p(outPath);
  const std::string stem = p.stem().string();
  writeFile(p, kRawCif);
  writeFile(p.parent_path() / (stem + "_confidences.json"), kRawConf);
  writeFile(p.parent_path() / (stem + "_summary_confidences.json"), "{}");
}

static int mockBatchCifFold(int argc, char** argv) {
  fs::path queue;
  for (int i = 2; i < argc; ++i) {
    const std::string a(argv[i]);
    if (a.compare(0, 8, "--serve=") == 0) queue = a.substr(8);
  }
  int seen = 0;
  for (int i = 0; i < 10000; ++i) {
    if (fs::exists(queue / "zzzzzz.job")) {
      gBatchJobsSeen = seen;
      return 0;
    }
    char id[16];
    snprintf(id, sizeof id, "%06d", seen);
    const fs::path job = queue / (std::string(id) + ".job");
    if (!fs::exists(job)) {
      usleep(1000);
      continue;
    }
    gLastBatchJobText = readAll(job);
    {
      std::istringstream in(gLastBatchJobText);
      std::string dirLine;
      if (std::getline(in, dirLine) && fs::exists(fs::path(dirLine) / "job.json"))
        gLastPreparedJobJson = readAll(fs::path(dirLine) / "job.json");
    }
    writePredOutputsForJob(gLastBatchJobText);
    fs::remove(job);
    const fs::path done = queue / (std::string(id) + ".done");
    writeFile(done.string() + ".ack", "0\n");
    fs::rename(done.string() + ".ack", done);
    ++seen;
  }
  return 1;
}

template <class Fn>
static int runInFork(Fn&& fn) {
  fflush(stdout);
  fflush(stderr);
  const pid_t pid = fork();
  require(pid >= 0, "fork failed");
  if (pid == 0) {
    try {
      const int rc = fn();
      exit(rc);
    } catch (...) {
      _exit(2);
    }
  }
  int status = 0;
  require(waitpid(pid, &status, 0) == pid, "waitpid failed");
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

int main() {
  const fs::path tmp = fs::temp_directory_path() / ("standalone_r10_guards_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  require(fs::create_directories(tmp), "cannot create temp directory");
  const fs::path origCwd = fs::current_path();
  TempDirGuard tmpGuard{origCwd, tmp};
  fs::current_path(tmp);

  writeFile(tmp / "empty_ccd.cif",
            "data_ZL1\n_chem_comp.id ZL1\n_chem_comp.type NON-POLYMER\n"
            "_chem_comp_atom.comp_id ZL1\n_chem_comp_atom.atom_id C1\n"
            "_chem_comp_atom.type_symbol C\n_chem_comp_atom.charge 0\n"
            "_chem_comp_atom.pdbx_leaving_atom_flag N\n"
            "_chem_comp_atom.pdbx_model_Cartn_x_ideal 0.0\n"
            "_chem_comp_atom.pdbx_model_Cartn_y_ideal 0.0\n"
            "_chem_comp_atom.pdbx_model_Cartn_z_ideal 0.0\n");
  const std::string jobJson =
      R"({"name":"demo","dialect":"alphafold3","version":4,"modelSeeds":[1],)"
      R"("sequences":[{"protein":{"id":"X","sequence":"A"}}],"residueNumbering":{"X":[42]}})";
  const std::string ligJobJson =
      R"({"name":"lig","dialect":"alphafold3","version":4,"modelSeeds":[1],)"
      R"("sequences":[{"protein":{"id":"A","sequence":"ACDE"}},{"ligand":{"id":"B","ccdCodes":["ZL1"]}}]})";
  writeFile(tmp / "input.json", jobJson);
  writeFile(tmp / "lig_input.json", ligJobJson);
  writeFile(tmp / "input.cif",
            "data_input\n_folding_input.version 1\n_folding_input.mode json\n_folding_input.json\n;" + jobJson + "\n;\n");
  const std::string weightsFlag = "--weights=" + tmp.string();
  const std::string ccdFlag = "--ccd=" + (tmp / "empty_ccd.cif").string();

  auto runClientWithMockServer = [&](const char* port, const fs::path& srvDir, Flags clientFlags,
                                     bool writePred, int& dispatched, std::string* affinityArgsOut = nullptr) {
    std::atomic<bool> stop{false};
    dispatched = 0;
    if (affinityArgsOut) affinityArgsOut->clear();
    std::thread worker([&] {
      while (!stop) {
        for (auto& entry : fs::directory_iterator(srvDir)) {
          if (entry.path().extension() != ".job") continue;
          const std::string jobText = readAll(entry.path());
          ++dispatched;
          if (affinityArgsOut) {
            std::istringstream in(jobText);
            std::string dirLine;
            if (std::getline(in, dirLine) && fs::exists(fs::path(dirLine) / "affinity.args"))
              *affinityArgsOut = readAll(fs::path(dirLine) / "affinity.args");
          }
          if (writePred) writePredOutputsForJob(jobText);
          fs::remove(entry.path());
          fs::path done = entry.path();
          done.replace_extension(".done");
          writeFile(done.string() + ".ack", "0\n");
          fs::rename(done.string() + ".ack", done);
        }
        usleep(1000);
      }
    });
    const int rc = runCli(port, std::move(clientFlags), noopFold);
    stop = true;
    worker.join();
    return rc;
  };

  // 1. Mutually overriding --seed and --seeds in servedBatch and serverClient.
  {
    auto compactJson = [](const std::string& s) {
      std::string out;
      out.reserve(s.size());
      for (char c : s) if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
      return out;
    };

    // 1a. Batch command --seed=7 overridden by CIF line --seeds=10,20.
    writeFile(tmp / "batch_seeds.txt",
              (tmp / "b_seeds.cif").string() + " --job=" + (tmp / "input.cif").string() + " --seeds=10,20\n");
    const int rc1 = runInFork([&] {
      gBatchJobsSeen = 0;
      gLastBatchJobText.clear();
      gLastPreparedJobJson.clear();
      const int rc = runCli("af3",
                            {"cf-af3", weightsFlag, ccdFlag, "--seed=7",
                             "--batch=" + (tmp / "batch_seeds.txt").string()},
                            mockBatchCifFold);
      const bool hasSeeds = gLastBatchJobText.find("--seeds=10,20\n") != std::string::npos
                            && gLastBatchJobText.find("--seed=7\n") == std::string::npos;
      const bool jsonSeeds = compactJson(gLastPreparedJobJson).find("\"modelSeeds\":[10,20]") != std::string::npos;
      return (rc == 0 && gBatchJobsSeen == 1 && hasSeeds && jsonSeeds) ? 0 : 1;
    });
    require(rc1 == 0, "batch line --seeds must override command --seed");

    // 1b. Batch command --seeds=10,20 overridden by CIF line --seed=7.
    writeFile(tmp / "batch_seed.txt",
              (tmp / "b_seed.cif").string() + " --job=" + (tmp / "input.cif").string() + " --seed=7\n");
    const int rc2 = runInFork([&] {
      gBatchJobsSeen = 0;
      gLastBatchJobText.clear();
      gLastPreparedJobJson.clear();
      const int rc = runCli("af3",
                            {"cf-af3", weightsFlag, ccdFlag, "--seeds=10,20",
                             "--batch=" + (tmp / "batch_seed.txt").string()},
                            mockBatchCifFold);
      const bool hasSeed = gLastBatchJobText.find("--seed=7\n") != std::string::npos
                           && gLastBatchJobText.find("--seeds=10,20\n") == std::string::npos;
      const bool jsonSeed = compactJson(gLastPreparedJobJson).find("\"modelSeeds\":[7]") != std::string::npos;
      return (rc == 0 && gBatchJobsSeen == 1 && hasSeed && jsonSeed) ? 0 : 1;
    });
    require(rc2 == 0, "batch line --seed must override command --seeds");

    // 1e. Non-AF3 --batch with command --seeds and CIF line --seed must still be refused up front.
    const fs::path esmcWeights = tmp / "esmc_weights";
    fs::create_directories(esmcWeights);
    writeFile(tmp / "batch_ef2_seed.txt",
              (tmp / "b_ef2.cif").string() + " --job=" + (tmp / "input.cif").string() + " --seed=9\n");
    const int rcEf2Seeds = runInFork([&] {
      gBatchJobsSeen = 0;
      const int rc = runCli("ef2",
                            {"cf-ef2", weightsFlag, "--esmc-weights=" + esmcWeights.string(), ccdFlag,
                             "--seeds=10,20", "--batch=" + (tmp / "batch_ef2_seed.txt").string()},
                            mockBatchCifFold);
      return (rc == 1 && gBatchJobsSeen == 0) ? 0 : 1;
    });
    require(rcEf2Seeds == 0, "non-AF3 --batch must refuse command --seeds even when a CIF line sets --seed");

    // 1f. Command --seed and --seeds together on --batch must be refused even when a line overrides --seed.
    const int rcBothSeeds = runInFork([&] {
      gBatchJobsSeen = 0;
      const int rc = runCli("af3",
                            {"cf-af3", weightsFlag, ccdFlag, "--seed=7", "--seeds=10,20",
                             "--batch=" + (tmp / "batch_seed.txt").string()},
                            mockBatchCifFold);
      return (rc == 1 && gBatchJobsSeen == 0) ? 0 : 1;
    });
    require(rcBothSeeds == 0, "--batch must refuse conflicting command --seed and --seeds");

    // 1c. Server --seed overridden by client --seeds (negative control proves sentinel --seed=not_a_seed fails when kept).
    const fs::path af3SeedSrv = tmp / "af3_seed_srv";
    fs::create_directories(af3SeedSrv);
    writeFile(af3SeedSrv / "port", "af3\n");
    writeFile(af3SeedSrv / "model", "af3\n");
    writeFile(af3SeedSrv / "pid", std::to_string(getpid()) + "\n");
    writeFile(af3SeedSrv / "featurise", "--no-weights\n--family=af3\n--seed=not_a_seed\n");
    int dispatched = 0;
    const int rcNeg = runClientWithMockServer(
        "af3", af3SeedSrv,
        {"cf-af3", "--server=" + af3SeedSrv.string(), "--job=" + (tmp / "input.json").string(),
         "--out=" + (tmp / "srv_neg.pdb").string(), ccdFlag},
        false, dispatched);
    require(rcNeg == 1 && dispatched == 0, "server --seed=not_a_seed negative control must fail without client override");
    const int rc3 = runClientWithMockServer(
        "af3", af3SeedSrv,
        {"cf-af3", "--server=" + af3SeedSrv.string(), "--job=" + (tmp / "input.json").string(),
         "--seeds=10,20", "--out=" + (tmp / "srv_seeds.pdb").string(), ccdFlag},
        false, dispatched);
    require(rc3 == 0 && dispatched == 1, "serverClient --seeds must override server --seed");

    // 1d. Server --seeds stripped from featurise args (verified via affinity.args) when client passes --seed or --seeds.
    const fs::path af3SeedsSrv = tmp / "af3_seeds_srv";
    fs::create_directories(af3SeedsSrv);
    writeFile(af3SeedsSrv / "port", "af3\n");
    writeFile(af3SeedsSrv / "model", "boltz2\n");
    writeFile(af3SeedsSrv / "pid", std::to_string(getpid()) + "\n");
    writeFile(af3SeedsSrv / "featurise", "--no-weights\n--family=boltz2\n--seeds=not_a_seed\n");
    std::string affArgs;
    const int rcKeep = runClientWithMockServer(
        "af3", af3SeedsSrv,
        {"cf-af3", "--server=" + af3SeedsSrv.string(), "--job=" + (tmp / "lig_input.json").string(),
         "--affinity=B", "--out=" + (tmp / "srv_keep_seeds.pdb").string(), ccdFlag},
        false, dispatched, &affArgs);
    require(rcKeep == 0 && dispatched == 1 && affArgs.find("--seeds=not_a_seed\n") != std::string::npos,
            "server --seeds control must retain server --seeds when client omits seed flags");
    const int rc4 = runClientWithMockServer(
        "af3", af3SeedsSrv,
        {"cf-af3", "--server=" + af3SeedsSrv.string(), "--job=" + (tmp / "lig_input.json").string(),
         "--affinity=B", "--seed=7", "--out=" + (tmp / "srv_seed_override_seeds.pdb").string(), ccdFlag},
        false, dispatched, &affArgs);
    require(rc4 == 0 && dispatched == 1 && affArgs.find("--seeds=not_a_seed\n") == std::string::npos
            && affArgs.find("--seed=7\n") != std::string::npos,
            "serverClient --seed must strip server --seeds from featurise args");
    const int rc5 = runClientWithMockServer(
        "af3", af3SeedsSrv,
        {"cf-af3", "--server=" + af3SeedsSrv.string(), "--job=" + (tmp / "lig_input.json").string(),
         "--affinity=B", "--seeds=10,20", "--out=" + (tmp / "srv_seeds_override_seeds.pdb").string(), ccdFlag},
        false, dispatched, &affArgs);
    require(rc5 == 0 && dispatched == 1 && affArgs.find("--seeds=not_a_seed\n") == std::string::npos
            && affArgs.find("--seeds=10,20\n") != std::string::npos,
            "serverClient --seeds must strip server --seeds from featurise args");
  }

  // 2. Refuse all BIOEMU2_INPUT flags on bioemu2 --serve (with positive control).
  {
    const fs::path okSrv = tmp / "bioemu_srv_ok";
    const int okRc = runCli("bioemu2", {"cf-bioemu2", weightsFlag, "--serve=" + okSrv.string()}, noopFold);
    require(okRc == 0 && fs::exists(okSrv / "pid"), "bioemu2 --serve without input flags must succeed");

    const std::vector<std::string> badFlags = {
        "--mode",
        "--mode=structure",
        "--contacts=" + (tmp / "c.json").string(),
        "--propagate-from=" + (tmp / "p.pdb").string(),
        "--lag-ns=1",
        "--propagation-steps=5",
    };
    int idx = 0;
    for (const auto& flag : badFlags) {
      const fs::path srv = tmp / ("bioemu_srv_" + std::to_string(idx++));
      const fs::path errFile = tmp / ("bioemu_srv_err_" + std::to_string(idx) + ".txt");
      const int rc = runInFork([&] {
        FILE* f = std::freopen(errFile.c_str(), "w", stderr);
        if (!f) return 2;
        const int r = runCli("bioemu2", {"cf-bioemu2", weightsFlag, "--serve=" + srv.string(), flag}, noopFold);
        fflush(stderr);
        return r;
      });
      const std::string err = readAll(errFile);
      require(rc == 1 && !fs::exists(srv) && err.find("--serve takes no input") != std::string::npos,
              ("bioemu2 --serve must refuse " + flag).c_str());
    }
  }

  // 3. Reject empty, whitespace (including \v and \f), bare, and out-of-range --max-msa in esmfold2_export.h and bioemu2_export.h.
  {
    // Positive controls: omitted, small, and INT_MAX --max-msa succeed.
    (void)lf::exportEsmfold2(lf::Args({"out", "--sequence=ACDE"}));
    (void)lf::exportEsmfold2(lf::Args({"out", "--sequence=ACDE", "--max-msa=4"}));
    (void)lf::exportEsmfold2(lf::Args({"out", "--sequence=ACDE", "--max-msa=2147483647"}));
    (void)lf::exportBioemu2(lf::Args({"out", "--sequence=ACDE"}));
    (void)lf::exportBioemu2(lf::Args({"out", "--sequence=ACDE", "--max-msa=4"}));
    (void)lf::exportBioemu2(lf::Args({"out", "--sequence=ACDE", "--max-msa=2147483647"}));

    for (const char* bad : {"--max-msa=", "--max-msa=   ", "--max-msa=\v", "--max-msa=\f", "--max-msa",
                            "--max-msa=0", "--max-msa=-1", "--max-msa=1.5", "--max-msa=2147483648"}) {
      expectThrows([&] { (void)lf::exportEsmfold2(lf::Args({"out", "--sequence=ACDE", bad})); },
                   "ESMFold2 Max MSA", bad);
      expectThrows([&] { (void)lf::exportBioemu2(lf::Args({"out", "--sequence=ACDE", bad})); },
                   "BioEmu2 Max MSA", bad);
    }
  }

  std::printf("standalone_r10_guards_test: ok\n");
  return 0;
}
