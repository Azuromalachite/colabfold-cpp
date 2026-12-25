// CPU-only. Link with standalone.cpp and -pthread -ldl.
// c++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -pthread featurise/standalone_serve_batch_guards_test.cpp featurise/standalone.cpp -ldl -o /tmp/standalone_serve_batch_guards_test && /tmp/standalone_serve_batch_guards_test
#include "standalone_api.h"
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using Flags = std::vector<std::string>;

static void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

static void writeFile(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  check(static_cast<bool>(out), "cannot open file for writing");
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
  check(static_cast<bool>(out), "failed writing file");
}

static std::string readAll(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  check(static_cast<bool>(in), "cannot open file for reading");
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

static int runCli(const char* port, Flags args, int (*fold)(int, char**)) {
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);
  return lf::standalone::main(port, static_cast<int>(args.size()), argv.data(), fold);
}

static int noopFold(int, char**) { return 0; }

static std::atomic<bool> gBatchStarted{false};
static std::atomic<int> gBatchJobsSeen{0};

static int mockBatchFold(int argc, char** argv) {
  gBatchStarted = true;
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
    fs::remove(job);
    const fs::path done = queue / (std::string(id) + ".done");
    writeFile(done.string() + ".ack", "0\n");
    fs::rename(done.string() + ".ack", done);
    ++seen;
  }
  return 1;
}

int main() {
  const fs::path tmp = fs::temp_directory_path() / ("standalone_serve_batch_guards_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  check(fs::create_directories(tmp), "cannot create temp directory");
  const fs::path origCwd = fs::current_path();
  fs::current_path(tmp);

  int failures = 0;

  writeFile(tmp / "empty_ccd.cif", "data_empty\n");
  const std::string jobJson =
      R"({"name":"demo","dialect":"alphafold3","version":4,"modelSeeds":[1],)"
      R"("sequences":[{"protein":{"id":"X","sequence":"A"}}],"residueNumbering":{"X":[42]}})";
  writeFile(tmp / "input.json", jobJson);
  writeFile(tmp / "input.cif",
            "data_input\n_folding_input.version 1\n_folding_input.mode json\n_folding_input.json\n;" + jobJson + "\n;\n");

  const std::string rawCif =
      "data_pred\nloop_\n"
      "_atom_site.id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n"
      "_atom_site.label_comp_id\n_atom_site.label_atom_id\n_atom_site.type_symbol\n"
      "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
      "1 A 1 42 ALA CA C 1.0 2.0 3.0 90.0\n";
  const std::string rawConf = R"({"token_chain_ids":["A"],"token_res_ids":[1],"pae":[[0.5]]})";

  // Helper: run a --server client while a mock background thread acknowledges any dispatched job.
  auto runClientWithMockServer = [&](const char* port, const fs::path& srvDir, Flags clientFlags,
                                     bool writePredOutputs, int& jobsDispatched) {
    std::atomic<bool> stop{false};
    jobsDispatched = 0;
    std::thread worker([&] {
      while (!stop) {
        for (auto& entry : fs::directory_iterator(srvDir)) {
          if (entry.path().extension() != ".job") continue;
          const std::string jobText = readAll(entry.path());
          ++jobsDispatched;
          if (writePredOutputs) {
            std::istringstream in(jobText);
            std::string line, outPath;
            while (std::getline(in, line))
              if (line.compare(0, 6, "--out=") == 0) outPath = line.substr(6);
            if (!outPath.empty()) {
              const fs::path p(outPath);
              const std::string stem = p.stem().string();
              writeFile(p, rawCif);
              writeFile(p.parent_path() / (stem + "_confidences.json"), rawConf);
              writeFile(p.parent_path() / (stem + "_summary_confidences.json"), "{}");
            }
          }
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

  // --- 1. Server-level --embeddings-only refuses CIF and --prepared jobs before dispatch ---
  try {
    const fs::path af3Srv = tmp / "af3_srv";
    check(runCli("af3", {"cf-af3", "--weights=" + tmp.string(), "--serve=" + af3Srv.string(), "--embeddings-only"},
                 noopFold) == 0,
          "af3 --serve --embeddings-only failed");

    const fs::path stalePred = tmp / "stale_pred.cif";
    writeFile(stalePred, "STALE_SENTINEL\n");
    int dispatched = 0;
    int rc = runClientWithMockServer("af3", af3Srv,
                                     {"cf-af3", "--server=" + af3Srv.string(), "--job=" + (tmp / "input.cif").string(),
                                      "--out=" + stalePred.string(), "--ccd=" + (tmp / "empty_ccd.cif").string()},
                                     false, dispatched);
    check(rc == 1 && dispatched == 0, "CIF --job was not refused before dispatch on --embeddings-only AF3 server");
    check(readAll(stalePred) == "STALE_SENTINEL\n", "stale pred.cif was modified on refused CIF --job");

    const fs::path prepOut = tmp / "prep.cif";
    rc = runClientWithMockServer("af3", af3Srv,
                                 {"cf-af3", "--server=" + af3Srv.string(), "--job=" + (tmp / "input.json").string(),
                                  "--prepared=" + prepOut.string(), "--out=" + stalePred.string(),
                                  "--ccd=" + (tmp / "empty_ccd.cif").string()},
                                 false, dispatched);
    check(rc == 1 && dispatched == 0 && !fs::exists(prepOut),
          "--prepared JSON --job was not refused before dispatch on --embeddings-only AF3 server");

    // Non-CIF jobs on an --embeddings-only server still work normally.
    rc = runClientWithMockServer("af3", af3Srv,
                                 {"cf-af3", "--server=" + af3Srv.string(), "--sequence=AG",
                                  "--out=" + (tmp / "emb.pdb").string(), "--ccd=" + (tmp / "empty_ccd.cif").string()},
                                 false, dispatched);
    check(rc == 0 && dispatched == 1, "non-CIF --sequence job failed on --embeddings-only AF3 server");

    // EF2 server with --embeddings-only also refuses CIF --job before dispatch.
    const fs::path ef2Srv = tmp / "ef2_srv";
    check(runCli("ef2",
                 {"cf-ef2", "--weights=" + tmp.string(), "--esmc-weights=" + tmp.string(),
                  "--serve=" + ef2Srv.string(), "--embeddings-only"},
                 noopFold) == 0,
          "ef2 --serve --embeddings-only failed");
    rc = runClientWithMockServer("ef2", ef2Srv,
                                 {"cf-ef2", "--server=" + ef2Srv.string(), "--job=" + (tmp / "input.cif").string(),
                                  "--out=" + (tmp / "ef2_pred.cif").string(),
                                  "--ccd=" + (tmp / "empty_ccd.cif").string()},
                                 false, dispatched);
    check(rc == 1 && dispatched == 0, "CIF --job was not refused before dispatch on --embeddings-only EF2 server");

    // Reusing the same serve directory without --embeddings-only clears the flag and allows CIF --job.
    check(runCli("af3", {"cf-af3", "--weights=" + tmp.string(), "--serve=" + af3Srv.string()}, noopFold) == 0,
          "af3 --serve restart without --embeddings-only failed");
    const fs::path normalPred = tmp / "normal_pred.cif";
    rc = runClientWithMockServer("af3", af3Srv,
                                 {"cf-af3", "--server=" + af3Srv.string(), "--job=" + (tmp / "input.cif").string(),
                                  "--out=" + normalPred.string(), "--ccd=" + (tmp / "empty_ccd.cif").string()},
                                 true, dispatched);
    check(rc == 0 && dispatched == 1, "CIF --job failed after restarting server without --embeddings-only");
    check(readAll(normalPred).find("42") != std::string::npos, "normal CIF --job output was not finalized");
  } catch (const std::exception& e) {
    std::cerr << "FAIL [serve-embeddings-only]: " << e.what() << '\n';
    ++failures;
  }

  // --- 2. Batch duplicate --frames=<dir> conflict detection ---
  try {
    auto runBatch = [&](const std::string& lines) {
      gBatchStarted = false;
      gBatchJobsSeen = 0;
      writeFile(tmp / "batch.txt", lines);
      return runCli("af3",
                    {"cf-af3", "--weights=" + tmp.string(), "--ccd=" + (tmp / "empty_ccd.cif").string(),
                     "--batch=" + (tmp / "batch.txt").string()},
                    mockBatchFold);
    };

    // Exact duplicate relative --frames directory.
    check(runBatch("a.pdb --sequence=AG --frames=fdir\n"
                   "b.pdb --sequence=AG --frames=fdir\n") == 1 &&
              !gBatchStarted,
          "duplicate relative --frames directory was not refused");

    // Equivalent path with ./ and trailing slash on a non-existent directory.
    check(runBatch("a.pdb --sequence=AG --frames=fdir_nosuch\n"
                   "b.pdb --sequence=AG --frames=./fdir_nosuch/\n") == 1 &&
              !gBatchStarted,
          "equivalent --frames path with ./ and trailing slash was not refused");

    // Equivalent path with parent-directory traversal.
    check(runBatch("a.pdb --sequence=AG --frames=fdir_dotdot\n"
                   "b.pdb --sequence=AG --frames=sub/../fdir_dotdot\n") == 1 &&
              !gBatchStarted,
          "equivalent --frames path with .. was not refused");

    // Symlink aliasing an existing --frames directory.
    fs::create_directory(tmp / "real_frames");
    fs::create_symlink(tmp / "real_frames", tmp / "link_frames");
    check(runBatch("a.pdb --sequence=AG --frames=real_frames\n"
                   "b.pdb --sequence=AG --frames=link_frames\n") == 1 &&
              !gBatchStarted,
          "symlink-aliased --frames directory was not refused");

    // Distinct --frames directories (and lines without --frames) succeed.
    check(runBatch("a.pdb --sequence=AG --frames=frames_1\n"
                   "b.pdb --sequence=AG --frames=frames_2\n"
                   "c.pdb --sequence=AG\n") == 0 &&
              gBatchStarted && gBatchJobsSeen == 3,
          "distinct --frames directories in batch failed");
  } catch (const std::exception& e) {
    std::cerr << "FAIL [batch-frames-conflict]: " << e.what() << '\n';
    ++failures;
  }

  fs::current_path(origCwd);
  fs::remove_all(tmp);
  if (failures != 0) return 1;
  std::cout << "Standalone serve --embeddings-only and batch --frames guards passed\n";
  return 0;
}
