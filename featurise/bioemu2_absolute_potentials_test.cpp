// Offline regression for absolutising relative --potentials paths handed to resident BioEmu2 servers.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/bioemu2_absolute_potentials_test.cpp featurise/standalone.cpp -ldl -o /tmp/bioemu2_absolute_potentials_test && /tmp/bioemu2_absolute_potentials_test
#include "standalone_api.h"
#include <atomic>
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

static void writeFile(const fs::path& p, const std::string& text) {
  std::ofstream out(p, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + p.string());
  out << text;
}

static std::string readFile(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

static int runCli(const char* port, std::vector<std::string> args, int (*fold)(int, char**)) {
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);
  return lf::standalone::main(port, (int)args.size(), argv.data(), fold);
}

static std::string EXPECTED_POTENTIALS;

static int batchFold(int argc, char** argv) {
  fs::path dir;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("--serve=", 0) == 0) dir = a.substr(8);
  }
  bool ok = false;
  for (int i = 0; i < 10000; ++i) {
    if (fs::exists(dir / "zzzzzz.job")) return ok ? 0 : 1;
    if (fs::exists(dir / "000000.job")) {
      const std::string job = readFile(dir / "000000.job");
      ok = job.find("\n--potentials=" + EXPECTED_POTENTIALS + "\n") != std::string::npos;
      fs::remove(dir / "000000.job");
      writeFile(dir / "000000.done", "0\n");
    }
    usleep(1000);
  }
  return 1;
}

static int unusedFold(int, char**) { return 0; }

int main() {
  try {
    const fs::path origCwd = fs::current_path();
    const fs::path tmp = fs::temp_directory_path() / ("lf_bioemu2_potentials_test_" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    const fs::path work = tmp / "client_cwd";
    const fs::path srv = tmp / "server_dir";
    fs::create_directories(work);
    fs::create_directories(srv);
    struct Cleanup {
      fs::path cwd, p;
      ~Cleanup() {
        std::error_code ec;
        fs::current_path(cwd, ec);
        fs::remove_all(p, ec);
      }
    } cleanup{origCwd, tmp};

    const fs::path ccd = tmp / "empty_ccd.cif";
    const fs::path yaml = work / "custom.yaml";
    writeFile(ccd, "data_empty\n");
    writeFile(yaml, "potentials:\n  - _target_: BondLengthPotential\n    sigma_tolerance: 0.2\n");
    EXPECTED_POTENTIALS = yaml.string();

    fs::current_path(work);

    // 1. --batch line with relative --potentials=custom.yaml writes an absolute path to 000000.job.
    const fs::path batch = work / "jobs.txt";
    writeFile(batch, "batch.pdb --sequence=AG --potentials=custom.yaml\n");
    if (runCli("bioemu2", {"cf-bioemu2", "--batch=" + batch.string(), "--weights=" + tmp.string(),
                           "--ccd=" + ccd.string()}, batchFold) != 0)
      throw std::runtime_error("--batch did not absolutise --potentials");

    // 2. --server client with relative --potentials=custom.yaml writes an absolute path to the job file.
    writeFile(srv / "port", "bioemu2\n");
    writeFile(srv / "model", "bioemu2\n");
    writeFile(srv / "pid", std::to_string(::getpid()) + "\n");
    writeFile(srv / "featurise", "--ccd=" + ccd.string() + "\n");
    std::atomic<bool> stop{false}, sawAbs{false};
    std::string captured;
    std::thread server([&] {
      while (!stop.load()) {
        for (const auto& entry : fs::directory_iterator(srv)) {
          if (entry.path().extension() == ".job") {
            captured = readFile(entry.path());
            sawAbs = captured.find("\n--potentials=" + EXPECTED_POTENTIALS + "\n") != std::string::npos;
            fs::path done = entry.path();
            done.replace_extension(".done");
            fs::remove(entry.path());
            writeFile(done, "0\n");
            return;
          }
        }
        usleep(1000);
      }
    });
    const int clientRc = runCli("bioemu2", {"cf-bioemu2", "--server=" + srv.string(), "--sequence=AG",
                                            "--potentials=custom.yaml", "--out=srv.pdb"}, unusedFold);
    stop = true;
    server.join();
    if (clientRc != 0 || !sawAbs.load())
      throw std::runtime_error("--server client did not absolutise --potentials (got: " + captured + ")");

    std::cout << "BioEmu2 absolute --potentials tests passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
