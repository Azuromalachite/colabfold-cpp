// Offline regression for standalone cf-bioemu2 --contacts acceptance across single-fold, --batch, and --server.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/bioemu2_standalone_contacts_test.cpp featurise/standalone.cpp -ldl -o /tmp/bioemu2_standalone_contacts_test && /tmp/bioemu2_standalone_contacts_test
#include "standalone_api.h"
#include <atomic>
#include <chrono>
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

// The real fold waits for the background featuriser. A clean argv alone
// cannot distinguish successful input generation from a failed contacts read.
static bool inputReady(const fs::path& dir) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  do {
    if (fs::exists(dir / "model.failed")) return false;
    if (fs::exists(dir / "model.idx")) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  } while (std::chrono::steady_clock::now() < deadline);
  return false;
}

static int singleFold(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]).rfind("--contacts", 0) == 0) return 2;
  }
  if (argc < 2 || !inputReady(argv[1])) return 1;
  return 0;
}

static int batchFold(int argc, char** argv) {
  fs::path dir;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("--contacts", 0) == 0) return 2;
    if (a.rfind("--serve=", 0) == 0) dir = a.substr(8);
  }
  bool ok = false;
  for (int i = 0; i < 10000; ++i) {
    if (fs::exists(dir / "zzzzzz.job")) return ok ? 0 : 1;
    if (fs::exists(dir / "000000.job")) {
      const std::string job = readFile(dir / "000000.job");
      ok = job.find("--contacts") == std::string::npos;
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
    const fs::path tmp = fs::temp_directory_path() / ("lf_bioemu2_contacts_test_" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{tmp};

    const fs::path ccd = tmp / "empty_ccd.cif";
    const fs::path contacts = tmp / "contacts.json";
    writeFile(ccd, "data_empty\n");
    writeFile(contacts, R"([{"token1":{"asym_id":"A","res_id":1},"token2":{"asym_id":"A","res_id":3},"max_distance":8.0}])");

    // A mock fold must reject failed input even with no leaked flags.
    writeFile(tmp / "model.failed", "missing contacts");
    std::string failedDir = tmp.string(), cmd = "cf-bioemu2";
    char* failedArgs[] = {cmd.data(), failedDir.data(), nullptr};
    if (singleFold(2, failedArgs) == 0) throw std::runtime_error("mock accepted failed input");
    fs::remove(tmp / "model.failed");

    // 1. Single-fold cf-bioemu2 accepts --contacts and keeps it out of fold argv.
    if (runCli("bioemu2", {"cf-bioemu2", "--sequence=AGA", "--contacts=" + contacts.string(),
                           "--out=" + (tmp / "single.pdb").string(), "--weights=" + tmp.string(),
                           "--ccd=" + ccd.string()}, singleFold) != 0)
      throw std::runtime_error("single-fold cf-bioemu2 rejected or leaked --contacts");

    // 2. --batch accepts --contacts on a line and keeps it out of the job sent to --serve.
    const fs::path batch = tmp / "jobs.txt";
    writeFile(batch, (tmp / "batch.pdb").string() + " --sequence=AGA --contacts=" + contacts.string() + "\n");
    if (runCli("bioemu2", {"cf-bioemu2", "--batch=" + batch.string(), "--weights=" + tmp.string(),
                           "--ccd=" + ccd.string()}, batchFold) != 0)
      throw std::runtime_error("batch cf-bioemu2 rejected or leaked --contacts");

    // 3. --server client accepts --contacts and keeps it out of the job handed to the server.
    const fs::path srv = tmp / "srv";
    fs::create_directories(srv);
    writeFile(srv / "port", "bioemu2\n");
    writeFile(srv / "model", "bioemu2\n");
    writeFile(srv / "pid", std::to_string(::getpid()) + "\n");
    writeFile(srv / "featurise", "--ccd=" + ccd.string() + "\n");
    std::atomic<bool> stop{false}, serverSawCleanJob{false};
    std::thread server([&] {
      while (!stop.load()) {
        for (const auto& entry : fs::directory_iterator(srv)) {
          if (entry.path().extension() == ".job") {
            const std::string text = readFile(entry.path());
            serverSawCleanJob = text.find("--contacts") == std::string::npos;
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
    const int clientRc = runCli("bioemu2", {"cf-bioemu2", "--server=" + srv.string(), "--sequence=AGA",
                                            "--contacts=" + contacts.string(), "--out=" + (tmp / "srv.pdb").string()},
                                unusedFold);
    stop = true;
    server.join();
    if (clientRc != 0 || !serverSawCleanJob.load())
      throw std::runtime_error("server-client cf-bioemu2 rejected or leaked --contacts");

    // 4. --serve still refuses --contacts as an input flag.
    if (runCli("bioemu2", {"cf-bioemu2", "--serve=" + (tmp / "srv_refuse").string(), "--contacts=" + contacts.string(),
                           "--weights=" + tmp.string(), "--ccd=" + ccd.string()}, unusedFold) == 0)
      throw std::runtime_error("--serve did not refuse --contacts");

    std::cout << "BioEmu2 standalone --contacts tests passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
