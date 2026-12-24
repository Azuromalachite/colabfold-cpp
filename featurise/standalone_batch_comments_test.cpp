// CPU-only. Link with standalone.cpp and -pthread.
#include "standalone_api.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static bool started;
static int batchFold(int argc, char** argv) {
  started = true;
  fs::path dir;
  for (int i = 2; i < argc; ++i)
    if (std::string(argv[i]).find("--serve=") == 0) dir = argv[i] + 8;
  bool ok = false;
  for (int i = 0; i < 10000; ++i) {
    if (fs::exists(dir / "zzzzzz.job")) return ok ? 0 : 1;
    if (fs::exists(dir / "000000.job")) {
      std::ifstream file(dir / "000000.job");
      std::string job((std::istreambuf_iterator<char>(file)), {});
      ok = job.find("/# single quote\n") != std::string::npos &&
           job.find("/# double quote\n") != std::string::npos &&
           job.find("\n--samples=1\n") != std::string::npos;
      fs::remove(dir / "000000.job");
      std::ofstream(dir / "000000.done") << "0\n";
    }
    usleep(1000);
  }
  return 1;
}

int main() {
  const auto tmp = fs::temp_directory_path() / ("batch_comments_" + std::to_string(getpid()));
  if (!fs::create_directory(tmp)) return 1;
  std::ofstream(tmp / "empty.cif") << "data_empty\n";
  auto run = [&](const char* lines) {
    std::ofstream(tmp / "batch") << lines;
    std::vector<std::string> flags = {"cf-af3", "--weights=" + tmp.string(), "--ccd=" + (tmp / "empty.cif").string(),
                                      "--batch=" + (tmp / "batch").string()};
    std::vector<char*> argv;
    for (auto& f : flags) argv.push_back(f.data());
    return lf::standalone::main("af3", (int)argv.size(), argv.data(), batchFold);
  };
  const bool refused = run("out.pdb --sequence='AG # still inside the argument\n") == 1 && !started;
  const int good = run(" \t# don't start a job\r\n"
                       "out.pdb --sequence=AG --smiles=C#N --frames='# single quote' --motif=\"# double quote\" "
                       "--samples=1\t# don't change this\r\n");
  fs::remove_all(tmp);
  if (!refused || good != 0) return 1;
  std::cout << "Batch comments and quoted arguments passed\n";
}
