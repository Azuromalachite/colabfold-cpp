// Regression test: af2-featurise refuses cyclicChains instead of dropping it in silence (sibling of #373).
// g++ -std=c++17 -O1 -g -ffp-contract=off -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/af2_cyclic_chains_test.cpp -ldl -o /tmp/af2_cyclic_chains_test && /tmp/af2_cyclic_chains_test
#include "af2_export.h"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;

static void writeFile(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  out << s;
}

static bool throwsCyclic(const std::function<void()>& fn) {
  try { fn(); }
  catch (const std::runtime_error& e) {
    return std::string(e.what()).find("cyclicChains") != std::string::npos;
  }
  return false;
}

int main() {
  const fs::path tmp = fs::temp_directory_path() / ("af2_cyc_test_" + std::to_string(getpid()));
  fs::create_directories(tmp / "w");
  writeFile(tmp / "w/model.idx", "");
  writeFile(tmp / "w/model.bin", "");

  auto runJob = [&](const std::string& json) {
    const fs::path jf = tmp / "job.json";
    writeFile(jf, json);
    lf::Args a({(tmp / "out").string(), "--weights=" + (tmp / "w").string(), "--job=" + jf.string()});
    (void)lf::exportAf2(a);
  };

  // Positive controls: omitted and empty cyclicChains succeed.
  runJob(R"({"name":"ok1","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDEF"}}]})");
  runJob(R"({"name":"ok2","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDEF"}}],"cyclicChains":[]})");

  // Negative cases: non-empty list and wrong types must throw mentioning cyclicChains.
  assert(throwsCyclic([&] { runJob(R"({"name":"c1","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDEF"}}],"cyclicChains":["A"]})"); }));
  assert(throwsCyclic([&] { runJob(R"({"name":"c2","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDEF"}}],"cyclicChains":"A"})"); }));
  assert(throwsCyclic([&] { runJob(R"({"name":"c3","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDEF"}}],"cyclicChains":1})"); }));

  fs::remove_all(tmp);
  std::printf("af2_cyclic_chains_test: ok\n");
  return 0;
}
