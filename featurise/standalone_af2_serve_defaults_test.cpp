// CPU-only. Link with standalone.cpp and -pthread. Use the real service record and client exporter.
#include "standalone.h"
#include "standalone_api.h"
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
using namespace lf;
using Flags = std::vector<std::string>;

static void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

static Flags startup;
static int run(Flags flags) {
  flags.insert(flags.begin(), "cf-af2");
  std::vector<char*> argv;
  for (auto& f : flags) argv.push_back(f.data());
  return standalone::main("af2", (int)argv.size(), argv.data(), [](int argc, char** argv) {
    startup.assign(argv + 2, argv + argc);
    return 0;
  });
}

int main() {
  const auto tmp = fs::temp_directory_path() / ("serve_defaults_" + std::to_string(getpid()));
  if (!fs::create_directory(tmp)) return 1;
  const std::string dir = (tmp / "server").string(), weights = "--weights=" + tmp.string();
  const std::string a3m = (tmp / "rows.a3m").string(), templ = (tmp / "template.cif").string();
  // Enough distinct rows to hit both limits, even at 512 + 5120.
  const std::string aa = "ACDEFGHIKLMNPQRSTVWY";
  std::ofstream rows(a3m);
  for (int i = 0; i < 5633; ++i)
    rows << '>' << i << '\n' << aa[i / 400] << aa[i / 20 % 20] << aa[i % 20] << '\n';
  rows.close();
  writeText(templ, "data_t\nloop_\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
            "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "CA ALA A 1 1 2 3\nCA ALA A 2 4 5 6\nCA ALA A 3 7 8 9\n#\n");

  auto client = [&](Flags flags, int msa, int extra, int passes) {
    std::atomic<bool> stop{false};
    std::string idx;
    std::thread server([&] {
      while (!stop) {
        for (auto& entry : fs::directory_iterator(dir)) if (entry.path().extension() == ".job") {
          std::string input;
          std::getline(std::ifstream(entry.path()), input);
          idx = readFile(input + "/model.idx");
          fs::remove(entry.path());
          auto done = entry.path();
          done.replace_extension(".done");
          writeText(done.string() + ".ack", "0\n");
          fs::rename(done.string() + ".ack", done);
          return;
        }
        usleep(1000);
      }
    });
    flags.insert(flags.end(), {"--server=" + dir, "--sequence=AAA", "--a3m=" + a3m});
    int rc = run(flags);
    stop = true;
    server.join();
    check(rc == 0, "client failed");
    auto has = [&](std::string key, int n) { return idx.find("m meta/" + key + " " + std::to_string(n) + "\n") != std::string::npos; };
    check(has("msa_rows", msa) && has("extra_rows", extra) && has("passes", passes), "wrong client feature depths or passes");
  };

  for (const char* bad : {"--max-msa=128", "--max-extra=128"}) {
    check(run({weights, "--serve=" + dir, bad}) == 1 && !fs::exists(dir + "/pid"), "accepted explicit server input");
    check(run({weights, "--serve=" + dir, "--defaults", bad}) == 1 && !fs::exists(dir + "/pid"), "accepted explicit server input");
  }
  for (std::string model : {"model_1_ptm", "model_2_ptm", "model_1_multimer_v3"}) {
    const bool multi = model == "model_1_multimer_v3";
    writeText((tmp / "model.idx").string(), multi ? "m meta/multimer 1\n" : "m meta/multimer 0\n");
    check(run({weights, "--serve=" + dir, "--model=" + model, "--defaults"}) == 0, "server refused defaults");
    const Args fold(startup);
    check(fold.option("recycles") == (multi ? "20" : "3") && fold.option("tolerance") == (multi ? "0.5" : ""), "fold settings");
    check(!fold.has("defaults") && fold.option("max-msa").empty() && fold.option("max-extra").empty(), "feature flags reached fold");
    client({}, multi ? 508 : 512, multi ? 2048 : 5120, multi ? 21 : 4);
    if (!multi) client({"--template=" + templ + ":A@0"}, 508, 5120, 4);
    Flags overrides = {"--max-msa=128", "--max-extra=16", "--recycles=1"};
    if (!multi) overrides.push_back("--template=" + templ + ":A@0");
    client(overrides, 128, 16, 2);
  }
  fs::remove_all(tmp);
  std::cout << "AF2 server defaults and client overrides passed\n";
}
