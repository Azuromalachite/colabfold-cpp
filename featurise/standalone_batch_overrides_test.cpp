// CPU-only. Link with standalone.cpp and -pthread. Inspect each job before acknowledging it.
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

static bool started;
static int batchFold(int argc, char** argv) {
  started = true;
  const Args server(Flags(argv + 2, argv + argc));
  const std::string queue = server.option("serve") + "/";
  int seen = 0;
  for (int i = 0; i < 10000; ++i) {
    if (fs::exists(queue + "zzzzzz.job")) return seen == 2 ? 0 : 1;
    const std::string base = queue + "00000" + std::to_string(seen);
    if (!fs::exists(base + ".job")) { usleep(1000); continue; }
    std::istringstream job(readFile(base + ".job"));
    std::string dir;
    std::getline(job, dir);
    if (server.option("family") == "boltz2") {
      const std::string binder = seen ? "C" : "B";
      const std::string record = readFile(dir + "/affinity.args");
      check(job.str().find("\n--affinity=" + binder + "\n") != std::string::npos, "wrong job binder");
      check(record.find("--affinity=") == record.rfind("--affinity="), "multiple recorded binders");
      standalone::affinityFeaturise(dir, "", binder);
    } else {
      const std::string idx = readFile(dir + "/model.idx");
      check(idx.find(seen ? "m meta/dropout_seed 12\n" : "m meta/dropout_seed 11\n") != std::string::npos, "wrong dropout seed");
      check(idx.find("m meta/templates 1\n") != std::string::npos, "expected one template");
      // The first CA's x coordinate identifies the actual template in the atom37 array.
      const std::string key = "t t/positions ";
      check(idx.find(key) != std::string::npos, "missing template positions");
      const auto offset = std::stoul(idx.substr(idx.find(key) + key.size()));
      std::ifstream bin(dir + "/model.bin", std::ios::binary);
      float x = 0;
      bin.seekg((offset + 3) * sizeof(float)).read(reinterpret_cast<char*>(&x), sizeof x);
      check(bin && x == (seen ? 6 : 5), "wrong template");
    }
    writeText(base + ".ack", "0\n");
    fs::rename(base + ".ack", base + ".done");
    ++seen;
  }
  return 1;
}

int main() {
  const auto tmp = fs::temp_directory_path() / ("batch_overrides_" + std::to_string(getpid()));
  if (!fs::create_directory(tmp)) return 1;
  const auto cwd = fs::current_path();
  fs::current_path(tmp);
  writeText("empty.cif", "data_empty\n");
  writeText("model.idx", "m meta/multimer 0\n");
  standalone::AF2_DROPOUT = true;
  auto run = [](const char* port, Flags flags, const std::string& lines) {
    started = false;
    writeText("batch", lines);
    flags.insert(flags.begin(), {"cf", "--weights=.", "--ccd=empty.cif", "--batch=batch"});
    std::vector<char*> argv;
    for (auto& f : flags) argv.push_back(f.data());
    return standalone::main(port, (int)argv.size(), argv.data(), batchFold);
  };

  const Flags boltz = {"--model=boltz2", "--sequence=AG", "--smiles=CCO|CC(=O)[O-]", "--affinity=B"};
  check(run("af3", boltz, "a.pdb\nb.pdb --affinity=C\n") == 0, "batch affinity");
  for (std::string n : {"5", "6"})
    writeText(n + ".cif", "data_template\nloop_\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
              "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\nCA GLY A 1 " + n + " 2 3\nCA SER A 2 4 5 6\n#\n");
  const Flags af2 = {"--sequence=GS", "--use-dropout", "--seed=11", "--template=5.cif:A@0"};
  check(run("af2", af2, "a.pdb\nb.pdb --seed=12 --template=6.cif:A@0\n") == 0, "batch dropout and templates");

  // Even a line replacing the whole option must not hide a duplicate on the command.
  auto duplicates = [&](const char* port, Flags flags, std::string first, std::string second) {
    check(run(port, flags, "a.pdb " + first + " " + second + "\n") == 1 && !started, "accepted duplicate line flag");
    flags.push_back(second);
    check(run(port, flags, "a.pdb " + first + "\n") == 1 && !started, "accepted duplicate command flag");
  };
  duplicates("af3", boltz, "--affinity=B", "--affinity=C");
  duplicates("af2", af2, "--seed=11", "--seed=12");
  duplicates("af2", af2, "--template=5.cif:A@0", "--template=6.cif:A@0");
  fs::current_path(cwd);
  fs::remove_all(tmp);
  std::cout << "Batch overrides passed\n";
}
