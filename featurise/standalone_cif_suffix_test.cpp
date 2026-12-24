// Link with standalone.cpp. Exercise the writer's suffix check and the CLI's post-fold publication.
#include "chem.h"
#include "folding_output.h"
#include "standalone_api.h"
#include "standalone.h"
#include <iostream>

static bool called = false;
static int fold(int argc, char** argv) {
  using namespace lf::input;
  called = true;
  while (!lf::standalone::FEATURISED) usleep(1000);
  const fs::path out = lf::Args(std::vector<std::string>(argv + 2, argv + argc)).option("out");
  if (!cifPath(out.string()) || fs::exists(fs::path(argv[1]) / "model.failed")) return 1;
  const float score = 90;
  writeCif(out.string(), {1, 2, 3}, &score, {{0, "A", "ALA", "CA", "C", "ALA", 42, ' ', false}});
  write(out.parent_path() / "fold_confidences.json", R"({"token_chain_ids":["A"],"token_res_ids":[1],"pae":[[0]]})");
  write(out.parent_path() / "fold_summary_confidences.json", "{}");
  return 0;
}

int main() {
  using namespace lf::input;
  try {
    const auto dir = fs::temp_directory_path() / ("cif_suffix_" + std::to_string(getpid()));
    if (!fs::create_directory(dir)) throw std::runtime_error("Cannot create test directory");
    const std::string job = R"({"name":"test","dialect":"alphafold3","version":4,"modelSeeds":[1],
        "sequences":[{"protein":{"id":"X","sequence":"A"}}],"residueNumbering":{"X":[42]}})";
    write(dir / "input.cif", serialize({{"folding_input", {{"version", {"1"}}, {"mode", {"json"}}, {"json", {job}}}}}));
    write(dir / "ccd.cif", "data_empty\n");
    auto run = [&](const char* name) {
      std::vector<std::string> args{"cf-af3", "--job=" + (dir / "input.cif").string(), "--out=" + (dir / name).string(),
          "--prepared=" + (dir / "prepared.cif").string(), "--weights=" + dir.string(), "--ccd=" + (dir / "ccd.cif").string()};
      std::vector<char*> argv;
      for (auto& a : args) argv.push_back(a.data());
      argv.push_back(nullptr);
      return lf::standalone::main("af3", (int)args.size(), argv.data(), fold);
    };
    if (run("fold.CIF") == 0 || called || fs::exists(dir / "prepared.cif"))
      throw std::runtime_error("Uppercase output suffix reached preparation or folding");
    if (run("fold.cif") != 0 || !called || at(cif(read(dir / "fold.cif")).at("atom_site"), "label_asym_id", 0) != "X" ||
        json(read(dir / "fold_confidences.json")).get("token_res_ids")->a.at(0).n != 42)
      throw std::runtime_error("Lowercase output was not finalized");
    fs::remove_all(dir);
    std::cout << "Standalone CIF suffix checks passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
