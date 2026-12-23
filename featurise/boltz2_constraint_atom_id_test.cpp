// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/boltz2_constraint_atom_id_test.cpp -ldl -o /tmp/boltz2_atom_id
// /tmp/boltz2_atom_id [path/to/baseline/featurise]   (optional byte comparison with the unmodified CLI)
#include "af3_export.h"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace lf;

template<class T> std::vector<T> values(const Entries& entries, const std::string& name) {
  for (const auto& entry : entries.list) if (entry.name == name) {
    std::vector<T> out(entry.size());
    if (!out.empty()) std::memcpy(out.data(), entry.data(), out.size() * sizeof(T));
    return out;
  }
  throw std::runtime_error("missing " + name);
}

int main(int argc, char** argv) try {
  char dir[] = "/tmp/boltz2-atom-id-XXXXXX";
  if (!mkdtemp(dir)) throw std::runtime_error("cannot create temporary directory");
  struct Cleanup { std::string path; ~Cleanup() { std::filesystem::remove_all(path); } } cleanup{dir};
  const std::string root = dir, job = root + "/job.json";
  const Args args({"--family=boltz2", "--no-weights", "--seed=7", "--job=" + job});
  auto run = [&](const std::string& cl, const std::string& c, bool carbonFirst, const std::string& target) {
    const auto chlorine = cl + " Cl 1.78 0 0\\n", carbon = c + " C 0 0 0\\n";
    std::ofstream(job) << R"({"name":"atom","dialect":"alphafold3","version":4,"modelSeeds":[7],)"
                         R"("sequences":[{"protein":{"id":"A","sequence":"GG"}},{"ligand":{"id":"L","ccdCodes":["TST"]}}],)"
                         R"("userCCD":"data_TST\n_chem_comp.id TST\n_chem_comp.type NON-POLYMER\nloop_\n)"
                         R"(_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n)"
                         R"(_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n)"
                       << (carbonFirst ? carbon + chlorine : chlorine + carbon)
                       << R"(","constraints":[{"contact":{"token1":["A",2],"token2":["L",1,")" << target
                       << R"("],"maxDistance":7}}]})";
    return exportAf3(args);
  };
  auto check = [&](const std::string& cl, const std::string& c, bool carbonFirst, const std::string& target, int z) {
    const auto out = run(cl, c, carbonFirst, target);
    const auto elements = values<int>(out.entries, "batch.refElement");
    const auto classes = values<float>(out.entries, "batch.contactConditioning");
    const auto thresholds = values<float>(out.entries, "batch.contactThreshold");
    assert(out.tokens == 4);
    // Identify the requested atom independently of both its order and the model's four-character encoding.
    for (int t : {2, 3}) {
      const int element = elements.at(t * DENSE);
      assert(element == ((t == 2) == carbonFirst ? 6 : 17));
      for (int pair : {1 * out.tokens + t, t * out.tokens + 1}) {
        if (classes.at(pair) != (element == z ? CC_CONTACT : CC_UNSELECTED) ||
            thresholds.at(pair) != (element == z ? 7.f : 0.f))
          throw std::runtime_error("wrong contact for " + target + " at Z=" + std::to_string(element));
      }
    }
    return out;
  };
  const auto upper = check("CL1", "C1", false, "C1", 6);
  if (argc == 2) {
    std::string command = ccdQuote(argv[1]) + " af3-featurise " + root + "/before";
    for (const auto& arg : args.list) command += " " + ccdQuote(arg);
    if (std::system(command.c_str())) throw std::runtime_error("baseline featurisation failed");
    upper.entries.write(root + "/after");
    for (std::string file : {"model.idx", "model.bin"})
      if (readFile(root + "/before/" + file) != readFile(root + "/after/" + file))
        throw std::runtime_error("uppercase CCD changed " + file);
  }
  for (bool carbonFirst : {false, true}) {
    check("Cl1", "C1", carbonFirst, "C1", 6);
    check("Cl1", "C1", carbonFirst, "Cl1", 17);
    check("C100A", "C100", carbonFirst, "C100", 6);
    check("C100A", "C100", carbonFirst, "C100A", 17);
  }
  bool ambiguous = false;
  try { run("C1", "C1", false, "C1"); }
  catch (const std::runtime_error& e) {
    const std::string message = e.what();
    ambiguous = message.find("ambiguous") != std::string::npos && message.find("C1") != std::string::npos;
  }
  assert(ambiguous);
  std::cout << "Boltz-2 ligand atom ID constraints passed\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
