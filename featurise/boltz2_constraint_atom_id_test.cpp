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

#if LF_PHYS_GUIDE
// The longer name comes first. Decoding four model characters would match
// the wrong slot for A123 and miss A1234 altogether.
static void checkBondNames(bool oneToken) {
  Batch b;
  const int ligand = oneToken ? 1 : 2;
  b.dense = 2;
  b.tokens = ligand + 3;
  b.asymId.assign(ligand, 27);
  b.asymId.insert(b.asymId.end(), {28, 28, 29});
  b.residueIndex.assign(ligand, 3);
  b.residueIndex.insert(b.residueIndex.end(), {1, 1, 2});
  b.modifiedSpans.push_back({0, ligand, "MOD", 0, {{"A1234"}, {"A123"}}, {}, oneToken});
  b.ligandSpans.push_back({ligand, 2, "LIG", {}, {"A1234", "A123"}});
  b.refMask.assign(b.tokens * b.dense, 0);
  b.refAtomNameChars.assign(b.refMask.size() * 4, 0);
  auto put = [&](int slot, const std::string& name) {
    b.refMask[slot] = 1;
    writeAtomName(b.refAtomNameChars, slot, name, 6, false);
  };
  const int shortSlot = oneToken ? 1 : b.dense, first = ligand * b.dense;
  put(0, "A1234"); put(shortSlot, "A123");
  put(first, "A1234"); put(first + b.dense, "A123");
  const int last = (b.tokens - 1) * b.dense;
  put(last, "C1"); put(last + 1, "C1");
  b.refMask[last] = 0;

  Af3Export out;
  out.chainIds.resize(29);
  out.chainIds[26] = "AA"; out.chainIds[27] = "AB"; out.chainIds[28] = "AC";
  const BondEnd a4{26, 3, true, "A123"}, a5{26, 3, true, "A1234"};
  const BondEnd b4{27, 1, true, "A123"}, b5{27, 1, true, "A1234"};
  const BondEnd ordinary{28, 2, true, "C1"};
  interchainBondPairs(b, {{a4, b5}, {a5, b4}, {ordinary, a5}, {a4, a5}}, out);
  const std::vector<float> expected{(float)shortSlot, (float)first, 0, (float)(first + b.dense),
                                    (float)(last + 1), 0};
  if (b.connectedPairs != expected || !out.said.empty()) throw std::runtime_error("wrong bond slots");

  b.refMask[shortSlot] = 0;
  interchainBondPairs(b, {{a4, b5}}, out);
  if (!b.connectedPairs.empty() || out.said.size() != 1 ||
      out.said[0].find("AA/3/A123") == std::string::npos || out.said[0].find("AB/1/A1234") == std::string::npos)
    throw std::runtime_error("missing bond endpoint was not reported");
}
#endif

int main(int argc, char** argv) try {
#if LF_PHYS_GUIDE
  checkBondNames(true);
  checkBondNames(false);
#endif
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
