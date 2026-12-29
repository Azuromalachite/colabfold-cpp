// c++ -std=c++17 -O2 -Wall -Wextra -pthread featurise/boltz_affinity_chain_test.cpp -o boltz_affinity_chain_test
// Both Boltz-2 passes, offline. The charged SMILES each lose their charge only when selected as the binder.
#ifdef __clang__
// Only the existing partial aggregate initialisers in job.h and featurise.h.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#include "featurise.h"
#pragma clang diagnostic pop
#endif
#include "af3_export.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

using namespace lf;
namespace fs = std::filesystem;
using Flags = std::vector<std::string>;

static const Entries::E& field(const Af3Export& out, const std::string& name) {
  for (const auto& e : out.entries.list) if (e.name == name) return e;
  throw std::runtime_error("missing " + name);
}

template<class T> static std::vector<T> values(const Af3Export& out, const std::string& name) {
  const auto& e = field(out, name);
  std::vector<T> v(e.size());
  if (!v.empty()) std::memcpy(v.data(), e.data(), v.size() * sizeof(T));
  return v;
}

int main() {
  {
    // The first and last residues have two tokens each. A crop can expose
    // the 2..7 internal link or remove both true endpoints.
    Batch b;
    b.tokens = 14;
    b.outputAsymId = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 3};
    b.residueIndex = {1, 1, 2, 3, 4, 5, 6, 7, 8, 8, 1, 2, 1, 5};
    b.bondMatrix.assign((size_t)b.tokens * b.tokens, 0.f);
    b.bondMatrix[2 * b.tokens + 7] = 1.f;
    b.bondMatrix[10 * b.tokens + 11] = 1.f;
    b.bondMatrix[12 * b.tokens + 13] = 1.f;
    b.bondMatrix[0 * b.tokens + 11] = 1.f;
    const std::vector<std::string> chains = {"12345678", "12"};
    std::set<int> cyclic;
    addBoltzAffinityCyclicChains(b, chains, cyclic);
    assert(cyclic.empty());
    b.bondMatrix[9 * b.tokens + 1] = 1.f;
    addBoltzAffinityCyclicChains(b, chains, cyclic);
    assert(cyclic == std::set<int>{0});
    const std::map<int, std::vector<int>> model = {{1, {11, 12, 13, 15, 16, 17, 18, 19}}};
    assert(boltzAffinityCyclicPeriod(1, (int)chains[0].size(), model) == 9);
    assert(boltzAffinityCyclicPeriod(1, (int)chains[0].size(), {}) == 8);
    assert(boltzAffinityCyclicPeriod(2, (int)chains[1].size(), model) == 2);
  }
  const fs::path dir = fs::temp_directory_path() / ("boltz_affinity_chain_" + std::to_string(getpid()));
  if (!fs::create_directory(dir)) throw std::runtime_error("cannot create test directory");
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{dir};

  const std::string job = "--job=" + (dir / "job.json").string();
  auto writeJob = [&](const std::string& sequences) {
    std::ofstream file(dir / "job.json");
    file << R"({"name":"binder","dialect":"alphafold3","version":2,"modelSeeds":[1],"sequences":[)" << sequences << "]}";
    assert(file.good());
  };
  auto run = [&](Flags flags, const std::string& chain, bool second) {
    flags.push_back("--family=boltz2");
    flags.push_back("--no-weights");
    flags.push_back((second ? "--affinity-binder=" : "--affinity=") + chain);
    return exportAf3(Args(flags));
  };
  auto coordsFlag = [&](const std::vector<float>& xyz) {
    std::ofstream file(dir / "coords", std::ios::binary);
    file.write(reinterpret_cast<const char*>(xyz.data()), xyz.size() * sizeof(float));
    assert(file.good());
    return "--affinity-coords=" + (dir / "coords").string();
  };

  // All these inputs fit in the crop. Check every chain's net charge in both passes, and the mask
  // token by token, including the unselected copy of an identical ligand.
  auto check = [&](Flags flags, const std::string& chain, int binder, const std::vector<float>& charges, int atoms = 4) {
    const auto first = run(flags, chain, false);
    flags.push_back(coordsFlag(values<float>(first, "batch.refPos")));
    const auto second = run(flags, chain, true);
    assert(first.chainIds == second.chainIds);
    const auto mask = values<int>(second, "batch.affinityBinder");
    assert(mask.size() == (size_t)first.tokens && second.tokens == first.tokens);
    assert(std::count(mask.begin(), mask.end(), 1) == atoms);
    for (auto* out : {&first, &second}) {
      const auto asym = values<int>(*out, "batch.outputAsymId");
      const auto charge = values<float>(*out, "batch.refCharge");
      const int dense = std::stoi(field(*out, "batch.dense").value);
      assert(asym.size() == mask.size() && charge.size() == asym.size() * dense);
      std::vector<float> net(charges.size());
      for (size_t t = 0; t < asym.size(); ++t) {
        assert(mask[t] == (asym[t] == binder));
        for (int a = 0; a < dense; ++a) net.at(asym[t] - 1) += charge[t * dense + a];
      }
      assert(net == charges);
      const auto line = "affinity: binder chain " + chain + " (asym " + std::to_string(binder) + ")";
      assert(std::count(out->said.begin(), out->said.end(), line) == 1);
    }
  };
  auto reject = [&](Flags flags, const std::string& chain, const std::string& reason) {
    for (bool second : {false, true}) {
      // Reject the name before reading coordinates, even in the second pass.
      if (second) flags.push_back("--affinity-coords=" + (dir / "missing").string());
      try { run(flags, chain, second); }
      catch (const std::runtime_error& e) {
        if (std::string(e.what()).find(reason) == std::string::npos) throw;
        continue;
      }
      throw std::runtime_error("accepted binder " + chain);
    }
  };

  const std::string x = R"({"protein":{"id":"X","sequence":"AG"}})";
  const std::string c = R"(,{"ligand":{"id":"C","smiles":"CC(=O)[O-]"}})";
  const std::string b = R"(,{"ligand":{"id":"B","smiles":"[NH3+]CCC"}})";
  writeJob(x + c + b);
  check({job}, "B", 3, {0, -1, 0});
  check({job}, "C", 2, {0, 0, 1});
  reject({job}, "X", "chain X is a polymer");
  reject({job}, "Z", "unknown binder chain Z");
  reject({job}, "b", "unknown binder chain b");
  writeJob(x + b + c);
  check({job}, "B", 2, {0, 0, -1});
  check({job}, "C", 3, {0, 1, 0});

  // Force a real crop. C is at the start of a long chain and B at the end. Cropping around C
  // would drop B entirely, even if the subsequent mask used the right id.
  {
    writeJob(R"({"protein":{"id":"X","sequence":")" + std::string(230, 'G') + R"("}})" + c + b);
    const auto first = run({job}, "B", false);
    const auto asym = values<int>(first, "batch.outputAsymId");
    const int dense = std::stoi(field(first, "batch.dense").value);
    std::vector<float> xyz(asym.size() * dense * 3, 0);
    for (size_t t = 0; t < asym.size(); ++t) {
      const float position = asym[t] == 1 ? (float)t : asym[t] == 2 ? -1.f : 230.f;
      for (int a = 0; a < dense; ++a) xyz[(t * dense + a) * 3] = position;
    }
    const auto second = run({job, coordsFlag(xyz)}, "B", true);
    const auto kept = values<int>(second, "batch.outputAsymId");
    const auto mask = values<int>(second, "batch.affinityBinder");
    assert(kept.size() == mask.size() && std::count(kept.begin(), kept.end(), 3) == 4);
    assert(std::count(kept.begin(), kept.end(), 2) == 0);
    for (size_t t = 0; t < kept.size(); ++t) assert(mask[t] == (kept[t] == 3));
  }

  const std::string smiles = "--smiles=CC(=O)[O-]";
  // A ligand the command line appends to a job takes the first id no job chain holds (appendChainIds)
  writeJob(x);
  check({job, smiles}, "A", 2, {0, 0});
  reject({job, smiles}, "B", "unknown binder chain B");
  check({"--sequence=AG", smiles}, "B", 2, {0, 0});
  std::string sequence = "--sequence=A";
  for (int i = 1; i < 26; ++i) sequence += ":A";
  check({sequence, smiles}, "AA", 27, std::vector<float>(27));
  writeJob(x + b);
  check({job, smiles}, "A", 3, {0, 1, 0});
  check({job, smiles}, "B", 2, {0, 0, -1});
  writeJob(x + c);
  check({job, smiles}, "A", 3, {0, -1, 0});
  check({job, smiles}, "C", 2, {0, 0, -1});
  reject({job, smiles}, "B", "unknown binder chain B");
  writeJob(R"({"protein":{"id":"B","sequence":"AG"}})");
  check({job, smiles}, "A", 2, {0, 0});
  reject({job, smiles}, "B", "chain B is a polymer");

  // An unnamed job ligand gets the first unused id, and so do CLI CCD and SMILES chains after it.
  writeJob(x + R"(,{"ligand":{"smiles":"CC(=O)[O-]"}})");
  std::ofstream(dir / "ccd.cif") << "data_ZN\n_chem_comp.id ZN\n_chem_comp.type NON-POLYMER\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\nZN ZN 2\n#\n";
  const Flags extra{job, "--ccd=" + (dir / "ccd.cif").string(), "--ligands=ZN", smiles + "|[NH3+]CCC"};
  check(extra, "A", 2, {0, 0, 2, -1, 1});
  check(extra, "B", 3, {0, -1, 2, -1, 1}, 1);
  check(extra, "D", 5, {0, -1, 2, -1, 0});
  reject(extra, "E", "unknown binder chain E");

  const std::string copies = R"(,{"ligand":{"id":["C","D"],"smiles":"CC(=O)[O-]"}})";
  writeJob(x + copies);
  check({job}, "C", 2, {0, 0, -1});
  check({job}, "D", 3, {0, -1, 0});
  writeJob(R"({"protein":{"id":["X","Y"],"sequence":"AG"}})" + copies);
  check({job}, "C", 3, {0, 0, 0, -1});
  check({job}, "D", 4, {0, 0, -1, 0});
  reject({job}, "Y", "chain Y is a polymer");

  writeJob(x + R"(,{"ligand":{"id":"AA","smiles":"CC(=O)[O-]"}})" + b);
  check({job}, "AA", 2, {0, 0, 1});
  check({job}, "B", 3, {0, -1, 0});
  reject({job}, "aa", "unknown binder chain aa");
  for (std::string id : {"b", "aa", "L1", "l1", "lig1"}) {
    writeJob(x + R"(,{"ligand":{"id":")" + id + R"(","smiles":"CC"}})");
    reject({job}, id, "chain id \"" + id + "\" is not upper-case letters A-Z");
  }
  std::cout << "Boltz-2 affinity binder chains passed\n";
}
