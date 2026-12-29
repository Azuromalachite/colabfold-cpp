// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/af3_empty_polymer_test.cpp -ldl -o /tmp/af3_empty_polymer_test
#include "af3_export.h"
#include <cassert>
#include <iostream>
#include <unistd.h>
using namespace lf;

const Entries::E& field(const Entries& entries, const std::string& name) {
  for (const auto& entry : entries.list) if (entry.name == name) return entry;
  throw std::runtime_error("missing " + name);
}
template<class T> std::vector<T> values(const Entries& entries, const std::string& name) {
  const auto& entry = field(entries, name);
  std::vector<T> out(entry.size());
  if (!out.empty()) std::memcpy(out.data(), entry.data(), out.size() * sizeof(T));
  return out;
}
std::string jsonString(const std::string& value) {
  std::string out = "\"";
  for (char c : value) {
    if (c == '\n') out += "\\n";
    else { if (c == '"' || c == '\\') out += '\\'; out += c; }
  }
  return out + "\"";
}

int main() {
  char path[] = "/tmp/af3-empty-XXXXXX";
  int fd = mkstemp(path); assert(fd >= 0); close(fd);
  const std::string ccd =
      "data_ZION\n_chem_comp.id ZION\n_chem_comp.type NON-POLYMER\n"
      "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\nZION NA NA 1 N 0 0 0\n";
  const std::vector<std::pair<std::string, int>> ligands = {
      {R"({"ligand":{"id":"L","smiles":"OCC(O)CO"}})", 6},
      {R"({"ligand":{"id":"L","ccdCodes":["ZION"]}})", 1},
  };
  for (const char* family : {"alphafold3", "openbind0", "boltz2", "intellifold2", "rosettafold3",
                             "chai1", "protenix2", "mol1", "opendde", "opendde_v2"}) {
    for (const auto& [ligand, atoms] : ligands) for (bool protein : {false, true}) {
      std::ofstream(path) << R"({"name":"empty-polymer","dialect":"alphafold3","version":3,"modelSeeds":[1],"sequences":[)"
          << (protein ? R"({"protein":{"id":"A","sequence":"AG","unpairedMsa":"","pairedMsa":"","templates":[]}},)" : "")
          << ligand << "],\"userCCD\":" << jsonString(ccd) << "}";
      std::vector<std::string> args{"unused-output", "--job=" + std::string(path), "--no-weights", "--family=" + std::string(family)};
      if (!protein) {
        bool refused = false;
        try { exportAf3(Args(args)); } catch (const std::runtime_error& e) {
          refused = std::string(e.what()).find("no protein, RNA or DNA chain") != std::string::npos;   // (not a missing --job)
        }
        assert(refused);  // Existing ordinary-JSON policy.
      }
      args.push_back("--annotated-topology");
      auto out = exportAf3(Args(args));
      assert(out.tokens == atoms + (protein ? 2 : 0));
      assert(std::stoi(field(out.entries, "batch.sequences").value) >= 1);
      for (const auto& entry : out.entries.list) if (entry.kind == 't')
        for (float value : values<float>(out.entries, entry.name)) assert(std::isfinite(value));
      assert(out.pdb.find("HETATM") != std::string::npos);
      if (!protein && atoms == 1) {
        const auto mask = values<float>(out.entries, "batch.refMask");
        const auto charge = values<float>(out.entries, "batch.refCharge");
        float total = 0;
        for (size_t i = 0; i < mask.size(); ++i) total += mask[i] * charge[i];
        assert(total == 1.f);
      }
    }
    for (bool emptyJob : {false, true}) {
      std::ofstream(path) << R"({"name":"empty","dialect":"alphafold3","version":3,"modelSeeds":[1],"sequences":[]})";
      std::vector<std::string> args = {"unused-output", "--no-weights", "--family=" + std::string(family)};
      if (emptyJob) args.push_back("--job=" + std::string(path));
      // (each by its own sentence: with either guard gone a later, unrelated one still throws)
      const char* reason = emptyJob ? "no `sequences` in that job" : "needs --job or --sequence";
      bool refused = false;
      try { exportAf3(Args(args)); }
      catch (const std::runtime_error& e) { refused = std::string(e.what()).find(reason) != std::string::npos; }
      assert(refused);
    }
  }
  std::remove(path);
  std::cout << "AF3-family ligand-only SMILES/custom CCD and protein controls passed\n";
}
