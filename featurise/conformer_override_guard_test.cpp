// Offline regression for conformer table overrides on single-atom ligands (CA/HOH/NH4) and userCCD overrides.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/conformer_override_guard_test.cpp -ldl -o /tmp/conformer_override_guard_test && /tmp/conformer_override_guard_test
#include "af3_export.h"
#include "esmfold2_export.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace lf;

static const Entries::E& findEntry(const Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) if (e.name == name) return e;
  throw std::runtime_error("missing entry " + name);
}
template<class T> static std::vector<T> readValues(const Entries& entries, const std::string& name) {
  const auto& e = findEntry(entries, name);
  std::vector<T> out(e.size());
  if (!out.empty()) std::memcpy(out.data(), e.data(), out.size() * sizeof(T));
  return out;
}
static std::string jsonEscape(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '\n') out += "\\n";
    else { if (c == '"' || c == '\\') out += '\\'; out += c; }
  }
  return out + "\"";
}

int main() {
  char path[] = "/tmp/conformer-guard-XXXXXX";
  int fd = mkstemp(path); assert(fd >= 0); close(fd);

  // 1. Single-atom ligands whose atom names match UNK backbone atoms (CA, O, N) must keep their
  //    own coordinates (origin) rather than inheriting UNK protein backbone conformer coordinates.
  {
    const std::string ccd =
        "data_CA\n_chem_comp.id CA\n_chem_comp.type NON-POLYMER\n"
        "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal\nCA CA CA 2 N 0 0 0\n"
        "data_HOH\n_chem_comp.id HOH\n_chem_comp.type NON-POLYMER\n"
        "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal\nHOH O O 0 N 0 0 0\n"
        "data_NH4\n_chem_comp.id NH4\n_chem_comp.type NON-POLYMER\n"
        "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal\nNH4 N N 1 N 0 0 0\n";
    // Test directly through featurise() for ESMFold2 and Boltz-2 conformer paths (offline, no network).
    auto makeIon = [](const char* code, const char* atom, int z, double q) {
      Component c;
      c.code = code;
      c.type = "NON-POLYMER";
      CompAtom a; a.name = atom; a.element = z; a.charge = q; a.x = 0; a.y = 0; a.z = 0;
      c.atoms.push_back(a);
      return c;
    };
    FeaturiseOptions ef2;
    ef2.esmfold2Conformers = true;
    ef2.centreRefConformers = false;
    ef2.ligands = {makeIon("CA", "CA", 20, 2), makeIon("HOH", "O", 8, 0), makeIon("NH4", "N", 7, 1)};
    Batch bEf2 = featuriseProtein("AG", ef2);
    for (int t = 2; t < 5; ++t) {
      for (int d = 0; d < 3; ++d) {
        const float v = bEf2.refPos[(size_t)(t * bEf2.dense) * 3 + d];
        assert(std::fabs(v) < 1e-6f);
      }
    }

    FeaturiseOptions px;
    px.protenixConformers = true;
    px.centreRefConformers = false;
    px.ligands = ef2.ligands;
    Batch bPx = featuriseProtein("AG", px);
    for (int t = 2; t < 5; ++t) {
      for (int d = 0; d < 3; ++d) {
        const float v = bPx.refPos[(size_t)(t * bPx.dense) * 3 + d];
        assert(std::fabs(v) < 1e-6f);
      }
    }

    FeaturiseOptions bz;
    bz.rawLastConformer = true;
    bz.boltz2ConformerSets = false;
    bz.centreRefConformers = false;
    bz.ligands = ef2.ligands;
    Batch bBz = featuriseProtein("AG", bz);
    for (int d = 0; d < 3; ++d) {
      const float v = bBz.refPos[(size_t)(4 * bBz.dense) * 3 + d];
      assert(std::fabs(v) < 1e-6f);
    }

    // Also test via exportEsmfold2 JSON path with userCCD ions.
    std::ofstream(path) << R"({"name":"ions","dialect":"alphafold3","version":3,"modelSeeds":[1],"sequences":[)"
        << R"({"protein":{"id":"A","sequence":"AG"}},)"
        << R"({"ligand":{"id":"B","ccdCodes":["CA"]}},)"
        << R"({"ligand":{"id":"C","ccdCodes":["HOH"]}},)"
        << R"({"ligand":{"id":"D","ccdCodes":["NH4"]}})"
        << R"(],"userCCD":)" << jsonEscape(ccd) << "}";
    auto ef2Out = exportEsmfold2(Args({"unused", "--job=" + std::string(path)}));
    const auto refPos = readValues<float>(ef2Out.entries, "ref_pos");
    const auto atomToToken = readValues<int>(ef2Out.entries, "atom_to_token");
    assert(atomToToken.size() * 3 == refPos.size());
    int ionAtoms = 0;
    for (size_t a = 0; a < atomToToken.size(); ++a) {
      if (atomToToken[a] >= 2) {
        ++ionAtoms;
        for (int d = 0; d < 3; ++d) assert(std::fabs(refPos[a * 3 + d]) < 1e-6f);
      }
    }
    assert(ionAtoms == 3);
  }

  // 2. userCCD override of a free standard residue (ALA) must not be clobbered by protenixConformers.
  {
    const std::string stretchedAla =
        "data_ALA\n_chem_comp.id ALA\n_chem_comp.type \"L-PEPTIDE LINKING\"\n_chem_comp.one_letter_code A\n"
        "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "ALA N   N 0 N  0.000  0.000 0.000\n"
        "ALA CA  C 0 N  5.000  0.000 0.000\n"
        "ALA C   C 0 N 10.000  0.000 0.000\n"
        "ALA O   O 0 N 10.000  5.000 0.000\n"
        "ALA CB  C 0 N  5.000 -5.000 0.000\n"
        "ALA OXT O 0 Y 15.000  0.000 0.000\n"
        "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
        "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
        "ALA N CA SING N\nALA CA C SING N\nALA C O DOUB N\nALA CA CB SING N\nALA C OXT SING N\n";
    std::ofstream(path) << R"({"name":"px-user-ala","dialect":"alphafold3","version":3,"modelSeeds":[1],"sequences":[)"
        << R"({"protein":{"id":"A","sequence":"AG","unpairedMsa":"","pairedMsa":"","templates":[]}},)"
        << R"({"ligand":{"id":"B","ccdCodes":["ALA"]}})"
        << R"(],"userCCD":)" << jsonEscape(stretchedAla) << "}";
    auto out = exportAf3(Args({"unused", "--job=" + std::string(path), "--no-weights", "--family=protenix2"}));
    const int dense = std::stoi(findEntry(out.entries, "batch.dense").value);
    const auto refPos = readValues<float>(out.entries, "batch.refPos");
    // Free ALA ligand is token 2; N (slot 0) to CA (slot 1) must preserve the 5.0 A userCCD spacing.
    const size_t base = (size_t)(2 * dense) * 3;
    const float dx = refPos[base + 3] - refPos[base + 0];
    const float dy = refPos[base + 4] - refPos[base + 1];
    const float dz = refPos[base + 5] - refPos[base + 2];
    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    assert(std::fabs(dist - 5.0f) < 1e-3f);
  }

  std::remove(path);
  std::cout << "Conformer override guard regression tests passed\n";
  return 0;
}
