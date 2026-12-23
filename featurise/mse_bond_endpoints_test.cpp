// Offline regression for MSE -> MET declared-bond endpoint rewriting (covale + metalc + PDB LINK + mmCIF).
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/mse_bond_endpoints_test.cpp -o /tmp/mse_bond_endpoints_test && /tmp/mse_bond_endpoints_test
#include "af3_export.h"
#include "../structure.h"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace lf;
namespace fs = std::filesystem;

static const char* kMinimalCcd = R"(data_MSE
_chem_comp.id MSE
_chem_comp.type 'L-PEPTIDE LINKING'
_chem_comp.mon_nstd_parent_comp_id MET
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
N N 0 0 0 0
CA C 0 1 0 0
C C 0 2 1 0
O O 0 2 2 0
CB C 0 1 -1 1
CG C 0 2 -2 1
SE SE 0 2 -3 2
CE C 0 3 -4 2
#
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
N CA SING
CA C SING
C O DOUB
CA CB SING
CB CG SING
CG SE SING
SE CE SING
#
data_ZN
_chem_comp.id ZN
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
ZN ZN 2
#
)";

static size_t countLinesStarting(const std::string& text, const std::string& prefix) {
  size_t count = 0, pos = 0;
  while (pos < text.size()) {
    size_t nl = text.find('\n', pos);
    if (nl == std::string::npos) nl = text.size();
    if (nl - pos >= prefix.size() && text.compare(pos, prefix.size(), prefix) == 0) ++count;
    pos = nl + 1;
  }
  return count;
}

static std::string writeJobJson(const fs::path& dir, const std::string& name, const std::string& body) {
  fs::path p = dir / (name + ".json");
  std::ofstream out(p);
  assert(out.good());
  out << body;
  return p.string();
}

static std::string quoteJson(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else if (c == '\n') out += "\\n";
    else out += c;
  }
  return out + "\"";
}

static std::string makeJob(bool freeLigand, bool modified, const std::string& atom,
                           const std::string& kind, bool reversed, bool mixed = false,
                           bool numbered = false, bool otherSite = false) {
  const std::string ccd = quoteJson(kMinimalCcd);
  std::string seqs;
  std::string endA, endB;
  if (freeLigand) {
    seqs = R"({"protein":{"id":"A","sequence":"C","unpairedMsa":"","pairedMsa":"","templates":[]}},)"
           R"({"ligand":{"id":"B","ccdCodes":["MSE"]}})";
    if (kind == "metalc" || mixed)
      seqs += R"(,{"ligand":{"id":"C","ccdCodes":["ZN"]}})";
    endA = R"(["B",1,")" + atom + R"("])";
    endB = (kind == "metalc") ? R"(["C",1,"ZN"])" : R"(["A",1,"SG"])";
  } else {
    const std::string seq = otherSite ? "AMM" : "AMG";
    std::string prot = R"({"protein":{"id":"A","sequence":")" + seq +
                       R"(","unpairedMsa":"","pairedMsa":"","templates":[])";
    if (modified) prot += R"(,"modifications":[{"ptmPosition":2,"ptmType":"MSE"}])";
    prot += "}}";
    seqs = prot + ",";
    if (kind == "metalc") seqs += R"({"ligand":{"id":"B","ccdCodes":["ZN"]}})";
    else seqs += R"({"protein":{"id":"B","sequence":"C","unpairedMsa":"","pairedMsa":"","templates":[]}})";
    if (mixed) seqs += R"(,{"ligand":{"id":"C","ccdCodes":["ZN"]}})";
    const int res = otherSite ? 3 : 2;
    endA = R"(["A",)" + std::to_string(res) + R"(,")" + atom + R"("])";
    endB = (kind == "metalc") ? R"(["B",1,"ZN"])" : R"(["B",1,"SG"])";
  }
  std::string pairs, types, orders;
  auto pairOf = [&](const std::string& x, const std::string& y) {
    return "[" + (reversed ? (y + "," + x) : (x + "," + y)) + "]";
  };
  if (mixed) {
    const std::string endZn = R"(["C",1,"ZN"])";
    pairs = "[" + pairOf(endA, endB) + "," + pairOf(endZn, endA) + "]";
    types = R"(["covale","metalc"])";
    orders = R"(["sing","sing"])";
  } else {
    pairs = "[" + pairOf(endA, endB) + "]";
    types = "[\"" + kind + "\"]";
    orders = R"(["sing"])";
  }
  std::string extra;
  if (numbered) extra = R"(,"residueNumbering":{"A":[11,42,83],"B":[105]})";
  return R"({"dialect":"alphafold3","version":4,"name":"mse","modelSeeds":[7],"sequences":[)" + seqs +
         R"(],"userCCD":)" + ccd + R"(,"bondedAtomPairs":)" + pairs + R"(,"bondedAtomTypes":)" + types +
         R"(,"bondedAtomOrders":)" + orders + extra + "}";
}

static Af3Export runExport(const std::string& family, const std::string& jobPath) {
  Args args({"--family=" + family, "--job=" + jobPath, "--wide-tokens", "--no-weights", "--seed=7"});
  return exportAf3(args);
}

static size_t countCifCovaleLinks(const fs::path& dir, const std::string& pdbText) {
  fs::path pdbPath = dir / "template.pdb";
  fs::path cifPath = dir / "out.cif";
  {
    std::ofstream out(pdbPath);
    out << pdbText;
  }
  std::ifstream in(pdbPath);
  auto atoms = pdbAtoms(in, nullptr);
  std::vector<float> coords;
  for (auto& a : atoms) {
    if ((size_t)(3 * (a.slot + 1)) > coords.size()) coords.resize(3 * (a.slot + 1), 0.f);
    a.molecule = a.het ? 4 : 1;
  }
  writeCif(cifPath.string(), coords, nullptr, atoms, pdbLinks(pdbPath.string()));
  std::ifstream cifIn(cifPath);
  std::string line;
  size_t hits = 0;
  while (std::getline(cifIn, line)) {
    if (line.find(" covale ") != std::string::npos && line.find("\"SD\"") != std::string::npos &&
        line.find("\"SG\"") != std::string::npos)
      ++hits;
  }
  return hits;
}

static const Entries::E* findEntry(const Entries& e, const std::string& name) {
  for (auto& item : e.list) if (item.name == name) return &item;
  return nullptr;
}

static bool sameEntryBytes(const Entries::E* a, const Entries::E* b) {
  if (!a || !b || a->size() != b->size()) return false;
  return a->size() == 0 || std::memcmp(a->data(), b->data(), a->size() * 4) == 0;
}

int main() {
  fs::path tmp = fs::temp_directory_path() / ("mse_bond_endpoints_test_" + std::to_string((long)getpid()));
  fs::create_directories(tmp);
  struct Cleanup {
    fs::path p;
    ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
  } cleanup{tmp};

  int checkedDialects = 0, checkedCases = 0;
  for (const auto& row : dialectRows()) {
    const auto& fam = familyFor(row.name);
    if (fam.mseResidue != 0) continue;
    ++checkedDialects;

    const std::vector<bool> freeModes = fam.ccdRestype ? std::vector<bool>{false, true} : std::vector<bool>{false};
    for (bool freeLigand : freeModes) {
      for (const std::string& kind : {"covale", "metalc"}) {
        for (bool reversed : {false, true}) {
          std::string seJob = writeJobJson(tmp, "se", makeJob(freeLigand, true, "SE", kind, reversed));
          std::string sdJob = writeJobJson(tmp, "sd", makeJob(freeLigand, true, "SD", kind, reversed));
          Af3Export got = runExport(row.name, seJob);
          Af3Export ref = runExport(row.name, sdJob);

          // Exported PDB (including LINK records) and model tensors must agree identically.
          assert(got.pdb == ref.pdb);
          assert(got.entries.words() == ref.entries.words());
          const Entries::E* gotBm = findEntry(got.entries, "batch.bondMatrix");
          const Entries::E* refBm = findEntry(ref.entries, "batch.bondMatrix");
          if (kind == "covale") {
            assert(sameEntryBytes(gotBm, refBm));
            assert(countLinesStarting(got.pdb, "LINK") == 1);
            assert(countCifCovaleLinks(tmp, got.pdb) == 1);
          } else {
            assert(gotBm == nullptr && refBm == nullptr);
            assert(countLinesStarting(got.pdb, "LINK") == 0);
          }
          if (!freeLigand) {
            std::string metJob = writeJobJson(tmp, "met", makeJob(false, false, "SD", kind, reversed));
            Af3Export metRef = runExport(row.name, metJob);
            assert(got.pdb == metRef.pdb);
          }
          ++checkedCases;
        }
      }

      // Mixed covale + metalc on the same converted MSE residue (both endpoint directions).
      for (bool reversed : {false, true}) {
        std::string seMix = writeJobJson(tmp, "se_mix", makeJob(freeLigand, true, "SE", "covale", reversed, true));
        std::string sdMix = writeJobJson(tmp, "sd_mix", makeJob(freeLigand, true, "SD", "covale", reversed, true));
        Af3Export got = runExport(row.name, seMix);
        Af3Export ref = runExport(row.name, sdMix);
        assert(got.pdb == ref.pdb);
        assert(countLinesStarting(got.pdb, "LINK") == 1);
        assert(countCifCovaleLinks(tmp, got.pdb) == 1);
        const Entries::E* bm = findEntry(got.entries, "batch.bondMatrix");
        assert(sameEntryBytes(bm, findEntry(ref.entries, "batch.bondMatrix")));
        ++checkedCases;
      }
    }

    // Authored residueNumbering must preserve the rewritten SD LINK and mmCIF _struct_conn row.
    std::string numSe = writeJobJson(tmp, "num_se", makeJob(false, true, "SE", "covale", false, false, true));
    std::string numSd = writeJobJson(tmp, "num_sd", makeJob(false, true, "SD", "covale", false, false, true));
    Af3Export numGot = runExport(row.name, numSe);
    Af3Export numRef = runExport(row.name, numSd);
    assert(numGot.pdb == numRef.pdb);
    assert(countLinesStarting(numGot.pdb, "LINK") == 1);
    assert(countCifCovaleLinks(tmp, numGot.pdb) == 1);
    ++checkedCases;

    // Negative control: an SE endpoint targeting a DIFFERENT residue (A:3 while MSE is at A:2) must still fail.
    for (const std::string& kind : {"covale", "metalc"}) {
      std::string bad = writeJobJson(tmp, "other", makeJob(false, true, "SE", kind, false, false, false, true));
      bool threw = false;
      try { runExport(row.name, bad); }
      catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("has no atom SE") != std::string::npos;
      }
      assert(threw);
      ++checkedCases;
    }
  }

  // Control: non-mseResidue==0 dialects keep MSE as SE and are unaffected.
  {
    std::string seCov = writeJobJson(tmp, "ob0_cov", makeJob(false, true, "SE", "covale", false));
    Af3Export ob0 = runExport("openbind0", seCov);
    assert(ob0.pdb.find("MSE") != std::string::npos && ob0.pdb.find(" SE ") != std::string::npos);
    assert(countLinesStarting(ob0.pdb, "LINK") == 1);
    std::string seMet = writeJobJson(tmp, "ob0_met", makeJob(false, true, "SE", "metalc", false));
    Af3Export ob0m = runExport("openbind0", seMet);
    assert(countLinesStarting(ob0m.pdb, "LINK") == 0);
  }

  assert(checkedDialects == 6);
  std::cout << "MSE->MET bond endpoints passed across " << checkedDialects
            << " dialects (" << checkedCases << " cases + controls)\n";
  return 0;
}
