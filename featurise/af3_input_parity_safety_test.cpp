// Offline regression test for five featurise input-parity and safety fixes:
//   1. OpenBind-0 / OpenFold3 atomizeLinks (circular RNA/DNA, inter-chain phosphodiester,
//      non-single / C-C peptide links, macrocyclic peptide with modified non-canonical 'X'
//      residue such as SAR, and unmodified-'X' guard).
//   2. Boltz-2 ComponentSource::get rdkitAromatic parity across userCCD, crosslinkerComponent,
//      and --ccd (including bondOrderMatrix and planarGuidance).
//   3. folding_input.h resolveFileField handling of explicit JSON null sibling keys while
//      preserving unpairedMsa: null database-search refusal.
//   4. folding_input.h validateMsa accepting Stockholm/Infernal '.' insertion-column gaps
//      across both scalar and >16-byte SSE2 paths.
//   5. job.h jobFromJson lifted-template explicit JSON null for queryIndices, templateIndices,
//      and coordinateTarget while preserving AF3 < 3.0.4 (queryIndices: [], templateIndices: null).
//
// Compile (single-threaded):
//   g++ -O1 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -Ifeaturise featurise/af3_input_parity_safety_test.cpp -o af3_input_parity_safety_test
#ifndef LF_PHYS_GUIDE
#define LF_PHYS_GUIDE 1
#endif
#include "af3_export.h"
#include "folding_input.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace lf;
using Flags = std::vector<std::string>;

int gFailures = 0;

void fail(const std::string& label, const std::string& detail) {
  std::fprintf(stderr, "FAIL [%s]: %s\n", label.c_str(), detail.c_str());
  ++gFailures;
}

void check(bool cond, const std::string& label, const std::string& detail) {
  if (!cond) fail(label, detail);
}

template <class Fn>
void runSection(const std::string& name, Fn&& fn) {
  const int before = gFailures;
  try {
    fn();
  } catch (const std::exception& e) {
    fail(name, std::string("unexpected exception: ") + e.what());
  }
  if (gFailures == before) std::printf("PASS [%s]\n", name.c_str());
}

template <class Fn>
void expectThrowsContains(Fn&& fn, const std::string& needle, const std::string& label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) == std::string::npos) {
      fail(label, "expected error containing '" + needle + "', got '" + e.what() + "'");
    }
    return;
  }
  fail(label, "expected exception containing '" + needle + "', but succeeded");
}

const Entries::E* findEntry(const Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) if (e.name == name) return &e;
  return nullptr;
}

template <class T>
std::vector<T> entryValues(const Entries& entries, const std::string& name) {
  const auto* e = findEntry(entries, name);
  if (!e) throw std::runtime_error("missing entry " + name);
  std::vector<T> out(e->size());
  if (!out.empty()) std::memcpy(out.data(), e->data(), out.size() * sizeof(T));
  return out;
}

std::vector<std::pair<int, int>> tokenBonds(const Entries& entries, int tokens) {
  std::vector<std::pair<int, int>> out;
  if (!findEntry(entries, "batch.bondMatrix")) return out;
  const auto m = entryValues<float>(entries, "batch.bondMatrix");
  if ((int)m.size() != tokens * tokens) throw std::runtime_error("unexpected bondMatrix shape");
  for (int i = 0; i < tokens; ++i)
    for (int j = 0; j < tokens; ++j)
      if (m[(size_t)i * tokens + j] != 0.0f) out.push_back({i, j});
  return out;
}

std::string jsonQuote(const std::string& s) {
  return lf::input::dump(lf::input::value(s));
}

struct TempDir {
  fs::path dir;
  TempDir() {
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = fs::temp_directory_path() / ("af3_input_parity_safety_" + std::to_string(ticks));
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  std::string write(const std::string& name, const std::string& text) const {
    const fs::path p = dir / name;
    std::ofstream out(p, std::ios::binary);
    out << text;
    if (!out.good()) throw std::runtime_error("cannot write " + p.string());
    return p.string();
  }
};

// Minimal valid SAR (N-methylglycine, L-PEPTIDE LINKING) CCD block with OXT leaving atom.
const char* kSarCcd =
    "data_SAR\n"
    "_chem_comp.id SAR\n"
    "_chem_comp.name SARCOSINE\n"
    "_chem_comp.type 'L-PEPTIDE LINKING'\n"
    "_chem_comp.mon_nstd_parent_comp_id GLY\n"
    "_chem_comp.one_letter_code X\n"
    "loop_\n"
    "_chem_comp_atom.atom_id\n"
    "_chem_comp_atom.type_symbol\n"
    "_chem_comp_atom.charge\n"
    "_chem_comp_atom.pdbx_leaving_atom_flag\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
    "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
    "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "N   N 0 N  0.000  0.000 0.000\n"
    "CN  C 0 N -1.200  0.800 0.000\n"
    "CA  C 0 N  1.250  0.750 0.000\n"
    "C   C 0 N  2.450 -0.150 0.000\n"
    "O   O 0 N  2.450 -1.380 0.000\n"
    "OXT O 0 Y  3.550  0.450 0.000\n"
    "#\n"
    "loop_\n"
    "_chem_comp_bond.atom_id_1\n"
    "_chem_comp_bond.atom_id_2\n"
    "_chem_comp_bond.value_order\n"
    "N  CN  SING\n"
    "N  CA  SING\n"
    "CA C   SING\n"
    "C  O   DOUB\n"
    "C  OXT SING\n"
    "#\n";

// Uracil (URA) with Kekulized SING/DOUB and pdbx_aromatic_flag N (matching PDB CCD).
const char* kUraCcd =
    "data_URA\n"
    "_chem_comp.id URA\n"
    "_chem_comp.name URACIL\n"
    "_chem_comp.type NON-POLYMER\n"
    "loop_\n"
    "_chem_comp_atom.atom_id\n"
    "_chem_comp_atom.type_symbol\n"
    "_chem_comp_atom.charge\n"
    "_chem_comp_atom.pdbx_leaving_atom_flag\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
    "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
    "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "N1 N 0 N  1.300  0.000 0.000\n"
    "C2 C 0 N  0.650  1.150 0.000\n"
    "O2 O 0 N  1.250  2.220 0.000\n"
    "N3 N 0 N -0.700  1.150 0.000\n"
    "C4 C 0 N -1.400  0.000 0.000\n"
    "O4 O 0 N -2.620  0.000 0.000\n"
    "C5 C 0 N -0.700 -1.200 0.000\n"
    "C6 C 0 N  0.650 -1.200 0.000\n"
    "H1 H 0 N  2.300  0.000 0.000\n"
    "H3 H 0 N -1.200  2.020 0.000\n"
    "H5 H 0 N -1.250 -2.120 0.000\n"
    "H6 H 0 N  1.200 -2.120 0.000\n"
    "#\n"
    "loop_\n"
    "_chem_comp_bond.atom_id_1\n"
    "_chem_comp_bond.atom_id_2\n"
    "_chem_comp_bond.value_order\n"
    "_chem_comp_bond.pdbx_aromatic_flag\n"
    "N1 C2 SING N\n"
    "C2 O2 DOUB N\n"
    "C2 N3 SING N\n"
    "N3 C4 SING N\n"
    "C4 O4 DOUB N\n"
    "C4 C5 SING N\n"
    "C5 C6 DOUB N\n"
    "C6 N1 SING N\n"
    "N1 H1 SING N\n"
    "N3 H3 SING N\n"
    "C5 H5 SING N\n"
    "C6 H6 SING N\n"
    "#\n";

// 5,6-dimethyluracil (DMU): C5=C6 has degree-3 carbons so planarGuidance fires a bogus
// planar double-bond restraint if RDKit aromaticity is NOT applied to userCCD!
// Also omits pdbx_aromatic_flag completely to test omitted-flag userCCD blocks.
const char* kDmuCcd =
    "data_DMU\n"
    "_chem_comp.id DMU\n"
    "_chem_comp.name 5,6-DIMETHYLURACIL\n"
    "_chem_comp.type NON-POLYMER\n"
    "loop_\n"
    "_chem_comp_atom.atom_id\n"
    "_chem_comp_atom.type_symbol\n"
    "_chem_comp_atom.charge\n"
    "_chem_comp_atom.pdbx_leaving_atom_flag\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
    "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
    "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "N1 N 0 N  1.300  0.000 0.000\n"
    "C2 C 0 N  0.650  1.150 0.000\n"
    "O2 O 0 N  1.250  2.220 0.000\n"
    "N3 N 0 N -0.700  1.150 0.000\n"
    "C4 C 0 N -1.400  0.000 0.000\n"
    "O4 O 0 N -2.620  0.000 0.000\n"
    "C5 C 0 N -0.700 -1.200 0.000\n"
    "C6 C 0 N  0.650 -1.200 0.000\n"
    "C7 C 0 N -1.450 -2.500 0.000\n"
    "C8 C 0 N  1.400 -2.500 0.000\n"
    "H1 H 0 N  2.300  0.000 0.000\n"
    "H3 H 0 N -1.200  2.020 0.000\n"
    "#\n"
    "loop_\n"
    "_chem_comp_bond.atom_id_1\n"
    "_chem_comp_bond.atom_id_2\n"
    "_chem_comp_bond.value_order\n"
    "N1 C2 SING\n"
    "C2 O2 DOUB\n"
    "C2 N3 SING\n"
    "N3 C4 SING\n"
    "C4 O4 DOUB\n"
    "C4 C5 SING\n"
    "C5 C6 DOUB\n"
    "C6 N1 SING\n"
    "C5 C7 SING\n"
    "C6 C8 SING\n"
    "N1 H1 SING\n"
    "N3 H3 SING\n"
    "#\n";

void test1OpenBindAtomizeLinks(const TempDir& tmp) {
  auto runOpenBind = [&](const std::string& filename, const std::string& jobJson,
                         const std::string& family = "openbind0") {
    const std::string path = tmp.write(filename, jobJson);
    return exportAf3(Args(Flags{"--job=" + path, "--family=" + family, "--annotated-topology", "--no-weights"}));
  };

  // 1a. Circular RNA (A:5:O3' -> A:1:P) on openbind0 and openfold3.
  for (const char* family : {"openbind0", "openfold3"}) {
    const std::string circRna = R"({
      "name": "circ_rna",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "_bondsAreTopology": true,
      "sequences": [{"rna": {"id": "A", "sequence": "ACGUA"}}],
      "bondedAtomPairs": [
        [["A", 1, "O3'"], ["A", 2, "P"]],
        [["A", 2, "O3'"], ["A", 3, "P"]],
        [["A", 3, "O3'"], ["A", 4, "P"]],
        [["A", 4, "O3'"], ["A", 5, "P"]],
        [["A", 5, "O3'"], ["A", 1, "P"]]
      ],
      "bondedAtomTypes": ["covale", "covale", "covale", "covale", "covale"],
      "bondedAtomOrders": ["sing", "sing", "sing", "sing", "sing"]
    })";
    const auto exp = runOpenBind(std::string("circ_rna_") + family + ".json", circRna, family);
    const auto resIdx = entryValues<int>(exp.entries, "batch.residueIndex");
    const int tokens = (int)resIdx.size();
    // Residues 1 and 5 (1-based residueIndex 1 and 5) are atomized (>1 token each); 2, 3, 4 stay 1 token each.
    check(std::count(resIdx.begin(), resIdx.end(), 1) > 1, "1a_circ_rna_" + std::string(family), "res 1 not atomized");
    check(std::count(resIdx.begin(), resIdx.end(), 2) == 1, "1a_circ_rna_" + std::string(family), "res 2 over-atomized");
    check(std::count(resIdx.begin(), resIdx.end(), 3) == 1, "1a_circ_rna_" + std::string(family), "res 3 over-atomized");
    check(std::count(resIdx.begin(), resIdx.end(), 4) == 1, "1a_circ_rna_" + std::string(family), "res 4 over-atomized");
    check(std::count(resIdx.begin(), resIdx.end(), 5) > 1, "1a_circ_rna_" + std::string(family), "res 5 not atomized");
    const auto bonds = tokenBonds(exp.entries, tokens);
    bool hasClosure = false;
    for (const auto& [u, v] : bonds)
      if (resIdx[(size_t)u] == 5 && resIdx[(size_t)v] == 1) hasClosure = true;
    check(hasClosure, "1a_circ_rna_" + std::string(family), "missing circular O3'-P token bond");
  }

  // 1b. Inter-chain phosphodiester bond (A:2:O3' -> B:1:P) between two DNA chains.
  {
    const std::string interDna = R"({
      "name": "inter_dna",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "_bondsAreTopology": true,
      "sequences": [
        {"dna": {"id": "A", "sequence": "AC"}},
        {"dna": {"id": "B", "sequence": "GT"}}
      ],
      "bondedAtomPairs": [
        [["A", 1, "O3'"], ["A", 2, "P"]],
        [["B", 1, "O3'"], ["B", 2, "P"]],
        [["A", 2, "O3'"], ["B", 1, "P"]]
      ],
      "bondedAtomTypes": ["covale", "covale", "covale"],
      "bondedAtomOrders": ["sing", "sing", "sing"]
    })";
    const auto exp = runOpenBind("inter_dna.json", interDna);
    const auto asym = entryValues<int>(exp.entries, "batch.asymId");
    const auto resIdx = entryValues<int>(exp.entries, "batch.residueIndex");
    const int tokens = (int)asym.size();
    const auto bonds = tokenBonds(exp.entries, tokens);
    bool hasInter = false;
    for (const auto& [u, v] : bonds)
      if (asym[(size_t)u] == 1 && resIdx[(size_t)u] == 2 && asym[(size_t)v] == 2 && resIdx[(size_t)v] == 1)
        hasInter = true;
    check(hasInter, "1b_inter_dna", "missing inter-chain DNA O3'-P token bond");
  }

  // 1c. Non-single (doub) adjacent peptide C=N bond and C-C adjacent peptide bond.
  {
    const std::string doubPep = R"({
      "name": "doub_pep",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}],
      "bondedAtomPairs": [
        [["A", 1, "C"], ["A", 2, "N"]],
        [["A", 2, "C"], ["A", 3, "N"]],
        [["A", 3, "C"], ["A", 4, "N"]]
      ],
      "bondedAtomTypes": ["covale", "covale", "covale"],
      "bondedAtomOrders": ["doub", "sing", "sing"]
    })";
    const auto exp = runOpenBind("doub_pep.json", doubPep);
    const auto resIdx = entryValues<int>(exp.entries, "batch.residueIndex");
    check(std::count(resIdx.begin(), resIdx.end(), 1) > 1 && std::count(resIdx.begin(), resIdx.end(), 2) > 1,
          "1c_doub_pep", "double-order C=N endpoints not atomized");
    check(std::count(resIdx.begin(), resIdx.end(), 3) == 1 && std::count(resIdx.begin(), resIdx.end(), 4) == 1,
          "1c_doub_pep", "canonical single C-N residues should stay unatomized");

    const std::string ccPep = R"({
      "name": "cc_pep",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}],
      "bondedAtomPairs": [
        [["A", 1, "C"], ["A", 2, "C"]],
        [["A", 2, "C"], ["A", 3, "N"]],
        [["A", 3, "C"], ["A", 4, "N"]]
      ],
      "bondedAtomTypes": ["covale", "covale", "covale"],
      "bondedAtomOrders": ["sing", "sing", "sing"]
    })";
    const auto expCc = runOpenBind("cc_pep.json", ccPep);
    const auto resCc = entryValues<int>(expCc.entries, "batch.residueIndex");
    check(std::count(resCc.begin(), resCc.end(), 1) > 1 && std::count(resCc.begin(), resCc.end(), 2) > 1,
          "1c_cc_pep", "C-C adjacent peptide endpoints not atomized");
  }

  // 1d. Macrocyclic peptide with modified non-canonical 'X' residue (SAR at pos 1) + standard LEU at pos 5.
  {
    const std::string macroSar =
        R"({"name":"macro_sar","dialect":"alphafold3","version":4,"modelSeeds":[1],"_bondsAreTopology":true,)"
        R"("userCCD":)" + jsonQuote(kSarCcd) + R"(,)"
        R"("sequences":[{"protein":{"id":"A","sequence":"XAGVL","modifications":[{"ptmType":"SAR","ptmPosition":1}]}}],)"
        R"("bondedAtomPairs":[)"
        R"([["A",1,"C"],["A",2,"N"]],[["A",2,"C"],["A",3,"N"]],[["A",3,"C"],["A",4,"N"]],)"
        R"([["A",4,"C"],["A",5,"N"]],[["A",5,"C"],["A",1,"N"]]],)"
        R"("bondedAtomTypes":["covale","covale","covale","covale","covale"],)"
        R"("bondedAtomOrders":["sing","sing","sing","sing","sing"]})";
    const auto exp = runOpenBind("macro_sar.json", macroSar);
    const auto resIdx = entryValues<int>(exp.entries, "batch.residueIndex");
    const int tokens = (int)resIdx.size();
    check(std::count(resIdx.begin(), resIdx.end(), 1) == 5, "1d_macro_sar", "SAR (5 heavy non-leaving atoms) mismatch");
    check(std::count(resIdx.begin(), resIdx.end(), 2) == 1, "1d_macro_sar", "ALA(2) should stay 1 token");
    check(std::count(resIdx.begin(), resIdx.end(), 3) == 1, "1d_macro_sar", "GLY(3) should stay 1 token");
    check(std::count(resIdx.begin(), resIdx.end(), 4) == 1, "1d_macro_sar", "VAL(4) should stay 1 token");
    check(std::count(resIdx.begin(), resIdx.end(), 5) > 1, "1d_macro_sar", "LEU(5) should be atomized");
    const auto bonds = tokenBonds(exp.entries, tokens);
    bool hasClosure = false;
    for (const auto& [u, v] : bonds)
      if (resIdx[(size_t)u] == 5 && resIdx[(size_t)v] == 1) hasClosure = true;
    check(hasClosure, "1d_macro_sar", "missing macrocyclic LEU(5):C -> SAR(1):N token bond");
  }

  // 1e. Unmodified unknown 'X' in noncanonical bond must NOT throw misleading "--atomize:" error.
  {
    const std::string unmodX = R"({
      "name": "unmod_x",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "_bondsAreTopology": true,
      "sequences": [{"protein": {"id": "A", "sequence": "XAGVL"}}],
      "bondedAtomPairs": [[["A", 5, "C"], ["A", 1, "N"]]],
      "bondedAtomTypes": ["covale"],
      "bondedAtomOrders": ["sing"]
    })";
    expectThrowsContains([&] { (void)runOpenBind("unmod_x.json", unmodX); },
                         "OpenBind cannot encode annotated noncanonical polymer link",
                         "1e_unmod_x_guard");
  }

  // 1f. Negative control: canonical linear peptide + RNA backbone links stay unatomized.
  {
    const std::string linear = R"({
      "name": "linear_ctrl",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "_bondsAreTopology": true,
      "sequences": [
        {"protein": {"id": "A", "sequence": "ACDE"}},
        {"rna": {"id": "B", "sequence": "ACGU"}}
      ],
      "bondedAtomPairs": [
        [["A", 1, "C"], ["A", 2, "N"]],
        [["A", 2, "C"], ["A", 3, "N"]],
        [["A", 3, "C"], ["A", 4, "N"]],
        [["B", 1, "O3'"], ["B", 2, "P"]],
        [["B", 2, "O3'"], ["B", 3, "P"]],
        [["B", 3, "O3'"], ["B", 4, "P"]]
      ],
      "bondedAtomTypes": ["covale", "covale", "covale", "covale", "covale", "covale"],
      "bondedAtomOrders": ["sing", "sing", "sing", "sing", "sing", "sing"]
    })";
    const auto exp = runOpenBind("linear_ctrl.json", linear);
    const auto resIdx = entryValues<int>(exp.entries, "batch.residueIndex");
    check(resIdx.size() == 8, "1f_linear_ctrl", "canonical linear peptide+RNA should have 8 tokens");
  }
}

void test2Boltz2RdkitAromaticUserCcd(const TempDir& tmp) {
  const std::string ccdFile = tmp.write("boltz_ccd.cif", std::string(kUraCcd) + "\n" + kDmuCcd);

  auto runCase = [&](const std::string& code, const std::string& ccdText) {
    const std::string jobCcd = tmp.write("boltz_ccd_" + code + ".json",
        R"({"name":"ccd","dialect":"alphafold3","version":4,"modelSeeds":[1],)"
        R"("sequences":[{"protein":{"id":"A","sequence":"A"}},{"ligand":{"id":"L","ccdCodes":[")" + code + R"("]}}]})");
    const std::string jobUser = tmp.write("boltz_user_" + code + ".json",
        R"({"name":"usr","dialect":"alphafold3","version":4,"modelSeeds":[1],)"
        R"("sequences":[{"protein":{"id":"A","sequence":"A"}},{"ligand":{"id":"L","ccdCodes":[")" + code + R"("]}}],)"
        R"("userCCD":)" + jsonQuote(ccdText) + "}");

    const auto viaCcd = exportAf3(Args(Flags{
        "--job=" + jobCcd, "--ccd=" + ccdFile, "--family=boltz2", "--physical-guidance", "--no-weights"}));
    const auto viaUser = exportAf3(Args(Flags{
        "--job=" + jobUser, "--family=boltz2", "--physical-guidance", "--no-weights"}));

    const auto boCcd = entryValues<float>(viaCcd.entries, "batch.bondOrderMatrix");
    const auto boUser = entryValues<float>(viaUser.entries, "batch.bondOrderMatrix");
    check(std::count(boCcd.begin(), boCcd.end(), 4.0f) > 0, "2_boltz2_" + code, "--ccd should perceive aromatic order 4");
    check(boUser == boCcd, "2_boltz2_" + code + "_bondOrderMatrix",
          "userCCD bondOrderMatrix diverged from --ccd under boltz2");

    const auto* plCcd = findEntry(viaCcd.entries, "batch.planarIndex");
    const auto* plUser = findEntry(viaUser.entries, "batch.planarIndex");
    check(plCcd == nullptr, "2_boltz2_" + code + "_planar_ccd", "--ccd should emit no bogus planarIndex");
    check(plUser == nullptr, "2_boltz2_" + code + "_planar_user", "userCCD emitted bogus planarIndex");
  };

  runCase("URA", kUraCcd);
  runCase("DMU", kDmuCcd);

  // Direct ComponentSource::get check across all three paths (user, crosslinkerComponent, --ccd).
  {
    ComponentSource cs(Args(Flags{"--ccd=" + ccdFile}));
    cs.rdkitBonds = true;
    cs.addUserCcd(kUraCcd);
    const Component fromUser = cs.get("URA");
    const Component fromFile = [&] {
      ComponentSource cs2(Args(Flags{"--ccd=" + ccdFile}));
      cs2.rdkitBonds = true;
      return cs2.get("URA");
    }();
    auto ordersOf = [](const Component& c) {
      std::vector<int> o;
      for (const auto& b : c.bonds) o.push_back(b.order);
      return o;
    };
    const auto userOrders = ordersOf(fromUser);
    const auto fileOrders = ordersOf(fromFile);
    check(userOrders == fileOrders, "2_cs_user_vs_file", "ComponentSource user vs file orders differ");
    check(std::count(userOrders.begin(), userOrders.end(), 4) == 6,
          "2_cs_ura_arom_count", "expected 6 aromatic ring bonds in URA");

    // Check literal dictionary orders against known values. A metal-metal QUAD
    // would take the non-organic early return, so use a synthetic parser case.
    cs.addUserCcd(R"cif(data_AR6
_chem_comp.id AR6
_chem_comp.name BENZENE
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C  1.4  0.0 0
C2 C  0.7  1.2 0
C3 C -0.7  1.2 0
C4 C -1.4  0.0 0
C5 C -0.7 -1.2 0
C6 C  0.7 -1.2 0
#
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
C1 C2 AROM Y
C2 C3 AROM Y
C3 C4 AROM Y
C4 C5 AROM Y
C5 C6 AROM Y
C6 C1 AROM Y
#
data_Q4X
_chem_comp.id Q4X
_chem_comp.name QUAD_TEST
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 0 0
C2 C 1 0 0
#
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 C2 QUAD
#
)cif");
    check(ordersOf(cs.get("AR6")) == std::vector<int>(6, 4), "2_cs_arom", "literal AROM bonds lost");
    check(ordersOf(cs.get("Q4X")) == std::vector<int>{4}, "2_cs_quad", "literal QUAD bond lost");

    // Crosslinker path parity with rdkitAromatic(parseCcdComponent(*crosslinkerComponent(...))).
    const std::string* phox = crosslinkerComponent("XL-PHOX");
    check(phox != nullptr, "2_cs_xl_exists", "XL-PHOX crosslinker missing");
    if (phox) {
      const Component got = cs.get("XL-PHOX");
      const Component want = chem::rdkitAromatic(parseCcdComponent(*phox));
      check(ordersOf(got) == ordersOf(want), "2_cs_xl_parity", "crosslinkerComponent path missed rdkitAromatic");
    }
  }
}

void test3ResolveFileFieldNulls(const TempDir& tmp) {
  using namespace lf::input;

  const std::string ligFile = "lig.cif";
  tmp.write(ligFile, kUraCcd);
  const std::string msaFile = "a.a3m";
  tmp.write(msaFile, ">q\nACDE\n>h1\nACDF\n");
  const std::string tplFile = "t.cif";
  tmp.write(tplFile,
      "data_tpl\n"
      "loop_\n"
      "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n"
      "_atom_site.pdbx_PDB_model_num\n"
      "ATOM 1 N N . ALA A 1 1 0 0 0 1 A 1\n"
      "ATOM 2 C CA . ALA A 1 1 1.4 0 0 1 A 1\n");
  const fs::path jobPath = tmp.dir / "job.json";

  // 3a. userCCD: null + userCCDPath: "lig.cif"
  {
    Json j = json(R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"userCCD":null,"userCCDPath":"lig.cif"})");
    resolveJson(j, jobPath, "alphafold3");
    check(j.get("userCCD") && j.get("userCCD")->isString() && j.get("userCCD")->s.find("data_URA") != std::string::npos,
          "3a_userccd_null_path", "userCCDPath not loaded into userCCD");
    check(j.get("userCCDPath") == nullptr, "3a_userccd_path_erased", "userCCDPath not erased");
  }

  // 3b. userCCD: "..." + userCCDPath: null
  {
    Json j = json(R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"userCCD":)" +
                  jsonQuote(kUraCcd) + R"(,"userCCDPath":null})");
    resolveJson(j, jobPath, "alphafold3");
    check(j.get("userCCD") && j.get("userCCD")->isString(), "3b_userccd_inline_path_null", "inline userCCD lost");
    check(j.get("userCCDPath") == nullptr, "3b_userccd_path_null_erased", "null userCCDPath not erased");
  }

  // 3c. unpairedMsa: null + unpairedMsaPath: "a.a3m"
  {
    Json j = json(R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE","unpairedMsa":null,"unpairedMsaPath":"a.a3m"}}]})");
    resolveJson(j, jobPath, "alphafold3");
    const auto& body = j.get("sequences")->a[0].o[0].second;
    check(body.get("unpairedMsa") && body.get("unpairedMsa")->isString() &&
          body.get("unpairedMsa")->s.find("ACDF") != std::string::npos,
          "3c_msa_null_path", "unpairedMsaPath not loaded");
    check(body.get("unpairedMsaPath") == nullptr, "3c_msa_path_erased", "unpairedMsaPath not erased");
  }

  // 3d. unpairedMsa: ">q\nACDE\n" + unpairedMsaPath: null
  {
    Json j = json(R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE","unpairedMsa":">q\nACDE\n","unpairedMsaPath":null}}]})");
    resolveJson(j, jobPath, "alphafold3");
    const auto& body = j.get("sequences")->a[0].o[0].second;
    check(body.get("unpairedMsa") && body.get("unpairedMsa")->isString(), "3d_msa_inline_path_null", "inline MSA lost");
    check(body.get("unpairedMsaPath") == nullptr, "3d_msa_path_null_erased", "null unpairedMsaPath not erased");
  }

  // 3e. template mmcif: null + mmcifPath: "t.cif", and mmcif: "..." + mmcifPath: null
  {
    Json j1 = json(R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE","templates":[{"mmcif":null,"mmcifPath":"t.cif","queryIndices":[0],"templateIndices":[0]}]}}]})");
    resolveJson(j1, jobPath, "alphafold3");
    const auto& t1 = j1.get("sequences")->a[0].o[0].second.get("templates")->a[0];
    check(t1.get("mmcif") && t1.get("mmcif")->isString() && t1.get("mmcifPath") == nullptr,
          "3e_tpl_null_path", "template mmcifPath not resolved");

    Json j2 = json(R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE","templates":[{"mmcif":"data_t\nloop_\n_atom_site.id\n1\n","mmcifPath":null,"queryIndices":[0],"templateIndices":[0]}]}}]})");
    resolveJson(j2, jobPath, "alphafold3");
    const auto& t2 = j2.get("sequences")->a[0].o[0].second.get("templates")->a[0];
    check(t2.get("mmcif") && t2.get("mmcif")->isString() && t2.get("mmcifPath") == nullptr,
          "3e_tpl_inline_path_null", "template null mmcifPath not erased");
  }

  // 3f. Control: unpairedMsa: null without unpairedMsaPath (and with unpairedMsaPath: null) MUST still refuse.
  {
    Json j1 = json(R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE","unpairedMsa":null}}]})");
    expectThrowsContains([&] { resolveJson(j1, jobPath, "alphafold3"); },
                         "requests a database search", "3f_unpairedMsa_null_refusal");

    Json j2 = json(R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE","unpairedMsa":null,"unpairedMsaPath":null}}]})");
    expectThrowsContains([&] { resolveJson(j2, jobPath, "alphafold3"); },
                         "requests a database search", "3f_both_null_refusal");
  }

  // 3g. Control: non-null inline + non-null path MUST still refuse.
  {
    Json j1 = json(R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE","unpairedMsa":"","unpairedMsaPath":"a.a3m"}}]})");
    expectThrowsContains([&] { resolveJson(j1, jobPath, "alphafold3"); },
                         "Use only one of unpairedMsa/unpairedMsaPath", "3g_both_msa_refusal");

    Json j2 = json(R"({"name":"t","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"userCCD":)" +
                   jsonQuote(kUraCcd) + R"(,"userCCDPath":"lig.cif"})");
    expectThrowsContains([&] { resolveJson(j2, jobPath, "alphafold3"); },
                         "Use only one of userCCD/userCCDPath", "3g_both_ccd_refusal");
  }
}

void test4ValidateMsaStockholmDot() {
  using lf::input::validateMsa;

  // 4a. Scalar path (< 16 chars): Stockholm/Infernal '.' insertion-column gaps add 0 to width.
  validateMsa(">q\nACGU\n>h1\nA.C..G.uU\n>h2\n...A-GU..\n", 4, "rna_scalar");
  expectThrowsContains([] { validateMsa(">q\nACGU\n>h1\nA.C..G.U\n", 5, "rna_scalar_len"); },
                       "aligned length", "4a_dot_not_counted_in_width");

  // 4b. SSE2 path (> 16 chars, dots at every boundary: 0, 1, 15, 16, 17, 31, 32, and >2048 chunk boundary).
  {
    const std::string query(40, 'A');
    std::string hit = ".A.CGTACGTACGTA.C.GTACGTACGTACG.T.ACGTACGTACGT";
    // Count aligned uppercase characters in hit:
    size_t aligned = 0;
    for (char c : hit) if ((c >= 'A' && c <= 'Z') || c == '-') ++aligned;
    validateMsa(">q\n" + std::string(aligned, 'A') + "\n>h\n" + hit + "\n", aligned, "rna_sse2");
    expectThrowsContains([&] { validateMsa(">q\n" + std::string(aligned, 'A') + "\n>h\n" + hit + "\n", aligned + 1, "rna_sse2_len"); },
                         "aligned length", "4b_sse2_dot_not_counted");

    // Long > 2100-char line crossing multiple 128x16 SSE2 chunks with dots and lowercase insertions.
    std::string longHit;
    size_t longAligned = 0;
    for (int i = 0; i < 2500; ++i) {
      if (i % 11 == 0) longHit.push_back('.');
      else if (i % 7 == 0) longHit.push_back('u');
      else if (i % 5 == 0) { longHit.push_back('-'); ++longAligned; }
      else { longHit.push_back("ACGU"[i & 3]); ++longAligned; }
    }
    validateMsa(">q\n" + std::string(longAligned, 'G') + "\n>h\n" + longHit + "\n", longAligned, "rna_long_sse2");
  }

  // 4c. Negative controls: other punctuation stays invalid in both scalar and SSE2 lanes.
  for (char bad : {'*', '?', '_', '/', ','}) {
    const std::string sShort = std::string(">q\nAC") + bad + "G\n";
    expectThrowsContains([&] { validateMsa(sShort, 4, "bad_scalar"); },
                         "invalid alignment character", std::string("4c_bad_scalar_") + bad);
    const std::string sLong = ">q\n" + std::string(20, 'A') + bad + std::string(20, 'C') + "\n";
    expectThrowsContains([&] { validateMsa(sLong, 41, "bad_sse2"); },
                         "invalid alignment character", std::string("4c_bad_sse2_") + bad);
  }
}

void test5JobFromJsonLiftedTemplateNulls() {
  // 5a. Lifted path accepts explicit null for queryIndices, templateIndices, coordinateTarget.
  {
    const std::string j = R"({
      "name": "tpl_nulls",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "sequences": [{"protein": {"id": "A", "sequence": "ACDE", "templates": [
        {"mmcif": "data_t\n", "queryIndices": null, "templateIndices": null, "coordinateTarget": null}
      ]}}]
    })";
    std::vector<std::vector<JobTemplate>> lifted;
    (void)jobFromJson(j, &lifted);
    check(lifted.size() == 1 && lifted[0].size() == 1, "5a_lifted_count", "expected 1 lifted template");
    if (lifted.size() == 1 && lifted[0].size() == 1) {
      check(!lifted[0][0].hasMapping, "5a_no_mapping", "expected hasMapping == false");
      check(!lifted[0][0].coordinateTarget, "5a_no_target", "expected coordinateTarget == false");
    }
  }

  // 5b. Parity between lifted != nullptr and lifted == nullptr (readTemplates) for null indices.
  {
    const std::string j = R"({
      "name": "tpl_parity",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "sequences": [{"protein": {"id": "A", "sequence": "ACDE", "templates": [
        {"mmcif": "data_t\n", "queryIndices": null, "templateIndices": null}
      ]}}]
    })";
    const Job direct = jobFromJson(j, nullptr);
    std::vector<std::vector<JobTemplate>> lifted;
    (void)jobFromJson(j, &lifted);
    check(direct.entities.size() == 1 && direct.entities[0].templ && !direct.entities[0].templ->hasMapping,
          "5b_direct", "direct path mismatch");
    check(lifted.size() == 1 && lifted[0].size() == 1 && !lifted[0][0].hasMapping, "5b_lifted", "lifted path mismatch");
  }

  // 5c. One index omitted and the other explicit null (both directions) on both paths.
  for (const char* tpl : {R"({"mmcif":"data_t\n","queryIndices":null})",
                          R"({"mmcif":"data_t\n","templateIndices":null})"}) {
    const std::string j = std::string(R"({"name":"t","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDE","templates":[)") +
                          tpl + "]}}]}";
    const Job direct = jobFromJson(j, nullptr);
    std::vector<std::vector<JobTemplate>> lifted;
    (void)jobFromJson(j, &lifted);
    check(direct.entities[0].templ && !direct.entities[0].templ->hasMapping &&
          lifted.size() == 1 && !lifted[0][0].hasMapping,
          "5c_one_null", "omitted + null should produce hasMapping == false");
  }

  // 5d. AF3 < 3.0.4 compat rule: queryIndices: [] && templateIndices: null -> hasMapping == true, empty mapping.
  {
    const std::string j = R"({
      "name": "tpl_af3_compat",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "sequences": [{"protein": {"id": "A", "sequence": "ACDE", "templates": [
        {"mmcif": "data_t\n", "queryIndices": [], "templateIndices": null}
      ]}}]
    })";
    const Job direct = jobFromJson(j, nullptr);
    std::vector<std::vector<JobTemplate>> lifted;
    (void)jobFromJson(j, &lifted);
    check(direct.entities[0].templ && direct.entities[0].templ->hasMapping && direct.entities[0].templ->mapping.empty(),
          "5d_compat_direct", "direct AF3 < 3.0.4 compat broken");
    check(lifted.size() == 1 && lifted[0].size() == 1 && lifted[0][0].hasMapping && lifted[0][0].mapping.empty(),
          "5d_compat_lifted", "lifted AF3 < 3.0.4 compat broken");
  }

  // 5e. Negative controls: mismatched non-empty + null indices, and non-bool coordinateTarget MUST still throw.
  {
    const std::string j1 = R"({"name":"t","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDE","templates":[{"mmcif":"data_t\n","queryIndices":[0],"templateIndices":null}]}}]})";
    std::vector<std::vector<JobTemplate>> lifted;
    expectThrowsContains([&] { (void)jobFromJson(j1, &lifted); },
                         "two lists of one length", "5e_nonempty_q_null_ti");

    const std::string j2 = R"({"name":"t","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDE","templates":[{"mmcif":"data_t\n","queryIndices":null,"templateIndices":[]}]}}]})";
    expectThrowsContains([&] { (void)jobFromJson(j2, &lifted); },
                         "two lists of one length", "5e_null_q_empty_ti");

    const std::string j3 = R"({"name":"t","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDE","templates":[{"mmcif":"data_t\n","coordinateTarget":"true"}]}}]})";
    expectThrowsContains([&] { (void)jobFromJson(j3, &lifted); },
                         "coordinateTarget must be boolean", "5e_bad_coordinateTarget");
  }
}

}  // namespace

int main() {
  TempDir tmp;
  runSection("1_openbind_atomize_links", [&] { test1OpenBindAtomizeLinks(tmp); });
  runSection("2_boltz2_rdkit_aromatic_userccd", [&] { test2Boltz2RdkitAromaticUserCcd(tmp); });
  runSection("3_resolve_file_field_nulls", [&] { test3ResolveFileFieldNulls(tmp); });
  runSection("4_validate_msa_stockholm_dot", [&] { test4ValidateMsaStockholmDot(); });
  runSection("5_job_lifted_template_nulls", [&] { test5JobFromJsonLiftedTemplateNulls(); });
  if (gFailures != 0) {
    std::fprintf(stderr, "af3_input_parity_safety_test: %d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("af3_input_parity_safety_test: ok\n");
  return 0;
}
