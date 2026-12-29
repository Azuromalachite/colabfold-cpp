// Standalone offline regression tests for chemistry, stereo, chain-ID, and mmCIF fixes:
//   1. featurise/chem.h (rdkitCleanUp): prevent O=N#N double conversion while preserving azides (CN=N#N).
//   2. featurise/input_stereo.h (validateStereo): accept QUAD bond order and rank QUAD > TRIP in CipRanker.
//   3. featurise/ofold_features.h & featurise/bioemu2_export.h: avoid mixed multi-/single-char PDB chain
//      collisions (e.g. ["H1", "A"]) in PDB ATOM/LINK records and BioEmu-2 --propagate-from.
//   4. rfd4p/src/oracle.h (refoldCif) & structure.h (writeCif): guard all 3 coordinate axes + pLDDT and
//      omit empty loop_ in refoldCif; reject non-finite coords/B-factors, enforce '.' decimal separator,
//      handle '/' and '\\' path separators, and default empty stems to "structure" in writeCif.
//
// Build & run (Linux GCC 16; on Windows MinGW add POSIX shim flags for upstream headers;
// -D_GLIBCXX_ASSERTIONS preserves featurise/entries.h's sizeof(Entries::E) <= 112 static_assert):
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -pthread -Irfd4p/src -Ifeaturise featurise/chem_chain_cif_safety_test.cpp -ldl -o /tmp/chem_chain_cif_safety_test
//   /tmp/chem_chain_cif_safety_test

#include "chem.h"
#include "input_stereo.h"
#include "ofold_features.h"
#include "bioemu2_export.h"
#include "../structure.h"
#include "../rfd4p/featurise/oracle_test_cpu/generate.cuh"
#define RFD4P_GENERATE_STUB_INCLUDED
#include "../rfd4p/src/oracle.h"

#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Fn>
void requireThrowsContains(Fn&& fn, const std::string& needle, const std::string& label) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    if (needle.empty() || std::string(e.what()).find(needle) != std::string::npos) return;
    std::cerr << "FAIL [" << label << "]: expected error containing \"" << needle
              << "\", got: " << e.what() << "\n";
    std::exit(1);
  }
  std::cerr << "FAIL [" << label << "]: expected std::runtime_error, got none\n";
  std::exit(1);
}

std::string slurp(const fs::path& p) {
  std::ifstream f(p);
  require(f.good(), "failed to open " + p.string());
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

void dumpText(const fs::path& p, const std::string& text) {
  std::ofstream f(p, std::ios::binary);
  require(f.good(), "failed to write " + p.string());
  f << text;
}

std::string jsonQuoteStr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (c == '\n') o += "\\n";
    else o += c;
  }
  return o + "\"";
}

std::vector<float> entryFloats(const lf::Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) {
    if (e.name == name) {
      std::vector<float> values(e.size());
      if (!values.empty()) std::memcpy(values.data(), e.data(), e.size() * sizeof(float));
      return values;
    }
  }
  throw std::runtime_error("missing entry " + name);
}

struct TempDirGuard {
  fs::path dir;
  TempDirGuard() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = fs::temp_directory_path() / ("cf_chem_chain_cif_test_" + std::to_string(stamp));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDirGuard() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

struct LocaleGuard {
  std::string saved;
  LocaleGuard() {
    const char* cur = std::setlocale(LC_NUMERIC, nullptr);
    saved = cur ? cur : "C";
  }
  ~LocaleGuard() { std::setlocale(LC_NUMERIC, saved.c_str()); }
};

// 1. featurise/chem.h: rdkitCleanUp must not double-convert O=N#N into [O-][N+]=[N-].
void testChemRdkitCleanUp() {
  {
    const lf::chem::Graph g = lf::chem::parseSmiles("O=N#N");
    require(g.atoms.size() == 3 && g.bonds.size() == 2, "O=N#N atom/bond count");
    require(g.atoms[0].symbol == "O" && g.atoms[1].symbol == "N" && g.atoms[2].symbol == "N",
            "O=N#N elements");
    require(g.atoms[0].charge == -1 && g.atoms[1].charge == 1 && g.atoms[2].charge == 0,
            "O=N#N charges must be [-1, +1, 0]");
    const int netCharge = g.atoms[0].charge + g.atoms[1].charge + g.atoms[2].charge;
    require(netCharge == 0, "O=N#N net charge must be 0");
    require(g.bonds[0].order == 1.0 && g.bonds[1].order == 3.0,
            "O=N#N bond orders must be [1, 3]");
    for (size_t i = 0; i < g.atoms.size(); ++i)
      require(g.atoms[i].hydrogens == 0, "O=N#N must have 0 hydrogens on every atom");
  }
  {
    // Reversed atom order N#N=O must yield the exact same [O-][N+]#N bonding and neutrality.
    const lf::chem::Graph g = lf::chem::parseSmiles("N#N=O");
    require(g.atoms.size() == 3 && g.bonds.size() == 2, "N#N=O atom/bond count");
    require(g.atoms[0].charge == 0 && g.atoms[1].charge == 1 && g.atoms[2].charge == -1,
            "N#N=O charges must be [0, +1, -1]");
    require(g.bonds[0].order == 3.0 && g.bonds[1].order == 1.0,
            "N#N=O bond orders must be [3, 1]");
    for (size_t i = 0; i < g.atoms.size(); ++i)
      require(g.atoms[i].hydrogens == 0, "N#N=O must have 0 hydrogens");
  }
  {
    // Positive control: azides CN=N#N must still convert N#N -> [N+]=[N-].
    const lf::chem::Graph g = lf::chem::parseSmiles("CN=N#N");
    require(g.atoms.size() == 4 && g.bonds.size() == 3, "CN=N#N atom/bond count");
    require(g.atoms[0].charge == 0 && g.atoms[1].charge == 0 &&
            g.atoms[2].charge == 1 && g.atoms[3].charge == -1,
            "CN=N#N charges must be [0, 0, +1, -1]");
    require(g.bonds[0].order == 1.0 && g.bonds[1].order == 2.0 && g.bonds[2].order == 2.0,
            "CN=N#N bond orders must be [1, 2, 2]");
    require(g.atoms[0].hydrogens == 3 && g.atoms[1].hydrogens == 0 &&
            g.atoms[2].hydrogens == 0 && g.atoms[3].hydrogens == 0,
            "CN=N#N hydrogen counts");
  }
  {
    // Positive control: nitro C[N](=O)=O still converts one N=O -> [N+][O-].
    const lf::chem::Graph g = lf::chem::parseSmiles("C[N](=O)=O");
    require(g.atoms.size() == 4, "nitro atom count");
    int net = 0;
    for (const auto& a : g.atoms) net += a.charge;
    require(net == 0 && g.atoms[1].charge == 1, "nitro neutrality and N+ charge");
  }
  std::cout << "PASS 1: chem.h rdkitCleanUp O=N#N + azide controls\n";
}

// 2. featurise/input_stereo.h: validateStereo must accept QUAD bond order and rank QUAD > TRIP in CipRanker.
void testInputStereoQuadBond() {
  // 2a. Non-stereo metal-metal quadruple bond CCD (e.g. Mo2 dimer).
  const std::string quadMetalCcd =
      "data_MOQ\n"
      "_chem_comp.id MOQ\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "MO1 MO 0 N 0.0 0.0 0.0\n"
      "MO2 MO 0 N 2.1 0.0 0.0\n"
      "loop_\n"
      "_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
      "MO1 MO2 QUAD\n";
  lf::input::validateStereo(lf::input::cif(quadMetalCcd));

  // 2b. Stereocentre distinguishing a QUAD-bonded substituent from a TRIP-bonded substituent:
  //     C1 at (0,0,0) bonded to:
  //       MO1 at (1,0,0) --QUAD-- MO2 (sphere 2: 4x Mo)   -> priority 1
  //       MO3 at (0,1,0) --TRIP-- MO4 (sphere 2: 3x Mo)   -> priority 2
  //       CL1 at (0,0,1)                                  -> priority 3
  //       H1  at (-1,-1,-1)                               -> priority 4
  //     det(MO1-H1, MO3-H1, CL1-H1) = det((2,1,1), (1,2,1), (1,1,2)) = +4 > 0 -> geometry S.
  auto makeQuadStereoCcd = [](const char* stereoLabel) {
    return std::string(
        "data_QST\n"
        "_chem_comp.id QST\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_stereo_config\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "C1 C 0 ") + stereoLabel + " 0.0 0.0 0.0\n"
        "MO1 MO 0 N 1.0 0.0 0.0\n"
        "MO2 MO 0 N 3.1 0.0 0.0\n"
        "MO3 MO 0 N 0.0 1.0 0.0\n"
        "MO4 MO 0 N 0.0 3.1 0.0\n"
        "CL1 CL 0 N 0.0 0.0 1.0\n"
        "H1 H 0 N -1.0 -1.0 -1.0\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
        "C1 MO1 SING\n"
        "MO1 MO2 QUAD\n"
        "C1 MO3 SING\n"
        "MO3 MO4 TRIP\n"
        "C1 CL1 SING\n"
        "C1 H1 SING\n";
  };
  lf::input::validateStereo(lf::input::cif(makeQuadStereoCcd("S")));
  requireThrowsContains([&] { lf::input::validateStereo(lf::input::cif(makeQuadStereoCcd("R"))); },
                        "conflicts with its reference geometry", "QUAD CipRanker rejects inverted R");

  // 2c. Unknown bond orders must still be rejected.
  const std::string badOrderCcd =
      "data_BAD\n"
      "_chem_comp.id BAD\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0 N 0.0 0.0 0.0\n"
      "C2 C 0 N 1.5 0.0 0.0\n"
      "loop_\n"
      "_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
      "C1 C2 BOGUS\n";
  requireThrowsContains([&] { lf::input::validateStereo(lf::input::cif(badOrderCcd)); },
                        "Cannot validate CCD bond order BOGUS", "reject unknown bond order");
  std::cout << "PASS 2: input_stereo.h QUAD bond order + CipRanker priority\n";
}

// Helper: extract distinct chain characters in order of appearance from PDB ATOM/HETATM lines, plus LINK lines.
void inspectPdbChainsAndLinks(const std::string& pdb, std::vector<char>& chainOrder,
                              std::vector<std::string>& linkLines) {
  chainOrder.clear();
  linkLines.clear();
  std::istringstream ss(pdb);
  std::string line;
  while (std::getline(ss, line)) {
    if (line.size() >= 22 && (line.rfind("ATOM  ", 0) == 0 || line.rfind("HETATM", 0) == 0)) {
      const char ch = line[21];
      if (chainOrder.empty() || chainOrder.back() != ch) chainOrder.push_back(ch);
    } else if (line.rfind("LINK", 0) == 0) {
      linkLines.push_back(line);
    }
  }
}

std::string makeGlyFramePdb(char chain, int xBase) {
  static const char* kNames[4] = {"N", "CA", "C", "O"};
  std::string out;
  for (int i = 0; i < 4; ++i) {
    char line[128];
    std::snprintf(line, sizeof line, "ATOM  %5d %-4s GLY %c%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n",
                  xBase + i, kNames[i], chain, 1, (double)(xBase + i), 0.0, 1.0);
    out += line;
  }
  return out;
}

// 3. ofold_features.h & bioemu2_export.h: mixed multi-char + single-char chain IDs (e.g. ["H1", "A"])
//    must use positional PDB chain letters ('A', 'B') without colliding on 'A'.
void testMixedChainIdCollision(const fs::path& tmpDir) {
  const std::string minimalGlyCcd =
      "data_GLY\n#\n"
      "_chem_comp.id GLY\n"
      "_chem_comp.type 'L-PEPTIDE LINKING'\n"
      "_chem_comp.mon_nstd_parent_comp_id ?\n#\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "N N N 0.0 -0.966 0.493 1.500\n"
      "CA C N 0.0 0.257 0.418 0.692\n"
      "C C N 0.0 -0.094 0.017 -0.716\n"
      "O O N 0.0 -1.056 -0.682 -0.923\n"
      "OXT O Y 0.0 0.661 0.439 -1.742\n#\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      "N CA\nCA C\nC O\nC OXT\n#\n";

  // 3a. OFold: ["H1", "A"] with declared cross-chain bond [["H1", 1, "CA"], ["A", 1, "CA"]].
  {
    const fs::path jobPath = tmpDir / "ofold_mixed.json";
    const std::string jobJson =
        R"({"name":"mix","dialect":"alphafold3","version":2,"modelSeeds":[1],)"
        R"("sequences":[{"protein":{"id":["H1","A"],"sequence":"G"}}],)"
        R"("bondedAtomPairs":[[["H1",1,"CA"],["A",1,"CA"]]],)"
        R"("userCCD":)" + jsonQuoteStr(minimalGlyCcd) + "}";
    dumpText(jobPath, jobJson);
    const lf::OfoldExport exp =
        lf::exportOfold(lf::Args({"out", "--no-weights", "--family=ofold", "--job=" + jobPath.string()}));
    require(exp.chainIds.size() == 2 && exp.chainIds[0] == "H1" && exp.chainIds[1] == "A",
            "OFold chainIds preserved");
    std::vector<char> chains;
    std::vector<std::string> linkLines;
    inspectPdbChainsAndLinks(exp.pdb, chains, linkLines);
    require(chains.size() == 2 && chains[0] == 'A' && chains[1] == 'B',
            "OFold mixed chain IDs must map positionally to A and B");
    require(linkLines.size() == 1 && linkLines[0].size() > 51 &&
            linkLines[0][21] == 'A' && linkLines[0][51] == 'B',
            "OFold LINK record must connect distinct chains A and B");
    const fs::path pdbPath = tmpDir / "ofold_mixed.pdb";
    dumpText(pdbPath, exp.pdb);
    const auto parsedLinks = pdbLinks(pdbPath.string());
    require(parsedLinks.size() == 1 && parsedLinks[0].first != parsedLinks[0].second,
            "OFold pdbLinks must resolve the cross-chain LINK without collision");
  }

  // 3b. OFold control: all-single-char chain IDs ["H", "L"] keep their own letters.
  {
    const fs::path jobPath = tmpDir / "ofold_single.json";
    const std::string jobJson =
        R"({"name":"sng","dialect":"alphafold3","version":2,"modelSeeds":[1],)"
        R"("sequences":[{"protein":{"id":["H","L"],"sequence":"G"}}],)"
        R"("userCCD":)" + jsonQuoteStr(minimalGlyCcd) + "}";
    dumpText(jobPath, jobJson);
    const lf::OfoldExport exp =
        lf::exportOfold(lf::Args({"out", "--no-weights", "--family=ofold", "--job=" + jobPath.string()}));
    std::vector<char> chains;
    std::vector<std::string> linkLines;
    inspectPdbChainsAndLinks(exp.pdb, chains, linkLines);
    require(chains.size() == 2 && chains[0] == 'H' && chains[1] == 'L',
            "OFold all-single-char chain IDs must preserve H and L");
  }

  // 3c. BioEmu-2: ["H1", "A"] export PDB + LINK + round-trip --propagate-from PDB.
  {
    const fs::path jobPath = tmpDir / "bioemu2_mixed.json";
    const std::string jobJson =
        R"({"name":"bmix","modelSeeds":[1],)"
        R"("sequences":[{"protein":{"id":["H1","A"],"sequence":"G"}}],)"
        R"("bondedAtomPairs":[[["H1",1,"CA"],["A",1,"CA"]]]})";
    dumpText(jobPath, jobJson);
    const lf::Bioemu2Export exp =
        lf::exportBioemu2(lf::Args({(tmpDir / "b_out").string(), "--job=" + jobPath.string()}));
    std::vector<char> chains;
    std::vector<std::string> linkLines;
    inspectPdbChainsAndLinks(exp.pdb, chains, linkLines);
    require(chains.size() == 2 && chains[0] == 'A' && chains[1] == 'B',
            "BioEmu-2 mixed chain IDs must map positionally to A and B");
    require(linkLines.size() == 1 && linkLines[0].size() > 51 &&
            linkLines[0][21] == 'A' && linkLines[0][51] == 'B',
            "BioEmu-2 LINK record must connect distinct chains A and B");
    const fs::path pdbPath = tmpDir / "bioemu2_mixed.pdb";
    dumpText(pdbPath, exp.pdb);
    const auto parsedLinks = pdbLinks(pdbPath.string());
    require(parsedLinks.size() == 1 && parsedLinks[0].first != parsedLinks[0].second,
            "BioEmu-2 pdbLinks must resolve the cross-chain LINK without collision");

    // Propagate from a 2-chain PDB matching BioEmu-2's positional A/B chain letters.
    const fs::path framePath = tmpDir / "frame_ab.pdb";
    dumpText(framePath, makeGlyFramePdb('A', 10) + makeGlyFramePdb('B', 30) + "END\n");
    const lf::Bioemu2Export prop = lf::exportBioemu2(
        lf::Args({(tmpDir / "b_prop").string(), "--job=" + jobPath.string(),
                  "--propagate-from=" + framePath.string()}));
    const std::vector<float> x0 = entryFloats(prop.entries, "x0");
    require(x0.size() >= 24 && x0[0] == 10.0f && x0[12] == 30.0f,
            "BioEmu-2 --propagate-from must map H1->A (x=10) and A->B (x=30) distinctly");
  }

  // 3d. BioEmu-2 control: all-single-char ["H", "L"] keeps H and L in export and --propagate-from.
  {
    const fs::path jobPath = tmpDir / "bioemu2_single.json";
    dumpText(jobPath, R"({"name":"bsng","modelSeeds":[1],"sequences":[{"protein":{"id":["H","L"],"sequence":"G"}}]})");
    const fs::path framePath = tmpDir / "frame_hl.pdb";
    dumpText(framePath, makeGlyFramePdb('H', 10) + makeGlyFramePdb('L', 40) + "END\n");
    const lf::Bioemu2Export prop = lf::exportBioemu2(
        lf::Args({(tmpDir / "b_hl").string(), "--job=" + jobPath.string(),
                  "--propagate-from=" + framePath.string()}));
    std::vector<char> chains;
    std::vector<std::string> linkLines;
    inspectPdbChainsAndLinks(prop.pdb, chains, linkLines);
    require(chains.size() == 2 && chains[0] == 'H' && chains[1] == 'L',
            "BioEmu-2 all-single-char chain IDs must preserve H and L");
    const std::vector<float> x0 = entryFloats(prop.entries, "x0");
    require(x0.size() >= 24 && x0[0] == 10.0f && x0[12] == 40.0f,
            "BioEmu-2 --propagate-from must map H->H (x=10) and L->L (x=40)");
  }
  std::cout << "PASS 3: ofold_features.h & bioemu2_export.h mixed chain-ID collision fixes\n";
}

// 4. rfd4p/src/oracle.h (refoldCif) & structure.h (writeCif) safety fixes.
void testRefoldCifAndWriteCif(const fs::path& tmpDir) {
  const double dNan = std::numeric_limits<double>::quiet_NaN();
  const double dInf = std::numeric_limits<double>::infinity();
  const float fNan = std::numeric_limits<float>::quiet_NaN();
  const float fInf = std::numeric_limits<float>::infinity();

  // 4a. refoldCif: filter non-finite Y/Z, clamp non-finite pLDDT to 0.00, omit empty loop_.
  {
    rfd4p::metrics::Array d;
    d.n = 4;
    d.isPolymer = {1, 1, 1, 0};
    d.element = {"N", "C", "C", "O"};
    d.atomName = {"N", "CA", "C", "O1'"};
    d.resName = {"ALA", "ALA", "ALA", "LIG"};
    d.chainId = {"A", "A", "A", "B"};
    d.resId = {1, 1, 1, 1};
    const std::vector<double> coord = {
        1.0, 2.0, 3.0,      // valid, pLDDT = NaN -> B must become 0.00
        4.0, dNan, 6.0,     // finite x, non-finite y -> must be skipped
        7.0, 8.0, dInf,     // finite x/y, non-finite z -> must be skipped
        9.0, 10.0, 11.0     // valid, pLDDT = +Inf -> B must become 0.00
    };
    const std::vector<double> plddt = {dNan, 90.0, 85.0, dInf};
    const std::string cif = rfd4p::oracle::refoldCif(d, coord, plddt);
    require(cif.find("loop_\n") != std::string::npos, "refoldCif non-empty must emit loop_");
    require(cif.find("nan") == std::string::npos && cif.find("NaN") == std::string::npos &&
            cif.find("inf") == std::string::npos && cif.find("Inf") == std::string::npos,
            "refoldCif must never emit nan/inf tokens");
    require(cif.find("ATOM 1 N N . ALA A 1 ? 1.000 2.000 3.000 1.00 0.00 1 A 1\n") != std::string::npos,
            "refoldCif row 1 with guarded NaN pLDDT -> 0.00");
    require(cif.find("HETATM 4 O \"O1'\" . LIG B . ? 9.000 10.000 11.000 1.00 0.00 1 B 1\n") != std::string::npos,
            "refoldCif row 4 with guarded Inf pLDDT -> 0.00");
    require(cif.find("ATOM 2 ") == std::string::npos && cif.find("ATOM 3 ") == std::string::npos,
            "refoldCif must omit atoms with non-finite Y or Z");

    // All atoms non-finite -> must omit loop_ header completely.
    const std::vector<double> allBad = {
        dNan, 0.0, 0.0,
        0.0, dNan, 0.0,
        0.0, 0.0, -dInf,
        dInf, 1.0, 2.0
    };
    const std::string emptyCif = rfd4p::oracle::refoldCif(d, allBad, plddt);
    require(emptyCif == "data_refold\n#\n" && emptyCif.find("loop_") == std::string::npos,
            "refoldCif with 0 emitted rows must omit loop_ header");
  }

  // 4b. writeCif: reject non-finite coordinates and B-factors cleanly before creating output file.
  {
    const ScoreAtom atom{0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1};
    const float goodB = 85.0f;
    const fs::path badX = tmpDir / "bad_x.cif";
    requireThrowsContains([&] { writeCif(badX.string(), {fNan, 0.f, 0.f}, &goodB, {atom}); },
                          "nonfinite", "writeCif rejects NaN X");
    require(!fs::exists(badX), "writeCif must not leave file on NaN X");

    const fs::path badY = tmpDir / "bad_y.cif";
    requireThrowsContains([&] { writeCif(badY.string(), {0.f, fInf, 0.f}, &goodB, {atom}); },
                          "nonfinite", "writeCif rejects +Inf Y");
    require(!fs::exists(badY), "writeCif must not leave file on +Inf Y");

    const fs::path badZ = tmpDir / "bad_z.cif";
    requireThrowsContains([&] { writeCif(badZ.string(), {0.f, 0.f, -fInf}, &goodB, {atom}); },
                          "nonfinite", "writeCif rejects -Inf Z");
    require(!fs::exists(badZ), "writeCif must not leave file on -Inf Z");

    const fs::path badB = tmpDir / "bad_b.cif";
    const float nanB = fNan, infB = fInf;
    requireThrowsContains([&] { writeCif(badB.string(), {1.f, 2.f, 3.f}, &nanB, {atom}); },
                          "nonfinite", "writeCif rejects NaN B-factor");
    require(!fs::exists(badB), "writeCif must not leave file on NaN B-factor");
    requireThrowsContains([&] { writeCif(badB.string(), {1.f, 2.f, 3.f}, &infB, {atom}); },
                          "nonfinite", "writeCif rejects Inf B-factor");
    require(!fs::exists(badB), "writeCif must not leave file on Inf B-factor");
  }

  // 4c. writeCif: empty entry stem (/.cif) defaults to "structure", and '\\' separator is stripped.
  {
    const ScoreAtom atom{0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1};
    const float b = 90.0f;

    const fs::path dotCif = tmpDir / ".cif";
    writeCif(dotCif.string(), {1.f, 2.f, 3.f}, &b, {atom});
    const std::string dotText = slurp(dotCif);
    require(dotText.rfind("data_structure\n#\n_entry.id 'structure'\n", 0) == 0,
            "writeCif empty stem (/.cif) must default to 'structure'");

    // Create sub/ so "<tmpDir>/sub\\win_stem.cif" opens cleanly on both Windows and Linux.
    fs::create_directories(tmpDir / "sub");
    const std::string winPath = (tmpDir / "sub").string() + "\\win_stem.cif";
    writeCif(winPath, {1.f, 2.f, 3.f}, &b, {atom});
    const std::string winText = slurp(fs::path(winPath));
    require(winText.rfind("data_win_stem\n#\n_entry.id 'win_stem'\n", 0) == 0,
            "writeCif must strip backslash path separators for data_ and _entry.id");
  }

  // 4d. structure_detail::appendFixed3 / appendFixed2: locale-independent '.' decimal separator on snprintf fallback.
  {
    LocaleGuard guard;
    const char* commaLocales[] = {
        "de_DE.UTF-8", "de_DE", "fr_FR.UTF-8", "fr_FR",
        "German_Germany.1252", "French_France.1252", "de-DE"
    };
    bool activatedCommaLocale = false;
    for (const char* loc : commaLocales) {
      if (std::setlocale(LC_NUMERIC, loc) != nullptr) {
        const std::lconv* lc = std::localeconv();
        if (lc && lc->decimal_point && lc->decimal_point[0] == ',') {
          activatedCommaLocale = true;
          break;
        }
      }
    }
    // Exercise both half-way ties (0.0005f, 0.005f) and |v| > 1e6 (1234567.25f) that hit the snprintf fallback.
    std::string f3a, f3b, f2a, f2b;
    structure_detail::appendFixed3(f3a, 0.0005f);
    structure_detail::appendFixed3(f3b, -1234567.25f);
    structure_detail::appendFixed2(f2a, 0.005f);
    structure_detail::appendFixed2(f2b, 1234567.25f);
    for (const std::string* s : {&f3a, &f3b, &f2a, &f2b}) {
      require(s->find('.') != std::string::npos && s->find(',') == std::string::npos,
              "appendFixed fallback must always use '.' decimal separator: got " + *s);
    }
    require(f3b == "-1234567.250" && f2b == "1234567.25",
            "appendFixed fallback values must be exact under active locale");
    if (activatedCommaLocale) {
      const ScoreAtom atom{0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1};
      const float bigB = 1234567.25f;
      const fs::path locPath = tmpDir / "locale_test.cif";
      writeCif(locPath.string(), {0.0005f, -1234567.25f, 1.25f}, &bigB, {atom});
      const std::string locText = slurp(locPath);
      require(locText.find("-1234567.250") != std::string::npos &&
              locText.find("1234567.25") != std::string::npos &&
              locText.find(',') == std::string::npos,
              "writeCif must emit '.' decimal points even under comma LC_NUMERIC");
    }
  }
  std::cout << "PASS 4: oracle.h refoldCif & structure.h writeCif safety fixes\n";
}

}  // namespace

int main() {
  TempDirGuard tmp;
  testChemRdkitCleanUp();
  testInputStereoQuadBond();
  testMixedChainIdCollision(tmp.dir);
  testRefoldCifAndWriteCif(tmp.dir);
  std::cout << "ALL chem_chain_cif_safety_test checks passed\n";
  return 0;
}
