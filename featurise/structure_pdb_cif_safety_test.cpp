// Standalone offline regression tests for structure.h PDB/CIF safety fixes:
//   1. writeCif: Windows backslash path stem, quote/semicolon/space sanitization, empty stem default
//   2. pdbAtoms: occupancy parsing (blank -> 1.0, short lines, non-finite/NaN altLoc handling)
//   3. loadChainNames: trailing CR stripping on CRLF / CR-terminated chain_ids.txt
//   4. pdbLinks: stop at ENDMDL after model 1 and require 6-byte ATOM/HETATM with len >= 54
#include "../structure.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static fs::path makeTempDir(const std::string& tag) {
  const fs::path dir = fs::temp_directory_path() / ("cf_struct_pdb_cif_safety_" + tag);
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  return dir;
}

static std::string readAll(const fs::path& p) {
  std::ifstream in(p);
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

static void writeBin(const fs::path& p, const std::string& text) {
  std::ofstream out(p, std::ios::binary);
  out.write(text.data(), (std::streamsize)text.size());
  check(out.good(), "writeBin failed");
}

static void testWriteCifPathAndSanitize() {
  const fs::path dir = makeTempDir("cif");
  const fs::path sub = dir / "sub";
  fs::create_directories(sub);
  const std::vector<ScoreAtom> atoms = {{0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1}};
  const std::vector<float> coords = {1.f, 2.f, 3.f};

  // 1a. Windows-style backslash path separator must not leak into data_ / _entry.id.
  {
    const std::string winPath = sub.string() + "\\win_model.cif";
    writeCif(winPath, coords, nullptr, atoms);
    const std::string text = readAll(fs::path(winPath));
    check(text.rfind("data_win_model\n#\n_entry.id 'win_model'\n", 0) == 0,
          "writeCif backslash path stem");
  }

  // 1b. Quotes, semicolons, and whitespace in filename stem must be sanitized to '_'.
  {
    const fs::path weird = dir / "a'b;c d.cif";
    writeCif(weird.string(), coords, nullptr, atoms);
    const std::string text = readAll(weird);
    check(text.rfind("data_a_b_c_d\n#\n_entry.id 'a_b_c_d'\n", 0) == 0,
          "writeCif sanitize quote/semicolon/space");
  }

  // 1c. Empty stem (".cif") must default to "structure".
  {
    const fs::path dotCif = dir / ".cif";
    writeCif(dotCif.string(), coords, nullptr, atoms);
    const std::string text = readAll(dotCif);
    check(text.rfind("data_structure\n#\n_entry.id 'structure'\n", 0) == 0,
          "writeCif empty stem defaults to structure");
  }

  std::error_code ec;
  fs::remove_all(dir, ec);
}

static void testPdbAtomsOccupancy() {
  // 2a. NaN occupancy on all altLocs must not drop all altLoc atoms.
  {
    const std::string pdb =
        "ATOM      1  CA AALA A   1       1.000   2.000   3.000   NaN 20.00           C  \n"
        "ATOM      2  CA BALA A   1       4.000   5.000   6.000   NaN 20.00           C  \n";
    std::istringstream in(pdb);
    std::vector<float> coords;
    const auto atoms = pdbAtoms(in, &coords);
    check(atoms.size() == 1 && coords.size() == 3, "pdbAtoms NaN occupancy keeps one altLoc");
    check(coords[0] == 1.f && coords[1] == 2.f && coords[2] == 3.f,
          "pdbAtoms NaN tie selects first altLoc in name order");
  }

  // 2b. Finite occupancy beats NaN occupancy.
  {
    const std::string pdb =
        "ATOM      1  CA AALA A   1       1.000   2.000   3.000   NaN 20.00           C  \n"
        "ATOM      2  CA BALA A   1       4.000   5.000   6.000  0.40 20.00           C  \n";
    std::istringstream in(pdb);
    std::vector<float> coords;
    const auto atoms = pdbAtoms(in, &coords);
    check(atoms.size() == 1 && coords.size() == 3, "pdbAtoms finite vs NaN count");
    check(coords[0] == 4.f, "pdbAtoms finite occupancy beats NaN");
  }

  // 2c. Blank occupancy columns (55..60 spaces with len >= 60) must default to 1.0, beating 0.50.
  {
    const std::string pdb =
        "ATOM      1  CA AALA A   1       1.000   2.000   3.000       20.00           C  \n"
        "ATOM      2  CA BALA A   1       4.000   5.000   6.000  0.50 20.00           C  \n";
    std::istringstream in(pdb);
    std::vector<float> coords;
    const auto atoms = pdbAtoms(in, &coords);
    check(atoms.size() == 1 && coords.size() == 3, "pdbAtoms blank vs 0.50 count");
    check(coords[0] == 1.f, "pdbAtoms blank occupancy defaults to 1.0");
  }

  // 2d. Normal occupancy comparison still picks highest mean occupancy.
  {
    const std::string pdb =
        "ATOM      1  CA AALA A   1       1.000   2.000   3.000  0.30 20.00           C  \n"
        "ATOM      2  CA BALA A   1       4.000   5.000   6.000  0.70 20.00           C  \n";
    std::istringstream in(pdb);
    std::vector<float> coords;
    const auto atoms = pdbAtoms(in, &coords);
    check(atoms.size() == 1 && coords[0] == 4.f, "pdbAtoms normal highest occupancy");
  }
}

static void testLoadChainNamesCrlf() {
  const fs::path dir = makeTempDir("chains");
  writeBin(dir / "chain_ids.txt", "H\r\nL\r\n\r\nAG\r");
  loadChainNames(dir.string());
  const auto& names = chainNames();
  check(names.size() == 3, "loadChainNames skips blank CRLF line");
  check(names[0] == "H" && names[1] == "L" && names[2] == "AG",
        "loadChainNames strips trailing CR");
  chainNames().clear();
  std::error_code ec;
  fs::remove_all(dir, ec);
}

static void testPdbLinksMultiModelAndStrict() {
  const fs::path dir = makeTempDir("links");

  // 4a. Multi-MODEL PDB: Pass 2 must stop at ENDMDL once atoms were read so Model 2 does not drop links.
  {
    const std::string pdb =
        "MODEL        1\n"
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \n"
        "HETATM    2  C1  LIG B   1       1.500   0.000   0.000  1.00 50.00           C  \n"
        "ENDMDL\n"
        "MODEL        2\n"
        "ATOM      1  CA  ALA A   1       0.100   0.000   0.000  1.00 50.00           C  \n"
        "HETATM    2  C1  LIG B   1       1.600   0.000   0.000  1.00 50.00           C  \n"
        "ENDMDL\n"
        "LINK         CA  ALA A   1                 C1  LIG B   1     1555   1555  1.50\n"
        "END\n";
    const fs::path p = dir / "multi.pdb";
    writeBin(p, pdb);
    std::istringstream in(pdb);
    std::vector<float> coords;
    const auto atoms = pdbAtoms(in, &coords);
    const auto links = pdbLinks(p.string());
    check(atoms.size() == 2, "multi-MODEL pdbAtoms keeps model 1");
    check(links.size() == 1 && links[0].first == 0 && links[0].second == 1,
          "pdbLinks stops at ENDMDL and preserves model 1 link");
  }

  // 4b. Short lines (< 54 bytes) and non-6-byte "ATOMXX" lines must not shift pdbLinks atom indices.
  {
    const std::string pdb =
        "ATOM      1  N   ALA A   1 \n"
        "ATOMXX    2  O   ALA A   1       0.000   0.000   0.000  1.00 50.00           O  \n"
        "ATOM      3  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \n"
        "HETATM    4  C1  LIG B   1       1.500   0.000   0.000  1.00 50.00           C  \n"
        "LINK         CA  ALA A   1                 C1  LIG B   1     1555   1555  1.50\n"
        "END\n";
    const fs::path p = dir / "strict.pdb";
    writeBin(p, pdb);
    std::istringstream in(pdb);
    std::vector<float> coords;
    const auto atoms = pdbAtoms(in, &coords);
    const auto links = pdbLinks(p.string());
    check(atoms.size() == 2, "pdbAtoms skips short and ATOMXX lines");
    check(links.size() == 1 && links[0].first == 0 && links[0].second == 1,
          "pdbLinks matches 6-byte ATOM/HETATM at len >= 54");
    const fs::path cifOut = dir / "strict.cif";
    writeCif(cifOut.string(), coords, nullptr, atoms, links);
    check(readAll(cifOut).find("_struct_conn.conn_type_id") != std::string::npos,
          "writeCif accepts aligned pdbLinks indices");
  }

  std::error_code ec;
  fs::remove_all(dir, ec);
}

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? std::string(argv[1]) : std::string("all");
  auto run = [&](const char* name, const std::function<void()>& fn) {
    if (only == "all" || only == name) fn();
  };
  run("writeCif", testWriteCifPathAndSanitize);
  run("pdbAtoms", testPdbAtomsOccupancy);
  run("loadChainNames", testLoadChainNamesCrlf);
  run("pdbLinks", testPdbLinksMultiModelAndStrict);
  std::printf("PASS structure_pdb_cif_safety_test (%s)\n", only.c_str());
  return 0;
}
