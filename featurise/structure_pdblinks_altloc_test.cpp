// Standalone collecting-assertion ASan/UBSan regression test for structure.h:
//   1. pdbLinks() Pass 2 record acceptance (coords/resSeq) and per-residue altLoc resolution matching pdbAtoms().
//   2. outputChainLabel() with asym <= 0 (including INT_MIN without signed-integer-overflow UB).
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -I. featurise/structure_pdblinks_altloc_test.cpp -o /tmp/structure_pdblinks_altloc_test
#include "../structure.h"

#include <climits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

template <class Fn>
void checkNoCrashIsolated(Fn&& fn, const char* msg) {
#ifndef _WIN32
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid == 0) {
    try {
      const bool ok = fn();
      _exit(ok ? 0 : 2);
    } catch (...) {
      _exit(3);
    }
  }
  int status = 0;
  if (pid < 0 || waitpid(pid, &status, 0) != pid) {
    check(false, msg);
    return;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::fprintf(stderr, "FAIL: %s (child status=%d exited=%d code=%d sig=%d)\n",
                 msg, status, (int)WIFEXITED(status),
                 WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                 WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    ++gFails;
  }
#else
  bool ok = false;
  try {
    ok = fn();
  } catch (...) {
    ok = false;
  }
  check(ok, msg);
#endif
}

void writeText(const fs::path& p, const std::string& text) {
  std::ofstream out(p, std::ios::binary);
  out.write(text.data(), (std::streamsize)text.size());
  check(out.good(), "writeText succeeded");
}

std::string readAll(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / "cf_structure_pdblinks_altloc_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);

  // 1. outputChainLabel with asym <= 0 (especially INT_MIN) must return "" without UB.
  {
    const std::vector<std::string> custom = {"H", "L"};
    checkNoCrashIsolated([&] { return outputChainLabel(INT_MIN, custom).empty(); },
                         "outputChainLabel(INT_MIN, custom) returns empty without UB");
    checkNoCrashIsolated([&] { return outputChainLabel(INT_MIN, {}).empty(); },
                         "outputChainLabel(INT_MIN, {}) returns empty without UB");
    check(outputChainLabel(0, custom).empty(), "outputChainLabel(0) returns empty");
    check(outputChainLabel(-5, custom).empty(), "outputChainLabel(-5) returns empty");
    check(outputChainLabel(1, custom) == "H", "outputChainLabel(1, custom) == H");
    check(outputChainLabel(2, custom) == "L", "outputChainLabel(2, custom) == L");
    check(outputChainLabel(3, custom) == "C", "outputChainLabel(3, custom) == C");
    check(outputChainLabel(1, {}) == "A" && outputChainLabel(26, {}) == "Z" &&
              outputChainLabel(27, {}) == "AA",
          "outputChainLabel positional labels preserved");
  }

  // 2. LINK directly referencing an altLoc residue must resolve the winning altLoc instead of dropping.
  {
    const std::string pdb =
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  \n"
        "ATOM      2  CA AALA A   1       1.000   0.000   0.000  0.30 20.00           C  \n"
        "ATOM      3  CA BALA A   1       1.500   0.000   0.000  0.70 20.00           C  \n"
        "HETATM    4  C1  LIG B   1       3.000   0.000   0.000  1.00 20.00           C  \n"
        "LINK         CA  ALA A   1                 C1  LIG B   1     1555   1555  1.50\n"
        "END\n";
    const fs::path p = dir / "alt_direct.pdb";
    writeText(p, pdb);
    std::istringstream in(pdb);
    std::vector<float> coords;
    const auto atoms = pdbAtoms(in, &coords);
    const auto links = pdbLinks(p.string());
    check(atoms.size() == 3, "alt_direct: pdbAtoms keeps 3 atoms");
    check(links.size() == 1 && links[0].first == 1 && links[0].second == 2,
          "alt_direct: pdbLinks keeps winning altLoc B at index 1 linked to index 2");
    if (links.size() == 1 && links[0].first < atoms.size() && links[0].second < atoms.size()) {
      const fs::path cif = dir / "alt_direct.cif";
      writeCif(cif.string(), coords, nullptr, atoms, links);
      check(readAll(cif).find("_struct_conn.conn_type_id") != std::string::npos,
            "alt_direct: writeCif emits _struct_conn");
    }
  }

  // 3. AltLoc residue preceding linked atoms must not shift link indices past atoms.size().
  {
    const std::string pdb =
        "ATOM      1  CA AALA A   1       0.000   0.000   0.000  0.40 20.00           C  \n"
        "ATOM      2  CB AALA A   1       0.500   0.500   0.000  0.40 20.00           C  \n"
        "ATOM      3  CA BALA A   1       0.100   0.000   0.000  0.60 20.00           C  \n"
        "ATOM      4  CB BALA A   1       0.600   0.500   0.000  0.60 20.00           C  \n"
        "ATOM      5  SG  CYS A   2       2.000   0.000   0.000  1.00 20.00           S  \n"
        "HETATM    6  C1  LIG B   1       3.800   0.000   0.000  1.00 20.00           C  \n"
        "LINK         SG  CYS A   2                 C1  LIG B   1     1555   1555  1.80\n"
        "END\n";
    const fs::path p = dir / "alt_prefix.pdb";
    writeText(p, pdb);
    std::istringstream in(pdb);
    std::vector<float> coords;
    const auto atoms = pdbAtoms(in, &coords);
    const auto links = pdbLinks(p.string());
    check(atoms.size() == 4, "alt_prefix: pdbAtoms keeps 4 atoms");
    check(links.size() == 1 && links[0].first == 2 && links[0].second == 3,
          "alt_prefix: pdbLinks indices align with pdbAtoms after dropped altLocs");
    checkNoCrashIsolated([&] {
      const fs::path cif = dir / "alt_prefix.cif";
      writeCif(cif.string(), coords, nullptr, atoms, links);
      return readAll(cif).find("\"SG\"") != std::string::npos;
    }, "alt_prefix: writeCif succeeds without out_of_range");
  }

  // 4. Multi-MODEL PDB whose Model 1 starts with an altLoc residue must stop at ENDMDL.
  {
    const std::string pdb =
        "MODEL        1\n"
        "ATOM      1  CA AALA A   1       1.000   0.000   0.000  0.50 20.00           C  \n"
        "ATOM      2  CA BALA A   1       2.000   0.000   0.000  0.50 20.00           C  \n"
        "HETATM    3  C1  LIG B   1       3.000   0.000   0.000  1.00 20.00           C  \n"
        "ENDMDL\n"
        "MODEL        2\n"
        "ATOM      1  CA  ALA A   1       1.100   0.000   0.000  1.00 20.00           C  \n"
        "HETATM    2  C1  LIG B   1       3.100   0.000   0.000  1.00 20.00           C  \n"
        "ENDMDL\n"
        "LINK         CA  ALA A   1                 C1  LIG B   1     1555   1555  1.50\n"
        "END\n";
    const fs::path p = dir / "alt_model1.pdb";
    writeText(p, pdb);
    std::istringstream in(pdb);
    std::vector<float> coords;
    const auto atoms = pdbAtoms(in, &coords);
    const auto links = pdbLinks(p.string());
    check(atoms.size() == 2, "alt_model1: pdbAtoms keeps 2 atoms");
    check(links.size() == 1 && links[0].first == 0 && links[0].second == 1,
          "alt_model1: pdbLinks stops at ENDMDL and ties go to altLoc A");
  }

  // 5. Invalid coords (NaN / non-numeric) and invalid resSeq lines are skipped like pdbAtoms().
  {
    const std::string pdb =
        "ATOM      1  N   ALA A   1         NaN   0.000   0.000  1.00 20.00           N  \n"
        "ATOM      2  O   ALA AXXXX       0.000   0.000   0.000  1.00 20.00           O  \n"
        "ATOM      3  CA  ALA A   1       1.000   0.000   0.000  1.00 20.00           C  \n"
        "HETATM    4  C1  LIG B   1       2.500   0.000   0.000  1.00 20.00           C  \n"
        "LINK         CA  ALA A   1                 C1  LIG B   1     1555   1555  1.50\n"
        "END\n";
    const fs::path p = dir / "bad_records.pdb";
    writeText(p, pdb);
    std::istringstream in(pdb);
    std::vector<float> coords;
    const auto atoms = pdbAtoms(in, &coords);
    const auto links = pdbLinks(p.string());
    check(atoms.size() == 2, "bad_records: pdbAtoms skips NaN coord and bad resSeq");
    check(links.size() == 1 && links[0].first == 0 && links[0].second == 1,
          "bad_records: pdbLinks skips NaN coord and bad resSeq to align indices");
  }

  // 6. template.pdb with slot >= 10000 (9-char x field) remains accepted by pdbLinks().
  {
    const std::string pdb =
        "ATOM      1  CA  ALA A   1    10000.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  C1  LIG B   1    10001.000   0.000   0.000  1.00  0.00           C\n"
        "LINK         CA  ALA A   1                 C1  LIG B   1     1555   1555  1.50\n"
        "END\n";
    const fs::path p = dir / "template_slot10k.pdb";
    writeText(p, pdb);
    std::istringstream in(pdb);
    const auto atoms = pdbAtoms(in, nullptr);
    const auto links = pdbLinks(p.string());
    check(atoms.size() == 2 && atoms[0].slot == 10000 && atoms[1].slot == 10001,
          "template_slot10k: pdbAtoms template mode reads 9-char slots");
    check(links.size() == 1 && links[0].first == 0 && links[0].second == 1,
          "template_slot10k: pdbLinks accepts 9-char template slots");
  }

  fs::remove_all(dir, ec);
  if (gFails != 0) {
    std::fprintf(stderr, "structure_pdblinks_altloc_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS structure_pdblinks_altloc_test\n");
  return 0;
}
