// Offline regression for 5-digit residue indices in hf3WrittenAtoms and PDB altLoc filtering in pdbAtoms.
// c++ -std=c++17 -O2 pdb_resseq_and_altloc_test.cpp -o /tmp/pdb_resseq_and_altloc_test && /tmp/pdb_resseq_and_altloc_test
#include "featurise/pdb.h"
#include "structure.h"
#include <cassert>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::string atomLine(int serial, const char* name, char alt, const char* res, char chain,
                            int resSeq, double x, double y, double z, double occ, const char* elem) {
  char buf[128];
  std::string seq = std::to_string(resSeq);
  if (seq.size() < 4) seq = std::string(4 - seq.size(), ' ') + seq;
  while (seq.size() < 5) seq.push_back(' ');
  std::snprintf(buf, sizeof(buf),
                "ATOM  %5d %-4s%c%3s %c%5s   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s  \n",
                serial, name, alt, res, chain, seq.c_str(), x, y, z, occ, 50.0, elem);
  return buf;
}

int main() {
  // 1. hf3WrittenAtoms must preserve OXT on C-terminal residue 10000 and handle negative 5-char -1000.
  {
    std::string pdb;
    pdb += atomLine(1, " N  ", ' ', "ALA", 'A', 9999, 0, 0, 0, 1.0, "N");
    pdb += atomLine(2, " CA ", ' ', "ALA", 'A', 9999, 1, 0, 0, 1.0, "C");
    pdb += atomLine(3, " OXT", ' ', "ALA", 'A', 9999, 2, 0, 0, 1.0, "O");
    pdb += atomLine(4, " N  ", ' ', "GLY", 'A', 10000, 3, 0, 0, 1.0, "N");
    pdb += atomLine(5, " CA ", ' ', "GLY", 'A', 10000, 4, 0, 0, 1.0, "C");
    pdb += atomLine(6, " OXT", ' ', "GLY", 'A', 10000, 5, 0, 0, 1.0, "O");
    const std::string out = lf::hf3WrittenAtoms(pdb);
    assert(out.find(" OXT ALA A 9999") == std::string::npos);
    assert(out.find(" OXT GLY A10000") != std::string::npos);
  }
  {
    std::string pdb;
    pdb += atomLine(1, " N  ", ' ', "ALA", 'A', -1000, 0, 0, 0, 1.0, "N");
    pdb += atomLine(2, " OXT", ' ', "ALA", 'A', -1000, 1, 0, 0, 1.0, "O");
    pdb += atomLine(3, " N  ", ' ', "GLY", 'A', -999, 2, 0, 0, 1.0, "N");
    pdb += atomLine(4, " OXT", ' ', "GLY", 'A', -999, 3, 0, 0, 1.0, "O");
    const std::string out = lf::hf3WrittenAtoms(pdb);
    assert(out.find(" OXT ALA A-1000") == std::string::npos);
    assert(out.find(" OXT GLY A-999 ") != std::string::npos);
  }

  // 2. pdbAtoms must select a single alternate conformer per residue (highest occupancy, else lowest altLoc).
  {
    std::string pdb;
    pdb += atomLine(1, " N  ", ' ', "ALA", 'A', 1, 0.0, 0.0, 0.0, 1.00, "N");
    pdb += atomLine(2, " CA ", ' ', "ALA", 'A', 1, 1.4, 0.0, 0.0, 1.00, "C");
    pdb += atomLine(3, " CB ", 'A', "ALA", 'A', 1, 1.9, 1.2, 0.0, 0.50, "C");
    pdb += atomLine(4, " CB ", 'B', "ALA", 'A', 1, 1.9, -1.2, 0.0, 0.50, "C");
    // Residue 2: conformer B has higher occupancy (0.70 > 0.30).
    pdb += atomLine(5, " N  ", ' ', "ALA", 'A', 2, 3.0, 0.0, 0.0, 1.00, "N");
    pdb += atomLine(6, " CB ", 'A', "ALA", 'A', 2, 4.0, 1.0, 0.0, 0.30, "C");
    pdb += atomLine(7, " CB ", 'B', "ALA", 'A', 2, 4.0, -1.0, 0.0, 0.70, "C");

    std::istringstream in(pdb);
    std::vector<float> coords;
    auto atoms = pdbAtoms(in, &coords, true);
    assert(atoms.size() == 5);
    assert(coords.size() == 15);
    // Residue 1 keeps altLoc A (y = +1.2) on occupancy tie.
    assert(atoms[2].name == "CB" && atoms[2].slot == 2 && coords[2 * 3 + 1] > 1.0f);
    // Residue 2 keeps altLoc B (y = -1.0) on higher occupancy.
    assert(atoms[4].name == "CB" && atoms[4].slot == 4 && coords[4 * 3 + 1] < -0.5f);
  }

  std::cout << "PDB 5-digit resSeq and altLoc regression tests passed\n";
  return 0;
}
