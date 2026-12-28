// c++ -std=c++17 -O2 structure_empty_polymer_test.cpp -o /tmp/structure_empty_polymer_test
#if __has_include("structure.h")
#include "structure.h"
#define SHARED_STRUCTURE
#else
#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include <vector>
// The standalone writer lives in scores.cuh before the shared-output feature.
struct { int meta(const char*) const { return 0; } bool flag(const char*) const { return false; }
  const int* i(const char*) const { return nullptr; } const float* f(const char*) const { return nullptr; } } M;
std::string DATA_DIR;
#define LF_TLS thread_local
std::vector<size_t> writePdb(const std::string&, const std::vector<float>&, const float*);
#include "af3/src/scores.cuh"
#endif
#include <cassert>
#include <iterator>
#include <unistd.h>

int main() {
  char path[] = "/tmp/structure-empty-XXXXXX";
  int fd = mkstemp(path); assert(fd >= 0); close(fd);
  auto check = [&](std::vector<ScoreAtom> atoms, bool polymer) {
    std::vector<float> coordinates(3 * atoms.size()), scores(atoms.size(), 80.f);
    for (size_t i = 0; i < atoms.size(); ++i) atoms[i].slot = i;
    std::vector<std::pair<size_t, size_t>> links = atoms.size() > 1
        ? std::vector<std::pair<size_t, size_t>>{{0, 1}} : std::vector<std::pair<size_t, size_t>>{};
#ifdef SHARED_STRUCTURE
    const auto order = writeCif(path, coordinates, scores.data(), atoms, links);
#else
    auto& cached = const_cast<FoldAtoms&>(foldAtoms());
    cached.atoms = atoms; cached.chains = scoreChains(atoms);
    const auto order = writeCif(path, coordinates, scores.data());
#endif
    assert(order.size() == atoms.size());
    std::ifstream in(path);
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    assert((text.find("_entity_poly.entity_id") != std::string::npos) == polymer);
    assert((text.find("_entity_poly_seq.entity_id") != std::string::npos) == polymer);
    assert(text.find("_atom_site.Cartn_x") != std::string::npos);
#ifdef SHARED_STRUCTURE
    if (!links.empty()) assert(text.find("_struct_conn.conn_type_id") != std::string::npos);
#endif
  };
  const ScoreAtom ligand{0, "L", "GOL", "C1", "C", "GOL", 1, ' ', true};
  check({ligand}, false);
  ScoreAtom second = ligand; second.chain = "M";
  check({ligand, second}, false);
  // An amino-acid-shaped non-polymer remains a non-polymer.
  second.res = second.comp = "ALA";
  check({second}, false);
  for (int molecule : {1, 2, 3}) {
    const std::string component = molecule == 1 ? "ALA" : molecule == 2 ? "DA" : "A";
    ScoreAtom polymer{0, "P", component, "P", "P", component, 1, ' ', false};
    check({polymer}, true);
    check({polymer, ligand, second}, true);
  }
#ifdef SHARED_STRUCTURE
  // Zero-initialized icode ('\0') must emit '.' / '?' rather than a NUL byte, and large floats must format safely.
  {
    ScoreAtom pAtom{0, "A", "ALA", "CA", "C", "ALA", 1, '\0', false, 1};
    ScoreAtom lAtom{1, "L", "GOL", "C1", "C", "GOL", 1, '\0', true, 4};
    std::vector<float> coords = {1e38f, -1e38f, 0.f, 1.25f, 2.5f, 3.75f};
    std::vector<float> scores = {1e38f, 80.f};
    const auto order = writeCif(path, coords, scores.data(), {pAtom, lAtom});
    assert(order.size() == 2);
    std::ifstream in(path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    assert(text.find('\0') == std::string::npos);
    assert(text.find("A 1 1 ALA 1 1 A . n\n") != std::string::npos);
    assert(text.find("L 2 GOL 1 1 L .\n") != std::string::npos);
    assert(text.find("ALA A 1 1 ? ") != std::string::npos);
    assert(text.find("GOL L 2 . ? ") != std::string::npos);
  }
#endif
  std::remove(path);
  std::puts("CIF ligand-only and protein/RNA/DNA controls passed");
}
