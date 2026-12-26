// Regression test for signed int overflow in boltzAffinityCrop, T==0/D==0 division guards in
// cropBatch, and tellg()/read() failure checks in readAffinityCoords (featurise/boltz_affinity.h).
// c++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread -Ifeaturise featurise/boltz_affinity_bounds_test.cpp -o /tmp/boltz_affinity_bounds_test && /tmp/boltz_affinity_bounds_test
#include "boltz_affinity.h"
#include <cassert>
#include <climits>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lf;
namespace fs = std::filesystem;

namespace {

Batch makeExtremeResidueBatch(int baseResIdx, int nProt, int nearestIdx) {
  FeaturiseOptions o;
  o.modifiedAsOneToken = true;
  o.terminalAtoms = 1;
  Component ligand;
  ligand.code = "LIG";
  ligand.atoms = {{"C1", 6}, {"C2", 6}};
  ligand.bonds = {{0, 1, 1}};
  o.ligands.push_back(ligand);
  Batch b = featuriseProtein(std::string((size_t)nProt, 'G'), o);
  for (int t = 0; t < nProt; ++t) b.residueIndex[t] = baseResIdx + t;
  // Place the binder at x=0 and make nearestIdx the closest protein residue.
  for (int t = 0; t < b.tokens; ++t) {
    float x = b.isLigand[t] ? 0.f : 10.f + (float)std::abs(t - nearestIdx);
    for (int a = 0; a < b.dense; ++a) {
      const size_t flat = (size_t)t * b.dense + a;
      b.refPos[flat * 3 + 0] = x;
      b.refPos[flat * 3 + 1] = 0.f;
      b.refPos[flat * 3 + 2] = 0.f;
    }
  }
  return b;
}

template <class Fn>
void expectThrows(const char* name, Fn fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) throw std::runtime_error(std::string("expected std::runtime_error for: ") + name);
}

}  // namespace

int main() {
  // 1. Residue indices ending at INT_MAX: expanding window around token at INT_MAX must not overflow.
  {
    const int nProt = 12;
    const Batch b = makeExtremeResidueBatch(INT_MAX - (nProt - 1), nProt, nProt - 1);
    assert(b.residueIndex[nProt - 1] == INT_MAX);
    const std::vector<int> kept = boltzAffinityCrop(b, b.refPos, 2);
    assert((int)kept.size() == b.tokens);
    for (int t = 0; t < b.tokens; ++t) assert(kept[t] == t);
  }

  // 2. Residue indices starting at INT_MIN: expanding window around token at INT_MIN must not overflow.
  {
    const int nProt = 12;
    const Batch b = makeExtremeResidueBatch(INT_MIN, nProt, 0);
    assert(b.residueIndex[0] == INT_MIN);
    const std::vector<int> kept = boltzAffinityCrop(b, b.refPos, 2);
    assert((int)kept.size() == b.tokens);
    for (int t = 0; t < b.tokens; ++t) assert(kept[t] == t);
  }

  // 3. Genuine sparse chain still throws the expected error when fewer than 10 tokens lie in +-10.
  {
    Batch b = makeExtremeResidueBatch(0, 12, 0);
    for (int t = 0; t < 12; ++t) b.residueIndex[t] = t * 5;
    expectThrows("genuinely sparse chain", [&] { (void)boltzAffinityCrop(b, b.refPos, 2); });
  }

  // 4. cropBatch guards against T == 0 with non-empty MSA columns (no divide-by-zero).
  {
    Batch b;
    b.tokens = 0;
    b.dense = 4;
    b.msa = {1, 2, 3};
    expectThrows("cropBatch T==0 non-empty msa", [&] { cropBatch(b, {}, false, false); });
  }

  // 5. cropBatch guards against D == 0 with atomCount > 0 or chiralKeys (no divide-by-zero).
  {
    Batch b;
    b.tokens = 2;
    b.dense = 0;
    b.atomCount = 1;
    b.tokenAtomsToQueries.indices = {0};
    expectThrows("cropBatch D==0 atomCount>0", [&] { cropBatch(b, {0}, false, false); });

    Batch b2;
    b2.tokens = 2;
    b2.dense = 0;
    b2.atomCount = 0;
    b2.chiralKeys = {0, 0, 0, 0};
    expectThrows("cropBatch D==0 chiralKeys", [&] { cropBatch(b2, {0}, false, false); });
  }

  // 6. readAffinityCoords rejects directories and short/unreadable streams, accepts valid float32 files.
  {
    const fs::path tmpDir = fs::temp_directory_path() / "boltz_affinity_bounds_test_dir";
    std::error_code ec;
    fs::remove_all(tmpDir, ec);
    fs::create_directories(tmpDir);
    struct Cleanup {
      fs::path d;
      ~Cleanup() { std::error_code e; fs::remove_all(d, e); }
    } cleanup{tmpDir};

    expectThrows("readAffinityCoords directory", [&] { (void)readAffinityCoords(tmpDir.string()); });

    const fs::path okPath = tmpDir / "ok.bin";
    const std::vector<float> expected = {1.5f, -2.25f, 3.0f};
    {
      std::ofstream out(okPath, std::ios::binary);
      out.write(reinterpret_cast<const char*>(expected.data()), (std::streamsize)(expected.size() * sizeof(float)));
    }
    const std::vector<float> got = readAffinityCoords(okPath.string());
    assert(got == expected);

    const fs::path emptyPath = tmpDir / "empty.bin";
    { std::ofstream out(emptyPath, std::ios::binary); }
    assert(readAffinityCoords(emptyPath.string()).empty());

    const fs::path badPath = tmpDir / "bad.bin";
    { std::ofstream out(badPath, std::ios::binary); out.write("abc", 3); }
    expectThrows("readAffinityCoords non-multiple-of-4", [&] { (void)readAffinityCoords(badPath.string()); });
  }

  std::cout << "boltz_affinity_bounds_test passed\n";
  return 0;
}
