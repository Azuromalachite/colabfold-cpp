// CPU-only: c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/esmfold2_parity_test.cpp -ldl -o /tmp/esmfold2_parity_test && /tmp/esmfold2_parity_test
#include "esmfold2_export.h"
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>
using namespace lf;

// a temporary file under $TMPDIR (else /tmp), made by mkstemp
static std::string tempFile(const std::string& stem) {
  const char* dir = std::getenv("TMPDIR");
  std::string tmpl = std::string(dir && *dir ? dir : "/tmp") + "/" + stem + "-XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back(0);
  int fd = mkstemp(buf.data()); assert(fd >= 0); close(fd);
  return std::string(buf.data());
}

static std::vector<int> readInts(const Esmfold2Export& ex, const std::string& name) {
  for (const auto& e : ex.entries.list) {
    if (e.name == name) {
      std::vector<int> out(e.size());
      std::memcpy(out.data(), e.data(), out.size() * sizeof(int));
      return out;
    }
  }
  assert(false && "missing int entry");
  return {};
}

static std::vector<float> readFloats(const Esmfold2Export& ex, const std::string& name) {
  for (const auto& e : ex.entries.list) {
    if (e.name == name) {
      std::vector<float> out(e.size());
      std::memcpy(out.data(), e.data(), out.size() * sizeof(float));
      return out;
    }
  }
  assert(false && "missing float entry");
  return {};
}

int main() {
  // 1. Unknown protein residue 'X' (UNK) via --sequence:
  //    - Stock esm351 prepare_esmfold2_input maps UNK -> input_id=24 ('X' in ESMC vocab;
  //      PROTEIN_3TO1 omits UNK, so _compute_esm_input_id returns DNA_RNA_LIGAND_INPUT_ID=24,
  //      matching EsmSequenceTokenizer().encode('ACXDE') == [0, 5, 23, 24, 13, 9, 2] and JAX).
  //    - Stock esm351 & JAX use biohub/ESMFold2/ccd.pkl's UNK conformer for ref_pos.
  {
    const auto out = exportEsmfold2(Args({"unused-output", "--sequence=ACXDE"}));
    const auto resType = readInts(out, "res_type");
    const auto inputIds = readInts(out, "input_ids");
    const auto lmIds = readInts(out, "lm/ids");
    const auto atomToToken = readInts(out, "atom_to_token");
    const auto atomMask = readFloats(out, "atom_mask");
    const auto refPos = readFloats(out, "ref_pos");

    assert((resType == std::vector<int>{2, 6, 22, 5, 8}));
    const std::vector<int> expectedInputIds = {5, 23, 24, 13, 9};
    if (inputIds != expectedInputIds) {
      std::cerr << "FAIL input_ids for ACXDE: got [" << inputIds[0] << "," << inputIds[1]
                << "," << inputIds[2] << "," << inputIds[3] << "," << inputIds[4]
                << "], expected [5,23,24,13,9]\n";
      return 1;
    }
    const std::vector<int> expectedLmIds = {0, 5, 23, 24, 13, 9, 2};
    if (lmIds != expectedLmIds) {
      std::cerr << "FAIL lm/ids for ACXDE: token 2 got " << lmIds[3] << ", expected 24\n";
      return 1;
    }

    // Check UNK (token 2) backbone atoms match biohub/ESMFold2/ccd.pkl UNK conformer:
    // N=(0.201591, 1.506756, 0.642573), CA=(0.350335, 0.079629, 0.344775),
    // C=(1.683884, -0.193825, -0.299616), O=(1.981595, 0.340949, -1.401979)
    const float expectedUnk[4][3] = {
      {0.201591f, 1.506756f, 0.642573f},
      {0.350335f, 0.079629f, 0.344775f},
      {1.683884f, -0.193825f, -0.299616f},
      {1.981595f, 0.340949f, -1.401979f},
    };
    int unkAtoms = 0;
    for (size_t a = 0; a < atomMask.size(); ++a) {
      if (atomMask[a] == 0.f || atomToToken[a] != 2) continue;
      assert(unkAtoms < 4);
      for (int k = 0; k < 3; ++k) {
        float diff = std::fabs(refPos[a * 3 + k] - expectedUnk[unkAtoms][k]);
        if (diff > 1e-4f) {
          std::cerr << "FAIL UNK ref_pos atom " << unkAtoms << " coord " << k
                    << ": got " << refPos[a * 3 + k] << ", expected " << expectedUnk[unkAtoms][k] << "\n";
          return 1;
        }
      }
      ++unkAtoms;
    }
    assert(unkAtoms == 4);
  }

  // 2. Unknown protein residue 'X' via AF3 JSON --job (GWSTXLEK).
  {
    const std::string path = tempFile("esmfold2-unk");
    std::ofstream(path) << R"({"name":"unk","dialect":"alphafold3","version":3,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"GWSTXLEK"}}]})";
    const auto out = exportEsmfold2(Args({"unused-output", "--job=" + path}));
    std::remove(path.c_str());

    const auto resType = readInts(out, "res_type");
    const auto inputIds = readInts(out, "input_ids");
    const auto lmIds = readInts(out, "lm/ids");
    assert(resType.size() == 8 && inputIds.size() == 8 && lmIds.size() == 10);
    const std::vector<int> wantIds = {6, 22, 8, 11, 24, 4, 9, 15};
    if (resType[4] != 22 || inputIds != wantIds || lmIds[5] != 24) {
      std::cerr << "FAIL job GWSTXLEK: res_type[4]=" << resType[4]
                << " input_ids[4]=" << inputIds[4]
                << " lm/ids[5]=" << lmIds[5] << " (expected 22, 24, 24)\n";
      return 1;
    }
  }

  // 3. Unknown RNA/DNA nucleotides ('N') must have all-zero ref_pos.
  for (const auto& [seq, kind] : std::vector<std::pair<std::string, std::string>>{
           {"ACNG", "rna"}, {"ACNT", "dna"}}) {
    const auto out = exportEsmfold2(Args({"unused-output", "--sequence=" + seq, "--kinds=" + kind}));
    const auto atomToToken = readInts(out, "atom_to_token");
    const auto atomMask = readFloats(out, "atom_mask");
    const auto refPos = readFloats(out, "ref_pos");
    int count = 0;
    for (size_t a = 0; a < atomMask.size(); ++a) {
      if (atomMask[a] == 0.f || atomToToken[a] != 2) continue;
      ++count;
      for (int k = 0; k < 3; ++k) {
        if (refPos[a * 3 + k] != 0.f) {
          std::cerr << "FAIL unknown " << kind << " ref_pos non-zero: " << refPos[a * 3 + k] << "\n";
          return 1;
        }
      }
    }
    assert(count > 0);
  }

  std::cout << "ESMFold2 parity test passed (UNK input_ids=24, UNK ccd.pkl ref_pos, N/DN zero ref_pos)\n";
  return 0;
}
