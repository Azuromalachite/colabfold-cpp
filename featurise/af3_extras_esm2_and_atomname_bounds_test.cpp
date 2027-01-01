// Regression test for float-cast-overflow guards on chainOfResidue (addEsm2Inputs, structuralLayout)
// and bounds/overflow guards on atomNameAt in featurise/af3_extras.h.
// Build and run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined,float-cast-overflow -fno-omit-frame-pointer -fno-sanitize-recover=all -Ifeaturise featurise/af3_extras_esm2_and_atomname_bounds_test.cpp -o /tmp/af3_extras_esm2_and_atomname_bounds_test && /tmp/af3_extras_esm2_and_atomname_bounds_test
#include "af3_extras.h"

#include <climits>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

void expectThrow(const char* label, const char* expectedMsg, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& ex) {
    const std::string got = ex.what();
    if (got == expectedMsg) return;
    std::fprintf(stderr, "FAIL (%s): expected \"%s\", got \"%s\"\n",
                 label, expectedMsg, got.c_str());
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected throw \"%s\", but succeeded\n", label, expectedMsg);
  ++gFailed;
}

std::vector<int> readInts(const lf::Entries& e, const std::string& name) {
  for (const auto& item : e.list) {
    if (item.name == name) {
      std::vector<int> out(item.size());
      if (!out.empty()) std::memcpy(out.data(), item.data(), out.size() * sizeof(int));
      return out;
    }
  }
  return {};
}

lf::Batch makeSmallStructuralBatch(float chainVal) {
  lf::Batch b;
  b.tokens = 1;
  b.dense = 1;
  b.refMask = {1.0f};
  b.refAtomNameChars = {'C' - 32, 'A' - 32, 0, 0};
  b.residueOfToken = {0};
  b.aatype = {0};
  b.asymId = {1};
  b.chainKinds = {"protein"};
  b.chainOfResidue = {chainVal};
  return b;
}

}  // namespace

int main() {
  using namespace lf;

  // 1. addEsm2Inputs: non-finite and out-of-int-range chainOfResidue must not trigger float-cast-overflow UB.
  {
    const float badVals[] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        1e20f,
        -1e20f,
        -0.5f,
    };
    Batch b;
    b.tokens = 8;
    b.chainKinds = {"protein"};
    b.residueOfToken = {0, 1, 2, 3, 4, 5, 6, 7};
    b.aatype = {0, 1, 2, 3, 4, 5, 6, 7};  // A, R, N, D, C, Q, E, G
    b.chainOfResidue = {
        0.0f,
        badVals[0],
        badVals[1],
        badVals[2],
        badVals[3],
        badVals[4],
        badVals[5],
        0.0f,
    };

    Entries e;
    FeaturiseOptions o;
    Expanded req;
    addEsm2Inputs(e, b, o, req);

    const auto ids = readInts(e, "esm.ids");
    const auto lengths = readInts(e, "esm.chainLengths");
    const auto tokenRow = readInts(e, "esm.tokenRow");
    // Only residue 0 ('A') and residue 7 ('G') belong to valid chain 0.
    check(lengths.size() == 1 && lengths[0] == 2, "addEsm2Inputs keeps only valid chain 0 residues");
    check(ids.size() == 4 && ids[0] == 0 && ids[1] == esmId('A') && ids[2] == esmId('G') && ids[3] == 2,
          "addEsm2Inputs emits [BOS, A, G, EOS]");
    check(tokenRow.size() == 8 && tokenRow[0] == 0 && tokenRow[7] == 1 &&
          tokenRow[1] == -1 && tokenRow[2] == -1 && tokenRow[3] == -1 &&
          tokenRow[4] == -1 && tokenRow[5] == -1 && tokenRow[6] == -1,
          "addEsm2Inputs assigns -1 to non-finite and out-of-range chainOfResidue entries");
  }

  // 2. structuralLayout: non-finite / 1e20f chainOfResidue must throw cleanly rather than UB float-cast-overflow.
  {
    const float badVals[] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        1e20f,
        -1e20f,
    };
    for (float v : badVals) {
      Batch b = makeSmallStructuralBatch(v);
      expectThrow("structuralLayout non-finite/overflow chainOfResidue",
                  "structural tokens: no chain kind for token 0's residue 0",
                  [&] { (void)structuralLayout(b); });
    }
    Batch ok = makeSmallStructuralBatch(0.0f);
    check(structuralLayout(ok).tokens == 1, "structuralLayout valid positive control");
  }

  // 3. atomNameAt: negative batch dims, out-of-range token/slot, signed int32 overflow, short buffer.
  {
    Batch bNegT;
    bNegT.tokens = -1;
    bNegT.dense = 4;
    expectThrow("atomNameAt negative tokens",
                "atomNameAt: negative batch dimensions",
                [&] { (void)atomNameAt(bNegT, 0, 0); });

    Batch bNegD;
    bNegD.tokens = 2;
    bNegD.dense = -1;
    expectThrow("atomNameAt negative dense",
                "atomNameAt: negative batch dimensions",
                [&] { (void)atomNameAt(bNegD, 0, 0); });

    Batch bZeroD;
    bZeroD.tokens = 2;
    bZeroD.dense = 0;
    expectThrow("atomNameAt dense == 0",
                "atomNameAt: token or slot out of range",
                [&] { (void)atomNameAt(bZeroD, 0, 0); });

    Batch b;
    b.tokens = 2;
    b.dense = 2;
    b.refAtomNameChars = {
        'N' - 32, 0, 0, 0,
        'C' - 32, 'A' - 32, 0, 0,
        'C' - 32, 0, 0, 0,
        'O' - 32, 0, 0, 0,
    };
    check(atomNameAt(b, 0, 0) == "N", "atomNameAt (0,0) == N");
    check(atomNameAt(b, 0, 1) == "CA", "atomNameAt (0,1) == CA");
    check(atomNameAt(b, 1, 1) == "O", "atomNameAt (1,1) == O");

    expectThrow("atomNameAt negative token",
                "atomNameAt: token or slot out of range",
                [&] { (void)atomNameAt(b, -1, 0); });
    expectThrow("atomNameAt token == tokens",
                "atomNameAt: token or slot out of range",
                [&] { (void)atomNameAt(b, 2, 0); });
    expectThrow("atomNameAt negative slot",
                "atomNameAt: token or slot out of range",
                [&] { (void)atomNameAt(b, 0, -1); });
    expectThrow("atomNameAt slot == dense",
                "atomNameAt: token or slot out of range",
                [&] { (void)atomNameAt(b, 0, 2); });

    // Truncated refAtomNameChars (< (token * dense + slot + 1) * 4).
    Batch bTrunc = b;
    bTrunc.refAtomNameChars.resize(15);  // slot (1,1) needs 16 ints
    expectThrow("atomNameAt truncated refAtomNameChars",
                "atomNameAt: atom name buffer too short",
                [&] { (void)atomNameAt(bTrunc, 1, 1); });
    check(atomNameAt(bTrunc, 1, 0) == "C", "atomNameAt (1,0) still valid with 15 ints");

    // Signed 32-bit overflow in token * dense and (token * dense + slot) * 4.
    Batch bHuge;
    bHuge.tokens = 1000000;
    bHuge.dense = 3000;
    bHuge.refAtomNameChars.assign(16, 0);
    expectThrow("atomNameAt int32 mul overflow token*dense",
                "atomNameAt: atom name buffer too short",
                [&] { (void)atomNameAt(bHuge, 999999, 0); });

    Batch bHuge4;
    bHuge4.tokens = 600000001;
    bHuge4.dense = 1;
    bHuge4.refAtomNameChars.assign(16, 0);
    expectThrow("atomNameAt int32 mul overflow *4",
                "atomNameAt: atom name buffer too short",
                [&] { (void)atomNameAt(bHuge4, 600000000, 0); });

    Batch bMax;
    bMax.tokens = INT_MAX;
    bMax.dense = INT_MAX;
    expectThrow("atomNameAt INT_MAX x INT_MAX empty buffer",
                "atomNameAt: atom name buffer too short",
                [&] { (void)atomNameAt(bMax, INT_MAX - 1, INT_MAX - 1); });
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "af3_extras_esm2_and_atomname_bounds_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("af3_extras_esm2_and_atomname_bounds_test passed");
  return 0;
}
