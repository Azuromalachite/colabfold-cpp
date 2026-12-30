// Standalone ASan/UBSan regression test for lf::interchainBondPairs bounds & overflow hardening.
// Build:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/af3_export_interchain_bounds_test.cpp -lzstd -lz -pthread -o /tmp/af3_export_interchain_bounds_test && /tmp/af3_export_interchain_bounds_test
#define LF_PHYS_GUIDE 1
#include "af3_export.h"
#include <cassert>
#include <climits>
#include <cstdio>
#include <vector>

namespace {

lf::Batch makeTwoChainBatch() {
  lf::Batch b;
  b.tokens = 2;
  b.dense = 4;
  b.chains = {"A", "A"};
  b.chainKinds = {"protein", "protein"};
  b.asymId = {1, 2};
  b.residueIndex = {1, 1};
  b.refMask.assign(8, 0.f);
  b.refMask[0] = 1.f;
  b.refMask[4] = 1.f;
  b.refAtomNameChars.assign(8 * 4, 0);
  // Slot 0: "SG", Slot 4: "SG"
  b.refAtomNameChars[0] = 'S' - 32; b.refAtomNameChars[1] = 'G' - 32;
  b.refAtomNameChars[16] = 'S' - 32; b.refAtomNameChars[17] = 'G' - 32;
  return b;
}

}  // namespace

int main() {
  lf::DeclaredBond bond;
  bond.from = {0, 1, true, "SG"};
  bond.to = {1, 1, true, "SG"};

  // 1. Out-of-bounds modifiedSpans (negative and huge span.from) must be skipped safely.
  {
    lf::Batch b = makeTwoChainBatch();
    lf::ModifiedSpan badNeg;
    badNeg.from = -1; badNeg.count = 1; badNeg.oneToken = true;
    badNeg.atoms = {{"SG", 16, 0.0, false, 0, 0, 0}};
    lf::ModifiedSpan badHuge;
    badHuge.from = 0x40000000; badHuge.count = 1; badHuge.oneToken = true;
    badHuge.atoms = {{"SG", 16, 0.0, false, 0, 0, 0}};
    b.modifiedSpans = {badNeg, badHuge};
    lf::Af3Export out;
    out.chainIds = {"A", "B"};
    lf::interchainBondPairs(b, {bond}, out);
    assert(b.connectedPairs.size() == 2);
    assert(b.connectedPairs[0] == 0.f && b.connectedPairs[1] == 4.f);
  }

  // 2. ModifiedSpan with count exceeding refMask (multi-token) must not OOB-read refMask.
  {
    lf::Batch b = makeTwoChainBatch();
    lf::ModifiedSpan sp;
    sp.from = 0; sp.count = 50; sp.oneToken = false;
    for (int k = 0; k < 10; ++k) sp.atoms.push_back({"CA", 6, 0.0, false, 0, 0, 0});
    sp.atoms.push_back({"SG", 16, 0.0, false, 0, 0, 0});
    b.modifiedSpans = {sp};
    lf::Af3Export out;
    out.chainIds = {"A", "B"};
    lf::interchainBondPairs(b, {bond}, out);
    assert(b.connectedPairs.empty());
    assert(out.said.size() == 1);
  }

  // 3. Valid cross-chain bond without bad spans still emits exact slots (0, 4).
  {
    lf::Batch b = makeTwoChainBatch();
    lf::Af3Export out;
    out.chainIds = {"A", "B"};
    lf::interchainBondPairs(b, {bond}, out);
    assert(b.connectedPairs.size() == 2);
    assert(b.connectedPairs[0] == 0.f && b.connectedPairs[1] == 4.f);
    assert(out.said.empty());
  }

  std::printf("PASS af3_export_interchain_bounds_test\n");
  return 0;
}
