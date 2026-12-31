// Standalone ASan/UBSan regression test for rfd4p/featurise/invariants.h bounds & null guards:
// 1. Empty optional atomize in globalTokenIdConsistent (previously NULL deref)
// 2. Out-of-range tokenId in conditioning / noOxtOnLocalLatent / bondLengths
// 3. Missing coordToBeNoisedY / coordToBeNoisedZ in centering
// 4. Short tokenStarts / short tokenBondPathLength / short moleculeIid in indexGroupConnectivity & moleculesOnSeparateChains
// 5. Short chainIid in chainOf + valid clean case parity
#include "invariants.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

using rfd4p::atoms::AtomArray;
using rfd4p::invariants::Context;
using rfd4p::invariants::Violation;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

struct MockBatch {
  int n = 0;
  std::vector<int> tokenType;
  std::vector<int> conditionSequence;
  std::vector<int> tokenBondPathLength;
  std::vector<int> coordGroup;
  std::vector<uint8_t> atom37Mask;
  std::vector<uint8_t> supportsLocalLatent;
  std::vector<float> coords;
  std::vector<float> condCoord;
};

AtomArray makeTwoAtomArray() {
  AtomArray a;
  a.site.n = 2;
  a.site.chainId = {"A", "A"};
  a.site.resId = {1, 2};
  a.site.resName = {"ALA", "ALA"};
  a.site.insCode = {"", ""};
  a.site.atomName = {"CA", "OXT"};
  a.site.chainType = {rfd4p::tables::CT_POLYPEPTIDE_L, rfd4p::tables::CT_POLYPEPTIDE_L};
  a.site.x = {0.0, 1.5};
  a.site.y = {0.0, 0.0};
  a.site.z = {0.0, 0.0};
  a.site.occupancy = {1.0, 1.0};
  a.ids.moleculeIid = {0, 0};
  a.tokenId = {0, 1};
  a.isProteinBackbone = {1, 0};
  a.isRnaBackbone = {0, 0};
  a.isDnaBackbone = {0, 0};
  return a;
}

MockBatch makeBatch(int nTok) {
  MockBatch b;
  b.n = nTok;
  const int M = rfd4p::tables::TOKEN_TO_IDX.at("<M>");
  b.tokenType.assign((size_t)nTok, rfd4p::tables::TT_PROTEIN);
  b.conditionSequence.assign((size_t)nTok, M);
  b.tokenBondPathLength.assign((size_t)nTok * (size_t)nTok, 1);
  b.coordGroup.assign((size_t)nTok * 37, -1);
  b.atom37Mask.assign((size_t)nTok * 37, 0);
  b.supportsLocalLatent.assign((size_t)nTok, 1);
  b.coords.assign((size_t)nTok * 37 * 3, 0.0f);
  b.condCoord.assign((size_t)nTok * 37 * 3, std::numeric_limits<float>::quiet_NaN());
  return b;
}

}  // namespace

int main() {
  // 1. Empty optional a.atomize in globalTokenIdConsistent must not NULL-deref.
  {
    AtomArray a = makeTwoAtomArray();
    a.atomize.clear();  // optional, empty
    MockBatch b = makeBatch(2);
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::globalTokenIdConsistent(c, out);
    require(out.empty(), "empty atomize with consistent tokenId={0,1} must report zero violations");

    // Inconsistent tokenId with empty atomize must still report violation.
    a.tokenId = {0, 5};
    rfd4p::invariants::globalTokenIdConsistent(c, out);
    require(out.size() == 1 && out[0].check == "global_token_id_inconsistent",
            "empty atomize with inconsistent tokenId must detect violation");
  }

  // 2. Out-of-range tokenId in conditioning and noOxtOnLocalLatent must not OOB-write/read.
  {
    AtomArray a = makeTwoAtomArray();
    a.tokenId = {-5, 999};
    MockBatch b = makeBatch(2);
    // Trigger anyCandidate=true in conditioning by placing a finite condCoord on an active atom37 slot.
    b.atom37Mask[1] = 1;
    b.condCoord[3] = 0.0f;
    b.condCoord[4] = 0.0f;
    b.condCoord[5] = 0.0f;
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::conditioning(c, out);
    rfd4p::invariants::noOxtOnLocalLatent(c, out);

    // Also test OOB bond endpoints and OOB tokenId in bondLengths.
    a.bonds = {{0, 1, 1}, {-1, 99, 1}};
    a.site.x = {0.0, 10.0};
    rfd4p::invariants::bondLengths(c, out);
  }

  // 3. Missing coordToBeNoisedY/Z with populated coordToBeNoisedX in centering must not NULL-deref.
  {
    AtomArray a = makeTwoAtomArray();
    a.ann.floats["condition_coordinate_1_atom"] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    a.coordToBeNoisedX = {0.0, 1.0};
    a.coordToBeNoisedY.clear();
    a.coordToBeNoisedZ.clear();
    MockBatch b = makeBatch(2);
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::centering(c, out);
    require(out.empty(), "missing coordToBeNoisedY/Z must safely return without crashing");
  }

  // 4. Short starts vs c.nTok in indexGroupConnectivity must not heap-OOB-read starts[t].
  {
    AtomArray a = makeTwoAtomArray();
    // Both atoms have tokenId=0 => tokStarts() has 1 token ({0, 2}, size 2), while c.nTok=5.
    a.tokenId = {0, 0};
    MockBatch b = makeBatch(5);
    Context<MockBatch> c{a, b, 5};
    std::vector<Violation> out;
    rfd4p::invariants::indexGroupConnectivity(c, out);
    require(out.empty(), "short starts relative to c.nTok must not OOB-read starts");

    // Also short chainIid and empty moleculeIid in moleculesOnSeparateChains.
    a.ids.chainIid = {"A"};  // shorter than a.n()==2
    a.ids.moleculeIid.clear();
    rfd4p::invariants::moleculesOnSeparateChains(c, out);
    require(out.empty(), "short chainIid and empty moleculeIid must not OOB-read");
  }

  // 5. Valid clean case parity: all guarded checks run cleanly and detect real violations accurately.
  {
    AtomArray a = makeTwoAtomArray();
    a.atomize = {0, 0};
    a.ann.floats["condition_coordinate_1_atom"] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    a.coordToBeNoisedX = {0.0, 0.0};
    a.coordToBeNoisedY = {0.0, 0.0};
    a.coordToBeNoisedZ = {0.0, 0.0};
    MockBatch b = makeBatch(2);
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::moleculesOnSeparateChains(c, out);
    rfd4p::invariants::globalTokenIdConsistent(c, out);
    rfd4p::invariants::conditioning(c, out);
    rfd4p::invariants::indexGroupConnectivity(c, out);
    rfd4p::invariants::centering(c, out);
    require(out.empty(), "valid clean case must have zero violations before OXT check");

    rfd4p::invariants::noOxtOnLocalLatent(c, out);
    require(out.size() == 1 && out[0].check == "oxt_on_local_latent_token",
            "valid OXT on multi-residue local-latent chain must still be flagged");
  }

  std::printf("PASS invariants_bounds_test\n");
  return 0;
}
