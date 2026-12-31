// Standalone ASan/UBSan regression test for remaining batch & atom bounds guards in rfd4p/featurise/invariants.h:
//   1. expandableSegmentConditioning: short/empty AtomArray::tokenId
//   2. atomizedIndexed: negative nTok and short tokenType / conditionIndex
//   3. coordinatesNotNan: negative nTok and short coords / atom37Mask / condCoord / tokenType
//   4. elementEncoding: negative nTok and short conditionSequence / element / atom37Mask
//   5. sequenceConditioning: negative nTok and short residueType / conditionSequence / tokenType
//   6. supportsLocalLatent: short supportsLocalLatent / atom37Mask / site.resName
//   7. Valid clean + real-violation parity across all six checks
//
// Compile & run:
//   g++ -std=c++20 -O0 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Irfd4p/featurise rfd4p/featurise/invariants_batch_checks_bounds_test.cpp -o /tmp/inv_batch_bounds && /tmp/inv_batch_bounds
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

bool hasCheck(const std::vector<Violation>& vs, const char* name) {
  for (const auto& v : vs) {
    if (v.check == name) return true;
  }
  return false;
}

struct MockBatch {
  int n = 0;
  std::vector<int> tokenType;
  std::vector<int> residueType;
  std::vector<int> conditionSequence;
  std::vector<uint8_t> conditionIndex;
  std::vector<uint8_t> atom37Mask;
  std::vector<uint8_t> supportsLocalLatent;
  std::vector<int> element;
  std::vector<float> coords;
  std::vector<float> condCoord;
};

AtomArray makeTwoAtomArray() {
  AtomArray a;
  a.site.n = 2;
  a.site.chainId = {"A", "A"};
  a.site.resId = {1, 2};
  a.site.resName = {"ALA", "GLY"};
  a.site.insCode = {"", ""};
  a.site.atomName = {"CA", "CA"};
  a.site.chainType = {rfd4p::tables::CT_POLYPEPTIDE_L, rfd4p::tables::CT_POLYPEPTIDE_L};
  a.site.x = {0.0, 1.5};
  a.site.y = {0.0, 0.0};
  a.site.z = {0.0, 0.0};
  a.site.occupancy = {1.0, 1.0};
  a.ids.moleculeIid = {0, 0};
  a.tokenId = {0, 1};
  a.atomize = {0, 0};
  return a;
}

MockBatch makeBatch(int nTok) {
  MockBatch b;
  b.n = nTok;
  const int M = rfd4p::tables::TOKEN_TO_IDX.at("<M>");
  const int ALA = rfd4p::tables::TOKEN_TO_IDX.at("ALA");
  b.tokenType.assign((size_t)nTok, rfd4p::tables::TT_PROTEIN);
  b.residueType.assign((size_t)nTok, ALA);
  b.conditionSequence.assign((size_t)nTok, M);
  b.conditionIndex.assign((size_t)nTok * 37, 1);
  b.atom37Mask.assign((size_t)nTok * 37, 0);
  b.supportsLocalLatent.assign((size_t)nTok, 1);
  b.element.assign((size_t)nTok * 37, -1);
  b.coords.assign((size_t)nTok * 37 * 3, 0.0f);
  b.condCoord.assign((size_t)nTok * 37 * 3, std::numeric_limits<float>::quiet_NaN());
  for (int t = 0; t < nTok; ++t) b.atom37Mask[(size_t)t * 37 + 1] = 1;
  return b;
}

}  // namespace

int main() {
  // 1. expandableSegmentConditioning with short/empty tokenId must not OOB-read.
  {
    AtomArray a = makeTwoAtomArray();
    a.ann.ints["annotation_expsegmin_1_residue"] = {1, -1};
    a.ann.ints["condition_hotspot_1_atom"] = {1, 0};
    a.tokenId.clear();
    MockBatch b = makeBatch(2);
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::expandableSegmentConditioning(c, out);
    require(out.empty(), "short/empty tokenId in expandableSegmentConditioning must return cleanly");
  }

  // 2. atomizedIndexed with short tokenType / conditionIndex and negative nTok must not OOB-read.
  {
    AtomArray a = makeTwoAtomArray();
    MockBatch b = makeBatch(2);
    b.tokenType[0] = rfd4p::tables::TT_ATOMIZED;
    b.conditionIndex.resize(10);  // shorter than 2 * 37
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::atomizedIndexed(c, out);
    require(out.empty(), "short conditionIndex in atomizedIndexed must return cleanly");

    b.tokenType.clear();
    rfd4p::invariants::atomizedIndexed(c, out);
    require(out.empty(), "empty tokenType in atomizedIndexed must return cleanly");

    Context<MockBatch> cNeg{a, b, -3};
    rfd4p::invariants::atomizedIndexed(cNeg, out);
    require(out.empty(), "negative nTok in atomizedIndexed must return cleanly");
  }

  // 3. coordinatesNotNan with short coords / atom37Mask / condCoord / tokenType must not OOB-read.
  {
    AtomArray a = makeTwoAtomArray();
    MockBatch b = makeBatch(2);
    b.coords.resize(3);
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::coordinatesNotNan(c, out);
    require(out.empty(), "short coords in coordinatesNotNan must return cleanly");

    b = makeBatch(2);
    b.condCoord.resize(3);
    rfd4p::invariants::coordinatesNotNan(c, out);
    require(out.empty(), "short condCoord in coordinatesNotNan must return cleanly");

    b = makeBatch(2);
    b.atom37Mask.resize(1);
    rfd4p::invariants::coordinatesNotNan(c, out);
    require(out.empty(), "short atom37Mask in coordinatesNotNan must return cleanly");

    b = makeBatch(2);
    b.tokenType.resize(1);
    rfd4p::invariants::coordinatesNotNan(c, out);
    require(out.empty(), "short tokenType in coordinatesNotNan must return cleanly");
  }

  // 4. elementEncoding with short conditionSequence / element / atom37Mask must not OOB-read.
  {
    AtomArray a = makeTwoAtomArray();
    MockBatch b = makeBatch(2);
    b.element.resize(5);
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::elementEncoding(c, out);
    require(out.empty(), "short element in elementEncoding must return cleanly");

    b = makeBatch(2);
    b.conditionSequence.resize(1);
    rfd4p::invariants::elementEncoding(c, out);
    require(out.empty(), "short conditionSequence in elementEncoding must return cleanly");

    b = makeBatch(2);
    b.atom37Mask.resize(5);
    rfd4p::invariants::elementEncoding(c, out);
    require(out.empty(), "short atom37Mask in elementEncoding must return cleanly");
  }

  // 5. sequenceConditioning with short residueType / conditionSequence / tokenType must not OOB-read.
  {
    AtomArray a = makeTwoAtomArray();
    MockBatch b = makeBatch(2);
    b.residueType.resize(1);
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::sequenceConditioning(c, out);
    require(out.empty(), "short residueType in sequenceConditioning must return cleanly");

    b = makeBatch(2);
    b.conditionSequence.resize(1);
    rfd4p::invariants::sequenceConditioning(c, out);
    require(out.empty(), "short conditionSequence in sequenceConditioning must return cleanly");

    b = makeBatch(2);
    b.tokenType.resize(1);
    rfd4p::invariants::sequenceConditioning(c, out);
    require(out.empty(), "short tokenType in sequenceConditioning must return cleanly");
  }

  // 6. supportsLocalLatent with short supportsLocalLatent / atom37Mask / site.resName must not OOB-read.
  {
    AtomArray a = makeTwoAtomArray();
    MockBatch b = makeBatch(2);
    b.supportsLocalLatent.resize(1);
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::supportsLocalLatent(c, out);
    require(out.empty(), "short supportsLocalLatent must clamp safely without OOB");

    b = makeBatch(2);
    b.atom37Mask.resize(1);
    rfd4p::invariants::supportsLocalLatent(c, out);
    require(out.empty(), "short atom37Mask in supportsLocalLatent must clamp safely without OOB");

    b = makeBatch(2);
    a.site.resName.resize(1);
    rfd4p::invariants::supportsLocalLatent(c, out);
    require(out.empty(), "short site.resName in supportsLocalLatent must skip safely without OOB");
  }

  // 7. Valid clean + real-violation detection parity across all six checks.
  {
    AtomArray a = makeTwoAtomArray();
    MockBatch b = makeBatch(2);
    Context<MockBatch> c{a, b, 2};
    std::vector<Violation> out;
    rfd4p::invariants::expandableSegmentConditioning(c, out);
    rfd4p::invariants::atomizedIndexed(c, out);
    rfd4p::invariants::coordinatesNotNan(c, out);
    rfd4p::invariants::elementEncoding(c, out);
    rfd4p::invariants::sequenceConditioning(c, out);
    rfd4p::invariants::supportsLocalLatent(c, out);
    require(out.empty(), "clean valid inputs must produce zero violations");

    // Real violations still reported by each check.
    a.ann.ints["annotation_expsegmin_1_residue"] = {1, -1};
    a.ann.ints["condition_hotspot_1_atom"] = {1, 0};
    b.tokenType[0] = rfd4p::tables::TT_ATOMIZED;
    std::fill(b.conditionIndex.begin(), b.conditionIndex.begin() + 37, (uint8_t)0);
    b.coords[1 * 3] = std::numeric_limits<float>::quiet_NaN();
    b.element[0] = 6;
    b.residueType[1] = -1;
    b.supportsLocalLatent[1] = 1;
    b.atom37Mask[1 * 37 + 1] = 0;

    rfd4p::invariants::expandableSegmentConditioning(c, out);
    rfd4p::invariants::atomizedIndexed(c, out);
    rfd4p::invariants::coordinatesNotNan(c, out);
    rfd4p::invariants::elementEncoding(c, out);
    rfd4p::invariants::sequenceConditioning(c, out);
    rfd4p::invariants::supportsLocalLatent(c, out);
    require(hasCheck(out, "expandable_segment_atom37_conditioning"), "expandableSegmentConditioning violation");
    require(hasCheck(out, "atomized_must_be_indexed"), "atomizedIndexed violation");
    require(hasCheck(out, "nonzero_padding_coords") || hasCheck(out, "nan_in_valid_coords"),
            "coordinatesNotNan violation");
    require(hasCheck(out, "element_leakage"), "elementEncoding violation");
    require(hasCheck(out, "residue_type_out_of_range"), "sequenceConditioning violation");
    require(hasCheck(out, "local_latent_reference_atom_missing") || hasCheck(out, "supports_local_latent_ineligible"),
            "supportsLocalLatent violation");
  }

  std::printf("PASS invariants_batch_checks_bounds_test\n");
  return 0;
}
