// Regression test for hf3Rows() empty-slot handling in templates.h:
// Calling hf3Rows(nullptr, aatype, emptyMask, tokens) with an empty asymMask must not
// dereference asymMask, must emit zero geometry columns (0..43) and restype one-hots (44..107),
// and must match sparseHf3Rows bit-for-bit for both empty and real template slots.
//
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -pthread -I featurise featurise/hf3_rows_empty_slot_test.cpp -o /tmp/hf3_rows_empty_slot_test && /tmp/hf3_rows_empty_slot_test
#include "templates.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int gChecks = 0;

void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

bool floatBitEq(float a, float b) {
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

void verifySparseParity(const lf::TemplateSlot* slot, const std::vector<int>& aatype,
                        const std::vector<float>& asymMask, int tokens, const char* label) {
  const size_t pairs = (size_t)tokens * (size_t)tokens;
  lf::FusedRows rows = lf::hf3Rows(slot, aatype, asymMask, tokens);
  check(rows.width == 108 && rows.tokens == tokens, label);

  std::vector<int> idxRef, idxFast;
  std::vector<float> valRef, valFast;
  int kRef = 1, kFast = 1;
  lf::sparseRows([&](size_t r, std::vector<float>& dst) {
    rows.fill((int)(r / (size_t)tokens), (int)(r % (size_t)tokens), dst);
  }, pairs, 108, idxRef, valRef, kRef);
  lf::sparseHf3Rows(slot, aatype, asymMask, tokens, idxFast, valFast, kFast);

  check(kRef == kFast, label);
  check(idxRef == idxFast, label);
  check(valRef.size() == valFast.size(), label);
  for (size_t k = 0; k < valRef.size(); ++k)
    check(floatBitEq(valRef[k], valFast[k]), label);
}

void testEmptySlotWithEmptyAsymMask() {
  const std::vector<int> aatype = {0, 20, 21, 31, -1};
  const int tokens = (int)aatype.size();
  const std::vector<float> emptyMask;  // intentionally empty (size 0, data() == nullptr)

  lf::FusedRows rows = lf::hf3Rows(nullptr, aatype, emptyMask, tokens);
  check(rows.width == 108 && rows.tokens == tokens, "empty-slot FusedRows dimensions");

  std::vector<float> row(108, 0.f);
  for (int i = 0; i < tokens; ++i) {
    for (int j = 0; j < tokens; ++j) {
      std::fill(row.begin(), row.end(), 0.f);
      rows.fill(i, j, row);
      for (int c = 0; c < 44; ++c)
        check(row[(size_t)c] == 0.f, "empty-slot geometry columns 0..43 are zero");
      for (int c = 0; c < 32; ++c) {
        const float expJ = (aatype[(size_t)j] == c) ? 1.f : 0.f;
        const float expI = (aatype[(size_t)i] == c) ? 1.f : 0.f;
        check(row[(size_t)(44 + c)] == expJ, "empty-slot restype-j one-hot matches aatype[j]");
        check(row[(size_t)(76 + c)] == expI, "empty-slot restype-i one-hot matches aatype[i]");
      }
    }
  }
  verifySparseParity(nullptr, aatype, emptyMask, tokens, "empty-slot hf3Rows == sparseHf3Rows");
}

void testRealSlotWithAsymMask() {
  const std::vector<int> aatype = {0, 20, 4};  // ALA, UNK (uses ALA geometry), CYS
  const int tokens = (int)aatype.size();
  lf::TemplateSlot slot;
  slot.slots = lf::NUM_DENSE;
  slot.aatype = aatype;
  slot.atomMask.assign((size_t)tokens * lf::NUM_DENSE, 0.f);
  slot.atomPositions.assign((size_t)tokens * lf::NUM_DENSE * 3, 0.f);

  auto setAtom = [&](int tok, int atomSlot, float x, float y, float z) {
    slot.atomMask[(size_t)tok * lf::NUM_DENSE + (size_t)atomSlot] = 1.f;
    float* p = slot.atomPositions.data() + ((size_t)tok * lf::NUM_DENSE + (size_t)atomSlot) * 3;
    p[0] = x; p[1] = y; p[2] = z;
  };
  for (int tok = 0; tok < tokens; ++tok) {
    const int geo = aatype[(size_t)tok] == 20 ? 0 : aatype[(size_t)tok];
    const auto bb = lf::backboneSlots(geo);  // [C, CA, N]
    const int pb = lf::pseudoBetaSlot(geo);
    const float ox = (float)tok * 6.0f;
    setAtom(tok, bb[0], ox + 1.5f, 0.0f, 0.0f);   // C
    setAtom(tok, bb[1], ox,        0.0f, 0.0f);   // CA
    setAtom(tok, bb[2], ox - 0.5f, 1.4f, 0.0f);   // N
    setAtom(tok, pb,    ox + 0.2f, -0.8f, 1.2f);  // CB
  }

  // Chain 0: tokens {0, 1}; Chain 1: token {2}.
  const std::vector<float> asymMask = {
      1.f, 1.f, 0.f,
      1.f, 1.f, 0.f,
      0.f, 0.f, 1.f,
  };

  lf::FusedRows rows = lf::hf3Rows(&slot, aatype, asymMask, tokens);
  std::vector<float> row(108, 0.f);

  // Same-chain pair (0, 1): distance ~6 A -> one active distogram bin, frame/cb masks = 1, unit vector norm ~1.
  rows.fill(0, 1, row);
  int activeBins = 0;
  for (int k = 0; k < 39; ++k) activeBins += (row[(size_t)k] == 1.f) ? 1 : 0;
  check(activeBins == 1, "real-slot same-chain pair activates one distogram bin");
  check(row[39] == 1.f, "real-slot same-chain frame mask is 1");
  const float uNorm = std::sqrt(row[40] * row[40] + row[41] * row[41] + row[42] * row[42]);
  check(std::fabs(uNorm - 1.f) < 1e-4f, "real-slot same-chain unit vector has unit norm");
  check(row[43] == 1.f, "real-slot same-chain pseudo-beta mask is 1");
  check(row[44 + 20] == 1.f && row[76 + 0] == 1.f, "real-slot same-chain restype one-hots set");

  // Cross-chain pair (0, 2): asymMask == 0 -> geometry zeroed, restype one-hots kept.
  std::fill(row.begin(), row.end(), 0.f);
  rows.fill(0, 2, row);
  for (int c = 0; c < 44; ++c)
    check(row[(size_t)c] == 0.f, "real-slot cross-chain geometry columns 0..43 are zero");
  check(row[44 + 4] == 1.f && row[76 + 0] == 1.f, "real-slot cross-chain restype one-hots set");

  verifySparseParity(&slot, aatype, asymMask, tokens, "real-slot hf3Rows == sparseHf3Rows");
}

}  // namespace

int main() {
  testEmptySlotWithEmptyAsymMask();
  testRealSlotWithAsymMask();
  std::printf("hf3_rows_empty_slot_test: OK (%d checks)\n", gChecks);
  return 0;
}
