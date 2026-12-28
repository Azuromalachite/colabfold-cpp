// Regression tests for lf::unpackFlatMsaRows, signed/u8 SSE2 widening, >255 profile deletion overflow,
// and chainOfColumn-before-expectedQuery error precedence in lf::af3MsaFromA3m / lf::af3MsaFromA3mFlat.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise/msa.h"

namespace {

int gChecks = 0;

void check(bool cond, const char* msg) {
  ++gChecks;
  if (!cond) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); }
}

template <class Fn>
std::string catchError(Fn&& fn) {
  try { fn(); } catch (const std::runtime_error& e) { return e.what(); }
  return "<NO_THROW>";
}

bool floatBitsEq(float a, float b) noexcept {
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof ua);
  std::memcpy(&ub, &b, sizeof ub);
  return ua == ub;
}

void testUnpackEdgeCases() {
  // 1. Default empty FlatMsaRows
  {
    lf::MsaRows mm = lf::unpackFlatMsaRows(lf::FlatMsaRows{});
    check(!mm.hasProfile && mm.unpairedFrom == 0 && mm.msa.empty() && mm.profileMsa.empty(), "empty unpack");
  }

  // 2. Non-16-multiple widths, signed negative int8_t SSE2 widening, u8->float, unsorted >255 overflow
  for (int W : {0, 1, 15, 16, 17, 33}) {
    lf::FlatMsaRows fm;
    fm.rows = 2; fm.width = W; fm.profileRows = 4; fm.profileWidth = W;
    fm.hasProfile = (W & 1) != 0; fm.unpairedFrom = 1;
    fm.msa.resizeUninitialized((size_t)fm.rows * (size_t)W);
    fm.deletionMatrix.resizeUninitialized((size_t)fm.rows * (size_t)W);
    fm.profileMsa.resizeUninitialized((size_t)fm.profileRows * (size_t)W);
    fm.profileDel8.resizeUninitialized((size_t)fm.profileRows * (size_t)W);
    for (int r = 0; r < fm.rows; ++r)
      for (int c = 0; c < W; ++c) {
        const size_t i = (size_t)r * (size_t)W + (size_t)c;
        fm.msa[i] = (int8_t)((r * 7 + c) % 31);
        fm.deletionMatrix[i] = (uint8_t)((r * 41 + c * 13) % 128);
      }
    for (int r = 0; r < fm.profileRows; ++r)
      for (int c = 0; c < W; ++c) {
        const size_t i = (size_t)r * (size_t)W + (size_t)c;
        fm.profileMsa[i] = (r == 3) ? (int8_t)(-128 + c) : (int8_t)((r * 11 + c) % 31);
        fm.profileDel8[i] = (uint8_t)((r * 63 + c * 17) % 255);
      }
    if (W > 0) {
      const size_t iA = (size_t)3 * (size_t)W + (size_t)(W - 1), iB = 0, iC = (size_t)2 * (size_t)W + (size_t)(W / 2);
      fm.profileDel8[iA] = fm.profileDel8[iB] = fm.profileDel8[iC] = fm.profileDel8[(size_t)W] = 255;
      fm.profileDelOverflow = {{iA, 4096}, {iB, 255}, {iC, 312}};  // unsorted
    }
    lf::MsaRows mm = lf::unpackFlatMsaRows(fm);
    check(mm.hasProfile == fm.hasProfile && mm.unpairedFrom == 1, "unpack meta");
    check((int)mm.msa.size() == fm.rows && (int)mm.profileMsa.size() == fm.profileRows, "unpack rows");
    for (int r = 0; r < fm.profileRows; ++r)
      for (int c = 0; c < W; ++c)
        check(mm.profileMsa[(size_t)r][(size_t)c] == (int)fm.profileMsa[(size_t)r * (size_t)W + (size_t)c], "signed int8");
    if (W > 0) {
      check(floatBitsEq(mm.profileDeletionMatrix[3][(size_t)(W - 1)], 4096.0f), "ov 4096");
      check(floatBitsEq(mm.profileDeletionMatrix[0][0], 255.0f), "ov 255");
      check(floatBitsEq(mm.profileDeletionMatrix[2][(size_t)(W / 2)], 312.0f), "ov 312");
      check(floatBitsEq(mm.profileDeletionMatrix[1][0], 255.0f), "255 without ov");
    }
  }

  // 3. Parallel (>=512 KiB) unpack path with boundary >1000 overflows
  {
    lf::FlatMsaRows fm;
    fm.rows = 1200; fm.width = 257; fm.profileRows = 1200; fm.profileWidth = 257;
    fm.hasProfile = true; fm.unpairedFrom = 400;
    const size_t n = (size_t)fm.rows * (size_t)fm.width;
    fm.msa.resizeUninitialized(n); fm.deletionMatrix.resizeUninitialized(n);
    fm.profileMsa.resizeUninitialized(n); fm.profileDel8.resizeUninitialized(n);
    for (size_t i = 0; i < n; ++i) {
      fm.msa[i] = (int8_t)(i % 31); fm.deletionMatrix[i] = (uint8_t)(i % 128);
      fm.profileMsa[i] = (int8_t)((i * 3) % 31); fm.profileDel8[i] = (uint8_t)(i % 255);
    }
    const size_t mid = (size_t)600 * 257 + 129;
    fm.profileDel8[0] = fm.profileDel8[mid] = fm.profileDel8[n - 1] = 255;
    fm.profileDelOverflow = {{0, 256}, {mid, 1500}, {n - 1, 9999}};
    lf::MsaRows mm = lf::unpackFlatMsaRows(fm);
    check(floatBitsEq(mm.profileDeletionMatrix[0][0], 256.0f) &&
          floatBitsEq(mm.profileDeletionMatrix[600][129], 1500.0f) &&
          floatBitsEq(mm.profileDeletionMatrix[1199][256], 9999.0f), "parallel >512KiB ov");
  }

  // 4. Defensive guards on corrupted FlatMsaRows
  {
    lf::FlatMsaRows bad; bad.rows = -1;
    check(catchError([&] { (void)lf::unpackFlatMsaRows(bad); }) != "<NO_THROW>", "neg rows");
    lf::FlatMsaRows trunc; trunc.rows = 2; trunc.width = 10;
    trunc.msa.resizeUninitialized(19); trunc.deletionMatrix.resizeUninitialized(20);
    check(catchError([&] { (void)lf::unpackFlatMsaRows(trunc); }) != "<NO_THROW>", "trunc msa");
    lf::FlatMsaRows oob; oob.profileRows = 2; oob.profileWidth = 4;
    oob.profileMsa.resizeUninitialized(8); oob.profileDel8.resizeUninitialized(8);
    oob.profileDelOverflow.push_back({8, 300});
    check(catchError([&] { (void)lf::unpackFlatMsaRows(oob); }) != "<NO_THROW>", "oob ov");
  }
}

void testOverflowAndErrorPrecedence() {
  const std::string q = "ACDEFGHI";
  const std::vector<int> chain(8, 0);
  lf::Alignment al;
  al.present = true; al.blocks = true; al.hasPaired = true; al.hasUnpaired = true;
  al.paired = ">q\n" + q + "\n>p1\n" + std::string(256, 'a') + "ACDEFGHY\n>p2\n" + std::string(128, 'a') + "ACDEFGHK\n";
  al.unpaired = ">q\n" + q + "\n>u1\n" + std::string(1200, 'a') + "ACDEFGHM\n>u2\n" + std::string(255, 'a') + "ACDEFGHN\n";

  // Standard AF3 clips MSA deletions to 127; profile keeps exact 1200 / 255
  lf::MsaRows af3 = lf::af3MsaFromA3m(al, nullptr, 0, &chain, false, false, false, 1, &q);
  check(af3.hasProfile && af3.deletionMatrix[1][0] == 127 &&
        floatBitsEq(af3.profileDeletionMatrix[1][0], 1200.0f) &&
        floatBitsEq(af3.profileDeletionMatrix[2][0], 255.0f), "af3 clip + >255 profile ov");

  // OpenBind-0 (mainMsaCap > 0) keeps unclipped 255 / 128 in MSA deletions
  lf::MsaRows ob = lf::af3MsaFromA3m(al, nullptr, 16384, &chain, false, false, false, 1, &q);
  check(ob.deletionMatrix[1][0] == 255 && ob.deletionMatrix[2][0] == 128 &&
        floatBitsEq(ob.profileDeletionMatrix[1][0], 1200.0f), "openbind unclipped + >255 profile ov");

  // Blank blocks and profile-only block
  lf::Alignment blank; blank.present = true; blank.blocks = true; blank.hasPaired = true; blank.paired = " \n";
  check(lf::af3MsaFromA3m(blank, nullptr).msa.empty(), "blank block");

  // chainOfColumn width error must precede expectedQuery length mismatch in both af3MsaFromA3m & af3MsaFromA3mFlat
  const std::vector<int> narrowChain(4, 0);
  const std::string shortQ = "ACDE";
  const std::string e1 = catchError([&] { (void)lf::af3MsaFromA3m(al, nullptr, 0, &narrowChain, false, false, false, 1, &shortQ); });
  const std::string e2 = catchError([&] { (void)lf::af3MsaFromA3mFlat(al, nullptr, 0, &narrowChain, false, false, false, 1, &shortQ); });
  check(e1 == "the alignment has 8 columns and the chains 4: it is not this sequence's alignment" && e1 == e2,
        "chainOfColumn precedes expectedQuery");
}

}  // namespace

int main() {
  testUnpackEdgeCases();
  testOverflowAndErrorPrecedence();
  std::printf("msa_af3_ssot_test: OK (%d checks)\n", gChecks);
  return 0;
}
