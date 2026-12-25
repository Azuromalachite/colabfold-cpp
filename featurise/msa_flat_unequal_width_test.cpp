// Standalone regression test for heap-buffer-overflow / over-read on unequal paired vs unpaired widths
// in featurise/msa.h (af3MsaFromA3mFlat, af3MsaFromA3m, pairedIntoUnpairedFlat).
// Build and run from repository root:
//   g++ -O2 -std=c++20 -pthread -fsanitize=address,undefined -Ifeaturise featurise/msa_flat_unequal_width_test.cpp -o msa_flat_unequal_width_test && ./msa_flat_unequal_width_test
#include <msa.h>
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

template <class F>
static void expectThrows(F&& fn, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL: expected std::runtime_error for %s\n", label);
  assert(false);
}

int main() {
  // 1. af3MsaFromA3mFlat with unpaired wider than paired (uL=8 > pL=4):
  //    previously overflowed out.msa & out.deletionMatrix heap buffers during unpaired scatter.
  {
    lf::Alignment al;
    al.present = true;
    al.blocks = true;
    al.hasPaired = true;
    al.paired = ">q\nACDE\n>p1\nACDF\n";
    al.hasUnpaired = true;
    al.unpaired = ">q\nACDEFGHI\n>u1\nACDEFGHK\n";
    expectThrows([&] { (void)lf::af3MsaFromA3mFlat(al, nullptr); }, "af3MsaFromA3mFlat uL>pL");
  }

  // 2. af3MsaFromA3mFlat with paired wider than unpaired (pL=8 > uL=4) and mainMsaCap > 0:
  //    previously read past unpaired.a.rowSeq(row) in OpenBind inPaired.contains().
  {
    lf::Alignment al;
    al.present = true;
    al.blocks = true;
    al.hasPaired = true;
    al.paired = ">q\nACDEFGHI\n>p1\nACDEFGHK\n";
    al.hasUnpaired = true;
    al.unpaired = ">q\nACDE\n>u1\nACDF\n";
    expectThrows([&] {
      (void)lf::af3MsaFromA3mFlat(al, nullptr, /*mainMsaCap=*/1024);
    }, "af3MsaFromA3mFlat pL>uL mainMsaCap");
  }

  // 3. af3MsaFromA3m with pairing=1 and uL > pL:
  //    previously passed strideB = uL for pairedRows.a.seq in FixedSliceSet::init -> heap over-read.
  {
    lf::Alignment al;
    al.present = true;
    al.blocks = true;
    al.hasPaired = true;
    al.paired = ">q\nACDE\n>p1\nACDF\n";
    al.hasUnpaired = true;
    al.unpaired = ">q\nACDEFGHI\n>u1\nACDEFGHK\n";
    expectThrows([&] { (void)lf::af3MsaFromA3m(al, nullptr); }, "af3MsaFromA3m uL>pL");
  }

  // 4. pairedIntoUnpairedFlat directly with unequal widths:
  {
    lf::detail::FlatA3m p, u;
    assert(lf::detail::tryParseA3mFlat(">q\nACDE\n>p1\nACDF\n", false, p));
    assert(lf::detail::tryParseA3mFlat(">q\nACDEFGHI\n>u1\nACDEFGHK\n", false, u));
    expectThrows([&] { (void)lf::detail::pairedIntoUnpairedFlat(&u, &p, nullptr, nullptr); }, "pairedIntoUnpairedFlat");
  }

  // 5. Equal-width paired + unpaired continues to work cleanly.
  {
    lf::Alignment al;
    al.present = true;
    al.blocks = true;
    al.hasPaired = true;
    al.paired = ">q\nACDE\n>p1\nACDF\n";
    al.hasUnpaired = true;
    al.unpaired = ">q\nACDE\n>u1\nACDG\n";
    auto flat = lf::af3MsaFromA3mFlat(al, nullptr);
    assert(flat.width == 4 && flat.rows == 3);
  }

  std::printf("msa_flat_unequal_width_test: ok\n");
  return 0;
}
