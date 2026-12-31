// Standalone ASan/UBSan regression test for featurise/rf3_pool.h:
//   1. validateRf3Msa / rf3Join / rf3JoinByTaxId reject negative dimensions, mismatched matrix/tax/anyPaired
//      buffer sizes, and combined width/row int overflows (including zero-row width overflow INT_MAX + 1).
//   2. applyRf3Msa validates b.tokens >= 0 and parallel Batch arrays, and avoids signed 32-bit overflow
//      when b.residueIndex[t] == INT_MIN.
//   3. Positive controls verify valid rf3Join, rf3JoinByTaxId, and applyRf3Msa outputs.
#include "rf3_pool.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

lf::Rf3Msa makeValidMsa(int rows, int width, const std::vector<std::string>& tax) {
  lf::Rf3Msa m;
  m.rows = rows;
  m.width = width;
  const size_t cells = (size_t)rows * (size_t)width;
  m.msa.assign(cells, 0);
  m.ins.assign(cells, 0);
  m.padded.assign(cells, 0);
  m.tax = tax;
  return m;
}

lf::Batch makeRf3Batch(int T) {
  lf::Batch b;
  b.tokens = T;
  b.seqMask.assign((size_t)T, 1.0f);
  b.asymId.assign((size_t)T, 1);
  b.residueIndex.resize((size_t)T);
  b.residueOfToken.resize((size_t)T);
  for (int t = 0; t < T; ++t) {
    b.residueIndex[(size_t)t] = t + 1;
    b.residueOfToken[(size_t)t] = t;
  }
  b.aatype.assign((size_t)T, 0);
  b.msa.assign((size_t)T, 0);
  b.profile.assign((size_t)T * lf::RESTYPES, 0.0f);
  b.deletionMean.assign((size_t)T, 0.0f);
  return b;
}

}  // namespace

int main() {
  using namespace lf;

  // 1. rf3Join & rf3JoinByTaxId malformed Rf3Msa validation.
  {
    const Rf3Msa good = makeValidMsa(2, 2, {"query", "900001"});

    Rf3Msa negRows = good;
    negRows.rows = -1;
    require(throwsRuntime([&] { (void)rf3Join(negRows, good); }), "rf3Join rejects negative rows");
    require(throwsRuntime([&] { (void)rf3JoinByTaxId({negRows, good}); }), "rf3JoinByTaxId rejects negative rows");

    Rf3Msa negWidth = good;
    negWidth.width = -1;
    require(throwsRuntime([&] { (void)rf3Join(good, negWidth); }), "rf3Join rejects negative width");

    Rf3Msa shortMsa = good;
    shortMsa.msa.pop_back();
    require(throwsRuntime([&] { (void)rf3Join(shortMsa, good); }), "rf3Join rejects short msa buffer");
    require(throwsRuntime([&] { (void)rf3JoinByTaxId({shortMsa, good}); }),
            "rf3JoinByTaxId rejects short msa buffer");

    Rf3Msa shortIns = good;
    shortIns.ins.pop_back();
    require(throwsRuntime([&] { (void)rf3Join(shortIns, good); }), "rf3Join rejects short ins buffer");

    Rf3Msa shortPadded = good;
    shortPadded.padded.pop_back();
    require(throwsRuntime([&] { (void)rf3Join(shortPadded, good); }), "rf3Join rejects short padded buffer");

    Rf3Msa shortTax = good;
    shortTax.tax.pop_back();
    require(throwsRuntime([&] { (void)rf3Join(shortTax, good); }), "rf3Join rejects short tax vector");

    Rf3Msa badAnyPaired = good;
    badAnyPaired.anyPaired = {1};  // non-empty and != rows
    require(throwsRuntime([&] { (void)rf3Join(badAnyPaired, good); }),
            "rf3Join rejects mismatched non-empty anyPaired");

    // Combined width overflow with zero rows (zero allocation, triggers INT_MAX + 1 UB without guard).
    Rf3Msa wideA, wideB;
    wideA.rows = 0; wideA.width = INT_MAX;
    wideB.rows = 0; wideB.width = 1;
    require(throwsRuntime([&] { (void)rf3Join(wideA, wideB); }),
            "rf3Join rejects combined width overflow (INT_MAX + 1)");
  }

  // 2. applyRf3Msa bounds checks and INT_MIN residueIndex overflow guard.
  const std::vector<std::string> seqs = {"ACDE"};
  const std::vector<std::string> kinds = {"protein"};
  const std::vector<std::string> paired = {""};
  const std::vector<std::string> unpaired = {">q\nACDE\n>h1\nWCDF\n"};
  const std::vector<std::string> mods = {""};
  {
    Batch bNeg = makeRf3Batch(4);
    bNeg.tokens = -1;
    require(throwsRuntime([&] { (void)applyRf3Msa(bNeg, seqs, kinds, paired, unpaired, mods); }),
            "applyRf3Msa rejects negative tokens");

    Batch bShortMsa = makeRf3Batch(4);
    bShortMsa.msa.pop_back();
    require(throwsRuntime([&] { (void)applyRf3Msa(bShortMsa, seqs, kinds, paired, unpaired, mods); }),
            "applyRf3Msa rejects short msa");

    Batch bShortAa = makeRf3Batch(4);
    bShortAa.aatype.pop_back();
    require(throwsRuntime([&] { (void)applyRf3Msa(bShortAa, seqs, kinds, paired, unpaired, mods); }),
            "applyRf3Msa rejects short aatype");

    Batch bShortAsym = makeRf3Batch(4);
    bShortAsym.asymId.pop_back();
    require(throwsRuntime([&] { (void)applyRf3Msa(bShortAsym, seqs, kinds, paired, unpaired, mods); }),
            "applyRf3Msa rejects short asymId");

    Batch bShortRes = makeRf3Batch(4);
    bShortRes.residueIndex.pop_back();
    require(throwsRuntime([&] { (void)applyRf3Msa(bShortRes, seqs, kinds, paired, unpaired, mods); }),
            "applyRf3Msa rejects short residueIndex");

    Batch bShortMask = makeRf3Batch(4);
    bShortMask.seqMask.pop_back();
    require(throwsRuntime([&] { (void)applyRf3Msa(bShortMask, seqs, kinds, paired, unpaired, mods); }),
            "applyRf3Msa rejects short seqMask");

    Batch bShortProf = makeRf3Batch(4);
    bShortProf.profile.pop_back();
    require(throwsRuntime([&] { (void)applyRf3Msa(bShortProf, seqs, kinds, paired, unpaired, mods); }),
            "applyRf3Msa rejects short profile");

    Batch bShortDel = makeRf3Batch(4);
    bShortDel.deletionMean.pop_back();
    require(throwsRuntime([&] { (void)applyRf3Msa(bShortDel, seqs, kinds, paired, unpaired, mods); }),
            "applyRf3Msa rejects short deletionMean");
  }

  // 3. applyRf3Msa with residueIndex[0] == INT_MIN must not trigger signed overflow UB.
  {
    Batch b = makeRf3Batch(4);
    b.residueIndex = {INT_MIN, 1, 2, 3};
    b.aatype = {0, 4, 3, 6};
    b.msa = {0, 4, 3, 6};
    const bool ok = applyRf3Msa(b, seqs, kinds, paired, unpaired, mods);
    require(ok && b.sequences == 2, "applyRf3Msa succeeds with INT_MIN residueIndex");
    require(b.msa[1 * 4 + 0] == MSA_GAP, "INT_MIN residueIndex token stays gap on row 1");
    require(b.msa[1 * 4 + 1] == 17 && b.msa[1 * 4 + 2] == 4 && b.msa[1 * 4 + 3] == 3,
            "valid tokens 1..3 receive hit residues W, C, D");
  }

  // 4. Positive controls: valid rf3Join, rf3JoinByTaxId, and applyRf3Msa.
  {
    const Rf3Msa a = makeValidMsa(2, 2, {"query", "900001"});
    Rf3Msa b = makeValidMsa(2, 3, {"query", "900001"});
    b.msa[3] = 5;
    const Rf3Msa j = rf3Join(a, b);
    require(j.rows == 2 && j.width == 5 && j.msa[1 * 5 + 2] == 5,
            "valid rf3Join pairs matching TaxID rows cleanly");
    const auto dense = rf3JoinByTaxId({a, b});
    require(dense.size() == 2 && dense[0].rows == 2 && dense[1].rows == 2 && dense[1].width == 3,
            "valid rf3JoinByTaxId returns expected dense per-entity MSAs");
  }

  std::printf("PASS rf3_pool_bounds_test\n");
  return 0;
}
