#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "boltz_pool.h"

namespace {

template <class Fn>
void expectThrows(const char* name, Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s did not throw\n", name);
  std::exit(1);
}

lf::Batch makeValidBatch() {
  lf::Batch b;
  b.tokens = 2;
  b.seqMask = {1, 1};
  b.asymId = {1, 1};
  b.msa = {0, 1};
  b.residueIndex = {1, 2};
  b.isLigand = {0, 0};
  b.profile.assign((size_t)b.tokens * (size_t)lf::RESTYPES, 0.f);
  b.deletionMean.assign((size_t)b.tokens, 0.f);
  return b;
}

std::vector<std::vector<lf::BoltzSeq>> makeValidMsas() {
  lf::BoltzSeq q{0, {0, 1}, {0, 0}};
  lf::BoltzSeq h{-1, {2, 3}, {0, 0}};
  return {{q, h}};
}

lf::FlatBoltzMsa makeValidFlat() {
  lf::FlatBoltzMsa fm;
  fm.keys = {0, -1};
  fm.rowOff = {0, 2, 4};
  fm.tokens = {0, 1, 2, 3};
  fm.deletions = {0, 0, 0, 0};
  fm.hasDeletions = true;
  return fm;
}

}  // namespace

int main() {
  // 1. Negative b.tokens
  expectThrows("applyBoltzMsa negative tokens", [] {
    lf::Batch b = makeValidBatch();
    b.tokens = -3;
    (void)lf::applyBoltzMsa(b, makeValidMsas(), false);
  });

  // 2. Short parallel arrays in Batch
  expectThrows("applyBoltzMsa short seqMask", [] {
    lf::Batch b = makeValidBatch();
    b.seqMask.resize(1);
    (void)lf::applyBoltzMsa(b, makeValidMsas(), false);
  });
  expectThrows("applyBoltzMsa short asymId", [] {
    lf::Batch b = makeValidBatch();
    b.asymId.resize(1);
    (void)lf::applyBoltzMsa(b, makeValidMsas(), false);
  });
  expectThrows("applyBoltzMsa short msa", [] {
    lf::Batch b = makeValidBatch();
    b.msa.resize(1);
    (void)lf::applyBoltzMsa(b, makeValidMsas(), false);
  });
  expectThrows("applyBoltzMsa short residueIndex", [] {
    lf::Batch b = makeValidBatch();
    b.residueIndex.resize(1);
    (void)lf::applyBoltzMsa(b, makeValidMsas(), false);
  });
  expectThrows("applyBoltzMsa short profile", [] {
    lf::Batch b = makeValidBatch();
    b.profile.resize(1);
    (void)lf::applyBoltzMsa(b, makeValidMsas(), false);
  });
  expectThrows("applyBoltzMsa short deletionMean", [] {
    lf::Batch b = makeValidBatch();
    b.deletionMean.resize(1);
    (void)lf::applyBoltzMsa(b, makeValidMsas(), false);
  });

  // 3. Malformed FlatBoltzMsa CSR offsets & deletions
  expectThrows("applyBoltzMsaFlat short rowOff", [] {
    lf::Batch b = makeValidBatch();
    lf::FlatBoltzMsa fm = makeValidFlat();
    fm.rowOff.resize(2);
    (void)lf::applyBoltzMsaFlat(b, {fm}, false);
  });
  expectThrows("applyBoltzMsaFlat inverted rowOff", [] {
    lf::Batch b = makeValidBatch();
    lf::FlatBoltzMsa fm = makeValidFlat();
    fm.rowOff = {0, 3, 2};
    (void)lf::applyBoltzMsaFlat(b, {fm}, false);
  });
  expectThrows("applyBoltzMsaFlat OOB rowOff", [] {
    lf::Batch b = makeValidBatch();
    lf::FlatBoltzMsa fm = makeValidFlat();
    fm.rowOff = {0, 2, 10};
    (void)lf::applyBoltzMsaFlat(b, {fm}, false);
  });
  expectThrows("applyBoltzMsaFlat short deletions when if2=true", [] {
    lf::Batch b = makeValidBatch();
    lf::FlatBoltzMsa fm = makeValidFlat();
    fm.deletions.resize(1);
    (void)lf::applyBoltzMsaFlat(b, {fm}, true);
  });

  // 4. Valid sanity check
  lf::Batch b = makeValidBatch();
  bool ok = lf::applyBoltzMsaFlat(b, {makeValidFlat()}, false);
  if (!ok || b.sequences != 2 || b.msa.size() != 4 || b.msa[2] != 2 || b.msa[3] != 3) {
    std::fprintf(stderr, "FAIL: valid applyBoltzMsaFlat mismatch\n");
    return 1;
  }

  std::puts("PASS boltz_pool_safety_test");
  return 0;
}
