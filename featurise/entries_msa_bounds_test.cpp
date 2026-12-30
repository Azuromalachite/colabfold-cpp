// Regression test for MSA buffer bounds and byte-size overflow guards in featurise/entries.h:
//   1. packMsaCells / packMsaCellsRaw / packMsaCellsInto / addBatch / addBatchConsume validate
//      deletionMatrix.size() == msa.size() and msaMask.size() == msa.size() before reading.
//   2. When msaPairedBits is true, msaPaired.size() == msa.size() is enforced instead of silently
//      dropping paired bits while emitting batch.msaPairedBits 1.
//   3. Entries::E::bytes() throws std::overflow_error when size() > SIZE_MAX / 4.
#include "entries.h"
#include <cstdio>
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

template <class Ex>
void expectThrows(const std::function<void()>& fn, const char* label) {
  try {
    fn();
  } catch (const Ex&) {
    return;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (%s): unexpected exception type: %s\n", label, e.what());
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected exception but succeeded\n", label);
  ++gFailed;
}

lf::Batch makeValidBatch(size_t n, bool pairedBits) {
  lf::Batch b{};
  b.msa.resize(n);
  b.deletionMatrix.resize(n);
  b.msaMask.resize(n);
  b.msaPairedBits = pairedBits;
  if (pairedBits) b.msaPaired.resize(n);
  for (size_t i = 0; i < n; ++i) {
    b.msa[i] = static_cast<int8_t>(i % 22);
    b.deletionMatrix[i] = static_cast<uint8_t>((i * 3) & 0xff);
    b.msaMask[i] = static_cast<uint8_t>(i & 1);
    if (pairedBits) b.msaPaired[i] = (i % 3 == 0) ? 1 : 0;
  }
  return b;
}

}  // namespace

int main() {
  // 1. Short deletionMatrix must throw instead of reading out of bounds.
  {
    lf::Batch b = makeValidBatch(16, false);
    b.deletionMatrix.resize(4);
    expectThrows<std::runtime_error>([&] { (void)lf::packMsaCells(b); }, "packMsaCells short deletionMatrix");
    expectThrows<std::runtime_error>([&] { (void)lf::packMsaCellsRaw(b); }, "packMsaCellsRaw short deletionMatrix");
    std::vector<int> dst;
    expectThrows<std::runtime_error>([&] { lf::packMsaCellsInto(b, dst); }, "packMsaCellsInto short deletionMatrix");
    lf::Entries e;
    expectThrows<std::runtime_error>([&] { lf::addBatch(e, b); }, "addBatch short deletionMatrix");
    lf::Entries ec;
    lf::Batch bc = b;
    expectThrows<std::runtime_error>([&] { lf::addBatchConsume(ec, bc); }, "addBatchConsume short deletionMatrix");
  }

  // 2. Empty msaMask / short msaMask must throw instead of NULL deref / OOB read.
  {
    lf::Batch b = makeValidBatch(16, false);
    b.msaMask.clear();
    expectThrows<std::runtime_error>([&] { (void)lf::packMsaCells(b); }, "packMsaCells empty msaMask");
    b.msaMask.resize(5, 1);
    expectThrows<std::runtime_error>([&] { (void)lf::packMsaCellsRaw(b); }, "packMsaCellsRaw short msaMask");
    lf::Entries e;
    expectThrows<std::runtime_error>([&] { lf::addBatch(e, b); }, "addBatch short msaMask");
  }

  // 3. msaPairedBits == true with mismatched msaPaired size must throw (not silently drop paired bits).
  {
    lf::Batch b = makeValidBatch(16, true);
    b.msaPaired.resize(4);
    expectThrows<std::runtime_error>([&] { (void)lf::packMsaCells(b); }, "packMsaCells short msaPaired");
    expectThrows<std::runtime_error>([&] { (void)lf::packMsaCellsRaw(b); }, "packMsaCellsRaw short msaPaired");
    expectThrows<std::runtime_error>([&] { lf::packMsaCellsInto(b, b.msaPaired); },
                                     "packMsaCellsInto in-place short msaPaired");
    lf::Entries e;
    expectThrows<std::runtime_error>([&] { lf::addBatch(e, b); }, "addBatch short msaPaired");
    lf::Entries ec;
    lf::Batch bc = b;
    expectThrows<std::runtime_error>([&] { lf::addBatchConsume(ec, bc); }, "addBatchConsume short msaPaired");

    lf::Batch emptyPaired = makeValidBatch(16, true);
    emptyPaired.msaPaired.clear();
    lf::Entries ee;
    expectThrows<std::runtime_error>([&] { lf::addBatch(ee, emptyPaired); }, "addBatch empty msaPaired");
  }

  // 4. Entries::E::bytes() overflow guard.
  {
    lf::Entries e;
    const size_t maxSafe = std::numeric_limits<size_t>::max() / 4;
    e.zeroFloat("overflow", maxSafe + 1);
    expectThrows<std::overflow_error>([&] { (void)e.list.back().bytes(); }, "Entries::E::bytes overflow");
    e.zeroFloat("ok", 10);
    check(e.list.back().bytes() == 40, "Entries::E::bytes valid size");
    e.zeroInt("max_safe", maxSafe);
    check(e.list.back().bytes() == maxSafe * 4, "Entries::E::bytes boundary maxSafe");
  }

  // 5. Positive controls: valid packing with and without msaPairedBits + empty batch.
  {
    for (bool paired : {false, true}) {
      lf::Batch b = makeValidBatch(19, paired);
      const std::vector<int> vec = lf::packMsaCells(b);
      const lf::RawWords raw = lf::packMsaCellsRaw(b);
      check(vec.size() == 19 && raw.size() == 19, "positive control packed length");
      for (size_t i = 0; i < 19; ++i) {
        const int expected = (b.msa[i] & 0xff) | (static_cast<int>(b.deletionMatrix[i]) << 8) |
                             ((b.msaMask[i] != 0 ? 1 : 0) << 16) |
                             ((paired && b.msaPaired[i] != 0) ? (1 << 17) : 0);
        check(vec[i] == expected && raw.asInt()[i] == expected, "positive control bit layout");
      }
      lf::Entries e1, e2;
      lf::addBatch(e1, b);
      lf::Batch bConsume = b;
      lf::addBatchConsume(e2, bConsume);
      check(!e1.list.empty() && e1.list.size() == e2.list.size(), "addBatch and addBatchConsume parity");
    }

    lf::Batch emptyBatch{};
    check(lf::packMsaCells(emptyBatch).empty(), "empty batch packMsaCells");
    check(lf::packMsaCellsRaw(emptyBatch).empty(), "empty batch packMsaCellsRaw");
  }

  if (gFailed) {
    std::fprintf(stderr, "entries_msa_bounds_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("entries_msa_bounds_test: ok\n");
  return 0;
}
