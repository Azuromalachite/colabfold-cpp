// Standalone regression test for bounds validation in templateGeometryWithSink,
// rosettafold3Rows, boltz2Rows, protenixRows, hf3Rows, and compactSparseRows
// in featurise/templates.h.
//
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/templates_rows_and_compact_bounds_test.cpp -o /tmp/templates_rows_and_compact_bounds_test && /tmp/templates_rows_and_compact_bounds_test
#include "templates.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Fn>
static void expectThrowsExact(Fn&& fn, const std::string& expected, const char* label) {
  ++gChecks;
  std::string got;
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error& e) {
    threw = true;
    got = e.what();
  }
  if (!threw) {
    std::fprintf(stderr, "FAIL (%s): expected throw \"%s\", but did not throw\n", label, expected.c_str());
    std::exit(1);
  }
  if (got.empty() || got != expected) {
    std::fprintf(stderr, "FAIL (%s): expected \"%s\", got \"%s\"\n", label, expected.c_str(), got.c_str());
    std::exit(1);
  }
}

static lf::TemplateSlot makeValidSlot(int tokens) {
  lf::TemplateSlot s;
  s.slots = lf::NUM_DENSE;
  s.aatype.assign((size_t)tokens, 0);   // ALA
  s.atomMask.assign((size_t)tokens * (size_t)lf::NUM_DENSE, 0.f);
  s.atomPositions.assign((size_t)tokens * (size_t)lf::NUM_DENSE * 3, 0.f);
  for (int t = 0; t < tokens; ++t) {
    for (int a : {0, 1, 2, 4}) {
      const size_t idx = (size_t)t * (size_t)lf::NUM_DENSE + (size_t)a;
      s.atomMask[idx] = 1.f;
      s.atomPositions[idx * 3 + 0] = (float)(t * 3.8 + (a == 2 ? 1.4 : a == 4 ? 0.5 : 0.0));
      s.atomPositions[idx * 3 + 1] = (float)(a == 0 ? 1.2 : a == 4 ? -1.1 : 0.0);
      s.atomPositions[idx * 3 + 2] = (float)(a == 4 ? 0.8 : 0.0);
    }
  }
  return s;
}

}  // namespace

int main() {
  const int T = 3;
  const lf::TemplateSlot validSlot = makeValidSlot(T);
  const std::vector<float> validMask((size_t)T * (size_t)T, 1.f);

  // 1. protenixRows: short width OOB write (width=64, restypes=32 -> previously wrote 43 floats past row),
  //    negative/overflow restypes, negative tokens, short slot/mask buffers, and valid fill.
  {
    expectThrowsExact([&]() {
      auto rows = lf::protenixRows(validSlot, validMask, T, 39, 32, 64);
      std::vector<float> row((size_t)rows.width, 0.f);
      rows.fill(0, 1, row);
    }, "protenixRows: width smaller than required feature columns", "protenixRows width=64 < 108");

    expectThrowsExact([&]() { (void)lf::protenixRows(validSlot, validMask, T, 39, -1, 108); },
                      "protenixRows: negative restypes", "protenixRows negative restypes");
    expectThrowsExact([&]() { (void)lf::protenixRows(validSlot, validMask, T, 39, INT32_MAX / 2, INT32_MAX); },
                      "protenixRows: restypes overflows row width", "protenixRows restypes overflow");
    expectThrowsExact([&]() { (void)lf::protenixRows(validSlot, validMask, T, 38, 32, 108); },
                      "this dialect wants 38 distogram bins and templateGeometry computes 39",
                      "protenixRows wrong distogramBins");
    expectThrowsExact([&]() { (void)lf::protenixRows(validSlot, validMask, -1, 39, 32, 108); },
                      "protenixRows: negative token count", "protenixRows negative tokens");
    {
      auto bad = validSlot; bad.aatype.pop_back();
      expectThrowsExact([&]() { (void)lf::protenixRows(bad, validMask, T, 39, 32, 108); },
                        "protenixRows: aatype shorter than tokens", "protenixRows short aatype");
    }
    {
      auto bad = validSlot; bad.atomMask.pop_back();
      expectThrowsExact([&]() { (void)lf::protenixRows(bad, validMask, T, 39, 32, 108); },
                        "protenixRows: atomMask shorter than tokens * NUM_DENSE", "protenixRows short atomMask");
    }
    {
      auto bad = validSlot; bad.atomPositions.pop_back();
      expectThrowsExact([&]() { (void)lf::protenixRows(bad, validMask, T, 39, 32, 108); },
                        "protenixRows: atomPositions shorter than tokens * NUM_DENSE * 3", "protenixRows short atomPositions");
    }
    {
      auto badMask = validMask; badMask.pop_back();
      expectThrowsExact([&]() { (void)lf::protenixRows(validSlot, badMask, T, 39, 32, 108); },
                        "protenixRows: mask shorter than tokens * tokens", "protenixRows short mask");
    }
    {
      auto rows = lf::protenixRows(validSlot, validMask, T, 39, 32, 108);
      check(rows.width == 108 && rows.tokens == T, "protenixRows valid shape");
      std::vector<float> row(108, 0.f);
      rows.fill(0, 1, row);
      check(row[39] == 1.f && row[107] == 1.f, "protenixRows valid masks written");
    }
  }

  // 2. templateGeometryWithSink (via templateGeometry): negative tokens, short slot/mask, chai slots bounds, valid run.
  {
    expectThrowsExact([&]() { (void)lf::templateGeometry(validSlot, validMask, -1, false); },
                      "templateGeometryWithSink: negative token count", "templateGeometry negative tokens");
    {
      auto bad = validSlot; bad.aatype.pop_back();
      expectThrowsExact([&]() { (void)lf::templateGeometry(bad, validMask, T, false); },
                        "templateGeometryWithSink: aatype shorter than tokens", "templateGeometry short aatype");
    }
    {
      auto bad = validSlot; bad.atomMask.pop_back();
      expectThrowsExact([&]() { (void)lf::templateGeometry(bad, validMask, T, false); },
                        "templateGeometryWithSink: atomMask shorter than tokens * NUM_DENSE", "templateGeometry short atomMask");
    }
    {
      auto bad = validSlot; bad.atomPositions.pop_back();
      expectThrowsExact([&]() { (void)lf::templateGeometry(bad, validMask, T, false); },
                        "templateGeometryWithSink: atomPositions shorter than tokens * NUM_DENSE * 3", "templateGeometry short atomPositions");
    }
    {
      auto badMask = validMask; badMask.pop_back();
      expectThrowsExact([&]() { (void)lf::templateGeometry(validSlot, badMask, T, false); },
                        "templateGeometryWithSink: mask shorter than tokens * tokens", "templateGeometry short multichain");
    }
    {
      auto bad = validSlot; bad.slots = -1;
      expectThrowsExact([&]() { (void)lf::templateGeometry(bad, validMask, T, true); },
                        "templateGeometryWithSink: negative slot count", "templateGeometry chai negative slots");
    }
    {
      auto bad = validSlot; bad.slots = 37;
      expectThrowsExact([&]() { (void)lf::templateGeometry(bad, validMask, T, true); },
                        "templateGeometryWithSink: atomMask shorter than tokens * slots", "templateGeometry chai short atomMask for slots");
    }
    {
      const auto g0 = lf::templateGeometry(validSlot, validMask, T, false);
      const auto g1 = lf::templateGeometry(validSlot, validMask, T, true);
      check(g0.bin.size() == (size_t)T * (size_t)T && g1.bin.size() == (size_t)T * (size_t)T,
            "templateGeometry valid AF3 and Chai runs");
    }
  }

  // 3. rosettafold3Rows: negative tokens, short slot/mask buffers, and valid fill.
  {
    expectThrowsExact([&]() { (void)lf::rosettafold3Rows(validSlot, validMask, -1); },
                      "rosettafold3Rows: negative token count", "rosettafold3Rows negative tokens");
    {
      auto bad = validSlot; bad.aatype.pop_back();
      expectThrowsExact([&]() { (void)lf::rosettafold3Rows(bad, validMask, T); },
                        "rosettafold3Rows: aatype shorter than tokens", "rosettafold3Rows short aatype");
    }
    {
      auto bad = validSlot; bad.atomMask.pop_back();
      expectThrowsExact([&]() { (void)lf::rosettafold3Rows(bad, validMask, T); },
                        "rosettafold3Rows: atomMask shorter than tokens * NUM_DENSE", "rosettafold3Rows short atomMask");
    }
    {
      auto bad = validSlot; bad.atomPositions.pop_back();
      expectThrowsExact([&]() { (void)lf::rosettafold3Rows(bad, validMask, T); },
                        "rosettafold3Rows: atomPositions shorter than tokens * NUM_DENSE * 3", "rosettafold3Rows short atomPositions");
    }
    {
      auto badMask = validMask; badMask.pop_back();
      expectThrowsExact([&]() { (void)lf::rosettafold3Rows(validSlot, badMask, T); },
                        "rosettafold3Rows: mask shorter than tokens * tokens", "rosettafold3Rows short asymMask");
    }
    {
      auto rows = lf::rosettafold3Rows(validSlot, validMask, T);
      std::vector<float> row(66, 0.f);
      rows.fill(0, 1, row);
      check(rows.width == 66 && row[64] == 1.f, "rosettafold3Rows valid fill");
    }
  }

  // 4. boltz2Rows: negative tokens, short slot/mask buffers, and valid fill.
  {
    expectThrowsExact([&]() { (void)lf::boltz2Rows(validSlot, validMask, -1); },
                      "boltz2Rows: negative token count", "boltz2Rows negative tokens");
    {
      auto bad = validSlot; bad.aatype.pop_back();
      expectThrowsExact([&]() { (void)lf::boltz2Rows(bad, validMask, T); },
                        "boltz2Rows: aatype shorter than tokens", "boltz2Rows short aatype");
    }
    {
      auto bad = validSlot; bad.atomMask.pop_back();
      expectThrowsExact([&]() { (void)lf::boltz2Rows(bad, validMask, T); },
                        "boltz2Rows: atomMask shorter than tokens * NUM_DENSE", "boltz2Rows short atomMask");
    }
    {
      auto bad = validSlot; bad.atomPositions.pop_back();
      expectThrowsExact([&]() { (void)lf::boltz2Rows(bad, validMask, T); },
                        "boltz2Rows: atomPositions shorter than tokens * NUM_DENSE * 3", "boltz2Rows short atomPositions");
    }
    {
      auto badMask = validMask; badMask.pop_back();
      expectThrowsExact([&]() { (void)lf::boltz2Rows(validSlot, badMask, T); },
                        "boltz2Rows: mask shorter than tokens * tokens", "boltz2Rows short asymMask");
    }
    {
      auto rows = lf::boltz2Rows(validSlot, validMask, T);
      std::vector<float> row(109, 0.f);
      rows.fill(0, 1, row);
      check(rows.width == 109 && row[38] == 1.f && row[42] == 1.f, "boltz2Rows valid fill");
    }
  }

  // 5. hf3Rows: negative tokens, short aatype/slot/mask buffers, valid empty-slot (nullptr) and real-slot runs.
  {
    const std::vector<int> aatype((size_t)T, 0);
    expectThrowsExact([&]() { (void)lf::hf3Rows(&validSlot, aatype, validMask, -1); },
                      "hf3Rows: negative token count", "hf3Rows negative tokens");
    {
      std::vector<int> shortAa = {0, 0};
      expectThrowsExact([&]() { (void)lf::hf3Rows(nullptr, shortAa, {}, T); },
                        "hf3Rows: aatype shorter than tokens", "hf3Rows nullptr short aatype");
      expectThrowsExact([&]() { (void)lf::hf3Rows(&validSlot, shortAa, validMask, T); },
                        "hf3Rows: aatype shorter than tokens", "hf3Rows real short aatype");
    }
    {
      auto bad = validSlot; bad.atomMask.pop_back();
      expectThrowsExact([&]() { (void)lf::hf3Rows(&bad, aatype, validMask, T); },
                        "hf3Rows: atomMask shorter than tokens * NUM_DENSE", "hf3Rows short atomMask");
    }
    {
      auto bad = validSlot; bad.atomPositions.pop_back();
      expectThrowsExact([&]() { (void)lf::hf3Rows(&bad, aatype, validMask, T); },
                        "hf3Rows: atomPositions shorter than tokens * NUM_DENSE * 3", "hf3Rows short atomPositions");
    }
    {
      auto badMask = validMask; badMask.pop_back();
      expectThrowsExact([&]() { (void)lf::hf3Rows(&validSlot, aatype, badMask, T); },
                        "hf3Rows: mask shorter than tokens * tokens", "hf3Rows short asymMask");
    }
    {
      // Empty slot with empty asymMask must remain valid.
      auto emptyRows = lf::hf3Rows(nullptr, aatype, {}, T);
      std::vector<float> row(108, 0.f);
      emptyRows.fill(0, 1, row);
      check(row[44] == 1.f && row[76] == 1.f && row[39] == 0.f, "hf3Rows nullptr empty-mask fill");

      auto realRows = lf::hf3Rows(&validSlot, aatype, validMask, T);
      std::fill(row.begin(), row.end(), 0.f);
      realRows.fill(0, 1, row);
      check(row[39] == 1.f && row[43] == 1.f, "hf3Rows real-slot fill");
    }
  }

  // 6. compactSparseRows: negative maxNz/K, overflow, short idx/val, and valid compaction.
  {
    std::vector<int> idx(12, 0);
    std::vector<float> val(12, 1.f);
    expectThrowsExact([&]() { lf::compactSparseRows(idx, val, 3, -1, 1); },
                      "compactSparseRows: negative maxNz", "compactSparseRows negative maxNz");
    expectThrowsExact([&]() { lf::compactSparseRows(idx, val, 3, 4, -1); },
                      "compactSparseRows: negative K", "compactSparseRows negative K");
    expectThrowsExact([&]() { lf::compactSparseRows(idx, val, std::numeric_limits<size_t>::max() / 2, 4, 2); },
                      "compactSparseRows: rows * maxNz overflow", "compactSparseRows rows * maxNz overflow");
    {
      std::vector<int> shortIdx(11, 0);
      std::vector<float> okVal(12, 1.f);
      expectThrowsExact([&]() { lf::compactSparseRows(shortIdx, okVal, 3, 4, 2); },
                        "compactSparseRows: idx shorter than rows * maxNz", "compactSparseRows short idx");
    }
    {
      std::vector<int> okIdx(12, 0);
      std::vector<float> shortVal(11, 1.f);
      expectThrowsExact([&]() { lf::compactSparseRows(okIdx, shortVal, 3, 4, 2); },
                        "compactSparseRows: val shorter than rows * maxNz", "compactSparseRows short val");
    }
    {
      std::vector<int> cIdx = {
          10, 11, -1, -1,
          20, 21, -1, -1,
          30, 31, -1, -1,
      };
      std::vector<float> cVal = {
          1.f, 2.f, 0.f, 0.f,
          3.f, 4.f, 0.f, 0.f,
          5.f, 6.f, 0.f, 0.f,
      };
      lf::compactSparseRows(cIdx, cVal, 3, 4, 2);
      check(cIdx == std::vector<int>({10, 11, 20, 21, 30, 31}), "compactSparseRows packs idx");
      check(cVal == std::vector<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}), "compactSparseRows packs val");
    }
  }

  std::printf("templates_rows_and_compact_bounds_test: ok (%d checks)\n", gChecks);
  return 0;
}
