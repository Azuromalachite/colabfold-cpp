// Standalone ASan/UBSan regression test for empty-join null-pointer memset UB in featurise/rf3_pool.h.
// Build and run from repository root:
//   g++ -O1 -g -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/rf3_pool_empty_join_ub_test.cpp -o /tmp/rf3_pool_empty_join_ub_test && /tmp/rf3_pool_empty_join_ub_test
#include <rf3_pool.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

lf::Rf3Msa makeEmptyMsa(int width) {
  lf::Rf3Msa m;
  m.rows = 0;
  m.width = width;
  return m;
}

lf::Rf3Msa makeNonEmptyMsa(const std::string& seq, const std::string& pairedA3m,
                           const std::string& unpairedA3m = "") {
  return lf::rf3EntityMsa(pairedA3m, unpairedA3m, seq, false);
}

}  // namespace

int main() {
  // 1. Two 0-row MSAs in rf3JoinByTaxId must not call std::memset(nullptr, 1, 0).
  {
    auto joined = lf::rf3JoinByTaxId({makeEmptyMsa(2), makeEmptyMsa(3)});
    require(joined.size() == 2, "2-entity empty rf3JoinByTaxId must return 2 entities");
    require(joined[0].rows == 0 && joined[0].width == 2, "entity 0 shape preserved");
    require(joined[1].rows == 0 && joined[1].width == 3, "entity 1 shape preserved");
  }

  // 2. Three 0-row MSAs (including 0-width) in rf3JoinByTaxId.
  {
    auto joined = lf::rf3JoinByTaxId({makeEmptyMsa(1), makeEmptyMsa(2), makeEmptyMsa(0)});
    require(joined.size() == 3, "3-entity empty rf3JoinByTaxId must return 3 entities");
    require(joined[0].rows == 0 && joined[1].rows == 0 && joined[2].rows == 0,
            "all 3 empty entities must stay 0 rows");
    require(joined[2].width == 0, "0-width entity preserved");
  }

  // 3. Mixed empty and non-empty MSAs (no paired hits -> nPaired == 0, newRows > 0).
  {
    const std::string a3m = ">q\nACDE\n>h1\nACDF\n";
    auto nonEmpty = makeNonEmptyMsa("ACDE", "", a3m);
    require(nonEmpty.rows == 2 && nonEmpty.width == 4, "non-empty entity built");

    auto joinedLR = lf::rf3JoinByTaxId({makeEmptyMsa(3), nonEmpty});
    require(joinedLR.size() == 2, "empty + non-empty returns 2 entities");
    require(joinedLR[0].rows == 2 && joinedLR[1].rows == 2, "unpaired rows padded to 2");
    require(joinedLR[0].msa.size() == 6 && joinedLR[0].isPaired.size() == 6,
            "padded entity 0 has expected msa/isPaired sizes");
    for (int x : joinedLR[0].msa) require(x == 21, "padded entity 0 rows filled with gap");
    for (int x : joinedLR[0].isPaired) require(x == 0, "unpaired padded entity 0 has isPaired == 0");
    for (int x : joinedLR[1].isPaired) require(x == 0, "unpaired non-empty entity 1 has isPaired == 0");

    auto joinedRL = lf::rf3JoinByTaxId({nonEmpty, makeEmptyMsa(3)});
    require(joinedRL.size() == 2, "non-empty + empty returns 2 entities");
    require(joinedRL[0].rows == 2 && joinedRL[1].rows == 2, "unpaired rows padded to 2");
    for (int x : joinedRL[1].msa) require(x == 21, "padded entity 1 rows filled with gap");
    for (int x : joinedRL[0].isPaired) require(x == 0, "unpaired non-empty entity 0 has isPaired == 0");
    for (int x : joinedRL[1].isPaired) require(x == 0, "unpaired padded entity 1 has isPaired == 0");
  }

  // 4. Positive control: paired rows share 900000+r tax keys and actually pair across entities.
  {
    const std::string a3mA = ">q\nACDE\n>p1\nACDF\n";
    const std::string a3mB = ">q\nWXYZ\n>p1\nWXYA\n";
    auto mA = makeNonEmptyMsa("ACDE", a3mA);
    auto mB = makeNonEmptyMsa("WXYZ", a3mB);
    auto joined = lf::rf3JoinByTaxId({mA, mB});
    require(joined.size() == 2, "positive control returns 2 entities");
    require(joined[0].rows == 2 && joined[1].rows == 2,
            "positive control paired rows align");
    require(joined[0].isPaired.size() == 8 && joined[0].isPaired[0] == 1 && joined[0].isPaired[4] == 1,
            "positive control marks paired query and hit rows");
  }

  // 5. rf3Join on empty inputs stays clean under ASan/UBSan.
  {
    auto joined = lf::rf3Join(makeEmptyMsa(2), makeEmptyMsa(3));
    require(joined.rows == 0 && joined.width == 5,
            "rf3Join handles 0-row inputs cleanly");
  }

  // 6. Direct joinEntitiesByIndex on CompactMsa (useCompactFast=true/false) with 0-row entities
  // and 0-width non-empty Rf3Msas with duplicate tax keys.
  {
    std::vector<lf::rf3_detail::CompactMsa> emptyCompact(2);
    emptyCompact[0].width = 2;
    emptyCompact[1].width = 3;
    auto planFast = lf::rf3_detail::joinEntitiesByIndex(emptyCompact, uint32_t{0}, true);
    require(planFast.depth == 0 && planFast.cols.size() == 2 && planFast.pairedRows.empty(),
            "CompactMsa empty join (useCompactFast=true) returns 0 rows");
    auto planSlow = lf::rf3_detail::joinEntitiesByIndex(emptyCompact, uint32_t{0}, false);
    require(planSlow.depth == 0 && planSlow.cols.size() == 2 && planSlow.pairedRows.empty(),
            "CompactMsa empty join (useCompactFast=false) returns 0 rows");

    lf::Rf3Msa zeroW0;
    zeroW0.rows = 2;
    zeroW0.width = 0;
    zeroW0.tax = {"9606", "9606"};
    lf::Rf3Msa zeroW1;
    zeroW1.rows = 2;
    zeroW1.width = 0;
    zeroW1.tax = {"9606", "9606"};
    auto joinedZeroW = lf::rf3JoinByTaxId({zeroW0, zeroW1});
    require(joinedZeroW.size() == 2 && joinedZeroW[0].rows == 2 && joinedZeroW[0].width == 0,
            "0-width duplicate-tax join stays clean");

    // Populated 0-width CompactMsa entities with duplicate tax keys (useCompactFast=true/false).
    std::vector<lf::rf3_detail::CompactMsa> zeroWCompact(2);
    for (auto& cm : zeroWCompact) {
      cm.rows = 2;
      cm.width = 0;
      cm.taxKey = {900001u, 900001u};
      cm.sixDigitFast = true;
    }
    auto planZeroFast = lf::rf3_detail::joinEntitiesByIndex(zeroWCompact, uint32_t{0}, true);
    require(planZeroFast.pairedRows.size() == 2 && planZeroFast.depth == 0 && planZeroFast.cols.size() == 2,
            "0-width populated CompactMsa join (useCompactFast=true) stays clean");
    auto planZeroSlow = lf::rf3_detail::joinEntitiesByIndex(zeroWCompact, uint32_t{0}, false);
    require(planZeroSlow.pairedRows.size() == 2 && planZeroSlow.depth == 0 && planZeroSlow.cols.size() == 2,
            "0-width populated CompactMsa join (useCompactFast=false) stays clean");

    // Width-growth parsing from 0-width query row to wider row with leading lowercase.
    auto grown = makeNonEmptyMsa("", "", ">q\nab\n>h1\ncdACDE\n");
    require(grown.rows == 2 && grown.width == 4, "width growth from 0-width row succeeds");
    require(grown.ins.size() == 8 && grown.ins[4] == 2 && grown.ins[5] == 0,
            "width-grown row preserves leading insertion count");
  }

  // 7. Leading and mid-row lowercase insertions with lazyIns=true and lazyIns=false on scalar (curW=4)
  // and SIMD-eligible (curW=64) parseRowInto<int8_t, uint8_t> and parseRowInto<int, int> paths.
  {
    const auto& pLut = lf::rf3_detail::protLut();
    const int8_t codeA = pLut[(unsigned char)'A'];
    for (bool lazyIns : {true, false}) {
      for (int curW : {4, 64}) {
        std::string seq((size_t)curW, 'A');
        std::vector<int8_t> mRow((size_t)curW, -1);
        std::vector<uint8_t> iRow((size_t)curW, 0xAA);
        int outCol = -1;
        bool rowHasIns = false;

        // 7a. Leading lowercase at col == 0 -> guarded col > 0 branch, no 0-byte memset.
        std::string leadRow = "abc" + seq;
        bool okLead = lf::rf3_detail::parseRowInto<int8_t, uint8_t>(
            leadRow.data(), leadRow.data() + leadRow.size(), pLut, pLut,
            mRow.data(), iRow.data(), curW, outCol, &rowHasIns, lazyIns);
        require(okLead && outCol == curW && rowHasIns, "leading insertion parsed");
        require(iRow[0] == 3, "leading insertion count recorded at col 0");
        for (int c = 0; c < curW; ++c) {
          require(mRow[(size_t)c] == codeA, "leading insertion writes expected mRow values");
          if (c > 0) require(iRow[(size_t)c] == 0, "leading insertion zeroes trailing cols");
        }

        // 7b. Mid-row lowercase at col > 0 (including non-32-aligned col=15 for curW=64).
        const int insCol = (curW == 64) ? 15 : (curW / 2);
        std::fill(mRow.begin(), mRow.end(), -1);
        std::fill(iRow.begin(), iRow.end(), (uint8_t)0xAA);
        outCol = -1;
        rowHasIns = false;
        std::string midRow = seq.substr(0, (size_t)insCol) + "xy" + seq.substr((size_t)insCol);
        bool okMid = lf::rf3_detail::parseRowInto<int8_t, uint8_t>(
            midRow.data(), midRow.data() + midRow.size(), pLut, pLut,
            mRow.data(), iRow.data(), curW, outCol, &rowHasIns, lazyIns);
        require(okMid && outCol == curW && rowHasIns, "mid-row insertion parsed");
        for (int c = 0; c < curW; ++c) {
          require(mRow[(size_t)c] == codeA, "mid-row insertion writes expected mRow values");
          const uint8_t expect = (c == insCol) ? 2 : 0;
          require(iRow[(size_t)c] == expect, "mid-row back-fill and tail match expected");
        }

        // 7c. No lowercase: lazyIns=true leaves poisoned iRow untouched; lazyIns=false zeroes iRow.
        std::fill(mRow.begin(), mRow.end(), -1);
        std::fill(iRow.begin(), iRow.end(), (uint8_t)0xAA);
        outCol = -1;
        rowHasIns = true;
        bool okNone = lf::rf3_detail::parseRowInto<int8_t, uint8_t>(
            seq.data(), seq.data() + seq.size(), pLut, pLut,
            mRow.data(), iRow.data(), curW, outCol, &rowHasIns, lazyIns);
        require(okNone && outCol == curW && !rowHasIns, "insertion-free row parsed");
        for (int c = 0; c < curW; ++c) {
          require(mRow[(size_t)c] == codeA, "insertion-free row writes expected mRow values");
          const uint8_t expect = lazyIns ? (uint8_t)0xAA : (uint8_t)0;
          require(iRow[(size_t)c] == expect, "insertion-free row matches lazy/eager iRow contract");
        }
      }

      // 7d. parseRowInto<int, int> instantiation (leading lowercase and curW=0 null buffers).
      std::vector<int> mInt(4, -1);
      std::vector<int> iInt(4, 77);
      int outCol = -1;
      bool rowHasIns = false;
      const std::string lead4 = "abACDE";
      bool okInt = lf::rf3_detail::parseRowInto<int, int>(
          lead4.data(), lead4.data() + lead4.size(), pLut, pLut,
          mInt.data(), iInt.data(), 4, outCol, &rowHasIns, lazyIns);
      require(okInt && outCol == 4 && rowHasIns && iInt[0] == 2 && iInt[1] == 0 && iInt[2] == 0 && iInt[3] == 0,
              "parseRowInto<int, int> leading insertion parsed");
      require(mInt[0] == codeA, "parseRowInto<int, int> writes expected mRow");

      outCol = -1;
      rowHasIns = true;
      const std::string emptyRow = "ab";
      bool okZero = lf::rf3_detail::parseRowInto<int, int>(
          emptyRow.data(), emptyRow.data() + emptyRow.size(), pLut, pLut,
          nullptr, nullptr, 0, outCol, &rowHasIns, lazyIns);
      require(okZero && outCol == 0 && !rowHasIns, "parseRowInto curW=0 with null buffers stays clean");
    }
  }

  // 8. scanEntitiesParallel boundary when >=524288-byte input ends immediately after the first header '\n' (s == total).
  {
    std::string bigHeader = ">";
    bigHeader.append(530000, 'h');
    bigHeader.push_back('\n');
    std::vector<lf::rf3_detail::EntityScanSpec> specs(1);
    specs[0].unpaired = bigHeader;
    specs[0].seq = "ACDE";
    std::vector<std::vector<lf::rf3_detail::RecSlice>> kept;
    lf::rf3_detail::scanEntitiesParallel(specs, kept);
    require(kept.size() == 1 && kept[0].empty(),
            "scanEntitiesParallel handles trailing header newline at s == total cleanly");
  }

  std::printf("rf3_pool_empty_join_ub_test: ok\n");
  return 0;
}
