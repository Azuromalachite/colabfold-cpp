// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-mismatched-new-delete -Wno-missing-field-initializers -Wno-maybe-uninitialized -Wno-format-truncation -fsanitize=address,undefined -fno-sanitize-recover=all -I. -Ifeaturise featurise/colabfold_a3m_copies_test.cpp -o /tmp/opencode/colabfold_a3m_copies_test && /tmp/opencode/colabfold_a3m_copies_test
#include "af3_export.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

const std::string A = "ACDEFG";
const std::string B = "KLMN";

const std::string UNPAIRED_DIRECT =
    "#6,4\t2,1\n"
    ">101\n" + A + "----\n"
    ">u1\nACDEFA----\n"
    ">102\n------" + B + "\n"
    ">u2\n------KLAN\n";

const std::string UNPAIRED_DIRECT_AB =
    "#6,4\t1,1\n"
    ">101\n" + A + "----\n"
    ">u1\nACDEFA----\n"
    ">102\n------" + B + "\n"
    ">u2\n------KLAN\n";

const std::string UNPAIRED_WITH_QUERY =
    "#6,4\t2,1\n"
    ">query\n" + A + B + "\n"
    ">101\n" + A + "----\n"
    ">u1\nACDEFA----\n"
    ">102\n------" + B + "\n"
    ">u2\n------KLAN\n";

const std::string PAIRED_AND_UNPAIRED =
    "#6,4\t2,1\n"
    ">101\t102\n" + A + B + "\n"
    ">p1\nACDEFAKLMQ\n"
    ">p2\n------KLMA\n"
    ">101\n" + A + "----\n"
    ">u1\nACDqEFG----\n"
    ">102\n------" + B + "\n"
    ">u2\n------KLAN\n";

const std::string PAIRED_ONLY =
    "#6,4\t2,1\n"
    ">101\t102\n" + A + B + "\n"
    ">p1\nACDEFAKLMQ\n"
    ">p2\n------KLMA\n";

const std::string ONLY_A =
    "#6,4\t2,1\n"
    ">101\n" + A + "----\n"
    ">u1\nACDEFA----\n";

const std::string ONLY_B =
    "#6,4\t2,1\n"
    ">102\n------" + B + "\n"
    ">u2\n------KLAN\n";

bool hasAllGapRow(const lf::A3m& m) {
  for (const auto& s : m.sequences) {
    bool allGap = !s.empty();
    for (char c : s) {
      if (c != '-') { allGap = false; break; }
    }
    if (allGap) return true;
  }
  return false;
}

const lf::Entries::E* findEntry(const lf::Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) if (e.name == name) return &e;
  return nullptr;
}

std::vector<std::string> decodeMsaRows(const lf::Entries::E& entry, size_t tokens) {
  assert(entry.data() != nullptr);
  assert(entry.size() % tokens == 0);
  const auto* p = reinterpret_cast<const int32_t*>(entry.data());
  const size_t nRows = entry.size() / tokens;
  std::vector<std::string> rows;
  rows.reserve(nRows);
  static const char* ALPH = "ARNDCQEGHILKMFPSTWYVX-";
  for (size_t r = 0; r < nRows; ++r) {
    std::string row;
    row.reserve(tokens);
    for (size_t c = 0; c < tokens; ++c) {
      const int code = p[r * tokens + c] & 255;
      if (code == 31) {
        row.push_back(':');  // Chai-1 pad code (chai_pool.h PAD = 31)
      } else {
        assert(code >= 0 && code < 22);
        row.push_back(ALPH[code]);
      }
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

std::string writeTempA3m(const std::filesystem::path& dir, const char* name, const std::string& content) {
  auto p = dir / name;
  std::ofstream f(p, std::ios::binary);
  f << content;
  const bool ok = static_cast<bool>(f);
  assert(ok);
  return p.string();
}

template <typename Fn>
void expectThrows(Fn&& fn, const char* label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "expected throw for %s\n", label);
    assert(false);
  }
}

}  // namespace

int main() {
  const std::vector<std::string> A2B = {A, A, B};
  const std::vector<std::string> AB = {A, B};
  const std::vector<std::string> A2 = {A, A};

  // 1. a3mQuery: extracts only first record's aligned sequence, allows gapped first row,
  //    rejects interior whitespace / invalid bytes / empty headers / data before first '>'.
  assert(lf::a3mQuery(UNPAIRED_DIRECT) == A + "----");
  assert(lf::a3mQuery(">q\nACd.EF\n>bad\nX\n") == "ACEF");
  assert(lf::a3mQuery("").empty());
  assert(lf::a3mQuery("#comment only\n").empty());
  assert(lf::a3mQuery(">\nACDE\n").empty());
  assert(lf::a3mQuery(">   \t\nACDE\n").empty());
  assert(lf::a3mQuery("ACDE\n>q\nWXYZ\n").empty());
  assert(lf::a3mQuery(">q\n>h1\nACDE\n").empty());
  assert(lf::a3mQuery(">q\nAC DE\n").empty());
  assert(lf::a3mQuery(">q\nAC123DE\n").empty());
  assert(lf::a3mQuery("\r\n>q\r\nAC\r\nDE\r\n>h1\r\nZZZZ\r\n") == "ACDE");
  assert(lf::a3mQuery("  >q\nACDE\n>h1\nXY\n") == "ACDE");

  // 2. dropLeadingGapRow edge cases: comments, blank lines, multi-line gap rows, empty/invalid
  //    records preserved for parseA3m, and insertion-bearing homolog never promoted to query.
  assert(lf::dropLeadingGapRow(">101\n\n>102\nKLMN\n", B) == ">101\n\n>102\nKLMN\n");
  assert(lf::dropLeadingGapRow(">101\nabcd\n>102\nKLMN\n", B) == ">101\nabcd\n>102\nKLMN\n");
  assert(lf::dropLeadingGapRow("\n>101\nKLMN\n", B) == "\n>101\nKLMN\n");
  assert(lf::dropLeadingGapRow("#hdr\n>101\nKLMN\n", B) == "#hdr\n>101\nKLMN\n");
  assert(lf::dropLeadingGapRow("#6,4\t2,1\n>101\n----\n>102\nKLMN\n", B) == ">102\nKLMN\n");
  assert(lf::dropLeadingGapRow(">101\n--\n--\n>102\nKLMN\n", B) == ">102\nKLMN\n");
  assert(lf::dropLeadingGapRow(">101\n----\nKLMN\n", B) == ">101\n----\nKLMN\n");
  assert(lf::dropLeadingGapRow(">101\n----\n1234\n", B) == ">101\n----\n1234\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>u2\nKLqMN\n", B) == ">query\nKLMN\n>u2\nKLqMN\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>u2\nKL.MN\n", B) == ">query\nKLMN\n>u2\nKL.MN\n");
  assert(lf::dropLeadingGapRow(">101\n----\nabcd\n", B) == ">query\nKLMN\n");
  assert(lf::dropLeadingGapRow("KLMN\n>102\nKLMN\n", B) == "KLMN\n>102\nKLMN\n");
  // Mismatched or gapped second record must NOT have ">query\n<seq>\n" fabricated in front of it.
  assert(lf::dropLeadingGapRow(">101\n----\n>102\nXXXX\n>u2\nKLAN\n", B) == ">102\nXXXX\n>u2\nKLAN\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>102\nKL-N\n", B) == ">102\nKL-N\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>102\nKL1N\n", B) == ">102\nKL1N\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>\nKLMN\n", B) == ">\nKLMN\n");
  // Ambiguity-normalized protein match (B/Z/U/J/O via AMBIG_LUT) with insertions must still prepend ">query\n<seq>\n",
  // while an insertion-free ambiguous match must not spuriously duplicate row 0.
  assert(lf::dropLeadingGapRow(">101\n----\n>u2\nKLqUN\n", "KLCN") == ">query\nKLCN\n>u2\nKLqUN\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>u2\nKLqMC\n", "KLMU") == ">query\nKLMU\n>u2\nKLqMC\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>u2\nKLMC\n", "KLMU") == ">u2\nKLMC\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>u2\nKLqDN\n", "KLBN") == ">query\nKLBN\n>u2\nKLqDN\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>u2\nKLqEZ\n", "KLZZ") == ">query\nKLZZ\n>u2\nKLqEZ\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>u2\nKLqBN\n", "KLDN") == ">query\nKLDN\n>u2\nKLqBN\n");
  assert(lf::dropLeadingGapRow(">101\n----\n>u2\nKLqZN\n", "KLEN") == ">query\nKLEN\n>u2\nKLqZN\n");

  // 2b. Strict ColabFold header check: ordinary "# comment" or malformed "#..." lines are never treated as ColabFold headers.
  assert(lf::detail::isColabFoldHeaderLine("#6,4\t2,1\n>101\n"));
  assert(lf::detail::isColabFoldHeaderLine("#6,4\t2,1  \r\n>101\n"));
  assert(lf::detail::isColabFoldHeaderLine("#10\t1\n"));
  assert(!lf::detail::isColabFoldHeaderLine("# comment\n>101\t102\n"));
  assert(!lf::detail::isColabFoldHeaderLine("#\n>101\t102\n"));
  assert(!lf::detail::isColabFoldHeaderLine("#6,4\n>101\t102\n"));
  assert(!lf::detail::isColabFoldHeaderLine("#6,4\t2\n>101\t102\n"));
  assert(!lf::detail::isColabFoldHeaderLine("#0,4\t2,1\n>101\t102\n"));
  assert(!lf::detail::isColabFoldHeaderLine("#6,4\t2,0\n>101\t102\n"));
  assert(!lf::detail::isColabFoldHeaderLine("#6,4#\t2,1\n>101\t102\n"));
  assert(!lf::detail::isColabFoldHeaderLine("#6,4\t2,1#extra\n>101\t102\n"));
  {
    const std::string plainComment = "# comment\n>101\t102\n" + A + B + "\n>p1\nACDEFAKLMQ\n";
    assert(lf::colabFoldChains(plainComment, A2B) == A2B);
    std::vector<std::string> u = {plainComment}, p;
    assert(!lf::splitColabFoldA3m(u, p, AB));
    assert(u.size() == 1 && p.empty());
  }

  // 3. splitColabFoldA3m guards: empty vector returns false; gapped/empty/malformed paired blocks throw.
  {
    std::vector<std::string> emptyU, emptyP;
    const bool okEmpty = lf::splitColabFoldA3m(emptyU, emptyP, AB);
    assert(!okEmpty);
    expectThrows([&] {
      std::vector<std::string> gappedPaired = {"#6,4\t1,1\n>101\t102\n" + A + "----\n>p1\nACDEFAKLMQ\n"};
      std::vector<std::string> outP;
      lf::splitColabFoldA3m(gappedPaired, outP, AB);
    }, "gapped paired query");
    expectThrows([&] {
      std::vector<std::string> emptyPaired = {"#6,4\t1,1\n>101\t102\n\n>101\n" + A + "----\n"};
      std::vector<std::string> outP;
      lf::splitColabFoldA3m(emptyPaired, outP, AB);
    }, "empty paired query");
    expectThrows([&] {
      std::vector<std::string> badPaired = {"#6,4\t1,1\n>101\t102\n" + A + B + "\n>p1\nACDEFA1234\n"};
      std::vector<std::string> outP;
      lf::splitColabFoldA3m(badPaired, outP, AB);
    }, "malformed paired homolog");
    expectThrows([&] {
      std::vector<std::string> allGapRow0 = {"#6,4\t1,1\n>101\n----------\n>u1\nACDEFA----\n"};
      lf::spreadOverCopies(allGapRow0, AB, A2B, false);
    }, "all-gap row 0 in merged A3M");

    // Comment lines and leading-whitespace '>' homolog headers are handled consistently across validation and FASTA scanning.
    std::vector<std::string> commentAndWs = {
        "#6,4\t1,1\n>101\t102\n" + A + B + "\n#comment inside paired\n  >p1\nACDEFAKLMQ\n>101\n" + A + "----\n#comment inside unpaired\n  >u1\nACDEFA----\n"};
    std::vector<std::string> outP;
    assert(lf::splitColabFoldA3m(commentAndWs, outP, AB));
    assert((lf::parseA3m(outP[0]).sequences == std::vector<std::string>{A + B, "ACDEFAKLMQ"}));
    assert(commentAndWs.size() == 2);
    assert((lf::parseA3m(commentAndWs[0]).sequences == std::vector<std::string>{A, A, "ACDEFA"}));
    assert((lf::parseA3m(commentAndWs[1]).sequences == std::vector<std::string>{B}));

    // CRLF line endings, trailing spaces on headers, and intermediate '#' comments in splitColabFoldA3m.
    std::vector<std::string> crlfPaired = {
        "#6,4\t1,1  \r\n# header comment\r\n  >101\t102 \t\r\n" + A + B + "\r\n>p1\r\nACDEFAKLMQ\r\n  >101  \r\n" + A + "----\r\n>u1\r\nACDEFA----\r\n>102\r\n------" + B + "\r\n>u2\r\n------KLAN\r\n"};
    std::vector<std::string> outCrlfP;
    assert(lf::splitColabFoldA3m(crlfPaired, outCrlfP, AB));
    assert((lf::parseA3m(outCrlfP[0]).sequences == std::vector<std::string>{A + B, "ACDEFAKLMQ"}));
    assert(crlfPaired.size() == 2);
    assert((lf::parseA3m(crlfPaired[0]).sequences == std::vector<std::string>{A, A, "ACDEFA"}));
    assert((lf::parseA3m(crlfPaired[1]).sequences == std::vector<std::string>{B, B, "KLAN"}));

    // Prefix-collision header ">101\t1020" is not treated as a ColabFold paired header.
    std::vector<std::string> badHdrPrefix = {"#6,4\t1,1\n>101\t1020\n" + A + B + "\n>p1\nACDEFAKLMQ\n"};
    std::vector<std::string> outPrefixP;
    assert(!lf::splitColabFoldA3m(badHdrPrefix, outPrefixP, AB));

    // >262 KB merged ColabFold A3M exercises the parallel partitionFastaChunks path in validateMergedA3m.
    {
      std::string bigValid = "#6,4\t2,1\n>101\t102\n" + A + B + "\n";
      bigValid.reserve(300000);
      for (int i = 0; i < 9000; ++i) bigValid += ">p" + std::to_string(i) + "\nACDEFAKLMQ\n";
      bigValid += ">101\n" + A + "----\n";
      for (int i = 0; i < 9000; ++i) bigValid += ">u" + std::to_string(i) + "\nACDEFA----\n";
      assert(bigValid.size() > 270000);
      std::vector<std::string> bigU = {bigValid}, bigP;
      assert(lf::splitColabFoldA3m(bigU, bigP, AB));
      assert(lf::parseA3m(bigP[0]).sequences.size() == 9001);
      assert(lf::parseA3m(bigU[0]).sequences.size() == 9002);

      // Malformed residue past 262 KB must still throw in the parallel validator.
      std::string bigBad = bigValid + ">u_bad\nACDEF1----\n";
      expectThrows([&] {
        std::vector<std::string> u = {bigBad}, p;
        lf::splitColabFoldA3m(u, p, AB);
      }, "parallel validateMergedA3m invalid residue past 262 KB");

      // Ragged row past 262 KB must also throw in the parallel validator.
      std::string bigRagged = bigValid + ">u_short\nACDEF----\n";
      expectThrows([&] {
        std::vector<std::string> u = {bigRagged}, p;
        lf::splitColabFoldA3m(u, p, AB);
      }, "parallel validateMergedA3m ragged row past 262 KB");

      // >262 KB with leading-whitespace '>' headers exercises partitionFastaChunks on indented record boundaries.
      std::string bigWs = "#6,4\t2,1\n  >101\t102\n" + A + B + "\n";
      bigWs.reserve(320000);
      for (int i = 0; i < 9000; ++i) bigWs += "  >p" + std::to_string(i) + "\nACDEFAKLMQ\n";
      bigWs += "\t>101\n" + A + "----\n";
      for (int i = 0; i < 9000; ++i) bigWs += " >u" + std::to_string(i) + "\nACDEFA----\n";
      assert(bigWs.size() > 270000);
      const auto wsCuts = lf::chai_detail::partitionFastaChunks(bigWs.data(), bigWs.size());
      assert(wsCuts.size() >= 3);
      // Chunked chaiFastaForEachRange across wsCuts must yield the exact same records as unchunked chaiFastaForEach.
      std::vector<std::pair<std::string, std::string>> wholeRecs, chunkRecs;
      lf::chai_detail::chaiFastaForEach(bigWs, [&](std::string_view h, std::string_view s) {
        wholeRecs.emplace_back(std::string(h), std::string(s));
      });
      for (size_t ci = 0; ci + 1 < wsCuts.size(); ++ci) {
        lf::chai_detail::chaiFastaForEachRange(
            bigWs.data() + wsCuts[ci], wsCuts[ci + 1] - wsCuts[ci],
            [&](std::string_view h, std::string_view s) {
              chunkRecs.emplace_back(std::string(h), std::string(s));
            });
      }
      assert(chunkRecs == wholeRecs);
      std::vector<std::string> bigWsU = {bigWs}, bigWsP;
      assert(lf::splitColabFoldA3m(bigWsU, bigWsP, AB));
      assert(lf::parseA3m(bigWsP[0]).sequences.size() == 9001);
      assert(lf::parseA3m(bigWsU[0]).sequences.size() == 9002);

      std::string bigWsBad = bigWs + "  >u_bad\nACDEF1----\n";
      expectThrows([&] {
        std::vector<std::string> u = {bigWsBad}, p;
        lf::splitColabFoldA3m(u, p, AB);
      }, "parallel validateMergedA3m invalid residue with leading-ws headers past 262 KB");

      // >262 KB plain FASTA with indented row-0 query header must preserve row 0 in chaiSplitMerged,
      // chaiA3mTableFlat, chaiServerTableFlat (>=131 KB), and exportAf3(--family=chai1).
      std::string bigPlainWs = "  >query\n" + A + B + "\n";
      bigPlainWs.reserve(300000);
      for (int i = 0; i < 16000; ++i) bigPlainWs += ">h" + std::to_string(i) + "\nACDEFAKLMQ\n";
      assert(bigPlainWs.size() > 270000);
      auto splitRes = lf::chaiSplitMerged(bigPlainWs, {6, 4}, {101, 102}, true);
      assert(splitRes.size() == 2);
      assert(lf::parseA3m(splitRes[0]).sequences.size() == 16001);
      assert(lf::parseA3m(splitRes[0]).sequences[0] == A);
      assert(lf::parseA3m(splitRes[1]).sequences[0] == B);

      const auto a3mFlat = lf::chaiA3mTableFlat(bigPlainWs, 5);
      assert(a3mFlat.rows.size() == 16001);
      assert(a3mFlat.rows[0].seq == A + B);

      const auto srvFlat = lf::chaiServerTableFlat(bigPlainWs, "", true);
      assert(srvFlat.rows.size() == 16001);
      assert(srvFlat.rows[0].seq == A + B);

      auto bigDir = std::filesystem::temp_directory_path() / ("cf_a3m_big_plain_" + std::to_string(::getpid()));
      std::filesystem::create_directories(bigDir);
      struct BigCleanup {
        std::filesystem::path dir;
        ~BigCleanup() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
      } bigCleanup{bigDir};
      const std::string pBigPlainWs = writeTempA3m(bigDir, "big_plain_ws.a3m", bigPlainWs);
      auto rBigChai = lf::exportAf3(
          lf::Args({"--sequence=" + A + ":" + B, "--a3m=" + pBigPlainWs, "--no-weights", "--family=chai1"}));
      const auto* bigChaiMsa = findEntry(rBigChai.entries, "batch.msaPacked");
      assert(bigChaiMsa != nullptr);
      const auto bigChaiRows = decodeMsaRows(*bigChaiMsa, A.size() + B.size());
      assert(bigChaiRows.size() >= 2 && bigChaiRows[0] == A + B);
    }
  }

  // 4. Unpaired-only A2B without combined query row: no throw, strips cross-chain gap rows
  //    and leading all-gap row for chain B.
  {
    auto held = lf::colabFoldChains(UNPAIRED_DIRECT, A2B);
    assert(held == AB);
    std::vector<std::string> unpaired = {UNPAIRED_DIRECT};
    std::vector<std::string> paired;
    const bool split = lf::splitColabFoldA3m(unpaired, paired, held);
    assert(!split);
    lf::spreadOverCopies(unpaired, held, A2B, false);
    assert(unpaired.size() == 3);
    assert(unpaired[0] == unpaired[1]);
    auto mA = lf::parseA3m(unpaired[0]);
    auto mB = lf::parseA3m(unpaired[2]);
    assert((mA.sequences == std::vector<std::string>{A, "ACDEFA"}));
    assert((mB.sequences == std::vector<std::string>{B, "KLAN"}));
    assert(unpaired[2].rfind(">102\n", 0) == 0);
  }

  // 5. Unpaired-only A2B with combined query row: strips cross-chain gap rows from unpaired MSAs.
  {
    auto held = lf::colabFoldChains(UNPAIRED_WITH_QUERY, A2B);
    assert(held == AB);
    std::vector<std::string> unpaired = {UNPAIRED_WITH_QUERY};
    std::vector<std::string> paired;
    const bool split = lf::splitColabFoldA3m(unpaired, paired, held);
    assert(!split);
    lf::spreadOverCopies(unpaired, held, A2B, false);
    assert(unpaired.size() == 3);
    assert(unpaired[0] == unpaired[1]);
    auto mA = lf::parseA3m(unpaired[0]);
    auto mB = lf::parseA3m(unpaired[2]);
    assert((mA.sequences == std::vector<std::string>{A, A, "ACDEFA"}));
    assert((mB.sequences == std::vector<std::string>{B, B, "KLAN"}));
    for (const auto& s : unpaired) assert(!hasAllGapRow(lf::parseA3m(s)));
  }

  // 6. ONLY_A, ONLY_B, and insertion-bearing first homolog for chain B.
  {
    auto heldA = lf::colabFoldChains(ONLY_A, A2B);
    assert(heldA == AB);
    std::vector<std::string> uA = {ONLY_A};
    std::vector<std::string> pA;
    const bool splitA = lf::splitColabFoldA3m(uA, pA, heldA);
    assert(!splitA);
    lf::spreadOverCopies(uA, heldA, A2B, false);
    assert((lf::parseA3m(uA[0]).sequences == std::vector<std::string>{A, "ACDEFA"}));
    assert((lf::parseA3m(uA[2]).sequences == std::vector<std::string>{B}));

    auto heldB = lf::colabFoldChains(ONLY_B, A2B);
    assert(heldB == AB);
    std::vector<std::string> uB = {ONLY_B};
    lf::spreadOverCopies(uB, heldB, A2B, false);
    assert((lf::parseA3m(uB[0]).sequences == std::vector<std::string>{A}));
    assert((lf::parseA3m(uB[2]).sequences == std::vector<std::string>{B, "KLAN"}));

    const std::string bInsNoHeader = "#6,4\t2,1\n>101\n" + A + "----\n>u1\nACDEFA----\n>u2\n------KLqMN\n";
    std::vector<std::string> uIns = {bInsNoHeader};
    lf::spreadOverCopies(uIns, AB, A2B, false);
    auto mBIns = lf::parseA3m(uIns[2]);
    assert((mBIns.sequences == std::vector<std::string>{B, B}));
    assert((mBIns.deletions[0] == std::vector<int>{0, 0, 0, 0}));
    assert((mBIns.deletions[1] == std::vector<int>{0, 0, 1, 0}));
  }

  // 7. Paired + unpaired A2B preserves gap rows in paired MSAs and strips them in unpaired MSAs.
  {
    auto held = lf::colabFoldChains(PAIRED_AND_UNPAIRED, A2B);
    assert(held == AB);
    std::vector<std::string> unpaired = {PAIRED_AND_UNPAIRED};
    std::vector<std::string> paired;
    const bool split = lf::splitColabFoldA3m(unpaired, paired, held);
    assert(split);
    lf::spreadOverCopies(unpaired, held, A2B, false);
    lf::spreadOverCopies(paired, held, A2B, true);
    assert(paired.size() == 3 && paired[0] == paired[1]);
    assert((lf::parseA3m(paired[0]).sequences == std::vector<std::string>{A, "ACDEFA", "------"}));
    assert((lf::parseA3m(paired[2]).sequences == std::vector<std::string>{B, "KLMQ", "KLMA"}));
    assert(unpaired.size() == 3 && unpaired[0] == unpaired[1]);
    for (const auto& s : unpaired) assert(!hasAllGapRow(lf::parseA3m(s)));
    assert((lf::parseA3m(unpaired[0]).sequences == std::vector<std::string>{A, A, "ACDEFG"}));
    assert((lf::parseA3m(unpaired[2]).sequences == std::vector<std::string>{B, B, "KLAN"}));
  }

  // 8. Paired-only A2B preserves paired gap rows and emits query-only unpaired rows.
  {
    auto held = lf::colabFoldChains(PAIRED_ONLY, A2B);
    assert(held == AB);
    std::vector<std::string> unpaired = {PAIRED_ONLY};
    std::vector<std::string> paired;
    const bool split = lf::splitColabFoldA3m(unpaired, paired, held);
    assert(split);
    lf::spreadOverCopies(unpaired, held, A2B, false);
    lf::spreadOverCopies(paired, held, A2B, true);
    assert((lf::parseA3m(paired[0]).sequences == std::vector<std::string>{A, "ACDEFA", "------"}));
    assert((lf::parseA3m(paired[2]).sequences == std::vector<std::string>{B, "KLMQ", "KLMA"}));
    assert((lf::parseA3m(unpaired[0]).sequences == std::vector<std::string>{A}));
    assert((lf::parseA3m(unpaired[2]).sequences == std::vector<std::string>{B}));
  }

  // 9. Homomer A2 spreads cleanly without changing rows.
  {
    const std::string homomer = "#6\t2\n>101\n" + A + "\n>u1\nACDEFA\n";
    auto held = lf::colabFoldChains(homomer, A2);
    assert((held == std::vector<std::string>{A}));
    std::vector<std::string> unpaired = {homomer};
    std::vector<std::string> paired;
    const bool split = lf::splitColabFoldA3m(unpaired, paired, held);
    assert(!split);
    lf::spreadOverCopies(unpaired, held, A2, false);
    assert(unpaired.size() == 2 && unpaired[0] == unpaired[1]);
    assert((lf::parseA3m(unpaired[0]).sequences == std::vector<std::string>{A, "ACDEFA"}));
  }

  // 10. End-to-end exportAf3 across A2B and AB, paired/unpaired/onlyA/onlyB, multiple families,
  //     insertion deletionMean check, and negative tests for corrupt/ragged rows.
  {
    auto dir = std::filesystem::temp_directory_path() / ("cf_a3m_copies_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    struct Cleanup {
      std::filesystem::path dir;
      ~Cleanup() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    } cleanup{dir};

    const std::string pDirect = writeTempA3m(dir, "direct.a3m", UNPAIRED_DIRECT);
    const std::string pDirectAB = writeTempA3m(dir, "direct_ab.a3m", UNPAIRED_DIRECT_AB);
    const std::string pWithQuery = writeTempA3m(dir, "with_query.a3m", UNPAIRED_WITH_QUERY);
    const std::string pOnlyA = writeTempA3m(dir, "only_a.a3m", ONLY_A);
    const std::string pOnlyB = writeTempA3m(dir, "only_b.a3m", ONLY_B);
    const std::string pPairedUnp = writeTempA3m(dir, "paired_unp.a3m", PAIRED_AND_UNPAIRED);
    const std::string pPairedOnly = writeTempA3m(dir, "paired_only.a3m", PAIRED_ONLY);
    const std::string pInsHom = writeTempA3m(
        dir, "ins_hom.a3m", "#6,4\t2,1\n>101\n" + A + "----\n>u1\nACDEFA----\n>u2\n------KLqMN\n");
    const std::string pCorruptRow0 = writeTempA3m(
        dir, "corrupt_row0.a3m", "#6,4\t2,1\n>query\nAC 123 DEFGKLMN\n>u1\nACDEFA----\n");
    const std::string pCorruptPairedRow0 = writeTempA3m(
        dir, "corrupt_paired_row0.a3m",
        "#6,4\t2,1\n>101\t102\nAC 123 DEFGKLMN\n>p1\nACDEFAKLMQ\n>101\nACDEFG----\n>102\n------KLMN\n");
    const std::string pRaggedUnp = writeTempA3m(
        dir, "ragged_unp.a3m", "#6,4\t2,1\n>query\n" + A + B + "\n>u1\nACDEFA\n>u2\n------KLAN\n");
    const std::string pRaggedDirectAB = writeTempA3m(
        dir, "ragged_ab.a3m", "#6,4\t1,1\n>101\n" + A + "----\n>u1\nACDEFA\n>102\n------" + B + "\n");
    const std::string pMismatchChainB = writeTempA3m(
        dir, "mismatch_b.a3m", "#6,4\t2,1\n>101\n" + A + "----\n>u1\nACDEFA----\n>102\n------XXXX\n>u2\n------KLAN\n");
    const std::string pGappedChainB = writeTempA3m(
        dir, "gapped_b.a3m", "#6,4\t2,1\n>101\n" + A + "----\n>u1\nACDEFA----\n>102\n------KL-N\n>u2\n------KLAN\n");
    const std::string pCrlfPaired = writeTempA3m(
        dir, "crlf_paired.a3m",
        "#6,4\t2,1 \r\n>101\t102 \r\n" + A + B + "\r\n>p1\r\nACDEFAKLMQ\r\n>p2\r\n------KLMA\r\n>101 \r\n" + A + "----\r\n>u1\r\nACDqEFG----\r\n>102\r\n------" + B + "\r\n>u2\r\n------KLAN\r\n");
    const std::string pAmbigIns = writeTempA3m(
        dir, "ambig_ins.a3m",
        "#6,4\t2,1\n>101\n" + A + "----\n>u1\nACDEFA----\n>u2\n------KLqUN\n");
    const std::string pCommentGapped = writeTempA3m(
        dir, "comment_gapped.a3m",
        "# plain comment\n>101\n" + A + "----\n>u1\nACDEFA----\n>102\n------" + B + "\n");
    const std::string pCommentWs = writeTempA3m(
        dir, "comment_ws.a3m",
        "#6,4\t2,1\n>101\t102\n" + A + B + "\n#comment inside paired\n  >p1\nACDEFAKLMQ\n  >p2\n------KLMA\n>101\n" + A + "----\n#comment inside unpaired\n  >u1\nACDqEFG----\n>102\n------" + B + "\n  >u2\n------KLAN\n");
    const std::string pPairedUnpAB = writeTempA3m(
        dir, "paired_unp_ab.a3m",
        "#6,4\t1,1\n>101\t102\n" + A + B + "\n>p1\nACDEFAKLMQ\n>p2\n------KLMA\n>101\n" + A + "----\n>u1\nACDqEFG----\n>102\n------" + B + "\n>u2\n------KLAN\n");
    const std::string pCommentWsAB = writeTempA3m(
        dir, "comment_ws_ab.a3m",
        "#6,4\t1,1\n>101\t102\n" + A + B + "\n#comment inside paired\n  >p1\nACDEFAKLMQ\n  >p2\n------KLMA\n>101\n" + A + "----\n#comment inside unpaired\n  >u1\nACDqEFG----\n>102\n------" + B + "\n  >u2\n------KLAN\n");
    const std::string pNonAdjABA = writeTempA3m(
        dir, "non_adj_aba.a3m",
        "#6,4\t2,1\n>101\n" + A + "----\n>u1\nACDEFA----\n>102\n------" + B + "\n>u2\n------KLAN\n");
    const std::string pNonAdjABB = writeTempA3m(
        dir, "non_adj_abb.a3m",
        "#6,4\t1,2\n>101\n" + A + "----\n>u1\nACDEFA----\n>102\n------" + B + "\n>u2\n------KLAN\n");

    const std::string seqA2B = A + ":" + A + ":" + B;
    const std::string seqAB = A + ":" + B;
    const size_t tokA2B = A.size() + A.size() + B.size();
    const size_t tokAB = A.size() + B.size();

    auto r1 = lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pDirect, "--no-weights", "--family=alphafold3"}));
    auto r2 = lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pWithQuery, "--no-weights", "--family=alphafold3"}));
    auto r3 = lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pOnlyA, "--no-weights", "--family=alphafold3"}));
    auto r4 = lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pOnlyB, "--no-weights", "--family=alphafold3"}));
    const auto* msa1 = findEntry(r1.entries, "batch.msaPacked");
    const auto* msa2 = findEntry(r2.entries, "batch.msaPacked");
    const auto* msa3 = findEntry(r3.entries, "batch.msaPacked");
    const auto* msa4 = findEntry(r4.entries, "batch.msaPacked");
    assert(msa1 != nullptr && msa2 != nullptr && msa3 != nullptr && msa4 != nullptr);
    assert(msa1->bytes() == msa2->bytes() && msa1->data() != nullptr && msa2->data() != nullptr);
    assert(std::memcmp(msa1->data(), msa2->data(), msa1->bytes()) == 0);
    const auto rows1 = decodeMsaRows(*msa1, tokA2B);
    const auto rows3 = decodeMsaRows(*msa3, tokA2B);
    const auto rows4 = decodeMsaRows(*msa4, tokA2B);
    assert((rows1 == std::vector<std::string>{A + A + B, "ACDEFAACDEFAKLAN"}));
    assert((rows3 == std::vector<std::string>{A + A + B, "ACDEFAACDEFA----"}));
    assert((rows4 == std::vector<std::string>{A + A + B, "------------KLAN"}));

    // Heteromer without copies (A:B) with UNPAIRED_DIRECT must also succeed without throwing.
    auto rAB = lf::exportAf3(lf::Args({"--sequence=" + seqAB, "--a3m=" + pDirectAB, "--no-weights", "--family=alphafold3"}));
    const auto* msaAB = findEntry(rAB.entries, "batch.msaPacked");
    assert(msaAB != nullptr);
    assert((decodeMsaRows(*msaAB, tokAB) == std::vector<std::string>{A + B, "ACDEFAKLAN"}));

    // Homolog with lowercase insertion for chain B keeps query deletion=0 and deletionMean=0.5 (not 1.0),
    // including when the homolog uses an ambiguity-equivalent residue (U -> C via detail::AMBIG_LUT).
    auto rIns = lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pInsHom, "--no-weights", "--family=alphafold3"}));
    const auto* delMean = findEntry(rIns.entries, "batch.deletionMean");
    assert(delMean != nullptr && delMean->size() == tokA2B);
    const auto* dm = reinterpret_cast<const float*>(delMean->data());
    assert(dm[12] == 0.0f && dm[13] == 0.0f && std::fabs(dm[14] - 0.5f) < 1e-6f && dm[15] == 0.0f);

    const std::string seqA2C = A + ":" + A + ":KLCN";
    auto rAmbigIns = lf::exportAf3(lf::Args({"--sequence=" + seqA2C, "--a3m=" + pAmbigIns, "--no-weights", "--family=alphafold3"}));
    const auto* dmAmbigEntry = findEntry(rAmbigIns.entries, "batch.deletionMean");
    assert(dmAmbigEntry != nullptr && dmAmbigEntry->size() == tokA2B);
    const auto* dmAmbig = reinterpret_cast<const float*>(dmAmbigEntry->data());
    assert(dmAmbig[12] == 0.0f && dmAmbig[13] == 0.0f && std::fabs(dmAmbig[14] - 0.5f) < 1e-6f && dmAmbig[15] == 0.0f);

    // Non-adjacent copy layouts (A:B:A and A:B:B) spread each distinct chain's rows to its copies.
    const std::string seqABA = A + ":" + B + ":" + A;
    auto rABA = lf::exportAf3(lf::Args({"--sequence=" + seqABA, "--a3m=" + pNonAdjABA, "--no-weights", "--family=alphafold3"}));
    const auto* msaABA = findEntry(rABA.entries, "batch.msaPacked");
    assert(msaABA != nullptr);
    assert((decodeMsaRows(*msaABA, A.size() + B.size() + A.size()) ==
            std::vector<std::string>{A + B + A, "ACDEFAKLANACDEFA"}));

    const std::string seqABB = A + ":" + B + ":" + B;
    auto rABB = lf::exportAf3(lf::Args({"--sequence=" + seqABB, "--a3m=" + pNonAdjABB, "--no-weights", "--family=alphafold3"}));
    const auto* msaABB = findEntry(rABB.entries, "batch.msaPacked");
    assert(msaABB != nullptr);
    assert((decodeMsaRows(*msaABB, A.size() + B.size() + B.size()) ==
            std::vector<std::string>{A + B + B, "ACDEFAKLANKLAN"}));

    // Paired + unpaired, paired-only, CRLF paired, comment/leading-ws, and direct unpaired end-to-end across families.
    for (const char* fam : {"alphafold3", "boltz2", "chai1", "protenix1", "rosettafold3"}) {
      auto rPU = lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pPairedUnp, "--no-weights", std::string("--family=") + fam}));
      auto rPO = lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pPairedOnly, "--no-weights", std::string("--family=") + fam}));
      auto rDirFam = lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pDirect, "--no-weights", std::string("--family=") + fam}));
      auto rCrlfFam = lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pCrlfPaired, "--no-weights", std::string("--family=") + fam}));
      auto rCmtFam = lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pCommentWs, "--no-weights", std::string("--family=") + fam}));
      for (const auto* res : {&rPU, &rPO, &rDirFam, &rCrlfFam, &rCmtFam}) {
        const auto* msaPacked = findEntry(res->entries, "batch.msaPacked");
        const auto* profile = findEntry(res->entries, "batch.profile");
        assert(msaPacked != nullptr || profile != nullptr);
        if (msaPacked != nullptr) {
          const auto rows = decodeMsaRows(*msaPacked, tokA2B);
          assert(rows.size() >= 2 && rows[0] == A + A + B);
        }
      }
      // CRLF and comment/leading-whitespace variants must produce byte-identical MSA tensors to pPairedUnp.
      const auto* mPU = findEntry(rPU.entries, "batch.msaPacked");
      const auto* mCrlf = findEntry(rCrlfFam.entries, "batch.msaPacked");
      const auto* mCmt = findEntry(rCmtFam.entries, "batch.msaPacked");
      if (mPU != nullptr && mCrlf != nullptr && mCmt != nullptr) {
        assert(mPU->bytes() == mCrlf->bytes() && std::memcmp(mPU->data(), mCrlf->data(), mPU->bytes()) == 0);
        assert(mPU->bytes() == mCmt->bytes() && std::memcmp(mPU->data(), mCmt->data(), mPU->bytes()) == 0);
      }
      // Copy-free heteromer (A:B) with comment lines and leading-whitespace '>' headers across all 5 families.
      auto rPUAB = lf::exportAf3(lf::Args({"--sequence=" + seqAB, "--a3m=" + pPairedUnpAB, "--no-weights", std::string("--family=") + fam}));
      auto rCmtAB = lf::exportAf3(lf::Args({"--sequence=" + seqAB, "--a3m=" + pCommentWsAB, "--no-weights", std::string("--family=") + fam}));
      const auto* mPUAB = findEntry(rPUAB.entries, "batch.msaPacked");
      const auto* mCmtAB = findEntry(rCmtAB.entries, "batch.msaPacked");
      const auto* profAB = findEntry(rCmtAB.entries, "batch.profile");
      assert(mCmtAB != nullptr || profAB != nullptr);
      if (mPUAB != nullptr && mCmtAB != nullptr) {
        assert(mPUAB->bytes() == mCmtAB->bytes() && std::memcmp(mPUAB->data(), mCmtAB->data(), mPUAB->bytes()) == 0);
        const auto rowsAB = decodeMsaRows(*mCmtAB, tokAB);
        assert(rowsAB.size() >= 2 && rowsAB[0] == A + B);
      }
    }

    // Corrupt row 0, ragged short rows, plain '#' comment gapped query, and mismatched/gapped chain-B queries must throw across families.
    for (const char* fam : {"alphafold3", "boltz2", "chai1", "protenix1", "rosettafold3"}) {
      expectThrows([&] {
        lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pMismatchChainB, "--no-weights", std::string("--family=") + fam}));
      }, (std::string("mismatched chain B query ") + fam).c_str());
      expectThrows([&] {
        lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pGappedChainB, "--no-weights", std::string("--family=") + fam}));
      }, (std::string("gapped chain B query ") + fam).c_str());
    }
    expectThrows([&] {
      lf::exportAf3(lf::Args({"--sequence=" + seqAB, "--a3m=" + pCommentGapped, "--no-weights", "--family=alphafold3"}));
    }, "plain # comment with gapped query must not be treated as ColabFold header");
    expectThrows([&] {
      lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pCommentGapped, "--no-weights", "--family=alphafold3"}));
    }, "plain # comment with gapped query A2B must not be treated as ColabFold header");
    expectThrows([&] {
      lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pCorruptRow0, "--no-weights", "--family=alphafold3"}));
    }, "corrupt row 0 unpaired");
    expectThrows([&] {
      lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pCorruptPairedRow0, "--no-weights", "--family=alphafold3"}));
    }, "corrupt row 0 paired");
    expectThrows([&] {
      lf::exportAf3(lf::Args({"--sequence=" + seqA2B, "--a3m=" + pRaggedUnp, "--no-weights", "--family=alphafold3"}));
    }, "ragged short row A2B");
    expectThrows([&] {
      lf::exportAf3(lf::Args({"--sequence=" + seqAB, "--a3m=" + pRaggedDirectAB, "--no-weights", "--family=alphafold3"}));
    }, "ragged short row AB");
    for (const char* badMaxMsa : {"--max-msa", "--max-msa=", "--max-msa= ", "--max-msa=0", "--max-msa=-4", "--max-msa=1.5", "--max-msa=abc"}) {
      expectThrows([&] {
        lf::exportAf3(lf::Args({"--sequence=" + A, "--no-weights", "--family=alphafold3", badMaxMsa}));
      }, (std::string("invalid ") + badMaxMsa).c_str());
    }
    {
      auto rOk = lf::exportAf3(lf::Args({"--sequence=" + A, "--no-weights", "--family=alphafold3", "--max-msa=16"}));
      const auto* numMsa = findEntry(rOk.entries, "batch.numMsa");
      assert(numMsa != nullptr && numMsa->isMeta() && numMsa->value == "16");
    }
  }

  std::printf("colabfold_a3m_copies_test: PASS\n");
  return 0;
}
