// Regression test for OFold --cyclic-chains/--max-msa= refusals and af3 residueNumbers cleaned-sequence length.
// g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread featurise/ofold_cyclic_and_numbering_test.cpp -ldl -o /tmp/opencode/ofold_cyclic_and_numbering_test && /tmp/opencode/ofold_cyclic_and_numbering_test
#include "af3_export.h"
#include "ofold_features.h"
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void require(bool cond, const char* what) {
  if (!cond) throw std::runtime_error(std::string("check failed: ") + what);
}

template <class Fn>
static void expectThrows(Fn&& fn, const std::string& needle, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (msg.find(needle) == std::string::npos)
      throw std::runtime_error(std::string(label) + ": expected '" + needle + "' in '" + msg + "'");
    return;
  }
  throw std::runtime_error(std::string(label) + ": expected exception containing '" + needle + "'");
}

int main() {
  fs::path fixtures = fs::path(__FILE__).parent_path() / "fixtures/ccd";
  if (!fs::is_directory(fixtures)) fixtures = fs::is_directory("fixtures/ccd") ? "fixtures/ccd" : "featurise/fixtures/ccd";
  const fs::path ccdPath = fixtures / "GLY.cif";
  require(fs::exists(ccdPath), "GLY.cif fixture missing");

  auto runOfold = [&](std::vector<std::string> extra) {
    std::vector<std::string> flags = {"out", "--no-weights", "--sequence=GG", "--ccd=" + ccdPath.string()};
    flags.insert(flags.end(), extra.begin(), extra.end());
    return lf::exportOfold(lf::Args(flags));
  };

  // 1. exportOfold must refuse --cyclic-chains (and bare --cyclic-chains / --cyclic).
  expectThrows([&] { runOfold({"--cyclic-chains=0"}); }, "cyclic-chains", "ofold --cyclic-chains=0");
  expectThrows([&] { runOfold({"--cyclic-chains"}); }, "cyclic-chains", "ofold --cyclic-chains");
  expectThrows([&] { runOfold({"--cyclic=0"}); }, "cyclic", "ofold --cyclic=0");

  // 2. exportOfold must reject empty/whitespace/bare --max-msa instead of falling back to default.
  expectThrows([&] { runOfold({"--max-msa="}); }, "max-msa", "ofold --max-msa=");
  expectThrows([&] { runOfold({"--max-msa=   "}); }, "max-msa", "ofold --max-msa=ws");
  expectThrows([&] { runOfold({"--max-msa"}); }, "max-msa", "ofold bare --max-msa");
  // Valid --max-msa succeeds.
  {
    auto ok = runOfold({"--max-msa=16"});
    require(!ok.entries.list.empty(), "valid ofold --max-msa=16 should succeed");
  }

  // 3. residueNumbers must compare against cleanSequence(sequence->s).size().
  {
    const lf::Json wrappedOk = lf::parseJson(R"({
      "sequences": [
        {"protein": {"id": "A", "sequence": "AC\n DE\tF "}},
        {"rna": {"id": "B", "sequence": "A C\nG U"}}
      ],
      "modelResidueNumbering": {"A": [1, 2, 10, 11, 12], "B": [1, 2, 3, 4]},
      "residueNumbering": {"A": [101, 102, 103, 104, 105], "B": [-2, -1, 0, 1]}
    })");
    const auto modelNums = lf::residueNumbers(wrappedOk, "modelResidueNumbering");
    require(modelNums.at(1) == (std::vector<int>{1, 2, 10, 11, 12}), "wrapped protein modelResidueNumbering");
    require(modelNums.at(2) == (std::vector<int>{1, 2, 3, 4}), "wrapped rna modelResidueNumbering");
    const auto outNums = lf::residueNumbers(wrappedOk, "residueNumbering");
    require(outNums.at(1) == (std::vector<int>{101, 102, 103, 104, 105}), "wrapped protein residueNumbering");
    require(outNums.at(2) == (std::vector<int>{-2, -1, 0, 1}), "wrapped rna residueNumbering");

    // Raw string length (9 for "AC\n DE\tF ") must be rejected up front as oversized.
    const lf::Json oversizedModel = lf::parseJson(R"({
      "sequences": [{"protein": {"id": "A", "sequence": "AC\n DE\tF "}}],
      "modelResidueNumbering": {"A": [1, 2, 3, 4, 5, 6, 7, 8, 9]}
    })");
    expectThrows([&] { (void)lf::residueNumbers(oversizedModel, "modelResidueNumbering"); },
                 "length differs from sequence", "oversized modelResidueNumbering");

    const lf::Json oversizedOut = lf::parseJson(R"({
      "sequences": [{"protein": {"id": "A", "sequence": "AC\n DE\tF "}}],
      "residueNumbering": {"A": [1, 2, 3, 4, 5, 6, 7, 8, 9]}
    })");
    expectThrows([&] { (void)lf::residueNumbers(oversizedOut, "residueNumbering"); },
                 "length differs from sequence", "oversized residueNumbering");
  }

  std::printf("ofold_cyclic_and_numbering_test: ok\n");
  return 0;
}
