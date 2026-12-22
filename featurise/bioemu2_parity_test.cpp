// Offline BioEmu2 parity regression tests (Bugs #1, #3a): no CCD files, weights, or GPU required.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/bioemu2_parity_test.cpp -ldl -o /tmp/bioemu2_parity_test && /tmp/bioemu2_parity_test
#include "bioemu2_export.h"
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <cstdio>
#include <fstream>
#include <iostream>

using namespace lf;

static void writeText(const std::string& path, const std::string& content) {
  std::ofstream out(path);
  out << content;
}

static int runHeteromerMsaTest() {
  // Bug #1: Heteromer with empty pairedMsa must retain unpaired rows up to MAX_SEQS
  // with GAP (-1) padding on shorter chains, matching stock bioemu2 get_msa().
  const std::string text = R"({
    "name": "heteromer_unpaired",
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": "A", "sequence": "ACDEF",
                   "unpairedMsa": ">q\nACDEF\n>h1\nACDEG\n>h2\nACDEH\n>h3\nACDEI\n>h4\nACDEK\n",
                   "pairedMsa": "", "templates": []}},
      {"protein": {"id": "B", "sequence": "GHP",
                   "unpairedMsa": "",
                   "pairedMsa": "", "templates": []}}
    ]
  })";
  bioemu2::Job job = bioemu2::jobFromAf3Json(parseJson(text));
  bioemu2::CcdReader noCcd = [](const std::string& code) -> std::string {
    throw std::runtime_error("unexpected CCD lookup: " + code);
  };
  bioemu2::Features F = bioemu2::featurise(job, noCcd, "structure", nullptr, {});
  if (F.msaRows != 5) {
    std::cerr << "FAIL Bug #1: expected msaRows=5, got " << F.msaRows << "\n";
    return 1;
  }
  const auto& msaPaired = F.ints.at("msa_paired");
  const auto& msa = F.ints.at("msa");
  const int T = F.tokens;
  assert(T == 8);
  for (int t = 0; t < T; ++t) {
    if (msaPaired[t] != 1) {
      std::cerr << "FAIL Bug #1: expected msa_paired[0," << t << "]=1\n";
      return 1;
    }
  }
  for (int s = 1; s < 5; ++s) {
    for (int t = 0; t < T; ++t) {
      if (msaPaired[(size_t)s * T + t] != 0) {
        std::cerr << "FAIL Bug #1: expected msa_paired[" << s << "," << t << "]=0\n";
        return 1;
      }
      bool isGap = (msa[(size_t)s * T + t] == bioemu2::GAP);
      if (t >= 5 && !isGap) {
        std::cerr << "FAIL Bug #1: expected GAP on chain B row " << s << " tok " << t << "\n";
        return 1;
      }
      if (t < 5 && isGap) {
        std::cerr << "FAIL Bug #1: unexpected GAP on chain A row " << s << " tok " << t << "\n";
        return 1;
      }
    }
  }
  return 0;
}

static int runModelOriginTest() {
  // Bug #3a: modelResidueNumbering with non-1 origin [5, 6, 14] must preserve chain origin 0
  // (residue_index = [0, 1, 9]), not shift by +4 to [4, 5, 13].
  // a fresh private directory for the job and the export (the test may run anywhere, several at once)
  std::string pattern = (std::filesystem::temp_directory_path() / "bioemu2_parity_XXXXXX").string();
  if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot make a temporary directory");
  const std::filesystem::path dir = pattern;
  const std::string jobPath = (dir / "job.json").string();
  const std::string text = R"({
    "name": "gapped_origin",
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": "A", "sequence": "GGG", "unpairedMsa": ">q\nGGG\n", "pairedMsa": "", "templates": []}}
    ],
    "modelResidueNumbering": {"A": [5, 6, 14]},
    "residueNumbering": {"A": [105, 106, 114]}
  })";
  writeText(jobPath, text);
  Args args({(dir / "out").string(), "--job=" + jobPath, "--bioemu2"});
  Bioemu2Export exp = exportBioemu2(args);
  std::filesystem::remove_all(dir);

  // Extract residue_index from exported entries
  std::vector<int> resIdx;
  for (const auto& item : exp.entries.list) {
    if (item.name == "residue_index") {
      resIdx.resize(item.size());
      std::memcpy(resIdx.data(), item.data(), item.size() * sizeof(int32_t));
    }
  }
  const std::vector<int> want = {0, 1, 9};
  if (resIdx != want) {
    std::cerr << "FAIL Bug #3a: expected residue_index=[0,1,9], got [";
    for (size_t i = 0; i < resIdx.size(); ++i) std::cerr << (i ? "," : "") << resIdx[i];
    std::cerr << "]\n";
    return 1;
  }
  return 0;
}

int main() {
  int failures = 0;
  failures += runHeteromerMsaTest();
  failures += runModelOriginTest();
  if (failures) {
    std::cerr << failures << " BioEmu2 parity test(s) failed\n";
    return 1;
  }
  std::cout << "BioEmu2 parity tests (Bugs #1, #3a) passed\n";
  return 0;
}
