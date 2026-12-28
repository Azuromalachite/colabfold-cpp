// clang++ -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined featurise/af2_paired_copy_test.cpp -o /tmp/af2_paired_copy_test
#include "af2_export.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

int main() try {
  char dir[] = "/tmp/af2-paired-copy-XXXXXX";
  if (!mkdtemp(dir)) throw std::runtime_error("cannot make a temporary directory");
  struct Cleanup { std::filesystem::path path; ~Cleanup() { std::filesystem::remove_all(path); } } cleanup{dir};
  auto write = [&](const std::string& name, const std::string& text) {
    const std::string path = std::string(dir) + "/" + name;
    if (!(std::ofstream(path) << text)) throw std::runtime_error("cannot write " + path);
    return path;
  };
  write("model.idx", "m meta/multimer 1\n");
  const auto a = write("a.a3m", ">q\nAG\n"), b = write("b.a3m", ">q\nCD\n");
  const auto sg = write("sg.a3m", ">q\nAG\n>hit\nSG\n");
  const auto tg = write("tg.a3m", ">q\nAG\n>hit\nTG\n");
  const auto ed = write("ed.a3m", ">q\nCD\n>hit\nED\n");
  const std::string query = "AGAGCD";

  // Keep only the query as a centre so every hit is exported as unmasked integer codes.
  auto hits = [&](const std::string& a3m, const std::string& paired = "") {
    std::vector<std::string> flags = {"--weights=" + std::string(dir), "--sequence=AG:AG:CD",
                                      "--max-msa=1", "--recycles=0", "--msa-mask=0", "--a3m=" + a3m};
    if (!paired.empty()) flags.push_back("--paired-a3m=" + paired);
    const auto out = lf::exportAf2(lf::Args(flags));
    for (const auto& entry : out.entries.list) if (entry.name == "f0/extra_msa") {
      const std::string alphabet = "ARNDCQEGHILKMFPSTWYVX-";
      const int* codes = static_cast<const int*>(entry.data());   // (whichever storage the exporter handed over)
      std::vector<std::string> result(entry.size() / query.size());
      for (size_t i = 0; i < entry.size(); ++i) result.at(i / query.size()) += alphabet.at(codes[i]);
      return result;
    }
    throw std::runtime_error("missing f0/extra_msa");
  };
  int failures = 0;
  auto check = [&](const std::string& unpaired, const std::string& paired, const std::vector<std::string>& rows) {
    std::string merged = ">q\n" + query + "\n";
    for (const auto& row : rows) merged += ">hit\n" + row + "\n";
    const auto reference = hits(write("merged.a3m", merged)), actual = hits(unpaired, paired);
    // Both exports shuffle hits identically. Also verify the literal hits independently of the shuffle.
    if (actual != reference || !std::is_permutation(actual.begin(), actual.end(), rows.begin(), rows.end())) {
      std::cerr << "expected";
      for (const auto& row : rows) std::cerr << " " << row;
      std::cerr << ", got";
      for (const auto& row : actual) std::cerr << " " << row;
      std::cerr << '\n';
      ++failures;
    }
  };
  const auto queries = a + "," + a + "," + b;
  const auto paired = sg + "," + tg + "," + ed;
  check(queries, paired, {"SGTGED"});
  check(queries, tg + "," + sg + "," + ed, {"TGSGED"});
  check(sg + "," + tg + "," + b, "", {"SGTG--"});
  // SG duplicates the first copy's paired hit only. Keep the second copy's unpaired SG.
  check(sg + "," + sg + "," + b, paired, {"SGTGED", "--SG--"});
  // Only the second copy has room for the last unpaired hit. Repeats collapse after cropping.
  std::string deep = ">q\nAG\n";
  for (int i = 0; i < lf::search::MULTIMER_MSA_CROP - 2; ++i) deep += ">repeat\nVG\n";
  const auto many = write("many.a3m", deep + ">last\nKG\n");
  check(many + "," + many + "," + b, sg + "," + a + "," + ed, {"SG--ED", "VGVG--", "--KG--"});
  if (failures) return 1;
  std::cout << "AF2 per-copy pairing, swap, unpaired hits, deduplication and cropping passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
