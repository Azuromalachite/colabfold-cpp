// Standalone regression test for columnKinds bounds and negative cap guards in capMainMsa / capMainMsaFlat.
// Build and run from repository root:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/msa_cap_bounds_test.cpp -o /tmp/msa_cap_bounds_test && /tmp/msa_cap_bounds_test
#include <msa.h>

#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

lf::A3m makeA3m(const std::vector<std::string>& seqs) {
  lf::A3m a;
  a.depth = (int)seqs.size();
  a.length = seqs.empty() ? 0 : (int)seqs[0].size();
  for (size_t i = 0; i < seqs.size(); ++i) {
    a.descriptions.push_back("r" + std::to_string(i));
    a.raw.push_back(seqs[i]);
    a.sequences.push_back(seqs[i]);
    a.deletions.emplace_back((size_t)a.length, 0);
  }
  return a;
}

bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "all";
  int failed = 0;
  auto check = [&](bool ok, const char* msg) {
    if (!ok) {
      std::cerr << "FAIL: " << msg << "\n";
      ++failed;
    }
  };

  const std::vector<int> chain4 = {0, 0, 1, 1};
  const lf::A3m a3m = makeA3m({"ACDE", "ACDF", "ACDG"});
  lf::detail::FlatA3m flat;
  check(lf::detail::tryParseA3mFlat(">q\nACDE\n>r1\nACDF\n>r2\nACDG\n", false, flat), "parse test FlatA3m");

  auto runShortColumnKinds = [&] {
    // columnKinds shorter than parsed.length (size 2 vs 4 columns, second chain starts at r.from = 2).
    const std::vector<std::string> shortKinds = {"protein", "protein"};
    check(throwsRuntime([&] { (void)lf::capMainMsa(a3m, 2, &chain4, &shortKinds); }),
          "capMainMsa rejects short columnKinds");
    check(throwsRuntime([&] { (void)lf::detail::capMainMsaFlat(flat, 2, &chain4, &shortKinds); }),
          "capMainMsaFlat rejects short columnKinds");
    const std::vector<std::string> emptyKinds;
    check(throwsRuntime([&] { (void)lf::capMainMsa(a3m, 2, &chain4, &emptyKinds); }),
          "capMainMsa rejects empty columnKinds for non-empty alignment");
    check(throwsRuntime([&] { (void)lf::detail::capMainMsaFlat(flat, 2, &chain4, &emptyKinds); }),
          "capMainMsaFlat rejects empty columnKinds for non-empty alignment");
  };

  auto runNegativeCap = [&] {
    // Negative cap previously wrapped (size_t)-1 in reserve() -> std::length_error.
    const std::vector<std::string> kinds4 = {"protein", "protein", "protein", "protein"};
    lf::A3m rNeg = lf::capMainMsa(a3m, -1, &chain4, &kinds4);
    lf::A3m rZero = lf::capMainMsa(a3m, 0, &chain4, &kinds4);
    check(rNeg.depth == 0 && rNeg.length == 4, "capMainMsa(cap=-1) clamps cleanly to depth 0");
    check(rZero.depth == 0 && rZero.length == 4, "capMainMsa(cap=0) returns depth 0");

    lf::detail::FlatA3m fNeg = lf::detail::capMainMsaFlat(flat, -1, &chain4, &kinds4);
    lf::detail::FlatA3m fZero = lf::detail::capMainMsaFlat(flat, 0, &chain4, &kinds4);
    check(fNeg.depth == 0 && fNeg.length == 4, "capMainMsaFlat(cap=-1) clamps cleanly to depth 0");
    check(fZero.depth == 0 && fZero.length == 4, "capMainMsaFlat(cap=0) returns depth 0");
  };

  auto runValidSmoke = [&] {
    // Positive control: chain 0 protein capped at 2, chain 1 dna uncapped (3 rows).
    const std::vector<std::string> mixedKinds = {"protein", "protein", "dna", "dna"};
    lf::A3m r = lf::capMainMsa(a3m, 2, &chain4, &mixedKinds);
    lf::detail::FlatA3m f = lf::detail::capMainMsaFlat(flat, 2, &chain4, &mixedKinds);
    check(r.depth == 3 && r.length == 4, "mixed protein/dna capMainMsa keeps 3 rows");
    check(f.depth == 3 && f.length == 4, "mixed protein/dna capMainMsaFlat keeps 3 rows");
    check(r.sequences[2] == "--DG", "protein chain capped to 2 rows while DNA chain keeps row 3");
    check(std::string(f.rowSeq(2), (size_t)f.length) == "--DG", "flat matches A3m on mixed protein/dna cap");
  };

  if (mode == "short_kinds") runShortColumnKinds();
  else if (mode == "neg_cap") runNegativeCap();
  else if (mode == "valid_smoke") runValidSmoke();
  else {
    runShortColumnKinds();
    runNegativeCap();
    runValidSmoke();
  }

  if (failed) return 1;
  std::cout << "msa_cap_bounds_test: PASS (" << mode << ")\n";
  return 0;
}
