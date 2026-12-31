// Standalone regression test for rowAlignBySpecies bounds and A3m matrix validation in featurise/msa.h.
// Build and run from repository root:
//   g++ -O2 -std=c++20 -Wall -Wextra -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/msa_rowalign_a3m_bounds_test.cpp -o /tmp/msa_rowalign_a3m_bounds_test && /tmp/msa_rowalign_a3m_bounds_test
#include <msa.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void expectRuntimeErrorMsg(const std::function<void()>& fn, const std::string& expectedSubstr, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    if (msg.find(expectedSubstr) == std::string::npos) {
      std::fprintf(stderr, "FAIL (%s): unexpected error message: '%s' (expected substring '%s')\n",
                   label, msg.c_str(), expectedSubstr.c_str());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected std::runtime_error containing '%s'\n", label, expectedSubstr.c_str());
  std::exit(1);
}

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

}  // namespace

int main() {
  // 1. rowAlignBySpecies bounds: unpaired size mismatch, short picked rows, out-of-range picked indices.
  {
    const std::string p0 = ">q0\nACDE\n>UniRef100_A0A001_SPECA\nACDF\n";
    const std::string p1 = ">q1\nFGHI\n>UniRef100_B0B002_SPECB\nFGHK\n>UniRef100_B0B003_SPECA\nFGHL\n";

    // 1a. unpaired.size() != paired.size() (shorter and longer)
    {
      std::vector<std::string> paired = {p0, p1};
      std::vector<std::string> unpairedShort = {""};
      std::vector<std::vector<int>> picked = {{0, 0}, {1, 2}};
      expectRuntimeErrorMsg(
          [&] { (void)lf::rowAlignBySpecies(picked, false, true, paired, unpairedShort); },
          "rowAlignBySpecies: unpaired chain count (1) does not match paired chain count (2)",
          "rowAlignBySpecies short unpaired");

      std::vector<std::string> unpairedLong = {"", "", ""};
      expectRuntimeErrorMsg(
          [&] { (void)lf::rowAlignBySpecies(picked, false, true, paired, unpairedLong); },
          "rowAlignBySpecies: unpaired chain count (3) does not match paired chain count (2)",
          "rowAlignBySpecies long unpaired");
    }

    // 1b. picked row shorter than nChains
    {
      std::vector<std::string> paired = {p0, p1};
      std::vector<std::string> unpaired = {"", ""};
      std::vector<std::vector<int>> shortPicked = {{0, 0}, {1}};
      expectRuntimeErrorMsg(
          [&] { (void)lf::rowAlignBySpecies(shortPicked, false, true, paired, unpaired); },
          "rowAlignBySpecies: picked row 1 has 1 entries, expected at least 2",
          "rowAlignBySpecies short picked row");
    }

    // 1c. picked index >= depth (previously called descOf/rawOf before checking idx < d)
    {
      std::vector<std::string> paired = {p0, p1};
      std::vector<std::string> unpaired = {"", ""};
      const std::vector<std::string> origPaired = paired;
      const std::vector<std::string> origUnpaired = unpaired;
      std::vector<std::string> bakP, bakU;
      std::vector<std::vector<int>> oobPicked = {{0, 0}, {2, 1}};
      expectRuntimeErrorMsg(
          [&] { (void)lf::rowAlignBySpecies(oobPicked, false, true, paired, unpaired, &bakP, &bakU); },
          "rowAlignBySpecies: picked row 1 chain 0 index 2 out of range for depth 2",
          "rowAlignBySpecies oob picked index");
      require(paired == origPaired && unpaired == origUnpaired,
              "rowAlignBySpecies must not mutate paired/unpaired on OOB picked index");
      require(bakP.empty() && bakU.empty(),
              "rowAlignBySpecies must not mutate backups on OOB picked index");
    }

    // 1d. Positive control: valid picked including -1 gap and an empty (d < 2) third chain
    {
      std::vector<std::string> paired = {p0, p1, ""};
      std::vector<std::string> unpaired = {"", "", ""};
      const std::vector<std::string> origPaired = paired;
      const std::vector<std::string> origUnpaired = unpaired;
      std::vector<std::string> bakP, bakU;
      std::vector<std::vector<int>> picked = {{0, 0, 0}, {1, 2, -1}, {-1, 1, -1}};
      const bool changed = lf::rowAlignBySpecies(picked, false, true, paired, unpaired, &bakP, &bakU);
      require(changed, "rowAlignBySpecies positive control should return true");
      require(bakP == origPaired && bakU == origUnpaired, "backups preserve original alignments");
      require(paired[0].find(">-\n----\n") != std::string::npos, "gap row written for -1");
      require(paired[2].empty(), "empty chain remains untouched");
    }
  }

  // 2. capMainMsa A3m matrix bounds
  {
    const std::vector<int> chain4 = {0, 0, 1, 1};
    {
      lf::A3m bad = makeA3m({"ACDE", "ACDF"});
      bad.length = -1;
      expectRuntimeErrorMsg([&] { (void)lf::capMainMsa(bad, 2, &chain4); },
                            "capMainMsa: alignment length -1 is negative", "capMainMsa neg length");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "ACDF"});
      bad.depth = -1;
      expectRuntimeErrorMsg([&] { (void)lf::capMainMsa(bad, 2, &chain4); },
                            "capMainMsa: alignment depth -1 is negative", "capMainMsa neg depth");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "ACDF"});
      bad.sequences.pop_back();
      expectRuntimeErrorMsg([&] { (void)lf::capMainMsa(bad, 2, &chain4); },
                            "capMainMsa: sequences has 1 rows, expected at least 2", "capMainMsa short sequences");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "ACDF"});
      bad.deletions.pop_back();
      expectRuntimeErrorMsg([&] { (void)lf::capMainMsa(bad, 2, &chain4); },
                            "capMainMsa: deletions has 1 rows, expected at least 2", "capMainMsa short deletions");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "ACDF"});
      bad.sequences[1] = "AC";
      expectRuntimeErrorMsg([&] { (void)lf::capMainMsa(bad, 2, &chain4); },
                            "capMainMsa: sequences[1] has length 2, expected at least 4", "capMainMsa short seq row");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "ACDF"});
      bad.deletions[1].resize(2);
      expectRuntimeErrorMsg([&] { (void)lf::capMainMsa(bad, 2, &chain4); },
                            "capMainMsa: deletions[1] has length 2, expected at least 4", "capMainMsa short del row");
    }
    {
      lf::A3m ok = makeA3m({"ACDE", "ACDF", "ACDG"});
      lf::A3m res = lf::capMainMsa(ok, 2, &chain4);
      require(res.depth == 2 && res.length == 4, "capMainMsa positive control");
    }
  }

  // 3. pairedIntoUnpaired A3m matrix bounds (both unpaired and paired arguments)
  {
    const std::vector<int> chain4 = {0, 0, 1, 1};
    const lf::A3m good = makeA3m({"ACDE", "ACDF"});
    {
      lf::A3m bad = good;
      bad.length = -2;
      expectRuntimeErrorMsg([&] { (void)lf::pairedIntoUnpaired(&bad, &good, &chain4, nullptr); },
                            "pairedIntoUnpaired: alignment length -2 is negative", "pairedIntoUnpaired neg length");
    }
    {
      lf::A3m bad = good;
      bad.depth = -1;
      expectRuntimeErrorMsg([&] { (void)lf::pairedIntoUnpaired(&bad, &good, &chain4, nullptr); },
                            "pairedIntoUnpaired: alignment depth -1 is negative", "pairedIntoUnpaired neg depth");
    }
    {
      lf::A3m bad = good;
      bad.sequences.pop_back();
      expectRuntimeErrorMsg([&] { (void)lf::pairedIntoUnpaired(&bad, &good, &chain4, nullptr); },
                            "pairedIntoUnpaired: sequences has 1 rows, expected at least 2",
                            "pairedIntoUnpaired short unpaired sequences");
    }
    {
      lf::A3m bad = good;
      bad.deletions.pop_back();
      expectRuntimeErrorMsg([&] { (void)lf::pairedIntoUnpaired(&bad, &good, &chain4, nullptr); },
                            "pairedIntoUnpaired: deletions has 1 rows, expected at least 2",
                            "pairedIntoUnpaired short unpaired deletions");
    }
    {
      lf::A3m bad = good;
      bad.sequences[1] = "A";
      expectRuntimeErrorMsg([&] { (void)lf::pairedIntoUnpaired(&good, &bad, &chain4, nullptr); },
                            "pairedIntoUnpaired: sequences[1] has length 1, expected at least 4",
                            "pairedIntoUnpaired short paired seq row");
    }
    {
      lf::A3m bad = good;
      bad.deletions[1].resize(1);
      expectRuntimeErrorMsg([&] { (void)lf::pairedIntoUnpaired(&good, &bad, &chain4, nullptr); },
                            "pairedIntoUnpaired: deletions[1] has length 1, expected at least 4",
                            "pairedIntoUnpaired short paired del row");
    }
    {
      lf::A3m res = lf::pairedIntoUnpaired(&good, &good, &chain4, nullptr);
      require(res.length == 4 && res.depth == 2, "pairedIntoUnpaired positive control");
    }
  }

  // 4. pairedByHits A3m matrix + descriptions/raw bounds
  {
    const std::vector<int> chain4 = {0, 0, 1, 1};
    {
      lf::A3m bad = makeA3m({"ACDE", "A-DF", "--DG"});
      bad.length = -1;
      expectRuntimeErrorMsg([&] { (void)lf::pairedByHits(bad, &chain4); },
                            "pairedByHits: alignment length -1 is negative", "pairedByHits neg length");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "A-DF", "--DG"});
      bad.depth = -1;
      expectRuntimeErrorMsg([&] { (void)lf::pairedByHits(bad, &chain4); },
                            "pairedByHits: alignment depth -1 is negative", "pairedByHits neg depth");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "A-DF", "--DG"});
      bad.sequences.pop_back();
      expectRuntimeErrorMsg([&] { (void)lf::pairedByHits(bad, &chain4); },
                            "pairedByHits: sequences has 2 rows, expected at least 3", "pairedByHits short sequences");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "A-DF", "--DG"});
      bad.deletions.pop_back();
      expectRuntimeErrorMsg([&] { (void)lf::pairedByHits(bad, &chain4); },
                            "pairedByHits: deletions has 2 rows, expected at least 3", "pairedByHits short deletions");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "A-DF", "--DG"});
      bad.descriptions.resize(1);
      expectRuntimeErrorMsg([&] { (void)lf::pairedByHits(bad, &chain4); },
                            "pairedByHits: descriptions has 1 rows, expected at least 3",
                            "pairedByHits short descriptions");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "A-DF", "--DG"});
      bad.raw.resize(1);
      expectRuntimeErrorMsg([&] { (void)lf::pairedByHits(bad, &chain4); },
                            "pairedByHits: raw has 1 rows, expected at least 3", "pairedByHits short raw");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "A-DF", "--DG"});
      bad.sequences[1] = "AC";
      expectRuntimeErrorMsg([&] { (void)lf::pairedByHits(bad, &chain4); },
                            "pairedByHits: sequences[1] has length 2, expected at least 4",
                            "pairedByHits short seq row");
    }
    {
      lf::A3m bad = makeA3m({"ACDE", "A-DF", "--DG"});
      bad.deletions[1].resize(2);
      expectRuntimeErrorMsg([&] { (void)lf::pairedByHits(bad, &chain4); },
                            "pairedByHits: deletions[1] has length 2, expected at least 4",
                            "pairedByHits short del row");
    }
    {
      lf::A3m ok = makeA3m({"ACDE", "A-DF", "--DG"});
      lf::A3m res = lf::pairedByHits(ok, &chain4);
      require(res.depth == 2 && res.sequences[1] == "A-DF" && res.descriptions[1] == "r1" && res.raw[1] == "A-DF",
              "pairedByHits positive control");
    }
  }

  // 5. dedupeUnpairedAgainstPaired A3m matrix bounds (both unpaired and paired)
  {
    const std::vector<int> chain4 = {0, 0, 1, 1};
    const auto keyOf = [](const std::string& s, int from, int to) {
      return s.substr((size_t)from, (size_t)(to - from));
    };
    const lf::A3m goodU = makeA3m({"ACDE", "ACDH"});
    const lf::A3m goodP = makeA3m({"ACDE", "A-DF"});
    {
      lf::A3m bad = goodU;
      bad.length = -1;
      expectRuntimeErrorMsg([&] { (void)lf::dedupeUnpairedAgainstPaired(bad, &goodP, &chain4, keyOf); },
                            "dedupeUnpairedAgainstPaired: alignment length -1 is negative", "dedupe neg length");
    }
    {
      lf::A3m bad = goodU;
      bad.depth = -1;
      expectRuntimeErrorMsg([&] { (void)lf::dedupeUnpairedAgainstPaired(bad, &goodP, &chain4, keyOf); },
                            "dedupeUnpairedAgainstPaired: alignment depth -1 is negative", "dedupe neg depth");
    }
    {
      lf::A3m bad = goodU;
      bad.sequences.pop_back();
      expectRuntimeErrorMsg([&] { (void)lf::dedupeUnpairedAgainstPaired(bad, &goodP, &chain4, keyOf); },
                            "dedupeUnpairedAgainstPaired: sequences has 1 rows, expected at least 2",
                            "dedupe short unpaired sequences");
    }
    {
      lf::A3m bad = goodU;
      bad.deletions.pop_back();
      expectRuntimeErrorMsg([&] { (void)lf::dedupeUnpairedAgainstPaired(bad, &goodP, &chain4, keyOf); },
                            "dedupeUnpairedAgainstPaired: deletions has 1 rows, expected at least 2",
                            "dedupe short unpaired deletions");
    }
    {
      lf::A3m bad = goodU;
      bad.sequences[1] = "AC";
      expectRuntimeErrorMsg([&] { (void)lf::dedupeUnpairedAgainstPaired(bad, &goodP, &chain4, keyOf); },
                            "dedupeUnpairedAgainstPaired: sequences[1] has length 2, expected at least 4",
                            "dedupe short unpaired seq row");
    }
    {
      lf::A3m bad = goodU;
      bad.deletions[1].resize(2);
      expectRuntimeErrorMsg([&] { (void)lf::dedupeUnpairedAgainstPaired(bad, &goodP, &chain4, keyOf); },
                            "dedupeUnpairedAgainstPaired: deletions[1] has length 2, expected at least 4",
                            "dedupe short unpaired del row");
    }
    {
      lf::A3m bad = goodP;
      bad.sequences[1] = "A";
      expectRuntimeErrorMsg([&] { (void)lf::dedupeUnpairedAgainstPaired(goodU, &bad, &chain4, keyOf); },
                            "dedupeUnpairedAgainstPaired: sequences[1] has length 1, expected at least 4",
                            "dedupe short paired seq row");
    }
    {
      lf::A3m bad = goodP;
      bad.deletions[1].resize(1);
      expectRuntimeErrorMsg([&] { (void)lf::dedupeUnpairedAgainstPaired(goodU, &bad, &chain4, keyOf); },
                            "dedupeUnpairedAgainstPaired: deletions[1] has length 1, expected at least 4",
                            "dedupe short paired del row");
    }
    {
      lf::A3m res = lf::dedupeUnpairedAgainstPaired(goodU, &goodP, &chain4, keyOf);
      require(res.depth == 1 && res.sequences[0] == "--DH", "dedupeUnpairedAgainstPaired positive control");
    }
  }

  std::printf("msa_rowalign_a3m_bounds_test: ok\n");
  return 0;
}
