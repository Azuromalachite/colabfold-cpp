// Standalone regression test for chainOfColumn bounds, paired/unpaired width guards,
// and depth-0 empty-alignment guards in featurise/msa.h.
// Build and run from repository root:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/msa_chainofcolumn_bounds_test.cpp -o /tmp/msa_chainofcolumn_bounds_test && /tmp/msa_chainofcolumn_bounds_test
#include <msa.h>
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <class F>
void expectRuntimeError(F&& fn, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL: expected std::runtime_error for %s\n", label);
  assert(false);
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
  const std::vector<int> narrowChain = {0, 0};  // width 2, narrower than 4-column alignments

  // 1. Narrow chainOfColumn on af3MsaFromA3mFlat (and af3MsaFromA3m) must throw instead of OOB read.
  {
    lf::Alignment al;
    al.present = true;
    al.blocks = true;
    al.hasPaired = true;
    al.paired = ">q\nACDE\n>p1\nACDF\n";
    al.hasUnpaired = true;
    al.unpaired = ">q\nACDE\n>u1\nACDG\n";
    expectRuntimeError([&] {
      (void)lf::af3MsaFromA3mFlat(al, nullptr, /*mainMsaCap=*/0, &narrowChain,
                                  /*protenixUnpairedMsa=*/false, /*rf3ProfileMsa=*/false,
                                  /*if2ProfileMsa=*/false, /*pairing=*/1);
    }, "af3MsaFromA3mFlat narrow chainOfColumn pairing=1");
    expectRuntimeError([&] {
      (void)lf::af3MsaFromA3mFlat(al, nullptr, /*mainMsaCap=*/0, &narrowChain,
                                  /*protenixUnpairedMsa=*/true);
    }, "af3MsaFromA3mFlat narrow chainOfColumn protenixUnpairedMsa");
    expectRuntimeError([&] {
      (void)lf::af3MsaFromA3m(al, nullptr, /*mainMsaCap=*/0, &narrowChain,
                              /*protenixUnpairedMsa=*/false, /*rf3ProfileMsa=*/false,
                              /*if2ProfileMsa=*/false, /*pairing=*/1);
    }, "af3MsaFromA3m narrow chainOfColumn pairing=1");
  }

  // 2. Narrow chainOfColumn directly on pairedIntoUnpaired, pairedIntoUnpairedFlat, pairedByHits, dedupeUnpairedAgainstPaired.
  {
    lf::A3m u = makeA3m({"ACDE", "ACDF"});
    lf::A3m p = makeA3m({"ACDE", "ACDG"});
    expectRuntimeError([&] { (void)lf::pairedIntoUnpaired(&u, &p, &narrowChain, nullptr); },
                       "pairedIntoUnpaired narrow chainOfColumn");
    expectRuntimeError([&] { (void)lf::pairedByHits(p, &narrowChain); },
                       "pairedByHits narrow chainOfColumn");
    auto keyOf = [](const std::string& s, int from, int to) { return s.substr((size_t)from, (size_t)(to - from)); };
    expectRuntimeError([&] { (void)lf::dedupeUnpairedAgainstPaired(u, &p, &narrowChain, keyOf); },
                       "dedupeUnpairedAgainstPaired narrow chainOfColumn");

    lf::detail::FlatA3m fu, fp;
    assert(lf::detail::tryParseA3mFlat(">q\nACDE\n>u1\nACDF\n", false, fu));
    assert(lf::detail::tryParseA3mFlat(">q\nACDE\n>p1\nACDG\n", false, fp));
    expectRuntimeError([&] { (void)lf::detail::pairedIntoUnpairedFlat(&fu, &fp, &narrowChain, nullptr); },
                       "pairedIntoUnpairedFlat narrow chainOfColumn");
  }

  // 3. Mismatched-width pairedIntoUnpaired and dedupeUnpairedAgainstPaired must throw instead of OOB copy/read.
  {
    lf::A3m wide = makeA3m({"ACDEFGHI", "ACDEFGHK"});
    lf::A3m narrow = makeA3m({"ACDE", "ACDF"});
    const std::vector<int> chain8 = {0, 0, 0, 0, 1, 1, 1, 1};
    expectRuntimeError([&] { (void)lf::pairedIntoUnpaired(&wide, &narrow, &chain8, nullptr); },
                       "pairedIntoUnpaired mismatched width");
    auto keyOf = [](const std::string& s, int from, int to) { return s.substr((size_t)from, (size_t)(to - from)); };
    expectRuntimeError([&] { (void)lf::dedupeUnpairedAgainstPaired(wide, &narrow, &chain8, keyOf); },
                       "dedupeUnpairedAgainstPaired mismatched width");
  }

  // 4. Depth-0 pairedByHits and dedupeUnpairedAgainstPaired must return cleanly without OOB index [0].
  {
    lf::A3m empty;
    empty.length = 4;
    empty.depth = 0;
    const std::vector<int> chain4 = {0, 0, 1, 1};
    lf::A3m rHits = lf::pairedByHits(empty, &chain4);
    assert(rHits.depth == 0 && rHits.length == 4 && rHits.sequences.empty());

    auto keyOf = [](const std::string& s, int from, int to) { return s.substr((size_t)from, (size_t)(to - from)); };
    lf::A3m rDedup = lf::dedupeUnpairedAgainstPaired(empty, nullptr, &chain4, keyOf);
    assert(rDedup.depth == 0 && rDedup.length == 4 && rDedup.sequences.empty());
  }

  // 5. Normal positive controls with matching chainOfColumn and widths.
  {
    const std::vector<int> chain4 = {0, 0, 1, 1};
    lf::Alignment al;
    al.present = true;
    al.blocks = true;
    al.hasPaired = true;
    al.paired = ">q\nACDE\n>p1\nA-DF\n>p2\n--DG\n";
    al.hasUnpaired = true;
    al.unpaired = ">q\nACDE\n>u1\nACDH\n>u2\nA-DF\n";
    auto flat = lf::af3MsaFromA3mFlat(al, nullptr, /*mainMsaCap=*/0, &chain4,
                                      /*protenixUnpairedMsa=*/false, /*rf3ProfileMsa=*/false,
                                      /*if2ProfileMsa=*/false, /*pairing=*/1);
    auto rows = lf::af3MsaFromA3m(al, nullptr, /*mainMsaCap=*/0, &chain4,
                                  /*protenixUnpairedMsa=*/false, /*rf3ProfileMsa=*/false,
                                  /*if2ProfileMsa=*/false, /*pairing=*/1);
    assert(flat.width == 4 && flat.rows == (int)rows.msa.size() && flat.rows == 2);

    lf::A3m p = makeA3m({"ACDE", "A-DF", "--DG"});
    lf::A3m filtered = lf::pairedByHits(p, &chain4);
    assert(filtered.depth == 2 && filtered.sequences[0] == "ACDE" && filtered.sequences[1] == "A-DF");

    lf::A3m u = makeA3m({"ACDE", "ACDH", "A-DF"});
    lf::A3m merged = lf::pairedIntoUnpaired(&u, &p, &chain4, nullptr);
    assert(merged.length == 4 && merged.depth >= 2 && merged.sequences[0] == "ACDE");

    auto keyOf = [](const std::string& s, int from, int to) { return s.substr((size_t)from, (size_t)(to - from)); };
    lf::A3m deduped = lf::dedupeUnpairedAgainstPaired(u, &filtered, &chain4, keyOf);
    assert(deduped.length == 4 && deduped.depth == 1 && deduped.sequences[0] == "--DH");
  }

  std::printf("msa_chainofcolumn_bounds_test: ok\n");
  return 0;
}
