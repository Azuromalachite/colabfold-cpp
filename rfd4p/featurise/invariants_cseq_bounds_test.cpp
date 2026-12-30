// Regression test for condition_sequence_1_residue length bounds in sequenceProbabilities.
// Compile & run:
//   c++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -I. -Irfd4p/featurise rfd4p/featurise/invariants_cseq_bounds_test.cpp -o /tmp/inv_cseq_test && /tmp/inv_cseq_test
#include "invariants.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using rfd4p::invariants::Context;
using rfd4p::invariants::SEQ_PROB_TOKENS;
using rfd4p::invariants::Violation;

struct DummyBatch {};

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

rfd4p::atoms::AtomArray makeTwoResidueArray() {
  rfd4p::atoms::AtomArray a;
  constexpr int kAtomsPerRes = 4;
  constexpr int kNumRes = 2;
  const int n = kAtomsPerRes * kNumRes;
  a.site.n = (size_t)n;
  a.site.chainId.assign(n, "A");
  a.site.resName.assign(n, "ALA");
  a.site.insCode.assign(n, "");
  a.site.atomName.resize(n);
  a.site.resId.resize(n);
  for (int r = 0; r < kNumRes; ++r) {
    for (int k = 0; k < kAtomsPerRes; ++k) {
      const int idx = r * kAtomsPerRes + k;
      a.site.resId[idx] = r + 1;
      a.site.atomName[idx] = "C" + std::to_string(k);
    }
  }
  return a;
}

bool hasCheck(const std::vector<Violation>& vs, const char* name) {
  for (const auto& v : vs) {
    if (v.check == name) return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "all";
  DummyBatch batch;

  auto runShort = [&] {
    // Short non-empty condition_sequence_1_residue (1 element for 8 atoms / 2 residues).
    auto a = makeTwoResidueArray();
    a.ann.strings["condition_sequence_1_residue"] = {"ALA"};
    Context<DummyBatch> ctx{a, batch, 2};
    std::vector<Violation> out;
    rfd4p::invariants::sequenceProbabilities(ctx, out);
    require(out.empty(), "short condition_sequence_1_residue should be ignored");
  };

  auto runEmpty = [&] {
    // Empty condition_sequence_1_residue on non-empty AtomArray must be ignored, not read OOB.
    auto a = makeTwoResidueArray();
    a.ann.strings["condition_sequence_1_residue"] = {};
    Context<DummyBatch> ctx{a, batch, 2};
    std::vector<Violation> out;
    rfd4p::invariants::sequenceProbabilities(ctx, out);
    require(out.empty(), "empty condition_sequence_1_residue should yield no violations");
  };

  auto runRest = [&] {
    // Short condition_sequence_1_residue alongside valid probability columns:
    // probability violations are still reported while mismatched cSeq is ignored.
    {
      auto a = makeTwoResidueArray();
      a.ann.strings["condition_sequence_1_residue"] = {"ALA"};
      a.ann.floats["condition_sequence-probability-ALA_1_residue"].assign(a.n(), 1.5);
      Context<DummyBatch> ctx{a, batch, 2};
      std::vector<Violation> out;
      rfd4p::invariants::sequenceProbabilities(ctx, out);
      require(hasCheck(out, "sequence_probability_out_of_range"),
              "valid probability column violations must still be checked");
      require(!hasCheck(out, "sequence_probability_incomplete_for_c_seq"),
              "short condition_sequence_1_residue must not trigger c_seq checks");
      require(!hasCheck(out, "sequence_probability_conflicts_with_c_seq"),
              "short condition_sequence_1_residue must not trigger c_seq conflict checks");
    }

    // Overlong condition_sequence_1_residue must also be ignored (matching ints/floats1/standardAnnotationLevels).
    {
      auto a = makeTwoResidueArray();
      a.ann.strings["condition_sequence_1_residue"].assign(a.n() + 3, "ALA");
      Context<DummyBatch> ctx{a, batch, 2};
      std::vector<Violation> out;
      rfd4p::invariants::sequenceProbabilities(ctx, out);
      require(out.empty(), "overlong condition_sequence_1_residue should be ignored");
    }

    // Exact-length condition_sequence_1_residue still enforces c_seq invariants.
    {
      auto a = makeTwoResidueArray();
      a.ann.strings["condition_sequence_1_residue"].assign(a.n(), "ALA");
      Context<DummyBatch> ctx{a, batch, 2};
      std::vector<Violation> out;
      rfd4p::invariants::sequenceProbabilities(ctx, out);
      require(hasCheck(out, "sequence_probability_incomplete_for_c_seq"),
              "exact-length cSeq without probability columns must report incomplete");
    }
    {
      auto a = makeTwoResidueArray();
      a.ann.strings["condition_sequence_1_residue"].assign(a.n(), "ALA");
      for (int ch = 0; ch < 28; ++ch) {
        const std::string col = std::string("condition_sequence-probability-") + SEQ_PROB_TOKENS[ch] + "_1_residue";
        a.ann.floats[col].assign(a.n(), ch == 0 ? 1.0 : 0.0);
      }
      Context<DummyBatch> ctx{a, batch, 2};
      std::vector<Violation> out;
      rfd4p::invariants::sequenceProbabilities(ctx, out);
      require(out.empty(), "exact-length consistent cSeq and probability columns must pass cleanly");
    }
  };

  if (mode == "short") runShort();
  else if (mode == "empty") runEmpty();
  else {
    runShort();
    runEmpty();
    runRest();
  }

  std::puts("invariants_cseq_bounds_test: PASS");
  return 0;
}
