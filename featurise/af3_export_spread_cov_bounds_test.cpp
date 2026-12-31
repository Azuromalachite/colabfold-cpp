#ifndef LF_PHYS_GUIDE
#define LF_PHYS_GUIDE 1
#endif
#include "af3_export.h"

#include <climits>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

// Each case names the refusal it is for: a bare throw proved nothing, because with
// the guard under test removed a negative token count still reached a later guard
// through (size_t) wraparound and threw there instead.
void expectThrow(const char* msg, const char* needle, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    const std::string message = e.what();
    if (message.find(needle) != std::string::npos) return;
    std::cerr << "FAIL (wrong refusal): " << msg << " :: expected \"" << needle
              << "\", got \"" << message << "\"\n";
    ++gFails;
    return;
  }
  std::cerr << "FAIL (expected throw): " << msg << "\n";
  ++gFails;
}

void testSpreadOverCopiesBounds() {
  const std::string a3mA = ">q\nACDE\n";
  const std::string a3mB = ">q\nKLMN\n";

  // Empty held with non-empty proteins
  {
    std::vector<std::string> a3ms = {a3mA};
    expectThrow("spreadOverCopies rejects empty held", "held chains must not be empty", [&] {
      lf::spreadOverCopies(a3ms, {}, {"ACDE"}, false);
    });
  }

  // Wrong a3ms.size() (neither 1 nor held.size())
  {
    std::vector<std::string> a3ms = {a3mA, a3mB};
    expectThrow("spreadOverCopies rejects a3ms.size() != 1 && != held.size()", "expected 1 merged A3M or one per held chain", [&] {
      lf::spreadOverCopies(a3ms, {"ACDE", "KLMN", "PQRS"}, {"ACDE", "ACDE"}, false);
    });
  }

  // Protein chain missing from held (previously indexed own[held.size()] OOB)
  {
    std::vector<std::string> a3ms = {a3mA, a3mB};
    expectThrow("spreadOverCopies rejects protein missing from held", "protein chain not found in held chains", [&] {
      lf::spreadOverCopies(a3ms, {"ACDE", "KLMN"}, {"ACDE", "ZZZZ"}, false);
    });
    check(a3ms.size() == 2, "spreadOverCopies preserves a3ms on lookup failure");
  }

  // Positive control: duplicate protein copies expand cleanly
  {
    std::vector<std::string> a3ms = {a3mA, a3mB};
    lf::spreadOverCopies(a3ms, {"ACDE", "KLMN"}, {"ACDE", "KLMN", "ACDE"}, false);
    check(a3ms.size() == 3 && a3ms[0] == a3mA && a3ms[1] == a3mB && a3ms[2] == a3mA,
          "valid spreadOverCopies expands copies cleanly");
  }
}

void testFillChaiCoverageMaskRawBounds() {
  expectThrow("fillChaiCoverageMaskRaw rejects negative tokens", "fillChaiCoverageMaskRaw: negative token count", [&] {
    (void)lf::af3_export_detail::fillChaiCoverageMaskRaw({1.0f, 1.0f}, -1);
  });
  expectThrow("fillChaiCoverageMaskRaw rejects coverage shorter than tokens", "fillChaiCoverageMaskRaw: coverage shorter than tokens", [&] {
    (void)lf::af3_export_detail::fillChaiCoverageMaskRaw({1.0f}, 3);
  });

  // Positive controls: tokens == 0 and valid tokens
  {
    const lf::RawWords empty = lf::af3_export_detail::fillChaiCoverageMaskRaw({}, 0);
    check(empty.size() == 0, "fillChaiCoverageMaskRaw handles tokens==0 cleanly");

    const lf::RawWords mask = lf::af3_export_detail::fillChaiCoverageMaskRaw({1.0f, 0.5f}, 2);
    check(mask.size() == 4 && mask.asFloat()[0] == 1.0f && mask.asFloat()[1] == 0.5f &&
              mask.asFloat()[2] == 0.5f && mask.asFloat()[3] == 0.25f,
          "fillChaiCoverageMaskRaw computes outer product cleanly");
  }
}

void testNumberedResiduesBounds() {
  const lf::ResidueNumbers byAsym = {{1, {10, 20}}};

  // Negative batch.tokens
  {
    lf::Batch b;
    b.tokens = -1;
    b.asymId = {1};
    b.residueIndex = {1};
    expectThrow("numberedResidues rejects negative tokens", "numberedResidues: negative token count", [&] {
      (void)lf::numberedResidues(b, byAsym);
    });
  }
  // Short asymId
  {
    lf::Batch b;
    b.tokens = 2;
    b.asymId = {1};
    b.residueIndex = {1, 2};
    expectThrow("numberedResidues rejects short asymId", "numberedResidues: batch token count exceeds asymId or residueIndex", [&] {
      (void)lf::numberedResidues(b, byAsym);
    });
  }
  // Short residueIndex
  {
    lf::Batch b;
    b.tokens = 2;
    b.asymId = {1, 1};
    b.residueIndex = {1};
    expectThrow("numberedResidues rejects short residueIndex", "numberedResidues: batch token count exceeds asymId or residueIndex", [&] {
      (void)lf::numberedResidues(b, byAsym);
    });
  }
  // residueIndex[t] < 1 (including INT_MIN to test signed underflow guard)
  {
    lf::Batch b;
    b.tokens = 2;
    b.asymId = {1, 1};
    b.residueIndex = {0, 1};
    expectThrow("numberedResidues rejects residueIndex < 1 (zero)", "numberedResidues: residueIndex out of range", [&] {
      (void)lf::numberedResidues(b, byAsym);
    });
    b.residueIndex = {INT_MIN, 1};
    expectThrow("numberedResidues rejects residueIndex == INT_MIN without UB", "numberedResidues: residueIndex out of range", [&] {
      (void)lf::numberedResidues(b, byAsym);
    });
  }
  // Map fallback path (key >= 4096) with residueIndex < 1
  {
    const lf::ResidueNumbers bigAsym = {{5000, {10, 20}}};
    lf::Batch b;
    b.tokens = 1;
    b.asymId = {5000};
    b.residueIndex = {0};
    expectThrow("numberedResidues map path rejects residueIndex < 1", "numberedResidues: residueIndex out of range", [&] {
      (void)lf::numberedResidues(b, bigAsym);
    });
  }
  // Positive control
  {
    lf::Batch b;
    b.tokens = 2;
    b.asymId = {1, 1};
    b.residueIndex = {1, 2};
    const auto out = lf::numberedResidues(b, byAsym);
    check(out == std::vector<int>({10, 20}), "valid numberedResidues maps residue numbers cleanly");
  }
}

void testVdwGuidanceBounds() {
  std::vector<float> radius;
  // Negative tokens & negative dense previously wrapped (size_t)(-1)*(size_t)(-1) == 1!
  {
    lf::Batch b;
    b.tokens = -1;
    b.dense = -1;
    b.refElement = {6};
    b.refMask = {1.0f};
    lf::vdwGuidance(b, radius);
    check(radius.empty(), "vdwGuidance returns empty on negative tokens and dense");
  }
  {
    lf::Batch b;
    b.tokens = -2;
    b.dense = 24;
    b.refElement.assign(48, 6);
    b.refMask.assign(48, 1.0f);
    lf::vdwGuidance(b, radius);
    check(radius.empty(), "vdwGuidance returns empty on negative tokens");
  }
  {
    lf::Batch b;
    b.tokens = 2;
    b.dense = 0;
    lf::vdwGuidance(b, radius);
    check(radius.empty(), "vdwGuidance returns empty on dense == 0");
  }
  // Positive control
  {
    lf::Batch b;
    b.tokens = 1;
    b.dense = 2;
    b.refElement = {6, 8};
    b.refMask = {1.0f, 0.0f};
    lf::vdwGuidance(b, radius);
    check(radius.size() == 2 && std::fabs(radius[0] - 1.7f) < 1e-6f && radius[1] == 0.0f,
          "valid vdwGuidance writes expected VDW radii");
  }
}

}  // namespace

int main() {
  testSpreadOverCopiesBounds();
  testFillChaiCoverageMaskRawBounds();
  testNumberedResiduesBounds();
  testVdwGuidanceBounds();

  if (gFails != 0) {
    std::cerr << "af3_export_spread_cov_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "af3_export_spread_cov_bounds_test PASSED\n";
  return 0;
}
