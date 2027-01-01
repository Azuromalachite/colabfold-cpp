// Regression test for bounds and integer-overflow guards in featurise/boltz_affinity.h
// (boltzAffinityCyclicPeriod, affinityChainAsym, atomNameAt).
// Build and run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Ifeaturise featurise/boltz_affinity_bounds_and_overflow_test.cpp -o /tmp/boltz_affinity_bounds_and_overflow_test && /tmp/boltz_affinity_bounds_and_overflow_test
#include "boltz_affinity.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

void expectThrow(const char* label, const char* expectedMsg, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& ex) {
    const std::string got = ex.what();
    if (got == expectedMsg) return;
    std::fprintf(stderr, "FAIL (%s): expected \"%s\", got \"%s\"\n",
                 label, expectedMsg, got.c_str());
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected throw \"%s\", but succeeded\n", label, expectedMsg);
  ++gFailed;
}

}  // namespace

int main() {
  using namespace lf;

  // 1. boltzAffinityCyclicPeriod: non-positive length, non-increasing numbering, and int32 span overflow.
  {
    const std::map<int, std::vector<int>> emptyModel;
    expectThrow("cyclicPeriod negative length without model",
                "Boltz-2 affinity: non-positive cyclic chain length",
                [&] { (void)boltzAffinityCyclicPeriod(1, -3, emptyModel); });
    expectThrow("cyclicPeriod zero length without model",
                "Boltz-2 affinity: non-positive cyclic chain length",
                [&] { (void)boltzAffinityCyclicPeriod(1, 0, emptyModel); });

    const std::map<int, std::vector<int>> withEntry = {{1, {1, 2, 3}}};
    expectThrow("cyclicPeriod negative length with model entry",
                "Boltz-2 affinity: non-positive cyclic chain length",
                [&] { (void)boltzAffinityCyclicPeriod(1, -3, withEntry); });

    const std::map<int, std::vector<int>> mismatchLen = {{1, {1, 2}}};
    expectThrow("cyclicPeriod length mismatch",
                "Boltz-2 affinity: inconsistent cyclic chain numbering",
                [&] { (void)boltzAffinityCyclicPeriod(1, 3, mismatchLen); });

    const std::map<int, std::vector<int>> descending = {{1, {10, 5}}};
    expectThrow("cyclicPeriod descending numbering {10, 5}",
                "Boltz-2 affinity: non-increasing cyclic chain numbering",
                [&] { (void)boltzAffinityCyclicPeriod(1, 2, descending); });

    const std::map<int, std::vector<int>> duplicate = {{1, {5, 5}}};
    expectThrow("cyclicPeriod duplicate numbering {5, 5}",
                "Boltz-2 affinity: non-increasing cyclic chain numbering",
                [&] { (void)boltzAffinityCyclicPeriod(1, 2, duplicate); });

    const std::map<int, std::vector<int>> nonMonotonic = {{1, {1, 10, 5}}};
    expectThrow("cyclicPeriod non-monotonic interior {1, 10, 5}",
                "Boltz-2 affinity: non-increasing cyclic chain numbering",
                [&] { (void)boltzAffinityCyclicPeriod(1, 3, nonMonotonic); });

    const std::map<int, std::vector<int>> overflowNeg = {{1, {-1, INT_MAX}}};
    expectThrow("cyclicPeriod overflow {-1, INT_MAX}",
                "Boltz-2 affinity: cyclic chain period overflow",
                [&] { (void)boltzAffinityCyclicPeriod(1, 2, overflowNeg); });

    const std::map<int, std::vector<int>> overflowZero = {{1, {0, INT_MAX}}};
    expectThrow("cyclicPeriod overflow {0, INT_MAX}",
                "Boltz-2 affinity: cyclic chain period overflow",
                [&] { (void)boltzAffinityCyclicPeriod(1, 2, overflowZero); });

    // Positive controls: normal, missing model entry, single-element, and exact INT_MAX boundary.
    const std::map<int, std::vector<int>> exactMax = {{1, {1, INT_MAX}}, {2, {11, 12, 15}}, {3, {42}}};
    check(boltzAffinityCyclicPeriod(1, 2, exactMax) == INT_MAX, "cyclicPeriod exact INT_MAX span");
    check(boltzAffinityCyclicPeriod(2, 3, exactMax) == 5, "cyclicPeriod normal span 11..15");
    check(boltzAffinityCyclicPeriod(3, 1, exactMax) == 1, "cyclicPeriod single-element span");
    check(boltzAffinityCyclicPeriod(9, 7, exactMax) == 7, "cyclicPeriod missing model returns length");
  }

  // 2. affinityChainAsym: negative chain counts and polymers + ligands int32 overflow.
  {
    const std::vector<std::string> ids = {"A", "B"};
    expectThrow("affinityChainAsym negative polymers",
                "affinity: negative chain count",
                [&] { (void)affinityChainAsym("A", ids, -1, 2); });
    expectThrow("affinityChainAsym negative ligands",
                "affinity: negative chain count",
                [&] { (void)affinityChainAsym("A", ids, 1, -1); });
    expectThrow("affinityChainAsym polymers + ligands overflow",
                "affinity: chain count overflow",
                [&] { (void)affinityChainAsym("A", ids, INT_MAX, 1); });
    expectThrow("affinityChainAsym symmetric overflow",
                "affinity: chain count overflow",
                [&] { (void)affinityChainAsym("A", ids, 1, INT_MAX); });

    // Positive controls.
    check(affinityChainAsym("B", ids, 1, 1) == 2, "affinityChainAsym finds valid ligand asym");
    expectThrow("affinityChainAsym polymer rejected",
                "affinity: binder chain A is a polymer, expected a ligand",
                [&] { (void)affinityChainAsym("A", ids, 1, 1); });
    expectThrow("affinityChainAsym unknown rejected",
                "affinity: unknown binder chain Z",
                [&] { (void)affinityChainAsym("Z", ids, 1, 1); });
  }

  // 3. atomNameAt: empty buffer, truncated (<4), OOB flat index, and size_t * 4 overflow.
  {
    Batch empty;
    expectThrow("atomNameAt empty buffer",
                "atomNameAt: atom index out of range",
                [&] { (void)atomNameAt(empty, 0); });

    Batch trunc;
    trunc.refAtomNameChars = {'C' - 32, 'A' - 32, 0};  // 3 ints (< 4)
    expectThrow("atomNameAt truncated 3-int buffer",
                "atomNameAt: atom index out of range",
                [&] { (void)atomNameAt(trunc, 0); });

    Batch one;
    one.refAtomNameChars = {'C' - 32, 'A' - 32, 0, 0};
    check(atomNameAt(one, 0) == "CA", "atomNameAt reads valid flat=0");
    expectThrow("atomNameAt flat=1 OOB",
                "atomNameAt: atom index out of range",
                [&] { (void)atomNameAt(one, 1); });
    expectThrow("atomNameAt SIZE_MAX/4 overflow",
                "atomNameAt: atom index out of range",
                [&] { (void)atomNameAt(one, std::numeric_limits<size_t>::max() / 4u); });
    expectThrow("atomNameAt SIZE_MAX/4 + 1 wrap",
                "atomNameAt: atom index out of range",
                [&] { (void)atomNameAt(one, std::numeric_limits<size_t>::max() / 4u + 1u); });
    expectThrow("atomNameAt SIZE_MAX",
                "atomNameAt: atom index out of range",
                [&] { (void)atomNameAt(one, std::numeric_limits<size_t>::max()); });
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "boltz_affinity_bounds_and_overflow_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("boltz_affinity_bounds_and_overflow_test passed");
  return 0;
}
