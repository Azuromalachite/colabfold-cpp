// Standalone bounds regression test for featurise/cyclic.h.
// Build:
//   g++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined featurise/cyclic_bounds_test.cpp -o cyclic_bounds_test
#include "cyclic.h"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct MockBatch {
  int tokens = 0;
  int dense = 0;
  bool hasBonds = false;
  std::vector<int> residueIndex;
  std::vector<int> displayAtomNameChars;
  std::vector<int> bondMatrix;
  std::vector<int> bondOrderMatrix;
};

void setAtomName(MockBatch& b, size_t tok, int slot, const char* name) {
  const size_t base = (tok * static_cast<size_t>(b.dense) + static_cast<size_t>(slot)) * 4;
  for (int i = 0; i < 4; ++i) b.displayAtomNameChars[base + static_cast<size_t>(i)] = 0;
  for (int i = 0; i < 4 && name[i] != '\0'; ++i) {
    b.displayAtomNameChars[base + static_cast<size_t>(i)] =
        static_cast<int>(static_cast<unsigned char>(name[i])) - 32;
  }
}

bool throwsOutOfRange(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::out_of_range&) {
    return true;
  }
}

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL cyclic_bounds_test: %s\n", msg);
    return false;
  }
  return true;
}

}  // namespace

int main() {
  bool ok = true;

  // 1. Negative b.tokens must return cleanly instead of wrapping to SIZE_MAX and reading OOB.
  {
    MockBatch b;
    b.tokens = -1;
    b.dense = 4;
    b.residueIndex = {1, 2};
    b.displayAtomNameChars.assign(2u * 4u * 4u, 0);
    lf::joinRingEnds(b, {0, 0}, {"protein"}, {1});
    ok &= check(!b.hasBonds && b.bondMatrix.empty() && b.bondOrderMatrix.empty(),
                "negative b.tokens mutated batch");
  }
  {
    MockBatch b;
    b.tokens = -100;
    b.dense = 1;
    lf::joinRingEnds(b, {}, {"protein"}, {1});
    ok &= check(!b.hasBonds, "negative b.tokens with empty chainOfToken mutated batch");
  }

  // 2. Short chainOfToken with active cyclic protein chain (fast-path sizes valid) must throw std::out_of_range.
  {
    MockBatch b;
    b.tokens = 4;
    b.dense = 4;
    b.residueIndex = {1, 2, 3, 4};
    b.displayAtomNameChars.assign(4u * 4u * 4u, 0);
    for (size_t t = 0; t < 4; ++t) {
      setAtomName(b, t, 0, "N");
      setAtomName(b, t, 2, "C");
    }
    const std::vector<int> shortCot = {0, 0};
    ok &= check(throwsOutOfRange([&] { lf::joinRingEnds(b, shortCot, {"protein"}, {1}); }),
                "short chainOfToken (fast path) did not throw out_of_range");
    ok &= check(!b.hasBonds && b.bondMatrix.empty(), "short chainOfToken mutated batch");
  }

  // 3. Short chainOfToken with active cyclic protein chain (fallback path: short residueIndex too) must throw std::out_of_range.
  {
    MockBatch b;
    b.tokens = 4;
    b.dense = 4;
    b.residueIndex = {1, 2};
    b.displayAtomNameChars.assign(2u * 4u * 4u, 0);
    const std::vector<int> shortCot = {0, 0};
    ok &= check(throwsOutOfRange([&] { lf::joinRingEnds(b, shortCot, {"protein"}, {1}); }),
                "short chainOfToken (fallback path) did not throw out_of_range");
  }

  // 4. Short chainOfToken when NO cyclic protein chain is active must stay a no-op.
  {
    MockBatch b;
    b.tokens = 4;
    b.dense = 4;
    b.residueIndex = {1, 2, 3, 4};
    b.displayAtomNameChars.assign(4u * 4u * 4u, 0);
    lf::joinRingEnds(b, {0}, {"protein"}, {0});
    lf::joinRingEnds(b, {0}, {"rna"}, {1});
    ok &= check(!b.hasBonds && b.bondMatrix.empty(), "inactive batch should remain untouched");
  }

  // 5. Valid cyclic protein chain still adds head-to-tail bond symmetrically.
  {
    MockBatch b;
    b.tokens = 3;
    b.dense = 4;
    b.residueIndex = {1, 2, 3};
    b.displayAtomNameChars.assign(3u * 4u * 4u, 0);
    for (size_t t = 0; t < 3; ++t) {
      setAtomName(b, t, 0, "N");
      setAtomName(b, t, 2, "C");
    }
    lf::joinRingEnds(b, {0, 0, 0}, {"protein"}, {1});
    ok &= check(b.hasBonds && b.bondMatrix.size() == 9 && b.bondMatrix[0 * 3 + 2] == 1 &&
                    b.bondMatrix[2 * 3 + 0] == 1 && b.bondOrderMatrix[0 * 3 + 2] == 1 &&
                    b.bondOrderMatrix[2 * 3 + 0] == 1,
                "valid cyclic ring bond not set");
  }

  // 6. Any nonzero char in cyclic (not only 1) must be treated as truthy by cyclicPeriods,
  // matching joinRingEnds and the per-token cyc[c] checks.
  {
    const std::vector<int> cot = {0, 0, 0, 1, 1};
    const std::vector<int> res = {1, 2, 3, 1, 2};
    const std::vector<int> expectedA = {3, 3, 3, 0, 0};
    for (char flag : {static_cast<char>(2), static_cast<char>(-1), static_cast<char>(42), '1'}) {
      const auto periods = lf::cyclicPeriods(cot, res, {flag, 0});
      ok &= check(periods == expectedA, "cyclicPeriods missed nonzero char flag != 1");
    }
    // Non-monotonic residue indices with nonzero flag != 1 (and mixed with non-cyclic chain).
    const std::vector<int> nmCot = {0, 0, 0, 0, 1, 1};
    const std::vector<int> nmRes = {3, 1, 3, 2, 1, 2};
    const std::vector<int> expectedNm = {3, 3, 3, 3, 0, 0};
    ok &= check(lf::cyclicPeriods(nmCot, nmRes, {static_cast<char>(-1), 0}) == expectedNm,
                "cyclicPeriods non-monotonic failed with flag -1");
    // Short residueIndex on active cyclic token with flag != 1 still throws std::out_of_range.
    ok &= check(throwsOutOfRange([&] {
                  (void)lf::cyclicPeriods({0, 0, 0}, {1, 2}, {static_cast<char>(2)});
                }),
                "cyclicPeriods short residueIndex with flag 2 did not throw out_of_range");
    // All-zero cyclic vector still returns empty.
    ok &= check(lf::cyclicPeriods(cot, res, {0, 0}).empty(),
                "cyclicPeriods non-empty for all-zero cyclic vector");
    // joinRingEnds also treats nonzero flags != 1 (2 and -1) as active.
    for (char flag : {static_cast<char>(2), static_cast<char>(-1)}) {
      MockBatch b;
      b.tokens = 3;
      b.dense = 4;
      b.residueIndex = {1, 2, 3};
      b.displayAtomNameChars.assign(3u * 4u * 4u, 0);
      for (size_t t = 0; t < 3; ++t) {
        setAtomName(b, t, 0, "N");
        setAtomName(b, t, 2, "C");
      }
      lf::joinRingEnds(b, {0, 0, 0}, {"protein"}, {flag});
      ok &= check(b.hasBonds && b.bondMatrix.size() == 9 && b.bondOrderMatrix.size() == 9 &&
                      b.bondMatrix[0 * 3 + 2] == 1 && b.bondMatrix[2 * 3 + 0] == 1 &&
                      b.bondOrderMatrix[0 * 3 + 2] == 1 && b.bondOrderMatrix[2 * 3 + 0] == 1,
                  "joinRingEnds missed nonzero char flag != 1");
    }
  }

  if (!ok) return 1;
  std::printf("PASS cyclic_bounds_test\n");
  return 0;
}
