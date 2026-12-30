// af2WarmShape() must not overflow when --max-msa and --max-extra are both near INT32_MAX.
//
// checkInputFlags() (standalone.cpp) accepts --max-msa anywhere in [1, INT32_MAX] and --max-extra
// anywhere in [0, INT32_MAX], and af2MsaLimit() accepts the same range, so `maxMsa + maxExtra`
// in af2WarmShape() is a signed overflow for accepted flag pairs. On wrapping hardware it emitted a
// NEGATIVE row count into the --warm= shape handed to the fold (e.g. "4,-2147482625,1,0"); the
// clamp keeps the shape a well-formed set of counts. No sanitiser needed: the regression is
// visible in the returned string.
//
//   c++ -std=c++17 -O1 -g -Wall -Wextra -pthread -Ifeaturise -I. \
//       featurise/standalone_warm_shape_overflow_test.cpp -o /tmp/standalone_warm_shape_overflow_test
#include "standalone.h"
#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;

static std::string warmOf(const std::vector<std::string>& extra) {
  std::vector<std::string> flags{"--sequence=ACDE"};
  for (const auto& f : extra) flags.push_back(f);
  lf::Args args(flags);
  return lf::standalone::af2WarmShape(args);
}

static void expectShape(const std::vector<std::string>& flags, const std::string& want, const char* what) {
  const std::string got = warmOf(flags);
  if (got != want) {
    std::fprintf(stderr, "FAIL %s: warm shape \"%s\", wanted \"%s\"\n", what, got.c_str(), want.c_str());
    ++failures;
  }
  // Every component of L,N,E,T is a count: none of them may come out negative.
  if (got.find('-') != std::string::npos) {
    std::fprintf(stderr, "FAIL %s: warm shape \"%s\" carries a negative count\n", what, got.c_str());
    ++failures;
  }
}

int main() {
  // Ordinary commands are untouched by the clamp.
  expectShape({}, "4,1,1,0", "no --search");
  expectShape({"--search"}, "4,512,1024,0", "--search with default limits");
  expectShape({"--search", "--max-extra=1e3"}, "4,512,1000,0", "exponent in integer limit");
  expectShape({"--search", "--max-msa=512", "--max-extra=1024"}, "4,512,1024,0", "explicit default limits");
  expectShape({"--search", "--max-msa=8192", "--max-extra=65536"}, "4,8192,65536,0", "large but summable limits");
  expectShape({"--search", "--max-msa=1", "--max-extra=0"}, "4,1,1,0", "smallest accepted limits");
  expectShape({"--max-msa=2147483647", "--max-extra=2147483647"}, "4,1,1,0", "extreme limits without --search");

  // maxMsa + maxExtra overflows int here; the sum is clamped to INT32_MAX instead of wrapping.
  expectShape({"--search", "--max-msa=2147483646", "--max-extra=1"}, "4,2147483646,1,0", "sum exactly INT32_MAX");
  expectShape({"--search", "--max-msa=2147483647"}, "4,2147483647,1,0", "max --max-msa, default --max-extra");
  expectShape({"--search", "--max-msa=2147483647", "--max-extra=2147483647"}, "4,2147483647,1,0", "both limits at INT32_MAX");

  if (failures) {
    std::fprintf(stderr, "standalone_warm_shape_overflow_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("standalone_warm_shape_overflow_test: ok\n");
  return 0;
}
