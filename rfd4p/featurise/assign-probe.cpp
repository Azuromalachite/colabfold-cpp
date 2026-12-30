// A deterministic matrix solved by `src/assign.h`, for `gate.py` to diff against `output.js`'s
// own `linearSumAssignmentMinimize`/`Maximize`.
//
// 🔴 THE MATRIX IS GENERATED THE SAME WAY ON BOTH SIDES rather than passed between them: a
// Float64 written and re-read as text is a different matrix in the last place, and an assignment
// is a DISCRETE answer that can flip on exactly that. The generator is a plain LCG so both
// languages can spell it.
//
//   assign-probe <seed> <rows> <cols> <n|x> [infEvery]
#include "../src/assign.h"
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

static bool parseInt(const char* s, int& out) {
  if (!s || !*s) return false;
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(s, &end, 10);
  if (errno != 0 || !end || *end != '\0' || v < INT_MIN || v > INT_MAX) return false;
  out = (int)v;
  return true;
}

int main(int argc, char** argv) {
  if (argc < 5 || argc > 6) {
    fprintf(stderr, "usage: assign-probe seed rows cols n|x [infEvery]\n");
    return 2;
  }
  int seed = 0, nR = 0, nC = 0, infEvery = 0;
  if (!parseInt(argv[1], seed) || !parseInt(argv[2], nR) || !parseInt(argv[3], nC) ||
      (argc > 5 && !parseInt(argv[5], infEvery))) {
    fprintf(stderr, "assign-probe: invalid integer argument\n");
    return 2;
  }
  if (nR < 0 || nC < 0 || infEvery < 0) {
    fprintf(stderr, "assign-probe: rows, cols, and infEvery must be non-negative\n");
    return 2;
  }
  const bool maxi = std::strcmp(argv[4], "x") == 0;
  if (!maxi && std::strcmp(argv[4], "n") != 0) {
    fprintf(stderr, "assign-probe: mode must be 'n' or 'x', got '%s'\n", argv[4]);
    return 2;
  }
  if (nR > 0 && nC > 0 && (size_t)nR > std::numeric_limits<size_t>::max() / (size_t)nC) {
    fprintf(stderr, "assign-probe: matrix size overflow\n");
    return 2;
  }
  uint32_t s = (uint32_t)seed;
  auto next = [&]() { s = s * 1664525u + 1013904223u; return (double)(s >> 8) / 16777216.0; };
  std::vector<double> m((size_t)nR * (size_t)nC);
  for (size_t i = 0; i < m.size(); ++i) {
    const double v = next() * 20.0 - 10.0;
    m[i] = (infEvery && (i % (size_t)infEvery) == 0) ? INFINITY : v;
  }
  const auto a = maxi ? rfd4p::assign::maximize(m, nR, nC) : rfd4p::assign::minimize(m, nR, nC);
  for (size_t k = 0; k < a.row.size(); ++k) printf("%d:%d ", a.row[k], a.col[k]);
  printf("\n");
  return 0;
}
