// A deterministic point pair superposed by `src/superpose.h`, for `gate.py` to diff against
// `output.js`'s own `superimposeCoords3D`. Both sides generate the points, for the reason the
// assignment probe does: a double through text is a different number in the last place.
//
//   superpose-probe <seed> <n> <noise>
#include "../src/superpose.h"
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool parseInt(const char* s, int& out) {
  if (!s || !*s) return false;
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(s, &end, 10);
  if (errno != 0 || !end || *end != '\0' || v < INT_MIN || v > INT_MAX) return false;
  out = (int)v;
  return true;
}

static bool parseFiniteDouble(const char* s, double& out) {
  if (!s || !*s) return false;
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (errno != 0 || !end || *end != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}

int main(int argc, char** argv) {
  if (argc < 4 || argc > 5) {
    fprintf(stderr, "usage: superpose-probe seed n noise [0|1]\n");
    return 2;
  }
  int seed = 0, n = 0;
  double noise = 0.0;
  if (!parseInt(argv[1], seed) || !parseInt(argv[2], n) || !parseFiniteDouble(argv[3], noise)) {
    fprintf(stderr, "superpose-probe: invalid numeric argument\n");
    return 2;
  }
  if (n < 0 || n > INT_MAX / 3) {
    fprintf(stderr, "superpose-probe: n must be in [0, %d]\n", INT_MAX / 3);
    return 2;
  }
  // A reflected set, which is the only way det(H) goes negative - where a Kabsch that can
  // return an improper rotation does.
  double flip = 1.0;
  if (argc > 4) {
    if (std::strcmp(argv[4], "1") == 0) flip = -1.0;
    else if (std::strcmp(argv[4], "0") != 0) {
      fprintf(stderr, "superpose-probe: flip flag must be '0' or '1', got '%s'\n", argv[4]);
      return 2;
    }
  }
  uint32_t s = (uint32_t)seed;
  auto next = [&]() { s = s * 1664525u + 1013904223u; return (double)(s >> 8) / 16777216.0; };
  const size_t nCoords = (size_t)n * 3;
  std::vector<double> fixed(nCoords), mobile(nCoords);
  for (size_t i = 0; i < nCoords; ++i) fixed[i] = next() * 40.0 - 20.0;
  // mobile = fixed rotated by a fixed angle, translated, plus noise
  const double c = 0.8253356149, sn = 0.5646424734;   // cos(0.6), sin(0.6)
  for (int i = 0; i < n; ++i) {
    const size_t base = (size_t)i * 3;
    const double x = fixed[base], y = fixed[base + 1], z = fixed[base + 2] * flip;
    mobile[base] = c * x - sn * y + 3.5 + (next() - 0.5) * noise;
    mobile[base + 1] = sn * x + c * y - 7.25 + (next() - 0.5) * noise;
    mobile[base + 2] = z + 11.0 + (next() - 0.5) * noise;
  }
  const rfd4p::superpose::Fit f = rfd4p::superpose::superimpose(fixed, mobile);
  for (int i = 0; i < 9; ++i) printf("%.12f ", f.R[i]);
  for (int k = 0; k < 3; ++k) printf("%.12f ", f.fixedCenter[k]);
  for (int k = 0; k < 3; ++k) printf("%.12f ", f.mobileCenter[k]);
  printf("\n");
  return 0;
}
