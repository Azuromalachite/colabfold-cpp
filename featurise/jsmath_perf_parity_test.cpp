#include "jsmath.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using Clock = std::chrono::steady_clock;

static uint64_t bitsOf(double x) noexcept {
  uint64_t b;
  std::memcpy(&b, &x, 8);
  return b;
}

static void mix(uint64_t& h, double x) noexcept {
  // Canonicalize NaN payload differences (only sign/isNaN semantics matter across compilers/libc)
  uint64_t b = std::isnan(x) ? 0x7FF8000000000000ULL : bitsOf(x);
  h ^= b;
  h *= 1099511628211ULL;
}

static double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

static uint64_t splitmix64(uint64_t& s) noexcept {
  uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static double randRange(uint64_t& s, double lo, double hi) noexcept {
  double u = static_cast<double>(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
  return lo + (hi - lo) * u;
}

static double fromBitsTest(uint64_t b) noexcept {
  double x;
  std::memcpy(&x, &b, 8);
  return x;
}

int main(int argc, char** argv) {
  bool dump = false, bench = false;
  int scale = 1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--dump")) dump = true;
    else if (!std::strcmp(argv[i], "--bench")) bench = true;
    else if (!std::strcmp(argv[i], "--scale") && i + 1 < argc) scale = std::stoi(argv[++i]);
  }

  constexpr size_t N = 20000;
  uint64_t rng = 0x123456789ABCDEF0ULL;

  std::vector<double> xsTrig, xsUnit, xsAtan, xsLog, xsExp, xsRound;
  std::vector<double> ys2, xs2, ha, hb, hc, hd;
  xsTrig.reserve(N + 64); xsUnit.reserve(N + 64); xsAtan.reserve(N + 64);
  xsLog.reserve(N + 64); xsExp.reserve(N + 64); xsRound.reserve(N + 64);
  ys2.reserve(N + 64); xs2.reserve(N + 64);
  ha.reserve(N + 64); hb.reserve(N + 64); hc.reserve(N + 64); hd.reserve(N + 64);

  const double specials[] = {
      0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -1.5, 2.0, -2.0,
      M_PI, -M_PI, M_PI / 2.0, -M_PI / 2.0, M_PI / 4.0, -M_PI / 4.0, 3.0 * M_PI / 4.0, -3.0 * M_PI / 4.0,
      1e-308, -1e-308, 5e-324, -5e-324, 1e-16, -1e-16, 1e-8, -1e-8, 1e-7, -1e-7,
      0.34657359027997264, -0.34657359027997264, 1.0397207708399179, -1.0397207708399179,
      709.7827, -709.7827, 710.0, -745.0, -746.0, 1e20, -1e20, 1e300, -1e300,
      0.49999999999999994, -0.49999999999999994, -0.4, 0.4, 2.5, -2.5,
      std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::max(), -std::numeric_limits<double>::max(),
      fromBitsTest(0x3E3FFFFFULL << 32), fromBitsTest(0x3E400000ULL << 32),
      fromBitsTest(0x3C600000ULL << 32), fromBitsTest(0x3FEF3333ULL << 32),
      fromBitsTest(0x3FE921FBULL << 32), fromBitsTest(0x3FF921FBULL << 32),
      fromBitsTest(0x4002D97CULL << 32), fromBitsTest(0x413921FBULL << 32),
      fromBitsTest(0x3FD62E42ULL << 32), fromBitsTest(0x3FF0A2B2ULL << 32),
      fromBitsTest(0x44100000ULL << 32), fromBitsTest(0x3FDC0000ULL << 32),
      fromBitsTest(0x3FE60000ULL << 32), fromBitsTest(0x3FF30000ULL << 32),
      fromBitsTest(0x40038000ULL << 32), fromBitsTest(0x3FF0000000000001ULL),
      fromBitsTest(0x3FF0000000000000ULL - 1ULL), fromBitsTest(0x0010000000000000ULL),
      fromBitsTest(0x000FFFFFFFFFFFFFULL),
  };
  const size_t nSpec = sizeof(specials) / sizeof(specials[0]);

  for (size_t i = 0; i < N; ++i) {
    xsTrig.push_back(randRange(rng, -50.0, 50.0));
    xsUnit.push_back(randRange(rng, -1.0, 1.0));
    xsAtan.push_back(randRange(rng, -100.0, 100.0));
    xsLog.push_back(std::exp(randRange(rng, -30.0, 30.0)));
    xsExp.push_back(randRange(rng, -740.0, 709.0));
    xsRound.push_back(randRange(rng, -1e6, 1e6));
    ys2.push_back(randRange(rng, -100.0, 100.0));
    xs2.push_back(randRange(rng, -100.0, 100.0));
    ha.push_back(randRange(rng, -50.0, 50.0));
    hb.push_back(randRange(rng, -50.0, 50.0));
    hc.push_back(randRange(rng, -50.0, 50.0));
    hd.push_back(randRange(rng, -50.0, 50.0));
  }

  // Always run strict bit-exact hashes across full random + special matrix
  if (dump || !bench) {
    uint64_t hSin = 14695981039346656037ULL, hCos = hSin, hAsin = hSin, hAcos = hSin;
    uint64_t hAtan = hSin, hAtan2 = hSin, hHyp2 = hSin, hHyp3 = hSin, hHyp4 = hSin;
    uint64_t hRound = hSin, hLog = hSin, hExp = hSin;

    for (size_t i = 0; i < N; ++i) {
      mix(hSin, lf::jsmath::sin(xsTrig[i]));
      mix(hCos, lf::jsmath::cos(xsTrig[i]));
      mix(hAsin, lf::jsmath::asin(xsUnit[i]));
      mix(hAcos, lf::jsmath::acos(xsUnit[i]));
      mix(hAtan, lf::jsmath::atan(xsAtan[i]));
      mix(hAtan2, lf::jsmath::atan2(ys2[i], xs2[i]));
      mix(hHyp2, lf::jsmath::hypot(ha[i], hb[i]));
      mix(hHyp3, lf::jsmath::hypot(ha[i], hb[i], hc[i]));
      mix(hHyp4, lf::jsmath::hypot(ha[i], hb[i], hc[i], hd[i]));
      mix(hRound, lf::jsmath::round(xsRound[i]));
      mix(hLog, lf::jsmath::log(xsLog[i]));
      mix(hExp, lf::jsmath::exp(xsExp[i]));
    }
    // Special values & exact boundary matrix
    for (size_t i = 0; i < nSpec; ++i) {
      const double x = specials[i];
      if (!std::isfinite(x) || std::fabs(x) <= 1e5) {
        mix(hSin, lf::jsmath::sin(x));
        mix(hCos, lf::jsmath::cos(x));
      }
      mix(hAsin, lf::jsmath::asin(x));
      mix(hAcos, lf::jsmath::acos(x));
      mix(hAtan, lf::jsmath::atan(x));
      mix(hRound, lf::jsmath::round(x));
      mix(hLog, lf::jsmath::log(x));
      mix(hExp, lf::jsmath::exp(x));
      for (size_t j = 0; j < nSpec; ++j) {
        const double y = specials[j];
        if ((i + j) % 3 == 0 || i < 20 || j < 20) {
          mix(hAtan2, lf::jsmath::atan2(y, x));
          mix(hHyp2, lf::jsmath::hypot(y, x));
        }
      }
    }
    // Key 3-arg hypot edge cases (ties, zeros, Inf+NaN, subnormals, overflow)
    const double hEdge[] = {0.0, -0.0, 1.0, -1.0, 3.0, 4.0, 5e-324, 1e300,
                            std::numeric_limits<double>::infinity(),
                            -std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()};
    for (double a : hEdge)
      for (double b : hEdge)
        for (double c : hEdge)
          mix(hHyp3, lf::jsmath::hypot(a, b, c));
    // Mixed-type variadic forwarding checks
    mix(hHyp2, lf::jsmath::hypot(3.0f, 4.0));
    mix(hHyp3, lf::jsmath::hypot(1, 2.0f, 2.0));
    mix(hHyp4, lf::jsmath::hypot(std::initializer_list<double>{}));

    // The digests above were printed and never compared, so every kernel in jsmath.h could be
    // rewritten - or replaced with the wrong function outright - with this test still exiting 0.
    // Pin them. jsmath.h exists to reproduce V8's Math bit-for-bit (see its header), and the only
    // libm it calls are fabs/sqrt/ceil, which IEEE-754 requires to be exactly rounded, so these
    // digests are reproducible on every conforming platform. Recorded on origin/faster@2515dcf
    // built with the documented line (-O2 -ffp-contract=off); -ffp-contract=off is load-bearing.
    const struct { const char* name; unsigned long long got, want; } goldens[] = {
        {"sin", (unsigned long long)hSin, 0x8cf737b11a4a4aceULL},
        {"cos", (unsigned long long)hCos, 0xfeb321087ee2ba98ULL},
        {"asin", (unsigned long long)hAsin, 0x4172dd981c116c78ULL},
        {"acos", (unsigned long long)hAcos, 0x33d61734c9743911ULL},
        {"atan", (unsigned long long)hAtan, 0x67e8a3609ef4a863ULL},
        {"atan2", (unsigned long long)hAtan2, 0x248729813ae9ba19ULL},
        {"hypot2", (unsigned long long)hHyp2, 0x38360d6d96bc9830ULL},
        {"hypot3", (unsigned long long)hHyp3, 0x755fb7759b260c61ULL},
        {"hypot4", (unsigned long long)hHyp4, 0xc67421bb84b9da06ULL},
        {"round", (unsigned long long)hRound, 0xddbbcfebd8d30101ULL},
        {"log", (unsigned long long)hLog, 0xc68802bf39464a22ULL},
        {"exp", (unsigned long long)hExp, 0xf93e0ddde966bdd8ULL},
    };
    int bad = 0;
    for (const auto& g : goldens) {
      std::printf("%s=%016llx\n", g.name, g.got);
      if (g.got != g.want) {
        std::fprintf(stderr, "FAIL jsmath %s digest is %016llx, want %016llx\n", g.name, g.got, g.want);
        ++bad;
      }
    }
    if (bad) {
      std::fprintf(stderr, "FAIL jsmath_perf_parity_test: %d of 12 kernels are not bit-exact\n", bad);
      return 1;
    }
  }

  if (bench) {
    const int reps = 200 * scale;
    auto run = [&](const char* name, auto fn) {
      double acc = 0.0;
      auto t0 = Clock::now();
      for (int r = 0; r < reps; ++r) {
        for (size_t i = 0; i < N; ++i) acc += fn(i);
      }
      auto t1 = Clock::now();
      const double ns = elapsedMs(t0, t1) * 1e6 / (static_cast<double>(reps) * static_cast<double>(N));
      std::printf("%-12s %8.3f ns/call (sink=%.3f)\n", name, ns, acc);
    };
    run("sin", [&](size_t i) { return lf::jsmath::sin(xsTrig[i]); });
    run("cos", [&](size_t i) { return lf::jsmath::cos(xsTrig[i]); });
    run("asin", [&](size_t i) { return lf::jsmath::asin(xsUnit[i]); });
    run("acos", [&](size_t i) { return lf::jsmath::acos(xsUnit[i]); });
    run("atan", [&](size_t i) { return lf::jsmath::atan(xsAtan[i]); });
    run("atan2", [&](size_t i) { return lf::jsmath::atan2(ys2[i], xs2[i]); });
    run("hypot2", [&](size_t i) { return lf::jsmath::hypot(ha[i], hb[i]); });
    run("hypot3", [&](size_t i) { return lf::jsmath::hypot(ha[i], hb[i], hc[i]); });
    run("hypot4", [&](size_t i) { return lf::jsmath::hypot(ha[i], hb[i], hc[i], hd[i]); });
    run("log", [&](size_t i) { return lf::jsmath::log(xsLog[i]); });
    run("exp", [&](size_t i) { return lf::jsmath::exp(xsExp[i]); });
  }
  return 0;
}
