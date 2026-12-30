// Parity and ABBA perf test for lf::jsNumber and lf::toCharsShortest in featurise/jsnum.h.
// Compile & run:
//   c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -ffp-contract=off -Ifeaturise \
//     featurise/jsnum_to_chars_perf_parity_test.cpp -o /tmp/jsnum_test && /tmp/jsnum_test
#include "jsnum.h"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

// Reference snprintf+strtod fallback for ABBA comparison.
std::string fallbackToChars(double v) {
  char buf[64];
  if (std::isnan(v)) return std::signbit(v) ? "-nan" : "nan";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  std::string sign = std::signbit(v) ? "-" : "";
  double a = std::fabs(v);
  if (a == 0) return sign + "0";
  for (int p = 0; p < 17; ++p) {
    snprintf(buf, sizeof buf, "%.*e", p, a);
    if (strtod(buf, nullptr) == a) break;
  }
  std::string sci(buf);
  size_t e = sci.find('e');
  std::string mant = sci.substr(0, e);
  int exp10 = std::atoi(sci.c_str() + e + 1);
  std::string digits;
  for (char c : mant) if (c != '.') digits += c;
  int k = (int)digits.size(), n = exp10 + 1;
  std::string ex = std::to_string(std::abs(exp10));
  if (ex.size() < 2) ex = "0" + ex;
  std::string scientific = digits.substr(0, 1) + (k > 1 ? "." + digits.substr(1) : "") + "e" + (exp10 < 0 ? "-" : "+") + ex;
  std::string fixed = n >= k ? digits + std::string(n - k, '0')
                    : n > 0  ? digits.substr(0, n) + "." + digits.substr(n)
                             : "0." + std::string(-n, '0') + digits;
  return sign + (fixed.size() <= scientific.size() ? fixed : scientific);
}

}  // namespace

int main() {
  // 1. Verify exact round-trip and std::to_chars parity (when macOS >= 13.3 or non-Apple).
  std::mt19937_64 rng(20261229ULL);
  std::uniform_real_distribution<double> coordDist(-1000.0, 1000.0);
  std::vector<double> vals = {
      0.0, -0.0, 1.0, -1.0, 0.1, 0.3, 1e-6, 1e-7, 1e15, 1e16, 1e20, 1e21, 1e22,
      3.0286099792877658e+17, 9.9999999999999974e+20,
      std::numeric_limits<double>::min(), std::numeric_limits<double>::max(),
      std::numeric_limits<double>::denorm_min(),
  };
  for (int i = 0; i < 2000; ++i) vals.push_back(coordDist(rng));

  for (double v : vals) {
    const std::string js = lf::jsNumber(v);
    const std::string tc = lf::toCharsShortest(v);
    require(std::strtod(js.c_str(), nullptr) == v, "jsNumber round-trip");
    require(std::strtod(tc.c_str(), nullptr) == v, "toCharsShortest round-trip");
#if !defined(__APPLE__) || (defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) && \
                            __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 130300)
    char ref[64];
    auto r = std::to_chars(ref, ref + sizeof ref, v);
    require(tc == std::string(ref, r.ptr), "toCharsShortest matches std::to_chars");
#endif
  }
  require(lf::jsNumber(std::numeric_limits<double>::quiet_NaN()) == "NaN", "jsNumber NaN");
  require(lf::jsNumber(std::numeric_limits<double>::infinity()) == "Infinity", "jsNumber +Inf");
  require(lf::jsNumber(-std::numeric_limits<double>::infinity()) == "-Infinity", "jsNumber -Inf");
  require(lf::jsNumber(-0.0) == "0", "jsNumber -0.0");

  // 2. Paired ABBA benchmark on 50,000 PDB-range coordinates.
  std::vector<double> coords(50000);
  for (double& c : coords) c = coordDist(rng);
  auto runFallback = [&]() {
    size_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (double c : coords) sink += fallbackToChars(c).size();
    auto t1 = std::chrono::steady_clock::now();
    if (sink == 999999999u) std::printf("never\n");
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };
  auto runOpt = [&]() {
    size_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (double c : coords) sink += lf::toCharsShortest(c).size();
    auto t1 = std::chrono::steady_clock::now();
    if (sink == 999999999u) std::printf("never\n");
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };
  (void)runFallback(); (void)runOpt();
  const double a1 = runFallback(), b1 = runOpt(), b2 = runOpt(), a2 = runFallback();
  const double refMs = 0.5 * (a1 + a2), optMs = 0.5 * (b1 + b2);
  std::printf("toCharsShortest (50k coords): fallback=%.2f ms  opt=%.2f ms  speedup=%.2fx\n",
              refMs, optMs, refMs / optMs);

  std::printf("PASS jsnum_to_chars_perf_parity_test\n");
  return 0;
}
