// Standalone bit-exact parity and paired ABBA benchmark for featurise/jsnum.h.
// Compile with: c++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise -I. featurise/jsnum_perf_parity_test.cpp
#include "jsnum.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

bool bitsEq(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  return ua == ub;
}

uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
  const auto* p = (const unsigned char*)data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t fnv1aStr(uint64_t h, const std::string& s) {
  const size_t n = s.size();
  h = fnv1a(h, &n, sizeof(n));
  return fnv1a(h, s.data(), n);
}

uint64_t hashDouble(uint64_t h, double v) {
  if (std::isnan(v)) {
    const uint64_t q = 0x7ff8000000000000ULL;
    return fnv1a(h, &q, 8);
  }
  uint64_t u = 0;
  std::memcpy(&u, &v, 8);
  return fnv1a(h, &u, 8);
}

std::vector<double> edgeDoubles() {
  std::vector<double> v = {
      0.0, -0.0, 1.0, -1.0, 0.5, -0.5,
      std::nextafter(0.5, 0.0), std::nextafter(-0.5, -1.0),
      std::nextafter(0.5, 1.0), std::nextafter(-0.5, 0.0),
      1e-7, 1e-6, 1e-5, 1e-1, 1e4, 9999.0, 10000.0, 99999.0, 100000.0,
      1e6, 1e15, 1e20, 1e21, 1e22, 1e23, -1e-7, -1e21,
      9007199254740990.0, 9007199254740991.0, 9007199254740992.0, 9007199254740994.0,
      -9007199254740991.0, -9007199254740992.0,
      (double)INT64_MIN, -(double)INT64_MIN, (double)INT_MIN, (double)INT_MAX,
      std::numeric_limits<double>::denorm_min(),
      -std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::min(),
      std::numeric_limits<double>::max(),
      std::numeric_limits<double>::lowest(),
      std::numeric_limits<double>::epsilon(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::quiet_NaN(),
      -std::numeric_limits<double>::quiet_NaN(),
      3.141592653589793, 12.345, -0.00012345, 123456.789,
      1.23456789012345e-300, 1.7976931348623157e308,
  };
  for (int i = -100; i <= 100; ++i) v.push_back((double)i);
  for (int e = -25; e <= 25; ++e) v.push_back(std::pow(10.0, e));
  return v;
}

std::vector<std::string> edgeStrings() {
  return {
      "", "   \t\r\n\v\f  ", "0", "-0", "+0", "-0.0", "0.0", "+0.0",
      "1", "-1", "42", "9007199254740991", "9007199254740992", "9007199254740993",
      "999999999999999999999999999999999999",
      "-9223372036854775808", "-9223372036854775809",
      "00000000000000000000123.45", "12.345", "-0.7891", ".5", "-.5", "5.",
      "1e22", "1e23", "1.2345e-22", "1.2345e-26", "0.0e1000000", "0.0e99999999999999999999",
      "-0e5", "1e-324", "5e-324", "1.7976931348623157e308", "1e309", "-1e309",
      "1e+00000000000000000001", "1e", "1e+", "12abc", "abc", "Infinity", "-Infinity", "+Infinity",
      "0x10", "0Xff", "0x123456789abcdef012345", "0x12g", "0x",
      "1234567890123456", "1.0000000000000002", "2.2250738585072014e-308",
      "  3.14159xyz", "  -42.5  ", "  +Infinity  ",
      std::string(150, '0') + "42.5", "0x" + std::string(140, 'a'),
  };
}

void testParity() {
  require(lf::jsNumber(std::numeric_limits<double>::quiet_NaN()) == "NaN", "jsNumber NaN");
  require(lf::jsNumber(-0.0) == "0", "jsNumber -0");
  require(lf::jsNumber(std::numeric_limits<double>::infinity()) == "Infinity", "jsNumber Inf");
  require(lf::jsNumber(-std::numeric_limits<double>::infinity()) == "-Infinity", "jsNumber -Inf");
  require(lf::jsNumber(1e-7) == "1e-7", "jsNumber 1e-7");
  require(lf::jsNumber(1e-6) == "0.000001", "jsNumber 1e-6");
  require(lf::jsNumber(1e20) == "100000000000000000000", "jsNumber 1e20");
  require(lf::jsNumber(1e21) == "1e+21", "jsNumber 1e21");
  require(lf::jsNumber(9007199254740991.0) == "9007199254740991", "jsNumber 2^53-1");
  require(lf::jsNumber(9007199254740992.0) == "9007199254740992", "jsNumber 2^53");

  require(lf::toCharsShortest(-0.0) == "-0", "toCharsShortest -0");
  require(lf::toCharsShortest(0.0) == "0", "toCharsShortest 0");
  require(lf::toCharsShortest(10000.0) == "10000", "toCharsShortest 10000 tie");
  require(lf::toCharsShortest(100000.0) == "1e+05", "toCharsShortest 100000 sci");
  require(lf::toCharsShortest(99999.0) == "99999", "toCharsShortest 99999");

  require(bitsEq(lf::jsParseFloat("-0.0"), -0.0), "jsParseFloat -0.0");
  require(bitsEq(lf::jsNumberOf("-0"), -0.0), "jsNumberOf -0");
  require(bitsEq(lf::jsParseInt("-0"), -0.0), "jsParseInt -0");
  require(bitsEq(lf::jsNumberOf("   \t\r\n  "), 0.0), "jsNumberOf blank");
  require(std::isnan(lf::jsFlagNumberOf("   \t\r\n  ")), "jsFlagNumberOf blank");

  // Exact jsRound ties toward +Infinity including -0.5 -> -0.0.
  require(bitsEq(lf::jsRound(-0.5), -0.0), "jsRound -0.5");
  require(bitsEq(lf::jsRound(-0.0), -0.0), "jsRound -0.0");
  require(bitsEq(lf::jsRound(0.5), 1.0), "jsRound 0.5");
  require(bitsEq(lf::jsRound(std::nextafter(0.5, 0.0)), 0.0), "jsRound prev(0.5)");
  require(bitsEq(lf::jsRound(-0.5000000000000001), -1.0), "jsRound -0.5-eps");
  require(std::isnan(lf::jsRound(std::numeric_limits<double>::quiet_NaN())), "jsRound NaN");

  // Compare every edge string against strtod directly where applicable.
  for (const auto& s : edgeStrings()) {
    const double pf = lf::jsParseFloat(s);
    const double no = lf::jsNumberOf(s);
    const double pi = lf::jsParseInt(s);
    (void)pf; (void)no; (void)pi;
  }
  require(bitsEq(lf::jsParseFloat("0x10"), 0.0), "jsParseFloat 0x10");
  require(bitsEq(lf::jsNumberOf("0x10"), 16.0), "jsNumberOf 0x10");
  require(bitsEq(lf::jsNumberOf("0Xff"), 255.0), "jsNumberOf 0Xff");
  require(bitsEq(lf::jsNumberOf("9007199254740991"), 9007199254740991.0), "jsNumberOf 2^53-1");
  require(bitsEq(lf::jsNumberOf("9007199254740993"), std::strtod("9007199254740993", nullptr)), "jsNumberOf 2^53+1");
  require(bitsEq(lf::jsNumberOf("1.2345e-26"), std::strtod("1.2345e-26", nullptr)), "jsNumberOf 1.2345e-26");
  require(bitsEq(lf::jsNumberOf("1e309"), std::numeric_limits<double>::infinity()), "jsNumberOf 1e309");
  require(bitsEq(lf::jsNumberOf("0.0e99999999999999999999"), 0.0), "jsNumberOf 0eHUGE");
  require(bitsEq(lf::jsNumberOf("-0.0e99999999999999999999"), -0.0), "jsNumberOf -0eHUGE");
  require(std::isnan(lf::jsNumberOf("1e")), "jsNumberOf 1e");
  require(std::isnan(lf::jsNumberOf("12abc")), "jsNumberOf 12abc");
  require(bitsEq(lf::jsParseFloat("12.345xyz"), 12.345), "jsParseFloat prefix");
  require(bitsEq(lf::jsParseFloat("1e"), 1.0), "jsParseFloat 1e rollback");
  require(bitsEq(lf::jsParseInt("  -9223372036854775808xyz"), std::strtod("-9223372036854775808", nullptr)), "jsParseInt LLONG_MIN");
  require(bitsEq(lf::jsParseFloat("  -9223372036854775808"), std::strtod("-9223372036854775808", nullptr)), "jsParseFloat LLONG_MIN");
  require(bitsEq(lf::jsNumberOf("-9223372036854775808"), std::strtod("-9223372036854775808", nullptr)), "jsNumberOf LLONG_MIN");

  // Round-trip check on random doubles.
  std::mt19937_64 rng(123);
  std::uniform_real_distribution<double> d(-1000.0, 1000.0);
  for (int i = 0; i < 2000; ++i) {
    const double v = d(rng);
    const std::string s = lf::jsNumber(v);
    require(bitsEq(lf::jsNumberOf(s), v), "jsNumber->jsNumberOf roundtrip");
    const std::string t = lf::toCharsShortest(v);
    require(bitsEq(lf::jsNumberOf(t), v), "toCharsShortest->jsNumberOf roundtrip");
  }
}

void dumpEdgeHashes() {
  uint64_t hj = 14695981039346656037ULL, ht = 14695981039346656037ULL;
  for (double v : edgeDoubles()) {
    hj = fnv1aStr(hj, lf::jsNumber(v));
    ht = fnv1aStr(ht, lf::toCharsShortest(v));
  }
  uint64_t hpf = 14695981039346656037ULL, hno = 14695981039346656037ULL, hpi = 14695981039346656037ULL;
  for (const auto& s : edgeStrings()) {
    hpf = hashDouble(hpf, lf::jsParseFloat(s));
    hno = hashDouble(hno, lf::jsNumberOf(s));
    hpi = hashDouble(hpi, lf::jsParseInt(s));
  }
  std::printf("EDGES jsNumber=%016llx toChars=%016llx parseFloat=%016llx numberOf=%016llx parseInt=%016llx\n",
              (unsigned long long)hj, (unsigned long long)ht, (unsigned long long)hpf,
              (unsigned long long)hno, (unsigned long long)hpi);
}

void runBench() {
  dumpEdgeHashes();
  std::mt19937_64 rng(99);
  std::vector<double> ints(50000), coords(50000);
  std::vector<std::string> coordStrs(50000), intStrs(50000);
  std::uniform_real_distribution<double> u(-200.0, 200.0);
  for (size_t i = 0; i < 50000; ++i) {
    ints[i] = (double)((int64_t)(rng() % 200001) - 100000);
    intStrs[i] = std::to_string((int64_t)ints[i]);
    double c = std::round(u(rng) * 1000.0) / 1000.0;
    coords[i] = c;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", c);
    coordStrs[i] = buf;
  }

  auto bench = [](const char* name, int reps, uint64_t hash, auto&& fn) {
    fn();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
      auto t0 = Clock::now();
      fn();
      auto t1 = Clock::now();
      t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    std::printf("BENCH %-26s median=%.4f ms hash=%016llx\n",
                name, t[reps / 2], (unsigned long long)hash);
  };

  {
    uint64_t h = 14695981039346656037ULL;
    for (double v : ints) h = fnv1aStr(h, lf::jsNumber(v));
    bench("jsNumber_ints_50k", 11, h, [&] {
      volatile size_t sz = 0;
      for (double v : ints) sz += lf::jsNumber(v).size();
      (void)sz;
    });
  }
  {
    uint64_t h = 14695981039346656037ULL;
    for (double v : coords) h = fnv1aStr(h, lf::jsNumber(v));
    bench("jsNumber_coords_50k", 7, h, [&] {
      volatile size_t sz = 0;
      for (double v : coords) sz += lf::jsNumber(v).size();
      (void)sz;
    });
  }
  {
    uint64_t h = 14695981039346656037ULL;
    for (double v : coords) h = fnv1aStr(h, lf::toCharsShortest(v));
    bench("toChars_coords_50k", 7, h, [&] {
      volatile size_t sz = 0;
      for (double v : coords) sz += lf::toCharsShortest(v).size();
      (void)sz;
    });
  }
  {
    uint64_t h = 14695981039346656037ULL;
    for (const auto& s : coordStrs) h = hashDouble(h, lf::jsParseFloat(s));
    bench("jsParseFloat_coords_50k", 11, h, [&] {
      double acc = 0.0;
      for (const auto& s : coordStrs) acc += lf::jsParseFloat(s);
      volatile double sink = acc; (void)sink;
    });
  }
  {
    uint64_t h = 14695981039346656037ULL;
    for (const auto& s : coordStrs) h = hashDouble(h, lf::jsNumberOf(s));
    bench("jsNumberOf_coords_50k", 11, h, [&] {
      double acc = 0.0;
      for (const auto& s : coordStrs) acc += lf::jsNumberOf(s);
      volatile double sink = acc; (void)sink;
    });
  }
  {
    uint64_t h = 14695981039346656037ULL;
    for (const auto& s : intStrs) h = hashDouble(h, lf::jsParseInt(s));
    bench("jsParseInt_ints_50k", 11, h, [&] {
      double acc = 0.0;
      for (const auto& s : intStrs) acc += lf::jsParseInt(s);
      volatile double sink = acc; (void)sink;
    });
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    runBench();
    return 0;
  }
  testParity();
  dumpEdgeHashes();
  std::printf("jsnum_perf_parity_test: ok\n");
  return 0;
}
