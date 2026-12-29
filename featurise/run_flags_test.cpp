// c++ -std=c++17 -O2 featurise/run_flags_test.cpp -o /tmp/run_flags_test && /tmp/run_flags_test
// run_flags.h: --samples, --seed and --seeds, read strictly - every malformed value colabfold-cuda #95 lists is refused
// with its sentence and leaves the caller's value as it was, and a valid one reads exactly.
#include "run_flags.h"
#include <cassert>
#include <cstdio>
#include <string>
#include <unistd.h>
using namespace lf;

// what a call wrote to stderr
template <class F> static std::string stderrOf(F call) {
  std::fflush(stderr);
  FILE* tmp = std::tmpfile();
  const int saved = dup(fileno(stderr));
  dup2(fileno(tmp), fileno(stderr));
  call();
  std::fflush(stderr);
  dup2(saved, fileno(stderr));
  close(saved);
  std::string text;
  std::rewind(tmp);
  for (int c; (c = std::fgetc(tmp)) != EOF;) text.push_back((char)c);
  std::fclose(tmp);
  return text;
}

int main() {
  // valid
  int n = 0;
  assert(samplesFlag("1", n) && n == 1);
  assert(samplesFlag("25", n) && n == 25);
  assert(samplesFlag("2147483647", n) && n == 2147483647);
  uint64_t s = 1;
  assert(seedFlag("0", s) && s == 0);
  assert(seedFlag("42", s) && s == 42);
  assert(seedFlag("4294967338", s) && s == 4294967338ull);
  assert(seedFlag("18446744073709551615", s) && s == 18446744073709551615ull);
  std::vector<uint64_t> v;
  assert(seedsFlag("7", v) && v == std::vector<uint64_t>({7}));
  assert(seedsFlag("0,7", v) && v == std::vector<uint64_t>({0, 7}));
  assert(seedsFlag("3,3,18446744073709551615", v) && v == std::vector<uint64_t>({3, 3, 18446744073709551615ull}));
  assert(samplesFlag("64", n, 64) && n == 64);

  // invalid: refused with the sentence, the value untouched
  for (const char* bad : {"", "0", "-1", "+2", " 2", "2 ", "999999999999", "2x", "0x2", "1.5"}) {
    n = 5;
    bool ok = true;
    std::string err = stderrOf([&] { ok = samplesFlag(bad, n); });
    assert(!ok && n == 5 && err == "--samples requires a positive integer\n");
  }
  for (const char* bad : {"", "-1", "+7", " 7", "7 ", "18446744073709551616", "7x", "0x7", "7,8"}) {
    s = 5;
    bool ok = true;
    std::string err = stderrOf([&] { ok = seedFlag(bad, s); });
    assert(!ok && s == 5 && err == "--seed requires an unsigned integer\n");
  }
  for (const char* bad : {"2,,3", "", ",2", "2,", "-1", "2,+3", "2, 3", "18446744073709551616", "2,x", ","}) {
    v = {5};
    bool ok = true;
    std::string err = stderrOf([&] { ok = seedsFlag(bad, v); });
    assert(!ok && v == std::vector<uint64_t>({5}) && err == "--seeds requires a comma-separated list of unsigned integers\n");
  }
  n = 5;
  bool ok = true;
  std::string err = stderrOf([&] { ok = samplesFlag("65", n, 64); });
  assert(!ok && n == 5 && err == "--samples=N takes 1 <= N <= 64\n");
  err = stderrOf([&] { ok = samplesFlag("0", n, 64); });
  assert(!ok && n == 5 && err == "--samples requires a positive integer\n");
  s = 5;
  assert(seedFlag("2147483647", s, 2147483647) && s == 2147483647);
  err = stderrOf([&] { ok = seedFlag("2147483648", s, 2147483647); });
  assert(!ok && s == 2147483647 && err == "--seed takes at most 2147483647\n");
  err = stderrOf([&] { ok = seedFlag("-1", s, 2147483647); });
  assert(!ok && err == "--seed requires an unsigned integer\n");

  // intFlag: generic strict bounded integer flag (--steps, --passes, --inputs-window, --recycles)
  int iv = -1;
  assert(intFlag("--steps", "200", iv, 1, 100000) && iv == 200);
  assert(intFlag("--inputs-window", "0", iv, 0, 100000) && iv == 0);
  assert(intFlag("--passes", "21", iv, 1, 1000) && iv == 21);
  assert(intFlag("--recycles", "0", iv, 0) && iv == 0);
  for (const char* bad : {"", " 5", "5 ", "+5", "-1", "0x10", "5x", "999999999999999", "0", "100001"}) {
    iv = 42;
    ok = true;
    err = stderrOf([&] { ok = intFlag("--steps", bad, iv, 1, 100000); });
    assert(!ok && iv == 42 && !err.empty());
  }
  iv = 42;
  err = stderrOf([&] { ok = intFlag("--steps", nullptr, iv, 1, 100000); });
  assert(!ok && iv == 42 && !err.empty());

  // doubleFlag (inclusive >= least): valid values and strict refusals
  double dv = -1.0;
  assert(doubleFlag("--tolerance", "0", dv, 0.0) && dv == 0.0);
  assert(doubleFlag("--tolerance", "0.0", dv, 0.0) && dv == 0.0);
  assert(doubleFlag("--tolerance", ".5", dv, 0.0) && std::fabs(dv - 0.5) < 1e-12);
  assert(doubleFlag("--tolerance", "1.5", dv, 0.0) && std::fabs(dv - 1.5) < 1e-12);
  assert(doubleFlag("--tolerance", "1e2", dv, 0.0) && std::fabs(dv - 100.0) < 1e-12);
  assert(doubleFlag("--tolerance", "1e+2", dv, 0.0) && std::fabs(dv - 100.0) < 1e-12);
  assert(doubleFlag("--tolerance", "1e-3", dv, 0.0) && std::fabs(dv - 1e-3) < 1e-15);
  for (const char* bad : {"", " ", " 1.5", "1.5 ", "\t1.5", "\n1.5", "+1.5", "-0", "-0.0", "-0e0",
                          "-1", "-0.01", "0x10", "0X1p4", "1,6", "1.5x", ".", "1e", "1e999",
                          "1e-500", "inf", "INF", "nan", "NaN"}) {
    dv = 3.25;
    ok = true;
    err = stderrOf([&] { ok = doubleFlag("--tolerance", bad, dv, 0.0); });
    if (ok || dv != 3.25 || err != std::string("--tolerance takes a number >= 0, not ") + bad + "\n") {
      std::fprintf(stderr, "FAIL doubleFlag inclusive bad='%s': ok=%d dv=%g err='%s'\n",
                   bad, (int)ok, dv, err.c_str());
      return 1;
    }
  }
  dv = 3.25;
  err = stderrOf([&] { ok = doubleFlag("--tolerance", nullptr, dv, 0.0); });
  assert(!ok && dv == 3.25 && err == "--tolerance takes a number >= 0, not \n");

  // doubleFlag (exclusive > least): --step-scale, --sigma-max
  dv = -1.0;
  assert(doubleFlag("--step-scale", "1.5", dv, 0.0, false) && std::fabs(dv - 1.5) < 1e-12);
  assert(doubleFlag("--sigma-max", "160", dv, 0.0, false) && std::fabs(dv - 160.0) < 1e-12);
  assert(doubleFlag("--step-scale", "1e-320", dv, 0.0, false) && dv > 0.0);
  for (const char* bad : {"", "0", "0.0", "0e0", "-0.0", "-1.0", "+1.0", " 1.0", "\t1.0", "\n160",
                          "0x10", "0X1p4", "1.0x", "1,6", "nan", "inf", "1e999", "1e-500"}) {
    dv = 3.25;
    ok = true;
    err = stderrOf([&] { ok = doubleFlag("--step-scale", bad, dv, 0.0, false); });
    if (ok || dv != 3.25 || err != std::string("--step-scale takes a number > 0, not ") + bad + "\n") {
      std::fprintf(stderr, "FAIL doubleFlag exclusive bad='%s': ok=%d dv=%g err='%s'\n",
                   bad, (int)ok, dv, err.c_str());
      return 1;
    }
  }
  dv = 3.25;
  err = stderrOf([&] { ok = doubleFlag("--step-scale", nullptr, dv, 0.0, false); });
  assert(!ok && dv == 3.25 && err == "--step-scale takes a number > 0, not \n");

  // scheduleSplitFlag: --schedule-split=<A>:<steps above>
  double splitA = -1.0;
  int splitK = -1;
  assert(scheduleSplitFlag("1.5:20", splitA, splitK) && std::fabs(splitA - 1.5) < 1e-12 && splitK == 20);
  assert(scheduleSplitFlag(".5:1", splitA, splitK) && std::fabs(splitA - 0.5) < 1e-12 && splitK == 1);
  assert(scheduleSplitFlag("4e0:100000", splitA, splitK) && std::fabs(splitA - 4.0) < 1e-12 && splitK == 100000);
  for (const char* bad : {"", ":", "1:", ":2", "0:5", "-0:5", "-1:5", "nan:5", "inf:5", "+1:5",
                          " 1:5", "\n1:5", "0x1:5", "1e-500:5", "1e999:5", "1:+5", "1: 5",
                          "1:\n5", "1:0", "1:-2", "1:100001", "1x:5", "1:5x", "1:5:3"}) {
    splitA = 2.0;
    splitK = 9;
    ok = true;
    err = stderrOf([&] { ok = scheduleSplitFlag(bad, splitA, splitK); });
    if (ok || splitA != 2.0 || splitK != 9 ||
        err != std::string("--schedule-split=<A>:<steps above>, not ") + bad + "\n") {
      std::fprintf(stderr, "FAIL scheduleSplitFlag bad='%s': ok=%d a=%g k=%d err='%s'\n",
                   bad, (int)ok, splitA, splitK, err.c_str());
      return 1;
    }
  }
  splitA = 2.0;
  splitK = 9;
  err = stderrOf([&] { ok = scheduleSplitFlag(nullptr, splitA, splitK); });
  assert(!ok && splitA == 2.0 && splitK == 9 && err == "--schedule-split=<A>:<steps above>, not \n");

  std::printf("run_flags: ok\n");
  return 0;
}
