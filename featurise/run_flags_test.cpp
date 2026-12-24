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

  std::printf("run_flags: ok\n");
  return 0;
}
