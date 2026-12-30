#include "run_flags.h"

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

using namespace lf;
using Clock = std::chrono::steady_clock;

static uint64_t bitsOf(double x) noexcept {
  uint64_t b;
  std::memcpy(&b, &x, 8);
  return b;
}

static void mixBytes(uint64_t& h, const void* p, size_t n) noexcept {
  const auto* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

static double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

template <class F>
static std::string stderrOf(F call) {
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
  for (int c; (c = std::fgetc(tmp)) != EOF;) text.push_back(static_cast<char>(c));
  std::fclose(tmp);
  return text;
}

int main(int argc, char** argv) {
  bool dump = false, bench = false;
  int scale = 1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--dump")) dump = true;
    else if (!std::strcmp(argv[i], "--bench")) bench = true;
    else if (!std::strcmp(argv[i], "--scale") && i + 1 < argc) scale = std::stoi(argv[++i]);
  }

  const char* const intInputs[] = {
      "", "0", "00", "007", "1", "9", "42", "200", "100000", "100001", "2147483647", "2147483648",
      "999999999999", "-1", "+1", " 1", "1 ", "1.0", "1x", "0x10", "1e2", "000000000000000000012"};
  const char* const seedInputs[] = {
      "", "0", "00", "007", "42", "4294967338", "18446744073709551615", "18446744073709551616",
      "99999999999999999999", "-1", "+7", " 7", "7 ", "7x", "0x7", "7,8"};
  const char* const seedsInputs[] = {
      "", ",", ",1", "1,", "1,,2", "0", "7", "0,7", "3,3,18446744073709551615",
      "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20",
      "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,bad",
      "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,18446744073709551616",
      "2,+3", "2, 3", "-1"};
  const std::string longZeroFloat = "0." + std::string(70, '0') + "5";
  const std::string longLeadingFloat = std::string(70, '0') + "1.25";
  const char* const dblInputs[] = {
      "", " ", ".", ".5", "1.", "0", "0.0", "0e0", "0e999", "0.0000000000000000000001",
      "0.00000000000000000000001", "1.5", "1e2", "1e+2", "1e-3", "1.5e-3", "3.141592653589793",
      "1.23456789012345678", "9007199254740991", "9007199254740992", "9007199254740993",
      "1e22", "1e23", "1e-22", "1e-23", "1e-308", "1e-320", "1e-500", "1e308", "1e999",
      "1e999999999999999999", "1e", "1e+", "1e-", ".e1", "1.2.3", "1.2e3.4", "1.5x", "1,6",
      "0x10", "0X1p4", "-0", "-0.0", "-1", "+1.5", " 1.5", "1.5 ", "inf", "INF", "nan", "NaN",
      "0.1", "0.2", "0.3", "0.7", "2.3", "1.0000000000000002", "160", "0.01", "0.002",
      "42.5", "123456.789", "0.000001", "1e10", "2.5e-5", longZeroFloat.c_str(), longLeadingFloat.c_str()};
  const char* const splitInputs[] = {
      "", ":", "1:", ":2", "0:5", "-0:5", "1.5:20", ".5:1", "4e0:100000", "1:100001",
      "1:0", "1:5:3", "1e-500:5", "1e999:5", "1:+5", "1: 5", "1x:5", "1:5x"};

  if (dump || !bench) {
    uint64_t h = 14695981039346656037ULL;
    for (const char* s : intInputs) {
      int v = 99;
      bool ok = false;
      std::string err = stderrOf([&] { ok = samplesFlag(s, v); });
      mixBytes(h, &ok, 1); mixBytes(h, &v, sizeof(v)); mixBytes(h, err.data(), err.size());
      v = 99;
      err = stderrOf([&] { ok = samplesFlag(s, v, 64); });
      mixBytes(h, &ok, 1); mixBytes(h, &v, sizeof(v)); mixBytes(h, err.data(), err.size());
      v = 99;
      err = stderrOf([&] { ok = intFlag("--steps", s, v, 1, 5); });
      mixBytes(h, &ok, 1); mixBytes(h, &v, sizeof(v)); mixBytes(h, err.data(), err.size());
      v = 99;
      err = stderrOf([&] { ok = intFlag("--recycles", s, v, 0); });
      mixBytes(h, &ok, 1); mixBytes(h, &v, sizeof(v)); mixBytes(h, err.data(), err.size());
    }
    for (const char* s : seedInputs) {
      uint64_t v = 99;
      bool ok = false;
      std::string err = stderrOf([&] { ok = seedFlag(s, v); });
      mixBytes(h, &ok, 1); mixBytes(h, &v, sizeof(v)); mixBytes(h, err.data(), err.size());
      v = 99;
      err = stderrOf([&] { ok = seedFlag(s, v, 2147483647ULL); });
      mixBytes(h, &ok, 1); mixBytes(h, &v, sizeof(v)); mixBytes(h, err.data(), err.size());
    }
    for (const char* s : seedsInputs) {
      std::vector<uint64_t> v = {77};
      bool ok = false;
      std::string err = stderrOf([&] { ok = seedsFlag(s, v); });
      mixBytes(h, &ok, 1);
      size_t sz = v.size(); mixBytes(h, &sz, sizeof(sz));
      if (!v.empty()) mixBytes(h, v.data(), v.size() * sizeof(uint64_t));
      mixBytes(h, err.data(), err.size());
    }
    for (const char* s : dblInputs) {
      double v = 3.25;
      bool ok = false;
      std::string err = stderrOf([&] { ok = doubleFlag("--tol", s, v, 0.0, true); });
      uint64_t b = bitsOf(v);
      mixBytes(h, &ok, 1); mixBytes(h, &b, sizeof(b)); mixBytes(h, err.data(), err.size());
      v = 3.25;
      err = stderrOf([&] { ok = doubleFlag("--step-scale", s, v, 0.0, false); });
      b = bitsOf(v);
      mixBytes(h, &ok, 1); mixBytes(h, &b, sizeof(b)); mixBytes(h, err.data(), err.size());
    }
    for (const char* s : splitInputs) {
      double a = 2.0; int k = 9;
      bool ok = false;
      std::string err = stderrOf([&] { ok = scheduleSplitFlag(s, a, k); });
      uint64_t ba = bitsOf(a);
      mixBytes(h, &ok, 1); mixBytes(h, &ba, sizeof(ba)); mixBytes(h, &k, sizeof(k)); mixBytes(h, err.data(), err.size());
    }
    // Verify decimal doubles agree bit-for-bit with std::strtod
    for (const char* s : {"0", "0.0", ".5", "1.", "1.5", "0.1", "0.2", "0.3", "0.7", "2.3",
                          "1e2", "1e-3", "1.5e-3", "3.141592653589793", "9007199254740991",
                          "1e22", "1e-22", "160", "0.01", "0.002", "42.5", "123456.789"}) {
      double got = -1.0;
      const double ref = std::strtod(s, nullptr);
      if (!doubleFlag("--x", s, got, 0.0, true) || bitsOf(got) != bitsOf(ref)) {
        std::fprintf(stderr, "doubleFlag parity failed for %s\n", s);
        return 1;
      }
    }
    // seedsFlag keeps the first 16 values in a stack array and spills the rest to a heap vector
    // (run_flags.h). Nothing asserted the spilled list: with `heap.assign(stack, stack + nStack)`
    // off by one - dropping seed #16 of every list longer than 16 - this test printed a different
    // hash and still exited 0, and run_flags_test never crosses the boundary (it feeds 1-3 seeds).
    // Pin the spill explicitly, so a failure names the defect instead of moving an opaque digest.
    {
      std::vector<uint64_t> spill = {77};
      if (!seedsFlag("1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20", spill)) {
        std::fprintf(stderr, "seedsFlag rejected a valid 20-seed list\n");
        return 1;
      }
      if (spill.size() != 20) {
        std::fprintf(stderr, "seedsFlag kept %zu of 20 seeds across the 16-value stack/heap spill\n",
                     spill.size());
        return 1;
      }
      for (size_t i = 0; i < spill.size(); ++i) {
        if (spill[i] != (uint64_t)(i + 1)) {
          std::fprintf(stderr, "seedsFlag seed %zu is %llu, want %llu (stack/heap spill reordered "
                               "or dropped a value)\n",
                       i, (unsigned long long)spill[i], (unsigned long long)(i + 1));
          return 1;
        }
      }
    }

    std::printf("run_flags_parity_hash=%016llx\n", (unsigned long long)h);
    // The digest above was printed and never compared, so every flag parser it covers
    // (samplesFlag, seedFlag, seedsFlag, intFlag, doubleFlag, scheduleSplitFlag) could change
    // its accepted set, its parsed value or its diagnostic with this test still exiting 0.
    // Recorded on origin/faster@2515dcf; it mixes only parse results and stderr text, no timings.
    if (h != 0xb53c9d1792533b86ULL) {
      std::fprintf(stderr, "FAIL run_flags parity hash is %016llx, want b53c9d1792533b86\n",
                   (unsigned long long)h);
      return 1;
    }
  }

  if (bench) {
    const int reps = 200000 * scale;
    const char* const dBench[] = {"1.5", "160", "0.01", "0.002", "3.14159", "1e-3", ".5", "42.5"};
    const char* const iBench[] = {"200", "1", "64", "100000", "8", "21", "42", "512"};
    const char* const sBench[] = {"42", "0", "123456789", "4294967338", "18446744073709551615", "7", "99", "2026"};
    const char* const ssBench[] = {"1,2,3,4", "7,42,100,200,300", "0,7,13,29,42,99,123,456", "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18"};
    const char* const spBench[] = {"1.5:20", "0.5:10", "4e0:100", "2.25:50"};
    auto run = [&](const char* name, auto fn) {
      double sink = 0.0;
      auto t0 = Clock::now();
      for (int r = 0; r < reps; ++r) sink += fn(r);
      auto t1 = Clock::now();
      std::printf("%-20s %8.2f ns/call (sink=%.1f)\n", name, elapsedMs(t0, t1) * 1e6 / reps, sink);
    };
    run("samplesFlag", [&](int r) { int v = 0; samplesFlag(iBench[r & 7], v); return (double)v; });
    run("seedFlag", [&](int r) { uint64_t v = 0; seedFlag(sBench[r & 7], v); return (double)(v & 0xFFFF); });
    run("seedsFlag_4to18", [&](int r) { std::vector<uint64_t> v; seedsFlag(ssBench[r & 3], v); return (double)v.size(); });
    run("intFlag", [&](int r) { int v = 0; intFlag("--steps", iBench[r & 7], v, 0, 100000); return (double)v; });
    run("doubleFlag", [&](int r) { double v = 0; doubleFlag("--x", dBench[r & 7], v, 0.0, true); return v; });
    run("scheduleSplitFlag", [&](int r) { double a = 0; int k = 0; scheduleSplitFlag(spBench[r & 3], a, k); return a + k; });
  }
  return 0;
}
